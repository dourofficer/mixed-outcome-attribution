"""Second-backbone C005 math warm-start trainer using length-invariant Smooth-Min MIL (m3_mil_softmin_lse).

Inputs
    --config     resolved YAML config with setup.model list and params.backbones
    --out        backbone output directory under assets/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/<backbone>/
    --backbone   backbone key declared in config params.backbones (`nemotron_nano8b` or `ministral3_8b`)
    --smoke      optional smoke flag running 2 optimizer steps on 8 mixed pairs

Outputs
    checkpoints/m3_mil_softmin_lse/ckpt_end.pt          1-epoch LoRA + StepValueHead checkpoint (load_c009_ckpt compatible)
    checkpoints/m3_mil_softmin_lse/ckpt_best_auroc.pt   label-free best val outcome AUROC checkpoint
    checkpoints/m3_mil_softmin_lse/train_steps.jsonl    per-step training loss, lr, grad norm, and peak VRAM
    checkpoints/m3_mil_softmin_lse/eval_history.jsonl   periodic 4-split diagnostic trajectory
    checkpoints/m3_mil_softmin_lse/train_metrics.json   training summary metadata
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import (
    EncodedTrace,
    format_and_encode_trace,
    get_adapter_state_dict,
    inject_lora,
    load_lora_adapter,
    set_active_adapter,
)
from src.utils.outcome_core import binary_auroc, eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import (
    StepValueHead,
    broadcast_params_cpu,
    cleanup_distributed,
    extract_batch_step_hidden,
    init_distributed,
    load_c005_eval_datasets,
    pack_encoded_batches,
    step_logit_diagnostics,
    sync_gradients_cpu,
)

ARM_NAME = "m3_mil_softmin_lse"
DIAG_EVAL_SPLITS = ("actprm_clean_val", "actprm_clean_test", "prm800k_test", "processbench_test")


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_model_setup(cfg: dict[str, Any], backbone: str) -> tuple[dict[str, Any], str, str]:
    """Select the resolved setup.model entry, label, and template_mode matching params.backbones[backbone]."""
    bb_map = cfg["params"]["backbones"]
    if backbone not in bb_map:
        raise ValueError(f"Unknown backbone={backbone!r}; expected one of {sorted(bb_map.keys())}")
    target_id = str(bb_map[backbone]["model_id"])
    label = str(bb_map[backbone].get("label", backbone))
    template_mode = str(bb_map[backbone].get("template_mode", "plain_bos"))
    model_entries = cfg["setup"]["model"]
    if isinstance(model_entries, dict):
        model_entries = [model_entries]
    for entry in model_entries:
        if str(entry["id"]) == target_id:
            return entry["content"], label, template_mode
    raise KeyError(f"Model setup id {target_id!r} not found in resolved setup.model")


def load_fast_tokenizer(model_path: str):
    """Load fast HuggingFace tokenizer, enabling fix_mistral_regex=True and loading chat_template.jinja if needed."""
    tok = None
    if any(k in str(model_path).lower() for k in ("mistral", "ministral")):
        try:
            tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, fix_mistral_regex=True)
        except TypeError:
            pass
    if tok is None:
        tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    jinja_p = Path(model_path) / "chat_template.jinja"
    if not getattr(tok, "chat_template", None) and jinja_p.is_file():
        tok.chat_template = jinja_p.read_text(encoding="utf-8")
    return tok


def resolve_pad_token_id(tok, model_path: str = "") -> int:
    """Return official padding token ID (128004 <|finetune_right_pad_id|> for Llama-3.1, 11 <pad> for Ministral-3)."""
    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)
    ft_pad = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
    unk_id = getattr(tok, "unk_token_id", None)
    if isinstance(ft_pad, int) and ft_pad >= 0 and (unk_id is None or ft_pad != unk_id):
        # Verify the string actually exists in tokenizer vocab (ByteLevel/TokenizersBackend returns None/0 if absent)
        if tok.convert_ids_to_tokens(ft_pad) == "<|finetune_right_pad_id|>":
            return int(ft_pad)
    if tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    return 0


def build_official_prompt_prefix(prompt: str, tok, template_mode: str) -> str:
    """Build the model-native prompt prefix (with BOS and official chat template headers)."""
    p = str(prompt).strip()
    if template_mode == "plain_no_bos":
        return f"Problem:\n{p}\n\nSolution:\n"
    if template_mode == "plain_bos":
        bos = str(tok.bos_token) if tok.bos_token is not None else ""
        return f"{bos}Problem:\n{p}\n\nSolution:\n"
    if template_mode == "chat_think_off":
        return tok.apply_chat_template(
            [{"role": "system", "content": "detailed thinking off"}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if template_mode == "chat_think_on":
        return (
            tok.apply_chat_template(
                [{"role": "system", "content": "detailed thinking on"}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + "<think>\n"
        )
    if template_mode == "chat_inst_direct":
        return tok.apply_chat_template(
            [{"role": "system", "content": "Solve the math problem step by step."}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if template_mode == "chat_inst_think":
        return (
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + "[THINK]"
        )
    raise ValueError(f"Unknown template_mode={template_mode!r}")


def format_and_encode_trace_templated(
    prompt: str,
    steps: Sequence[str],
    tok,
    *,
    template_mode: str,
    max_seq_len: int = 4096,
    append_eos: bool = False,
) -> EncodedTrace:
    """Tokenize (prompt, steps) using the model's official BOS + chat template with exact per-step spans."""
    if len(steps) == 0:
        raise ValueError("Trace must contain at least one step")

    prefix_text = build_official_prompt_prefix(prompt, tok, template_mode)
    prefix_ids: list[int] = list(tok(prefix_text, add_special_tokens=False)["input_ids"])
    if not prefix_ids:
        raise ValueError(f"Empty prefix_ids for template_mode={template_mode!r}")
    if tok.bos_token_id is not None and template_mode != "plain_no_bos":
        if prefix_ids[0] != int(tok.bos_token_id):
            raise ValueError(
                f"Expected prefix_ids[0] == bos_token_id ({tok.bos_token_id}) for mode={template_mode!r}, "
                f"got {prefix_ids[:4]}"
            )
        if len(prefix_ids) >= 2 and prefix_ids[1] == int(tok.bos_token_id):
            raise ValueError(f"Double BOS detected for mode={template_mode!r}: {prefix_ids[:4]}")

    step_sep = "\n\n"
    parts: list[str] = []
    step_char_starts: list[int] = []
    cursor = 0
    for idx, step in enumerate(steps):
        if idx > 0:
            parts.append(step_sep)
            cursor += len(step_sep)
        step_char_starts.append(cursor)
        s = str(step)
        parts.append(s)
        cursor += len(s)
    sol_text = "".join(parts)
    region_ends = [step_char_starts[i + 1] for i in range(len(steps) - 1)] + [len(sol_text)]

    sol_enc = tok(sol_text, add_special_tokens=False, return_offsets_mapping=True)
    sol_ids: list[int] = list(sol_enc["input_ids"])
    sol_offsets: list[tuple[int, int]] = [(int(a), int(b)) for a, b in sol_enc["offset_mapping"]]

    sol_owner: list[int] = []
    cur_step = 0
    num_steps = len(steps)
    for tok_s, _tok_e in sol_offsets:
        while cur_step + 1 < num_steps and tok_s >= region_ends[cur_step]:
            cur_step += 1
        sol_owner.append(cur_step)

    input_ids = list(prefix_ids) + sol_ids
    tok_owner = [-1] * len(prefix_ids) + sol_owner
    has_eos = False
    if append_eos and tok.eos_token_id is not None:
        input_ids.append(int(tok.eos_token_id))
        tok_owner.append(-2)
        has_eos = True

    truncated = False
    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        tok_owner = tok_owner[:max_seq_len]
        truncated = True
        has_eos = False

    prompt_len = min(len(prefix_ids), len(input_ids))
    labels = [-100 if o == -1 else tid for tid, o in zip(input_ids, tok_owner)]

    step_spans: list[tuple[int, int]] = []
    pos = prompt_len
    n_sol_toks = len(input_ids) - (1 if has_eos else 0)
    for s_idx in range(num_steps):
        start = pos
        while pos < n_sol_toks and tok_owner[pos] == s_idx:
            pos += 1
        step_spans.append((start, pos))

    return EncodedTrace(
        input_ids=input_ids,
        labels=labels,
        prompt_len=prompt_len,
        step_spans=step_spans,
        truncated=truncated,
    )


def build_clean_mixed_pairs(train_rows: list[dict]) -> list[tuple[dict, dict]]:
    """Group clean mixed K=2 rows into deterministic (pass, fail) sibling pairs sorted by task_id."""
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for r in train_rows:
        by_task[str(r["task_id"])].append(r)
    pairs: list[tuple[dict, dict]] = []
    for tid in sorted(by_task):
        grp = by_task[tid]
        pos = [r for r in grp if int(r["outcome_y"]) == 1]
        neg = [r for r in grp if int(r["outcome_y"]) == 0]
        if len(pos) != 1 or len(neg) != 1:
            raise ValueError(
                f"Expected 1 pass + 1 fail for mixed task {tid}, got pos={len(pos)} neg={len(neg)}"
            )
        pairs.append((pos[0], neg[0]))
    return pairs


def load_clean_gate2_eval_datasets(cfg: dict, *, smoke: bool, smoke_eval_n: int) -> dict[str, list[dict]]:
    """Load all 5 locked C005 evaluation splits (PRM800K, ProcessBench, locked ActPRM, clean ActPRM val/test)."""
    datasets = load_c005_eval_datasets(cfg, smoke=smoke, smoke_eval_n=smoke_eval_n, include_actprm_val=False)
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    clean_rows = load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
    clean_val = sorted([r for r in clean_rows if r["split"] == "val"], key=lambda r: str(r["id"]))
    clean_test = sorted([r for r in clean_rows if r["split"] == "test"], key=lambda r: str(r["id"]))
    if smoke:
        pos_v = [r for r in clean_val if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
        neg_v = [r for r in clean_val if int(r["outcome_y"]) == 0][: smoke_eval_n // 2]
        clean_val = pos_v + neg_v
        pos_t = [r for r in clean_test if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
        neg_t = [r for r in clean_test if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0][
            : smoke_eval_n // 2
        ]
        clean_test = pos_t + neg_t
    datasets["actprm_clean_val"] = clean_val
    datasets["actprm_clean_test"] = clean_test
    return datasets


def aggregate_step_logits_softmin_lse(
    z: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Length-invariant smooth-min MIL bag logit: -(1/kappa) * (logsumexp(-kappa * z) - log T)."""
    k = float(kappa)
    if k <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    z_f = z.float()
    if z_f.numel() == 0:
        return z_f.sum() * 0.0
    if valid_mask is not None:
        vm = valid_mask.to(dtype=torch.bool, device=z_f.device)
        z_v = z_f[vm] if bool(vm.any().item()) else z_f
    else:
        z_v = z_f
    return -(torch.logsumexp(-k * z_v, dim=0) - math.log(float(z_v.numel()))) / k


def m3_softmin_forward_and_loss(
    head: nn.Module,
    step_hidden: torch.Tensor,
    y: float | int,
    *,
    valid_mask: torch.Tensor | None = None,
    kappa: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Run StepValueHead on one trace and compute exact m3_mil_softmin_lse binary outcome BCE loss."""
    y_t = torch.as_tensor(float(y), dtype=torch.float32, device=step_hidden.device)
    z = head(step_hidden)
    bag_logit = aggregate_step_logits_softmin_lse(z, valid_mask=valid_mask, kappa=kappa)
    loss = F.binary_cross_entropy_with_logits(bag_logit, y_t)
    return {"loss": loss, "bag_logit": bag_logit, "step_logits": z}


def save_mil_ckpt(
    model: nn.Module,
    head: nn.Module,
    adapter_name: str,
    arm: str,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save compact LoRA adapter + StepValueHead checkpoint compatible with load_c009_ckpt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": str(arm),
        "adapter_name": adapter_name,
        "state_dict": get_adapter_state_dict(model, adapter_name),
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_mil_ckpt(model: nn.Module, head: nn.Module, adapter_name: str, path: Path) -> dict[str, Any]:
    meta = load_lora_adapter(model, adapter_name, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    head.load_state_dict(ckpt["head_state_dict"])
    return meta


def compute_all_readouts_from_record(rec: dict) -> dict[str, np.ndarray]:
    """Compute parameter-free test-time localization readouts (neg_logit, prob_drop, first_error_post)."""
    z = np.asarray(rec["validity_logits"], dtype=np.float64)
    log_p = -np.logaddexp(0.0, -z)
    log_1mp = -np.logaddexp(0.0, z)
    p = np.exp(log_p)
    p_prev = np.concatenate(([1.0], p[:-1])) if len(p) > 0 else np.empty(0, dtype=np.float64)
    prob_drop = p_prev - p
    cum_before = np.cumsum(log_p) - log_p
    first_error_post = log_1mp + cum_before
    return {"neg_logit": -z, "prob_drop": prob_drop, "first_error_post": first_error_post}


def get_hidden_size(model: nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError("Cannot determine hidden_size from model config")


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


def _safe_float(v: float) -> float:
    return float(v) if math.isfinite(float(v)) else float("nan")


def _reduce_step_stats(local_vec: list[float], world_size: int) -> list[float]:
    t = torch.tensor(local_vec, dtype=torch.float64)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def _pos_logit_profile(rows: list[dict], scored: dict[str, dict]) -> dict[str, float]:
    firsts, mids, lasts = [], [], []
    for r in rows:
        z = scored[str(r["id"])]["validity_logits"]
        if len(z) >= 3:
            firsts.append(float(z[0]))
            mids.append(float(np.mean(z[1:-1])))
            lasts.append(float(z[-1]))
    return {
        "first": round(float(np.mean(firsts)), 3) if firsts else float("nan"),
        "mid": round(float(np.mean(mids)), 3) if mids else float("nan"),
        "last": round(float(np.mean(lasts)), 3) if lasts else float("nan"),
    }


def _outcome_metrics_from_bag_logits(rows: list[dict], scored: dict[str, dict]) -> dict[str, float]:
    ys = np.array([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    logits = np.array([float(scored[str(r["id"])]["bag_logit"]) for r in rows], dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    bce = float(
        F.binary_cross_entropy_with_logits(
            torch.tensor(logits, dtype=torch.float32),
            torch.tensor(ys, dtype=torch.float32),
        ).item()
    )
    has_both = bool(ys.sum() > 0 and ys.sum() < len(ys))
    auroc = float(binary_auroc(ys, logits)) if has_both else float("nan")
    acc05 = float(np.mean((logits >= 0.0).astype(np.int64) == ys)) if len(ys) else float("nan")
    out = {
        "outcome_auroc": auroc,
        "bce": bce,
        "outcome_acc_05": acc05,
        "p_pass_pos_mean": float(np.mean(probs[ys == 1])) if np.any(ys == 1) else float("nan"),
        "p_pass_neg_mean": float(np.mean(probs[ys == 0])) if np.any(ys == 0) else float("nan"),
    }
    if has_both:
        is_err = 1 - ys
        err_score = -logits
        thr_y = float(calibrate_youden_threshold(err_score, is_err))
        thr_r = float(calibrate_error_threshold(err_score, is_err))
        pred_err = (err_score >= thr_y).astype(np.int64)
        tpr = float(np.mean(pred_err[is_err == 1] == 1))
        tnr = float(np.mean(pred_err[is_err == 0] == 0))
        out["thr_youden"] = thr_y
        out["thr_rawf1"] = thr_r
        out["bal_acc_youden"] = 0.5 * (tpr + tnr)
    else:
        out["thr_youden"] = float("nan")
        out["thr_rawf1"] = float("nan")
        out["bal_acc_youden"] = float("nan")
    return out


def _eval_readouts_on_failed(rows: list[dict], scored: dict[str, dict]) -> dict[str, dict]:
    fail_rows = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    fe = np.array([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in fail_rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    if not fail_rows:
        return {}
    sample_keys = list(compute_all_readouts_from_record(scored[str(fail_rows[0]["id"])]).keys())
    by_ro: dict[str, list[np.ndarray]] = {k: [] for k in sample_keys}
    for r in fail_rows:
        ro = compute_all_readouts_from_record(scored[str(r["id"])])
        for k in sample_keys:
            by_ro[k].append(ro[k])
    out: dict[str, dict] = {}
    for k, sc_list in by_ro.items():
        res = eval_scores_all_and_early(sc_list, fe, lens, ems)
        out[k] = {
            "step1": _safe_float(res["all"]["step1"]),
            "step1_early": _safe_float(res["early"]["step1"]),
            "step1_pm1": _safe_float(res["all"]["step1_pm1"]),
            "mrr": _safe_float(res["all"]["mrr"]),
            "auroc_1st": _safe_float(res["all"]["auroc_1st"]),
            "offset": _safe_float(res["all"]["offset"]),
        }
    return out


def summarize_eval_diagnostics(
    eval_datasets: dict[str, list[dict]],
    scored_by_split: dict[str, dict[str, dict]],
) -> dict:
    out: dict = {}
    val_rows = eval_datasets["actprm_clean_val"]
    val_sc = scored_by_split["actprm_clean_val"]
    val_oc = _outcome_metrics_from_bag_logits(val_rows, val_sc)
    val_ro = _eval_readouts_on_failed(val_rows, val_sc)
    out["actprm_clean_val"] = {
        **val_oc,
        "n_total": len(val_rows),
        "readouts": val_ro,
        "logit_profile": _pos_logit_profile(val_rows, val_sc),
        "diagnostics": step_logit_diagnostics(val_rows, val_sc, is_pb=False),
    }
    out["val_outcome_auroc"] = float(val_oc["outcome_auroc"])
    out["val_bce"] = float(val_oc["bce"])

    for sname in ("actprm_clean_test", "prm800k_test"):
        rows = eval_datasets[sname]
        sc = scored_by_split[sname]
        oc = _outcome_metrics_from_bag_logits(rows, sc)
        ro = _eval_readouts_on_failed(rows, sc)
        out[sname] = {
            "n_total": len(rows),
            "outcome_auroc": _safe_float(oc["outcome_auroc"]),
            "bce": _safe_float(oc["bce"]),
            "outcome_acc_05": _safe_float(oc["outcome_acc_05"]),
            "readouts": ro,
            "logit_profile": _pos_logit_profile(rows, sc),
            "diagnostics": step_logit_diagnostics(rows, sc, is_pb=False),
        }

    pb_rows = eval_datasets["processbench_test"]
    pb_sc = scored_by_split["processbench_test"]
    sample_keys = list(compute_all_readouts_from_record(pb_sc[str(pb_rows[0]["id"])]).keys())
    pb_by_ro: dict[str, list[np.ndarray]] = {k: [] for k in sample_keys}
    pb_err_traj: list[float] = []
    for r in pb_rows:
        rec = pb_sc[str(r["id"])]
        ro = compute_all_readouts_from_record(rec)
        for k in sample_keys:
            pb_by_ro[k].append(ro[k])
        pb_err_traj.append(-float(rec["bag_logit"]))

    pb_loc = {
        k: _safe_float(eval_processbench_localization(pb_rows, sc_list)["overall"]["step1"])
        for k, sc_list in pb_by_ro.items()
    }
    pb_f1_y = eval_processbench_f1(
        pb_rows,
        pb_by_ro["prob_drop"],
        threshold=float(val_oc["thr_youden"]),
        traj_scores=pb_err_traj,
        mode="argmax_if_above",
    )
    out["processbench_test"] = {
        "n_total": len(pb_rows),
        "loc_step1_by_readout": pb_loc,
        "f1_youden_prob_drop": _safe_float(pb_f1_y["macro_f1"]["f1"]),
        "logit_profile": _pos_logit_profile(pb_rows, pb_sc),
    }
    return out


@torch.no_grad()
def evaluate_distributed(
    model: nn.Module,
    head: nn.Module,
    eval_datasets: dict[str, list[dict]],
    eval_enc_by_id: dict[str, EncodedTrace],
    kappa: float,
    device: torch.device,
    rank: int,
    world_size: int,
    *,
    pad_token_id: int = 0,
    max_eval_tokens: int = 6144,
    max_eval_bs: int = 8,
) -> dict:
    model.eval()
    head.eval()
    t_ev = time.time()

    unique_ids: list[str] = []
    seen: set[str] = set()
    for sname in DIAG_EVAL_SPLITS:
        for r in eval_datasets[sname]:
            rid = str(r["id"])
            if rid not in seen:
                seen.add(rid)
                unique_ids.append(rid)
    unique_ids.sort(key=lambda rid: len(eval_enc_by_id[rid].input_ids))

    local_ids = unique_ids[rank::world_size]
    local_encs = [eval_enc_by_id[rid] for rid in local_ids]
    batches = pack_encoded_batches(local_encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs)

    local_scored: list[dict] = []
    for b_idx in batches:
        b_res = extract_batch_step_hidden(
            model, [local_encs[i] for i in b_idx], device, pad_token_id=pad_token_id
        )
        for i_loc, (_, s_hid, s_valid) in zip(b_idx, b_res):
            rid = local_ids[i_loc]
            enc = local_encs[i_loc]
            vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
            z = head(s_hid)
            bag_logit = aggregate_step_logits_softmin_lse(z, valid_mask=vmask, kappa=kappa)
            local_scored.append(
                {
                    "id": rid,
                    "validity_logits": [float(v) for v in z.detach().cpu().tolist()],
                    "bag_logit": float(bag_logit.detach().cpu().item()),
                    "step_valid": list(s_valid),
                    "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
                }
            )

    if world_size > 1 and dist.is_initialized():
        gathered: list[list[dict]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_scored)
        all_scored = [rec for sub in gathered for rec in sub]
    else:
        all_scored = local_scored

    summary_holder: list[dict | None] = [None]
    if rank == 0:
        by_id = {rec["id"]: rec for rec in all_scored}
        scored_by_split = {
            sname: {str(r["id"]): by_id[str(r["id"])] for r in eval_datasets[sname]}
            for sname in DIAG_EVAL_SPLITS
        }
        ev = summarize_eval_diagnostics(eval_datasets, scored_by_split)
        ev["eval_sec"] = round(time.time() - t_ev, 2)
        summary_holder[0] = ev

    if world_size > 1 and dist.is_initialized():
        scalars = (
            [float(summary_holder[0]["val_outcome_auroc"]), float(summary_holder[0]["val_bce"])]
            if rank == 0
            else [0.0, 0.0]
        )
        dist.broadcast_object_list(scalars, src=0)
        if rank != 0:
            return {"val_outcome_auroc": scalars[0], "val_bce": scalars[1]}
    assert summary_holder[0] is not None
    return summary_holder[0]


def _format_eval_log(prefix: str, opt_step: int, total_steps: int, elapsed_min: float, ev: dict, tag: str) -> str:
    v = ev["actprm_clean_val"]
    ac = ev["actprm_clean_test"]
    pr = ev["prm800k_test"]
    pb = ev["processbench_test"]
    ac_r = ac["readouts"]
    pr_r = pr["readouts"]
    pb_r = pb["loc_step1_by_readout"]
    return (
        f"[{prefix}] EVAL step {opt_step}/{total_steps} ({elapsed_min:.1f}m, eval={ev['eval_sec']:.0f}s){tag}\n"
        f"  val_clean : auroc={v['outcome_auroc']:.4f} bce={v['bce']:.4f} acc05={v['outcome_acc_05']:.3f}\n"
        f"  test_clean: negz={ac_r['neg_logit']['step1']:.3f} drop={ac_r['prob_drop']['step1']:.3f} "
        f"post={ac_r['first_error_post']['step1']:.3f} (auroc1={ac_r['prob_drop']['auroc_1st']:.3f}/{ac_r['first_error_post']['auroc_1st']:.3f} "
        f"off={ac_r['prob_drop']['offset']:+.2f}/{ac_r['first_error_post']['offset']:+.2f})\n"
        f"  ood       : prm negz={pr_r['neg_logit']['step1']:.3f} drop={pr_r['prob_drop']['step1']:.3f} post={pr_r['first_error_post']['step1']:.3f} | "
        f"pb negz={pb_r['neg_logit']:.3f} drop={pb_r['prob_drop']:.3f} post={pb_r['first_error_post']:.3f} f1={pb['f1_youden_prob_drop']:.3f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    rank, world_size, _, device = init_distributed()
    is_main = rank == 0
    try:
        cfg = yaml.safe_load(args.config.read_text())
        params = cfg["params"]
        arm = str(params.get("arm", ARM_NAME))
        if arm != ARM_NAME:
            raise ValueError(f"Expected arm={ARM_NAME!r}, got {arm!r}")

        ms, bb_label, template_mode = resolve_model_setup(cfg, args.backbone)
        by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
        max_seq_len = int(ms["max_seq_len"])
        log_prefix = f"{args.backbone}:{arm}"

        ckpt_dir = args.out / "checkpoints" / arm
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if (
            (ckpt_dir / "train_metrics.json").exists()
            and (ckpt_dir / "ckpt_end.pt").exists()
            and (ckpt_dir / "ckpt_best_auroc.pt").exists()
        ):
            if is_main:
                print(f"[{log_prefix}] already trained, skipping", flush=True)
            return 0

        seed = int(params["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        clean_rows = load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
        train_rows = [r for r in clean_rows if r["split"] == "train_mc"]
        train_pairs = build_clean_mixed_pairs(train_rows)
        if args.smoke:
            train_pairs = train_pairs[: int(params["smoke_train_pairs"])]

        all_eval = load_clean_gate2_eval_datasets(
            cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"])
        )
        eval_datasets = {k: all_eval[k] for k in DIAG_EVAL_SPLITS}

        tok = load_fast_tokenizer(ms["model_path"])
        pad_token_id = resolve_pad_token_id(tok, ms["model_path"])
        max_train_tokens = int(params.get("max_train_tokens", 4096))
        max_train_bs = int(params.get("max_train_bs", 4))
        max_eval_tokens = int(params.get("max_eval_tokens", 6144))
        max_eval_bs = int(params.get("max_eval_bs", 8))

        train_enc_by_id: dict[str, EncodedTrace] = {}
        for r in [p for p, _ in train_pairs] + [n for _, n in train_pairs]:
            rid = str(r["id"])
            if rid not in train_enc_by_id:
                train_enc_by_id[rid] = format_and_encode_trace_templated(
                    r["prompt"], r["steps"], tok, template_mode=template_mode, max_seq_len=max_seq_len, append_eos=False
                )
        pair_items = [(train_enc_by_id[str(p["id"])], train_enc_by_id[str(n["id"])]) for p, n in train_pairs]

        eval_enc_by_id: dict[str, EncodedTrace] = {}
        for sname in DIAG_EVAL_SPLITS:
            for r in eval_datasets[sname]:
                rid = str(r["id"])
                if rid not in eval_enc_by_id:
                    eval_enc_by_id[rid] = format_and_encode_trace_templated(
                        r["prompt"], r["steps"], tok, template_mode=template_mode, max_seq_len=max_seq_len, append_eos=False
                    )

        load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
        if device.type == "cuda":
            try:
                import flash_attn  # noqa: F401
                load_kwargs["attn_implementation"] = "flash_attention_2"
            except ImportError:
                pass
        model = AutoModelForCausalLM.from_pretrained(ms["model_path"], **load_kwargs)
        hidden_size = get_hidden_size(model)
        if hasattr(model, "lm_head"):
            del model.lm_head
        if hasattr(model, "model") and hasattr(model.model, "gradient_checkpointing_enable"):
            model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        lora_cfg = ms["lora"]
        replaced, n_lora_params = inject_lora(
            model,
            target_modules=lora_cfg["target_modules"],
            r=int(lora_cfg["r"]),
            alpha=float(lora_cfg["alpha"]),
            dropout=float(lora_cfg["dropout"]),
            adapter_names=("step",),
        )
        set_active_adapter(model, "step", trainable=True)
        model.to(device)

        head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"])).to(device)
        lora_params = [p for p in model.parameters() if p.requires_grad]
        head_params = list(head.parameters())
        all_params = lora_params + head_params
        broadcast_params_cpu(all_params, world_size)

        batch_pairs = int(params["smoke_batch_pairs"] if args.smoke else params["batch_pairs"])
        total_opt_steps = int(params["smoke_opt_steps"]) if args.smoke else max(1, len(pair_items) // batch_pairs)
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        num_evals = int(params["num_evals_per_epoch"])
        eval_every = 1 if args.smoke else max(1, total_opt_steps // max(1, num_evals))
        log_every = 1 if args.smoke else int(params.get("log_every_steps", 10))
        kappa = float(params["softmin_kappa"])

        base_lr_lora = float(params["lr_lora"])
        base_lr_head = float(params["lr_head"])
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": base_lr_lora, "weight_decay": float(params["weight_decay"])},
                {"params": head_params, "lr": base_lr_head, "weight_decay": float(params["weight_decay"])},
            ]
        )

        steps_log_path = ckpt_dir / "train_steps.jsonl"
        eval_log_path = ckpt_dir / "eval_history.jsonl"
        if is_main:
            steps_log_path.write_text("", encoding="utf-8")
            eval_log_path.write_text("", encoding="utf-8")
            sample_ids = pair_items[0][0].input_ids[:6] if pair_items else []
            print(
                f"[{log_prefix}] label={bb_label} model={ms['model_path']} hidden_size={hidden_size} "
                f"lora_layers={len(replaced)} lora_params={n_lora_params:,} "
                f"attn={load_kwargs.get('attn_implementation', 'default')} "
                f"template_mode={template_mode} bos_id={tok.bos_token_id} pad_id={pad_token_id} sample_ids[:6]={sample_ids}",
                flush=True,
            )

        ev0 = evaluate_distributed(
            model, head, eval_datasets, eval_enc_by_id, kappa, device, rank, world_size,
            pad_token_id=pad_token_id, max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
        )
        best_auroc = float(ev0["val_outcome_auroc"])
        best_auroc_step = 0
        best_bce = float(ev0["val_bce"])
        best_bce_step = 0
        history: list[dict] = []
        if is_main:
            rec0 = {"opt_step": 0, "epoch_frac": 0.0, "elapsed_min": 0.0, **ev0}
            history.append(rec0)
            with eval_log_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(rec0) + "\n")
            print(
                f"[{log_prefix}] pairs={len(pair_items)} ({len(pair_items)*2} traces) "
                f"steps={total_opt_steps} batch_pairs={batch_pairs} eval_every={eval_every} "
                f"max_train_tokens={max_train_tokens} max_train_bs={max_train_bs} kappa={kappa}",
                flush=True,
            )
            print(_format_eval_log(log_prefix, 0, total_opt_steps, 0.0, ev0, " *INIT*"), flush=True)
            save_mil_ckpt(
                model, head, "step", arm, ckpt_dir / "ckpt_best_auroc.pt",
                metadata={"opt_step": 0, "backbone": args.backbone, "val_outcome_auroc": best_auroc, "val_bce": best_bce},
            )

        rng = random.Random(seed)
        pr_order: list[int] = []
        pr_ptr = 0

        def _next_pairs() -> list[tuple[EncodedTrace, EncodedTrace]]:
            nonlocal pr_order, pr_ptr
            out_p = []
            while len(out_p) < batch_pairs:
                if pr_ptr >= len(pr_order):
                    pr_order = list(range(len(pair_items)))
                    rng.shuffle(pr_order)
                    pr_ptr = 0
                take = min(batch_pairs - len(out_p), len(pr_order) - pr_ptr)
                out_p.extend(pair_items[i] for i in pr_order[pr_ptr : pr_ptr + take])
                pr_ptr += take
            return out_p

        t0 = time.time()
        max_peak_vram_gb = 0.0
        model.train()
        head.train()
        pbar = tqdm(range(1, total_opt_steps + 1), desc=log_prefix, disable=not is_main)
        for opt_step in pbar:
            t_step = time.time()
            lr_mult = _cosine_lr_mult(opt_step - 1, total_opt_steps, warmup_steps)
            cur_lr_lora = base_lr_lora * lr_mult
            cur_lr_head = base_lr_head * lr_mult
            opt.param_groups[0]["lr"] = cur_lr_lora
            opt.param_groups[1]["lr"] = cur_lr_head
            opt.zero_grad(set_to_none=True)

            pr_batch = _next_pairs()
            local_pr = [item for idx, item in enumerate(pr_batch) if (idx % world_size) == rank]
            tr_scale = float(world_size) / float(2 * len(pr_batch))

            loss_pos_sum = 0.0
            loss_neg_sum = 0.0
            n_pos_loc = 0.0
            n_neg_loc = 0.0
            tr_acc_correct = 0.0
            tr_acc_total = 0.0
            s_pos_sum = 0.0
            s_neg_sum = 0.0
            z_neg_first_sum = 0.0
            z_neg_mid_sum = 0.0
            z_neg_last_sum = 0.0
            z_neg_prof_cnt = 0.0

            if local_pr:
                tr_encs: list[EncodedTrace] = []
                tr_ys: list[float] = []
                for enc_pos, enc_neg in local_pr:
                    tr_encs.append(enc_pos)
                    tr_ys.append(1.0)
                    tr_encs.append(enc_neg)
                    tr_ys.append(0.0)
                for b_idx in pack_encoded_batches(tr_encs, max_tokens=max_train_tokens, max_bs=max_train_bs):
                    b_res = extract_batch_step_hidden(
                        model, [tr_encs[i] for i in b_idx], device, pad_token_id=pad_token_id
                    )
                    batch_loss = torch.zeros((), dtype=torch.float32, device=device)
                    for i_tr, (_, s_hid, s_valid) in zip(b_idx, b_res):
                        y_val = tr_ys[i_tr]
                        vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                        out = m3_softmin_forward_and_loss(head, s_hid, y_val, valid_mask=vmask, kappa=kappa)
                        batch_loss = batch_loss + out["loss"] * tr_scale

                        l_val = float(out["loss"].detach().item())
                        s_val = float(out["bag_logit"].detach().item())
                        z_det = out["step_logits"].detach().float()
                        z_v = z_det[vmask] if bool(vmask.any().item()) else z_det
                        tr_acc_total += 1.0
                        if y_val > 0.5:
                            loss_pos_sum += l_val
                            n_pos_loc += 1.0
                            s_pos_sum += s_val
                            tr_acc_correct += float(s_val >= 0.0)
                        else:
                            loss_neg_sum += l_val
                            n_neg_loc += 1.0
                            s_neg_sum += s_val
                            tr_acc_correct += float(s_val < 0.0)
                            if z_v.numel() >= 3:
                                z_neg_first_sum += float(z_v[0].item())
                                z_neg_mid_sum += float(z_v[1:-1].mean().item())
                                z_neg_last_sum += float(z_v[-1].item())
                                z_neg_prof_cnt += 1.0
                    batch_loss.backward()

            sync_gradients_cpu(all_params, world_size)
            max_gn = float(params["max_grad_norm"])
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, max_gn).item())
            opt.step()

            g = _reduce_step_stats(
                [
                    loss_pos_sum, loss_neg_sum, n_pos_loc, n_neg_loc,
                    tr_acc_correct, tr_acc_total, s_pos_sum, s_neg_sum,
                    z_neg_first_sum, z_neg_mid_sum, z_neg_last_sum, z_neg_prof_cnt,
                ],
                world_size,
            )

            if is_main:
                l_pos = g[0] / max(1.0, g[2])
                l_neg = g[1] / max(1.0, g[3])
                l_tot = 0.5 * (l_pos + l_neg)
                tr_acc = g[4] / max(1.0, g[5])
                s_pos_m = g[6] / max(1.0, g[2])
                s_neg_m = g[7] / max(1.0, g[3])
                zn_f = (g[8] / g[11]) if g[11] > 0 else float("nan")
                zn_m = (g[9] / g[11]) if g[11] > 0 else float("nan")
                zn_l = (g[10] / g[11]) if g[11] > 0 else float("nan")
                peak_vram = (
                    round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
                    if device.type == "cuda"
                    else 0.0
                )
                max_peak_vram_gb = max(max_peak_vram_gb, peak_vram)

                step_rec = {
                    "opt_step": opt_step,
                    "epoch_frac": round(opt_step / float(total_opt_steps), 4),
                    "elapsed_min": round((time.time() - t0) / 60.0, 3),
                    "step_sec": round(time.time() - t_step, 2),
                    "peak_vram_gb": peak_vram,
                    "lr_lora": cur_lr_lora,
                    "lr_head": cur_lr_head,
                    "grad_norm": round(grad_norm, 4),
                    "grad_clipped": int(grad_norm > max_gn),
                    "total_loss": round(l_tot, 5),
                    "bce_pos": round(l_pos, 5),
                    "bce_neg": round(l_neg, 5),
                    "bag_logit_pos": round(s_pos_m, 4),
                    "bag_logit_neg": round(s_neg_m, 4),
                    "z_neg_first": round(zn_f, 3) if math.isfinite(zn_f) else float("nan"),
                    "z_neg_mid": round(zn_m, 3) if math.isfinite(zn_m) else float("nan"),
                    "z_neg_last": round(zn_l, 3) if math.isfinite(zn_l) else float("nan"),
                    "train_outcome_acc": round(tr_acc, 4),
                }
                with steps_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(step_rec) + "\n")

                pbar.set_postfix(bce=f"{l_tot:.3f}", acc=f"{tr_acc:.2f}", vram=f"{peak_vram:.1f}G")
                if opt_step == 1 or (opt_step % log_every == 0) or opt_step == total_opt_steps:
                    print(
                        f"[{log_prefix}] step {opt_step:3d}/{total_opt_steps} ({step_rec['elapsed_min']:5.1f}m) | "
                        f"bce={l_tot:.3f} (+{l_pos:.2f}/-{l_neg:.2f}) S=({s_pos_m:+.2f}/{s_neg_m:+.2f}) "
                        f"tr_acc={tr_acc:.3f} | z_neg(f/m/l)={zn_f:+.2f}/{zn_m:+.2f}/{zn_l:+.2f} | "
                        f"gn={grad_norm:.2f} lr={cur_lr_lora:.1e} vram={peak_vram:.2f}GB",
                        flush=True,
                    )

            if (opt_step % eval_every == 0) or (opt_step == total_opt_steps):
                ev = evaluate_distributed(
                    model, head, eval_datasets, eval_enc_by_id, kappa, device, rank, world_size,
                    pad_token_id=pad_token_id, max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
                )
                elapsed_min = (time.time() - t0) / 60.0
                val_auc = float(ev["val_outcome_auroc"])
                val_bce = float(ev["val_bce"])
                improved_auroc = val_auc > best_auroc
                if improved_auroc:
                    best_auroc = val_auc
                    best_auroc_step = opt_step
                    if is_main:
                        save_mil_ckpt(
                            model, head, "step", arm, ckpt_dir / "ckpt_best_auroc.pt",
                            metadata={"opt_step": opt_step, "backbone": args.backbone, "val_outcome_auroc": val_auc, "val_bce": val_bce},
                        )
                if val_bce < best_bce:
                    best_bce = val_bce
                    best_bce_step = opt_step
                if opt_step == total_opt_steps and is_main:
                    save_mil_ckpt(
                        model, head, "step", arm, ckpt_dir / "ckpt_end.pt",
                        metadata={"opt_step": opt_step, "backbone": args.backbone, "val_outcome_auroc": val_auc, "val_bce": val_bce},
                    )
                if is_main:
                    rec = {
                        "opt_step": opt_step,
                        "epoch_frac": round(opt_step / float(total_opt_steps), 4),
                        "elapsed_min": round(elapsed_min, 3),
                        **ev,
                    }
                    history.append(rec)
                    with eval_log_path.open("a", encoding="utf-8") as ef:
                        ef.write(json.dumps(rec) + "\n")
                    tag = " *BEST_AUROC*" if improved_auroc else ""
                    print(_format_eval_log(log_prefix, opt_step, total_opt_steps, elapsed_min, ev, tag), flush=True)
                model.train()
                head.train()

        if is_main:
            summary = {
                "backbone": args.backbone,
                "label": bb_label,
                "template_mode": template_mode,
                "bos_token_id": tok.bos_token_id,
                "pad_token_id": pad_token_id,
                "arm": arm,
                "model_path": ms["model_path"],
                "hidden_size": hidden_size,
                "lora_layers": len(replaced),
                "lora_params": n_lora_params,
                "smoke": args.smoke,
                "seed": seed,
                "n_train_pairs": len(pair_items),
                "n_train_traces": len(pair_items) * 2,
                "n_val_traces": len(eval_datasets["actprm_clean_val"]),
                "total_opt_steps": total_opt_steps,
                "best_auroc_step": best_auroc_step,
                "best_val_auroc": best_auroc,
                "best_bce_step": best_bce_step,
                "best_val_bce": best_bce,
                "peak_vram_gb": max_peak_vram_gb,
                "elapsed_min": (time.time() - t0) / 60.0,
                "train_steps_log": str(steps_log_path),
                "eval_history_log": str(eval_log_path),
                "history": history,
            }
            (ckpt_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        cleanup_distributed(world_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
