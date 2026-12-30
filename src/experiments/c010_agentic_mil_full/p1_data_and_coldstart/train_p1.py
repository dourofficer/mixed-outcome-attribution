"""C010 Pillar 1 single-GPU training and half-epoch evaluation runner (`p1_data_and_coldstart`).

Inputs
    --config    resolved YAML config (written by src.utils.config)
    --out-dir   experiment output root (assets/experiments/c010_agentic_mil_full/p1_data_and_coldstart[/smoke])
    --arm       one of {m1_cold_mixed, m1_warm_mixed, m1_cold_disjoint,
                        cap_cold_mixed, cap_warm_mixed, cap_cold_disjoint}
    --smoke     fast end-to-end verification (16 train / 8 val / 4 OOD traces, 1 epoch w/ 2 half-epoch evals)

Outputs
    <out>/arms/<arm>/checkpoints/ckpt_ep{tag}.pt      half-epoch checkpoints + best-by-{val_auroc,val_pair,val_interior}
    <out>/arms/<arm>/per_trace/<tag>_<split>.jsonl    full per-trace z_t curves + prompt-anchored z_0
    <out>/arms/<arm>/eval_history.json                all half-epoch 3-metric val + full evaluate_predictions_v2 OOD metrics
    <out>/arms/<arm>/arm_results.json                 final arm summary, train log, and metadata
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.agentic_mil_engine import (  # noqa: E402
    _cosine_lr_mult,
    _get_hidden_size,
    _lora_b_mean_norm,
    _set_adaptive_grad_ckpt,
    _step_reg_loss,
    clip_decoupled_grads,
    forward_mil_bag,
    load_c009_ckpt,
    pool_hidden_from_sequence,
    save_c009_ckpt,
    scatter_encoded_scores_to_full_trace,
)
from src.utils.agentic_v2 import AgenticEncodedTrace, format_and_encode_agentic_v2  # noqa: E402
from src.utils.gen_ab_lora import inject_lora, set_active_adapter  # noqa: E402
from src.utils.mil_train_eval import patch_triton_hopper_workaround  # noqa: E402
from src.utils.outcome_core import binary_auroc  # noqa: E402
from src.utils.standardize_v2 import evaluate_predictions_v2  # noqa: E402
from src.utils.step_value_lora import StepValueHead, get_backbone  # noqa: E402


ADAPTER_NAME = "c010_p1_mil"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def assign_epoch_view(task_id: str, epoch: int) -> str:
    """Deterministic per-task 50/50 Captain dual-view schedule flipped every epoch.

    Guarantees:
      1. Exact 50/50 balance across tasks in every epoch.
      2. Every task flips between 'ww_ag_view' and 'te_cap_view' on consecutive epochs.
      3. All sibling trajectories sharing task_id receive the identical view within an epoch.
    """
    h = int(hashlib.sha1(str(task_id).encode("utf-8")).hexdigest()[:8], 16)
    return "ww_ag_view" if ((h + int(epoch)) % 2 == 0) else "te_cap_view"


def build_p1_epoch_batches(
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int = 16,
    seed: int = 101,
    epoch: int = 0,
) -> list[list[int]]:
    """Build deterministic 50/50 pass/fail balanced mini-batches for pure bag-level MIL (lambda_prefix=0)."""
    half = max(1, int(batch_size) // 2)
    pos = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 1]
    neg = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 0]
    rng = random.Random(int(seed) + 1009 * int(epoch))
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_batches = min(len(pos), len(neg)) // half
    batches: list[list[int]] = []
    for b in range(n_batches):
        batches.append(pos[b * half : (b + 1) * half] + neg[b * half : (b + 1) * half])
    return batches


def _bottomk_mean_np(vals: Sequence[float], k: int) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    kp = min(max(1, int(k)), int(arr.size))
    return float(np.mean(np.sort(arr)[:kp]))


def evaluate_val_three_metrics(
    scored_val: Sequence[dict[str, Any]],
    *,
    topk: int = 3,
    interior_trim: int = 2,
) -> dict[str, Any]:
    """Compute the three outcome-only Pillar 1 validation metrics + anti-drift diagnostics.

    Metrics:
      1. val_auroc          : global binary outcome AUROC of bag_logit (Bottom-k Mean, full trace)
      2. val_pair_acc       : same-task sibling accuracy P(bag(pass) > bag(fail) | same task_id)
      3. val_interior_auroc : binary outcome AUROC of Bottom-k Mean on z[:-interior_trim] (penalizes terminal collapse)
    """
    if not scored_val:
        return {"n_val": 0}

    y_true = np.asarray([int(r["outcome_y"]) for r in scored_val], dtype=np.int64)
    bag_logits = np.asarray([float(r["bag_logit"]) for r in scored_val], dtype=np.float64)
    val_auroc = float(binary_auroc(y_true, bag_logits))

    # Stable BCE
    bce_vals = [
        max(float(s), 0.0) - float(s) * int(y) + math.log1p(math.exp(-abs(float(s))))
        for y, s in zip(y_true, bag_logits)
    ]

    # Compute interior bag logit (excluding last `interior_trim` scoreable steps when length permits)
    int_logits_list: list[float] = []
    pos_fp_steps: list[float] = []
    pos_min_zs: list[float] = []
    int_minus_last: list[float] = []
    fail_min_relpos: list[float] = []

    by_task_full: dict[str, tuple[list[float], list[float]]] = collections.defaultdict(lambda: ([], []))
    by_task_int: dict[str, tuple[list[float], list[float]]] = collections.defaultdict(lambda: ([], []))

    for r in scored_val:
        yi = int(r["outcome_y"])
        tid = str(r["task_id"])
        z_all = r["step_logits"]
        mask = r.get("scoreable_mask")
        z_s = [float(z) for z, m in zip(z_all, mask) if m] if mask is not None else [float(z) for z in z_all]
        if not z_s:
            z_s = [0.0]

        if len(z_s) > interior_trim + 1:
            z_int = z_s[:-interior_trim]
        elif len(z_s) > 1:
            z_int = z_s[:-1]
        else:
            z_int = z_s
        int_bag = _bottomk_mean_np(z_int, topk)
        int_logits_list.append(int_bag)

        slot = 0 if yi == 1 else 1
        by_task_full[tid][slot].append(float(r["bag_logit"]))
        by_task_int[tid][slot].append(int_bag)

        if yi == 1:
            pos_fp_steps.extend(1.0 if z < 0.0 else 0.0 for z in z_s)
            pos_min_zs.append(min(z_s))
        else:
            if len(z_s) > 1:
                fail_min_relpos.append(int(np.argmin(z_s)) / float(len(z_s) - 1))
        if len(z_s) >= 3:
            int_minus_last.append(float(np.mean(z_s[:-1]) - z_s[-1]))

    int_logits = np.asarray(int_logits_list, dtype=np.float64)
    val_interior_auroc = float(binary_auroc(y_true, int_logits))

    def _pair_stats(by_t: dict[str, tuple[list[float], list[float]]]) -> tuple[float, float]:
        hits: list[float] = []
        gaps: list[float] = []
        for ps, fs in by_t.values():
            for sp in ps:
                for sf in fs:
                    hits.append(1.0 if sp > sf else (0.5 if sp == sf else 0.0))
                    gaps.append(sp - sf)
        if not hits:
            return float("nan"), float("nan")
        return float(np.mean(hits)), float(np.mean(gaps))

    pair_acc, pair_gap = _pair_stats(by_task_full)
    int_pair_acc, _ = _pair_stats(by_task_int)
    composite = 0.5 * val_auroc + 0.5 * (pair_acc if math.isfinite(pair_acc) else val_auroc)

    return {
        "n_val": int(len(scored_val)),
        "val_auroc": round(val_auroc, 5),
        "val_pair_acc": round(pair_acc, 5) if math.isfinite(pair_acc) else float("nan"),
        "val_interior_auroc": round(val_interior_auroc, 5),
        "val_interior_pair_acc": round(int_pair_acc, 5) if math.isfinite(int_pair_acc) else float("nan"),
        "val_composite": round(composite, 5),
        "val_bce": round(float(np.mean(bce_vals)), 5),
        "val_pair_gap": round(pair_gap, 4) if math.isfinite(pair_gap) else float("nan"),
        "pos_fp": round(float(np.mean(pos_fp_steps)), 4) if pos_fp_steps else float("nan"),
        "pos_min_z_med": round(float(np.median(pos_min_zs)), 4) if pos_min_zs else float("nan"),
        "interior_minus_last_z": round(float(np.mean(int_minus_last)), 4) if int_minus_last else float("nan"),
        "fail_min_relpos_mean": round(float(np.mean(fail_min_relpos)), 4) if fail_min_relpos else float("nan"),
    }


def extract_step_and_prompt_hidden(
    model: nn.Module,
    encoded: AgenticEncodedTrace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    """Run one single causal forward pass and return (step_hidden [T, H], prompt_hidden [1, H], step_valid)."""
    ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    backbone = get_backbone(model)
    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    h_seq = hidden[0]
    step_h, step_valid = pool_hidden_from_sequence(h_seq, encoded, "last_token", token_pooler=None)
    p_pos = min(max(0, int(encoded.prompt_len) - 1), int(h_seq.shape[0]) - 1)
    prompt_h = h_seq[p_pos : p_pos + 1]
    return step_h, prompt_h, step_valid


@torch.no_grad()
def score_split_with_z0(
    model: nn.Module,
    head: nn.Module,
    rows: Sequence[dict[str, Any]],
    encoded_list: Sequence[AgenticEncodedTrace],
    device: torch.device,
    *,
    objective: str,
    topk: int,
    desc: str = "Scoring",
) -> list[dict[str, Any]]:
    """Score every trajectory in a split and return full-length z_t, prompt z_0, and bag_logit."""
    model.eval()
    head.eval()
    scored: list[dict[str, Any]] = []
    for r, enc in tqdm(zip(rows, encoded_list), total=len(rows), desc=desc, leave=False):
        step_h, prompt_h, step_valid = extract_step_and_prompt_hidden(model, enc, device)
        valid_t = torch.tensor(
            [bool(v and sc) for v, sc in zip(step_valid, enc.scoreable_mask)],
            dtype=torch.bool,
            device=device,
        )
        out = forward_mil_bag(head, step_h, objective=objective, kappa=1.0, topk=topk, topk_frac=0.0, valid_mask=valid_t)
        z_enc = out["step_logits"].detach().float().cpu().tolist()
        bag_logit = float(out["bag_logit"].detach().float().item())
        z0 = float(head(prompt_h).detach().float().squeeze().item())

        n_steps = len(r["steps"])
        z_full = scatter_encoded_scores_to_full_trace(z_enc, enc.orig_step_indices, n_steps, fill_value=0.0)
        kept_orig = set(enc.orig_step_indices)
        eff_mask = [
            bool((i in kept_orig) and (str(st.get("agent") or "").strip().lower() not in ("user", "human")))
            for i, st in enumerate(r["steps"])
        ]
        rec: dict[str, Any] = {
            "id": str(r["id"]),
            "task_id": str(r.get("task_id") or r["id"]),
            "source": str(r.get("source") or r.get("split") or "unknown"),
            "outcome_y": int(r.get("outcome_y", 0)),
            "bag_logit": bag_logit,
            "z0": z0,
            "step_logits": z_full,
            "scoreable_mask": eff_mask,
            "truncated": bool(enc.truncated),
            "n_tokens": len(enc.input_ids),
        }
        if "gt_orig" in r:
            rec["gt_orig"] = int(r["gt_orig"])
        scored.append(rec)
    return scored


def _encode_rows(
    rows: Sequence[dict[str, Any]],
    tok,
    *,
    max_seq_len: int,
    trunc_cfg: dict[str, Any],
) -> list[AgenticEncodedTrace]:
    return [
        format_and_encode_agentic_v2(
            str(r.get("prompt") or ""),
            r["steps"],
            tok,
            max_seq_len=max_seq_len,
            obs_max_tokens=int(trunc_cfg["obs_max_tokens"]),
            reason_max_tokens=int(trunc_cfg["reason_max_tokens"]),
            head_ratio=float(trunc_cfg.get("head_ratio", 0.6)),
            obs_agents=list(trunc_cfg["obs_agents"]),
            dynamic_shrink_to_fit=bool(trunc_cfg.get("dynamic_shrink_to_fit", True)),
            drop_leading_user_step=True,
            drop_final_answer_turn=False,
            use_canonical_agents=False,
            strip_terminate=False,
            append_eos=False,
        )
        for r in rows
    ]


def _load_warm_start(model: nn.Module, head: nn.Module, ws_path: Path) -> None:
    """Load C005 math Soft-Min MIL checkpoint cleanly into ADAPTER_NAME via load_c009_ckpt."""
    if not ws_path.exists():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {ws_path}")
    load_c009_ckpt(model, head, None, ADAPTER_NAME, ws_path, strict_head=True)
    set_active_adapter(model, ADAPTER_NAME, trainable=True)


def run_arm(cfg: dict[str, Any], out_dir: Path, arm_name: str, *, smoke: bool = False) -> dict[str, Any]:
    patch_triton_hopper_workaround()
    params = cfg["params"]
    arm_cfg = params["arms"][arm_name]
    sys_key = str(arm_cfg["system_key"])
    subset_name = str(arm_cfg["subset"])
    warm_start = bool(arm_cfg["warm_start"])
    lr_lora = float(arm_cfg["lr_lora"])
    lr_head = float(arm_cfg["lr_head"])

    model_cfg = cfg["setup"]["model"]["content"]
    trunc_cfg = model_cfg["step_truncation"]
    lora_cfg = model_cfg["lora"]
    ds_by_id = {entry["id"]: entry["content"] for entry in cfg["setup"]["dataset"]}
    ds_by_sys = {str(entry["content"].get("system") or ""): entry["content"] for entry in cfg["setup"]["dataset"]}
    eval_cfg = ds_by_id["agentic_eval_benchmarks_v2"]
    sys_ds_cfg = ds_by_sys["captain_agent"] if sys_key == "captain" else ds_by_sys["magentic_one"]
    dual_view = bool(sys_ds_cfg["dual_view"])
    eval_split_names = list(sys_ds_cfg["eval_splits"])

    train_seed = int(params["train_seed"])
    random.seed(train_seed)
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    prep_dir = out_dir / "prepared" / sys_key
    eval_dir = REPO / eval_cfg["output_dir"]

    # 1. Load prepared training & validation data (dual-view for Captain, standard for M1)
    if dual_view:
        train_views = {
            "ww_ag_view": _read_jsonl(prep_dir / f"{subset_name}_ww_ag_view.jsonl"),
            "te_cap_view": _read_jsonl(prep_dir / f"{subset_name}_te_cap_view.jsonl"),
        }
        val_views = {
            "ww_ag_view": _read_jsonl(prep_dir / "val_mixed_clean_ww_ag_view.jsonl"),
            "te_cap_view": _read_jsonl(prep_dir / "val_mixed_clean_te_cap_view.jsonl"),
        }
        base_train_rows = train_views["ww_ag_view"]
    else:
        train_views = {"standard": _read_jsonl(prep_dir / f"{subset_name}.jsonl")}
        val_views = {"standard": _read_jsonl(prep_dir / "val_mixed_clean.jsonl")}
        base_train_rows = train_views["standard"]

    ood_raw: dict[str, list[dict[str, Any]]] = {}
    for sp in eval_split_names:
        rows_sp = _read_jsonl(eval_dir / f"{sp}.jsonl")
        ood_raw[sp] = rows_sp[:4] if smoke else rows_sp

    # 2. Pre-tokenize all splits once
    model_path = str(model_cfg["model_path"])
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tr_max_len = int(model_cfg["max_seq_len"])
    ev_max_len = int(model_cfg["eval_max_seq_len"])

    t0 = time.time()
    train_enc_by_view = {
        vn: _encode_rows(vrows, tok, max_seq_len=tr_max_len, trunc_cfg=trunc_cfg)
        for vn, vrows in train_views.items()
    }
    val_enc_by_view = {
        vn: _encode_rows(vrows, tok, max_seq_len=ev_max_len, trunc_cfg=trunc_cfg)
        for vn, vrows in val_views.items()
    }
    ood_enc = {
        sp: _encode_rows(rows_sp, tok, max_seq_len=ev_max_len, trunc_cfg=trunc_cfg)
        for sp, rows_sp in ood_raw.items()
    }
    first_enc = next(iter(train_enc_by_view.values()))
    tr_lens = [len(e.input_ids) for e in first_enc]
    print(
        f"[{arm_name}] Tokenized N={len(base_train_rows)} (views={list(train_views.keys())}, "
        f"med={int(np.median(tr_lens))} p95={int(np.percentile(tr_lens, 95))} max={max(tr_lens)} toks) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 3. Load Qwen3.5-9B bf16 backbone (no lm_head) + fresh LoRA + StepValueHead
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    if hasattr(model, "lm_head"):
        model.lm_head = nn.Identity()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone_layers = getattr(get_backbone(model), "layers", None)
    use_adaptive_gc = bool(params.get("adaptive_grad_ckpt", True)) and torch.cuda.is_available() and (
        torch.cuda.get_device_properties(device).total_memory >= 70 * (1024**3)
    )

    inject_lora(
        model,
        target_modules=list(lora_cfg["target_modules"]),
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
        adapter_names=[ADAPTER_NAME],
    )
    set_active_adapter(model, ADAPTER_NAME, trainable=True)
    model.to(device)

    hidden_size = _get_hidden_size(model)
    head = StepValueHead(hidden_size, init_bias=0.0).to(device)

    if warm_start:
        ws_path = REPO / str(params["c005_warm_start_ckpt"])
        _load_warm_start(model, head, ws_path)
        print(
            f"[{arm_name}] Warm-started from {ws_path.name} (lora_b_norm={_lora_b_mean_norm(model, ADAPTER_NAME):.4f})",
            flush=True,
        )
    else:
        print(
            f"[{arm_name}] Cold-start initialized (lora_b_norm={_lora_b_mean_norm(model, ADAPTER_NAME):.4f})",
            flush=True,
        )

    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(head.parameters())
    if not lora_params:
        raise RuntimeError("No trainable LoRA parameters found!")

    # 4. Epoch schedule & optimizer
    n_epochs = 1 if smoke else int(params["num_epochs"])
    eff_bs = 4 if smoke else int(params["batch_size"])
    epoch_batches = [
        build_p1_epoch_batches(base_train_rows, batch_size=eff_bs, seed=train_seed, epoch=ep)
        for ep in range(n_epochs)
    ]
    total_steps = sum(len(b) for b in epoch_batches)
    warmup_steps = max(1, int(round(total_steps * float(params["warmup_ratio"]))))
    objective = str(params["objective"])
    topk = int(params["topk"])
    interior_trim = int(params.get("interior_trim_steps", 2))
    pass_var_w = float(params["pass_var_weight"])
    logit_l2_w = float(params["logit_l2_weight"])
    max_grad_norm = float(params["max_grad_norm"])

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": float(params["weight_decay"])},
            {"params": head_params, "lr": lr_head, "weight_decay": float(params["weight_decay"])},
        ],
        fused=torch.cuda.is_available(),
    )

    arm_dir = out_dir / "arms" / arm_name
    ckpt_dir = arm_dir / "checkpoints"
    pt_dir = arm_dir / "per_trace"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pt_dir.mkdir(parents=True, exist_ok=True)

    # Helper to evaluate one checkpoint tag on val_mixed_clean (3 metrics) + OOD eval_suite_v2
    def _eval_and_record(tag: str, step_num: int, epoch_f: float, *, save_per_trace: bool) -> dict[str, Any]:
        if dual_view:
            # Score both Captain views on val_mixed_clean and pool for overall 3-metric val
            val_scored_all: list[dict[str, Any]] = []
            val_by_v: dict[str, Any] = {}
            for vn in ("ww_ag_view", "te_cap_view"):
                sc_v = score_split_with_z0(
                    model, head, val_views[vn], val_enc_by_view[vn], device,
                    objective=objective, topk=topk, desc=f"[{arm_name}] val {tag} {vn}",
                )
                val_by_v[vn] = evaluate_val_three_metrics(sc_v, topk=topk, interior_trim=interior_trim)
                val_scored_all.extend(sc_v)
            val_m = evaluate_val_three_metrics(val_scored_all, topk=topk, interior_trim=interior_trim)
            val_m["per_view"] = val_by_v
        else:
            sc_v = score_split_with_z0(
                model, head, val_views["standard"], val_enc_by_view["standard"], device,
                objective=objective, topk=topk, desc=f"[{arm_name}] val {tag}",
            )
            val_m = evaluate_val_three_metrics(sc_v, topk=topk, interior_trim=interior_trim)

        ood_metrics: dict[str, Any] = {}
        for sp in eval_split_names:
            sc_sp = score_split_with_z0(
                model, head, ood_raw[sp], ood_enc[sp], device,
                objective=objective, topk=topk, desc=f"[{arm_name}] {sp} {tag}",
            )
            z_map = {x["id"]: x["step_logits"] for x in sc_sp}
            z0_map = {x["id"]: float(x["z0"]) for x in sc_sp}
            ood_metrics[sp] = evaluate_predictions_v2(ood_raw[sp], z_map, z0_by_id=z0_map, exclude_recast_ids=False)
            if sp == "ww_ag":
                ood_metrics["ww_ag_recast124"] = evaluate_predictions_v2(
                    ood_raw[sp], z_map, z0_by_id=z0_map, exclude_recast_ids=True
                )
            if save_per_trace:
                _write_jsonl(
                    [
                        {"id": x["id"], "gt_orig": x.get("gt_orig", -1), "z0": x["z0"], "z": x["step_logits"]}
                        for x in sc_sp
                    ],
                    pt_dir / f"{tag}_{sp}.jsonl",
                )

        # Print compact status line
        ood_str = " | ".join(
            f"{sp} ld0={100.0 * ood_metrics[sp]['readouts']['logit_drop_z0']['top1']:.2f}%"
            f"(ld={100.0 * ood_metrics[sp]['readouts']['logit_drop']['top1']:.2f}%,"
            f"last={100.0 * ood_metrics[sp]['readouts']['logit_drop_z0']['health']['pred_last_rate']:.0f}%)"
            for sp in eval_split_names
        )
        print(
            f"[{arm_name}] {tag} (step={step_num}, ep={epoch_f:.1f}) | "
            f"val_auroc={val_m['val_auroc']:.4f} pair={val_m['val_pair_acc']:.4f} int={val_m['val_interior_auroc']:.4f} | "
            f"{ood_str}",
            flush=True,
        )
        return {"tag": tag, "step": step_num, "epoch": round(epoch_f, 2), "val": val_m, "ood": ood_metrics}

    eval_history: list[dict[str, Any]] = []
    train_log: list[dict[str, Any]] = []
    best_scores = {"val_auroc": -1.0, "val_pair_acc": -1.0, "val_interior_auroc": -1.0}
    best_tags = {"val_auroc": "ep0.0", "val_pair_acc": "ep0.0", "val_interior_auroc": "ep0.0"}
    resume_step = 0

    eh_path = arm_dir / "eval_history.json"
    if eh_path.is_file():
        prev_eh = json.loads(eh_path.read_text(encoding="utf-8"))
        if prev_eh and int(prev_eh[-1].get("step", 0)) > 0:
            last_rec = prev_eh[-1]
            last_ckpt = ckpt_dir / f"ckpt_{last_rec['tag']}.pt"
            if last_ckpt.is_file():
                eval_history = list(prev_eh)
                resume_step = int(last_rec["step"])
                load_c009_ckpt(model, head, None, ADAPTER_NAME, last_ckpt, strict_head=True)
                set_active_adapter(model, ADAPTER_NAME, trainable=True)
                for rec_prev in eval_history:
                    if float(rec_prev.get("epoch", 0.0)) <= 0.0:
                        continue
                    for mk in ("val_auroc", "val_pair_acc", "val_interior_auroc"):
                        sv = float(rec_prev.get("val", {}).get(mk, float("nan")))
                        if math.isfinite(sv) and sv > best_scores[mk]:
                            best_scores[mk] = sv
                            best_tags[mk] = str(rec_prev["tag"])
                opt_path = ckpt_dir / "resume_opt.pt"
                if opt_path.is_file():
                    opt_state = torch.load(opt_path, map_location="cpu", weights_only=False)
                    if int(opt_state.get("step", -1)) == resume_step:
                        optimizer.load_state_dict(opt_state["optimizer_state_dict"])
                        train_log = list(opt_state.get("train_log") or [])
                print(
                    f"[{arm_name}] Resuming from {last_ckpt.name} (step={resume_step}/{total_steps}, "
                    f"ep={last_rec['epoch']:.1f}, opt_restored={bool(train_log)}, best={best_tags})",
                    flush=True,
                )

    if resume_step == 0:
        # Evaluate ep0.0 init
        h0 = _eval_and_record("ep0.0", 0, 0.0, save_per_trace=False)
        eval_history.append(h0)
        save_c009_ckpt(model, head, None, ADAPTER_NAME, ckpt_dir / "ckpt_ep0.0.pt", metadata={"step": 0, "epoch": 0.0, "val": h0["val"]})

    global_step = 0
    t_train_start = time.time()
    peak_vram_gb = 0.0

    for ep_idx, batches in enumerate(epoch_batches):
        steps_in_ep = len(batches)
        mid_step_in_ep = max(1, steps_in_ep // 2)

        if global_step + steps_in_ep <= resume_step:
            global_step += steps_in_ep
            continue

        # Scheduled Captain dual-view: deterministic per-task 50/50 view assignment flipped each epoch
        if dual_view:
            ep_view_for_idx = [assign_epoch_view(str(r["task_id"]), ep_idx) for r in base_train_rows]
            n_ww = sum(1 for v in ep_view_for_idx if v == "ww_ag_view")
            print(
                f"[{arm_name}] Epoch {ep_idx + 1}/{n_epochs} dual-view schedule: ww_ag={n_ww}, te_cap={len(ep_view_for_idx) - n_ww}",
                flush=True,
            )
        else:
            ep_view_for_idx = ["standard"] * len(base_train_rows)

        model.train()
        head.train()
        pbar = tqdm(enumerate(batches, start=1), total=steps_in_ep, desc=f"[{arm_name}] ep{ep_idx + 1}/{n_epochs}", leave=True)

        for b_in_ep, batch in pbar:
            if global_step < resume_step:
                global_step += 1
                continue
            lr_mult = _cosine_lr_mult(global_step, total_steps, warmup_steps)
            optimizer.param_groups[0]["lr"] = lr_lora * lr_mult
            optimizer.param_groups[1]["lr"] = lr_head * lr_mult
            optimizer.zero_grad(set_to_none=True)

            inv_n = 1.0 / float(len(batch))
            batch_bce_sum = 0.0
            n_correct = 0

            for idx_i in batch:
                vn = ep_view_for_idx[idx_i]
                r_i = train_views[vn][idx_i]
                enc_i = train_enc_by_view[vn][idx_i]
                y_val = float(int(r_i["outcome_y"]))

                _set_adaptive_grad_ckpt(backbone_layers, len(enc_i.input_ids), enabled=use_adaptive_gc)
                hi, _, vi = extract_step_and_prompt_hidden(model, enc_i, device)
                mi = torch.tensor([bool(v and sc) for v, sc in zip(vi, enc_i.scoreable_mask)], dtype=torch.bool, device=device)
                out_i = forward_mil_bag(head, hi, objective=objective, kappa=1.0, topk=topk, topk_frac=0.0, valid_mask=mi)
                bce_i = F.binary_cross_entropy_with_logits(
                    out_i["bag_logit"], torch.tensor(y_val, dtype=torch.float32, device=device)
                )
                reg_i = _step_reg_loss(
                    out_i["step_logits"],
                    mi,
                    is_pass=(y_val > 0.5),
                    logit_l2_weight=logit_l2_w,
                    pass_var_weight=pass_var_w,
                )
                ((bce_i + reg_i) * inv_n).backward()
                batch_bce_sum += float(bce_i.item())
                n_correct += int((float(out_i["bag_logit"].item()) > 0.0) == (y_val > 0.5))

            gn_lora, gn_head = clip_decoupled_grads(lora_params, head_params, max_grad_norm)
            optimizer.step()
            global_step += 1

            if torch.cuda.is_available():
                peak_vram_gb = max(peak_vram_gb, float(torch.cuda.max_memory_allocated(device) / (1024**3)))

            step_bce = batch_bce_sum * inv_n
            step_acc = n_correct / float(len(batch))
            train_log.append(
                {
                    "step": global_step,
                    "epoch": round(ep_idx + b_in_ep / float(steps_in_ep), 4),
                    "bce": round(step_bce, 5),
                    "acc05": round(step_acc, 4),
                    "gn_lora": round(gn_lora, 4),
                    "gn_head": round(gn_head, 4),
                    "lr_lora": round(lr_lora * lr_mult, 8),
                }
            )
            pbar.set_postfix(bce=f"{step_bce:.3f}", acc=f"{step_acc:.2f}", gL=f"{gn_lora:.2f}", gH=f"{gn_head:.2f}")

            # Half-epoch and full-epoch evaluation & checkpointing
            is_mid = (b_in_ep == mid_step_in_ep) and (b_in_ep < steps_in_ep)
            is_end = b_in_ep == steps_in_ep
            if is_mid or is_end:
                ep_val = (ep_idx + 0.5) if is_mid else float(ep_idx + 1)
                tag = f"ep{ep_val:.1f}"
                rec_h = _eval_and_record(tag, global_step, ep_val, save_per_trace=is_end)
                eval_history.append(rec_h)
                save_c009_ckpt(
                    model, head, None, ADAPTER_NAME, ckpt_dir / f"ckpt_{tag}.pt",
                    metadata={"step": global_step, "epoch": ep_val, "val": rec_h["val"]},
                )
                for mk, fname in (
                    ("val_auroc", "ckpt_best_val_auroc.pt"),
                    ("val_pair_acc", "ckpt_best_val_pair.pt"),
                    ("val_interior_auroc", "ckpt_best_val_interior.pt"),
                ):
                    sv = float(rec_h["val"].get(mk, float("nan")))
                    if math.isfinite(sv) and sv > best_scores[mk]:
                        best_scores[mk] = sv
                        best_tags[mk] = tag
                        save_c009_ckpt(
                            model, head, None, ADAPTER_NAME, ckpt_dir / fname,
                            metadata={"step": global_step, "epoch": ep_val, "metric": mk, "val": rec_h["val"]},
                        )
                # Write incremental eval_history and optimizer resume state after every half-epoch
                (arm_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2) + "\n", encoding="utf-8")
                torch.save(
                    {"step": global_step, "optimizer_state_dict": optimizer.state_dict(), "train_log": train_log},
                    ckpt_dir / "resume_opt.pt",
                )
                model.train()
                head.train()

    wall_min = round((time.time() - t_train_start) / 60.0, 2)
    arm_results = {
        "arm": arm_name,
        "system_key": sys_key,
        "subset": subset_name,
        "warm_start": warm_start,
        "dual_view": dual_view,
        "smoke": smoke,
        "n_train": len(base_train_rows),
        "n_epochs": n_epochs,
        "total_steps": global_step,
        "lr_lora": lr_lora,
        "lr_head": lr_head,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "wall_clock_min": wall_min,
        "best_tags": best_tags,
        "best_scores": best_scores,
        "eval_history": eval_history,
        "train_log": train_log,
    }
    (arm_dir / "arm_results.json").write_text(json.dumps(arm_results, indent=2) + "\n", encoding="utf-8")
    print(f"[{arm_name}] Done in {wall_min:.1f} min (peak VRAM {peak_vram_gb:.1f} GB); best={best_tags}", flush=True)
    return arm_results


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate one C010 Pillar 1 arm.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.arm not in cfg["params"]["arms"]:
        raise ValueError(f"Unknown arm {args.arm}; valid: {sorted(cfg['params']['arms'].keys())}")
    run_arm(cfg, args.out_dir, args.arm, smoke=args.smoke)


if __name__ == "__main__":
    main()
