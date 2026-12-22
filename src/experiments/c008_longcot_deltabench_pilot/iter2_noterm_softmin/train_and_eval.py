"""Iteration 2 (`iter2_noterm_softmin`): Symmetric Terminal/Boxed-Masked Soft-Min MIL on OpenR1-Math -> DeltaBench.

Modest targeted modification vs iter1_softmin_opt (keeping the exact converged optimization schedule):
- Symmetrically masks out terminal answer-summary steps (`t >= T - exclude_tail_steps`, default 2) and any
  step containing `\\boxed{` from the Soft-Min MIL bag pool during training on BOTH `y=1` and `y=0` traces.
- Eliminates the `-2.0` to `-3.0` logit cliff on final answer steps (`offset -2, -1`) that absorbed 4x the
  interior bag separation in iter1 and drove 35-37% last-section collapse on DeltaBench.
- Keeps full unmasked scoring on DeltaBench evaluation and logs both full and interior-masked val AUROC.

Inputs
    --config   path to config.resolved.yaml (citing frozen openr1_math_cert_12k_v2 + deltabench_v1)
    --out      output directory (assets/experiments/c008_longcot_deltabench_pilot/iter2_noterm_softmin[/smoke])
    --smoke    run tiny end-to-end training + eval smoke (2 opt steps)

Outputs
    checkpoints/ckpt_best_auroc.pt      selected on pure-Mixed OpenR1-Math val interior outcome AUROC
    checkpoints/ckpt_end.pt             end-of-training checkpoint (step 600 in full run)
    checkpoints/train_steps.jsonl       per-step training loss, grad norms, masked step frac, LoRA B norm
    checkpoints/eval_history.jsonl      mid-run val AUROC (full + interior) & DeltaBench curves
    scores/deltabench_{ckpt_best_auroc,ckpt_end}.jsonl   per-trace full unmasked paragraph validity logits
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml

from src.utils.deltabench_eval import (
    aggregate_step_logits_to_sections,
    eval_deltabench_continuous,
    load_jsonl,
    save_jsonl,
)
from src.utils.gen_ab_lora import (
    EncodedTrace,
    LoRALinear,
    format_and_encode_trace,
    inject_lora,
    set_active_adapter,
)
from src.utils.mil_objectives import mil_objective_loss, passing_trace_fp_diagnostics, softmin_lse_pool
from src.utils.mil_train_eval import patch_triton_hopper_workaround
from src.utils.outcome_core import binary_auroc
from src.utils.step_value_lora import (
    StepValueHead,
    extract_batch_step_hidden,
    load_step_value_ckpt,
    pack_encoded_batches,
    save_step_value_ckpt,
)


def _get_setup(cfg: dict[str, Any], kind: str, target_id: str | None = None) -> dict[str, Any]:
    node = cfg["setup"][kind]
    if isinstance(node, list):
        for entry in node:
            if target_id is None or entry.get("id") == target_id:
                return entry["content"]
        raise KeyError(f"Setup {kind}/{target_id} not found")
    return node["content"] if "content" in node else node


def _resolve_model_source(model_cfg: dict[str, Any]) -> str:
    mp = model_cfg.get("model_path")
    if mp and Path(str(mp)).exists():
        return str(mp)
    return str(model_cfg.get("fallback_hf_id") or mp)


def _get_hidden_size(model: nn.Module) -> int:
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


def _lora_b_mean_norm(model: nn.Module, adapter_name: str) -> float:
    norms = [
        float(m.lora_B[adapter_name].weight.detach().float().norm().item())
        for m in model.modules()
        if isinstance(m, LoRALinear) and adapter_name in m.lora_B
    ]
    return float(np.mean(norms)) if norms else 0.0


def clip_decoupled_grads(
    lora_params: Sequence[nn.Parameter],
    head_params: Sequence[nn.Parameter],
    max_grad_norm: float,
) -> tuple[float, float]:
    """Clip LoRA and StepValueHead gradient norms independently so large head grads never starve LoRA."""
    gn_lora = float(torch.nn.utils.clip_grad_norm_(lora_params, max_grad_norm).item()) if lora_params else 0.0
    gn_head = float(torch.nn.utils.clip_grad_norm_(head_params, max_grad_norm).item()) if head_params else 0.0
    return gn_lora, gn_head


def build_interior_pool_mask(
    steps: Sequence[str],
    step_valid: Sequence[bool],
    *,
    exclude_tail_steps: int = 2,
    mask_boxed: bool = True,
    min_kept_steps: int = 2,
) -> list[bool]:
    """Symmetrically mask terminal answer-summary steps and `\\boxed{` steps out of the MIL training pool.

    Strictly label-independent (`g_+ == g_-`): depends only on step texts and token validity.
    Falls back to `step_valid` if masking would leave fewer than `min_kept_steps` valid steps.
    """
    n = len(step_valid)
    base = [bool(v) for v in step_valid]
    if n <= min_kept_steps:
        return base
    mask = list(base)
    tail_cut = max(0, n - max(0, int(exclude_tail_steps)))
    for i in range(n):
        if not mask[i]:
            continue
        if i >= tail_cut:
            mask[i] = False
        elif mask_boxed and i < len(steps) and "\\boxed{" in steps[i]:
            mask[i] = False
    if sum(1 for v in mask if v) < min_kept_steps:
        return base
    return mask


def compute_sec_min_drop(z: np.ndarray, section_ranges: Sequence[Sequence[int]]) -> np.ndarray:
    """Section-level drop in minimum logit (`min_z[k-1] - min_z[k]`, with section 0 set to 0)."""
    n_steps = int(z.size)
    m = len(section_ranges)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    if n_steps == 0:
        return np.zeros(m, dtype=np.float64)
    mins = np.zeros(m, dtype=np.float64)
    for j, (sr, er) in enumerate(section_ranges):
        s_i = min(max(0, int(sr)), n_steps - 1)
        e_i = min(max(s_i + 1, int(er)), n_steps)
        mins[j] = float(np.min(z[s_i:e_i]))
    out = np.zeros(m, dtype=np.float64)
    if m > 1:
        out[1:] = mins[:-1] - mins[1:]
    return out


def build_pair_order(train_recs: Sequence[dict[str, Any]], seed: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Group flat train records into (pass_trace, fail_trace) pairs by unique pair_id and shuffle."""
    by_key: dict[str, dict[int, dict[str, Any]]] = collections.defaultdict(dict)
    for r in train_recs:
        key = str(r.get("pair_id") or r["task_id"])
        y = int(r["outcome_y"])
        if y in by_key[key]:
            raise ValueError(f"Duplicate outcome_y={y} for pair key {key}")
        by_key[key][y] = r
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for key in sorted(by_key):
        v = by_key[key]
        if 1 not in v or 0 not in v:
            raise ValueError(f"Incomplete pair for key {key}: keys={list(v.keys())}")
        pairs.append((v[1], v[0]))
    if len(pairs) * 2 != len(train_recs):
        raise ValueError(f"Expected {len(train_recs)} traces in pairs, got {len(pairs) * 2}")
    rng = random.Random(int(seed))
    rng.shuffle(pairs)
    return pairs


def save_ckpt(model: nn.Module, head: nn.Module, path: Path, meta: dict[str, Any]) -> None:
    save_step_value_ckpt(model, head, "mil", path, metadata=meta)


@torch.no_grad()
def score_encoded_split(
    model: nn.Module,
    head: nn.Module,
    records: Sequence[dict[str, Any]],
    encoded: Sequence[EncodedTrace],
    *,
    device: torch.device,
    pad_id: int,
    max_eval_tokens: int,
    max_eval_bs: int,
    kappa: float = 1.0,
    exclude_tail_steps: int = 2,
    mask_boxed: bool = True,
    desc: str = "Scoring",
) -> list[dict[str, Any]]:
    """Score a pre-tokenized split in one pass, returning full and interior-pooled bag logits."""
    model.eval()
    head.eval()
    batches = pack_encoded_batches(list(encoded), max_tokens=max_eval_tokens, max_bs=max_eval_bs)
    scored_by_idx: list[dict[str, Any] | None] = [None] * len(records)
    for idxs in tqdm(batches, desc=desc, leave=False):
        b_enc = [encoded[i] for i in idxs]
        res = extract_batch_step_hidden(model, b_enc, device, pad_token_id=pad_id)
        for bi, (_, step_h, step_valid) in zip(idxs, res):
            rec = records[bi]
            z = head(step_h).float()
            vm_full = torch.tensor(step_valid, dtype=torch.bool, device=z.device)
            bag_full = float(softmin_lse_pool(z, kappa=kappa, valid_mask=vm_full).item())
            int_mask = build_interior_pool_mask(
                rec["steps"], step_valid, exclude_tail_steps=exclude_tail_steps, mask_boxed=mask_boxed
            )
            vm_int = torch.tensor(int_mask, dtype=torch.bool, device=z.device)
            bag_int = float(softmin_lse_pool(z, kappa=kappa, valid_mask=vm_int).item())
            scored_by_idx[bi] = {
                "id": rec["id"],
                "task_id": rec.get("task_id", rec["id"]),
                "outcome_y": int(rec.get("outcome_y", 0)),
                "validity_logits": z.cpu().tolist(),
                "step_valid": [bool(v) for v in step_valid],
                "bag_logit": bag_full,
                "bag_logit_interior": bag_int,
                "truncated": bool(encoded[bi].truncated),
            }
    return [x for x in scored_by_idx if x is not None]


def eval_val_outcome(scored_val: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute validation outcome AUROC / PairAcc / BCE on both interior-pooled and full-trace bag logits."""
    y = np.array([int(r["outcome_y"]) for r in scored_val], dtype=np.int64)
    bag_full = np.array([float(r["bag_logit"]) for r in scored_val], dtype=np.float64)
    bag_int = np.array([float(r.get("bag_logit_interior", r["bag_logit"])) for r in scored_val], dtype=np.float64)

    def _stats(bag: np.ndarray, key_name: str) -> dict[str, float]:
        probs = 1.0 / (1.0 + np.exp(-np.clip(bag, -40.0, 40.0)))
        auroc = float(binary_auroc(y, bag)) if (y.sum() > 0 and y.sum() < len(y)) else float("nan")
        bce = float(F.binary_cross_entropy_with_logits(torch.tensor(bag), torch.tensor(y, dtype=torch.float64)).item())
        acc = float(np.mean((probs >= 0.5) == (y == 1)))
        by_tid: dict[str, dict[int, float]] = {}
        for r, b in zip(scored_val, bag):
            by_tid.setdefault(str(r["task_id"]), {})[int(r["outcome_y"])] = float(b)
        pair_wins = [1.0 if v[1] > v[0] else 0.0 for v in by_tid.values() if 1 in v and 0 in v]
        pair_acc = float(np.mean(pair_wins)) if pair_wins else float("nan")
        return {
            f"outcome_auroc{key_name}": auroc,
            f"pair_acc{key_name}": pair_acc,
            f"bce{key_name}": bce,
            f"outcome_acc_05{key_name}": acc,
        }

    st_int = _stats(bag_int, "_interior")
    st_full = _stats(bag_full, "")
    probs_int = 1.0 / (1.0 + np.exp(-np.clip(bag_int, -40.0, 40.0)))

    rows_for_fp = [{"id": str(r.get("id", i)), "outcome_y": int(r["outcome_y"])} for i, r in enumerate(scored_val)]
    scored_map = {str(r.get("id", i)): r for i, r in enumerate(scored_val)}
    fp = passing_trace_fp_diagnostics(rows_for_fp, scored_map)
    return {
        "n": int(len(scored_val)),
        **st_full,
        **st_int,
        "p_pass_pos_mean": float(np.mean(probs_int[y == 1])) if np.any(y == 1) else float("nan"),
        "p_pass_neg_mean": float(np.mean(probs_int[y == 0])) if np.any(y == 0) else float("nan"),
        "fp_diagnostics": fp,
    }


def eval_deltabench_scored(
    db_records: Sequence[dict[str, Any]],
    scored_db: Sequence[dict[str, Any]],
    z_thresh: float = 1.0,
) -> dict[str, Any]:
    """Evaluate DeltaBench continuous scores across official + boundary-safe + section-transition readouts."""
    agg = [
        aggregate_step_logits_to_sections(s["validity_logits"], r["section_step_ranges"], kappa=1.0)
        for r, s in zip(db_records, scored_db)
    ]
    for r, s, a in zip(db_records, scored_db, agg):
        pd = np.array(a["step"]["prob_drop"], dtype=np.float64, copy=True)
        if pd.size > 0:
            pd[0] = 0.0
        ld = np.asarray(a["step"]["logit_drop"], dtype=np.float64)
        z_arr = np.asarray(s["validity_logits"], dtype=np.float64)
        n_steps = int(pd.size)
        p_pd0 = np.zeros(len(r["section_step_ranges"]), dtype=np.float64)
        p_ld = np.zeros(len(r["section_step_ranges"]), dtype=np.float64)
        for j, (sr, er) in enumerate(r["section_step_ranges"]):
            s_i = min(max(0, int(sr)), max(0, n_steps - 1))
            e_i = min(max(s_i + 1, int(er)), n_steps)
            p_pd0[j] = float(np.max(pd[s_i:e_i]))
            p_ld[j] = float(np.max(ld[s_i:e_i]))
        a["step"]["prob_drop_no0"] = pd
        a["section"]["pool_max_prob_drop_no0"] = p_pd0
        a["section"]["pool_max_logit_drop"] = p_ld
        a["section"]["sec_min_drop"] = compute_sec_min_drop(z_arr, r["section_step_ranges"])

    out: dict[str, Any] = {}
    for sec_key, step_key in (
        ("pool_max_prob_drop", "prob_drop"),
        ("pool_max_prob_drop_no0", "prob_drop_no0"),
        ("pool_max_logit_drop", "logit_drop"),
        ("sec_min_drop", "logit_drop"),
        ("pool_neg_min_z", "neg_logit"),
        ("pool_neg_softmin_z", "neg_logit"),
        ("sec_end_prob_drop", "prob_drop"),
        ("sec_end_neg_logit", "neg_logit"),
        ("sec_min_prob_drop", "prob_drop"),
        ("pool_max_fep", "first_error_post"),
    ):
        sec_sc = [a["section"][sec_key] for a in agg]
        step_sc = [a["step"][step_key] for a in agg]
        out[sec_key] = eval_deltabench_continuous(db_records, sec_sc, step_err_scores=step_sc, z_thresh=z_thresh)
    return out


def train_and_score(
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    smoke: bool = False,
) -> None:
    ds_cfg = _get_setup(cfg, "dataset", "openr1_math_cert_12k_v2")
    db_cfg = _get_setup(cfg, "dataset", "deltabench_v1")
    model_cfg = _get_setup(cfg, "model", "qwen35_9b_lora_longcot_12k_v2")
    metric_cfg = _get_setup(cfg, "metric", "deltabench_attribution_v1")
    params = cfg["params"]

    train_path = Path(ds_cfg["train_jsonl"])
    val_path = Path(ds_cfg["val_jsonl"])
    db_path = Path(db_cfg["eval_jsonl"])
    if smoke:
        for attr_name, p in (("train", train_path), ("val", val_path), ("db", db_path)):
            sp = p.parent / "smoke" / p.name
            if sp.exists():
                if attr_name == "train":
                    train_path = sp
                elif attr_name == "val":
                    val_path = sp
                else:
                    db_path = sp

    train_recs = load_jsonl(train_path)
    val_recs = load_jsonl(val_path)
    db_recs = load_jsonl(db_path)

    ckpt_dir = out_dir / "checkpoints"
    scores_dir = out_dir / "scores"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    ckpt_end_path = ckpt_dir / "ckpt_end.pt"
    ckpt_best_path = ckpt_dir / "ckpt_best_auroc.pt"
    end_score_path = scores_dir / "deltabench_ckpt_end.jsonl"
    best_score_path = scores_dir / "deltabench_ckpt_best_auroc.jsonl"
    val_end_path = scores_dir / "val_ckpt_end.jsonl"
    val_best_path = scores_dir / "val_ckpt_best_auroc.jsonl"

    if ckpt_end_path.exists() and end_score_path.exists() and best_score_path.exists():
        print("[iter2_noterm_softmin] Checkpoints and scores already on disk; skipping training.")
        return

    seed = int(params["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    src = _resolve_model_source(model_cfg)
    tokenizer = AutoTokenizer.from_pretrained(src, use_fast=True, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else int(tokenizer.eos_token_id or 0)

    max_train_len = int(model_cfg.get("max_seq_len", 12288))
    max_eval_len = int(model_cfg.get("eval_max_seq_len", 16384))
    z_thresh = float(metric_cfg.get("zscore_threshold", 1.0))
    kappa = float(params.get("kappa", 1.0))
    exclude_tail_steps = int(params.get("exclude_tail_steps", 2))
    mask_boxed = bool(params.get("mask_boxed", True))

    pairs = build_pair_order(train_recs, seed=seed)
    if smoke:
        pairs = pairs[: int(params.get("smoke_train_pairs", 8))]
        val_recs = val_recs[: int(params.get("smoke_val_traces", 8))]
        db_recs = db_recs[: int(params.get("smoke_db_traces", 12))]

    batch_pairs = int(params["smoke_batch_pairs"]) if smoke else int(params["batch_pairs"])
    num_epochs = 1 if smoke else int(params.get("num_epochs", 3))
    steps_per_epoch = max(1, len(pairs) // batch_pairs)
    total_opt_steps = int(params["smoke_opt_steps"]) if smoke else (steps_per_epoch * num_epochs)
    warmup_steps = max(1, int(round(float(params["warmup_ratio"]) * total_opt_steps)))
    eval_every = max(1, total_opt_steps // int(params.get("num_evals_total", 8))) if not smoke else total_opt_steps
    db_eval_steps = (
        {steps_per_epoch * (ep + 1) for ep in range(num_epochs)}
        if not smoke
        else {total_opt_steps}
    )
    val_eval_steps = set(range(eval_every, total_opt_steps + 1, eval_every)) | db_eval_steps | {total_opt_steps}

    epoch_pair_schedule: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for ep in range(num_epochs):
        ep_pairs = list(pairs)
        random.Random(seed + ep).shuffle(ep_pairs)
        epoch_pair_schedule.extend(ep_pairs[: steps_per_epoch * batch_pairs])

    # Verify symmetry of terminal masking across y=1 and y=0 on train
    pos_masked, pos_tot, neg_masked, neg_tot = 0, 0, 0, 0
    for p_tr, f_tr in pairs:
        for tr, is_pos in ((p_tr, True), (f_tr, False)):
            st = tr["steps"]
            m = build_interior_pool_mask(
                st, [True] * len(st), exclude_tail_steps=exclude_tail_steps, mask_boxed=mask_boxed
            )
            n_m = sum(1 for v in m if not v)
            if is_pos:
                pos_masked += n_m
                pos_tot += len(st)
            else:
                neg_masked += n_m
                neg_tot += len(st)
    print(
        f"[iter2_noterm_softmin] pairs={len(pairs)}, num_epochs={num_epochs}, batch_pairs={batch_pairs}, "
        f"total_opt_steps={total_opt_steps}, exclude_tail_steps={exclude_tail_steps}, mask_boxed={mask_boxed}, "
        f"masked_frac(y1={pos_masked/max(1,pos_tot):.4f}, y0={neg_masked/max(1,neg_tot):.4f}), "
        f"val_eval_steps={sorted(val_eval_steps)}, db_eval_steps={sorted(db_eval_steps)}"
    )

    val_enc = [
        format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_eval_len, append_eos=False)
        for r in tqdm(val_recs, desc="Tokenizing val")
    ]
    db_enc = [
        format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_eval_len, append_eos=False)
        for r in tqdm(db_recs, desc="Tokenizing DeltaBench")
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if patch_triton_hopper_workaround():
        print("[iter2_noterm_softmin] Applied Hopper Triton 3.2.0 LinearLayout workaround.")
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "local_files_only": True}
    if torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(src, **load_kwargs)
    hidden_size = _get_hidden_size(model)
    if hasattr(model, "lm_head"):
        del model.lm_head
    if hasattr(model, "model") and hasattr(model.model, "gradient_checkpointing_enable"):
        model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = model_cfg["lora"]
    inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        adapter_names=["mil"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
    )
    lora_params = set_active_adapter(model, "mil", trainable=True)
    if len(lora_params) == 0:
        raise RuntimeError("No trainable LoRA parameters found after set_active_adapter(..., trainable=True)")
    print(f"[iter2_noterm_softmin] Trainable LoRA tensors={len(lora_params)} ({sum(p.numel() for p in lora_params):,} params)")

    head = StepValueHead(hidden_size=hidden_size, init_bias=float(params.get("init_bias", 0.0)))
    model.to(device)
    head.to(device)

    head_params = list(head.parameters())
    base_lr_lora = float(params["lr_lora"])
    base_lr_head = float(params["lr_head"])
    max_gn = float(params["max_grad_norm"])
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": base_lr_lora, "weight_decay": float(params["weight_decay"])},
            {"params": head_params, "lr": base_lr_head, "weight_decay": float(params["weight_decay"])},
        ]
    )

    max_train_tokens = int(params.get("max_train_tokens", 24576))
    max_train_bs = int(params.get("max_train_bs", 8))
    max_eval_tokens = int(params.get("max_eval_tokens", 24576))
    max_eval_bs = int(params.get("max_eval_bs", 8))

    train_log_path = ckpt_dir / "train_steps.jsonl"
    eval_log_path = ckpt_dir / "eval_history.jsonl"

    best_auroc = -1.0
    best_step = 0
    best_val_scores: list[dict[str, Any]] | None = None
    db_scores_by_step: dict[int, list[dict[str, Any]]] = {}
    t0 = time.time()

    def run_mid_eval(opt_step: int, run_db: bool) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]] | None]:
        nonlocal best_auroc, best_step, best_val_scores
        s_val = score_encoded_split(
            model, head, val_recs, val_enc,
            device=device, pad_id=pad_id,
            max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
            kappa=kappa,
            exclude_tail_steps=exclude_tail_steps,
            mask_boxed=mask_boxed,
            desc=f"Eval val@{opt_step}",
        )
        v_ev = eval_val_outcome(s_val)
        s_db: list[dict[str, Any]] | None = None
        db_summary: dict[str, Any] = {}
        if run_db:
            s_db = score_encoded_split(
                model, head, db_recs, db_enc,
                device=device, pad_id=pad_id,
                max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
                kappa=kappa,
                exclude_tail_steps=exclude_tail_steps,
                mask_boxed=mask_boxed,
                desc=f"Eval DeltaBench@{opt_step}",
            )
            db_scores_by_step[opt_step] = s_db
            db_ev = eval_deltabench_scored(db_recs, s_db, z_thresh=z_thresh)
            db_summary = {
                k: {"overall": v["overall"], "math": v.get("math", {})}
                for k, v in db_ev.items()
            }

        entry = {
            "opt_step": opt_step,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "lora_b_norm_mean": round(_lora_b_mean_norm(model, "mil"), 5),
            "val": v_ev,
            "deltabench": db_summary,
        }
        with eval_log_path.open("a", encoding="utf-8") as ef:
            ef.write(json.dumps(entry) + "\n")

        au = v_ev["outcome_auroc_interior"]
        if math.isfinite(au) and au > best_auroc and opt_step > 0:
            best_auroc = au
            best_step = opt_step
            best_val_scores = s_val
            save_ckpt(model, head, ckpt_best_path, {"opt_step": opt_step, "val_auroc_interior": au})
        return entry, s_val, s_db

    last_val_scores: list[dict[str, Any]] | None = None
    last_db_scores: list[dict[str, Any]] | None = None
    for opt_step in tqdm(range(1, total_opt_steps + 1), desc="Training Iter2 NoTerm Soft-Min"):
        step_t0 = time.time()
        mult = _cosine_lr_mult(opt_step - 1, total_opt_steps, warmup_steps)
        optimizer.param_groups[0]["lr"] = base_lr_lora * mult
        optimizer.param_groups[1]["lr"] = base_lr_head * mult

        start_p = ((opt_step - 1) * batch_pairs) % len(epoch_pair_schedule)
        step_pairs = [epoch_pair_schedule[(start_p + k) % len(epoch_pair_schedule)] for k in range(batch_pairs)]
        step_traces = []
        for p_tr, f_tr in step_pairs:
            step_traces.append(p_tr)
            step_traces.append(f_tr)

        step_enc = [
            format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_train_len, append_eos=False)
            for r in step_traces
        ]
        micro_batches = pack_encoded_batches(step_enc, max_tokens=max_train_tokens, max_bs=max_train_bs)

        model.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)

        n_total_traces = len(step_traces)
        tot_loss_val = 0.0
        pos_losses, neg_losses = [], []
        bag_pos, bag_neg = [], []
        correct_cnt = 0
        masked_steps_cnt, total_valid_steps_cnt = 0, 0

        for mb_idxs in micro_batches:
            b_enc = [step_enc[i] for i in mb_idxs]
            res = extract_batch_step_hidden(model, b_enc, device, pad_token_id=pad_id)
            mb_loss = torch.zeros((), dtype=torch.float32, device=device)
            for bi, (_, step_h, step_valid) in zip(mb_idxs, res):
                tr = step_traces[bi]
                y_val = int(tr["outcome_y"])
                z = head(step_h)
                pool_mask = build_interior_pool_mask(
                    tr["steps"],
                    step_valid,
                    exclude_tail_steps=exclude_tail_steps,
                    mask_boxed=mask_boxed,
                )
                n_val_s = sum(1 for v in step_valid if v)
                n_kept_s = sum(1 for v in pool_mask if v)
                total_valid_steps_cnt += n_val_s
                masked_steps_cnt += max(0, n_val_s - n_kept_s)
                vm = torch.tensor(pool_mask, dtype=torch.bool, device=device)
                mil_out = mil_objective_loss(
                    z, y_val, objective="softmin", kappa=kappa, valid_mask=vm
                )
                loss_i = mil_out["loss"]
                bag_i = mil_out["train_bag_logit"]
                mb_loss = mb_loss + loss_i / float(n_total_traces)
                lv = float(loss_i.detach().item())
                bv = float(bag_i.detach().item())
                tot_loss_val += lv / float(n_total_traces)
                if y_val == 1:
                    pos_losses.append(lv)
                    bag_pos.append(bv)
                    if bv >= 0.0:
                        correct_cnt += 1
                else:
                    neg_losses.append(lv)
                    bag_neg.append(bv)
                    if bv < 0.0:
                        correct_cnt += 1
            mb_loss.backward()

        gn_lora, gn_head = clip_decoupled_grads(lora_params, head_params, max_gn)
        optimizer.step()

        peak_gb = float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
        b_norm = _lora_b_mean_norm(model, "mil")
        if opt_step == 1 and b_norm <= 0.0:
            raise RuntimeError("LoRA B weights stayed 0.0 after opt_step=1; check gradient flow!")

        step_log = {
            "opt_step": opt_step,
            "epoch_frac": round(opt_step / float(total_opt_steps), 4),
            "elapsed_min": round((time.time() - t0) / 60.0, 3),
            "step_sec": round(time.time() - step_t0, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "lr_lora": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
            "grad_norm_lora": round(gn_lora, 4),
            "grad_norm_head": round(gn_head, 4),
            "lora_b_norm_mean": round(b_norm, 5),
            "masked_step_frac": round(masked_steps_cnt / float(max(1, total_valid_steps_cnt)), 4),
            "total_loss": round(tot_loss_val, 5),
            "bce_pos": round(float(np.mean(pos_losses)), 5) if pos_losses else 0.0,
            "bce_neg": round(float(np.mean(neg_losses)), 5) if neg_losses else 0.0,
            "bag_logit_pos": round(float(np.mean(bag_pos)), 4) if bag_pos else 0.0,
            "bag_logit_neg": round(float(np.mean(bag_neg)), 4) if bag_neg else 0.0,
            "train_outcome_acc": round(correct_cnt / float(n_total_traces), 4),
        }
        with train_log_path.open("a", encoding="utf-8") as tf:
            tf.write(json.dumps(step_log) + "\n")

        if opt_step in val_eval_steps:
            _, last_val_scores, maybe_db = run_mid_eval(opt_step, run_db=(opt_step in db_eval_steps))
            if maybe_db is not None:
                last_db_scores = maybe_db

    save_ckpt(model, head, ckpt_end_path, {"opt_step": total_opt_steps})
    assert last_db_scores is not None and last_val_scores is not None
    save_jsonl(last_db_scores, end_score_path)
    save_jsonl(last_val_scores, val_end_path)

    if best_val_scores is None:
        save_ckpt(model, head, ckpt_best_path, {"opt_step": total_opt_steps, "val_auroc_interior": best_auroc})
        best_step = total_opt_steps
        best_val_scores = last_val_scores
        best_db_scores = last_db_scores
    elif best_step in db_scores_by_step:
        best_db_scores = db_scores_by_step[best_step]
    else:
        print(f"[iter2_noterm_softmin] Reloading ckpt_best_auroc (step {best_step}) for DeltaBench scoring...")
        load_step_value_ckpt(model, head, "mil", ckpt_best_path)
        model.to(device)
        head.to(device)
        best_db_scores = score_encoded_split(
            model, head, db_recs, db_enc,
            device=device, pad_id=pad_id,
            max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
            kappa=kappa,
            exclude_tail_steps=exclude_tail_steps,
            mask_boxed=mask_boxed,
            desc=f"Eval DeltaBench@best({best_step})",
        )

    save_jsonl(best_db_scores, best_score_path)
    save_jsonl(best_val_scores, val_best_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_and_score(cfg, Path(args.out), smoke=args.smoke)


if __name__ == "__main__":
    main()
