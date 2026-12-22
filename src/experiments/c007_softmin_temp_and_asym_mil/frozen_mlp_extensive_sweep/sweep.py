"""Extensive strictly single-layer frozen-activation MLP sweep (C007).

Inputs
    --config   resolved config.resolved.yaml (points to cached 10-layer Qwen3.5-9B embeddings)
    --out      output directory (assets/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep)
    --smoke    run compact end-to-end smoke check into smoke/

Outputs
    <out>/runs/<run_id>.json     per-run resumable JSON (metrics at best_val & last, epoch curves, checkpoints)
    <out>/results.json           unified Stage A / Stage B1 / Stage B2 / Stage C summary + sweep upper bounds
    <out>/summary.md             advisor-ready Markdown tables comparing MLPs (best_val & last) vs LoRA & Oracles
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from src.experiments.c007_softmin_temp_and_asym_mil.frozen_mlp_extensive_sweep.models import (
    ConfigurableStepMLP,
    batched_prefix_valid_step_bce,
    batched_softmin_lse_pool,
)
from src.utils.mil_train_eval import (
    ALL_EVAL_SPLITS,
    build_block_ab_splits,
    load_clean_eval_datasets,
    summarize_eval_diagnostics,
)
from src.utils.outcome_core import binary_auroc

C005_LORA_ANCHORS: list[dict[str, Any]] = [
    {
        "label": "**Soft-Min MIL LoRA (k=1.0, Mixed)** *(C005)*",
        "supervision": "Outcome-only (Soft-Min)",
        "params": "43.3M",
        "val_auc": 0.9448,
        "actprm_s1": 0.557,
        "actprm_auc": 0.823,
        "prm_s1": 0.518,
        "prm_auc": 0.835,
        "pb_s1": 0.686,
        "pb_auc": 0.893,
        "pb_f1": 0.738,
        "ac_clean_s1": 0.553,
    },
    {
        "label": "LoRA Step-Supervised Oracle (`r1_bce_nonfirst`) *(C005)*",
        "supervision": "Step labels (BCE)",
        "params": "43.3M",
        "val_auc": 0.9498,
        "actprm_s1": 0.618,
        "actprm_auc": 0.858,
        "prm_s1": 0.577,
        "prm_auc": 0.869,
        "pb_s1": 0.714,
        "pb_auc": 0.916,
        "pb_f1": 0.785,
        "ac_clean_s1": 0.615,
    },
    {
        "label": "LoRA Step-Supervised Oracle (`r1_softmax_1oft`) *(C005)*",
        "supervision": "Step labels (1-of-T)",
        "params": "43.3M",
        "val_auc": 0.9370,
        "actprm_s1": 0.637,
        "actprm_auc": 0.857,
        "prm_s1": 0.565,
        "prm_auc": 0.858,
        "pb_s1": 0.723,
        "pb_auc": 0.915,
        "pb_f1": 0.742,
        "ac_clean_s1": 0.634,
    },
]


@dataclass(frozen=True)
class MLPRecipe:
    name: str
    group: str
    arch: str = "vanilla"
    depth: int = 2
    d_hid: int = 256
    norm: str = "layernorm"
    act: str = "gelu"
    dropout: float = 0.2
    input_dropout: float = 0.0
    lr: float = 3e-4
    weight_decay: float = 1e-2
    scheduler: str = "cosine"
    batch_size: int = 32
    input_norm: str = "zscore"
    features: str = "h_dh"
    epochs: int = 40
    kappa: float = 1.0
    init_bias: float = 0.0


def build_stage_a_recipes(default_epochs: int = 40, smoke: bool = False) -> list[MLPRecipe]:
    """Return the complete strictly single-layer MLP sweep grid on L32."""
    ep = 4 if smoke else int(default_epochs)
    if smoke:
        return [
            MLPRecipe("A00_baseline_d256_l2", "baseline", epochs=ep),
            MLPRecipe("A04_width_2048", "width", d_hid=2048, epochs=ep),
            MLPRecipe("A14_resmlp_l4_d1024", "arch", arch="resmlp", depth=4, d_hid=1024, epochs=ep),
            MLPRecipe("A17_swiglu_l2_d1024", "arch", arch="swiglu", depth=2, d_hid=1024, epochs=ep),
            MLPRecipe("A34_noreg_d1024", "reg", d_hid=1024, dropout=0.0, weight_decay=0.0, epochs=ep),
            MLPRecipe("A46_norm_l2_d512", "norm_feat", d_hid=512, input_norm="l2", epochs=ep),
            MLPRecipe("A50_feat_rich_d512", "norm_feat", d_hid=512, features="h_dh_h0_pos", epochs=ep),
        ]

    return [
        # 1. Baseline parity with frozen_layer_mlp_softmin L32
        MLPRecipe("A00_baseline_d256_l2", "baseline", epochs=ep),
        # 2. Width & parameter scaling (1M -> 50M+, exceeding LoRA 43.3M)
        MLPRecipe("A01_width_128", "width", d_hid=128, epochs=ep),
        MLPRecipe("A02_width_512", "width", d_hid=512, epochs=ep),
        MLPRecipe("A03_width_1024", "width", d_hid=1024, epochs=ep),
        MLPRecipe("A04_width_2048", "width", d_hid=2048, epochs=ep),
        MLPRecipe("A05_width_3072", "width", d_hid=3072, epochs=ep),
        MLPRecipe("A06_width_4096", "width", d_hid=4096, epochs=ep),
        # 3. Depth scaling
        MLPRecipe("A07_depth1_d256", "depth", depth=1, d_hid=256, epochs=ep),
        MLPRecipe("A08_depth1_d1024", "depth", depth=1, d_hid=1024, epochs=ep),
        MLPRecipe("A09_depth3_d512", "depth", depth=3, d_hid=512, epochs=ep),
        MLPRecipe("A10_depth4_d512", "depth", depth=4, d_hid=512, epochs=ep),
        MLPRecipe("A11_depth4_d1024", "depth", depth=4, d_hid=1024, epochs=ep),
        # 4. Modern MLP architectures: Pre-LN Residual MLP & SwiGLU MLP
        MLPRecipe("A12_resmlp_l2_d512", "arch", arch="resmlp", depth=2, d_hid=512, epochs=ep),
        MLPRecipe("A13_resmlp_l4_d512", "arch", arch="resmlp", depth=4, d_hid=512, epochs=ep),
        MLPRecipe("A14_resmlp_l4_d1024", "arch", arch="resmlp", depth=4, d_hid=1024, epochs=ep),
        MLPRecipe("A15_resmlp_l4_d2048", "arch", arch="resmlp", depth=4, d_hid=2048, epochs=ep),
        MLPRecipe("A16_swiglu_l2_d512", "arch", arch="swiglu", depth=2, d_hid=512, epochs=ep),
        MLPRecipe("A17_swiglu_l2_d1024", "arch", arch="swiglu", depth=2, d_hid=1024, epochs=ep),
        MLPRecipe("A18_swiglu_l3_d1024", "arch", arch="swiglu", depth=3, d_hid=1024, epochs=ep),
        # 5. Activation & internal normalization variants
        MLPRecipe("A19_act_relu_d512", "act_norm", d_hid=512, act="relu", epochs=ep),
        MLPRecipe("A20_act_silu_d512", "act_norm", d_hid=512, act="silu", epochs=ep),
        MLPRecipe("A21_norm_batchnorm_d512", "act_norm", d_hid=512, norm="batchnorm", epochs=ep),
        MLPRecipe("A22_norm_none_d512", "act_norm", d_hid=512, norm="none", epochs=ep),
        MLPRecipe("A23_norm_none_relu_d1024", "act_norm", d_hid=1024, norm="none", act="relu", epochs=ep),
        # 6. Optimization: LR, schedule, batch size
        MLPRecipe("A24_lr_1e5_d512", "optim", d_hid=512, lr=1e-5, epochs=ep),
        MLPRecipe("A25_lr_3e5_d512", "optim", d_hid=512, lr=3e-5, epochs=ep),
        MLPRecipe("A26_lr_1e4_d512", "optim", d_hid=512, lr=1e-4, epochs=ep),
        MLPRecipe("A27_lr_1e3_d512", "optim", d_hid=512, lr=1e-3, epochs=ep),
        MLPRecipe("A28_lr_3e3_d512", "optim", d_hid=512, lr=3e-3, epochs=ep),
        MLPRecipe("A29_const_lr1e4_d512", "optim", d_hid=512, lr=1e-4, scheduler="constant", epochs=ep),
        MLPRecipe("A30_const_lr3e4_d512", "optim", d_hid=512, lr=3e-4, scheduler="constant", epochs=ep),
        MLPRecipe("A31_bs16_d512", "optim", d_hid=512, batch_size=16, epochs=ep),
        MLPRecipe("A32_bs128_d512", "optim", d_hid=512, batch_size=128, epochs=ep),
        # 7. Regularization: zero-reg interpolation -> heavy-reg + input dropout
        MLPRecipe("A33_noreg_d256", "reg", d_hid=256, dropout=0.0, weight_decay=0.0, epochs=ep),
        MLPRecipe("A34_noreg_d1024", "reg", d_hid=1024, dropout=0.0, weight_decay=0.0, epochs=ep),
        MLPRecipe("A35_noreg_d2048", "reg", d_hid=2048, dropout=0.0, weight_decay=0.0, epochs=ep),
        MLPRecipe("A36_wd_only_d512", "reg", d_hid=512, dropout=0.0, weight_decay=1e-2, epochs=ep),
        MLPRecipe("A37_heavyreg_do05_wd1e1_d512", "reg", d_hid=512, dropout=0.5, weight_decay=1e-1, epochs=ep),
        MLPRecipe("A38_heavyreg_do05_wd3e1_d512", "reg", d_hid=512, dropout=0.5, weight_decay=3e-1, epochs=ep),
        MLPRecipe("A39_heavyreg_do05_wd1e1_d2048", "reg", d_hid=2048, dropout=0.5, weight_decay=1e-1, epochs=ep),
        MLPRecipe("A40_indo02_d512", "reg", d_hid=512, input_dropout=0.2, dropout=0.2, weight_decay=1e-2, epochs=ep),
        MLPRecipe("A41_indo05_d512", "reg", d_hid=512, input_dropout=0.5, dropout=0.3, weight_decay=5e-2, epochs=ep),
        MLPRecipe("A42_indo05_wd1e1_d1024", "reg", d_hid=1024, input_dropout=0.5, dropout=0.5, weight_decay=1e-1, epochs=ep),
        MLPRecipe("A43_indo05_lr1e4_d1024", "reg", d_hid=1024, input_dropout=0.5, dropout=0.5, weight_decay=1e-1, lr=1e-4, epochs=ep),
        # 8. Single-layer input normalization & single-layer feature sets
        MLPRecipe("A44_norm_raw_d512", "norm_feat", d_hid=512, input_norm="raw", epochs=ep),
        MLPRecipe("A45_norm_raw_lr1e4_d512", "norm_feat", d_hid=512, input_norm="raw", lr=1e-4, epochs=ep),
        MLPRecipe("A46_norm_l2_d512", "norm_feat", d_hid=512, input_norm="l2", epochs=ep),
        MLPRecipe("A47_norm_stepln_d512", "norm_feat", d_hid=512, input_norm="step_ln", epochs=ep),
        MLPRecipe("A48_feat_h_only_d512", "norm_feat", d_hid=512, features="h_only", epochs=ep),
        MLPRecipe("A49_feat_h_only_raw_d512", "norm_feat", d_hid=512, input_norm="raw", features="h_only", epochs=ep),
        MLPRecipe("A50_feat_rich_d512", "norm_feat", d_hid=512, features="h_dh_h0_pos", epochs=ep),
        MLPRecipe("A51_feat_rich_heavyreg_d1024", "norm_feat", d_hid=1024, input_dropout=0.5, dropout=0.5, weight_decay=1e-1, features="h_dh_h0_pos", epochs=ep),
    ]


def compute_train_stats(embs_train: dict[str, dict[str, Any]], train_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel mean and std strictly on the training split (zero leakage)."""
    total_sum: torch.Tensor | None = None
    total_sq: torch.Tensor | None = None
    count = 0
    for rid in train_ids:
        x = embs_train[rid]["h_steps"].float()
        if total_sum is None:
            total_sum = x.sum(dim=0)
            total_sq = (x * x).sum(dim=0)
        else:
            total_sum = total_sum + x.sum(dim=0)
            total_sq = total_sq + (x * x).sum(dim=0)
        count += int(x.shape[0])
    assert total_sum is not None and total_sq is not None and count > 0
    mean = total_sum / float(count)
    var = (total_sq / float(count) - mean * mean).clamp(min=1e-6)
    return mean, torch.sqrt(var)


def pack_raw_split(rows: list[dict[str, Any]], embs: dict[str, dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Pack raw single-layer split tensors and padded GPU index maps (no Python loop per batch)."""
    h_list: list[torch.Tensor] = []
    prev_list: list[torch.Tensor] = []
    h0_exp_list: list[torch.Tensor] = []
    pos_list: list[torch.Tensor] = []
    lengths: list[int] = []
    ys: list[int] = []
    fes: list[int] = []
    ids: list[str] = []
    tok_lens_all: list[list[int]] = []
    vm_list: list[list[bool]] = []

    for r in rows:
        rid = str(r["id"])
        e = embs[rid]
        h0 = e["h0"].to(dtype=torch.bfloat16)
        hs = e["h_steps"].to(dtype=torch.bfloat16)
        t_len = int(hs.shape[0])
        prev = torch.cat([h0.unsqueeze(0), hs[:-1]], dim=0)
        h0_exp = h0.unsqueeze(0).expand(t_len, -1)

        tok_lens = [int(x) for x in e.get("step_tok_lens", [0] * t_len)]
        cum_toks: list[int] = []
        acc = 0
        for tl in tok_lens:
            acc += tl
            cum_toks.append(acc)
        denom = float(max(1, t_len - 1))
        pos_mat = torch.tensor(
            [
                [
                    float(t) / 20.0,
                    float(t) / denom,
                    math.log1p(max(0, tok_lens[t])) / 6.0,
                    math.log1p(max(0, cum_toks[t])) / 8.0,
                ]
                for t in range(t_len)
            ],
            dtype=torch.float32,
        )

        h_list.append(hs)
        prev_list.append(prev)
        h0_exp_list.append(h0_exp)
        pos_list.append(pos_mat)
        lengths.append(t_len)
        ys.append(int(r["outcome_y"]))
        fes.append(int(r.get("first_error_step", -1)))
        ids.append(rid)
        tok_lens_all.append(tok_lens)
        vm_list.append([bool(v) for v in e["step_valid"]])

    n_traces = len(lengths)
    t_max = max(lengths)
    step_idx_pad = torch.zeros((n_traces, t_max), dtype=torch.long)
    present_pad = torch.zeros((n_traces, t_max), dtype=torch.bool)
    valid_pad = torch.zeros((n_traces, t_max), dtype=torch.bool)
    sup_mask_pad = torch.zeros((n_traces, t_max), dtype=torch.bool)
    step_y_pad = torch.zeros((n_traces, t_max), dtype=torch.float32)

    cursor = 0
    for i, t_len in enumerate(lengths):
        step_idx_pad[i, :t_len] = torch.arange(cursor, cursor + t_len, dtype=torch.long)
        present_pad[i, :t_len] = True
        vm = torch.tensor(vm_list[i], dtype=torch.bool)
        valid_pad[i, :t_len] = vm
        fe = fes[i]
        if fe < 0 or fe >= t_len:
            sup_mask_pad[i, :t_len] = vm
            step_y_pad[i, :t_len] = 1.0
        else:
            idx = torch.arange(t_len)
            sup_mask_pad[i, :t_len] = vm & (idx <= fe)
            step_y_pad[i, :t_len] = (idx < fe).float()
        cursor += t_len

    return {
        "h_raw": torch.cat(h_list, dim=0).to(device=device),
        "prev_raw": torch.cat(prev_list, dim=0).to(device=device),
        "h0_raw": torch.cat(h0_exp_list, dim=0).to(device=device),
        "pos_flat": torch.cat(pos_list, dim=0).to(device=device),
        "step_idx_pad": step_idx_pad.to(device=device),
        "present_pad": present_pad.to(device=device),
        "valid_pad": valid_pad.to(device=device),
        "sup_mask_pad": sup_mask_pad.to(device=device),
        "step_y_pad": step_y_pad.to(device=device),
        "y_vec": torch.tensor(ys, dtype=torch.float32, device=device),
        "ys_np": np.asarray(ys, dtype=np.int64),
        "lengths": lengths,
        "ids": ids,
        "tok_lens": tok_lens_all,
        "vm_list": vm_list,
    }


def _apply_norm(x: torch.Tensor, input_norm: str, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    if input_norm == "zscore":
        return (xf - mean) / std
    if input_norm == "raw":
        return xf
    if input_norm == "l2":
        return F.normalize(xf, p=2, dim=-1)
    if input_norm == "step_ln":
        mu = xf.mean(dim=-1, keepdim=True)
        sd = xf.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
        return (xf - mu) / sd
    raise ValueError(f"Unsupported input_norm: {input_norm}")


def build_feature_flat(
    raw_split: dict[str, Any],
    *,
    input_norm: str,
    features: str,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Build flat float32 step feature matrix [N_steps, D] on GPU from one layer's raw cache."""
    hs = _apply_norm(raw_split["h_raw"], input_norm, mean, std)
    if features == "h_only":
        return hs
    prev = _apply_norm(raw_split["prev_raw"], input_norm, mean, std)
    dh = hs - prev
    if input_norm == "l2":
        dh = F.normalize(dh, p=2, dim=-1)
    if features == "h_dh":
        return torch.cat([hs, dh], dim=-1)
    if features == "h_dh_h0_pos":
        h0 = _apply_norm(raw_split["h0_raw"], input_norm, mean, std)
        dh0 = hs - h0
        if input_norm == "l2":
            dh0 = F.normalize(dh0, p=2, dim=-1)
        return torch.cat([hs, dh, dh0, raw_split["pos_flat"]], dim=-1)
    raise ValueError(f"Unsupported features: {features}")


def _forward_split_padded(
    model: ConfigurableStepMLP,
    feat_flat: torch.Tensor,
    raw_split: dict[str, Any],
    batch_indices: torch.Tensor | None = None,
    eval_chunk_steps: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run MLP on non-padded steps only and scatter into padded [B, T_max]."""
    if batch_indices is None:
        present = raw_split["present_pad"]
        n_steps = int(feat_flat.shape[0])
        if n_steps <= eval_chunk_steps:
            z_flat = model(feat_flat)
        else:
            parts = [model(feat_flat[s : s + eval_chunk_steps]) for s in range(0, n_steps, eval_chunk_steps)]
            z_flat = torch.cat(parts, dim=0)
        z_pad = torch.zeros(present.shape, dtype=z_flat.dtype, device=z_flat.device)
        z_pad[present] = z_flat
        return z_pad, z_flat

    present = raw_split["present_pad"][batch_indices]
    flat_pos = raw_split["step_idx_pad"][batch_indices][present]
    z_flat = model(feat_flat[flat_pos])
    z_pad = torch.zeros(present.shape, dtype=z_flat.dtype, device=z_flat.device)
    z_pad[present] = z_flat
    return z_pad, z_flat


@torch.inference_mode()
def eval_split_loss_and_auroc(
    model: ConfigurableStepMLP,
    feat_flat: torch.Tensor,
    raw_split: dict[str, Any],
    *,
    loss_mode: str,
    kappa: float,
) -> dict[str, float]:
    model.eval()
    z_pad, _ = _forward_split_padded(model, feat_flat, raw_split)
    bag_logits = batched_softmin_lse_pool(z_pad, raw_split["valid_pad"], kappa=kappa)
    bag_bce = float(F.binary_cross_entropy_with_logits(bag_logits, raw_split["y_vec"]).item())
    auroc = float(binary_auroc(raw_split["ys_np"], bag_logits.detach().cpu().numpy().astype(np.float64)))
    if loss_mode == "step_bce":
        step_bce = float(
            batched_prefix_valid_step_bce(z_pad, raw_split["sup_mask_pad"], raw_split["step_y_pad"]).mean().item()
        )
        sel = -step_bce
    else:
        step_bce = float("nan")
        sel = auroc
    return {"bag_bce": bag_bce, "auroc": auroc, "step_bce": step_bce, "sel": sel}


@torch.inference_mode()
def score_all_splits(
    model: ConfigurableStepMLP,
    eval_feats: dict[str, torch.Tensor],
    eval_raw: dict[str, dict[str, Any]],
    eval_datasets: dict[str, list[dict[str, Any]]],
    *,
    kappa: float,
) -> dict[str, Any]:
    """Evaluate a checkpoint across all 5 locked splits and all readouts."""
    model.eval()
    scored_by_split: dict[str, dict[str, dict[str, Any]]] = {}
    for sname in ALL_EVAL_SPLITS:
        rs = eval_raw[sname]
        z_pad, z_flat = _forward_split_padded(model, eval_feats[sname], rs)
        bag_logits = batched_softmin_lse_pool(z_pad, rs["valid_pad"], kappa=kappa).detach().cpu().tolist()
        z_cpu = z_flat.detach().cpu().tolist()
        lengths = rs["lengths"]
        ids = rs["ids"]
        vm_list = rs["vm_list"]
        tok_lens = rs["tok_lens"]

        split_map: dict[str, dict[str, Any]] = {}
        cur = 0
        for i, t_len in enumerate(lengths):
            rid = ids[i]
            split_map[rid] = {
                "id": rid,
                "validity_logits": z_cpu[cur : cur + t_len],
                "bag_logit": float(bag_logits[i]),
                "step_valid": vm_list[i],
                "step_tok_lens": tok_lens[i],
            }
            cur += t_len
        scored_by_split[sname] = split_map

    diag = summarize_eval_diagnostics(eval_datasets, scored_by_split)
    split_metrics: dict[str, Any] = {}
    for sname in ("actprm_clean_test", "actprm_test", "prm800k_test"):
        ro = diag[sname]["readouts"]
        split_metrics[sname] = {
            rname: {
                "step1": float(ro[rname]["step1"]),
                "auroc_1st": float(ro[rname]["auroc_1st"]),
                "early_step1": float(ro[rname]["step1_early"]),
            }
            for rname in ("prob_drop", "neg_logit", "first_error_post", "logit_drop")
        }
    pb = diag["processbench_test"]
    split_metrics["processbench_test"] = {
        rname: {
            "step1": float(pb["loc_step1_by_readout"][rname]),
            "auroc_1st": float(pb["loc_auroc_by_readout"][rname]),
            "f1": float(pb["f1_youden"] if rname == "prob_drop" else pb["f1_youden_neg_logit"]),
        }
        for rname in ("prob_drop", "neg_logit", "first_error_post", "logit_drop")
    }
    fp = diag["actprm_clean_test"]["fp_diagnostics"]
    return {
        "val_auroc": float(diag["val_outcome_auroc"]),
        "pb_tau": float(diag["actprm_clean_val"]["thr_youden"]),
        "splits": split_metrics,
        "pos_fp": float(fp["pos_step_fp_rate_micro"]),
        "pos_min_z": float(fp["pos_min_z_mean"]),
        "fail_pre_minus_err_gap": float(fp["fail_pre_minus_err_gap"]),
    }


def train_and_evaluate_recipe(
    *,
    recipe: MLPRecipe,
    layer_1idx: int,
    loss_mode: str,
    seed: int,
    tr_feat: torch.Tensor,
    tr_raw: dict[str, Any],
    eval_feats: dict[str, torch.Tensor],
    eval_raw: dict[str, dict[str, Any]],
    eval_datasets: dict[str, list[dict[str, Any]]],
    device: torch.device,
    intermediate_eval_epochs: list[int] | None = None,
) -> dict[str, Any]:
    """Train one single-layer MLP to full epoch budget; evaluate BOTH best_val and last (plus optional intermediates)."""
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    in_dim = int(tr_feat.shape[-1])
    model = ConfigurableStepMLP(
        in_dim=in_dim,
        arch=recipe.arch,
        depth=recipe.depth,
        d_hid=recipe.d_hid,
        norm=recipe.norm,
        act=recipe.act,
        dropout=recipe.dropout,
        input_dropout=recipe.input_dropout,
        init_bias=recipe.init_bias,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    n_tr = len(tr_raw["lengths"])
    bs = int(recipe.batch_size)
    epochs = int(recipe.epochs)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)
    total_steps = steps_per_ep * epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    opt = torch.optim.AdamW(model.parameters(), lr=float(recipe.lr), weight_decay=float(recipe.weight_decay))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if recipe.scheduler == "constant":
            return 1.0
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    va_feat = eval_feats["actprm_clean_val"]
    va_raw = eval_raw["actprm_clean_val"]

    best_sel = -float("inf")
    best_ep = 0
    best_val_auroc = 0.0
    best_state: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    history: list[dict[str, float]] = []
    inter_set = set(int(e) for e in (intermediate_eval_epochs or []))
    inter_ckpts: dict[str, Any] = {}

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        tr_loss_sum = 0.0
        tr_batches = 0
        for start in range(0, n_tr, bs):
            b_idx = perm[start : start + bs]
            if int(b_idx.numel()) < 2 and recipe.norm == "batchnorm":
                continue
            opt.zero_grad(set_to_none=True)
            z_pad, _ = _forward_split_padded(model, tr_feat, tr_raw, batch_indices=b_idx)
            if loss_mode == "softmin":
                bag = batched_softmin_lse_pool(z_pad, tr_raw["valid_pad"][b_idx], kappa=recipe.kappa)
                loss = F.binary_cross_entropy_with_logits(bag, tr_raw["y_vec"][b_idx])
            elif loss_mode == "step_bce":
                loss = batched_prefix_valid_step_bce(
                    z_pad, tr_raw["sup_mask_pad"][b_idx], tr_raw["step_y_pad"][b_idx]
                ).mean()
            else:
                raise ValueError(f"Unknown loss_mode: {loss_mode}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())
            tr_batches += 1

        tr_eval = eval_split_loss_and_auroc(model, tr_feat, tr_raw, loss_mode=loss_mode, kappa=recipe.kappa)
        va_eval = eval_split_loss_and_auroc(model, va_feat, va_raw, loss_mode=loss_mode, kappa=recipe.kappa)
        ep_rec = {
            "epoch": ep,
            "train_step_loss": tr_loss_sum / float(max(1, tr_batches)),
            "train_bag_bce": tr_eval["bag_bce"],
            "train_auroc": tr_eval["auroc"],
            "val_bag_bce": va_eval["bag_bce"],
            "val_auroc": va_eval["auroc"],
            "val_sel": va_eval["sel"],
        }
        if loss_mode == "step_bce":
            ep_rec["train_step_bce"] = tr_eval["step_bce"]
            ep_rec["val_step_bce"] = va_eval["step_bce"]
        history.append(ep_rec)

        if va_eval["sel"] > best_sel + 1e-6:
            best_sel = va_eval["sel"]
            best_ep = ep
            best_val_auroc = va_eval["auroc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in inter_set:
            inter_ckpts[str(ep)] = {
                "epoch": ep,
                "train_bag_bce": tr_eval["bag_bce"],
                "train_auroc": tr_eval["auroc"],
                "val_bag_bce": va_eval["bag_bce"],
                "val_auroc": va_eval["auroc"],
                "metrics": score_all_splits(model, eval_feats, eval_raw, eval_datasets, kappa=recipe.kappa),
            }

    # Evaluate LAST checkpoint (end of full epoch budget)
    if str(epochs) in inter_ckpts:
        last_metrics = inter_ckpts[str(epochs)]["metrics"]
    else:
        last_metrics = score_all_splits(model, eval_feats, eval_raw, eval_datasets, kappa=recipe.kappa)

    # Evaluate BEST_VAL checkpoint
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_metrics = score_all_splits(model, eval_feats, eval_raw, eval_datasets, kappa=recipe.kappa)

    elapsed = time.time() - t0
    return {
        "recipe": asdict(recipe),
        "layer": int(layer_1idx),
        "loss_mode": loss_mode,
        "seed": int(seed),
        "in_dim": in_dim,
        "n_params": int(n_params),
        "elapsed_s": round(elapsed, 2),
        "best_epoch": int(best_ep),
        "last_epoch": int(epochs),
        "best_val_auroc": float(best_val_auroc),
        "last_train_bag_bce": float(history[-1]["train_bag_bce"]),
        "last_train_auroc": float(history[-1]["train_auroc"]),
        "last_val_bag_bce": float(history[-1]["val_bag_bce"]),
        "last_val_auroc": float(history[-1]["val_auroc"]),
        "best_val_metrics": best_metrics,
        "last_metrics": last_metrics,
        "history": history,
        "intermediate_checkpoints": inter_ckpts,
    }


def _agg_mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def _extract_row_summary(rec: dict[str, Any], ckpt_key: str) -> dict[str, float]:
    m = rec[ckpt_key]
    return {
        "val_auc": float(m["val_auroc"]),
        "ac_s1": float(m["splits"]["actprm_clean_test"]["prob_drop"]["step1"]),
        "ap_s1": float(m["splits"]["actprm_test"]["prob_drop"]["step1"]),
        "ap_auc": float(m["splits"]["actprm_test"]["prob_drop"]["auroc_1st"]),
        "prm_s1": float(m["splits"]["prm800k_test"]["prob_drop"]["step1"]),
        "prm_auc": float(m["splits"]["prm800k_test"]["prob_drop"]["auroc_1st"]),
        "pb_s1": float(m["splits"]["processbench_test"]["prob_drop"]["step1"]),
        "pb_auc": float(m["splits"]["processbench_test"]["prob_drop"]["auroc_1st"]),
        "pb_f1": float(m["splits"]["processbench_test"]["prob_drop"]["f1"]),
        "pb_fep": float(m["splits"]["processbench_test"]["first_error_post"]["step1"]),
        "pb_negz": float(m["splits"]["processbench_test"]["neg_logit"]["step1"]),
        "pos_fp": float(m["pos_fp"]),
    }


def write_summary_md(results: dict[str, Any], out_path: Path) -> None:
    """Write comprehensive advisor-ready Markdown report comparing all MLP designs at best_val and last vs LoRA."""
    lines: list[str] = [
        "# C007 Extensive Strictly Single-Layer Frozen-Activation MLP Sweep (`Qwen3.5-9B`, `full_attn` Layers Only, Soft-Min MIL $\\kappa=1.0$)",
        "",
        "## Headline Summary: Best Single-Layer MLPs (`best_val` & `last`) vs. Outcome-Only LoRA & Oracles (`prob_drop`)",
        "",
        "| Model / Regime | Layer | Params | Ckpt | Val AUROC | ActPRM Step@1 / AUROC | PRM800K Step@1 / AUROC | ProcessBench Step@1 / AUROC (F1) | PB `first_error_post` | Train BCE / AUROC |",
        "| --- | :---: | ---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: |",
    ]

    for anc in C005_LORA_ANCHORS:
        lines.append(
            f"| {anc['label']} | all 32 | {anc['params']} | end | {anc['val_auc']:.4f} | "
            f"{anc['actprm_s1']:.3f} / {anc['actprm_auc']:.3f} | "
            f"{anc['prm_s1']:.3f} / {anc['prm_auc']:.3f} | "
            f"{anc['pb_s1']:.3f} / {anc['pb_auc']:.3f} ({anc['pb_f1']:.3f}) | — | — |"
        )

    # Stage C 3-seed confirmation (Outcome-Only Soft-Min MLP + Step-Supervised MLP Oracle)
    stage_c = results["stage_c"]
    best_layer = stage_c["layer"]
    best_name = stage_c["recipe_name"]
    for head_key, label in (
        ("softmin", f"**Best Single-Layer MLP (`{best_name}`, 3-seed)**"),
        ("step_bce", f"**Best Single-Layer MLP Step Oracle (`{best_name}`, 3-seed)**"),
    ):
        runs = stage_c[head_key]
        n_p = runs[0]["n_params"]
        for ckpt_key, ckpt_lbl in (("best_val_metrics", "best_val"), ("last_metrics", "last(ep40)")):
            rows = [_extract_row_summary(r, ckpt_key) for r in runs]
            va = _agg_mean_std([x["val_auc"] for x in rows])
            ap = _agg_mean_std([x["ap_s1"] for x in rows])
            apa = _agg_mean_std([x["ap_auc"] for x in rows])
            prm = _agg_mean_std([x["prm_s1"] for x in rows])
            prma = _agg_mean_std([x["prm_auc"] for x in rows])
            pb = _agg_mean_std([x["pb_s1"] for x in rows])
            pba = _agg_mean_std([x["pb_auc"] for x in rows])
            pbf1 = _agg_mean_std([x["pb_f1"] for x in rows])
            pbfep = _agg_mean_std([x["pb_fep"] for x in rows])
            tr_bce = np.mean([r["last_train_bag_bce"] for r in runs])
            tr_auc = np.mean([r["last_train_auroc"] for r in runs])
            lines.append(
                f"| {label} | L{best_layer:02d} | {n_p/1e6:.2f}M | {ckpt_lbl} | {va['mean']:.4f} | "
                f"{ap['mean']:.3f}±{ap['std']:.3f} / {apa['mean']:.3f} | "
                f"{prm['mean']:.3f}±{prm['std']:.3f} / {prma['mean']:.3f} | "
                f"{pb['mean']:.3f}±{pb['std']:.3f} / {pba['mean']:.3f} ({pbf1['mean']:.3f}) | "
                f"{pbfep['mean']:.3f} | {tr_bce:.3f} / {tr_auc:.3f} |"
            )

    # Generous upper bound: cherry-picked test max over ALL Soft-Min MLP runs (Stage A + Stage B1 + Stage B2)
    ub = results["sweep_upper_bounds"]
    for ckpt_lbl, u in (("best_val (test-cherry-picked MAX across all runs)", ub["best_val"]), ("last (test-cherry-picked MAX across all runs)", ub["last"])):
        lines.append(
            f"| *Sweep Oracle-Max Single-Layer Soft-Min MLP ({ub['n_softmin_runs']} runs)* | best | — | {ckpt_lbl} | {u['val_auc']['val']:.4f} | "
            f"{u['ap_s1']['val']:.3f} (`{u['ap_s1']['run']}`) | "
            f"{u['prm_s1']['val']:.3f} (`{u['prm_s1']['run']}`) | "
            f"{u['pb_s1']['val']:.3f} ({u['pb_f1']['val']:.3f}) (`{u['pb_s1']['run']}`) | "
            f"{u['pb_fep']['val']:.3f} | — |"
        )

    # Stage A full table
    lines.extend(
        [
            "",
            "## Stage A — Full MLP Design Sweep on `L32` (`full_attn`, 40 epochs, $\\kappa=1.0$)",
            "",
            "| Run | Group | Params | Best Ep | `best_val` Val AUC | `best_val` AP / PRM / PB (F1) | `last` Val AUC | `last` AP / PRM / PB (F1) | `last` Train BCE / AUC |",
            "| --- | :---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |",
        ]
    )
    for rec in sorted(results["stage_a"], key=lambda x: x["best_val_auroc"], reverse=True):
        bv = _extract_row_summary(rec, "best_val_metrics")
        lv = _extract_row_summary(rec, "last_metrics")
        lines.append(
            f"| `{rec['recipe']['name']}` | {rec['recipe']['group']} | {rec['n_params']/1e6:.2f}M | {rec['best_epoch']}/{rec['last_epoch']} | "
            f"{bv['val_auc']:.4f} | {bv['ap_s1']:.3f} / {bv['prm_s1']:.3f} / {bv['pb_s1']:.3f} ({bv['pb_f1']:.3f}) | "
            f"{lv['val_auc']:.4f} | {lv['ap_s1']:.3f} / {lv['prm_s1']:.3f} / {lv['pb_s1']:.3f} ({lv['pb_f1']:.3f}) | "
            f"{rec['last_train_bag_bce']:.3f} / {rec['last_train_auroc']:.4f} |"
        )

    # Stage B1 full 8 uniform full_attn layers
    lines.extend(
        [
            "",
            "## Stage B1 — Top-3 Stage-A Recipes Across All 8 Uniform `full_attn` Layers (`L04..L32`, Strictly Single-Layer)",
            "",
            "| Recipe | Layer | Best Ep | `best_val` Val AUC | `best_val` AP / PRM / PB (F1) | `last` Val AUC | `last` AP / PRM / PB (F1) | `last` Train BCE / AUC |",
            "| --- | :---: | ---: | ---: | :---: | ---: | :---: | :---: |",
        ]
    )
    for rec in results["stage_b1"]:
        bv = _extract_row_summary(rec, "best_val_metrics")
        lv = _extract_row_summary(rec, "last_metrics")
        lines.append(
            f"| `{rec['recipe']['name']}` | L{rec['layer']:02d} | {rec['best_epoch']}/{rec['last_epoch']} | "
            f"{bv['val_auc']:.4f} | {bv['ap_s1']:.3f} / {bv['prm_s1']:.3f} / {bv['pb_s1']:.3f} ({bv['pb_f1']:.3f}) | "
            f"{lv['val_auc']:.4f} | {lv['ap_s1']:.3f} / {lv['prm_s1']:.3f} / {lv['pb_s1']:.3f} ({lv['pb_f1']:.3f}) | "
            f"{rec['last_train_bag_bce']:.3f} / {rec['last_train_auroc']:.4f} |"
        )

    # Stage B2 100-epoch long-horizon intermediate checkpoint trajectories
    lines.extend(
        [
            "",
            "## Stage B2 — 100-Epoch Long-Horizon Runs (Intermediate Checkpoint Trend on Best `full_attn` Layer)",
            "",
        ]
    )
    for lh_rec in results["stage_b2"]:
        lines.extend(
            [
                f"### `{lh_rec['recipe']['name']}` on `L{lh_rec['layer']:02d}` (best_epoch={lh_rec['best_epoch']}, params={lh_rec['n_params']/1e6:.2f}M)",
                "",
                "| Epoch | Train BCE | Train AUROC | Val BCE | Val AUROC | ActPRM Step@1 | PRM800K Step@1 | ProcessBench Step@1 (F1) | PB `first_error_post` | Pos FP |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
            ]
        )
        for ep_str in sorted(lh_rec["intermediate_checkpoints"].keys(), key=int):
            ck = lh_rec["intermediate_checkpoints"][ep_str]
            m = ck["metrics"]
            lines.append(
                f"| {ck['epoch']} | {ck['train_bag_bce']:.4f} | {ck['train_auroc']:.4f} | {ck['val_bag_bce']:.4f} | {ck['val_auroc']:.4f} | "
                f"{m['splits']['actprm_test']['prob_drop']['step1']:.3f} | "
                f"{m['splits']['prm800k_test']['prob_drop']['step1']:.3f} | "
                f"{m['splits']['processbench_test']['prob_drop']['step1']:.3f} ({m['splits']['processbench_test']['prob_drop']['f1']:.3f}) | "
                f"{m['splits']['processbench_test']['first_error_post']['step1']:.3f} | {m['pos_fp']:.3f} |"
            )
        bv = _extract_row_summary(lh_rec, "best_val_metrics")
        lines.append(
            f"| **`best_val` (ep {lh_rec['best_epoch']})** | — | — | — | {bv['val_auc']:.4f} | "
            f"{bv['ap_s1']:.3f} | {bv['prm_s1']:.3f} | {bv['pb_s1']:.3f} ({bv['pb_f1']:.3f}) | {bv['pb_fep']:.3f} | {bv['pos_fp']:.3f} |"
        )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compute_sweep_upper_bounds(softmin_runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_softmin_runs": len(softmin_runs)}
    for ckpt_lbl, ckpt_key in (("best_val", "best_val_metrics"), ("last", "last_metrics")):
        best_map: dict[str, dict[str, Any]] = {}
        for metric_key in ("val_auc", "ac_s1", "ap_s1", "prm_s1", "pb_s1", "pb_f1", "pb_fep"):
            best_val = -1.0
            best_tag = ""
            for r in softmin_runs:
                v = _extract_row_summary(r, ckpt_key)[metric_key]
                if v > best_val:
                    best_val = v
                    best_tag = f"{r['recipe']['name']}@L{r['layer']:02d}"
            best_map[metric_key] = {"val": float(best_val), "run": best_tag}
        out[ckpt_lbl] = best_map
    return out


class LayerCache:
    """Loads one cached frozen layer onto GPU at a time and caches derived (input_norm, features) tensors."""

    def __init__(
        self,
        emb_root: Path,
        train_rows: list[dict[str, Any]],
        train_ids: list[str],
        eval_datasets: dict[str, list[dict[str, Any]]],
        device: torch.device,
    ) -> None:
        self.emb_root = emb_root
        self.train_rows = train_rows
        self.train_ids = train_ids
        self.eval_datasets = eval_datasets
        self.device = device
        self.cur_layer: int | None = None
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None
        self.tr_raw: dict[str, Any] | None = None
        self.eval_raw: dict[str, dict[str, Any]] | None = None
        self.cur_feat_key: tuple[str, str] | None = None
        self.tr_feat: torch.Tensor | None = None
        self.eval_feats: dict[str, torch.Tensor] | None = None

    def load_layer(self, layer_1idx: int) -> None:
        if self.cur_layer == layer_1idx:
            return
        self.tr_feat = None
        self.eval_feats = None
        self.cur_feat_key = None
        self.tr_raw = None
        self.eval_raw = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ldir = self.emb_root / f"layer_{layer_1idx:02d}"
        if not ldir.exists():
            raise FileNotFoundError(f"Cached embeddings not found for layer {layer_1idx}: {ldir}")
        embs_tr = torch.load(ldir / "actprm_clean_train.pt", map_location="cpu", weights_only=True)
        mean_cpu, std_cpu = compute_train_stats(embs_tr, self.train_ids)
        self.mean = mean_cpu.to(device=self.device, dtype=torch.float32)
        self.std = std_cpu.to(device=self.device, dtype=torch.float32)
        self.tr_raw = pack_raw_split(self.train_rows, embs_tr, self.device)
        del embs_tr

        ev_raw: dict[str, dict[str, Any]] = {}
        for sname in ALL_EVAL_SPLITS:
            embs_ev = torch.load(ldir / f"{sname}.pt", map_location="cpu", weights_only=True)
            ev_raw[sname] = pack_raw_split(self.eval_datasets[sname], embs_ev, self.device)
            del embs_ev
        self.eval_raw = ev_raw
        self.cur_layer = layer_1idx

    def get_features(self, layer_1idx: int, input_norm: str, features: str) -> tuple[torch.Tensor, dict[str, Any], dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
        self.load_layer(layer_1idx)
        key = (input_norm, features)
        if self.cur_feat_key != key:
            self.tr_feat = None
            self.eval_feats = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            assert self.tr_raw is not None and self.eval_raw is not None and self.mean is not None and self.std is not None
            self.tr_feat = build_feature_flat(self.tr_raw, input_norm=input_norm, features=features, mean=self.mean, std=self.std)
            self.eval_feats = {
                sname: build_feature_flat(self.eval_raw[sname], input_norm=input_norm, features=features, mean=self.mean, std=self.std)
                for sname in ALL_EVAL_SPLITS
            }
            self.cur_feat_key = key
        assert self.tr_feat is not None and self.tr_raw is not None and self.eval_feats is not None and self.eval_raw is not None
        return self.tr_feat, self.tr_raw, self.eval_feats, self.eval_raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    stage_a_layer = int(params.get("stage_a_layer", 32))
    full_attn_layers = [int(x) for x in (params["smoke_layers"] if args.smoke else params["full_attn_layers"])]
    default_epochs = int(params.get("epochs", 40))
    lh_epochs = 4 if args.smoke else int(params.get("long_horizon_epochs", 100))
    lh_eval_epochs = [1, 2, 4] if args.smoke else [int(e) for e in params.get("long_horizon_eval_epochs", [1, 2, 5, 10, 20, 40, 60, 80, 100])]
    seed0 = int(params.get("seed0", 20261209))
    stage_c_seeds = [int(s) for s in (params["smoke_seeds"] if args.smoke else params["stage_c_seeds"])]
    top_k_stage_b = int(params.get("smoke_top_k", 2) if args.smoke else params.get("top_k_stage_b", 3))
    emb_root = Path(params["embeddings_dir"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    by_ds = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    rows_5k = [json.loads(ln) for ln in Path(by_ds["actprm_clean_mixed_5k_v1"]["splits_file"]).open(encoding="utf-8") if ln.strip()]
    rows_10k = [json.loads(ln) for ln in Path(by_ds["actprm_clean_mixed_10k_v1"]["splits_file"]).open(encoding="utf-8") if ln.strip()]
    train_splits = build_block_ab_splits(rows_5k, rows_10k)
    mixed_pairs = train_splits["block_a_pairs"]
    if args.smoke:
        mixed_pairs = mixed_pairs[: int(params.get("smoke_train_pairs", 16))]
    train_rows = [r for pair in mixed_pairs for r in pair]
    train_ids = [str(r["id"]) for r in train_rows]
    eval_datasets = load_clean_eval_datasets(
        cfg,
        smoke=args.smoke,
        smoke_eval_n=int(params.get("smoke_eval_traces", 32)),
    )

    cache = LayerCache(emb_root, train_rows, train_ids, eval_datasets, device)

    def _run_or_load(
        run_id: str,
        recipe: MLPRecipe,
        layer_1idx: int,
        loss_mode: str,
        seed: int,
        inter_epochs: list[int] | None = None,
    ) -> dict[str, Any]:
        out_json = runs_dir / f"{run_id}.json"
        if out_json.exists() and not args.smoke:
            return json.loads(out_json.read_text())
        tr_f, tr_r, ev_f, ev_r = cache.get_features(layer_1idx, recipe.input_norm, recipe.features)
        rec = train_and_evaluate_recipe(
            recipe=recipe,
            layer_1idx=layer_1idx,
            loss_mode=loss_mode,
            seed=seed,
            tr_feat=tr_f,
            tr_raw=tr_r,
            eval_feats=ev_f,
            eval_raw=ev_r,
            eval_datasets=eval_datasets,
            device=device,
            intermediate_eval_epochs=inter_epochs,
        )
        rec["run_id"] = run_id
        out_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        bv = _extract_row_summary(rec, "best_val_metrics")
        lv = _extract_row_summary(rec, "last_metrics")
        print(
            f"[sweep] {run_id}: ep*={rec['best_epoch']}/{rec['last_epoch']} "
            f"best_val(AUC={bv['val_auc']:.4f} AP={bv['ap_s1']:.3f} PRM={bv['prm_s1']:.3f} PB={bv['pb_s1']:.3f} F1={bv['pb_f1']:.3f}) | "
            f"last(AUC={lv['val_auc']:.4f} PB={lv['pb_s1']:.3f} trBCE={rec['last_train_bag_bce']:.3f}) ({rec['elapsed_s']:.1f}s)",
            flush=True,
        )
        return rec

    t_all = time.time()

    # =========================================================================
    # STAGE A: Core single-layer MLP design sweep on L32 (grouped by norm/feat)
    # =========================================================================
    stage_a_recipes = build_stage_a_recipes(default_epochs=default_epochs, smoke=args.smoke)
    stage_a_ordered = sorted(stage_a_recipes, key=lambda r: (r.input_norm, r.features, r.name))
    stage_a_results: list[dict[str, Any]] = []
    for rec_cfg in tqdm(stage_a_ordered, desc=f"Stage A (L{stage_a_layer:02d})"):
        rid = f"stageA_L{stage_a_layer:02d}_{rec_cfg.name}"
        stage_a_results.append(_run_or_load(rid, rec_cfg, stage_a_layer, "softmin", seed0))

    # Select top-K Stage A recipes strictly by best_val actprm_clean_val AUROC
    stage_a_ranked = sorted(stage_a_results, key=lambda r: r["best_val_auroc"], reverse=True)
    top_recipes_dict = [r["recipe"] for r in stage_a_ranked[:top_k_stage_b]]
    top_recipes = [MLPRecipe(**d) for d in top_recipes_dict]
    print(
        "[sweep] Stage A top recipes by val_auroc: "
        + ", ".join(f"{r['recipe']['name']} ({r['best_val_auroc']:.4f})" for r in stage_a_ranked[:top_k_stage_b]),
        flush=True,
    )

    # =========================================================================
    # STAGE B1: Top-K recipes across all 8 uniform full_attn layers (L04..L32)
    # =========================================================================
    stage_a_by_name = {r["recipe"]["name"]: r for r in stage_a_results}
    stage_b1_results: list[dict[str, Any]] = []
    for l_idx in tqdm(full_attn_layers, desc="Stage B1 (8 full_attn layers)"):
        for rec_cfg in top_recipes:
            if l_idx == stage_a_layer and rec_cfg.name in stage_a_by_name:
                stage_b1_results.append(stage_a_by_name[rec_cfg.name])
                continue
            rid = f"stageB1_L{l_idx:02d}_{rec_cfg.name}"
            stage_b1_results.append(_run_or_load(rid, rec_cfg, l_idx, "softmin", seed0))

    # Select overall best (recipe, full_attn layer) from Stage B1 by val_auroc
    best_b1 = max(stage_b1_results, key=lambda r: r["best_val_auroc"])
    best_b1_layer = int(best_b1["layer"])
    best_b1_recipe = MLPRecipe(**best_b1["recipe"])
    print(
        f"[sweep] Stage B1 winner by val_auroc: {best_b1_recipe.name} @ L{best_b1_layer:02d} "
        f"(val_auroc={best_b1['best_val_auroc']:.4f})",
        flush=True,
    )

    # =========================================================================
    # STAGE B2: 100-epoch long-horizon runs with intermediate checkpoint evals
    # =========================================================================
    lh_best_recipe = MLPRecipe(**{**asdict(best_b1_recipe), "name": f"LH_best_{best_b1_recipe.name}_{lh_epochs}ep", "epochs": lh_epochs})
    lh_noreg_recipe = MLPRecipe(
        **{
            **asdict(best_b1_recipe),
            "name": f"LH_noreg_{best_b1_recipe.name}_{lh_epochs}ep",
            "dropout": 0.0,
            "input_dropout": 0.0,
            "weight_decay": 0.0,
            "epochs": lh_epochs,
        }
    )
    stage_b2_results = [
        _run_or_load(
            f"stageB2_L{best_b1_layer:02d}_LH_best_{lh_epochs}ep",
            lh_best_recipe,
            best_b1_layer,
            "softmin",
            seed0,
            inter_epochs=lh_eval_epochs,
        ),
        _run_or_load(
            f"stageB2_L{best_b1_layer:02d}_LH_noreg_{lh_epochs}ep",
            lh_noreg_recipe,
            best_b1_layer,
            "softmin",
            seed0,
            inter_epochs=lh_eval_epochs,
        ),
    ]

    # =========================================================================
    # STAGE C: 3-seed confirmation + Step-Supervised MLP Oracle at best Stage-B layer
    # =========================================================================
    stage_c_softmin: list[dict[str, Any]] = []
    stage_c_oracle: list[dict[str, Any]] = []
    for s in tqdm(stage_c_seeds, desc=f"Stage C (L{best_b1_layer:02d}, 3 seeds)"):
        stage_c_softmin.append(
            _run_or_load(
                f"stageC_L{best_b1_layer:02d}_softmin_seed{s}",
                best_b1_recipe,
                best_b1_layer,
                "softmin",
                s,
            )
        )
        stage_c_oracle.append(
            _run_or_load(
                f"stageC_L{best_b1_layer:02d}_step_oracle_seed{s}",
                best_b1_recipe,
                best_b1_layer,
                "step_bce",
                s,
            )
        )

    # Deduplicate Soft-Min runs for sweep upper-bound report
    all_softmin_by_id: dict[str, dict[str, Any]] = {}
    for r in stage_a_results + stage_b1_results + stage_b2_results + stage_c_softmin:
        all_softmin_by_id[r["run_id"]] = r

    results = {
        "stage_a_layer": stage_a_layer,
        "full_attn_layers": full_attn_layers,
        "elapsed_total_s": round(time.time() - t_all, 2),
        "lora_anchors": C005_LORA_ANCHORS,
        "stage_a": stage_a_results,
        "stage_a_top_recipes": [r.name for r in top_recipes],
        "stage_b1": stage_b1_results,
        "stage_b1_winner": {
            "layer": best_b1_layer,
            "recipe": asdict(best_b1_recipe),
            "val_auroc": float(best_b1["best_val_auroc"]),
        },
        "stage_b2": stage_b2_results,
        "stage_c": {
            "layer": best_b1_layer,
            "recipe_name": best_b1_recipe.name,
            "recipe": asdict(best_b1_recipe),
            "softmin": stage_c_softmin,
            "step_bce": stage_c_oracle,
        },
        "sweep_upper_bounds": _compute_sweep_upper_bounds(list(all_softmin_by_id.values())),
    }

    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_summary_md(results, args.out / "summary.md")
    print(f"[sweep] ALL DONE in {results['elapsed_total_s']:.1f}s -> {args.out / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
