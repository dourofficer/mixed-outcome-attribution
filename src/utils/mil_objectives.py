"""Logit-pooled MIL objectives, readouts, and diagnostic slices for step-level failure attribution.

Inputs
    z           1D float tensor [T] of step validity logits (higher = more valid)
    y           binary trajectory outcome in {0, 1}
    valid_mask  optional 1D bool tensor [T] masking out truncated steps
    objective   one of {"softmin", "trimmed_y1_softmin", "asym_topk_botk"}

Outputs
    softmin_lse_pool               length-invariant smooth-min logit aggregator S_min(z; kappa)
    trimmed_y1_softmin_pool        asymmetric y=1 trimmed soft-min (drop m lowest on y=1; full soft-min on y=0)
    asym_topk_botk_pool            asymmetric top-k (y=1) vs bottom-k (y=0) logit mean
    mil_objective_loss             unified logit-pooled binary outcome BCE + test-time eval bag logit
    compute_mil_readouts           parameter-free test-time readouts (neg_logit, prob_drop, first_error_post, logit_drop)
    passing_trace_fp_diagnostics   passing-trace false-positive rate P(z_t < 0 | y=1) and logit separation stats
    slice_localization_diagnostics Step@1 and AUROC-1st broken down by trace length and terminal vs non-terminal errors
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.utils.outcome_core import eval_scores_all_and_early

VALID_OBJECTIVES = ("softmin", "trimmed_y1_softmin", "asym_topk_botk")


def _select_valid_logits(z: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    z_f = z.float()
    if z_f.numel() == 0:
        return z_f
    if valid_mask is not None:
        vm = valid_mask.to(dtype=torch.bool, device=z_f.device)
        if bool(vm.any().item()):
            return z_f[vm]
    return z_f


def softmin_lse_pool(
    z: torch.Tensor,
    *,
    kappa: float = 1.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Length-invariant smooth-min MIL bag logit: -(1/kappa) * (logsumexp(-kappa * z) - log T)."""
    k = float(kappa)
    if k <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    z_v = _select_valid_logits(z, valid_mask)
    if z_v.numel() == 0:
        return z.float().sum() * 0.0
    return -(torch.logsumexp(-k * z_v, dim=0) - math.log(float(z_v.numel()))) / k


def trimmed_y1_softmin_pool(
    z: torch.Tensor,
    y: float | int,
    *,
    trim_m: int = 1,
    kappa: float = 1.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Asymmetric trimmed-y=1 Soft-Min bag logit.

    - For y=0 (fail): standard length-invariant Soft-Min over all T valid steps.
    - For y=1 (pass): sort ascending and drop the m_eff = min(trim_m, T - 1) lowest logits,
      then apply length-invariant Soft-Min to the remaining T - m_eff steps.
    """
    if int(trim_m) < 0:
        raise ValueError(f"trim_m must be >= 0, got {trim_m}")
    z_v = _select_valid_logits(z, valid_mask)
    t_len = int(z_v.numel())
    if t_len == 0:
        return z.float().sum() * 0.0
    if float(y) > 0.5 and int(trim_m) > 0:
        m_eff = min(int(trim_m), t_len - 1)
        if m_eff > 0:
            z_sorted, _ = torch.sort(z_v, descending=False)
            z_kept = z_sorted[m_eff:]
            return softmin_lse_pool(z_kept, kappa=kappa, valid_mask=None)
    return softmin_lse_pool(z_v, kappa=kappa, valid_mask=None)


def asym_topk_botk_pool(
    z: torch.Tensor,
    y: float | int,
    *,
    k: int = 3,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Asymmetric Top-k (y=1) vs Bottom-k (y=0) logit-mean bag score.

    - For y=1 (pass): mean of the k_eff = min(k, T) highest logits.
    - For y=0 (fail): mean of the k_eff = min(k, T) lowest logits.
    """
    if int(k) <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    z_v = _select_valid_logits(z, valid_mask)
    t_len = int(z_v.numel())
    if t_len == 0:
        return z.float().sum() * 0.0
    k_eff = min(int(k), t_len)
    if float(y) > 0.5:
        vals, _ = torch.topk(z_v, k=k_eff, largest=True, sorted=False)
    else:
        vals, _ = torch.topk(z_v, k=k_eff, largest=False, sorted=False)
    return vals.mean()


def eval_bag_logit(
    z: torch.Tensor,
    objective: str,
    *,
    kappa: float = 1.0,
    trim_m: int = 1,
    topk: int = 3,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single label-free test-time bag logit S(tau) when outcome y is unknown.

    - softmin / trimmed_y1_softmin: full length-invariant Soft-Min S_min(z; kappa).
    - asym_topk_botk: bottom-k mean (checks whether the k lowest steps look erroneous).
    """
    if objective in ("softmin", "trimmed_y1_softmin"):
        return softmin_lse_pool(z, kappa=kappa, valid_mask=valid_mask)
    if objective == "asym_topk_botk":
        return asym_topk_botk_pool(z, y=0, k=topk, valid_mask=valid_mask)
    raise ValueError(f"Unknown MIL objective: {objective}")


def mil_objective_loss(
    z: torch.Tensor,
    y: float | int,
    objective: str,
    *,
    kappa: float = 1.0,
    trim_m: int = 1,
    topk: int = 3,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact logit-pooled binary outcome BCE for any supported MIL objective."""
    if objective == "softmin":
        train_bag = softmin_lse_pool(z, kappa=kappa, valid_mask=valid_mask)
        eval_bag = train_bag
    elif objective == "trimmed_y1_softmin":
        train_bag = trimmed_y1_softmin_pool(z, y=y, trim_m=trim_m, kappa=kappa, valid_mask=valid_mask)
        eval_bag = softmin_lse_pool(z, kappa=kappa, valid_mask=valid_mask)
    elif objective == "asym_topk_botk":
        train_bag = asym_topk_botk_pool(z, y=y, k=topk, valid_mask=valid_mask)
        eval_bag = asym_topk_botk_pool(z, y=0, k=topk, valid_mask=valid_mask)
    else:
        raise ValueError(f"Unknown MIL objective: {objective}")

    y_t = torch.as_tensor(float(y), dtype=torch.float32, device=z.device)
    loss = F.binary_cross_entropy_with_logits(train_bag, y_t)
    return {
        "loss": loss,
        "train_bag_logit": train_bag,
        "eval_bag_logit": eval_bag,
    }


def compute_mil_readouts(rec: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute parameter-free test-time localization readouts from a scored trace record.

    Returns:
      - neg_logit        : -z_t
      - prob_drop        : p_{t-1} - p_t with p_t = sigmoid(z_t) and p_{-1} = 1.0
      - first_error_post : log q_t = -softplus(z_t) - sum_{u<t} softplus(-z_u)
      - logit_drop       : z_{t-1} - z_t with z_{-1} = z_0 (0 at step 0)
    """
    z = np.asarray(rec["validity_logits"], dtype=np.float64)
    log_p = -np.logaddexp(0.0, -z)
    log_1mp = -np.logaddexp(0.0, z)
    p = np.exp(log_p)
    p_prev = np.concatenate(([1.0], p[:-1])) if len(p) > 0 else np.empty(0, dtype=np.float64)
    prob_drop = p_prev - p
    cum_before = np.cumsum(log_p) - log_p
    first_error_post = log_1mp + cum_before
    if len(z) > 0:
        z_prev = np.concatenate(([z[0]], z[:-1]))
        logit_drop = z_prev - z
    else:
        logit_drop = np.empty(0, dtype=np.float64)
    return {
        "neg_logit": -z,
        "prob_drop": prob_drop,
        "first_error_post": first_error_post,
        "logit_drop": logit_drop,
    }


def _safe_mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else float("nan")


def passing_trace_fp_diagnostics(
    rows: list[dict[str, Any]],
    scored: dict[str, dict[str, Any]],
) -> dict[str, float]:
    """Measure passing-trace false-positive rate P(z_t < 0 | y=1) and step-logit separation."""
    pos_step_neg_fracs: list[float] = []
    pos_any_neg_trace: list[float] = []
    pos_min_z: list[float] = []
    pos_mean_z: list[float] = []
    pos_all_z_neg = 0
    pos_all_z_tot = 0

    pre_err_z: list[float] = []
    err_z: list[float] = []
    post_err_z: list[float] = []

    for r in rows:
        rid = str(r["id"])
        if rid not in scored:
            continue
        z = np.asarray(scored[rid]["validity_logits"], dtype=np.float64)
        if len(z) == 0:
            continue
        if int(r["outcome_y"]) == 1:
            is_neg = z < 0.0
            pos_step_neg_fracs.append(float(np.mean(is_neg)))
            pos_any_neg_trace.append(float(np.any(is_neg)))
            pos_min_z.append(float(np.min(z)))
            pos_mean_z.append(float(np.mean(z)))
            pos_all_z_neg += int(np.sum(is_neg))
            pos_all_z_tot += int(len(z))
        else:
            fe = int(r.get("first_error_step", -1))
            if 0 <= fe < len(z):
                err_z.append(float(z[fe]))
                if fe > 0:
                    pre_err_z.append(float(np.mean(z[:fe])))
                if fe + 1 < len(z):
                    post_err_z.append(float(np.mean(z[fe + 1 :])))

    pre_m = _safe_mean(pre_err_z)
    err_m = _safe_mean(err_z)
    gap = float(pre_m - err_m) if (math.isfinite(pre_m) and math.isfinite(err_m)) else float("nan")
    return {
        "pos_step_fp_rate_micro": (float(pos_all_z_neg) / float(pos_all_z_tot)) if pos_all_z_tot > 0 else float("nan"),
        "pos_step_fp_rate_macro": _safe_mean(pos_step_neg_fracs),
        "pos_trace_any_fp_rate": _safe_mean(pos_any_neg_trace),
        "pos_min_z_mean": _safe_mean(pos_min_z),
        "pos_mean_z_mean": _safe_mean(pos_mean_z),
        "fail_pre_err_z_mean": pre_m,
        "fail_err_z_mean": err_m,
        "fail_post_err_z_mean": _safe_mean(post_err_z),
        "fail_pre_minus_err_gap": gap,
    }


def slice_localization_diagnostics(
    rows: list[dict[str, Any]],
    scored: dict[str, dict[str, Any]],
    *,
    readout: str = "prob_drop",
) -> dict[str, dict[str, float]]:
    """Evaluate Step@1 and AUROC-1st across trace-length and terminal-error slices."""
    fail_rows = [
        r
        for r in rows
        if int(r["outcome_y"]) == 0
        and int(r.get("first_error_step", -1)) >= 0
        and str(r["id"]) in scored
    ]
    buckets: dict[str, list[dict[str, Any]]] = {
        "len_short_le5": [],
        "len_med_6_12": [],
        "len_long_gt12": [],
        "err_terminal": [],
        "err_non_terminal": [],
    }
    for r in fail_rows:
        t_len = len(r["steps"])
        fe = int(r["first_error_step"])
        if t_len <= 5:
            buckets["len_short_le5"].append(r)
        elif t_len <= 12:
            buckets["len_med_6_12"].append(r)
        else:
            buckets["len_long_gt12"].append(r)
        if fe == t_len - 1:
            buckets["err_terminal"].append(r)
        else:
            buckets["err_non_terminal"].append(r)

    out: dict[str, dict[str, float]] = {}
    for bname, brows in buckets.items():
        if not brows:
            out[bname] = {"n": 0, "step1": float("nan"), "auroc_1st": float("nan"), "offset": float("nan")}
            continue
        sc_list = [compute_mil_readouts(scored[str(r["id"])])[readout] for r in brows]
        fe = np.array([int(r["first_error_step"]) for r in brows], dtype=np.int64)
        lens = np.array([len(r["steps"]) for r in brows], dtype=np.int64)
        ems = [np.arange(L) == f for f, L in zip(fe, lens)]
        res = eval_scores_all_and_early(sc_list, fe, lens, ems)["all"]
        out[bname] = {
            "n": len(brows),
            "step1": float(res["step1"]),
            "auroc_1st": float(res["auroc_1st"]),
            "offset": float(res["offset"]),
        }
    return out
