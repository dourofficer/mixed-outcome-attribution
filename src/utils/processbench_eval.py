"""Evaluation utilities for ProcessBench (threshold-free localization and official F1).

Inputs
    records     list of normalized ProcessBench dicts (subset, num_steps, first_error_step)
    scores_list list of 1D numpy arrays of per-step error scores (higher = more suspicious)
    traj_scores optional 1D array of trajectory-level error scores (higher = more likely erroneous);
                when omitted, defaults to max_t scores_list[i][t]

Outputs
    eval_processbench_localization  threshold-free Step@1 / Step@1±1 / MRR / AUROC-1st / offset on
                                    erroneous traces (overall and per subset)
    eval_processbench_f1            official ProcessBench acc_err, acc_cor, F1 per subset and macro F1
                                    given a pre-calibrated threshold (calibrated outside ProcessBench)
    calibrate_error_threshold       calibrate threshold strictly on an external validation set
                                    (e.g., ActPRM val pass/fail outcomes) maximizing F1 or balanced acc
"""

from __future__ import annotations

import collections
from typing import Sequence

import numpy as np

from src.utils.outcome_core import compute_metrics

PROCESSBENCH_SUBSETS = ("gsm8k", "math", "olympiadbench", "omnimath")


def eval_processbench_localization(
    records: Sequence[dict],
    scores_list: Sequence[np.ndarray],
) -> dict[str, dict[str, float]]:
    """Threshold-free first-error localization on erroneous ProcessBench traces (label >= 0)."""
    assert len(records) == len(scores_list)
    by_subset: dict[str, list[int]] = collections.defaultdict(list)
    all_idx: list[int] = []
    for i, rec in enumerate(records):
        fe = int(rec["first_error_step"])
        if fe >= 0:
            all_idx.append(i)
            by_subset[rec["subset"]].append(i)

    def _eval_indices(idxs: list[int]) -> dict[str, float]:
        sub_scores = [np.asarray(scores_list[i], dtype=np.float64) for i in idxs]
        sub_fe = np.array([int(records[i]["first_error_step"]) for i in idxs], dtype=np.int64)
        sub_len = np.array([int(records[i]["num_steps"]) for i in idxs], dtype=np.int64)
        sub_masks = []
        for i in idxs:
            T = int(records[i]["num_steps"])
            m = np.zeros(T, dtype=np.int64)
            m[int(records[i]["first_error_step"])] = 1
            sub_masks.append(m)
        return compute_metrics(sub_scores, sub_fe, sub_len, sub_masks)

    out: dict[str, dict[str, float]] = {"overall": _eval_indices(all_idx)}
    for sub in PROCESSBENCH_SUBSETS:
        if sub in by_subset:
            out[sub] = _eval_indices(by_subset[sub])
    return out


def calibrate_error_threshold(
    val_scores: np.ndarray,
    val_is_error: np.ndarray,
    n_grid: int = 200,
) -> float:
    """Calibrate a scalar error-detection threshold strictly on external validation outcomes.

    Maximizes binary F1 of predicting `is_error = (score >= threshold)`.
    """
    scores = np.asarray(val_scores, dtype=np.float64)
    y = np.asarray(val_is_error, dtype=np.int64)
    assert len(scores) == len(y) and len(scores) > 0
    qs = np.linspace(0.02, 0.98, n_grid)
    cands = np.unique(np.quantile(scores, qs))
    best_t = float(cands[0])
    best_f1 = -1.0
    for t in cands:
        pred = scores >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum((~pred) & (y == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def calibrate_youden_threshold(
    val_scores: np.ndarray,
    val_is_error: np.ndarray,
    n_grid: int = 200,
) -> float:
    """Calibrate a scalar error-detection threshold maximizing balanced accuracy (Youden-J).

    Invariant to external validation class skew (e.g., 90%-failure PRM800K val) while using
    strictly external binary validation outcomes (zero ProcessBench data, zero step labels).
    """
    scores = np.asarray(val_scores, dtype=np.float64)
    y = np.asarray(val_is_error, dtype=np.int64)
    assert len(scores) == len(y) and len(scores) > 0
    qs = np.linspace(0.02, 0.98, n_grid)
    cands = np.unique(np.quantile(scores, qs))
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float(np.median(scores))
    best_t = float(cands[0])
    best_j = -2.0
    for t in cands:
        pred = scores >= t
        tpr = float(np.sum(pred & (y == 1))) / float(n_pos)
        tnr = float(np.sum((~pred) & (y == 0))) / float(n_neg)
        j = tpr + tnr - 1.0
        if j > best_j:
            best_j = j
            best_t = float(t)
    return best_t


def eval_processbench_f1(
    records: Sequence[dict],
    scores_list: Sequence[np.ndarray],
    threshold: float,
    traj_scores: Sequence[float] | None = None,
    mode: str = "argmax_if_above",
) -> dict[str, dict[str, float]]:
    """Compute official ProcessBench acc_err, acc_cor, and F1 per subset and macro average.

    Modes:
        argmax_if_above: if traj_score < threshold -> -1; else argmax_t step_score[t]
        first_above:     first t with step_score[t] >= threshold, else -1
    """
    assert len(records) == len(scores_list)
    if mode not in ("argmax_if_above", "first_above"):
        raise ValueError(f"Unknown mode: {mode}")

    preds: list[int] = []
    for i, s in enumerate(scores_list):
        arr = np.asarray(s, dtype=np.float64)
        if mode == "argmax_if_above":
            t_score = float(np.max(arr)) if traj_scores is None else float(traj_scores[i])
            preds.append(-1 if t_score < threshold else int(np.argmax(arr)))
        else:
            above = np.flatnonzero(arr >= threshold)
            preds.append(int(above[0]) if len(above) > 0 else -1)

    by_subset: dict[str, list[int]] = collections.defaultdict(list)
    for i, rec in enumerate(records):
        by_subset[rec["subset"]].append(i)

    def _subset_f1(idxs: list[int]) -> dict[str, float]:
        err_hits, cor_hits = [], []
        for i in idxs:
            gt = int(records[i]["first_error_step"])
            if gt >= 0:
                err_hits.append(float(preds[i] == gt))
            else:
                cor_hits.append(float(preds[i] == -1))
        acc_err = float(np.mean(err_hits)) if err_hits else float("nan")
        acc_cor = float(np.mean(cor_hits)) if cor_hits else float("nan")
        if np.isnan(acc_err) or np.isnan(acc_cor) or (acc_err + acc_cor) == 0.0:
            f1 = 0.0
        else:
            f1 = float(2.0 * acc_err * acc_cor / (acc_err + acc_cor))
        return {
            "n_err": len(err_hits),
            "n_cor": len(cor_hits),
            "acc_err": acc_err,
            "acc_cor": acc_cor,
            "f1": f1,
        }

    out: dict[str, dict[str, float]] = {}
    sub_f1s = []
    for sub in PROCESSBENCH_SUBSETS:
        if sub in by_subset:
            out[sub] = _subset_f1(by_subset[sub])
            sub_f1s.append(out[sub]["f1"])
    out["overall_micro"] = _subset_f1(list(range(len(records))))
    out["macro_f1"] = {"f1": float(np.mean(sub_f1s)) if sub_f1s else float("nan")}
    return out
