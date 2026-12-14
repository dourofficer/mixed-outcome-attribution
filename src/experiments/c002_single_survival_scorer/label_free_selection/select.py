"""Label-free selection rules over trained settings, and how their picks compare with validation step labels.

Inputs
    candidates   list of dicts, one per (dataset, pool, source, setting, readout), with label-free features
                 (val_terminal_nll, terminal_auroc, mean_prefix_auroc, uniform_first, first, last) and step-label
                 metrics (target, all_step1, early_auroc, all_auroc)
Outputs
    pool_rule_scores  per candidate in one dataset pool, the score of every rule (higher is preferred); no rule reads step labels
    correlations      per dataset and pool, Spearman correlation of every rule against target, all_step1, early_auroc and all_auroc
    evaluate_rules    per pool and rule: pick per dataset, and one shared pick across datasets (highest mean normalised score)

Fixes over the initial version:
    - min_terminal_nll uses a common population-calibrated terminal NLL instead of gamma-dependent training loss.
    - gated_min_edge_excess requires terminal_auroc within auroc_margin of the pool best so random scorers cannot win.
    - one_setting uses min-max normalised scores per dataset instead of raw rank across tied collapsed settings.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

RULES = ("min_terminal_nll", "max_terminal_auroc", "max_mean_prefix_auroc", "gated_min_edge_excess")
EVAL_METRICS = ("target", "all_step1", "early_auroc", "all_auroc")


def edge_excess(c: dict) -> float:
    """Share of failed traces blamed on the first step plus the last step, each counted only above uniform."""
    return max(0.0, float(c["first"]) - float(c["uniform_first"])) + max(0.0, float(c["last"]) - float(c["uniform_first"]))


def pool_rule_scores(pool: list[dict], auroc_margin: float = 0.02) -> dict[str, np.ndarray]:
    """Rule scores (higher is better) for a single-dataset pool. No rule reads any step-label field."""
    t_aucs = np.array([float(c["terminal_auroc"]) for c in pool], dtype=np.float64)
    gate_cut = float(np.max(t_aucs)) - float(auroc_margin)
    excess = np.array([edge_excess(c) for c in pool], dtype=np.float64)
    gated = np.where(t_aucs >= gate_cut, -excess, -1e6 - excess)
    return {
        "min_terminal_nll": np.array([-float(c["val_terminal_nll"]) for c in pool], dtype=np.float64),
        "max_terminal_auroc": t_aucs,
        "max_mean_prefix_auroc": np.array([float(c["mean_prefix_auroc"]) for c in pool], dtype=np.float64),
        "gated_min_edge_excess": gated,
    }


def _normalise_scores(scores: np.ndarray) -> np.ndarray:
    """Map valid scores (above the gate sentinel) linearly to [0, 1]; gated-out entries get -1.0."""
    valid = scores > -1e5
    out = np.full_like(scores, -1.0, dtype=np.float64)
    if not valid.any():
        return np.zeros_like(scores, dtype=np.float64)
    v = scores[valid]
    lo, hi = float(np.min(v)), float(np.max(v))
    out[valid] = 1.0 if hi - lo < 1e-12 else (v - lo) / (hi - lo)
    return out


def _key(c: dict) -> tuple[str, str]:
    return (c["source"], c["setting"])


def correlations(cands: list[dict], auroc_margin: float = 0.02) -> dict:
    """Spearman correlation of every rule against target, all_step1, early_auroc and all_auroc."""
    out: dict = {}
    for ds in sorted({c["dataset"] for c in cands}):
        for pool_name in sorted({c["pool"] for c in cands if c["dataset"] == ds}):
            sub = sorted((c for c in cands if c["dataset"] == ds and c["pool"] == pool_name), key=_key)
            rscores = pool_rule_scores(sub, auroc_margin=auroc_margin)
            block: dict = {}
            for m in EVAL_METRICS:
                if m not in sub[0]:
                    continue
                vals = np.array([float(c[m]) for c in sub], dtype=np.float64)
                block[m] = {r: float(spearmanr(rscores[r], vals)[0]) for r in RULES}
            out.setdefault(ds, {})[pool_name] = block
    return out


def _describe(pick: dict, pool: list[dict]) -> dict:
    targets = np.array([float(c["target"]) for c in pool], dtype=np.float64)
    out = {
        "source": pick["source"],
        "setting": pick["setting"],
        "readout": pick["readout"],
        "target": float(pick["target"]),
        "best_target": float(targets.max()),
        "rank_by_target": int((targets > float(pick["target"]) + 1e-12).sum()) + 1,
        "n_candidates": len(pool),
    }
    for m in ("all_step1", "early_auroc", "all_auroc"):
        if m in pick:
            out[m] = float(pick[m])
    return out


def evaluate_rules(cands: list[dict], auroc_margin: float = 0.02) -> dict:
    datasets = sorted({c["dataset"] for c in cands})
    out: dict = {}
    for pool_name in sorted({c["pool"] for c in cands}):
        pools = {ds: sorted((c for c in cands if c["dataset"] == ds and c["pool"] == pool_name), key=_key) for ds in datasets}
        keys = [_key(c) for c in pools[datasets[0]]]
        assert all([_key(c) for c in pools[ds]] == keys for ds in datasets), f"pool {pool_name}: datasets need matching settings"
        per_ds_scores = {ds: pool_rule_scores(pools[ds], auroc_margin=auroc_margin) for ds in datasets}
        rules = {r: {ds: per_ds_scores[ds][r] for ds in datasets} for r in RULES}
        rules["oracle_step_labels"] = {ds: np.array([float(c["target"]) for c in pools[ds]], dtype=np.float64) for ds in datasets}
        for r, scores in rules.items():
            per_dataset = {ds: _describe(pools[ds][int(np.argmax(scores[ds]))], pools[ds]) for ds in datasets}
            normed = np.stack([_normalise_scores(scores[ds]) for ds in datasets], axis=0)
            mean_norm = normed.mean(axis=0)
            j = int(np.argmax(mean_norm))
            out.setdefault(pool_name, {})[r] = {
                "per_dataset": per_dataset,
                "one_setting": {ds: _describe(pools[ds][j], pools[ds]) for ds in datasets},
            }
    return out
