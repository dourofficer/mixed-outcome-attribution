"""The selection rules on hand cases: no rule reads step labels, random scorers cannot win gated edge excess, and picks match scores."""

from __future__ import annotations

import pytest

from src.experiments.c002_single_survival_scorer.label_free_selection.select import (
    RULES,
    correlations,
    edge_excess,
    evaluate_rules,
    pool_rule_scores,
)


def _cand(ds, setting, target, tnll, t_auc, p_auc, first, last, pool="posterior", readout="posterior"):
    return {
        "dataset": ds,
        "pool": pool,
        "source": "s",
        "setting": setting,
        "readout": readout,
        "target": target,
        "all_step1": target,
        "early_auroc": 0.5 + 0.5 * target,
        "all_auroc": 0.5 + 0.5 * target,
        "val_terminal_nll": tnll,
        "terminal_auroc": t_auc,
        "mean_prefix_auroc": p_auc,
        "uniform_first": 0.2,
        "first": first,
        "last": last,
    }


def _cands():
    return [
        _cand("a", "x", 0.30, 0.50, 0.80, 0.70, 0.20, 0.60),
        _cand("a", "y", 0.10, 0.40, 0.81, 0.60, 0.10, 0.25),
        _cand("a", "z", 0.20, 0.60, 0.70, 0.75, 0.20, 0.20),
        _cand("b", "x", 0.20, 0.50, 0.80, 0.60, 0.20, 0.20),
        _cand("b", "y", 0.40, 0.30, 0.81, 0.90, 0.30, 0.30),
        _cand("b", "z", 0.10, 0.70, 0.60, 0.50, 0.20, 0.20),
    ]


def test_edge_excess_and_random_scorer_rejected_by_gate():
    c_good = _cand("a", "good", 0.3, 0.4, t_auc=0.82, p_auc=0.7, first=0.1, last=0.5)
    c_rand = _cand("a", "rand", 0.1, 0.7, t_auc=0.50, p_auc=0.5, first=0.2, last=0.2)
    assert edge_excess(c_good) == pytest.approx(0.3)
    assert edge_excess(c_rand) == pytest.approx(0.0)
    scores = pool_rule_scores([c_good, c_rand], auroc_margin=0.02)
    assert set(scores) == set(RULES)
    assert scores["gated_min_edge_excess"][0] > scores["gated_min_edge_excess"][1]


def test_rules_do_not_read_step_labels():
    a, b = _cands(), _cands()
    for c in b:
        c["target"] = 1.0 - c["target"]
        c["all_step1"] = 1.0 - c["all_step1"]
        c["early_auroc"] = 1.0 - c["early_auroc"]
        c["all_auroc"] = 1.0 - c["all_auroc"]
    ra, rb = evaluate_rules(a)["posterior"], evaluate_rules(b)["posterior"]
    for r in RULES:
        for kind in ("per_dataset", "one_setting"):
            assert {ds: p["setting"] for ds, p in ra[r][kind].items()} == {ds: p["setting"] for ds, p in rb[r][kind].items()}


def test_picks_and_normalised_one_setting():
    res = evaluate_rules(_cands(), auroc_margin=0.02)["posterior"]
    tnll = res["min_terminal_nll"]
    assert tnll["per_dataset"]["a"]["setting"] == "y" and tnll["per_dataset"]["a"]["rank_by_target"] == 3
    assert tnll["per_dataset"]["b"]["setting"] == "y" and tnll["per_dataset"]["b"]["rank_by_target"] == 1
    assert tnll["one_setting"]["a"]["setting"] == "y"
    # z has zero edge excess but fails the terminal AUROC gate (0.70 < 0.81 - 0.02), so y wins on a and x on b
    gated = res["gated_min_edge_excess"]
    assert gated["per_dataset"]["a"]["setting"] == "y"
    assert gated["per_dataset"]["b"]["setting"] == "x"
    assert gated["one_setting"]["a"]["setting"] != "z"


def test_correlation_is_one_when_a_rule_orders_as_the_target():
    c = [_cand("a", s, t, tnll, 0.5 + t, 0.5, 0.2, 0.2) for s, t, tnll in [("x", 0.1, 0.3), ("y", 0.2, 0.2), ("z", 0.3, 0.1)]]
    corr = correlations(c)["a"]["posterior"]["target"]
    assert corr["max_terminal_auroc"] == pytest.approx(1.0) and corr["min_terminal_nll"] == pytest.approx(1.0)
