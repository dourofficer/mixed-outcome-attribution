"""Tests for C007 softmin_kappa_sweep arm registry and Block A/B split disjointness."""

from __future__ import annotations

from src.experiments.c007_softmin_temp_and_asym_mil.softmin_kappa_sweep.arms import ARMS, ARMS_BY_NAME
from src.utils.mil_train_eval import build_block_ab_splits


def test_arm_registry_complete() -> None:
    assert len(ARMS) == 8
    assert len(ARMS_BY_NAME) == 8
    pairs = {(a.kappa, a.curation) for a in ARMS}
    for k in (0.25, 0.5, 2.0, 4.0):
        assert (k, "mixed") in pairs
        assert (k, "disjoint") in pairs
    for a in ARMS:
        assert a.objective == "softmin"


def test_block_ab_disjointness() -> None:
    rows_5k = [
        {"id": f"p{i}", "task_id": f"t{i}", "split": "train_mc", "outcome_y": 1, "first_error_step": -1}
        for i in range(4)
    ] + [
        {"id": f"n{i}", "task_id": f"t{i}", "split": "train_mc", "outcome_y": 0, "first_error_step": 1}
        for i in range(4)
    ]
    rows_10k = rows_5k + [
        {"id": f"p{i}", "task_id": f"t{i}", "split": "train_mc", "outcome_y": 1, "first_error_step": -1}
        for i in range(4, 8)
    ] + [
        {"id": f"n{i}", "task_id": f"t{i}", "split": "train_mc", "outcome_y": 0, "first_error_step": 2}
        for i in range(4, 8)
    ]
    sp = build_block_ab_splits(rows_5k, rows_10k)
    assert len(sp["block_a_pairs"]) == 4
    assert len(sp["a1_disjoint_pairs"]) == 4
    for p, n in sp["block_a_pairs"]:
        assert p["task_id"] == n["task_id"]
    pos_tids = {p["task_id"] for p, _ in sp["a1_disjoint_pairs"]}
    neg_tids = {n["task_id"] for _, n in sp["a1_disjoint_pairs"]}
    assert pos_tids.isdisjoint(neg_tids)
