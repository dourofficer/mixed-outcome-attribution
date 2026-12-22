"""Unit tests for C008 v2 Soft-Min MIL pair grouping and evaluation invariants."""

from __future__ import annotations

import pytest

from src.experiments.c008_longcot_deltabench_pilot.openr1_math_softmin_mil_v2.train_and_eval import (
    _cosine_lr_mult,
    build_pair_order,
    eval_val_outcome,
)


def test_build_pair_order_mixed_and_disjoint_no_drops() -> None:
    recs = [
        {"id": "p0_1", "pair_id": "tr_00000", "task_id": "openr1_a", "outcome_y": 1},
        {"id": "p0_0", "pair_id": "tr_00000", "task_id": "openr1_a", "outcome_y": 0},
        {"id": "p1_1", "pair_id": "tr_00001", "task_id": "syn1_b", "outcome_y": 1},
        {"id": "p1_0", "pair_id": "tr_00001", "task_id": "syn1_c", "outcome_y": 0},
    ]
    pairs = build_pair_order(recs, seed=42)
    assert len(pairs) == 2
    for pos, neg in pairs:
        assert pos["outcome_y"] == 1 and neg["outcome_y"] == 0
        assert pos["pair_id"] == neg["pair_id"]

    # Incomplete pair must raise rather than silently drop
    with pytest.raises(ValueError):
        build_pair_order(recs[:3], seed=42)


def test_cosine_lr_and_val_metrics() -> None:
    assert abs(_cosine_lr_mult(0, 100, 10) - 0.1) < 1e-6
    assert abs(_cosine_lr_mult(9, 100, 10) - 1.0) < 1e-6
    assert abs(_cosine_lr_mult(100, 100, 10) - 0.1) < 1e-6

    scored = [
        {"id": "a", "outcome_y": 1, "bag_logit": 2.0, "validity_logits": [2.5, 2.1, 3.0]},
        {"id": "b", "outcome_y": 0, "bag_logit": -2.0, "validity_logits": [2.0, -3.0, -1.5]},
    ]
    ev = eval_val_outcome(scored)
    assert ev["outcome_auroc"] == 1.0
    assert ev["outcome_acc_05"] == 1.0
    assert ev["fp_diagnostics"]["pos_step_fp_rate_micro"] == 0.0
