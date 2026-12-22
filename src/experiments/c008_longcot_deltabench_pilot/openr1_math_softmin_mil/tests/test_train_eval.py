"""CPU unit tests for openr1_math_softmin_mil pairing, val outcome metrics, and DeltaBench scoring."""

from __future__ import annotations

import math

from src.experiments.c008_longcot_deltabench_pilot.openr1_math_softmin_mil.train_and_eval import (
    build_mixed_pair_order,
    eval_val_outcome,
)


def test_build_mixed_pair_order_deterministic_and_balanced() -> None:
    recs = [
        {"id": "a1", "task_id": "t1", "outcome_y": 1},
        {"id": "a0", "task_id": "t1", "outcome_y": 0},
        {"id": "b1", "task_id": "t2", "outcome_y": 1},
        {"id": "b0", "task_id": "t2", "outcome_y": 0},
        {"id": "c1", "task_id": "t3", "outcome_y": 1},  # unpaired -> excluded
    ]
    p1 = build_mixed_pair_order(recs, seed=20261209)
    p2 = build_mixed_pair_order(recs, seed=20261209)
    assert len(p1) == 2
    assert [a["task_id"] for a, _ in p1] == [a["task_id"] for a, _ in p2]
    for pos, neg in p1:
        assert pos["task_id"] == neg["task_id"]
        assert pos["outcome_y"] == 1 and neg["outcome_y"] == 0


def test_eval_val_outcome_perfect_separation() -> None:
    scored = [
        {"id": "0", "outcome_y": 1, "bag_logit": 3.0, "validity_logits": [3.0, 3.5], "step_valid": [True, True]},
        {"id": "1", "outcome_y": 1, "bag_logit": 2.0, "validity_logits": [2.0, 2.5], "step_valid": [True, True]},
        {"id": "2", "outcome_y": 0, "bag_logit": -3.0, "validity_logits": [2.0, -4.0], "step_valid": [True, True]},
        {"id": "3", "outcome_y": 0, "bag_logit": -2.0, "validity_logits": [1.5, -3.0], "step_valid": [True, True]},
    ]
    ev = eval_val_outcome(scored)
    assert math.isclose(ev["outcome_auroc"], 1.0)
    assert math.isclose(ev["outcome_acc_05"], 1.0)
    assert ev["p_pass_pos_mean"] > 0.85
    assert ev["p_pass_neg_mean"] < 0.15
