"""Property-based unit tests for src/utils/deltabench_eval.py."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.utils.deltabench_eval import (
    aggregate_step_logits_to_sections,
    eval_deltabench_continuous,
    eval_deltabench_discrete,
    eval_deltabench_set_f1,
    parse_critic_section_output,
    parse_deltabench_csv,
    zscore_predict_error_sections,
)


def test_zscore_shift_and_scale_invariance() -> None:
    scores = np.array([0.1, 0.2, 0.15, 3.5, 0.1, 0.2, 0.12])
    base = zscore_predict_error_sections(scores, z_thresh=1.0)
    assert base == [3]
    # Positive affine transformation preserves exact Z-scores and predictions.
    shifted = zscore_predict_error_sections(7.3 * scores - 42.0, z_thresh=1.0)
    assert shifted == base
    # Constant vector flags nothing.
    assert zscore_predict_error_sections(np.ones(10), z_thresh=1.0) == []


def test_set_f1_exact_values_and_empty_handling() -> None:
    res = eval_deltabench_set_f1(
        pred_sets=[[1], [2, 3], []],
        true_sets=[[1], [2, 4], [0]],
    )
    # Trace 0: P=1, R=1, F1=1; Trace 1: P=0.5, R=0.5, F1=0.5; Trace 2: P=0, R=0, F1=0
    assert math.isclose(res["macro_f1"], 0.5, abs_tol=1e-9)
    assert math.isclose(res["macro_precision"], 0.5, abs_tol=1e-9)
    assert math.isclose(res["macro_recall"], 0.5, abs_tol=1e-9)
    assert math.isclose(res["empty_pred_rate"], 1.0 / 3.0, abs_tol=1e-9)


def test_aggregate_step_logits_matches_section_end_and_catches_inner_error() -> None:
    # 3 sections: [0,3), [3,6), [6,9). Strong error at step 4 (middle of section 1).
    z = np.array([3.0, 3.0, 3.0, 3.0, -6.0, 2.5, 2.5, 2.5, 2.5])
    ranges = [(0, 3), (3, 6), (6, 9)]
    agg = aggregate_step_logits_to_sections(z, ranges)
    assert np.allclose(agg["section"]["sec_end_neg_logit"], [-3.0, -2.5, -2.5])
    # Within-section min catches the inner error at step 4 cleanly.
    assert int(np.argmax(agg["section"]["pool_neg_min_z"])) == 1
    assert int(np.argmax(agg["section"]["pool_max_prob_drop"])) == 1
    assert int(np.argmax(agg["step"]["prob_drop"])) == 4


def test_eval_continuous_and_discrete_perfect_oracle() -> None:
    recs = [
        {
            "id": "r0",
            "domain": "math",
            "num_sections": 5,
            "num_steps": 10,
            "error_sections": [2],
            "first_error_section": 2,
            "first_error_step": 4,
            "has_reflection": True,
            "has_strategy_shift": False,
        },
        {
            "id": "r1",
            "domain": "code",
            "num_sections": 4,
            "num_steps": 8,
            "error_sections": [1, 3],
            "first_error_section": 1,
            "first_error_step": 2,
            "has_reflection": False,
            "has_strategy_shift": True,
        },
    ]
    sec_scores = [
        np.array([0.0, 0.0, 5.0, 0.0, 0.0]),
        np.array([0.0, 4.0, 0.0, 3.5]),
    ]
    step_scores = [
        np.array([0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    res = eval_deltabench_continuous(recs, sec_scores, step_scores, z_thresh=0.5)
    assert math.isclose(res["overall"]["section_at_1"], 1.0)
    assert math.isclose(res["overall"]["section_hit_at_1"], 1.0)
    assert math.isclose(res["overall"]["section_auroc"], 1.0)
    assert math.isclose(res["overall"]["step_at_1"], 1.0)
    assert math.isclose(res["overall"]["section_macro_f1"], 1.0)
    assert res["math"]["n_total"] == 1
    assert res["code"]["n_total"] == 1

    disc = eval_deltabench_discrete(recs, [[2], [1, 3]], [2, 1])
    assert math.isclose(disc["overall"]["section_macro_f1"], 1.0)
    assert math.isclose(disc["overall"]["section_at_1"], 1.0)


def test_parse_critic_section_output_formats() -> None:
    txt1 = "<think>Maybe Section 1... wait no, Section 7.</think>\n```json\n{\"error_sections\": [7, 12], \"first_error_section\": 7}\n```"
    secs, first = parse_critic_section_output(txt1, num_sections=20)
    assert secs == [6, 11] and first == 6

    txt2 = "Final verdict: error_sections: [2, 99, 5]"
    secs2, first2 = parse_critic_section_output(txt2, num_sections=10)
    assert secs2 == [1, 4] and first2 == 1


def test_parse_deltabench_real_csv_if_present() -> None:
    p = Path("data/deltabench/Deltabench_v1.csv")
    if not p.exists():
        return
    recs = parse_deltabench_csv(p)
    assert len(recs) == 1236
    assert sum(1 for r in recs if r["first_error_section"] >= 0) == 1173
    assert sum(1 for r in recs if r["first_error_step"] >= 0) == 1108
    # Every record's section_step_ranges partition flat steps cleanly.
    for r in recs[:50]:
        assert r["section_step_ranges"][0][0] == 0
        assert r["section_step_ranges"][-1][1] == r["num_steps"]
        for (a, b), (c, d) in zip(r["section_step_ranges"], r["section_step_ranges"][1:]):
            assert a < b == c < d
