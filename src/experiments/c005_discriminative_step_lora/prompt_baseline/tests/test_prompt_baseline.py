"""Unit tests for C005 prompt_baseline scoring/eval logic."""

from __future__ import annotations

import math

import numpy as np

from src.experiments.c005_discriminative_step_lora.prompt_baseline.evaluate import (
    compute_neutral_traj_error_score,
)


def test_neutral_traj_error_score_matches_exact_log_odds() -> None:
    lp_none = -1.0
    lp_steps = np.array([-2.0, -0.5, -3.0])
    score = compute_neutral_traj_error_score(lp_none, lp_steps)
    p_steps_sum = float(np.sum(np.exp(lp_steps)))
    p_none = math.exp(lp_none)
    expected = math.log(p_steps_sum / p_none)
    assert abs(score - expected) < 1e-9

    # Equal total probability mass on steps vs None -> score == 0.0
    lp_eq = np.array([math.log(0.25), math.log(0.25)])
    assert abs(compute_neutral_traj_error_score(math.log(0.5), lp_eq)) < 1e-9
