"""Unit tests for comparator_audit helper logic (stratified subsetting & sibling ensembling)."""

from __future__ import annotations

import numpy as np

from src.experiments.c003_sibling_divergence_distillation.comparator_audit.run import (
    ensemble_sibling_scores,
    select_reasoning_subset,
)


def test_select_reasoning_subset_deterministic_and_stratified():
    items = [
        {"id": f"e{i}", "first_error_step": 1, "n_steps": 6} for i in range(60)
    ] + [
        {"id": f"l{i}", "first_error_step": 5, "n_steps": 6} for i in range(40)
    ]
    sub1 = select_reasoning_subset(items, 20, seed=42)
    sub2 = select_reasoning_subset(items, 20, seed=42)
    assert [x["id"] for x in sub1] == [x["id"] for x in sub2]
    assert len(sub1) == 20
    n_early = sum(1 for x in sub1 if x["first_error_step"] < x["n_steps"] - 1)
    assert n_early == 12


def test_ensemble_sibling_scores_invariance_to_constant_shift():
    lp1 = [-1.0, -2.0, -3.0]
    lp2 = [-10.0, -11.0, -12.0]  # same distribution shifted by -9
    e1 = ensemble_sibling_scores([lp1, lp2], mode="logprob_mean")
    e2 = ensemble_sibling_scores([lp1], mode="logprob_mean")
    np.testing.assert_allclose(e1, e2, atol=1e-12)
    p1 = ensemble_sibling_scores([lp1, lp2], mode="prob_mean")
    np.testing.assert_allclose(p1, e2, atol=1e-12)
