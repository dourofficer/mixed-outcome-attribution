"""Property tests for embedding sibling divergence readouts."""

from __future__ import annotations

import numpy as np

from src.experiments.c003_sibling_divergence_distillation.emb_sibling_div.run import (
    aligned_sibling_support,
    changepoint_scores,
    drop_scores,
)


def test_changepoint_peaks_at_exact_regime_switch():
    # High support for steps 0, 1, 2; low support from step 3 onward (even if step 6 is much worse!)
    sup = np.array([0.95, 0.94, 0.93, 0.30, 0.25, 0.20, -0.50])
    sc = changepoint_scores(sup)
    assert int(np.argmax(sc)) == 3


def test_drop_peaks_at_steepest_transition():
    sup = np.array([0.95, 0.94, 0.40, 0.38, 0.35])
    sc = drop_scores(sup)
    assert int(np.argmax(sc)) == 2


def test_aligned_sibling_support_matches_identical_prefix_and_flags_divergence():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(6, 32)).astype(np.float32)
    sib = base.copy()
    fail = base.copy()
    # Diverge from step 3 onward
    fail[3:] = -base[3:]
    out = aligned_sibling_support(fail, [sib])
    assert out["pool_max"][:3].min() > 0.99
    assert out["pool_max"][3:].max() < 0.6
    assert int(np.argmax(changepoint_scores(out["pool_max"]))) == 3
