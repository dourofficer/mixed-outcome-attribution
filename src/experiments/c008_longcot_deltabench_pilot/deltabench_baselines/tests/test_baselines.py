"""CPU unit tests for deltabench_baselines helpers."""

from __future__ import annotations

import math

from src.experiments.c008_longcot_deltabench_pilot.deltabench_baselines.score import (
    _probs_to_clamped_logits,
)


def test_probs_to_clamped_logits_monotonic_and_finite() -> None:
    logits = _probs_to_clamped_logits([0.0, 0.1, 0.5, 0.9, 1.0])
    assert all(math.isfinite(x) for x in logits)
    assert logits[0] < logits[1] < logits[2] < logits[3] < logits[4]
    assert math.isclose(logits[2], 0.0, abs_tol=1e-9)
