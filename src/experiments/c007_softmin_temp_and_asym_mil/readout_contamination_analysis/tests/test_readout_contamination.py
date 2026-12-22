"""Unit tests for extended change-point readouts and contamination profile calculations."""

from __future__ import annotations

import numpy as np

from src.experiments.c007_softmin_temp_and_asym_mil.readout_contamination_analysis.analyze import (
    compute_contamination_profile,
    compute_extended_readouts,
)


def test_contamination_profile_catches_downstream_drift() -> None:
    # True first error is step 2 (logits stay high on 0..1, drop at 2, and drift even lower at 3..4)
    rec = {"id": "t1", "validity_logits": [3.0, 2.8, -1.0, -3.0, -5.0]}
    rds = compute_extended_readouts(rec)
    assert int(np.argmax(rds["neg_logit"])) == 4             # contaminated: picks terminal step
    assert int(np.argmax(rds["prefix_max_prob_drop"])) == 4  # still drifts late when p_t keeps dropping
    assert int(np.argmax(rds["prob_drop"])) == 2             # local change-point: picks exact first error
    assert int(np.argmax(rds["first_error_post"])) == 2      # survival posterior: picks exact first error
    assert int(np.argmax(rds["first_thresh_05"])) == 2       # first crossing below 0.5: exact first error

    rows = [{"id": "t1", "outcome_y": 0, "first_error_step": 2}]
    prof = compute_contamination_profile(rows, {"t1": rec})
    assert prof["n_fail"] == 1
    assert prof["readout_offsets"]["neg_logit"]["late"] == 1.0
    assert prof["readout_offsets"]["neg_logit"]["offset"] == 2.0
    assert prof["readout_offsets"]["prob_drop"]["exact"] == 1.0
    assert prof["readout_offsets"]["prob_drop"]["offset"] == 0.0
    assert prof["p_by_delta"]["-1"] > 0.9
    assert prof["p_by_delta"]["0"] < 0.3
    assert prof["p_by_delta"]["1"] < prof["p_by_delta"]["0"]
