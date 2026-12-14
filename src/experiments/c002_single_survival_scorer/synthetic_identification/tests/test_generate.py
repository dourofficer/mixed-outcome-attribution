"""The synthetic generator: pass rate, the survival assumption, where the planted signal sits, split disjointness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.experiments.c002_single_survival_scorer.synthetic_identification.generate import generate

SETUP = yaml.safe_load(Path("setup/dataset/synthetic_planted_errors_v1.yaml").read_text())


@pytest.mark.parametrize("condition", list(SETUP["conditions"]))
def test_pass_rate_and_survival_assumption(condition):
    d = generate(SETUP, condition, seed=0)
    assert abs(d["outcome_y"].mean() - SETUP["conditions"][condition]["pass_rate"]) < 0.04
    assert ((d["outcome_y"] == 1) == (d["first_error_step"] < 0)).all()
    assert (d["first_error_step"] < d["lengths"]).all()
    assert d["offsets"][-1] == len(d["step_emb"]) == len(d["step_is_error"])
    starts = d["offsets"][:-1][d["first_error_step"] >= 0] + d["first_error_step"][d["first_error_step"] >= 0]
    assert d["step_is_error"].sum() == len(starts) and d["step_is_error"][starts].all()


def test_error_signal_is_at_the_planted_step_and_reveal_at_the_last():
    d = generate(SETUP, "pass50_reveal", seed=1)
    steps = d["step_emb"].astype(np.float64)
    err = d["step_is_error"].astype(bool)
    assert steps[err, 1].mean() - steps[~err, 1].mean() > 1.5        # error direction
    last = d["offsets"][1:] - 1
    passed = d["outcome_y"] == 1
    assert steps[last[passed], 3].mean() - steps[last[~passed], 3].mean() > 4.0   # reveal direction
    plain = generate(SETUP, "pass50", seed=1)
    last_p = plain["offsets"][1:] - 1
    assert abs(plain["step_emb"][last_p, 3].astype(np.float64).mean()) < 0.2


def test_no_task_in_two_splits_and_seeds_differ():
    d = generate(SETUP, "pass10", seed=0)
    by_split = {s: set(d["task_id"][d["split"] == s]) for s in ("train_mc", "val", "test")}
    assert not (by_split["train_mc"] & by_split["val"]) and not (by_split["val"] & by_split["test"])
    assert not np.array_equal(d["prompt_emb"], generate(SETUP, "pass10", seed=1)["prompt_emb"])
