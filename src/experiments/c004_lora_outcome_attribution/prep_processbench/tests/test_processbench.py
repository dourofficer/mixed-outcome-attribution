"""Unit tests for ProcessBench normalization and official/localization evaluators."""

from __future__ import annotations

import numpy as np
import pytest

from src.experiments.c004_lora_outcome_attribution.prep_processbench.prepare import (
    normalize_processbench_row,
)
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)


def test_normalize_processbench_row_err_and_cor():
    err_row = {
        "id": "gsm8k-0",
        "problem": "What is 2+2?",
        "steps": ["Step 1", "2+2=5", "Answer 5"],
        "label": 1,
        "final_answer_correct": False,
        "generator": "test-model",
    }
    rec = normalize_processbench_row(err_row, "gsm8k")
    assert rec["id"] == "processbench__gsm8k__gsm8k-0"
    assert rec["outcome_y"] == 0
    assert rec["has_error"] is True
    assert rec["first_error_step"] == 1
    assert rec["error_steps"] == [1]
    assert rec["num_steps"] == 3

    cor_row = dict(err_row, id="gsm8k-1", label=-1, final_answer_correct=True)
    rec_cor = normalize_processbench_row(cor_row, "gsm8k")
    assert rec_cor["outcome_y"] == 1
    assert rec_cor["has_error"] is False
    assert rec_cor["first_error_step"] == -1
    assert rec_cor["error_steps"] == []

    bad_row = dict(err_row, label=5)
    with pytest.raises(ValueError):
        normalize_processbench_row(bad_row, "gsm8k")


def test_processbench_localization_and_f1_perfect_and_random():
    records = [
        {"subset": "gsm8k", "num_steps": 4, "first_error_step": 1},
        {"subset": "gsm8k", "num_steps": 4, "first_error_step": -1},
        {"subset": "math", "num_steps": 5, "first_error_step": 3},
        {"subset": "math", "num_steps": 5, "first_error_step": -1},
    ]
    perfect_scores = [
        np.array([0.1, 0.9, 0.2, 0.1]),
        np.array([0.1, 0.1, 0.1, 0.1]),
        np.array([0.0, 0.1, 0.2, 0.95, 0.1]),
        np.array([0.05, 0.05, 0.05, 0.05, 0.05]),
    ]
    loc = eval_processbench_localization(records, perfect_scores)
    assert loc["overall"]["step1"] == pytest.approx(1.0)
    assert loc["overall"]["auroc_1st"] == pytest.approx(1.0)
    assert loc["gsm8k"]["n"] == 1
    assert loc["math"]["n"] == 1

    f1_res = eval_processbench_f1(records, perfect_scores, threshold=0.5, mode="argmax_if_above")
    assert f1_res["gsm8k"]["f1"] == pytest.approx(1.0)
    assert f1_res["math"]["f1"] == pytest.approx(1.0)
    assert f1_res["macro_f1"]["f1"] == pytest.approx(1.0)

    f1_first = eval_processbench_f1(records, perfect_scores, threshold=0.5, mode="first_above")
    assert f1_first["macro_f1"]["f1"] == pytest.approx(1.0)


def test_calibrate_error_threshold_separates_cleanly():
    val_scores = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
    val_y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    t = calibrate_error_threshold(val_scores, val_y)
    assert 0.2 < t <= 0.8
