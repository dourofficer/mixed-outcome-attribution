"""Property tests for src.utils.mil_objectives (no GPU required)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.utils.mil_objectives import (
    asym_topk_botk_pool,
    compute_mil_readouts,
    eval_bag_logit,
    mil_objective_loss,
    passing_trace_fp_diagnostics,
    slice_localization_diagnostics,
    softmin_lse_pool,
    trimmed_y1_softmin_pool,
)


def test_softmin_limits_and_length_invariance() -> None:
    z = torch.tensor([2.5, -1.0, 0.4, 3.0, -0.2], dtype=torch.float32)
    # Length-invariance on constant vector
    for t_len in (1, 3, 10, 30):
        c = torch.full((t_len,), 1.75)
        for kappa in (0.25, 0.5, 1.0, 2.0, 4.0):
            val = float(softmin_lse_pool(c, kappa=kappa).item())
            assert math.isclose(val, 1.75, abs_tol=1e-5)

    # Approaches mean as kappa -> 0 and min as kappa -> inf
    s_small = float(softmin_lse_pool(z, kappa=1e-4).item())
    assert math.isclose(s_small, float(z.mean().item()), abs_tol=1e-3)
    s_large = float(softmin_lse_pool(z, kappa=100.0).item())
    assert math.isclose(s_large, float(z.min().item()), abs_tol=2e-2)

    # Monotonic non-increasing in kappa
    vals = [float(softmin_lse_pool(z, kappa=k).item()) for k in (0.25, 0.5, 1.0, 2.0, 4.0)]
    for a, b in zip(vals, vals[1:]):
        assert a >= b - 1e-6


def test_trimmed_y1_softmin_properties_and_gradients() -> None:
    z = torch.tensor([3.0, -4.0, 2.0, 1.0, 4.0], dtype=torch.float32, requires_grad=True)
    # On y=0: identical to standard soft-min
    s_neg = trimmed_y1_softmin_pool(z, y=0, trim_m=1, kappa=1.0)
    s_ref = softmin_lse_pool(z, kappa=1.0)
    assert math.isclose(float(s_neg.item()), float(s_ref.item()), abs_tol=1e-6)

    # On y=1 with trim_m=1: drops z[1] = -4.0, so gradient on z[1] must be exact 0
    s_pos = trimmed_y1_softmin_pool(z, y=1, trim_m=1, kappa=1.0)
    s_pos.backward()
    assert z.grad is not None
    assert math.isclose(float(z.grad[1].item()), 0.0, abs_tol=1e-7)
    # Remaining steps receive positive gradients summing to 1
    assert float(z.grad[0].item()) > 0.0
    assert float(z.grad[3].item()) > float(z.grad[4].item())  # lowest remaining gets largest grad
    assert math.isclose(float(z.grad.sum().item()), 1.0, abs_tol=1e-5)

    # Short trace edge case: T <= m clamps m_eff = T - 1, leaving max(z)
    z_short = torch.tensor([-1.0, 0.5, 2.0], dtype=torch.float32)
    for m in (3, 5):
        s_short = float(trimmed_y1_softmin_pool(z_short, y=1, trim_m=m, kappa=1.0).item())
        assert math.isclose(s_short, 2.0, abs_tol=1e-6)


def test_asym_topk_botk_properties_and_gradients() -> None:
    z = torch.tensor([5.0, -3.0, 1.0, -2.0, 4.0, 0.0], dtype=torch.float32, requires_grad=True)
    # y=1: mean of top-3 = (5 + 4 + 1) / 3
    s_pos = asym_topk_botk_pool(z, y=1, k=3)
    assert math.isclose(float(s_pos.item()), (5.0 + 4.0 + 1.0) / 3.0, abs_tol=1e-6)
    s_pos.backward()
    assert z.grad is not None
    # Bottom-3 elements (-3, -2, 0) at indices 1, 3, 5 must receive zero gradient on y=1
    for idx in (1, 3, 5):
        assert math.isclose(float(z.grad[idx].item()), 0.0, abs_tol=1e-7)
    for idx in (0, 2, 4):
        assert math.isclose(float(z.grad[idx].item()), 1.0 / 3.0, abs_tol=1e-6)

    # y=0: mean of bottom-3 = (-3 - 2 + 0) / 3
    z2 = z.detach().clone().requires_grad_(True)
    s_neg = asym_topk_botk_pool(z2, y=0, k=3)
    assert math.isclose(float(s_neg.item()), (-3.0 - 2.0 + 0.0) / 3.0, abs_tol=1e-6)

    # Short trace T < k reduces to mean
    z_short = torch.tensor([-1.0, 2.0, 5.0], dtype=torch.float32)
    assert math.isclose(float(asym_topk_botk_pool(z_short, y=1, k=5).item()), 2.0, abs_tol=1e-6)
    assert math.isclose(float(asym_topk_botk_pool(z_short, y=0, k=5).item()), 2.0, abs_tol=1e-6)


def test_valid_mask_excludes_truncated_steps() -> None:
    z = torch.tensor([1.0, -2.0, 3.0, -999.0, 999.0], dtype=torch.float32)
    vm = torch.tensor([True, True, True, False, False])
    z_clean = z[:3]
    for obj in ("softmin", "trimmed_y1_softmin", "asym_topk_botk"):
        for y in (0, 1):
            a = mil_objective_loss(z, y, obj, kappa=1.0, trim_m=1, topk=2, valid_mask=vm)
            b = mil_objective_loss(z_clean, y, obj, kappa=1.0, trim_m=1, topk=2, valid_mask=None)
            assert math.isclose(float(a["loss"].item()), float(b["loss"].item()), abs_tol=1e-6)
            assert math.isclose(float(a["eval_bag_logit"].item()), float(b["eval_bag_logit"].item()), abs_tol=1e-6)


def test_readouts_and_diagnostics() -> None:
    rec = {"validity_logits": [4.0, 3.0, -2.0, -3.0]}
    ro = compute_mil_readouts(rec)
    assert int(np.argmax(ro["prob_drop"])) == 2
    assert int(np.argmax(ro["first_error_post"])) == 2
    assert int(np.argmax(ro["logit_drop"])) == 2
    assert int(np.argmax(ro["neg_logit"])) == 3

    rows = [
        {"id": "p1", "outcome_y": 1, "steps": ["a", "b", "c", "d"], "first_error_step": -1},
        {"id": "f1", "outcome_y": 0, "steps": ["a", "b", "c", "d"], "first_error_step": 2},
        {"id": "f2", "outcome_y": 0, "steps": ["a", "b", "c"], "first_error_step": 2},
    ]
    scored = {
        "p1": {"validity_logits": [2.0, -0.5, 1.5, 3.0]},
        "f1": {"validity_logits": [3.0, 2.0, -2.0, -3.0]},
        "f2": {"validity_logits": [3.0, 2.0, -2.0]},
    }
    fp = passing_trace_fp_diagnostics(rows, scored)
    assert math.isclose(fp["pos_step_fp_rate_micro"], 0.25, abs_tol=1e-6)
    assert math.isclose(fp["pos_trace_any_fp_rate"], 1.0, abs_tol=1e-6)
    assert math.isclose(fp["pos_min_z_mean"], -0.5, abs_tol=1e-6)
    assert fp["fail_pre_minus_err_gap"] > 4.0

    sl = slice_localization_diagnostics(rows, scored, readout="prob_drop")
    assert sl["len_short_le5"]["n"] == 2
    assert math.isclose(sl["len_short_le5"]["step1"], 1.0, abs_tol=1e-6)
    assert sl["err_terminal"]["n"] == 1
    assert sl["err_non_terminal"]["n"] == 1
    assert math.isclose(float(eval_bag_logit(torch.tensor([-2.0, 3.0]), "asym_topk_botk", topk=1).item()), -2.0)
