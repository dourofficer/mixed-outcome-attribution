"""Fast CPU unit tests verifying Pillar 1D anti-shortcut pooling math, gradient invariants, and config integrity."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parents[5]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1d_antishortcut_pooling.pooling_p1d import (  # noqa: E402
    P1DObjectiveConfig,
    botk_frac_1d,
    compute_p1d_trace_loss,
    compute_tail_trim_steps,
    pool_p1d_bag_from_logits,
    pool_p1d_np,
    softmin_lse_1d,
)


def test_cvar_max_k_cap() -> None:
    # Verify k = min(n, max_k=4, max(min_k=2, ceil(0.35*n))): 4->2, 6->3, 13/37/97->4 (no long-trace dilution).
    for n, expected_k in ((4, 2), (6, 3), (13, 4), (37, 4), (97, 4)):
        z = torch.arange(n, dtype=torch.float32)  # lowest k elements are 0, 1, ..., k-1
        out = float(botk_frac_1d(z, q_frac=0.35, min_k=2, max_k=4).item())
        expected_mean = sum(range(expected_k)) / float(expected_k)
        assert abs(out - expected_mean) < 1e-5, f"n={n}: expected k={expected_k} (mean={expected_mean}), got {out}"


def test_tail_trim_schedule() -> None:
    for t in (1, 2, 3):
        assert compute_tail_trim_steps(t) == 0
    for t in (4, 5, 6, 7):
        assert compute_tail_trim_steps(t) == 1
    for t in (8, 9, 10, 11):
        assert compute_tail_trim_steps(t) == 2
    for t in (12, 16, 25, 50):
        assert compute_tail_trim_steps(t) == 3
    for t in range(3, 60):
        m = compute_tail_trim_steps(t)
        assert t - m >= 3
        assert (t - m) / float(t) >= 0.75 - 1e-9


@pytest.mark.parametrize("objective", ["dual_notail_sm05", "dual_notail_cvar35"])
def test_shift_and_constant_equivariance(objective: str) -> None:
    cfg = P1DObjectiveConfig(objective=objective, kappa=0.5)
    rng = np.random.default_rng(42)

    for t in (1, 3, 5, 9, 19, 35):
        for c in (-2.5, 0.0, 1.75):
            z_const = torch.full((t,), c, dtype=torch.float32)
            bag, int_l, full_l = pool_p1d_bag_from_logits(z_const, cfg)
            assert abs(float(bag.item()) - c) < 1e-5
            assert abs(float(int_l.item()) - c) < 1e-5
            assert abs(float(full_l.item()) - c) < 1e-5
            assert abs(pool_p1d_np([c] * t, cfg) - c) < 1e-5

        arr = rng.normal(loc=0.2, scale=1.8, size=t).astype(np.float32)
        z_t = torch.tensor(arr, dtype=torch.float32)
        bag_t, _, _ = pool_p1d_bag_from_logits(z_t, cfg)
        bag_np = pool_p1d_np(arr.tolist(), cfg)
        assert abs(float(bag_t.item()) - bag_np) < 1e-5

        shift = 1.37
        bag_shift, _, _ = pool_p1d_bag_from_logits(z_t + shift, cfg)
        assert abs(float(bag_shift.item()) - (float(bag_t.item()) + shift)) < 1e-5


def test_tail_saturation_immunity() -> None:
    # Standard Soft-Min saturates on depressed tail [-12, -12, -12], starving interior steps [0..12] of gradient.
    z_std = torch.tensor([2.0] * 13 + [-12.0] * 3, dtype=torch.float32, requires_grad=True)
    loss_std = F.binary_cross_entropy_with_logits(softmin_lse_1d(z_std, kappa=0.5), torch.tensor(0.0))
    loss_std.backward()
    assert float(z_std.grad[:13].abs().max().item()) < 1e-4

    # Both P1D dual-window objectives guarantee strong interior gradients even when the tail is at -12.
    for obj in ("dual_notail_sm05", "dual_notail_cvar35"):
        cfg = P1DObjectiveConfig(objective=obj, kappa=0.5)
        z = torch.tensor([2.0] * 13 + [-12.0] * 3, dtype=torch.float32, requires_grad=True)
        _, int_l, full_l = pool_p1d_bag_from_logits(z, cfg)
        loss = cfg.interior_weight * F.binary_cross_entropy_with_logits(int_l, torch.tensor(0.0)) + (
            1.0 - cfg.interior_weight
        ) * F.binary_cross_entropy_with_logits(full_l, torch.tensor(0.0))
        loss.backward()
        assert float(z.grad[:13].abs().min().item()) > 0.02


def test_single_late_interior_monopoly_immunity() -> None:
    # When a single late-interior step (idx=12) is already depressed to -6.0 (or -10.0) alongside the tail,
    # dual_notail_cvar35 still forces strong gradient onto the next-lowest interior steps in z[:12].
    for late_val, min_grad_cvar in ((-6.0, 0.02), (-10.0, 0.003)):
        vals = [2.0] * 12 + [late_val] + [-10.0] * 3
        vals[4] = 1.8  # earliest root-cause candidate step

        z_sm = torch.tensor(vals, dtype=torch.float32, requires_grad=True)
        cfg_sm = P1DObjectiveConfig(objective="dual_notail_sm05", kappa=0.5)
        _, int_sm, full_sm = pool_p1d_bag_from_logits(z_sm, cfg_sm)
        loss_sm = cfg_sm.interior_weight * F.binary_cross_entropy_with_logits(int_sm, torch.tensor(0.0)) + (
            1.0 - cfg_sm.interior_weight
        ) * F.binary_cross_entropy_with_logits(full_sm, torch.tensor(0.0))
        loss_sm.backward()
        grad_sm_step4 = float(z_sm.grad[4].abs().item())

        z_cv = torch.tensor(vals, dtype=torch.float32, requires_grad=True)
        cfg_cv = P1DObjectiveConfig(objective="dual_notail_cvar35", kappa=0.5)
        _, int_cv, full_cv = pool_p1d_bag_from_logits(z_cv, cfg_cv)
        loss_cv = cfg_cv.interior_weight * F.binary_cross_entropy_with_logits(int_cv, torch.tensor(0.0)) + (
            1.0 - cfg_cv.interior_weight
        ) * F.binary_cross_entropy_with_logits(full_cv, torch.tensor(0.0))
        loss_cv.backward()
        grad_cv_step4 = float(z_cv.grad[4].abs().item())

        assert grad_cv_step4 > min_grad_cvar
        assert grad_cv_step4 > 5.0 * grad_sm_step4


def test_tail_calibration_on_pass() -> None:
    # On y=1 pass traces, a miscalibrated negative tail step z[15]=-6.0 (pulling full_logit < 0)
    # must receive strong upward corrective gradient (negative dL/dz_15 with magnitude > 0.10).
    for obj in ("dual_notail_sm05", "dual_notail_cvar35"):
        cfg = P1DObjectiveConfig(objective=obj, kappa=0.5)
        head = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            head.weight.fill_(1.0)
        vals = [4.0] * 13 + [4.0, 4.0, -6.0]
        h = torch.tensor(vals, dtype=torch.float32).unsqueeze(-1).requires_grad_(True)
        res = compute_p1d_trace_loss(head, h, [True] * 16, y_val=1.0, obj_cfg=cfg)
        res["loss"].backward()
        assert float(h.grad[15, 0].item()) < -0.10


def test_config_valid_and_frozen_check(tmp_path: Path) -> None:
    cfg_path = REPO / "scripts/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/config.yaml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    arms = cfg["params"]["arms"]
    expected = {
        "m1_warm_dual_notail_sm05",
        "m1_warm_dual_notail_cvar35",
        "cap_warm_dual_notail_sm05",
        "cap_warm_dual_notail_cvar35",
    }
    assert set(arms.keys()) == expected
    prep_dir = REPO / cfg["params"]["prepared_dir"]
    assert prep_dir.is_dir()
    assert (prep_dir / "m1" / "clean_mixed_3200_fixed_dual.jsonl").is_file()
    assert (prep_dir / "captain" / "clean_mixed_2800_fixed_dual.jsonl").is_file()
    res_proc = subprocess.run(
        [sys.executable, "-m", "src.utils.config", "resolve", str(cfg_path), "--out", str(tmp_path)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_proc.returncode == 0, f"config resolve failed:\n{res_proc.stdout}\n{res_proc.stderr}"
    assert (tmp_path / "config.resolved.yaml").is_file()
    chk_proc = subprocess.run(
        [sys.executable, "-m", "src.utils.config", "check"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    c010_drifts = [ln for ln in (chk_proc.stdout + "\n" + chk_proc.stderr).splitlines() if "c010_agentic_mil_full" in ln]
    assert not c010_drifts, f"C010 config drift detected:\n" + "\n".join(c010_drifts)
