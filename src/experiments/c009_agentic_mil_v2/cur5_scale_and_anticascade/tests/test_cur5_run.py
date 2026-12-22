"""Unit tests for C009 Stage C (cur5_scale_and_anticascade) objectives, prefix-horizon mask, and config."""

from __future__ import annotations

from pathlib import Path

import torch

from src.experiments.c009_agentic_mil_v2.cur5_scale_and_anticascade.run import build_arm_configs
from src.utils.agentic_mil_engine import _first_h_valid_mask, pool_step_logits
from src.utils.config import resolve


def test_sym_botk_frac_mean_scales_k_with_valid_length() -> None:
    # 10 valid steps, frac=0.20, floor=3 -> k_eff = max(3, round(2.0)) = 3
    z10 = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    out10 = pool_step_logits(z10, objective="sym_botk_frac_mean", topk=3, topk_frac=0.20)
    assert torch.isclose(out10, torch.tensor(2.0))

    # 25 valid steps, frac=0.20, floor=3 -> k_eff = max(3, round(5.0)) = 5 -> mean([1..5]) = 3.0
    z25 = torch.arange(1.0, 26.0)
    out25 = pool_step_logits(z25, objective="sym_botk_frac_mean", topk=3, topk_frac=0.20)
    assert torch.isclose(out25, torch.tensor(3.0))


def test_first_h_valid_mask_preserves_prefix_and_ignores_false() -> None:
    m = torch.tensor([False, True, False, True, True, True, True])
    pref = _first_h_valid_mask(m, 2)
    assert pref.tolist() == [False, True, False, True, False, False, False]
    assert _first_h_valid_mask(m, 10).tolist() == m.tolist()


def test_build_cur5_arm_configs() -> None:
    cfg = resolve(Path("scripts/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/config.yaml"))
    arms = build_arm_configs(cfg, smoke=False)
    assert list(arms.keys()) == [
        "cur5_botk_mean_k3",
        "cur5_botk_frac20_mean",
        "cur5_botk_mean_k3_prefix_bt025",
        "cur5_botk_mean_k3_lr15e5",
    ]
    assert arms["cur5_botk_frac20_mean"].objective == "sym_botk_frac_mean"
    assert arms["cur5_botk_frac20_mean"].topk_frac == 0.20
    assert arms["cur5_botk_mean_k3_prefix_bt025"].prefix_horizon_bt is True
    assert arms["cur5_botk_mean_k3_prefix_bt025"].pairwise_bt_weight == 0.25
    assert arms["cur5_botk_mean_k3_lr15e5"].lr_lora == 1.5e-5
