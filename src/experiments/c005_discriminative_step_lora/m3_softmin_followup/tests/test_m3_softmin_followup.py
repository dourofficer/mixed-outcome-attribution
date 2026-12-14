"""Unit tests for C005 M3 Smooth-Min LSE follow-up (m3_softmin_disjoint & m3_softmin_match)."""

from __future__ import annotations

import torch

from src.experiments.c005_discriminative_step_lora.clean_actprm_ablation.train import (
    compute_match_anchor_loss,
)
from src.experiments.c005_discriminative_step_lora.m3_softmin_followup.train import (
    BASE_MIL_ARM,
    FOLLOWUP_ARMS,
)
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.heads import (
    mil_forward_and_loss,
)
from src.utils.step_value_lora import StepValueHead, compute_sibling_match_weights


def test_m3_match_combined_loss_and_gradients() -> None:
    assert FOLLOWUP_ARMS == ("m3_softmin_disjoint", "m3_softmin_match")
    torch.manual_seed(0)
    head = StepValueHead(hidden_size=16, init_bias=0.0)
    p_pos = torch.randn(16)
    s_pos = torch.randn(5, 16)
    p_neg = p_pos.clone()
    # First 2 steps nearly identical to pos, last 3 diverged
    s_neg = torch.cat([s_pos[:2] + 0.01 * torch.randn(2, 16), torch.randn(3, 16)], dim=0)
    s_neg.requires_grad_(True)

    with torch.no_grad():
        mw, _ = compute_sibling_match_weights(
            p_pos, s_pos, p_neg, s_neg.detach(), tau_lo=0.75, tau_hi=0.90, window=1
        )
    assert float(mw[:2].sum().item()) > 0.5

    out = mil_forward_and_loss(BASE_MIL_ARM, head, s_neg, y=0, kappa=1.0)
    anc, m_sum = compute_match_anchor_loss(out["step_logits"], mw)
    assert m_sum > 0.0
    total = out["loss"] + 0.125 * anc
    total.backward()

    assert s_neg.grad is not None
    assert torch.isfinite(s_neg.grad).all()
    assert float(s_neg.grad.abs().sum().item()) > 0.0
    # Match anchor alone should push matched steps' logits upward (negative grad w.r.t. z_t)
    z_test = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0], requires_grad=True)
    anc_only, _ = compute_match_anchor_loss(z_test, mw)
    anc_only.backward()
    assert z_test.grad is not None
    assert float(z_test.grad[0].item()) < 0.0
    assert abs(float(z_test.grad[-1].item())) < 1e-6 or float(mw[-1].item()) > 0.0
