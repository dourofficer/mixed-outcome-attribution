"""Unit tests for C005 MIL Pooling Baselines (aggregators, ABMIL head, readouts, checkpoint round-trip)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.heads import (
    MIL_ARMS,
    GatedAttentionMILHead,
    aggregate_step_logits_mil,
    build_mil_head,
    compute_all_readouts_from_record,
    load_mil_ckpt,
    mil_forward_and_loss,
    save_mil_ckpt,
)
from src.utils.gen_ab_lora import inject_lora


def test_mil_aggregators_exact_and_masking() -> None:
    z = torch.tensor([3.0, 1.0, -2.0, -10.0], dtype=torch.float32, requires_grad=True)
    vm = torch.tensor([True, True, True, False], dtype=torch.bool)

    # Mean ignores masked step -10.0
    s_mean = aggregate_step_logits_mil(z, "m1_mil_mean", valid_mask=vm)
    assert math.isclose(float(s_mean.item()), (3.0 + 1.0 - 2.0) / 3.0, rel_tol=1e-6)

    # Hard-min ignores masked step -10.0
    s_min = aggregate_step_logits_mil(z, "m2_mil_hardmin", valid_mask=vm)
    assert math.isclose(float(s_min.item()), -2.0, rel_tol=1e-6)

    # Smooth-min LSE is length-invariant on constant logits and bounded between min and mean
    z_const = torch.tensor([1.5, 1.5, 1.5, 1.5, 1.5], dtype=torch.float32)
    s_const = aggregate_step_logits_mil(z_const, "m3_mil_softmin_lse", kappa=1.0)
    assert math.isclose(float(s_const.item()), 1.5, rel_tol=1e-6)

    s_lse = aggregate_step_logits_mil(z, "m3_mil_softmin_lse", valid_mask=vm, kappa=1.0)
    assert float(s_min.item()) < float(s_lse.item()) < float(s_mean.item())

    # Gradients do not leak to masked step
    s_lse.backward()
    assert z.grad is not None
    assert float(z.grad[3].item()) == 0.0
    assert float(z.grad[2].item()) > float(z.grad[0].item()) > 0.0


def test_gated_abmil_linear_decomposition_and_masking() -> None:
    torch.manual_seed(0)
    head = GatedAttentionMILHead(hidden_size=16, attn_dim=8, init_bias=0.0)
    h = torch.randn(5, 16, requires_grad=True)
    vm = torch.tensor([True, True, True, True, False], dtype=torch.bool)
    out = head(h, valid_mask=vm)

    # Attention weights sum to 1 over valid steps and ~0 on masked step
    aw = out["attn_weights"]
    assert math.isclose(float(aw.sum().item()), 1.0, rel_tol=1e-5)
    assert float(aw[4].item()) < 1e-6

    # Exact identity: bag_logit == sum_t a_t * inst_logits_t
    reconstructed = torch.sum(aw * out["inst_logits"])
    assert math.isclose(float(out["bag_logit"].item()), float(reconstructed.item()), abs_tol=1e-5)

    # Loss backward works cleanly
    res = mil_forward_and_loss("m4_mil_abmil", head, h, y=0, valid_mask=vm)
    res["loss"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


def test_all_mil_arms_forward_and_readouts() -> None:
    torch.manual_seed(7)
    h = torch.randn(6, 16)
    vm = torch.ones(6, dtype=torch.bool)
    for arm in MIL_ARMS:
        head = build_mil_head(arm, hidden_size=16, init_bias=0.0, abmil_attn_dim=8)
        out = mil_forward_and_loss(arm, head, h, y=1, valid_mask=vm, kappa=1.0)
        assert torch.isfinite(out["loss"]).all()
        rec = {"validity_logits": out["step_logits"].detach().tolist()}
        if arm == "m4_mil_abmil":
            rec["attn_weights"] = out["attn_weights"].detach().tolist()
            rec["signed_attn"] = out["signed_attn"].detach().tolist()
        ro = compute_all_readouts_from_record(rec)
        assert set(["neg_logit", "prob_drop", "first_error_post"]).issubset(ro.keys())
        if arm == "m4_mil_abmil":
            assert "abmil_attn" in ro and "abmil_signed" in ro

    # Verify prob_drop and first_error_post both peak at earliest error in step-function trace
    z_step = np.array([3.0, 3.0, -3.0, -3.0, -3.0], dtype=np.float64)
    ro_step = compute_all_readouts_from_record({"validity_logits": z_step.tolist()})
    assert int(np.argmax(ro_step["prob_drop"])) == 2
    assert int(np.argmax(ro_step["first_error_post"])) == 2
    # Also verify step-0 error peaks at step 0 for both prob_drop and first_error_post
    z_zero = np.array([-2.0, -2.1, -2.0], dtype=np.float64)
    ro_zero = compute_all_readouts_from_record({"validity_logits": z_zero.tolist()})
    assert int(np.argmax(ro_zero["prob_drop"])) == 0
    assert int(np.argmax(ro_zero["first_error_post"])) == 0


def test_mil_ckpt_save_load_roundtrip(tmp_path: Path) -> None:
    class _Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8)

    m1 = _Toy()
    inject_lora(m1, target_modules=["q_proj"], r=2, alpha=4.0, dropout=0.0, adapter_names=("step",))
    h1 = GatedAttentionMILHead(hidden_size=8, attn_dim=4)
    for p in m1.parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p, mean=0.1, std=0.05)
    p_ckpt = tmp_path / "ckpt.pt"
    save_mil_ckpt(m1, h1, "step", "m4_mil_abmil", p_ckpt, metadata={"opt_step": 5})

    m2 = _Toy()
    inject_lora(m2, target_modules=["q_proj"], r=2, alpha=4.0, dropout=0.0, adapter_names=("step",))
    h2 = GatedAttentionMILHead(hidden_size=8, attn_dim=4)
    meta = load_mil_ckpt(m2, h2, "step", p_ckpt)
    assert meta["opt_step"] == 5
    for (k1, v1), (k2, v2) in zip(h1.state_dict().items(), h2.state_dict().items()):
        assert k1 == k2 and torch.allclose(v1, v2)
