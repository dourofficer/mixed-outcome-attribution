"""Fast CPU unit tests for granite_c005_math_warmstart.

Verifies:
  1. Length-invariant Smooth-Min (kappa=1.0) PyTorch vs NumPy parity, shift/scale/length invariants, and exact gradients.
  2. build_clean_mixed_pairs deterministic sorting, pairing, and error handling on invalid tasks.
  3. Config resolution for scripts/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/config.yaml and config check.
  4. Checkpoint round-trip compatibility with src.utils.agentic_mil_engine.load_c009_ckpt(..., "c010_p1e_mil", ..., strict_head=True).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.experiments.c010_agentic_mil_full.granite_c005_math_warmstart.train import (
    ARM_NAME,
    aggregate_step_logits_softmin_lse,
    build_clean_mixed_pairs,
    compute_all_readouts_from_record,
    m3_softmin_forward_and_loss,
    save_mil_ckpt,
)
from src.utils.agentic_mil_engine import load_c009_ckpt
from src.utils.config import check as check_configs, resolve as resolve_config
from src.utils.gen_ab_lora import inject_lora, set_active_adapter
from src.utils.step_value_lora import StepValueHead


class _TinyGraniteBlock(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        mlp = self.down_proj(torch.nn.functional.silu(self.gate_proj(attn)) * self.up_proj(attn))
        return x + mlp


class _TinyGraniteModel(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.model = nn.Sequential(_TinyGraniteBlock(hidden_size), _TinyGraniteBlock(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def _numpy_softmin_lse(z: np.ndarray, kappa: float = 1.0) -> float:
    a = -kappa * z
    m = float(np.max(a))
    lse = m + float(np.log(np.sum(np.exp(a - m))))
    return -(lse - float(np.log(len(z)))) / kappa


def test_softmin_lse_parity_invariants_and_gradients() -> None:
    rng = np.random.default_rng(12345)
    for kappa in (0.5, 1.0, 2.5):
        z_np = rng.normal(loc=0.2, scale=2.0, size=7).astype(np.float64)
        z_t = torch.tensor(z_np, dtype=torch.float32, requires_grad=True)
        out_t = aggregate_step_logits_softmin_lse(z_t, kappa=kappa)
        out_np = _numpy_softmin_lse(z_np, kappa=kappa)
        assert np.isclose(float(out_t.item()), out_np, atol=1e-5)

        # Gradient matches exact softmax weights w_i = softmax(-kappa * z)_i
        out_t.backward()
        assert z_t.grad is not None
        logits = -kappa * z_np
        logits -= np.max(logits)
        expected_grad = np.exp(logits) / np.sum(np.exp(logits))
        assert np.allclose(z_t.grad.numpy(), expected_grad, atol=1e-5)
        assert np.isclose(float(z_t.grad.sum().item()), 1.0, atol=1e-6)

    # Length invariance on constant logits: S(c, ..., c) == c for any T >= 1
    for c in (-3.0, 0.0, 1.75):
        s_short = aggregate_step_logits_softmin_lse(torch.full((2,), c), kappa=1.0)
        s_long = aggregate_step_logits_softmin_lse(torch.full((25,), c), kappa=1.0)
        assert np.isclose(float(s_short.item()), c, atol=1e-5)
        assert np.isclose(float(s_long.item()), c, atol=1e-5)

    # Shift equivariance: S(z + delta) == S(z) + delta
    z_base = torch.tensor([-2.0, 0.5, 3.0, -0.1])
    delta = 1.35
    s0 = aggregate_step_logits_softmin_lse(z_base, kappa=1.0)
    s1 = aggregate_step_logits_softmin_lse(z_base + delta, kappa=1.0)
    assert np.isclose(float(s1.item()), float(s0.item()) + delta, atol=1e-5)

    # Valid mask ignores invalid tail steps completely
    z_full = torch.tensor([1.5, -2.5, 0.3, -99.0, 99.0], requires_grad=True)
    vmask = torch.tensor([True, True, True, False, False])
    out_masked = aggregate_step_logits_softmin_lse(z_full, valid_mask=vmask, kappa=1.0)
    out_sub = aggregate_step_logits_softmin_lse(z_full[:3].detach(), kappa=1.0)
    assert np.isclose(float(out_masked.item()), float(out_sub.item()), atol=1e-6)
    out_masked.backward()
    assert z_full.grad is not None
    assert float(z_full.grad[3].abs().item()) == 0.0
    assert float(z_full.grad[4].abs().item()) == 0.0


def test_build_clean_mixed_pairs_invariants() -> None:
    rows = [
        {"id": "t2_neg", "task_id": "task_002", "outcome_y": 0},
        {"id": "t1_pos", "task_id": "task_001", "outcome_y": 1},
        {"id": "t2_pos", "task_id": "task_002", "outcome_y": 1},
        {"id": "t1_neg", "task_id": "task_001", "outcome_y": 0},
    ]
    pairs = build_clean_mixed_pairs(rows)
    assert len(pairs) == 2
    # Sorted deterministically by task_id, always (pass, fail)
    assert [p["task_id"] for p, _ in pairs] == ["task_001", "task_002"]
    for pos, neg in pairs:
        assert pos["task_id"] == neg["task_id"]
        assert int(pos["outcome_y"]) == 1
        assert int(neg["outcome_y"]) == 0

    # Non-mixed task raises ValueError
    with pytest.raises(ValueError, match="Expected 1 pass"):
        build_clean_mixed_pairs(
            [
                {"id": "a", "task_id": "t_bad", "outcome_y": 1},
                {"id": "b", "task_id": "t_bad", "outcome_y": 1},
            ]
        )


def test_readouts_finite_and_ordered() -> None:
    rec = {"validity_logits": [3.0, 2.5, -3.5, -4.0]}
    ro = compute_all_readouts_from_record(rec)
    assert set(ro.keys()) == {"neg_logit", "prob_drop", "first_error_post"}
    for vals in ro.values():
        assert len(vals) == 4
        assert np.all(np.isfinite(vals))
    # First error step is index 2: both prob_drop and first_error_post peak at index 2
    assert int(np.argmax(ro["prob_drop"])) == 2
    assert int(np.argmax(ro["first_error_post"])) == 2


def test_config_resolution_and_check(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[5]
    cfg_path = repo / "scripts/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/config.yaml"
    resolved = resolve_config(cfg_path)
    assert resolved["setup"]["model"]["id"] == "granite42_8b_lora_v1"
    assert resolved["setup"]["model"]["content"]["max_seq_len"] == 4096
    assert resolved["params"]["arm"] == ARM_NAME
    assert resolved["params"]["batch_pairs"] == 16
    assert resolved["params"]["max_train_tokens"] == 4096
    assert resolved["params"]["max_train_bs"] == 4
    assert resolved["params"]["softmin_kappa"] == 1.0

    # Also verify longctx model setup file exists and parses cleanly
    longctx_path = repo / "setup/model/granite42_8b_lora_longctx_v1.yaml"
    assert longctx_path.exists()
    # No granite42_8b or c010_agentic_mil_full resolved configs may have setup check issues
    issues = [
        msg
        for msg in check_configs(repo)
        if "granite42_8b" in msg or "c010_agentic_mil_full" in msg
    ]
    assert issues == [], f"Unexpected C010/Granite setup config check issues: {issues}"


def test_ckpt_roundtrip_with_load_c009_ckpt(tmp_path: Path) -> None:
    torch.manual_seed(7)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    # Build source model + head, run one gradient update so LoRA B is non-zero
    model_src = _TinyGraniteModel(hidden_size=16)
    inject_lora(model_src, target_modules=target_modules, r=4, alpha=8.0, dropout=0.0, adapter_names=("step",))
    set_active_adapter(model_src, "step", trainable=True)
    head_src = StepValueHead(hidden_size=16, init_bias=0.0)

    opt = torch.optim.AdamW(
        [p for p in model_src.parameters() if p.requires_grad] + list(head_src.parameters()), lr=1e-2
    )
    x = torch.randn(5, 16)
    out_src = m3_softmin_forward_and_loss(head_src, model_src(x), y=0.0, kappa=1.0)
    out_src["loss"].backward()
    opt.step()

    ckpt_path = tmp_path / "ckpt_end.pt"
    save_mil_ckpt(
        model_src,
        head_src,
        "step",
        ARM_NAME,
        ckpt_path,
        metadata={"opt_step": 312, "val_outcome_auroc": 0.94},
    )

    # Load into a fresh model with identical base weights using C010's adapter name ("c010_p1e_mil")
    torch.manual_seed(7)
    model_dst = _TinyGraniteModel(hidden_size=16)
    inject_lora(model_dst, target_modules=target_modules, r=4, alpha=8.0, dropout=0.0, adapter_names=("c010_p1e_mil",))
    head_dst = StepValueHead(hidden_size=16, init_bias=2.0)

    meta = load_c009_ckpt(model_dst, head_dst, None, "c010_p1e_mil", ckpt_path, strict_head=True)
    assert meta["opt_step"] == 312
    set_active_adapter(model_dst, "c010_p1e_mil", trainable=False)
    model_src.eval()
    model_dst.eval()
    head_src.eval()
    head_dst.eval()

    with torch.no_grad():
        z_src = head_src(model_src(x))
        z_dst = head_dst(model_dst(x))
    assert torch.allclose(z_src, z_dst, atol=1e-6)
