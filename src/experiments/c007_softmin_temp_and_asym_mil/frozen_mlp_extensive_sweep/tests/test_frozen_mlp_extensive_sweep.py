"""Property tests for frozen_mlp_extensive_sweep (fast, CPU-only)."""

from __future__ import annotations

import torch

from src.experiments.c007_softmin_temp_and_asym_mil.frozen_mlp_extensive_sweep.models import (
    ConfigurableStepMLP,
    batched_prefix_valid_step_bce,
    batched_softmin_lse_pool,
)
from src.experiments.c007_softmin_temp_and_asym_mil.frozen_mlp_extensive_sweep.sweep import (
    MLPRecipe,
    build_feature_flat,
    build_stage_a_recipes,
    compute_train_stats,
    pack_raw_split,
)
from src.utils.mil_objectives import softmin_lse_pool
from src.utils.step_value_lora import prefix_valid_step_bce


def test_batched_softmin_matches_reference_exact() -> None:
    torch.manual_seed(42)
    z_list = [torch.randn(3), torch.randn(7), torch.randn(5), torch.randn(1)]
    vm_list = [
        torch.tensor([True, True, False]),
        torch.tensor([True, False, True, True, True, True, True]),
        torch.tensor([False, True, True, False, True]),
        torch.tensor([True]),
    ]
    t_max = max(len(z) for z in z_list)
    z_pad = torch.zeros((len(z_list), t_max))
    vm_pad = torch.zeros((len(z_list), t_max), dtype=torch.bool)
    for i, (z, vm) in enumerate(zip(z_list, vm_list)):
        z_pad[i, : len(z)] = z
        vm_pad[i, : len(vm)] = vm

    for kappa in (0.5, 1.0, 2.0):
        got = batched_softmin_lse_pool(z_pad, vm_pad, kappa=kappa)
        ref = torch.stack([softmin_lse_pool(z, kappa=kappa, valid_mask=vm) for z, vm in zip(z_list, vm_list)])
        assert torch.allclose(got, ref, atol=1e-6)


def test_batched_prefix_valid_step_bce_matches_reference_exact() -> None:
    torch.manual_seed(7)
    z_list = [torch.randn(4), torch.randn(6), torch.randn(5), torch.randn(3)]
    vm_list = [
        torch.tensor([True, True, True, True]),
        torch.tensor([True, False, True, True, True, True]),
        torch.tensor([True, True, True, True, True]),
        torch.tensor([True, True, False]),
    ]
    fes = [-1, 2, 0, 5]  # pass, mid-error, step-0 error, truncated past fe

    t_max = max(len(z) for z in z_list)
    z_pad = torch.zeros((len(z_list), t_max))
    sup_pad = torch.zeros((len(z_list), t_max), dtype=torch.bool)
    sy_pad = torch.zeros((len(z_list), t_max))
    ref_vals = []
    for i, (z, vm, fe) in enumerate(zip(z_list, vm_list, fes)):
        t_len = len(z)
        z_pad[i, :t_len] = z
        if fe < 0 or fe >= t_len:
            sup_pad[i, :t_len] = vm
            sy_pad[i, :t_len] = 1.0
        else:
            idx = torch.arange(t_len)
            sup_pad[i, :t_len] = vm & (idx <= fe)
            sy_pad[i, :t_len] = (idx < fe).float()
        sl, n_sup = prefix_valid_step_bce(z, fe, valid_mask=vm)
        ref_vals.append(sl / float(max(1, n_sup)))

    got = batched_prefix_valid_step_bce(z_pad, sup_pad, sy_pad)
    ref = torch.stack(ref_vals)
    assert torch.allclose(got, ref, atol=1e-6)


def test_all_mlp_architectures_forward_backward() -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 32)
    configs = [
        dict(arch="vanilla", depth=1, d_hid=24, norm="layernorm", act="gelu", dropout=0.0, input_dropout=0.0),
        dict(arch="vanilla", depth=3, d_hid=24, norm="batchnorm", act="relu", dropout=0.2, input_dropout=0.3),
        dict(arch="vanilla", depth=2, d_hid=24, norm="none", act="silu", dropout=0.1, input_dropout=0.0),
        dict(arch="resmlp", depth=3, d_hid=24, norm="layernorm", act="gelu", dropout=0.2, input_dropout=0.2),
        dict(arch="swiglu", depth=2, d_hid=24, norm="layernorm", act="silu", dropout=0.2, input_dropout=0.1),
    ]
    for cfg in configs:
        m = ConfigurableStepMLP(in_dim=32, **cfg)
        out = m(x)
        assert out.shape == (16,)
        assert torch.isfinite(out).all()
        out.sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.parameters())


def test_feature_builders_and_zero_leakage_stats() -> None:
    torch.manual_seed(1)
    d = 16
    embs = {
        "r0": {"h0": torch.randn(d), "h_steps": torch.randn(3, d), "step_valid": [True, True, True], "step_tok_lens": [10, 20, 15]},
        "r1": {"h0": torch.randn(d), "h_steps": torch.randn(2, d), "step_valid": [True, True], "step_tok_lens": [8, 12]},
        "val0": {"h0": torch.full((d,), 1000.0), "h_steps": torch.full((2, d), 1000.0), "step_valid": [True, True], "step_tok_lens": [5, 5]},
    }
    mean, std = compute_train_stats(embs, ["r0", "r1"])
    assert mean.abs().max().item() < 10.0  # val0 (1000.0) must not leak into train stats
    rows = [
        {"id": "r0", "outcome_y": 1, "first_error_step": -1},
        {"id": "r1", "outcome_y": 0, "first_error_step": 1},
    ]
    raw = pack_raw_split(rows, embs, torch.device("cpu"))
    for norm in ("zscore", "raw", "l2", "step_ln"):
        f1 = build_feature_flat(raw, input_norm=norm, features="h_only", mean=mean, std=std)
        f2 = build_feature_flat(raw, input_norm=norm, features="h_dh", mean=mean, std=std)
        f3 = build_feature_flat(raw, input_norm=norm, features="h_dh_h0_pos", mean=mean, std=std)
        assert f1.shape == (5, d)
        assert f2.shape == (5, 2 * d)
        assert f3.shape == (5, 3 * d + 4)
        assert torch.isfinite(f3).all()


def test_stage_a_recipes_unique_and_kappa_fixed() -> None:
    recipes = build_stage_a_recipes(default_epochs=40, smoke=False)
    names = [r.name for r in recipes]
    assert len(names) == len(set(names))
    assert len(recipes) >= 50
    assert all(r.kappa == 1.0 for r in recipes)
    # Must include a LoRA-matched wide MLP (>= 30M params on 8192 input)
    max_params = max(
        sum(p.numel() for p in ConfigurableStepMLP(8192, arch=r.arch, depth=r.depth, d_hid=r.d_hid, norm=r.norm, act=r.act).parameters())
        for r in recipes
        if r.features == "h_dh"
    )
    assert max_params >= 40_000_000
