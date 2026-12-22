"""Unit tests for frozen_layer_mlp_softmin vectorized packing and MLP forward equivalence."""

from __future__ import annotations

import torch

from src.experiments.c007_softmin_temp_and_asym_mil.frozen_layer_mlp_softmin.train_eval import (
    FrozenStepMLP,
    _compute_train_norm,
    _forward_packed,
    _pack_split_tensors,
)


def test_vectorized_mlp_matches_per_trace_forward() -> None:
    torch.manual_seed(0)
    hidden = 16
    rows = [
        {"id": "a", "outcome_y": 1, "first_error_step": -1},
        {"id": "b", "outcome_y": 0, "first_error_step": 1},
        {"id": "c", "outcome_y": 0, "first_error_step": 0},
    ]
    embs = {
        "a": {"h0": torch.randn(hidden), "h_steps": torch.randn(3, hidden), "step_valid": [True, True, True], "step_tok_lens": [5, 5, 5]},
        "b": {"h0": torch.randn(hidden), "h_steps": torch.randn(4, hidden), "step_valid": [True, True, True, True], "step_tok_lens": [5, 5, 5, 5]},
        "c": {"h0": torch.randn(hidden), "h_steps": torch.randn(2, hidden), "step_valid": [True, False], "step_tok_lens": [5, 0]},
    }
    mean, std = _compute_train_norm(embs, ["a", "b", "c"])
    pk = _pack_split_tensors(rows, embs, mean, std, torch.device("cpu"))
    mlp = FrozenStepMLP(hidden_size=hidden, d_hid=32, dropout=0.0, init_bias=0.0).eval()

    out_batch = _forward_packed(mlp, "mlp", pk, [2, 0])
    for z_vec, rid in zip(out_batch, ["c", "a"]):
        h0 = (embs[rid]["h0"] - mean) / std
        hs = (embs[rid]["h_steps"] - mean) / std
        prev = torch.cat([h0.unsqueeze(0), hs[:-1]], dim=0)
        z_ref = mlp.forward_flat(torch.cat([hs, hs - prev], dim=-1))
        assert torch.allclose(z_vec, z_ref, atol=1e-5)
