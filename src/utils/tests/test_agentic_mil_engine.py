"""Unit tests for C009 shared agentic MIL engine (pooling, ABMIL linearity, readouts, decoupled clipping)."""

from __future__ import annotations

import numpy as np
import torch

from src.utils.agentic_mil_engine import (
    GatedABMILHead,
    TokenAttentionPool,
    VALID_POOLING_MODES,
    clip_decoupled_grads,
    compute_agentic_readouts_v2,
    evaluate_val_mixed,
    forward_mil_bag,
    pool_hidden_from_sequence,
    scatter_encoded_scores_to_full_trace,
)
from src.utils.agentic_v2 import AgenticEncodedTrace
from src.utils.step_value_lora import StepValueHead


def test_all_pooling_modes_shapes_and_action_selectivity() -> None:
    torch.manual_seed(0)
    # Sequence of length 12, hidden dim 16; step 0 spans [2, 10), action=[3, 5), tool=[5, 10)
    h = torch.zeros(12, 16)
    h[3:5] = 1.0  # action tokens
    h[5:10] = -3.0  # tool output tokens
    h[10:12] = 2.0  # step 1 pure action

    enc = AgenticEncodedTrace(
        input_ids=list(range(12)),
        prompt_len=2,
        step_spans=[(2, 10), (10, 12)],
        action_spans=[(3, 5), (10, 12)],
        action_status_spans=[(3, 6), (10, 12)],
        orig_step_indices=[1, 2],
        scoreable_mask=[True, True],
        truncated=False,
    )
    pooler = TokenAttentionPool(16, attn_dim=8)
    for mode in VALID_POOLING_MODES:
        sh, sv = pool_hidden_from_sequence(h, enc, mode, token_pooler=pooler if mode == "learned_token_attn" else None)
        assert sh.shape == (2, 16), f"bad shape for {mode}"
        assert sv == [True, True]
        if mode in ("action_only_mean", "action_only_last"):
            # Purely reads action tokens (+1.0), completely ignoring tool output (-3.0)!
            assert torch.allclose(sh[0], torch.ones(16))
        elif mode == "last_token":
            assert torch.allclose(sh[0], torch.full((16,), -3.0))
        elif mode == "action_plus_step_last":
            assert torch.allclose(sh[0], torch.full((16,), -1.0))


def test_gated_abmil_linearity_and_masking() -> None:
    torch.manual_seed(7)
    head = GatedABMILHead(16, attn_dim=12, init_bias=0.25)
    step_h = torch.randn(5, 16)
    mask = torch.tensor([True, True, True, False, False])
    out = forward_mil_bag(head, step_h, objective="abmil_gated", valid_mask=mask)
    bag = out["bag_logit"]
    z = out["step_logits"]
    a = out["attn_weights"]
    assert a is not None
    # Attention sums to 1 over valid steps and puts ~0 weight on masked steps
    assert torch.isclose(a.sum(), torch.tensor(1.0), atol=1e-5)
    assert float(a[3:].sum().item()) < 1e-6
    # Exact linearity identity: S_bag == sum_t a_t * z_t
    assert torch.isclose(bag, (a * z).sum(), atol=1e-5)


def test_all_symmetric_objectives_dispatch() -> None:
    torch.manual_seed(11)
    head = StepValueHead(16, init_bias=0.0)
    sh = torch.randn(6, 16)
    mask = torch.tensor([True, True, True, True, True, False])
    for obj in ("softmin", "sym_botk_softmin", "sym_botk_mean"):
        out = forward_mil_bag(head, sh, objective=obj, kappa=1.0, topk=3, valid_mask=mask)
        assert out["bag_logit"].ndim == 0
        assert out["step_logits"].shape == (6,)
        assert torch.isfinite(out["bag_logit"])


def test_readouts_and_scatter_preserve_exact_indices() -> None:
    z_enc = [2.0, 1.5, -1.2, -2.5]
    z_full = scatter_encoded_scores_to_full_trace(z_enc, [1, 2, 3, 4], n_orig_steps=5, fill_value=0.0)
    assert z_full == [0.0, 2.0, 1.5, -1.2, -2.5]
    mask = [False, True, True, True, True]
    ro = compute_agentic_readouts_v2(z_full, mask)
    for name, arr in ro.items():
        assert arr[0] == -np.inf, f"{name} failed to mask step 0"
    # First error occurs at index 3 (z = -1.2), while global min is index 4 (z = -2.5)
    assert int(np.argmax(ro["prob_drop"])) == 3
    assert int(np.argmax(ro["first_thresh_05"])) == 3
    assert int(np.argmax(ro["neg_logit"])) == 4


def test_decoupled_grad_clipping_protects_lora() -> None:
    p_lora = torch.nn.Parameter(torch.zeros(4))
    p_head = torch.nn.Parameter(torch.zeros(4))
    p_lora.grad = torch.tensor([0.1, 0.1, 0.1, 0.1])  # norm 0.2 < 1.0
    p_head.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])  # norm 10.0 >> 1.0
    gn_l, gn_h = clip_decoupled_grads([p_lora], [p_head], max_grad_norm=1.0)
    assert abs(gn_l - 0.2) < 1e-5
    assert abs(gn_h - 10.0) < 1e-5
    # LoRA gradient untouched despite huge head gradient!
    assert torch.allclose(p_lora.grad, torch.tensor([0.1, 0.1, 0.1, 0.1]))
    assert torch.isclose(p_head.grad.norm(), torch.tensor(1.0))


def test_evaluate_val_mixed_metrics() -> None:
    scored = [
        {"task_id": "t1", "outcome_y": 1, "bag_logit": 2.0, "step_logits": [0.0, 2.5, 2.0], "scoreable_mask": [False, True, True]},
        {"task_id": "t1", "outcome_y": 0, "bag_logit": -1.5, "step_logits": [0.0, 1.0, -2.0], "scoreable_mask": [False, True, True]},
        {"task_id": "t2", "outcome_y": 1, "bag_logit": 1.0, "step_logits": [0.0, 1.2, 1.0], "scoreable_mask": [False, True, True]},
        {"task_id": "t2", "outcome_y": 0, "bag_logit": -0.5, "step_logits": [0.0, -1.0, 0.5], "scoreable_mask": [False, True, True]},
    ]
    m = evaluate_val_mixed(scored)
    assert m["val_auroc"] == 1.0
    assert m["val_pair_acc"] == 1.0
    assert m["pos_fp"] == 0.0
