"""Unit tests for src/utils/step_value_lora.py (fast CPU tests, no GPU needed)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.utils.gen_ab_lora import EncodedTrace, inject_lora, set_active_adapter
from src.utils.outcome_core import survival_outcome_nll
from src.utils.processbench_eval import calibrate_youden_threshold
from src.utils.step_value_lora import (
    StepValueHead,
    build_combined_train_and_pairs,
    build_prm800k_train_and_pairs,
    compute_pair_step_grads,
    compute_sibling_match_weights,
    compute_step_value_readouts,
    extract_trace_step_hidden,
    first_error_log_posterior,
    load_step_value_ckpt,
    pairwise_softmin_loss,
    population_nll_from_log_p_pass,
    prefix_valid_step_bce,
    save_step_value_ckpt,
    soft_min_validity,
    survival_nll_from_validity_logits,
)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden, hidden)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.embed(input_ids)
        h = x + torch.tanh(self.o_proj(torch.relu(self.q_proj(x))))
        return SimpleNamespace(last_hidden_state=h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab=vocab, hidden=hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def test_survival_nll_matches_outcome_core_and_is_stable() -> None:
    torch.manual_seed(0)
    for z_vals in (
        [2.2, 2.2, 2.2, 2.2],
        [-5.0, 3.0, 1.5, -0.5, 4.0],
        [18.0, 18.0, 18.0],
        [-18.0, -18.0, -18.0],
        [2.0] * 40,
    ):
        z = torch.tensor(z_vals, dtype=torch.float32)
        mask = torch.ones((1, len(z_vals)), dtype=torch.bool)
        for y in (0.0, 1.0):
            nll, log_p1 = survival_nll_from_validity_logits(z, y)
            # In outcome_core, input is hazard logit = -validity_logit
            ref_nll, ref_p1 = survival_outcome_nll((-z).unsqueeze(0), mask, torch.tensor([y]))
            assert torch.isfinite(nll)
            assert torch.isfinite(log_p1)
            assert abs(float(nll.item()) - float(ref_nll.item())) < 1e-5
            assert abs(math.exp(float(log_p1.item())) - float(ref_p1.item())) < 1e-5


def test_survival_gradient_concentrates_blame_on_lowest_validity_step() -> None:
    z = torch.tensor([3.0, 2.5, -1.0, 2.0, 3.5], dtype=torch.float32, requires_grad=True)
    nll_fail, _ = survival_nll_from_validity_logits(z, 0.0)
    g_fail = torch.autograd.grad(nll_fail, z)[0]
    # On y=0, gradient pushes z DOWN (positive grad), largest magnitude at step 2 (z=-1.0)
    assert (g_fail > 0).all()
    assert int(torch.argmax(g_fail).item()) == 2

    nll_pass, _ = survival_nll_from_validity_logits(z, 1.0)
    g_pass = torch.autograd.grad(nll_pass, z)[0]
    # On y=1, gradient pushes every z UP (negative grad)
    assert (g_pass < 0).all()


def test_first_error_posterior_sums_to_failure_probability() -> None:
    z = torch.tensor([2.0, 1.5, -0.3, 0.8, 2.5], dtype=torch.float32)
    log_q = first_error_log_posterior(z)
    q = torch.exp(log_q)
    p_pass = torch.prod(torch.sigmoid(z))
    assert abs(float(q.sum().item()) - float((1.0 - p_pass).item())) < 1e-5

    # Readout helper matches PyTorch log-posterior
    ro = compute_step_value_readouts(z.numpy(), np.array([10, 12, 8, 9, 11]))
    np.testing.assert_allclose(ro["first_error_post"], log_q.numpy(), atol=1e-6)
    assert abs(ro["traj_err_surv"] - float((-torch.log(p_pass)).item())) < 1e-5


def test_soft_min_validity_has_zero_length_bias() -> None:
    for c in (-2.5, 0.0, 1.7, 3.0):
        s3 = float(soft_min_validity(torch.full((3,), c), kappa=1.0).item())
        s30 = float(soft_min_validity(torch.full((30,), c), kappa=1.0).item())
        assert abs(s3 - c) < 1e-5
        assert abs(s30 - c) < 1e-5
    z = torch.tensor([2.0, -1.5, 3.0, 0.5])
    s_sharp = float(soft_min_validity(z, kappa=50.0).item())
    assert abs(s_sharp - (-1.5)) < 0.05


def test_divergence_aligned_reduces_to_hybrid_when_unmatched_and_steers_when_matched() -> None:
    z_pos = torch.tensor([2.5, 2.2, 2.8], dtype=torch.float32)
    z_neg = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32, requires_grad=True)

    # 1. Zero match weights -> exact match to within_task_hybrid
    zeros = torch.zeros(4)
    l_hyb, _ = pairwise_softmin_loss(z_pos, z_neg, kappa=1.0, beta=1.0)
    l_div0, st0 = pairwise_softmin_loss(
        z_pos, z_neg, kappa=1.0, beta=1.0, match_weights_neg=zeros, gamma_div=1.5, match_anchor_weight=0.25
    )
    assert abs(float(l_hyb.item()) - float(l_div0.item())) < 1e-6
    assert st0["anchor_loss"] == 0.0

    # 2. Matched prefix [1, 1, 0, 0] -> negative gradient concentrates on diverged steps 2, 3
    mw = torch.tensor([1.0, 1.0, 0.0, 0.0])
    l_div, _ = pairwise_softmin_loss(
        z_pos, z_neg, kappa=1.0, beta=1.0, match_weights_neg=mw, gamma_div=1.5, match_anchor_weight=0.25
    )
    g_neg = torch.autograd.grad(l_div, z_neg)[0]
    # Matched prefix steps get pushed UP (smaller/negative grad), diverged steps get pushed DOWN (larger positive grad)
    assert float(g_neg[2].item()) > float(g_neg[0].item())
    assert float(g_neg[3].item()) > float(g_neg[1].item())
    assert float(g_neg[2].item()) > 0.0


def test_sibling_match_weights_identifies_shared_prefix() -> None:
    prompt = torch.zeros(8)
    shared1 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    shared2 = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    pos3 = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    neg3 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    steps_pos = torch.stack([shared1, shared2, pos3])
    steps_neg = torch.stack([shared1, shared2, neg3])
    mw, sims = compute_sibling_match_weights(prompt, steps_pos, prompt, steps_neg, tau_lo=0.75, tau_hi=0.95, window=1)
    assert float(mw[0].item()) > 0.99
    assert float(mw[1].item()) > 0.99
    assert float(mw[2].item()) == 0.0
    assert float(sims[2].item()) < 0.1


def test_two_phase_pair_backprop_matches_joint_backprop() -> None:
    torch.manual_seed(7)
    m_joint = _TinyCausalLM(vocab=32, hidden=16)
    inject_lora(m_joint, target_modules=["q_proj", "o_proj"], r=4, alpha=8.0, dropout=0.0, adapter_names=("step",))
    h_joint = StepValueHead(hidden_size=16, init_bias=2.2)

    m_two = _TinyCausalLM(vocab=32, hidden=16)
    inject_lora(m_two, target_modules=["q_proj", "o_proj"], r=4, alpha=8.0, dropout=0.0, adapter_names=("step",))
    h_two = StepValueHead(hidden_size=16, init_bias=2.2)
    m_two.load_state_dict(m_joint.state_dict())
    h_two.load_state_dict(h_joint.state_dict())

    params_joint = set_active_adapter(m_joint, "step", trainable=True) + list(h_joint.parameters())
    params_two = set_active_adapter(m_two, "step", trainable=True) + list(h_two.parameters())

    enc_pos = EncodedTrace(
        input_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        labels=[-100, -100, 3, 4, 5, 6, 7, 8],
        prompt_len=2,
        step_spans=[(2, 4), (4, 6), (6, 8)],
        truncated=False,
    )
    enc_neg = EncodedTrace(
        input_ids=[1, 2, 3, 4, 9, 10, 11, 12, 13],
        labels=[-100, -100, 3, 4, 9, 10, 11, 12, 13],
        prompt_len=2,
        step_spans=[(2, 4), (4, 7), (7, 9)],
        truncated=False,
    )
    dev = torch.device("cpu")

    # Joint backprop
    p_pos, s_pos, vp = extract_trace_step_hidden(m_joint, enc_pos, dev)
    p_neg, s_neg, vn = extract_trace_step_hidden(m_joint, enc_neg, dev)
    mw, _ = compute_sibling_match_weights(p_pos, s_pos, p_neg, s_neg, tau_lo=0.3, tau_hi=0.9, window=1)
    z_pos = h_joint(s_pos)
    z_neg = h_joint(s_neg)
    loss_j, _ = pairwise_softmin_loss(
        z_pos,
        z_neg,
        kappa=1.0,
        beta=1.0,
        valid_pos=torch.tensor(vp),
        valid_neg=torch.tensor(vn),
        match_weights_neg=mw,
        gamma_div=1.5,
        match_anchor_weight=0.25,
    )
    (loss_j * 0.5).backward()

    # 2-phase single-trace backprop
    with torch.no_grad():
        p_pos2, s_pos2, vp2 = extract_trace_step_hidden(m_two, enc_pos, dev)
        p_neg2, s_neg2, vn2 = extract_trace_step_hidden(m_two, enc_neg, dev)
        mw2, _ = compute_sibling_match_weights(p_pos2, s_pos2, p_neg2, s_neg2, tau_lo=0.3, tau_hi=0.9, window=1)
        z_pos_det = h_two(s_pos2)
        z_neg_det = h_two(s_neg2)
    g_pos, g_neg, _ = compute_pair_step_grads(
        z_pos_det,
        z_neg_det,
        kappa=1.0,
        beta=1.0,
        valid_pos=torch.tensor(vp2),
        valid_neg=torch.tensor(vn2),
        match_weights_neg=mw2,
        gamma_div=1.5,
        match_anchor_weight=0.25,
        loss_scale=0.5,
    )
    _, s_pos2_g, _ = extract_trace_step_hidden(m_two, enc_pos, dev)
    (h_two(s_pos2_g) * g_pos).sum().backward()
    _, s_neg2_g, _ = extract_trace_step_hidden(m_two, enc_neg, dev)
    (h_two(s_neg2_g) * g_neg).sum().backward()

    max_diff = 0.0
    for pj, pt in zip(params_joint, params_two):
        assert pj.grad is not None and pt.grad is not None
        max_diff = max(max_diff, float((pj.grad - pt.grad).abs().max().item()))
    assert max_diff < 1e-5, f"2-phase vs joint max grad diff = {max_diff}"


def test_checkpoint_roundtrip_and_split_builder(tmp_path: Path) -> None:
    torch.manual_seed(3)
    m1 = _TinyCausalLM(vocab=32, hidden=16)
    inject_lora(m1, target_modules=["q_proj", "o_proj"], r=4, alpha=8.0, dropout=0.0, adapter_names=("step",))
    h1 = StepValueHead(hidden_size=16, init_bias=2.2)
    for p in m1.parameters():
        if p.requires_grad:
            p.data.normal_(0.0, 0.1)

    ckpt = tmp_path / "ckpt.pt"
    save_step_value_ckpt(m1, h1, "step", ckpt, metadata={"step": 42})

    m2 = _TinyCausalLM(vocab=32, hidden=16)
    m2.load_state_dict(_TinyCausalLM(vocab=32, hidden=16).state_dict())
    # Copy base weights so only LoRA + head come from checkpoint
    m2.model.embed.load_state_dict(m1.model.embed.state_dict())
    m2.model.q_proj.load_state_dict(m1.model.q_proj.base_layer.state_dict())
    m2.model.o_proj.load_state_dict(m1.model.o_proj.base_layer.state_dict())
    inject_lora(m2, target_modules=["q_proj", "o_proj"], r=4, alpha=8.0, dropout=0.0, adapter_names=("step",))
    h2 = StepValueHead(hidden_size=16, init_bias=0.0)
    meta = load_step_value_ckpt(m2, h2, "step", ckpt)
    assert meta["step"] == 42

    enc = EncodedTrace(
        input_ids=[1, 2, 3, 4, 5, 6],
        labels=[-100, -100, 3, 4, 5, 6],
        prompt_len=2,
        step_spans=[(2, 4), (4, 6)],
        truncated=False,
    )
    _, s1, _ = extract_trace_step_hidden(m1, enc, torch.device("cpu"))
    _, s2, _ = extract_trace_step_hidden(m2, enc, torch.device("cpu"))
    torch.testing.assert_close(h1(s1), h2(s2))

    # Split builder & class weights
    rows = [
        {"id": "a1", "task_id": "t1", "outcome_y": 1},
        {"id": "a2", "task_id": "t1", "outcome_y": 0},
        {"id": "a3", "task_id": "t1", "outcome_y": 0},
        {"id": "b1", "task_id": "t2", "outcome_y": 0},
        {"id": "c1", "task_id": "t3", "outcome_y": 1},
    ]
    tr, pairs, (wp, wn) = build_prm800k_train_and_pairs(rows)
    assert len(tr) == 5
    assert len(pairs) == 2
    assert all(p["task_id"] == n["task_id"] == "t1" for p, n in pairs)
    # E[w_y] = (2 * wp + 3 * wn) / 5 == 1.0
    assert abs((2 * wp + 3 * wn) / 5.0 - 1.0) < 1e-6

    # Population NLL sanity
    pnll = population_nll_from_log_p_pass(torch.tensor([-0.2, -3.0]), torch.tensor([1.0, 0.0]), wp, wn)
    assert torch.isfinite(pnll).all()


def test_prefix_valid_step_bce_matches_first_error_posterior_and_survival() -> None:
    z = torch.tensor([2.5, 1.8, -0.4, 0.2, -1.5], dtype=torch.float32)
    log_q = first_error_log_posterior(z)
    # Erroneous trace with t* = 2: exact equality to -log q_{t*}
    loss_err, n_err = prefix_valid_step_bce(z, first_error_step=2)
    assert n_err == 3
    assert abs(float(loss_err.item()) - float((-log_q[2]).item())) < 1e-5
    # Verify post-error steps (3, 4) receive ZERO gradient
    z_g = z.clone().requires_grad_(True)
    l_g, _ = prefix_valid_step_bce(z_g, first_error_step=2)
    g = torch.autograd.grad(l_g, z_g)[0]
    assert float(g[3].abs().item()) == 0.0 and float(g[4].abs().item()) == 0.0
    assert float(g[0].item()) < 0.0 and float(g[1].item()) < 0.0 and float(g[2].item()) > 0.0

    # Error-free trace (first_error_step == -1): exact equality to survival NLL for y=1
    loss_cor, n_cor = prefix_valid_step_bce(z, first_error_step=-1)
    nll_pass, _ = survival_nll_from_validity_logits(z, 1.0)
    assert n_cor == 5
    assert abs(float(loss_cor.item()) - float(nll_pass.item())) < 1e-5


def test_youden_threshold_invariant_to_class_imbalance_and_combined_builder() -> None:
    rng = np.random.default_rng(0)
    # 90% error / 10% pass skewed validation set: errors ~ N(2, 0.5), passes ~ N(-2, 0.5)
    err_scores = rng.normal(2.0, 0.5, size=900)
    cor_scores = rng.normal(-2.0, 0.5, size=100)
    scores = np.concatenate([err_scores, cor_scores])
    y_err = np.concatenate([np.ones(900, dtype=np.int64), np.zeros(100, dtype=np.int64)])
    thr = calibrate_youden_threshold(scores, y_err)
    assert -1.0 < thr < 1.0, f"Youden threshold should lie near 0, got {thr}"

    # Combined builder keeps task_id collisions strictly separated across datasets
    ds_a = [{"id": "1", "task_id": "t0", "outcome_y": 1}]
    ds_b = [{"id": "1", "task_id": "t0", "outcome_y": 0}]
    rows, pairs, _ = build_combined_train_and_pairs([("prm", ds_a), ("act", ds_b)])
    assert len(rows) == 2
    assert len(pairs) == 0, "Different datasets sharing raw task_id 't0' must NOT be paired"
