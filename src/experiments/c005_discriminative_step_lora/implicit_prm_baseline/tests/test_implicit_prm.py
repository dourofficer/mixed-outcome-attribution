"""Unit tests for C005 Implicit PRM baselines (chunked log-prob exactness, DPO 2-phase grad, readouts)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.core import (
    compute_implicit_prm_readouts,
    extract_batch_logp_sums,
    score_batch_step_logprobs,
)
from src.utils.gen_ab_lora import EncodedTrace


class _ToyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = torch.tanh(self.proj(self.emb(input_ids)))
        return (h,)


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.model = _ToyBackbone(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


def _make_enc(ids: list[int], prompt_len: int, spans: list[tuple[int, int]]) -> EncodedTrace:
    labels = [-100] * prompt_len + ids[prompt_len:]
    return EncodedTrace(input_ids=ids, labels=labels, prompt_len=prompt_len, step_spans=spans, truncated=False)


def test_chunked_logp_sums_and_grads_exact() -> None:
    torch.manual_seed(0)
    m = _ToyCausalLM(vocab_size=37, hidden_size=12)
    e1 = _make_enc([1, 2, 3, 4, 5, 6, 7], prompt_len=2, spans=[(2, 4), (4, 7)])
    e2 = _make_enc([2, 3, 4, 5, 6, 7, 8, 9, 10], prompt_len=3, spans=[(3, 6), (6, 9)])

    # Exact unchunked reference
    ref_sums = []
    for e in (e1, e2):
        ids = torch.tensor([e.input_ids], dtype=torch.long)
        h = m.model(ids)[0][0]
        logits = m.lm_head(h[:-1]).float()
        lsm = F.log_softmax(logits, dim=-1)
        sol_s, sol_e = e.prompt_len, len(e.input_ids)
        tgt = ids[0, sol_s:sol_e]
        s = lsm[sol_s - 1 : sol_e - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum()
        ref_sums.append(s)

    ref_loss = ref_sums[0] - 0.5 * ref_sums[1]
    ref_loss.backward()
    ref_grads = [p.grad.detach().clone() for p in m.parameters()]
    m.zero_grad()

    # Batched chunked (chunk_size=2 forces multi-chunk checkpointing)
    batched = extract_batch_logp_sums(m, [e1, e2], torch.device("cpu"), pad_token_id=0, chunk_size=2)
    for b_v, r_v in zip(batched, ref_sums):
        assert math.isclose(float(b_v.item()), float(r_v.item()), rel_tol=1e-5, abs_tol=1e-5)

    batched_loss = batched[0] - 0.5 * batched[1]
    batched_loss.backward()
    for p, rg in zip(m.parameters(), ref_grads):
        assert p.grad is not None
        assert torch.allclose(p.grad, rg, atol=1e-5, rtol=1e-4)


def test_batched_step_logprobs_and_two_phase_dpo_grad() -> None:
    torch.manual_seed(1)
    m = _ToyCausalLM(vocab_size=29, hidden_size=10)
    e_pos = _make_enc([1, 2, 3, 4, 5, 6], prompt_len=2, spans=[(2, 4), (4, 6)])
    e_neg = _make_enc([1, 2, 7, 8, 9, 10, 11], prompt_len=2, spans=[(2, 5), (5, 7)])

    # Step logprobs sum matches total logp sum
    step_res = score_batch_step_logprobs(m, [e_pos, e_neg], torch.device("cpu"), chunk_size=2)
    with torch.no_grad():
        tot_res = extract_batch_logp_sums(m, [e_pos, e_neg], torch.device("cpu"), chunk_size=2)
    for (s_lps, s_lens), t_lp in zip(step_res, tot_res):
        assert math.isclose(sum(s_lps), float(t_lp.item()), rel_tol=1e-5, abs_tol=1e-5)
        assert sum(s_lens) > 0

    # Verify two-phase DPO gradient equals direct softplus(-(r_pos - r_neg)) gradient
    beta = 0.05
    ref_p, ref_n = -12.3, -15.7
    lps = extract_batch_logp_sums(m, [e_pos, e_neg], torch.device("cpu"), chunk_size=2)
    rp = beta * (lps[0] - ref_p)
    rn = beta * (lps[1] - ref_n)
    F.softplus(-(rp - rn)).backward()
    direct_grads = [p.grad.detach().clone() for p in m.parameters()]
    m.zero_grad()

    with torch.no_grad():
        lps_ng = extract_batch_logp_sums(m, [e_pos, e_neg], torch.device("cpu"), chunk_size=2)
        rp_ng = beta * (float(lps_ng[0].item()) - ref_p)
        rn_ng = beta * (float(lps_ng[1].item()) - ref_n)
        w_p = float(torch.sigmoid(torch.tensor(-(rp_ng - rn_ng), dtype=torch.float64)).item())

    lps2 = extract_batch_logp_sums(m, [e_pos, e_neg], torch.device("cpu"), chunk_size=2)
    surr = (-w_p) * (beta * (lps2[0] - ref_p)) + (+w_p) * (beta * (lps2[1] - ref_n))
    surr.backward()
    for p, dg in zip(m.parameters(), direct_grads):
        assert p.grad is not None
        assert torch.allclose(p.grad, dg, atol=1e-6, rtol=1e-5)


def test_implicit_prm_readouts() -> None:
    # Step 2 has big negative reward drop (-2.0 over 10 tokens vs +0.1 elsewhere)
    ref = np.array([-10.0, -10.0, -10.0, -10.0])
    pol = np.array([-8.0, -8.0, -50.0, -10.0])
    lens = np.array([10, 10, 10, 10])
    ro = compute_implicit_prm_readouts(pol, ref, lens, beta=0.05)
    assert int(np.argmax(ro["neg_step_reward"])) == 2
    assert int(np.argmax(ro["neg_step_reward_norm"])) == 2
    assert int(np.argmax(ro["neg_prefix_reward"])) in (2, 3)
    assert math.isclose(float(ro["traj_reward"]), 0.05 * float(np.sum(pol - ref)), rel_tol=1e-6)
