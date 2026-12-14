"""Candidate scoring against a model with known next-token probabilities, the thinking cut, the trace format."""

from __future__ import annotations

import types

import numpy as np
import torch

from src.experiments.c002_single_survival_scorer.judge_baseline.judge import (
    candidate_logprobs,
    cut_thinking,
    trace_text,
)


class BigramModel(torch.nn.Module):
    """logits at a position depend on the token at that position only: a table of next-token logits."""

    def __init__(self, vocab: int):
        super().__init__()
        torch.manual_seed(0)
        self.table = torch.nn.Parameter(torch.randn(vocab, vocab))

    def forward(self, input_ids, attention_mask):
        return types.SimpleNamespace(logits=self.table[input_ids])


def test_candidate_logprobs_match_the_chain_rule_and_ignore_padding_and_chunking():
    model = BigramModel(11)
    logp = torch.log_softmax(model.table.detach(), dim=-1)
    prefix = [3, 7, 2]
    cands = [[4], [5, 1], [6, 6, 9]]
    want = [float(logp[2, 4]), float(logp[2, 5] + logp[5, 1]), float(logp[2, 6] + logp[6, 6] + logp[6, 9])]
    for budget in (6, 1000):  # one candidate per forward pass, and all in one
        got = candidate_logprobs(model, prefix, cands, pad_id=0, tokens_per_forward=budget)
        assert np.allclose(got, want, atol=1e-5)
    # the number must end: the next token is neither 8 nor 9
    p = torch.softmax(model.table.detach(), dim=-1)
    ended = [w + float(torch.log(1 - p[last, 8] - p[last, 9])) for w, last in zip(want, (4, 1, 9))]
    got = candidate_logprobs(model, prefix, cands, pad_id=0, tokens_per_forward=1000, not_next=[8, 9])
    assert np.allclose(got, ended, atol=1e-5)


def test_trace_text_matches_the_embedding_format():
    assert trace_text("P", ["a", "b"]) == "Problem:\nP\n\nStep 1:\na\n\nStep 2:\nb\n\n"


def test_cut_thinking_stops_at_the_first_closing_tag_or_stop_token():
    assert cut_thinking([5, 6, 99, 7, 0], think_end_id=99, stop_ids={0}) == ([5, 6], True)
    assert cut_thinking([5, 0, 99], think_end_id=99, stop_ids={0}) == ([5], False)      # the model stopped without closing
    assert cut_thinking([5, 6, 7], think_end_id=99, stop_ids={0}) == ([5, 6, 7], False)  # ran out of tokens
