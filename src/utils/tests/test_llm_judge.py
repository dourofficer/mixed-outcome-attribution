"""Tests verifying exact numerical equivalence of KV-cached candidate_logprobs_kv vs reference candidate_logprobs."""

from __future__ import annotations

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from src.utils.llm_judge import candidate_logprobs, candidate_logprobs_kv, cut_thinking, format_sibling_message, prose_block


def test_kv_cached_candidate_logprobs_matches_reference():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=2)
    model = GPT2LMHeadModel(cfg).eval()
    prefix = [1, 5, 9, 12, 3, 7, 14]
    candidates = [[2], [10], [2, 4], [11, 8, 6], [15, 1]]
    not_next = [2, 3, 4, 5]

    ref = candidate_logprobs(model, prefix, candidates, pad_id=0, tokens_per_forward=128, not_next=not_next)
    fast = candidate_logprobs_kv(model, prefix, candidates, not_next=not_next)
    np.testing.assert_allclose(fast, ref, atol=1e-4, rtol=1e-4)


def test_kv_cached_without_not_next_matches_reference():
    torch.manual_seed(1)
    cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=2)
    model = GPT2LMHeadModel(cfg).eval()
    prefix = [4, 6, 8, 10]
    candidates = [[1], [3, 5], [7, 9, 11]]

    ref = candidate_logprobs(model, prefix, candidates, pad_id=0, tokens_per_forward=128, not_next=None)
    fast = candidate_logprobs_kv(model, prefix, candidates, not_next=None)
    np.testing.assert_allclose(fast, ref, atol=1e-4, rtol=1e-4)


def test_cut_thinking():
    assert cut_thinking([1, 2, 99, 3, 4], think_end_id=99, stop_ids={0}) == ([1, 2], True)
    assert cut_thinking([1, 2, 0, 99], think_end_id=99, stop_ids={0}) == ([1, 2], False)
    assert cut_thinking([1, 2, 3], think_end_id=99, stop_ids={0}) == ([1, 2, 3], False)


def test_prose_block_and_sibling_formatting():
    ref = ["First do x.", "Therefore answer is 42."]
    fail = ["Wrong start.", "Wrong end."]
    assert prose_block(ref) == "First do x.\n\nTherefore answer is 42."
    msg = format_sibling_message("P:{prompt}\nF:{fail_steps}\nR:{ref_prose}\nL:{ref_last_step}", "q", ref, fail)
    assert "Step 1:\nWrong start." in msg
    assert "Step 1:\nFirst do x." not in msg
    assert "L:Therefore answer is 42." in msg
