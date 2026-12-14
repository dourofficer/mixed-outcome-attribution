"""Unit tests for generative two-LoRA Bayes-factor core utilities."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.gen_ab_lora import (
    build_actprm_arm_splits,
    compute_all_readouts,
    compute_masked_lm_loss,
    fit_val_calibrator,
    format_and_encode_trace,
    inject_lora,
    load_lora_adapter,
    save_lora_adapter,
    score_trace_step_logprobs,
    set_active_adapter,
)


class _WhitespaceCharTokenizer:
    """Minimal deterministic tokenizer with exact character offsets for CPU unit tests."""

    eos_token_id = 1

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1}

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = True):
        ids, offsets = [], []
        i = 0
        n = len(text)
        while i < n:
            j = i + 1
            if text[i].isalnum():
                while j < n and text[j].isalnum():
                    j += 1
            tok = text[i:j]
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
            ids.append(self._vocab[tok])
            offsets.append((i, j))
            i = j
        return {"input_ids": ids, "offset_mapping": offsets}


class _ToyCausalLM(nn.Module):
    """Tiny causal LM exposing .model and .lm_head for exact loss/LoRA/scoring tests."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Expose `.model` matching HuggingFace CausalLM interface
        outer = self

        class _Backbone(nn.Module):
            def forward(self, input_ids, attention_mask=None, use_cache=False):
                h = outer.embed(input_ids)
                # Causal prefix mean + linear projections so logits depend strictly causally on prefix
                cumsum = torch.cumsum(h, dim=1)
                denom = torch.arange(1, h.size(1) + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
                h = outer.out_proj(torch.tanh(outer.q_proj(cumsum / denom)))
                return SimpleNamespace(last_hidden_state=h)

        self.model = _Backbone()

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def test_format_and_encode_trace_exact_spans_and_prompt_mask():
    tok = _WhitespaceCharTokenizer()
    steps = ["First compute 2 + 2 = 4.", "Then multiply 4 * 3 = 12.", "Answer is 12."]
    enc = format_and_encode_trace("Find (2+2)*3.", steps, tok, max_seq_len=512, append_eos=True)

    assert not enc.truncated
    assert enc.prompt_len > 0
    assert all(l == -100 for l in enc.labels[: enc.prompt_len])
    assert all(l == tid for l, tid in zip(enc.labels[enc.prompt_len :], enc.input_ids[enc.prompt_len :]))
    assert enc.input_ids[-1] == tok.eos_token_id

    # Spans partition solution tokens (excluding final EOS) contiguously with no gaps/overlap
    assert enc.step_spans[0][0] == enc.prompt_len
    assert enc.step_spans[-1][1] == len(enc.input_ids) - 1
    for t in range(len(steps)):
        s, e = enc.step_spans[t]
        assert e > s
        if t > 0:
            assert s == enc.step_spans[t - 1][1]


def test_lora_zero_init_switching_and_save_load(tmp_path: Path):
    torch.manual_seed(0)
    model = _ToyCausalLM(vocab_size=64, hidden_size=16)
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        base_logits = model(x).logits.clone()

    replaced, n_trainable = inject_lora(model, target_modules=["q_proj", "out_proj"], r=4, alpha=8.0, dropout=0.0, adapter_names=("A", "B"))
    assert len(replaced) == 2
    assert n_trainable > 0

    # At init (B=0), adapter A, adapter B, and base all give identical logits
    with torch.no_grad():
        set_active_adapter(model, "A")
        assert torch.allclose(model(x).logits, base_logits, atol=1e-6)
        set_active_adapter(model, "B")
        assert torch.allclose(model(x).logits, base_logits, atol=1e-6)
        set_active_adapter(model, None)
        assert torch.allclose(model(x).logits, base_logits, atol=1e-6)

    # Perturb only adapter A and verify B remains identical to base
    params_a = set_active_adapter(model, "A", trainable=True)
    for p in params_a:
        p.data.fill_(0.1)
    with torch.no_grad():
        set_active_adapter(model, "A")
        logits_a = model(x).logits.clone()
        set_active_adapter(model, "B")
        logits_b = model(x).logits.clone()
    assert not torch.allclose(logits_a, base_logits, atol=1e-4)
    assert torch.allclose(logits_b, base_logits, atol=1e-6)

    # Save A, load into B, verify B now matches A exactly
    ckpt = tmp_path / "lora_a.pt"
    save_lora_adapter(model, "A", ckpt, metadata={"step": 10})
    meta = load_lora_adapter(model, "B", ckpt)
    assert meta["step"] == 10
    with torch.no_grad():
        set_active_adapter(model, "B")
        assert torch.allclose(model(x).logits, logits_a, atol=1e-6)


def test_masked_lm_loss_and_step_logprobs_match_full_logits():
    torch.manual_seed(42)
    tok = _WhitespaceCharTokenizer()
    steps = ["Step one text.", "Step two text.", "Step three text."]
    enc = format_and_encode_trace("Solve x.", steps, tok, max_seq_len=256, append_eos=True)
    vocab_size = max(enc.input_ids) + 10
    model = _ToyCausalLM(vocab_size=vocab_size, hidden_size=16)

    input_ids = torch.tensor([enc.input_ids], dtype=torch.long)
    labels = torch.tensor([enc.labels], dtype=torch.long)

    # Exact equality between chunked valid-only loss and standard full-logits CE loss
    fast_loss, n_valid = compute_masked_lm_loss(model, input_ids, labels, chunk_size=4)
    full_logits = model(input_ids).logits
    ref_loss = F.cross_entropy(
        full_logits[:, :-1, :].reshape(-1, vocab_size).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    assert n_valid == len(enc.input_ids) - enc.prompt_len
    assert torch.allclose(fast_loss, ref_loss, atol=1e-5)

    # Exact equality between step_logps sum and full-logits token log_softmax
    step_logps, step_lens = score_trace_step_logprobs(model, enc, device=torch.device("cpu"), chunk_size=4)
    with torch.no_grad():
        log_probs = F.log_softmax(full_logits[0, :-1, :].float(), dim=-1)
        tok_lp = log_probs[torch.arange(len(enc.input_ids) - 1), input_ids[0, 1:]].numpy()
    for t, (s, e) in enumerate(enc.step_spans):
        ref_step_lp = float(np.sum(tok_lp[s - 1 : e - 1]))
        assert step_lens[t] == (e - s)
        assert step_logps[t] == pytest.approx(ref_step_lp, abs=1e-5)


def test_build_actprm_arm_splits_invariants():
    rows = []
    # 5 mixed tasks, 8 all-pass tasks, 12 all-fail tasks (K=2)
    idx = 0
    for t in range(5):
        rows.append({"id": f"r{idx}", "task_id": f"m{t}", "outcome_y": 1}); idx += 1
        rows.append({"id": f"r{idx}", "task_id": f"m{t}", "outcome_y": 0}); idx += 1
    for t in range(8):
        rows.append({"id": f"r{idx}", "task_id": f"p{t}", "outcome_y": 1}); idx += 1
        rows.append({"id": f"r{idx}", "task_id": f"p{t}", "outcome_y": 1}); idx += 1
    for t in range(12):
        rows.append({"id": f"r{idx}", "task_id": f"f{t}", "outcome_y": 0}); idx += 1
        rows.append({"id": f"r{idx}", "task_id": f"f{t}", "outcome_y": 0}); idx += 1

    arms = build_actprm_arm_splits(rows, seed=123)
    m_pos, m_neg = arms["mixed_within_task"]
    pm_pos, pm_neg = arms["pooled_matched"]
    pf_pos, pf_neg = arms["pooled_full"]

    assert len(m_pos) == 5 and len(m_neg) == 5
    assert {r["task_id"] for r in m_pos} == {r["task_id"] for r in m_neg}
    assert all(r["outcome_y"] == 1 for r in m_pos)
    assert all(r["outcome_y"] == 0 for r in m_neg)

    assert len(pm_pos) == 5 and len(pm_neg) == 5
    assert len({r["id"] for r in pm_pos}) == 5
    assert len({r["id"] for r in pm_neg}) == 5
    assert all(r["outcome_y"] == 1 for r in pm_pos)
    assert all(r["outcome_y"] == 0 for r in pm_neg)

    assert len(pf_pos) == 21 and len(pf_neg) == 29


def test_readouts_identity_and_planted_error_recovery():
    # When p_A == p_B, all Bayes-factor readouts are identically 0
    lp = np.array([-5.0, -4.0, -6.0, -3.0])
    lens = np.array([10, 10, 10, 10])
    r0 = compute_all_readouts(lp, lp, lens)
    for key in ("prob_drop", "prob_drop_cal", "neg_llr", "neg_llr_per_tok", "changepoint_llr"):
        assert np.allclose(r0[key], 0.0, atol=1e-12)

    # Planted error at step 2 where prob drops sharply from ~0.5 to ~0.05, followed by even more
    # negative logit drop later (simulating logit-stretch late firing on raw -llr)
    # V_0=0.55, V_1=0.55, V_2=0.05 (drop 0.50!), V_3=0.001 (drop 0.049, but logit drop -3.96 > -3.14!)
    logp_b = np.array([-10.0, -10.0, -10.0, -10.0])
    llr = np.array([0.2, 0.0, -3.14, -3.96])
    logp_a = logp_b + llr
    r = compute_all_readouts(logp_a, logp_b, lens)
    assert int(np.argmax(r["prob_drop"])) == 2  # primary probability drop catches earliest cliff!
    assert int(np.argmax(r["neg_llr"])) == 3    # raw logit drop fires late as theory predicts!

    # Calibrator test on separable synthetic validation set
    val_a = [np.array([-5.0, -5.0]), np.array([-5.0, -5.0]), np.array([-10.0, -10.0]), np.array([-10.0, -10.0])]
    val_b = [np.array([-7.0, -7.0]), np.array([-8.0, -8.0]), np.array([-5.0, -5.0]), np.array([-6.0, -6.0])]
    val_l = [np.array([10, 10])] * 4
    val_y = [1, 1, 0, 0]
    cal = fit_val_calibrator(val_a, val_b, val_l, val_y)
    assert cal.alpha_raw > 0.0
    assert cal.val_auroc_raw == pytest.approx(1.0)
