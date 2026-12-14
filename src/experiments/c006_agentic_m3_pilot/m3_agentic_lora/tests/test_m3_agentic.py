"""Unit tests for C006 M3 agentic encoding, soft-min invariance, readouts, and Top-k hit metrics."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.experiments.c006_agentic_m3_pilot.m3_agentic_lora.train import compute_class_weights
from src.utils.agentic_m3 import (
    aggregate_softmin_lse,
    analytic_random_hit_at_k,
    compute_agentic_readouts,
    eval_topk_hit,
    format_and_encode_agentic_trace,
)


class _DummyWordTokenizer:
    eos_token_id = 999999

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [abs(hash(tok)) % 50000 + 1 for tok in text.split()]


def test_dynamic_shrink_preserves_every_step_on_130_step_trace() -> None:
    tok = _DummyWordTokenizer()
    steps = [
        {
            "index": i,
            "agent": "WebSurfer" if i % 2 == 1 else "Orchestrator (thought)",
            "content": f"HEAD_{i} " + " ".join(f"w{j}" for j in range(400)) + f" TAIL_{i}",
        }
        for i in range(130)
    ]
    enc = format_and_encode_agentic_trace(
        "Solve this long web task",
        steps,
        tok,
        max_seq_len=4096,
        obs_max_tokens=512,
        reason_max_tokens=1024,
        dynamic_shrink_to_fit=True,
        append_eos=False,
    )
    assert len(enc.input_ids) <= 4096
    assert len(enc.step_spans) == 130
    assert all(e > s for s, e in enc.step_spans), "Every step must keep a non-empty span"
    assert enc.step_spans[-1][1] <= len(enc.input_ids)


def test_softmin_lse_is_length_invariant_and_respects_mask() -> None:
    c = 1.37
    z_short = torch.full((4,), c)
    z_long = torch.full((64,), c)
    assert math.isclose(aggregate_softmin_lse(z_short, kappa=1.0).item(), c, rel_tol=1e-5)
    assert math.isclose(aggregate_softmin_lse(z_long, kappa=1.0).item(), c, rel_tol=1e-5)

    # Masked step 0 with huge negative logit must not affect bag logit
    z_with_user = torch.tensor([-50.0, 2.0, 2.0, 2.0])
    mask = torch.tensor([False, True, True, True])
    assert math.isclose(aggregate_softmin_lse(z_with_user, valid_mask=mask, kappa=1.0).item(), 2.0, rel_tol=1e-5)


def test_readouts_ignore_non_scoreable_step0() -> None:
    z_a = np.array([-100.0, 3.0, 2.5, -2.0, -3.0])
    z_b = np.array([+100.0, 3.0, 2.5, -2.0, -3.0])
    mask = [False, True, True, True, True]
    ro_a = compute_agentic_readouts(z_a, mask)
    ro_b = compute_agentic_readouts(z_b, mask)
    for k in ("prob_drop", "first_error_post", "neg_logit"):
        assert np.isneginf(ro_a[k][0])
        assert np.allclose(ro_a[k][1:], ro_b[k][1:])
    # Earliest transition is at index 3 (2.5 -> -2.0), whereas neg_logit peaks at index 4 (-3.0)
    assert int(np.argmax(ro_a["prob_drop"])) == 3
    assert int(np.argmax(ro_a["first_error_post"])) == 3
    assert int(np.argmax(ro_a["neg_logit"])) == 4


def test_eval_topk_hit_single_and_multistep() -> None:
    # Trace 1: 5 steps, step 0 masked; scores rank [2, 4, 3, 1]; target=[3] -> top1=0, top3=1, top5=1
    # Trace 2: MP-Bench multi-step; scores rank [3, 1, 2, 4]; target=[2, 4] -> top1=0, top3=1, top5=1
    scores = [
        np.array([-np.inf, 0.1, 0.9, 0.5, 0.7]),
        np.array([-np.inf, 0.6, 0.4, 0.9, 0.2]),
    ]
    targets = [[3], [2, 4]]
    masks = [[False, True, True, True, True], [False, True, True, True, True]]
    res = eval_topk_hit(scores, targets, masks, ks=(1, 3, 5))
    assert res["n"] == 2
    assert res["top_k"]["top1"] == 0.0
    assert res["top_k"]["top3"] == 1.0
    assert res["top_k"]["top5"] == 1.0
    assert math.isclose(analytic_random_hit_at_k(10, 2, 1), 0.2)
    assert math.isclose(analytic_random_hit_at_k(10, 2, 10), 1.0)


def test_class_weights_balance_total_mass() -> None:
    rows = [{"outcome_y": 1}] * 1183 + [{"outcome_y": 0}] * 657
    w_pos, w_neg = compute_class_weights(rows)
    assert math.isclose(1183 * w_pos, 657 * w_neg, rel_tol=1e-9)
    assert math.isclose(1183 * w_pos + 657 * w_neg, len(rows), rel_tol=1e-9)
