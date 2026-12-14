"""Unit tests for Clean Gate-2 splits and unified pair-batch gradient equivalence."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.train import (
    build_clean_mixed_pairs,
    summarize_eval_diagnostics,
)
from src.utils.gen_ab_lora import EncodedTrace
from src.utils.step_value_lora import (
    compute_pair_step_grads,
    pack_encoded_batches,
    pairwise_softmin_loss,
    survival_nll_from_validity_logits,
)


def test_clean_mixed_5k_and_10k_splits_integrity() -> None:
    base = Path("assets/experiments/c005_discriminative_step_lora/actprm_clean_prep")
    rows_5k = [json.loads(l) for l in (base / "actprm_clean_mixed_5k_splits.jsonl").read_text().splitlines()]
    rows_10k = [json.loads(l) for l in (base / "actprm_clean_mixed_10k_splits.jsonl").read_text().splitlines()]

    tr5 = [r for r in rows_5k if r["split"] == "train_mc"]
    va5 = [r for r in rows_5k if r["split"] == "val"]
    te5 = [r for r in rows_5k if r["split"] == "test"]
    tr10 = [r for r in rows_10k if r["split"] == "train_mc"]

    pairs5 = build_clean_mixed_pairs(tr5)
    pairs10 = build_clean_mixed_pairs(tr10)
    assert len(pairs5) == 5000
    assert len(pairs10) == 10000
    # Strict nesting: 5k train tasks subset of 10k train tasks
    tids5 = {p["task_id"] for p, _ in pairs5}
    tids10 = {p["task_id"] for p, _ in pairs10}
    val_tids = {r["task_id"] for r in va5}
    test_tids = {r["task_id"] for r in te5}
    assert tids5.issubset(tids10)
    assert not (tids10 & val_tids)
    assert not (tids10 & test_tids)
    assert not (val_tids & test_tids)
    # Zero outcome-vs-step disagreement across all clean splits
    for r in rows_10k:
        y, fe = int(r["outcome_y"]), int(r["first_error_step"])
        assert (y == 1 and fe < 0) or (y == 0 and fe >= 0)


def test_unified_pair_batch_grad_matches_joint_loss() -> None:
    torch.manual_seed(0)
    z_pos_a = torch.randn(6, requires_grad=True)
    z_neg_a = torch.randn(7, requires_grad=True)
    mw = torch.tensor([0.9, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0])

    tr_scale = 1.0 / 32.0
    pair_scale = 0.5 / 16.0

    # Joint autograd reference
    nll_p, _ = survival_nll_from_validity_logits(z_pos_a, 1.0)
    nll_n, _ = survival_nll_from_validity_logits(z_neg_a, 0.0)
    sib_l, _ = pairwise_softmin_loss(
        z_pos_a, z_neg_a, kappa=1.0, beta=1.0, match_weights_neg=mw, gamma_div=1.5, match_anchor_weight=0.25
    )
    (nll_p * tr_scale + nll_n * tr_scale + sib_l * pair_scale).backward()

    # Unified single-backward analytical pair grad path used in train.py
    z_pos_b = z_pos_a.detach().clone().requires_grad_(True)
    z_neg_b = z_neg_a.detach().clone().requires_grad_(True)
    g_p, g_n, _ = compute_pair_step_grads(
        z_pos_b.detach(),
        z_neg_b.detach(),
        kappa=1.0,
        beta=1.0,
        match_weights_neg=mw,
        gamma_div=1.5,
        match_anchor_weight=0.25,
        loss_scale=pair_scale,
    )
    nll_p2, _ = survival_nll_from_validity_logits(z_pos_b, 1.0)
    (nll_p2 * tr_scale + (z_pos_b * g_p).sum()).backward()
    nll_n2, _ = survival_nll_from_validity_logits(z_neg_b, 0.0)
    (nll_n2 * tr_scale + (z_neg_b * g_n).sum()).backward()

    assert torch.allclose(z_pos_a.grad, z_pos_b.grad, atol=1e-6)
    assert torch.allclose(z_neg_a.grad, z_neg_b.grad, atol=1e-6)


def test_summarize_eval_diagnostics_exact_metrics() -> None:
    def _mk(rid: str, tid: str, y: int, fe: int, n_steps: int = 4, subset: str | None = None) -> dict:
        row = {
            "id": rid,
            "task_id": tid,
            "outcome_y": y,
            "first_error_step": fe,
            "steps": [f"s{i}" for i in range(n_steps)],
        }
        if subset is not None:
            row["subset"] = subset
            row["has_error"] = fe >= 0
            row["num_steps"] = n_steps
        return row

    eval_ds = {
        "actprm_clean_val": [_mk("v1", "t1", 1, -1), _mk("v2", "t1", 0, 1)],
        "actprm_clean_test": [_mk("c1", "t2", 1, -1), _mk("c2", "t2", 0, 2)],
        "prm800k_test": [_mk("p1", "t3", 1, -1), _mk("p2", "t3", 0, 1)],
        "processbench_test": [
            _mk("pb1", "pb_t1", 1, -1, subset="gsm8k"),
            _mk("pb2", "pb_t2", 0, 2, subset="gsm8k"),
            _mk("pb3", "pb_t3", 1, -1, subset="math"),
            _mk("pb4", "pb_t4", 0, 1, subset="math"),
        ],
    }
    scored = {
        "actprm_clean_val": {
            "v1": {"id": "v1", "validity_logits": [4.0, 4.0, 4.0, 4.0], "step_tok_lens": [10, 10, 10, 10]},
            "v2": {"id": "v2", "validity_logits": [4.0, -4.0, -2.0, -2.0], "step_tok_lens": [10, 10, 10, 10]},
        },
        "actprm_clean_test": {
            "c1": {"id": "c1", "validity_logits": [4.0, 4.0, 4.0, 4.0], "step_tok_lens": [10, 10, 10, 10]},
            "c2": {"id": "c2", "validity_logits": [4.0, 4.0, -4.0, -2.0], "step_tok_lens": [10, 10, 10, 10]},
        },
        "prm800k_test": {
            "p1": {"id": "p1", "validity_logits": [4.0, 4.0, 4.0, 4.0], "step_tok_lens": [10, 10, 10, 10]},
            "p2": {"id": "p2", "validity_logits": [4.0, -4.0, -2.0, -2.0], "step_tok_lens": [10, 10, 10, 10]},
        },
        "processbench_test": {
            "pb1": {"id": "pb1", "validity_logits": [4.0, 4.0, 4.0, 4.0], "step_tok_lens": [10, 10, 10, 10]},
            "pb2": {"id": "pb2", "validity_logits": [4.0, 4.0, -4.0, -2.0], "step_tok_lens": [10, 10, 10, 10]},
            "pb3": {"id": "pb3", "validity_logits": [4.0, 4.0, 4.0, 4.0], "step_tok_lens": [10, 10, 10, 10]},
            "pb4": {"id": "pb4", "validity_logits": [4.0, -4.0, -2.0, -2.0], "step_tok_lens": [10, 10, 10, 10]},
        },
    }
    ev = summarize_eval_diagnostics(eval_ds, scored, w_pos=1.0, w_neg=1.0)
    assert ev["val_outcome_auroc"] == 1.0
    assert ev["actprm_clean_val"]["step1"] == 1.0
    assert ev["actprm_clean_val"]["bal_acc_youden"] == 1.0
    assert ev["actprm_clean_test"]["step1"] == 1.0
    assert ev["prm800k_test"]["step1"] == 1.0
    assert ev["processbench_test"]["loc_step1"] == 1.0
    assert ev["processbench_test"]["f1_youden"] == 1.0


def test_pack_encoded_batches_covers_all_and_bounds_tokens() -> None:
    lens = [1500, 300, 2900, 400, 3200, 350, 900, 850]
    encs = [
        EncodedTrace(input_ids=[1] * L, labels=[-100] * L, prompt_len=50, step_spans=[(50, L)], truncated=False)
        for L in lens
    ]
    batches = pack_encoded_batches(encs, max_tokens=2000, max_bs=4)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(lens)))
    for b in batches:
        assert 1 <= len(b) <= 4
        if len(b) > 1:
            assert len(b) * max(lens[i] for i in b) <= 2000
