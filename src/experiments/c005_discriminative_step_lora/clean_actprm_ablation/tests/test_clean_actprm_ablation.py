"""Unit tests for clean_actprm_ablation: Block A/B split hygiene and decoupled A3/A4 losses."""

from __future__ import annotations

import torch

from src.experiments.c005_discriminative_step_lora.clean_actprm_ablation.train import (
    build_block_ab_splits,
    compute_match_anchor_loss,
)
from src.utils.step_value_lora import compute_pair_step_grads, pairwise_softmin_loss


def _make_pair_rows(task_id: str, split: str = "train_mc") -> list[dict]:
    return [
        {
            "id": f"{task_id}_p",
            "task_id": task_id,
            "split": split,
            "prompt": f"Solve {task_id}",
            "steps": ["s1", "s2", "s3"],
            "outcome_y": 1,
            "first_error_step": -1,
        },
        {
            "id": f"{task_id}_n",
            "task_id": task_id,
            "split": split,
            "prompt": f"Solve {task_id}",
            "steps": ["s1", "s2", "s3"],
            "outcome_y": 0,
            "first_error_step": 1,
        },
    ]


def test_build_block_ab_splits_disjoint_and_matched() -> None:
    rows_5k = [r for i in range(6) for r in _make_pair_rows(f"t{i:03d}")]
    rows_10k = [r for i in range(12) for r in _make_pair_rows(f"t{i:03d}")]
    rows_10k.extend(_make_pair_rows("val_task", split="val"))

    ab = build_block_ab_splits(rows_5k, rows_10k)
    assert len(ab["block_a_pairs"]) == 6
    assert len(ab["block_b_pairs"]) == 6
    assert len(ab["a1_disjoint_pairs"]) == 6
    assert len(ab["r1_failed_traces"]) == 12

    a_tids = {p["task_id"] for p, _ in ab["block_a_pairs"]}
    b_tids = {p["task_id"] for p, _ in ab["block_b_pairs"]}
    assert a_tids.isdisjoint(b_tids)

    # A1 pairs strictly match Block A passes with Block B fails (zero task overlap)
    a1_pos_tids = {p["task_id"] for p, _ in ab["a1_disjoint_pairs"]}
    a1_neg_tids = {n["task_id"] for _, n in ab["a1_disjoint_pairs"]}
    assert a1_pos_tids == a_tids
    assert a1_neg_tids == b_tids
    assert a1_pos_tids.isdisjoint(a1_neg_tids)
    assert all(p["outcome_y"] == 1 and n["outcome_y"] == 0 for p, n in ab["a1_disjoint_pairs"])

    # R1 has all 12 failed traces from Block A + Block B, all with fe >= 0
    assert all(r["outcome_y"] == 0 and r["first_error_step"] >= 0 for r in ab["r1_failed_traces"])
    assert {r["task_id"] for r in ab["r1_failed_traces"]} == (a_tids | b_tids)


def test_a4_match_anchor_loss_matches_decoupled_anchor_exact_grad() -> None:
    z_pos = torch.tensor([2.1, 1.8, 2.5], dtype=torch.float32, requires_grad=True)
    z_neg = torch.tensor([0.5, -0.8, 1.2, -1.5], dtype=torch.float32, requires_grad=True)
    mw = torch.tensor([0.9, 0.4, 0.0, 0.0], dtype=torch.float32)
    valid_neg = torch.tensor([True, True, True, False], dtype=torch.bool)

    # Direct A4 anchor loss scaled by 0.125
    anc_l, m_sum = compute_match_anchor_loss(z_neg, mw, valid_neg=valid_neg)
    assert abs(m_sum - 1.3) < 1e-6
    (0.125 * anc_l).backward()
    grad_a4 = z_neg.grad.detach().clone()

    # Exact difference between pairwise_softmin_loss(anchor=0.25) and (anchor=0.0) at lambda_pair=0.5
    z_neg_1 = z_neg.detach().clone().requires_grad_(True)
    tot_with, _ = pairwise_softmin_loss(
        z_pos.detach(), z_neg_1, kappa=1.0, beta=1.0,
        valid_neg=valid_neg, match_weights_neg=mw, gamma_div=0.0, match_anchor_weight=0.25,
    )
    (0.5 * tot_with).backward()

    z_neg_2 = z_neg.detach().clone().requires_grad_(True)
    tot_without, _ = pairwise_softmin_loss(
        z_pos.detach(), z_neg_2, kappa=1.0, beta=1.0,
        valid_neg=valid_neg, match_weights_neg=mw, gamma_div=0.0, match_anchor_weight=0.0,
    )
    (0.5 * tot_without).backward()

    grad_diff = z_neg_1.grad - z_neg_2.grad
    assert torch.allclose(grad_a4, grad_diff, atol=1e-6)
    # Zero gradient on unmatched or invalid steps
    assert float(grad_a4[2].item()) == 0.0
    assert float(grad_a4[3].item()) == 0.0


def test_a4_match_anchor_zero_when_no_matches() -> None:
    z_neg = torch.tensor([0.5, -0.8, 1.2], dtype=torch.float32, requires_grad=True)
    mw = torch.zeros(3, dtype=torch.float32)
    anc_l, m_sum = compute_match_anchor_loss(z_neg, mw)
    assert m_sum == 0.0
    assert float(anc_l.item()) == 0.0
    anc_l.backward()
    assert torch.all(z_neg.grad == 0.0)


def test_a3_pair_only_ignores_matcher_and_anchor() -> None:
    z_pos = torch.tensor([2.1, 1.8, 2.5], dtype=torch.float32)
    z_neg = torch.tensor([0.5, -0.8, 1.2], dtype=torch.float32)
    gp, gn, st = compute_pair_step_grads(
        z_pos, z_neg, kappa=1.0, beta=1.0,
        match_weights_neg=None, gamma_div=0.0, match_anchor_weight=0.0, loss_scale=0.5,
    )
    assert st["anchor_loss"] == 0.0
    assert st["match_sum"] == 0.0
    assert st["pair_loss"] > 0.0
    # Positive trace pushed up (negative grad), negative trace pushed down (positive grad)
    assert bool((gp < 0).all())
    assert bool((gn > 0).all())
