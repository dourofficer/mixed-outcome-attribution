"""Unit tests for iter2_noterm_softmin (symmetric terminal/boxed masking, decoupled grad clip, sec_min_drop)."""

import numpy as np
import torch

from src.experiments.c008_longcot_deltabench_pilot.iter2_noterm_softmin.train_and_eval import (
    build_interior_pool_mask,
    clip_decoupled_grads,
    compute_sec_min_drop,
)


def test_build_interior_pool_mask_excludes_tail_and_boxed_symmetrically() -> None:
    steps = [
        "Let x = 2.",
        "Then x + 3 = 5.",
        "Wait, check \\boxed{5} intermediate.",
        "Recomputing gives 6.",
        "Therefore the answer is 6.",
        "**Final Answer**\n\\boxed{6}",
    ]
    valid = [True] * len(steps)
    mask = build_interior_pool_mask(steps, valid, exclude_tail_steps=2, mask_boxed=True)
    assert mask == [True, True, False, True, False, False]


def test_build_interior_pool_mask_fallback_on_short_trace() -> None:
    steps = ["Therefore 2.", "**Final Answer**\n\\boxed{2}"]
    valid = [True, True]
    mask = build_interior_pool_mask(steps, valid, exclude_tail_steps=2, mask_boxed=True)
    assert mask == [True, True]

    steps3 = ["Step 0 \\boxed{1}", "Step 1", "Step 2"]
    mask3 = build_interior_pool_mask(steps3, [True, True, True], exclude_tail_steps=2, mask_boxed=True)
    assert mask3 == [True, True, True]  # <2 kept -> falls back to valid


def test_clip_decoupled_grads_does_not_starve_lora() -> None:
    p_lora = torch.nn.Parameter(torch.zeros(4))
    p_head = torch.nn.Parameter(torch.zeros(4))
    p_lora.grad = torch.tensor([0.1, 0.1, 0.1, 0.1])
    p_head.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])
    gn_l, gn_h = clip_decoupled_grads([p_lora], [p_head], max_grad_norm=1.0)
    assert abs(gn_l - 0.2) < 1e-5
    assert abs(gn_h - 10.0) < 1e-5
    assert torch.allclose(p_lora.grad, torch.tensor([0.1, 0.1, 0.1, 0.1]))
    assert abs(float(p_head.grad.norm().item()) - 1.0) < 1e-5


def test_compute_sec_min_drop_values() -> None:
    z = np.array([2.0, 1.5, 1.8, -1.0, 0.5, -0.5], dtype=np.float64)
    ranges = [(0, 2), (2, 4), (4, 6)]
    out = compute_sec_min_drop(z, ranges)
    # mins = [1.5, -1.0, -0.5] -> drops = [0.0, 2.5, -0.5]
    assert np.allclose(out, np.array([0.0, 2.5, -0.5]))
