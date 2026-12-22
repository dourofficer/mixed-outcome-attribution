"""Unit tests for iter1_softmin_opt verifying decoupled LoRA/head gradient clipping."""
from __future__ import annotations

import torch

from src.experiments.c008_longcot_deltabench_pilot.iter1_softmin_opt.train_and_eval import clip_decoupled_grads


def test_decoupled_grad_clipping_preserves_small_lora_grad_when_head_grad_huge() -> None:
    lora_p = torch.nn.Parameter(torch.zeros(4))
    head_p = torch.nn.Parameter(torch.zeros(4))
    lora_p.grad = torch.tensor([0.2, 0.0, 0.0, 0.0])  # norm 0.2 (< 1.0)
    head_p.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])  # norm 10.0 (>> 1.0)

    gn_l, gn_h = clip_decoupled_grads([lora_p], [head_p], max_grad_norm=1.0)
    assert abs(gn_l - 0.2) < 1e-6
    assert abs(gn_h - 10.0) < 1e-6
    # LoRA grad must NOT be shrunk by head's huge grad!
    assert abs(float(lora_p.grad.norm().item()) - 0.2) < 1e-6
    # Head grad must be clipped to 1.0.
    assert abs(float(head_p.grad.norm().item()) - 1.0) < 1e-6
