"""Unit tests for openr1_math_softmin_mil_v3 (verifying active LoRA grads, pair ordering, and readouts)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.experiments.c008_longcot_deltabench_pilot.openr1_math_softmin_mil_v3.train_and_eval import (
    _grad_l2_norm,
    _lora_b_mean_norm,
    build_pair_order,
    eval_deltabench_scored,
)
from src.utils.gen_ab_lora import inject_lora, set_active_adapter
from src.utils.mil_objectives import mil_objective_loss
from src.utils.step_value_lora import StepValueHead


class _TinyBackbone(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.q_proj(x) + self.v_proj(x))


def test_lora_adapter_trainable_and_updates_on_step() -> None:
    torch.manual_seed(0)
    m = _TinyBackbone(16)
    inject_lora(m, target_modules=["q_proj", "v_proj"], adapter_names=["mil"], r=4, alpha=8.0, dropout=0.0)
    lora_params = set_active_adapter(m, "mil", trainable=True)
    assert len(lora_params) == 4
    assert all(p.requires_grad for p in lora_params)
    assert _lora_b_mean_norm(m, "mil") == 0.0

    head = StepValueHead(hidden_size=16, init_bias=0.0)
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 1e-2},
            {"params": list(head.parameters()), "lr": 1e-2},
        ]
    )
    x = torch.randn(6, 16)
    z = head(m(x))
    loss = mil_objective_loss(z, 0, objective="softmin", kappa=1.0)["loss"]
    opt.zero_grad()
    loss.backward()
    assert _grad_l2_norm(lora_params) > 0.0
    assert _grad_l2_norm(list(head.parameters())) > 0.0
    opt.step()
    assert _lora_b_mean_norm(m, "mil") > 0.0


def test_build_pair_order_preserves_all_pairs() -> None:
    recs = [
        {"id": "a1", "pair_id": "p0", "task_id": "t0", "outcome_y": 1},
        {"id": "a0", "pair_id": "p0", "task_id": "t0", "outcome_y": 0},
        {"id": "b1", "pair_id": "p1", "task_id": "t1", "outcome_y": 1},
        {"id": "b0", "pair_id": "p1", "task_id": "t2", "outcome_y": 0},
    ]
    pairs = build_pair_order(recs, seed=42)
    assert len(pairs) == 2
    assert all(p["outcome_y"] == 1 and n["outcome_y"] == 0 for p, n in pairs)


def test_eval_deltabench_includes_boundary_safe_readouts() -> None:
    db = [
        {
            "id": "x0",
            "domain": "math",
            "num_sections": 3,
            "num_steps": 6,
            "section_step_ranges": [(0, 2), (2, 4), (4, 6)],
            "error_sections": [1],
            "first_error_section": 1,
            "first_error_step": 3,
            "has_reflection": False,
            "has_strategy_shift": False,
        }
    ]
    sc = [{"id": "x0", "validity_logits": [0.1, 0.2, 0.3, -2.0, -1.5, -1.2]}]
    ev = eval_deltabench_scored(db, sc, z_thresh=1.0)
    assert "pool_max_prob_drop_no0" in ev
    assert "pool_max_logit_drop" in ev
    assert ev["pool_max_prob_drop_no0"]["overall"]["section_at_1"] == 1.0
    assert ev["pool_max_logit_drop"]["overall"]["section_at_1"] == 1.0
