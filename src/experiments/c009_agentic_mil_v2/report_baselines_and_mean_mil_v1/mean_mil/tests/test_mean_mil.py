"""Fast CPU unit tests for C009 Exp 16 Mean-Pooling MIL baseline."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.mean_mil.run import build_arm_configs
from src.utils.agentic_mil_engine import VALID_OBJECTIVES, forward_mil_bag, pool_step_logits
from src.utils.step_value_lora import StepValueHead


def test_mean_objective_registered_and_exact() -> None:
    assert "mean" in VALID_OBJECTIVES
    z = torch.tensor([2.0, -4.0, 1.0, 5.0], dtype=torch.float32, requires_grad=True)
    bag = pool_step_logits(z, objective="mean")
    assert torch.allclose(bag, torch.tensor(1.0), atol=1e-6)
    bag.backward()
    assert z.grad is not None
    assert torch.allclose(z.grad, torch.full_like(z, 0.25), atol=1e-6)


def test_mean_objective_respects_valid_mask_and_permutation_symmetry() -> None:
    z = torch.tensor([100.0, 2.0, -4.0, 5.0, -999.0], dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([False, True, True, True, False], dtype=torch.bool)
    bag = pool_step_logits(z, objective="mean", valid_mask=mask)
    assert torch.allclose(bag, torch.tensor(1.0), atol=1e-6)
    bag.backward()
    assert z.grad is not None
    expected_grad = torch.tensor([0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0])
    assert torch.allclose(z.grad, expected_grad, atol=1e-6)

    perm = torch.tensor([4, 2, 0, 3, 1])
    bag_perm = pool_step_logits(z.detach()[perm], objective="mean", valid_mask=mask[perm])
    assert torch.allclose(bag_perm, bag.detach(), atol=1e-6)


def test_forward_mil_bag_mean_matches_step_value_head() -> None:
    torch.manual_seed(0)
    head = StepValueHead(hidden_size=16, init_bias=0.0)
    h = torch.randn(6, 16)
    mask = torch.tensor([False, True, True, True, True, False], dtype=torch.bool)
    out = forward_mil_bag(head, h, objective="mean", valid_mask=mask)
    assert out["attn_weights"] is None
    z = out["step_logits"]
    assert z is not None and z.shape == (6,)
    assert torch.allclose(out["bag_logit"], z[mask].mean(), atol=1e-6)


def test_config_matches_recipe_a_except_objective() -> None:
    cfg_path = Path("scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/config.yaml")
    model_path = Path("setup/model/qwen35_9b_lora_longctx_v1.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(model_path.read_text(encoding="utf-8"))
    resolved = {"setup": {"model": {"id": "qwen35_9b_lora_longctx_v1", "content": model_cfg}}, "params": raw["params"]}
    arms = build_arm_configs(resolved, smoke=False)
    assert list(arms.keys()) == ["cur5_mean_prefix_bt025_s1"]
    arm = arms["cur5_mean_prefix_bt025_s1"]
    assert arm.objective == "mean"
    assert arm.pooling_mode == "last_token"
    assert arm.pairwise_bt_weight == 0.25
    assert arm.prefix_horizon_bt is True
    assert arm.prefix_horizon_trim_last is False
    assert arm.mask_last_step_in_train_pool is False
    assert arm.drop_leading_user_step is True
    assert arm.drop_final_answer_turn is False
    assert arm.use_canonical_agents is True
    assert arm.strip_terminate is True
    assert arm.num_epochs == 3
    assert arm.batch_size == 16
    assert arm.lr_lora == 2.0e-5
    assert arm.lr_head == 1.0e-4
    assert arm.weight_decay == 0.05
    assert arm.warmup_ratio == 0.10
    assert arm.max_grad_norm == 1.0
    assert arm.max_seq_len == 16384
    assert arm.adaptive_grad_ckpt is True
    assert arm.skip_ep0_ood_eval is True
    assert arm.seed == 20261218
    assert arm.train_file.endswith("cur5_max_clean_balanced.jsonl")
    assert arm.warm_start_ckpt is not None and arm.warm_start_ckpt.endswith("m3_mil_softmin_lse/ckpt_end.pt")
