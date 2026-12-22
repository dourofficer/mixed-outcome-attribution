"""Unit tests for C009 Exp 15 (cur5_last_token_robust_v1)."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.experiments.c009_agentic_mil_v2.cur5_last_token_robust_v1.run import build_arm_configs


def test_exp15_config_and_arm_configs() -> None:
    cfg_path = Path("scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/config.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(Path("setup/model/qwen35_9b_lora_longctx_v1.yaml").read_text(encoding="utf-8"))
    resolved = {"setup": {"model": {"id": "qwen35_9b_lora_longctx_v1", "content": model_cfg}}, "params": raw["params"]}

    arms = build_arm_configs(resolved, smoke=False)
    assert set(arms.keys()) == {
        "cur5_last_prefbt025_s2",
        "cur5_last_prefbt025_s3",
        "cur5clean_last_prefbt025_s1",
        "cur5clean_last_prefbt025_s2",
    }
    for name, cfg in arms.items():
        assert cfg.pooling_mode == "last_token", name
        assert cfg.objective == "sym_botk_mean", name
        assert cfg.topk == 3, name
        assert cfg.pairwise_bt_weight == 0.25, name
        assert cfg.prefix_horizon_bt is True, name
        assert cfg.prefix_horizon_trim_last is False, name
        assert cfg.mask_last_step_in_train_pool is False, name
        assert cfg.max_seq_len == 16384, name
        assert cfg.adaptive_grad_ckpt is True, name
        assert cfg.skip_ep0_ood_eval is True, name
        assert Path(cfg.train_file).exists(), f"Missing train file for {name}: {cfg.train_file}"

    assert arms["cur5_last_prefbt025_s2"].seed != arms["cur5_last_prefbt025_s3"].seed
    assert arms["cur5clean_last_prefbt025_s1"].seed != arms["cur5clean_last_prefbt025_s2"].seed
