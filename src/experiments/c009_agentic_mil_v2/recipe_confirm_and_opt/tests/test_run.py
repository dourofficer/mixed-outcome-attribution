"""Unit tests for C009 Exp 5 recipe_confirm_and_opt config builder and multi-seed aggregation."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.experiments.c009_agentic_mil_v2.recipe_confirm_and_opt.run import (
    build_arm_configs,
    compute_seed_group_stats,
)


def test_build_arm_configs_cold_and_warm() -> None:
    cfg = {
        "setup": {
            "model": {
                "content": {
                    "max_seq_len": 16384,
                    "eval_max_seq_len": 32768,
                    "step_truncation": {"obs_max_tokens": 512, "reason_max_tokens": 1024, "head_ratio": 0.6},
                }
            }
        },
        "params": {
            "data_dir": "assets/d",
            "smoke_data_dir": "assets/d/smoke",
            "curation_name": "cur4_expanded_web_balanced",
            "pooling_mode": "last_token",
            "warm_start_ckpt": "assets/ws.pt",
            "arms": {
                "warm_arm": {"objective": "sym_botk_softmin", "topk": 5},
                "cold_arm": {"objective": "sym_botk_softmin", "topk": 5, "warm_start_ckpt": None, "seed": 42},
            },
        },
    }
    arms = build_arm_configs(cfg, smoke=False)
    assert arms["warm_arm"].warm_start_ckpt == "assets/ws.pt"
    assert arms["cold_arm"].warm_start_ckpt is None
    assert arms["cold_arm"].seed == 42
    assert arms["warm_arm"].train_file.endswith("cur4_expanded_web_balanced.jsonl")


def test_compute_seed_group_stats() -> None:
    def _mk(auroc: float, top1: float) -> dict:
        ood = {}
        for sp in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "traceelephant_m1_pooled", "mp_bench_maj2", "mp_bench_union"):
            ood[sp] = {}
            for ro in ("prob_drop", "logit_drop", "first_thresh_05", "neg_logit"):
                ood[sp][ro] = {"top_k": {"top1": top1, "top3": top1 + 0.1, "top5": top1 + 0.2}, "within1_top1": top1 + 0.05}
        tag = {"val_mixed": {"val_auroc": auroc, "val_pair_acc": auroc + 0.02}, "ood": ood}
        return {"checkpoints": {"ckpt_best_val": tag, "ckpt_end": tag}}

    arms_data = {"a_s1": _mk(0.70, 0.20), "a_s2": _mk(0.74, 0.24)}
    stats = compute_seed_group_stats(arms_data, {"a_group": ["a_s1", "a_s2"]})
    assert stats["a_group"]["n_seeds"] == 2
    assert abs(stats["a_group"]["checkpoints"]["ckpt_best_val"]["val_auroc_mean"] - 0.72) < 1e-6
    assert abs(stats["a_group"]["checkpoints"]["ckpt_best_val"]["ood"]["who_and_when_hc"]["prob_drop"]["top1_mean"] - 0.22) < 1e-6
