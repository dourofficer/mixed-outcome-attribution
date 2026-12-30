"""Fast CPU unit tests for C010 Pillar 1B (`p1b_clean_pooling`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from src.experiments.c010_agentic_mil_full.p1b_clean_pooling.analyze_p1b import analyze_out_dir, spearman_corr
from src.experiments.c010_agentic_mil_full.p1b_clean_pooling.prepare_clean_subsets import (
    build_clean_mixed_subset,
    filter_excluded_sources,
)
from src.experiments.c010_agentic_mil_full.p1b_clean_pooling.train_p1b import (
    assign_epoch_view,
    build_balanced_epoch_batches,
    build_objective_config,
    evaluate_val_metrics_p1b,
)


def _make_synthetic_pool() -> list[dict]:
    rows: list[dict] = []
    idx = 0
    # Include excluded sources to verify complete removal
    for src in ("tablebench", "da_code"):
        for t in range(5):
            for y in (0, 1):
                rows.append(
                    {"id": f"{src}_{t}_{y}", "task_id": f"t_{t}", "source": src, "outcome_y": y, "n_steps": 10, "is_timeout": False}
                )
    # Clean mixed tasks with uneven pass/fail ratios (tests tier 1 + tier 2 + tier 3)
    for src, n_tasks, n_p, n_f in (("dsqa", 12, 3, 1), ("frames", 12, 1, 3), ("musique", 8, 2, 2)):
        for t in range(n_tasks):
            for k in range(n_p):
                idx += 1
                rows.append(
                    {"id": f"{src}_{t}_p{k}_{idx}", "task_id": f"t_{t}", "source": src, "outcome_y": 1, "n_steps": 8 + (k % 5), "is_timeout": False}
                )
            for k in range(n_f):
                idx += 1
                rows.append(
                    {"id": f"{src}_{t}_f{k}_{idx}", "task_id": f"t_{t}", "source": src, "outcome_y": 0, "n_steps": 9 + (k % 5), "is_timeout": False}
                )
    # Non-mixed tasks that MUST never enter clean_mixed subset
    for t in range(10):
        rows.append({"id": f"only_pass_{t}", "task_id": f"op_{t}", "source": "dsqa", "outcome_y": 1, "n_steps": 10, "is_timeout": False})
        rows.append({"id": f"only_fail_{t}", "task_id": f"of_{t}", "source": "frames", "outcome_y": 0, "n_steps": 10, "is_timeout": False})
    return rows


def test_filter_and_clean_mixed_invariants() -> None:
    pool = _make_synthetic_pool()
    clean, dropped = filter_excluded_sources(pool, ["tablebench", "da_code"])
    assert dropped == {"da_code": 10, "tablebench": 10}
    assert all(r["source"] not in {"tablebench", "da_code"} for r in clean)

    # Exact 1:1 tier only (40 1:1 pairs available -> request 60 traces = 30 pairs)
    sub_60, aud_60 = build_clean_mixed_subset(clean, target_n=60, seed=42)
    assert len(sub_60) == 60
    assert aud_60["n_pass"] == 30 and aud_60["n_fail"] == 30
    assert aud_60["mixed_trace_frac"] == 1.0
    assert aud_60["exact_1to1_trace_frac"] == 1.0
    assert aud_60["source_only_auroc"] == 0.5

    # Beyond 1:1 cap -> triggers tier 3 global extra mixed-task pairing (total mixed = 48+48+32 = 128 -> request 110)
    sub_110, aud_110 = build_clean_mixed_subset(clean, target_n=110, seed=42)
    assert len(sub_110) == 110
    assert aud_110["n_pass"] == 55 and aud_110["n_fail"] == 55
    assert aud_110["mixed_trace_frac"] == 1.0
    assert all(not r["id"].startswith(("only_pass_", "only_fail_")) for r in sub_110)


def test_config_and_all_four_objective_configs() -> None:
    cfg_path = Path("scripts/experiments/c010_agentic_mil_full/p1b_clean_pooling/config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    params = cfg["params"]
    assert params["pass_var_weight"] == 0.0
    assert params["logit_l2_weight"] == 0.0
    assert params["max_grad_norm"] == 1.0
    assert params["init_head_bias"] == 0.0
    assert set(params["exclude_sources"]) == {"tablebench", "da_code"}
    assert len(params["arms"]) == 8

    for arm_name, arm_cfg in params["arms"].items():
        oc = build_objective_config(params, arm_cfg)
        assert oc.pass_var_weight == 0.0
        assert oc.logit_l2_weight == 0.0
        if "softmin_k05" in arm_name:
            assert oc.objective == "softmin" and oc.kappa == 0.5 and oc.bag_bce_weight == 1.0 and oc.prefix_bce_weight == 0.0
        elif "softmin_k10" in arm_name:
            assert oc.objective == "softmin" and oc.kappa == 1.0 and oc.bag_bce_weight == 1.0 and oc.prefix_bce_weight == 0.0
        elif "per_prefix_bce" in arm_name:
            assert oc.objective == "prefix_value_bce"
        elif "hybrid_k05_prefix" in arm_name:
            assert oc.objective == "softmin" and oc.kappa == 0.5 and oc.bag_bce_weight == 0.5 and oc.prefix_bce_weight == 0.5


def test_objective_matched_val_interior_catches_terminal_collapse() -> None:
    # Construct terminal-collapsed scores: interior steps identical across pass & fail, only last step separates
    scored = []
    for t in range(10):
        scored.append(
            {
                "id": f"p_{t}",
                "task_id": f"t_{t}",
                "source": "dsqa",
                "outcome_y": 1,
                "bag_logit": 2.0,
                "z0": 0.1,
                "step_logits": [1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
                "scoreable_mask": [True] * 6,
            }
        )
        scored.append(
            {
                "id": f"f_{t}",
                "task_id": f"t_{t}",
                "source": "dsqa",
                "outcome_y": 0,
                "bag_logit": -2.0,
                "z0": 0.1,
                "step_logits": [1.0, 1.0, 1.0, 1.0, 1.0, -5.0],
                "scoreable_mask": [True] * 6,
            }
        )
    m_sm = evaluate_val_metrics_p1b(scored, objective="softmin", kappa=0.5, interior_trim=2)
    m_pfx = evaluate_val_metrics_p1b(scored, objective="prefix_value_bce", kappa=1.0, interior_trim=2)
    assert m_sm["val_auroc"] == 1.0 and m_sm["val_interior_auroc"] == 0.5
    assert m_pfx["val_auroc"] == 1.0 and m_pfx["val_interior_auroc"] == 0.5
    assert m_sm["interior_minus_last_z"] > 2.0


def test_dual_view_flip_and_balanced_batches() -> None:
    assert assign_epoch_view("task_42", 0) != assign_epoch_view("task_42", 1)
    assert assign_epoch_view("task_42", 0) == assign_epoch_view("task_42", 2)
    rows = [{"outcome_y": i % 2} for i in range(40)]
    batches = build_balanced_epoch_batches(rows, batch_size=8, seed=101, epoch=0)
    assert len(batches) == 5
    for b in batches:
        assert len(b) == 8
        assert sum(rows[i]["outcome_y"] for i in b) == 4


def test_analyze_p1b_and_spearman(tmp_path: Path) -> None:
    assert math.isclose(spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, abs_tol=1e-6)
    arm_dir = tmp_path / "arms" / "m1_softmin_k05"
    arm_dir.mkdir(parents=True)
    fake_rd = {
        "logit_drop": {"top1": 0.30, "top3": 0.50, "top5": 0.60, "health": {"pred_last_rate": 0.10}},
        "logit_drop_z0": {"top1": 0.30, "top3": 0.50, "top5": 0.60, "health": {"pred_last_rate": 0.10}},
        "prob_drop": {"top1": 0.32, "top3": 0.52, "top5": 0.62, "health": {"pred_last_rate": 0.10}},
        "first_error_post": {"top1": 0.28, "top3": 0.48, "top5": 0.58, "health": {"pred_last_rate": 0.12}},
        "neg_logit": {"top1": 0.25, "top3": 0.45, "top5": 0.55, "health": {"pred_last_rate": 0.15}},
    }
    arm_res = {
        "arm": "m1_softmin_k05",
        "system_key": "m1",
        "wall_clock_min": 120.0,
        "peak_vram_gb": 59.5,
        "eval_history": [
            {
                "tag": "ep1.0",
                "epoch": 1.0,
                "val": {"val_auroc": 0.70, "val_pair_acc": 0.68, "val_interior_auroc": 0.65, "val_mean_auroc": 0.66, "val_softmin_k05_auroc": 0.70, "within_std_mean": 1.2, "interior_minus_last_z": 0.3, "fail_min_relpos_mean": 0.55},
                "ood": {"ww_hc": {"readouts": fake_rd}, "te_m1": {"readouts": fake_rd}},
            }
        ],
    }
    (arm_dir / "arm_results.json").write_text(json.dumps(arm_res), encoding="utf-8")
    res = analyze_out_dir(tmp_path)
    assert "m1_softmin_k05" in res["arms"]
    assert (tmp_path / "summary.md").is_file()
