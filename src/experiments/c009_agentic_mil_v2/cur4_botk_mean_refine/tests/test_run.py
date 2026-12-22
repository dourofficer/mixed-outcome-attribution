"""Unit tests for C009 Exp 7 (cur4_botk_mean_refine) config builder and extra readout metrics."""

from __future__ import annotations

import json
from pathlib import Path

from src.experiments.c009_agentic_mil_v2.cur4_botk_mean_refine.run import (
    build_arm_configs,
    compute_extra_readout_metrics,
)
from src.utils.config import resolve


def test_build_arm_configs_parses_all_four_arms() -> None:
    cfg = resolve(Path("scripts/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/config.yaml"))
    arms = build_arm_configs(cfg, smoke=False)
    assert list(arms.keys()) == [
        "cur4_botk_mean_k3_bt05",
        "cur4_botk_mean_k5_bt05",
        "cur4_botk_mean_k3_lr1e5",
        "cur4_botk_mean_k3_nofinal",
    ]
    assert arms["cur4_botk_mean_k3_bt05"].topk == 3
    assert arms["cur4_botk_mean_k3_bt05"].pairwise_bt_weight == 0.5
    assert arms["cur4_botk_mean_k5_bt05"].topk == 5
    assert arms["cur4_botk_mean_k3_lr1e5"].lr_lora == 1e-5
    assert arms["cur4_botk_mean_k3_lr1e5"].lr_head == 5e-5
    assert arms["cur4_botk_mean_k3_nofinal"].drop_final_answer_turn is True
    assert all(a.warm_start_ckpt is not None for a in arms.values())


def test_extra_readout_same_role_and_runmax(tmp_path: Path) -> None:
    ww_raw = [
        {
            "id": "t1",
            "target_steps": [4],
            "steps": [
                {"agent": "human", "canonical_agent": "user", "content": "q"},
                {"agent": "Orchestrator (thought)", "canonical_agent": "Orchestrator", "content": "Initial plan"},
                {"agent": "WebSurfer", "canonical_agent": "WebSurfer", "content": "ok"},
                {"agent": "Orchestrator (thought)", "canonical_agent": "Orchestrator", "content": "Next speaker WebSurfer"},
                {"agent": "WebSurfer", "canonical_agent": "WebSurfer", "content": "err"},
            ],
        }
    ]
    # Next speaker drops sharply from WebSurfer (3.0 -> 0.5) under adjacent logit_drop (+2.5),
    # whereas same_role_drop compares Orch(3)->Orch(1) (1.0 - 0.5 = +0.5) vs WebSurfer(4)->WebSurfer(2) (3.0 - 0.6 = +2.4)!
    sc_ww = [
        {
            "id": "t1",
            "step_logits": [0.0, 1.0, 3.0, 0.5, 0.6],
            "scoreable_mask": [False, True, True, True, True],
        }
    ]
    (tmp_path / "ckpt_ep1_who_and_when_hc.jsonl").write_text(json.dumps(sc_ww[0]) + "\n", encoding="utf-8")
    mp_raw = [
        {
            "id": "m1",
            "target_steps_maj2": [2],
            "steps": [
                {"agent": "Orchestrator", "canonical_agent": "Orchestrator", "content": "a"},
                {"agent": "WebSurfer", "canonical_agent": "WebSurfer", "content": "b"},
                {"agent": "WebSurfer", "canonical_agent": "WebSurfer", "content": "c"},
            ],
        }
    ]
    sc_mp = [{"id": "m1", "step_logits": [4.0, 2.0, -1.0], "scoreable_mask": [True, True, True]}]
    (tmp_path / "ckpt_ep1_mp_bench_m1_gaia.jsonl").write_text(json.dumps(sc_mp[0]) + "\n", encoding="utf-8")

    met = compute_extra_readout_metrics(
        tmp_path, "ckpt_ep1", {"who_and_when_hc": ww_raw, "mp_bench_m1_gaia": mp_raw}
    )
    assert met["ww_raw_same_role_t1"] == 1.0
    assert met["ww_noNS_logit_t1"] == 1.0
    assert met["mp2_runmax_t1"] == 1.0
