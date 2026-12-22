"""Unit tests for Exp 11 (wwhc_web_scale_push): L4 compact ledger transformation and config builder."""

from __future__ import annotations

import json
from pathlib import Path

from src.experiments.c009_agentic_mil_v2.wwhc_web_scale_push.eval_l4_ledger import (
    compact_updated_ledger,
    transform_wwhc_l4,
)
from src.experiments.c009_agentic_mil_v2.wwhc_web_scale_push.run import build_arm_configs
from src.utils.config import resolve


def test_compact_updated_ledger_preserves_decisions_and_shrinks() -> None:
    raw = (
        "Updated Ledger:\n"
        + json.dumps(
            {
                "is_request_satisfied": {"reason": "Missing schedule info.", "answer": False},
                "is_in_loop": {"reason": "Not looping.", "answer": False},
                "is_progress_being_made": {"reason": "Found 3 gyms.", "answer": True},
                "next_speaker": {"reason": "WebSurfer should open schedule page.", "answer": "WebSurfer"},
                "instruction_or_question": {"reason": "Verify hours.", "answer": "Open the schedule page."},
            },
            indent=2,
        )
    )
    out = compact_updated_ledger(raw)
    assert len(out) < len(raw) * 0.65
    assert "satisfied=False" in out
    assert "Missing schedule info." in out
    assert "Open the schedule page." in out
    assert "WebSurfer" in out
    # Non-ledger text untouched
    assert compact_updated_ledger("Plain text step") == "Plain text step"


def test_transform_wwhc_l4_preserves_exact_original_indices() -> None:
    row = {
        "id": "ww_demo",
        "prompt": "Find gyms.",
        "steps": [
            {"index": 0, "agent": "human", "content": "Find gyms."},
            {"index": 1, "agent": "Orchestrator (thought)", "content": "Next speaker WebSurfer"},
            {"index": 2, "agent": "WebSurfer", "content": "I typed 'gyms' into '0 characters out of 2000'.  Here is a screenshot of [A](http://a)"},
            {"index": 3, "agent": "Orchestrator (termination condition)", "content": "Max rounds"},
        ],
        "scoreable_mask": [False, True, True, True],
        "target_steps": [2],
    }
    out_rows, omaps = transform_wwhc_l4([row], compact_ledger=True)
    assert omaps[0] == [0, 2]
    assert out_rows[0]["target_steps"] == [1]
    assert "The web browser is open to the page" in out_rows[0]["steps"][1]["content"]


def test_build_exp11_arm_configs() -> None:
    cfg = resolve(Path("scripts/experiments/c009_agentic_mil_v2/wwhc_web_scale_push/config.yaml"))
    arms = build_arm_configs(cfg, smoke=False)
    assert len(arms) == 4
    assert arms["cur7_k3_prefbt025"].max_seq_len == 24576
    assert arms["cur7_k3_prefbt050"].pairwise_bt_weight == 0.5
    assert arms["cur7_k3_prefbt050"].prefix_horizon_bt is True
    assert arms["cur7_k3_prefbt025_l2_5e4"].logit_l2_weight == 5e-4
    assert arms["cur7_k3_prefbt025_l2_5e4"].pass_var_weight == 0.0
    assert arms["cur7_k2_prefbt050"].topk == 2
