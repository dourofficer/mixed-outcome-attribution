"""Unit tests for C009 Exp 6 wwhc_format_align: strict pass/fail symmetry and AutoGen v0.2 fidelity."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from src.experiments.c009_agentic_mil_v2.wwhc_format_align.align import (
    build_aligned_jsonl,
    convert_record_to_v02,
    extract_clean_question,
)


def _sample_v04_record(outcome_y: int = 1, task_id: str = "t1") -> dict:
    return {
        "id": f"rec_{task_id}_{outcome_y}",
        "task_id": task_id,
        "source": "dsqa",
        "outcome_y": outcome_y,
        "prompt": "Today's date is 2026-12-11.\nSystem: Linux\n\n# Task\nSolve it.\n\n# Question\nWhat is the capital of France?",
        "steps": [
            {"index": 0, "agent": "user", "content": "Today's date is 2026-12-11.\n# Question\nWhat is the capital of France?"},
            {"index": 1, "agent": "MagenticOneOrchestrator", "content": "We are working to address the following user request:\n\nWhat is the capital of France?\nCoder: writes code."},
            {"index": 2, "agent": "MagenticOneOrchestrator", "content": "Please search for capital of France."},
            {"index": 3, "agent": "WebSurfer", "content": "I typed 'capital of France'.\n\nThe web browser is open to the page [France](https://example.com). Paris is the capital."},
            {"index": 4, "agent": "MagenticOneOrchestrator", "content": "Please verify Paris in Python."},
            {"index": 5, "agent": "Coder", "content": "print('Paris')"},
            {"index": 6, "agent": "MagenticOneOrchestrator", "content": "## ANSWER\nParis\n\n## REASON\nConfirmed on Wikipedia."},
        ],
    }


def test_strict_pass_fail_symmetry() -> None:
    """Identical trajectories with outcome_y=1 vs 0 MUST produce identical v0.2 steps (zero label leakage)."""
    r_pos = convert_record_to_v02(_sample_v04_record(outcome_y=1))
    r_neg = convert_record_to_v02(_sample_v04_record(outcome_y=0))
    assert r_pos["prompt"] == r_neg["prompt"] == "What is the capital of France?"
    assert r_pos["steps"] == r_neg["steps"]
    assert r_pos["scoreable_mask"] == r_neg["scoreable_mask"]


def test_autogen_v02_schema_fidelity() -> None:
    """Verify Initial plan, 5-key Updated Ledger JSON, delegation, round-2+ Next speaker, screenshot, Assistant, termination."""
    r = convert_record_to_v02(_sample_v04_record(outcome_y=0))
    agents = [s["agent"] for s in r["steps"]]
    contents = [s["content"] for s in r["steps"]]

    assert agents[0] == "human"
    assert r["scoreable_mask"][0] is False
    assert all(r["scoreable_mask"][1:])

    assert agents[1] == "Orchestrator (thought)"
    assert contents[1].startswith("Initial plan:\n\n")
    assert "Assistant:" in contents[1]

    # Round 1: Updated Ledger -> Orchestrator (-> WebSurfer) -> WebSurfer (no Next speaker on round 1)
    assert agents[2] == "Orchestrator (thought)"
    assert contents[2].startswith("Updated Ledger:\n")
    ledger1 = json.loads(contents[2][len("Updated Ledger:\n") :])
    assert set(ledger1.keys()) == {
        "is_request_satisfied",
        "is_in_loop",
        "is_progress_being_made",
        "next_speaker",
        "instruction_or_question",
    }
    assert ledger1["next_speaker"]["answer"] == "WebSurfer"
    assert agents[3] == "Orchestrator (-> WebSurfer)"
    assert agents[4] == "WebSurfer"
    assert "Here is a screenshot of [France]" in contents[4]
    assert r["steps"][4]["has_tool_output"] is True

    # Round 2: Updated Ledger -> Orchestrator (-> Assistant) -> Next speaker Assistant -> Assistant
    assert agents[5] == "Orchestrator (thought)"
    assert agents[6] == "Orchestrator (-> Assistant)"
    assert agents[7] == "Orchestrator (thought)"
    assert contents[7] == "Next speaker Assistant"
    assert agents[8] == "Assistant"

    # Terminal turn: Updated Ledger (satisfied=True) -> Orchestrator (termination condition)
    assert agents[9] == "Orchestrator (thought)"
    ledger_end = json.loads(contents[9][len("Updated Ledger:\n") :])
    assert ledger_end["is_request_satisfied"]["answer"] is True
    assert agents[10] == "Orchestrator (termination condition)"
    assert "FINAL ANSWER: Paris" in contents[10]


def test_mixed_siblings_share_same_schema_in_dual_mode(tmp_path: Path) -> None:
    """In 50/50 dual-schema mode, pass & fail rollouts of the same task_id MUST receive the same schema."""
    src = tmp_path / "src.jsonl"
    dst = tmp_path / "dst.jsonl"
    rows = []
    for t in range(20):
        rows.append(_sample_v04_record(outcome_y=1, task_id=f"task_{t}"))
        rows.append(_sample_v04_record(outcome_y=0, task_id=f"task_{t}"))
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    stats = build_aligned_jsonl(src, dst, v02_frac=0.5, seed=123)
    assert stats["n_total"] == 40
    assert stats["n_v02"] > 0 and stats["n_v04"] > 0

    out_rows = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_task: dict[str, set[str]] = {}
    for r in out_rows:
        by_task.setdefault(r["task_id"], set()).add(r.get("schema_variant", "v04"))
    for tid, variants in by_task.items():
        assert len(variants) == 1, f"Task {tid} mixed schemas across siblings: {variants}"


def test_extract_clean_question() -> None:
    assert extract_clean_question("Date: X\n# Question\nHello?") == "Hello?"
    assert extract_clean_question("Plain question?") == "Plain question?"


def test_nofinal_omits_terminal_turns_symmetrically() -> None:
    r_pos = convert_record_to_v02(_sample_v04_record(outcome_y=1), include_final_answer=False)
    r_neg = convert_record_to_v02(_sample_v04_record(outcome_y=0), include_final_answer=False)
    assert r_pos["steps"] == r_neg["steps"]
    assert all(s["agent"] != "Orchestrator (termination condition)" for s in r_pos["steps"])
    assert r_pos["steps"][-1]["agent"] == "Assistant"
