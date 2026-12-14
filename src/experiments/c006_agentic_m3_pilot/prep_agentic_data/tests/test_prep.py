"""Unit tests for C006 agentic data curation, parsing, and leakage assertions."""

from __future__ import annotations

import pytest

from src.experiments.c006_agentic_m3_pilot.prep_agentic_data.prep import (
    assert_zero_leakage,
    curate_train_option_a,
    parse_mp_console_log,
)


def _make_raw_row(
    idx: int,
    source: str,
    correct: bool,
    *,
    timeout: bool = False,
    mixed: bool = False,
    task_id: str | None = None,
) -> dict:
    return {
        "trajectory_id": f"{source}_{idx}",
        "task_id": task_id or f"{source}/task_{idx // 2}",
        "source": source,
        "group": "coding_math" if source == "math" else "web_hybrid",
        "question": f"Unique question {source} #{idx}",
        "instructions": "",
        "start_url": "",
        "messages": [
            {"index": 0, "source": "user", "content": "Solve it"},
            {"index": 1, "source": "MagenticOneOrchestrator", "content": "Plan"},
            {"index": 2, "source": "WebSurfer", "content": "Result"},
        ],
        "correct": correct,
        "is_clean_fail": (not correct),
        "has_rollout_error": False,
        "judge_parse_ok": True,
        "termination_reason": "Max rounds reached." if timeout else "Solved",
        "stop_reason": "Max rounds reached." if timeout else "Solved",
        "n_rounds": 20 if timeout else 4,
        "task_is_mixed_clean": mixed,
    }


def test_curate_option_a_drops_gaia_caps_timeouts_and_keeps_all_math_fails() -> None:
    raw = []
    # Add GAIA rows that must be completely dropped
    for i in range(10):
        raw.append(_make_raw_row(i, "gaia", correct=(i % 2 == 0)))
    # Add web/coding: 60 pass, 20 non-timeout fail, 25 timeout fail
    for i in range(60):
        raw.append(_make_raw_row(i, "dsqa", correct=True, mixed=(i < 10)))
    for i in range(60, 80):
        raw.append(_make_raw_row(i, "taskcraft", correct=False, timeout=False, mixed=(i < 70)))
    for i in range(80, 105):
        raw.append(_make_raw_row(i, "webwalkerqa", correct=False, timeout=True, mixed=(i < 95)))
    # Add math: 50 pass, 6 fail
    for i in range(50):
        raw.append(_make_raw_row(i, "math", correct=True, mixed=(i < 6)))
    for i in range(50, 56):
        raw.append(_make_raw_row(i, "math", correct=False, mixed=True))

    recs, stats = curate_train_option_a(
        raw,
        drop_sources={"gaia"},
        web_coding_sources={"dsqa", "taskcraft", "webwalkerqa"},
        math_sources={"math"},
        max_web_timeout_fails=10,
        math_target_ratio=0.10,
        seed=42,
    )
    assert all(r["source"] != "gaia" for r in recs)
    assert stats["n_fail_timeout"] == 10
    assert stats["by_source"]["math"]["fail"] == 6  # all math fails kept
    assert abs(stats["math_ratio"] - 0.10) < 0.015
    assert all(r["scoreable_mask"] == [False, True, True] for r in recs)


def test_assert_zero_leakage_detects_uuid_and_question_overlap() -> None:
    tr = [
        {
            "id": "t1",
            "task_id": "dsqa/0b260a57-3f3a-4405-9f29-6d7a1012dbfb",
            "source": "dsqa",
            "question_raw": "What is the answer to life?",
            "prompt": "What is the answer to life?",
        }
    ]
    ev_clean = {"s": [{"id": "e1", "task_id": "other-uuid", "question_raw": "Different question"}]}
    assert assert_zero_leakage(tr, ev_clean) == {"s": 0}

    ev_uuid = {"s": [{"id": "e2", "task_id": "0b260a57-3f3a-4405-9f29-6d7a1012dbfb", "question_raw": "Other"}]}
    with pytest.raises(AssertionError):
        assert_zero_leakage(tr, ev_uuid)

    ev_q = {"s": [{"id": "e3", "task_id": "other-uuid", "question_raw": "  what is the   ANSWER to life? "}]}
    with pytest.raises(AssertionError):
        assert_zero_leakage(tr, ev_q)


def test_parse_mp_console_log() -> None:
    log = (
        "noise before start\n"
        "SCENARIO.PY STARTING !#!#\n"
        "---------- user ----------\n"
        "Find X\n"
        "---------- Orchestrator (thought) ----------\n"
        "Step 1 plan\n"
        "---------- WebSurfer ----------\n"
        "Clicked link\n"
    )
    turns = parse_mp_console_log(log)
    assert [t["agent"] for t in turns] == ["user", "Orchestrator (thought)", "WebSurfer"]
    assert [t["index"] for t in turns] == [0, 1, 2]
    assert turns[2]["content"] == "Clicked link"
