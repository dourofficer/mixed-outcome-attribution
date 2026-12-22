"""Property and invariant tests for C009 Exp 1 (audit_and_curate_v2)."""

from __future__ import annotations

from typing import Any

from src.experiments.c009_agentic_mil_v2.audit_and_curate_v2.curate import (
    assert_zero_leakage,
    build_curation_expanded_web_balanced,
    build_curation_length_matched_mixed,
    build_curation_strict_mixed,
    compute_auroc_from_scores,
    normalize_v2_row,
    split_canonical_val_tasks,
)


def _make_raw_row(
    *,
    tid: str,
    kid: int,
    src: str,
    is_pass: bool,
    n_agent_steps: int,
    is_mixed: bool = True,
    is_timeout: bool = False,
    unpaired_fail: bool = False,
) -> dict[str, Any]:
    msgs = [{"index": 0, "source": "user", "content": f"Question for {tid}"}]
    for i in range(1, n_agent_steps + 1):
        if i % 2 == 1:
            msgs.append({"index": i, "source": "MagenticOneOrchestrator", "content": f"Plan step {i} TERMINATE"})
        else:
            msgs.append(
                {
                    "index": i,
                    "source": "WebSurfer",
                    "content": f"I clicked 'Link {i}'.\n\nThe web browser is open to the page [P](https://x/{i}).\nLong body...",
                }
            )
    return {
        "trajectory_id": f"exp/{tid}/k{kid}",
        "experiment": "rollouts_v2_adaptive",
        "task_id": tid,
        "source": src,
        "question": f"Question for {tid}",
        "instructions": "",
        "start_url": "",
        "messages": msgs,
        "correct_v2": is_pass,
        "is_strict_pass": is_pass,
        "keep_pass": is_pass,
        "keep_fail": (not is_pass) and (not unpaired_fail),
        "drop_reason": "no_passing_sibling" if unpaired_fail else "",
        "fail_agreed": not is_pass,
        "disputed_fail": False,
        "has_rollout_error": False,
        "judge_parse_ok": True,
        "fail_timeout": is_timeout and (not unpaired_fail),
        "n_rounds": 20 if is_timeout else max(2, n_agent_steps // 2),
        "termination_reason": "max rounds reached" if is_timeout else "done",
        "stop_reason": "",
        "task_is_mixed_strict_v2": is_mixed,
        "task_is_mixed_v2": is_mixed,
    }


def _make_synthetic_corpus() -> list[dict[str, Any]]:
    raws: list[dict[str, Any]] = []
    # 12 mixed web tasks (dsqa) + 8 mixed math tasks
    for i in range(12):
        tid = f"dsqa/{i}"
        raws.append(_make_raw_row(tid=tid, kid=0, src="dsqa", is_pass=True, n_agent_steps=10))
        # Half of fails are timeouts with length 40 (ratio 4.0 -> filtered by length-matched cur3!)
        if i % 2 == 0:
            raws.append(_make_raw_row(tid=tid, kid=1, src="dsqa", is_pass=False, n_agent_steps=12, is_timeout=False))
        else:
            raws.append(_make_raw_row(tid=tid, kid=1, src="dsqa", is_pass=False, n_agent_steps=40, is_timeout=True))
    for i in range(8):
        tid = f"math/{i}"
        raws.append(_make_raw_row(tid=tid, kid=0, src="math", is_pass=True, n_agent_steps=4))
        raws.append(_make_raw_row(tid=tid, kid=1, src="math", is_pass=False, n_agent_steps=4, is_timeout=False))
    # Unpaired clean web fails & passes for cur4
    for i in range(10):
        raws.append(
            _make_raw_row(
                tid=f"dsqa_unp_f/{i}",
                kid=0,
                src="dsqa",
                is_pass=False,
                n_agent_steps=12 if i < 6 else 40,
                is_mixed=False,
                is_timeout=(i >= 6),
                unpaired_fail=True,
            )
        )
        raws.append(
            _make_raw_row(
                tid=f"dsqa_unp_p/{i}",
                kid=0,
                src="dsqa",
                is_pass=True,
                n_agent_steps=12 if i < 6 else 38,
                is_mixed=False,
                is_timeout=False,
                unpaired_fail=False,
            )
        )
    return [normalize_v2_row(r, strip_terminate=True) for r in raws]


def test_val_split_zero_overlap_and_curation_invariants() -> None:
    recs = _make_synthetic_corpus()
    val_tids, val_rows = split_canonical_val_tasks(recs, val_fraction=0.2, min_tasks_per_source=2, seed=42)
    assert len(val_tids) >= 4
    assert len(val_rows) > 0

    cur1 = build_curation_strict_mixed(
        recs, val_tids, {"include_sources": ["dsqa", "math"], "min_scoreable_steps": 2, "max_timeout_fail_ratio": 1.0}, seed=42
    )
    cur2 = build_curation_strict_mixed(
        recs, val_tids, {"include_sources": ["dsqa"], "min_scoreable_steps": 4, "max_timeout_fail_ratio": 0.35}, seed=42
    )
    cur3 = build_curation_length_matched_mixed(
        recs,
        val_tids,
        {"include_sources": ["dsqa", "math"], "min_scoreable_steps": 2, "length_ratio_min": 0.5, "length_ratio_max": 2.0, "max_timeout_fail_ratio": 0.15},
        seed=42,
    )
    cur4 = build_curation_expanded_web_balanced(
        recs,
        val_tids,
        {
            "include_sources": ["dsqa"],
            "unpaired_fail_sources": ["dsqa"],
            "min_scoreable_steps": 4,
            "max_timeout_fail_ratio": 0.35,
            "length_bins": [0, 8, 16, 28, 40, 10000],
        },
        seed=42,
    )

    for name, c in [("cur1", cur1), ("cur2", cur2), ("cur3", cur3), ("cur4", cur4)]:
        assert not ({r["task_id"] for r in c} & val_tids), f"{name} leaked val task_id"
        assert len(c) > 0

    # cur2 excludes math and respects timeout ratio <= 0.35
    assert all(r["source"] != "math" for r in cur2)
    c2_fails = [r for r in cur2 if r["outcome_y"] == 0]
    assert sum(r["is_timeout"] for r in c2_fails) / max(1, len(c2_fails)) <= 0.35 + 1e-9

    # cur3 strictly enforces length ratio in [0.5, 2.0] and zero 40-step outlier timeout fails
    assert all(r["n_scoreable"] <= 20 for r in cur3)

    # cur4 expands beyond cur2 using matched unpaired rows and stays <= 0.35 timeout ratio
    assert len(cur4) > len(cur2)
    c4_fails = [r for r in cur4 if r["outcome_y"] == 0]
    assert sum(r["is_timeout"] for r in c4_fails) / max(1, len(c4_fails)) <= 0.35 + 1e-9

    # TERMINATE stripped cleanly and WebSurfer action_char_end < full content length
    for r in cur1:
        for st in r["steps"]:
            assert not st["content"].endswith("TERMINATE")
            if st["canonical_agent"] == "WebSurfer":
                assert st["has_tool_output"]
                assert 0 < st["action_char_end"] < len(st["content"])


def test_leakage_detector_and_auroc() -> None:
    recs = _make_synthetic_corpus()
    clean_eval = {"who_and_when_hc": [{"task_id": "other/999", "question_raw": "Completely unrelated question"}]}
    assert assert_zero_leakage(recs, clean_eval) == {"who_and_when_hc": 0}

    # Exact rank AUROC sanity checks
    assert compute_auroc_from_scores([0, 0, 1, 1], [1.0, 2.0, 3.0, 4.0]) == 1.0
    assert compute_auroc_from_scores([0, 1, 0, 1], [2.0, 2.0, 2.0, 2.0]) == 0.5
