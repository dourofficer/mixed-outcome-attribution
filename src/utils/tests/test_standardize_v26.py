"""Property and invariant tests for StandardizeV2.6 (`src/utils/standardize_v26.py`)."""

from __future__ import annotations

from src.utils.standardize_v26 import (
    audit_v26_split,
    is_captain_broken_speaker_select,
    is_captain_no_groupchat_or_proxy,
    is_false_negative_fail_trace,
    purge_v32_defects,
    render_captain_record_v26,
    render_m1_record_v26,
    select_balanced_system_v26,
)


def _make_clean_captain_row(tid: str, y: int, k: int, *, src: str = "frames", era: str = "v4_fresh", n_extra: int = 0) -> dict:
    ans = "Emirates" if y == 1 else "Japan Airlines"
    steps = [
        {"index": 0, "agent": "user", "content": "Today's date is 2026-12-27.\n# Task\nYou need to solve...\n# Question\nWhich airline?"},
        {"index": 1, "agent": "WebServing_Expert", "content": f"{_mgr_hdr()} Searching for airline..."},
        {"index": 2, "agent": "Computer_terminal", "content": "exitcode: 0\nFound ICE system results"},
    ]
    for i in range(n_extra):
        steps.append({"index": len(steps), "agent": "InformationVerification_Expert", "content": f"Step {i} verification"})
    steps.append({"index": len(steps), "agent": "InformationVerification_Expert", "content": f"Final answer: {ans}\nTERMINATE"})

    te_steps = [
        {"index": 0, "agent": "Orchestrator", "content": '```json\n{"WebServing_Expert": "web"}\n```'},
        {"index": 1, "agent": "Orchestrator", "content": "Select next speaker: WebServing_Expert"},
        {"index": 2, "agent": "WebServing_Expert", "content": "Searching for airline...\n\n[Computer_terminal]:\nexitcode: 0"},
        {"index": 3, "agent": "Orchestrator", "content": "Select next speaker: InformationVerification_Expert"},
        {"index": 4, "agent": "InformationVerification_Expert", "content": f"Verified {ans}."},
        {"index": 5, "agent": "Orchestrator", "content": f"The airline is {ans}."},
    ]
    return {
        "id": f"cap::{tid}::k{k}",
        "task_id": tid,
        "source": src,
        "bucket": "web",
        "gen_era": era,
        "serp_bucket": "no_serp",
        "prompt": "Which airline?",
        "question_raw": "Which airline?",
        "outcome_y": y,
        "k": k,
        "steps": steps,
        "te_cap_steps": te_steps,
        "team_agents": ["WebServing_Expert", "InformationVerification_Expert"],
    }


def _mgr_hdr() -> str:
    return "You are given: (1) a task and advises from your manager with a specific plan"


def test_v26_defect_detectors_catch_all_three_captain_bugs() -> None:
    gold_map = {"databench_xlsx/002_Titanic_11": "18-30", "frames/1": "Emirates", "m1/1": "['Algeria', 'Andorra']"}

    # 1. No-groupchat / proxy shortcut
    proxy_row = {
        "task_id": "frames/1",
        "source": "frames",
        "outcome_y": 0,
        "steps": [
            {"index": 0, "agent": "user", "content": "Which airline?"},
            {"index": 1, "agent": "assistant", "content": "I'm a proxy and I can only execute your tool or end the conversation."},
        ],
        "te_cap_steps": [{"index": 0, "agent": "Orchestrator", "content": "Plan only"}],
        "team_agents": [],
    }
    assert is_captain_no_groupchat_or_proxy(proxy_row) is True

    # 2. Broken 'Select next speaker: True' abort
    bad_sel = _make_clean_captain_row("frames/1", 0, 1)
    bad_sel["te_cap_steps"][-1] = {"index": 5, "agent": "Orchestrator", "content": "Select next speaker: True"}
    assert is_captain_broken_speaker_select(bad_sel) is True

    # 3. False-negative FAIL trace stating exact gold answer
    fn_cap = _make_clean_captain_row("databench_xlsx/002_Titanic_11", 0, 2, src="databench_xlsx")
    fn_cap["te_cap_steps"][-1]["content"] = "The category with highest count is 18-30.\n\n**Final Answer:** 18-30"
    is_fn, _ = is_false_negative_fail_trace(fn_cap, system="captain", gold_map=gold_map)
    assert is_fn is True

    fn_m1 = {
        "task_id": "m1/1",
        "source": "databench_xlsx",
        "outcome_y": 0,
        "steps": [{"index": 0, "agent": "MagenticOneOrchestrator", "content": "list[Algeria, Andorra]"}],
    }
    assert is_false_negative_fail_trace(fn_m1, system="m1", gold_map=gold_map)[0] is True

    # Clean row passes all checks
    clean = _make_clean_captain_row("frames/1", 0, 0)
    kept, drops = purge_v32_defects([clean, _make_clean_captain_row("frames/1", 1, 1), proxy_row, bad_sel], system="captain", gold_map=gold_map)
    assert len(kept) == 2
    assert drops["no_groupchat_or_proxy"] == 1
    assert drops["broken_select_speaker"] == 1


def test_v26_captain_and_m1_dual_view_rendering_invariants() -> None:
    cap = _make_clean_captain_row("frames/10", 1, 0)
    ww = render_captain_record_v26(cap, target_view="ww_ag_view_merged")
    te = render_captain_record_v26(cap, target_view="te_cap_view_v25")

    # Leading user echo dropped, Computer_terminal merged inline on ww_ag_view_merged
    assert all(s["agent"].lower() != "user" for s in ww["steps"])
    assert all(s["agent"] != "Computer_terminal" for s in ww["steps"])
    assert any("[Computer_terminal]:" in s["content"] for s in ww["steps"])
    # StandardizeV2.5: 0 "Select next speaker:" steps remain in te_cap_view_v25
    assert all(not s["content"].startswith("Select next speaker:") for s in te["steps"])
    assert len(te["steps"]) == 4

    # M1 embedded ledgers & WebSurfer reasoning rendering
    m1_raw = {
        "id": "m1::dsqa/1::k0",
        "task_id": "dsqa/1",
        "source": "dsqa",
        "gen_era": "v4_fresh",
        "serp_bucket": "only_google",
        "prompt": "Find university?",
        "outcome_y": 0,
        "k": 0,
        "steps": [
            {"index": 0, "agent": "user", "content": "Find university?"},
            {"index": 1, "agent": "MagenticOneOrchestrator", "content": "1. GIVEN OR VERIFIED FACTS\nNone\n\nWe are working to address the following user request:\nFind university?"},
            {"index": 2, "agent": "MagenticOneOrchestrator", "content": "Search Guardian University Guide 2024"},
            {"index": 3, "agent": "WebSurfer", "content": "I typed 'guardian university guide' into [Google](https://www.google.com/search?q=guardian)"},
            {"index": 4, "agent": "MagenticOneOrchestrator", "content": "Final answer: Oxford\nTERMINATE"},
        ],
        "m1_ledgers": [
            {
                "is_request_satisfied": {"reason": "need search", "answer": False},
                "instruction_or_question": {"answer": "Search Guardian University Guide 2024"},
            },
            {
                "is_request_satisfied": {"reason": "done", "answer": True},
                "instruction_or_question": {"answer": "Summarize"},
            },
        ],
        "m1_ws_calls": [
            {"fn_name": "web_search", "arguments": '{"query": "guardian university guide", "reasoning": "Look up rankings"}'}
        ],
    }
    m1_ww = render_m1_record_v26(m1_raw, target_view="ww_hc_view")
    m1_te = render_m1_record_v26(m1_raw, target_view="te_m1_view_v24")
    assert m1_ww["steps"][0]["content"].startswith("Initial plan:")
    assert any(s["content"].startswith("Updated Ledger:\n") for s in m1_ww["steps"])
    assert any(s["content"].startswith("Updated Ledger:\n") for s in m1_te["steps"])
    assert any("Reasoning: Look up rankings" in s["content"] for s in m1_te["steps"])
    assert all("google.com" not in s["content"].lower() for s in m1_te["steps"])


def test_v26_balanced_sampler_preserves_mixed_and_cell_balance() -> None:
    pool = []
    # Create 12 tasks across 2 eras & 2 sources, with asymmetric 2P+1F and 1P+2F rollouts
    for idx in range(12):
        era = "v4_fresh" if idx < 6 else "v3.1_clean"
        src = "frames" if idx % 2 == 0 else "dsqa"
        tid = f"{src}/t{idx}"
        r_p0 = render_captain_record_v26(_make_clean_captain_row(tid, 1, 0, src=src, era=era, n_extra=idx % 2), target_view="te_cap_view_v25")
        r_f0 = render_captain_record_v26(_make_clean_captain_row(tid, 0, 1, src=src, era=era, n_extra=(idx + 1) % 2), target_view="te_cap_view_v25")
        pool.extend([r_p0, r_f0])
        # Extra rollout: even idx gets extra PASS, odd idx in same (era, src) wait -> idx 0 & 2 both frames!
        extra_y = 1 if (idx // 2) % 2 == 0 else 0
        r_ex = render_captain_record_v26(_make_clean_captain_row(tid, extra_y, 2, src=src, era=era, n_extra=1), target_view="te_cap_view_v25")
        pool.append(r_ex)

    # 12 tasks * 2 = 24 within-task rows, plus cell-matched extra pairs -> request 28 rows
    sel, st = select_balanced_system_v26(pool, target_rows=28, seed=42)
    assert len(sel) == 28
    assert st["n_within_task_pairs"] == 12
    assert st["n_cell_matched_extra_pairs"] == 2

    aud = audit_v26_split(sel, forbid_tids={"frames/eval_only"}, forbid_qs={"forbidden question"})
    assert aud["mixed_trace_frac"] == 1.0
    assert aud["unbalanced_cells"] == {}
    assert aud["era_only_auroc"] == 0.5
    assert aud["source_only_auroc"] == 0.5
    assert aud["forbid_tid_leaks"] == 0
