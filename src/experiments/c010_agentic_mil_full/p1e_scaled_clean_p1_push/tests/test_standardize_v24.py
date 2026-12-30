"""Unit tests for StandardizeV2.4 fixes (TE-M1 full ledgers, Orchestrator role attribution, inline [ComputerTerminal], empty tail strip)."""

from __future__ import annotations

import json

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.standardize_v22 import (
    strip_trailing_standalone_terminate_steps,
    upgrade_te_m1_steps_to_v24,
)
from src.utils.agentic_v2 import split_action_and_tool_output
from src.utils.standardize_v2 import format_te_progress_ledger_json, is_te_m1_orchestrator_call


def test_format_te_progress_ledger_json_preserves_failure_fields() -> None:
    raw = json.dumps(
        {
            "is_request_satisfied": {"reason": "Stalled on CAPTCHA at /local/thanhdo/m1_work/run1/out.txt", "answer": False},
            "is_in_loop": {"reason": "Repeated clicks on Zillow homepage", "answer": True},
            "is_progress_being_made": {"reason": "No new listings retrieved", "answer": False},
            "next_speaker": {"reason": "Ask WebSurfer again", "answer": "WebSurfer"},
            "instruction_or_question": {
                "reason": "Try alternative query",
                "answer": "## ANSWER\nCheck Zillow for PEI TERMINATE",
            },
        }
    )
    formatted, ok = format_te_progress_ledger_json(raw)
    assert ok is True
    assert formatted.startswith("Updated Ledger:\n")
    parsed = json.loads(formatted[len("Updated Ledger:\n") :])
    assert parsed["is_in_loop"]["answer"] is True
    assert parsed["is_progress_being_made"]["answer"] is False
    assert "Repeated clicks on Zillow homepage" in parsed["is_in_loop"]["reason"]
    assert "/local/thanhdo" not in parsed["is_request_satisfied"]["reason"]
    assert "## ANSWER" not in parsed["instruction_or_question"]["answer"]
    assert not parsed["instruction_or_question"]["answer"].endswith("TERMINATE")


def test_is_te_m1_orchestrator_call_detects_all_4_prompt_types_and_not_workers() -> None:
    ledger_body = json.dumps(
        {
            "is_request_satisfied": {"reason": "no", "answer": False},
            "instruction_or_question": {"reason": "r", "answer": "Search X"},
        }
    )
    assert is_te_m1_orchestrator_call({"input": {"messages": []}}, ledger_body) is True

    fact_step = {
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": "We are working to address the following user request. Please answer the following questions.",
                }
            ]
        }
    }
    assert is_te_m1_orchestrator_call(fact_step, "Here's the updated fact sheet:\n1. GIVEN OR VERIFIED FACTS") is True

    plan_step = {
        "input": {"messages": [{"role": "user", "content": "Please devise an updated plan to address the request."}]}
    }
    assert is_te_m1_orchestrator_call(plan_step, "- **WebSurfer**: Search Wikipedia") is True

    final_step = {
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": "Based on the information gathered, provide the final answer to the original request.\nThe answer should be phrased as if you were speaking to the user.",
                }
            ]
        }
    }
    assert is_te_m1_orchestrator_call(final_step, "55\n\nThe quiz includes...") is True

    # Real worker turns must return False
    ws_step = {"input": {"messages": [{"role": "user", "content": "Search ScienceDirect for Reference Works."}]}}
    assert is_te_m1_orchestrator_call(ws_step, "I typed 'ScienceDirect' into the browser search bar.") is False
    coder_step = {"input": {"messages": [{"role": "user", "content": "Write Python code to parse sales.csv."}]}}
    assert is_te_m1_orchestrator_call(coder_step, "```python\nimport pandas as pd\n```") is False


def test_split_action_and_tool_output_protects_ledger_before_inline_computer_terminal() -> None:
    ledger = 'Updated Ledger:\n{\n  "next_speaker": {"answer": "Computer_terminal"}\n}'
    content = ledger + "\n\n[ComputerTerminal]:\nexitcode: 0 (execution succeeded)\n" + ("line\n" * 500)
    sp = split_action_and_tool_output("Orchestrator", content)
    assert sp.has_tool_output is True
    assert sp.tool_output_kind == "merged_computer_terminal"
    assert sp.action_char_end == len(ledger)
    assert sp.action_plus_status_char_end > sp.action_char_end


def test_strip_trailing_empty_and_terminate_steps() -> None:
    steps = [
        {"index": 0, "agent": "ExpertA", "content": "Compute result"},
        {"index": 1, "agent": "ExpertB", "content": "Answer is 42"},
        {"index": 2, "agent": "Verification_Expert", "content": ""},
        {"index": 3, "agent": "Verification_Expert", "content": "TERMINATE"},
    ]
    out, omap, n_st = strip_trailing_standalone_terminate_steps(steps, [0, 1, 7, 8], strip_trailing_empty=True)
    assert len(out) == 2
    assert omap == [0, 1]
    assert n_st == 2
    assert [s["index"] for s in out] == [0, 1]


def test_upgrade_te_m1_steps_to_v24_replaces_delegations_inserts_final_satisfied_ledger_and_merges_ct() -> None:
    te_steps = [
        {"index": 0, "agent": "user", "content": "What is 2+2?"},
        {"index": 1, "agent": "Orchestrator", "content": "1. GIVEN OR VERIFIED FACTS\n- Compute 2+2"},
        {"index": 2, "agent": "Orchestrator", "content": "- **Coder**: Run python"},
        {"index": 3, "agent": "Orchestrator", "content": "Please write python to compute 2+2."},
        {"index": 4, "agent": "Coder", "content": "```python\nprint(2+2)\n```"},
        {"index": 5, "agent": "Orchestrator", "content": "Execute the provided python script."},
        {"index": 6, "agent": "ComputerTerminal", "content": "exitcode: 0\n4"},
        {"index": 7, "agent": "Orchestrator", "content": "The answer is 4."},
    ]
    led1 = (
        "please write python to compute 2+2.",
        'Updated Ledger:\n{\n  "is_request_satisfied": {"answer": false},\n  "instruction_or_question": {"answer": "Please write python to compute 2+2."}\n}',
    )
    led2 = (
        "execute the provided python script.",
        'Updated Ledger:\n{\n  "is_request_satisfied": {"answer": false},\n  "next_speaker": {"answer": "Computer_terminal"},\n  "instruction_or_question": {"answer": "Execute the provided python script."}\n}',
    )
    led3 = (
        "task complete.",
        'Updated Ledger:\n{\n  "is_request_satisfied": {"answer": true},\n  "instruction_or_question": {"answer": "Task complete."}\n}',
    )
    out, stats = upgrade_te_m1_steps_to_v24(te_steps, [led1, led2, led3])
    assert stats["n_ledgers_replaced"] == 2
    assert stats["n_final_ledger_inserted"] == 1
    assert stats["n_ct_merged"] == 1
    # Step 6 ComputerTerminal merged into Step 5 ledger; Step 6 is now satisfied ledger; Step 7 is final answer
    assert all(s["agent"] != "ComputerTerminal" for s in out)
    assert out[3]["content"].startswith("Updated Ledger:\n")
    assert out[5]["content"].startswith("Updated Ledger:\n")
    assert "\n\n[ComputerTerminal]:\nexitcode: 0\n4" in out[5]["content"]
    assert out[6]["content"].startswith("Updated Ledger:\n") and '"answer": true' in out[6]["content"]
    assert out[7]["agent"] == "Orchestrator" and out[7]["content"] == "The answer is 4."
