"""Fast CPU unit tests for C010 Pillar 1E (`p1e_scaled_clean_p1_push`)."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[5]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.pooling_p1e import (  # noqa: E402
    P1EObjectiveConfig,
    VALID_P1E_OBJECTIVES,
    botk_mean_1d,
    compute_p1e_trace_loss,
    pool_p1e_bag_from_logits,
    pool_p1e_np,
)
from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.prepare_p1e import (  # noqa: E402
    _load_and_dedup_corpora,
    build_capped_mixed_subset,
    build_hybrid_subset,
    compute_subset_audit,
)
from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.standardize_v22 import (  # noqa: E402
    classify_m1_serp_engine,
    clean_text_v22,
    fix_te_m1_eval_step1_role,
    is_captain_clean_eligible,
    is_m1_timeout_rescue,
    normalize_serp_brand_v22,
    render_captain_dual_views_v22,
    render_m1_dual_views_v22,
    split_m1_te_initial_plan,
    standardize_eval_split_v22,
    standardize_ww_ag_eval_v22,
    strip_trailing_standalone_terminate_steps,
)


def test_split_m1_te_initial_plan() -> None:
    raw_init = (
        "We are working to address the following user request:\n\nQ\n\n"
        "To answer this request we have assembled the following team:\nFileSurfer: ...\n\n"
        "Here is an initial fact sheet to consider:\n\n1. GIVEN OR VERIFIED FACTS\n- fact A\n\n"
        "Here is the plan to follow as best as possible:\n\nHere is the plan to address the request efficiently:\n\n"
        "* Step 1: search"
    )
    steps = [
        {"index": 0, "agent": "Orchestrator", "content": raw_init},
        {"index": 1, "agent": "Orchestrator", "content": "Search for A"},
        {"index": 2, "agent": "WebSurfer", "content": "I typed 'A'"},
    ]
    out, did = split_m1_te_initial_plan(steps)
    assert did == 1
    assert len(out) == 4
    assert out[0]["agent"] == "Orchestrator" and out[0]["content"].startswith("1. GIVEN OR VERIFIED FACTS")
    assert "assembled the following team" not in out[0]["content"]
    assert out[1]["agent"] == "Orchestrator" and out[1]["content"].startswith("* Step 1: search")
    assert out[3]["agent"] == "WebSurfer"


def test_fix_te_m1_eval_step1_role_preserves_real_actions() -> None:
    rows = [
        {
            "id": "t_bad",
            "gt_orig": 3,
            "orig_step_map": [0, 1, 2, 3],
            "steps": [
                {"agent": "Orchestrator", "content": "1. GIVEN OR VERIFIED FACTS"},
                {"agent": "WebSurfer", "content": "- **WebSurfer**: search for X", "has_toolcall": False, "obs_attached": False},
                {"agent": "Orchestrator", "content": "Search X"},
                {"agent": "WebSurfer", "content": "I typed 'X'"},
            ],
        },
        {
            "id": "t_real_ws",
            "gt_orig": 1,
            "orig_step_map": [0, 1, 2],
            "steps": [
                {"agent": "Orchestrator", "content": "1. GIVEN OR VERIFIED FACTS"},
                {"agent": "WebSurfer", "content": "Reasoning: need X\n\nI typed 'X' into the browser search bar.", "has_toolcall": True, "obs_attached": True},
                {"agent": "Orchestrator", "content": "Done"},
            ],
        },
    ]
    fixed, stats = fix_te_m1_eval_step1_role(rows)
    assert stats["n_step1_fixed"] == 1
    assert fixed[0]["steps"][1]["agent"] == "Orchestrator"
    assert fixed[0]["orig_step_map"] == [0, 1, 2, 3]
    assert fixed[0]["gt_orig"] == 3
    assert fixed[1]["steps"][1]["agent"] == "WebSurfer"


def test_captain_clean_eligible_blocks_timeout_rescues() -> None:
    base_ok = {
        "outcome_y": 1,
        "is_timeout": False,
        "steps": [{"agent": "Expert", "content": "Final answer: 42"}],
        "te_cap_steps": [{"agent": "Orchestrator", "content": "The answer is 42."}],
    }
    assert is_captain_clean_eligible(base_ok)
    assert not is_captain_clean_eligible({**base_ok, "is_timeout": True})
    assert not is_captain_clean_eligible({**base_ok, "outcome_y": 0, "is_timeout": True})
    assert not is_captain_clean_eligible(
        {
            **base_ok,
            "te_cap_steps": [
                {"agent": "Orchestrator", "content": "The scraping tool continues to fail. However, I have sufficient historical knowledge."}
            ],
        }
    )
    assert is_m1_timeout_rescue({"is_timeout": True, "outcome_y": 1})
    assert not is_m1_timeout_rescue({"is_timeout": True, "outcome_y": 0})


def test_classify_m1_serp_engine() -> None:
    assert classify_m1_serp_engine([{"agent": "WebSurfer", "content": "https://www.google.com/search?q=a"}]) == "only_google"
    assert classify_m1_serp_engine([{"agent": "WebSurfer", "content": "at DuckDuckGo https://duckduckgo.com/?q=a"}]) == "only_ddg"
    assert (
        classify_m1_serp_engine(
            [
                {"agent": "WebSurfer", "content": "https://www.google.com/search?q=a"},
                {"agent": "WebSurfer", "content": "https://duckduckgo.com/?q=b"},
            ]
        )
        == "both_or_other"
    )
    assert classify_m1_serp_engine([{"agent": "WebSurfer", "content": "https://en.wikipedia.org/wiki/Foo"}]) == "no_serp"
    assert classify_m1_serp_engine([{"agent": "Orchestrator", "content": "Search google.com"}]) == "no_serp"


def test_capped_mixed_and_hybrid_balance_serp_and_source() -> None:
    rows = []
    # 20 mixed tasks with biased SERP distributions + 10 disjoint tasks
    for t in range(20):
        src = "dsqa" if t % 2 == 0 else "frames"
        for k in range(4):
            y = 1 if k < 2 else 0
            sb = "only_google" if (y == 1 and k == 0) else ("only_ddg" if (y == 0 and k == 2) else "no_serp")
            rows.append(
                {
                    "id": f"m_{t}_{k}",
                    "task_id": f"t_{t}",
                    "source": src,
                    "outcome_y": y,
                    "is_timeout": False,
                    "n_steps": 12 + (k % 3),
                    "serp_bucket": sb,
                    "steps": [{"agent": "Orchestrator", "content": "hi"}] * (12 + (k % 3)),
                }
            )
    for t in range(20, 30):
        y = 1 if t < 25 else 0
        rows.append(
            {
                "id": f"d_{t}",
                "task_id": f"t_{t}",
                "source": "dsqa",
                "outcome_y": y,
                "is_timeout": False,
                "n_steps": 13,
                "serp_bucket": "no_serp",
                "steps": [{"agent": "Orchestrator", "content": "hi"}] * 13,
            }
        )
    mixed, m_audit = build_capped_mixed_subset(rows, system="m1", max_pairs_per_task=1, seed=7)
    assert m_audit["n_pass"] == m_audit["n_fail"]
    assert abs(m_audit["source_only_auroc"] - 0.5) < 1e-6
    assert abs(m_audit["serp_only_auroc"] - 0.5) < 1e-6
    assert m_audit["avg_traces_per_task"] <= 2.001

    hybrid, h_audit = build_hybrid_subset(mixed, rows, system="m1", max_disjoint_frac=0.25, seed=7)
    assert h_audit["n_pass"] == h_audit["n_fail"]
    assert abs(h_audit["source_only_auroc"] - 0.5) < 1e-6
    assert abs(h_audit["serp_only_auroc"] - 0.5) < 1e-6
    assert len(hybrid) >= len(mixed)


@pytest.mark.parametrize("objective", VALID_P1E_OBJECTIVES)
def test_torch_numpy_parity_and_gradients(objective: str) -> None:
    cfg = P1EObjectiveConfig(objective=objective, botk_k=3, interior_weight=0.65)
    z = torch.linspace(-2.5, 3.0, steps=14, dtype=torch.float32, requires_grad=True)
    bag_t, int_t, full_t = pool_p1e_bag_from_logits(z, cfg)
    bag_np = pool_p1e_np(z.detach().numpy().tolist(), cfg)
    assert math.isclose(float(bag_t.item()), bag_np, abs_tol=1e-5)
    assert torch.isfinite(int_t) and torch.isfinite(full_t)

    # Check adaptive botk for short trace T=2
    z_short = torch.tensor([1.0, -1.0], dtype=torch.float32)
    assert math.isclose(float(botk_mean_1d(z_short, k=3).item()), 0.0, abs_tol=1e-6)

    head = nn.Linear(8, 1)
    hidden = torch.randn(14, 8)
    loss_d = compute_p1e_trace_loss(head, hidden, [True] * 14, y_val=0.0, obj_cfg=cfg)
    loss_d["loss"].backward()
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    assert float(loss_d["loss"].item()) > 0.0


def test_p1e_config_resolves_and_frozen_check_clean() -> None:
    cfg_p = REPO / "scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/config.yaml"
    res = subprocess.run(
        [sys.executable, "-m", "src.utils.config", "resolve", str(cfg_p), "--out", "/tmp/p1e_cfg_test"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    chk = subprocess.run(
        [sys.executable, "-m", "src.utils.config", "check"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    bad = [ln for ln in (chk.stdout + "\n" + chk.stderr).splitlines() if "c010_agentic_mil_full" in ln]
    assert not bad, f"Unexpected C010 config drift: {bad}"


def test_strip_trailing_standalone_terminate_preserves_interior_and_views() -> None:
    # Single & consecutive trailing TERMINATE stripped; interior TERMINATE (TE-Cap gaia_task_125 pattern) kept
    steps_trail = [
        {"index": 0, "agent": "Excel_Expert", "content": "Run code"},
        {"index": 1, "agent": "Verification_Expert", "content": "Answer is 4.\nTERMINATE"},
        {"index": 2, "agent": "Verification_Expert", "content": "**TERMINATE**"},
        {"index": 3, "agent": "Verification_Expert", "content": "TERMINATE"},
    ]
    out, omap, n_st = strip_trailing_standalone_terminate_steps(steps_trail, [0, 2, 4, 5])
    assert n_st == 2
    assert len(out) == 2 and omap == [0, 2]
    assert out[1]["content"] == "Answer is 4."

    steps_interior = [
        {"index": 0, "agent": "CSV_Expert", "content": "Summary"},
        {"index": 1, "agent": "Verification_Expert", "content": "TERMINATE"},
        {"index": 2, "agent": "Orchestrator", "content": "Final answer: Cambridge"},
    ]
    out_i, omap_i, n_i = strip_trailing_standalone_terminate_steps(steps_interior, [20, 22, 24])
    assert n_i == 0
    assert len(out_i) == 3 and omap_i == [20, 22, 24]
    assert out_i[1]["content"] == "TERMINATE"

    # Never empties a 1-step trajectory
    one_s, one_m, n_one = strip_trailing_standalone_terminate_steps([{"index": 0, "agent": "A", "content": "TERMINATE"}], [0])
    assert n_one == 0 and len(one_s) == 1 and one_m == [0]

    # Captain dual-view train renderer strips trailing standalone TERMINATE symmetrically on BOTH views
    cap_rec = {
        "id": "cap_t1",
        "prompt": "Find X",
        "outcome_y": 1,
        "steps": [
            {"agent": "Expert", "content": "print(42)"},
            {"agent": "Computer_terminal", "content": "exitcode: 0\n42"},
            {"agent": "Expert", "content": "The answer is 42."},
            {"agent": "Expert", "content": "TERMINATE"},
        ],
        "te_cap_steps": [
            {"agent": "Orchestrator", "content": "Select next speaker: Expert"},
            {"agent": "Expert", "content": "The answer is 42."},
            {"agent": "Expert", "content": "TERMINATE"},
        ],
    }
    ww_v, te_v, st = render_captain_dual_views_v22(cap_rec, merge_computer_terminal=True)
    assert st["n_trailing_term_stripped"] == 2
    assert ww_v["steps"][-1]["content"] == "The answer is 42."
    assert te_v["steps"][-1]["content"] == "The answer is 42."


def test_normalize_serp_brand_and_fact_sheet_echo_cleanup() -> None:
    bing_s = "The web browser is open to the page [martial arts NYSE - Search](https://www.bing.com/search?q=martial+arts+NYSE&form=QBLH&cvid=123)."
    ddg_s = "The web browser is open to the page [martial arts NYSE at DuckDuckGo](https://duckduckgo.com/?q=martial+arts+NYSE&ia=web)."
    goog_s = "The web browser is open to the page [martial arts NYSE - Google Search](https://www.google.com/search?q=martial+arts+NYSE&sca_esv=abc)."
    c_bing = normalize_serp_brand_v22(bing_s)
    c_ddg = normalize_serp_brand_v22(ddg_s)
    c_goog = normalize_serp_brand_v22(goog_s)
    expected = "The web browser is open to the page [martial arts NYSE - Web Search](https://search.local/search?q=martial+arts+NYSE)."
    assert c_bing == expected and c_ddg == expected and c_goog == expected

    # Non-SERP pages stay untouched
    wiki = "The web browser is open to the page [Transformers](https://en.wikipedia.org/wiki/Transformers)."
    assert normalize_serp_brand_v22(wiki) == wiki
    assert normalize_serp_brand_v22("Open to [Google](https://www.google.com/).") == "Open to [Search Engine](https://search.local/)."

    # Synthetic container echo bullets stripped from Fact Sheets while preserving real task facts
    fact_sheet = (
        "[Pre-survey response provided below]\n\n"
        "1. GIVEN OR VERIFIED FACTS\n"
        "*   **Current Date:** 2026-12-27.\n"
        "*   **System Environment:** Linux 6.8.0-51-generic (x86_64).\n"
        "*   **Constraint:** No `sudo` usage allowed for commands.\n"
        "- Output format requirement: `## ANSWER` followed by numbers, then `## REASON`, and finally `TERMINATE`.\n"
        "- The task must be completed within 50 rounds of conversation.\n"
        "- Source: ScienceDirect.\n"
    )
    cleaned = clean_text_v22(fact_sheet, strip_synthetic_wrappers=True)
    assert "Pre-survey" not in cleaned
    assert "2026-12-27" not in cleaned
    assert "Linux 6.8.0-51-generic" not in cleaned
    assert "sudo" not in cleaned.lower()
    assert "Output format requirement" not in cleaned
    assert "50 rounds of conversation" in cleaned
    assert "ScienceDirect" in cleaned


def test_m1_dual_view_extracts_ws_reasoning_for_te_view_only(tmp_path: Path) -> None:
    lc_dir = tmp_path / "llm_calls"
    lc_dir.mkdir()
    # Call 1: Orchestrator ledger JSON
    (lc_dir / "001_orch.json").write_text(
        json.dumps(
            {
                "output": {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "is_request_satisfied": {"reason": "Not yet", "answer": False},
                                        "instruction_or_question": {"reason": "Search", "answer": "Search for Transformers director"},
                                    }
                                )
                            }
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    # Call 2: WebSurfer tool call with reasoning
    (lc_dir / "002_ws.json").write_text(
        json.dumps(
            {
                "output": {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "web_search",
                                            "arguments": json.dumps(
                                                {
                                                    "reasoning": "Need to find the director of Transformers movies.",
                                                    "query": "Transformers director",
                                                }
                                            ),
                                        }
                                    }
                                ],
                            }
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    rec = {
        "id": "m1_mock_1",
        "prompt": "Who directed Transformers?",
        "outcome_y": 1,
        "raw_llm_calls_dir": str(lc_dir),
        "steps": [
            {
                "agent": "Orchestrator",
                "content": (
                    "We are working to address the following user request:\n\nWho directed Transformers?\n\n"
                    "Here is an initial fact sheet to consider:\n\n1. GIVEN OR VERIFIED FACTS\n* Current Date: 2026-12-27\n* Target: director\n\n"
                    "Here is the plan to follow as best as possible:\n\n* Step 1: search"
                ),
            },
            {"agent": "Orchestrator", "content": "Search for Transformers director"},
            {
                "agent": "WebSurfer",
                "content": "I typed 'Transformers director' into the browser search bar.\n\nThe web browser is open to the page [Transformers director - Google Search](https://www.google.com/search?q=Transformers+director&sca_esv=99).",
            },
            {"agent": "Orchestrator", "content": "Michael Bay."},
            {"agent": "Orchestrator", "content": "TERMINATE"},
        ],
    }
    te_v, ww_v, st = render_m1_dual_views_v22(rec, need_ww_hc_view=True, need_te_m1_view=True)
    assert st["te_split_init"] == 1
    assert st["n_ws_reasoning_inserted"] == 1
    assert st["n_ledgers_inserted"] == 1
    assert st["n_trailing_term_stripped"] >= 1
    # te_m1_view_v22 gets WebSurfer Reasoning + SERP canonicalization + clean Fact Sheet + no trailing TERMINATE
    ws_te = [s for s in te_v["steps"] if s["agent"] == "WebSurfer"][0]["content"]
    assert ws_te.startswith("Reasoning: Need to find the director of Transformers movies.\n\nI typed 'Transformers director'")
    assert "search.local/search?q=Transformers+director" in ws_te
    assert "google.com" not in ws_te
    assert "2026-12-27" not in te_v["steps"][0]["content"]
    assert te_v["steps"][-1]["content"] == "Michael Bay."
    # ww_hc_view gets Updated Ledger and keeps 0% WebSurfer Reasoning
    ws_ww = [s for s in ww_v["steps"] if s["agent"] == "WebSurfer"][0]["content"]
    assert not ws_ww.startswith("Reasoning:")
    assert any(s["content"].startswith("Updated Ledger:\n") for s in ww_v["steps"])
    assert ww_v["steps"][-1]["content"] == "Michael Bay."


def test_real_eval_data_standardize_v22_invariants() -> None:
    eval_dir = REPO / "assets/experiments/c010_agentic_mil_full/eval_suite_v2/eval_data"
    if not eval_dir.is_dir():
        pytest.skip("Local eval_data not built yet")

    def _load(name: str) -> list[dict]:
        return [json.loads(ln) for ln in (eval_dir / name).open("r", encoding="utf-8") if ln.strip()]

    term_re = re.compile(r"^[\s*_`'\"]*TERMINATE[\s*_`'\".!]*$", re.IGNORECASE)
    serp_leak_re = re.compile(r"https?://(?:www\.)?(?:google\.[a-z.]+/search|bing\.com/search|duckduckgo\.com/)\?", re.IGNORECASE)

    # 1. WW-AG (126): trailing TERMINATE stripped (0 gold lost to TERMINATE), raw_term retains 71
    ww_ag_raw = _load("ww_ag.jsonl")
    ww_ag_m, st_m = standardize_ww_ag_eval_v22(ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=True)
    ww_ag_rt, st_rt = standardize_ww_ag_eval_v22(ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=False)
    assert len(ww_ag_m) == 126
    assert st_m["gt_preserved"] == 124 and st_rt["gt_preserved"] == 124
    assert st_m["n_trailing_term_stripped"] == 72
    assert sum(1 for r in ww_ag_m if term_re.match(r["steps"][-1]["content"])) == 0
    assert sum(1 for r in ww_ag_rt if term_re.match(r["steps"][-1]["content"])) == 71

    # 2. TE-Cap (85): 85/85 gold preserved, specifically including interior TERMINATE gt on gaia_task_125
    te_cap_raw = _load("te_cap.jsonl")
    te_cap_v22, st_cap = standardize_eval_split_v22(te_cap_raw, fix_te_m1_step1_role=False)
    assert len(te_cap_v22) == 85 and st_cap["gt_preserved"] == 85 and st_cap["n_trailing_term_stripped"] == 0
    g125 = [r for r in te_cap_v22 if "gaia_task_125" in r["id"]][0]
    assert g125["gt_local"] == 22 and g125["steps"][22]["content"] == "TERMINATE"

    # 3. WW-HC (58): identical reachable gold (57/58), 0 bing.com/search leaks remaining
    ww_hc_raw = _load("ww_hc.jsonl")
    ww_hc_v22, st_hc = standardize_eval_split_v22(ww_hc_raw, fix_te_m1_step1_role=False)
    raw_hc_reach = sum(1 for r in ww_hc_raw if r["gt_orig"] in r["orig_step_map"])
    assert len(ww_hc_v22) == 58 and st_hc["gt_preserved"] == raw_hc_reach
    assert all(not serp_leak_re.search(s["content"]) for r in ww_hc_v22 for s in r["steps"])

    # 4. TE-M1 (90): 90/90 gold preserved, 29/90 step[1] roles fixed, 0 SERP leaks remaining
    te_m1_raw = _load("te_m1.jsonl")
    te_m1_v22, st_m1 = standardize_eval_split_v22(te_m1_raw, fix_te_m1_step1_role=True)
    assert len(te_m1_v22) == 90 and st_m1["gt_preserved"] == 90 and st_m1["n_step1_fixed"] == 29
    assert all(not serp_leak_re.search(s["content"]) for r in te_m1_v22 for s in r["steps"])


def test_load_and_dedup_corpora_keeps_distinct_v31_k0_rollouts(tmp_path: Path) -> None:
    d1, d2 = tmp_path / "v31", tmp_path / "v3"
    d1.mkdir()
    d2.mkdir()
    r_v31 = {
        "id": "v31_mix/frames/t1/k0",
        "source": "frames",
        "task_id": "t1",
        "k": 0,
        "outcome_y": 1,
        "steps": [{"agent": "Orchestrator", "content": "New v3.1 rollout start"}, {"agent": "Orchestrator", "content": "New v3.1 answer"}],
    }
    r_v3 = {
        "id": "v3_core/frames/t1/k0",
        "source": "frames",
        "task_id": "t1",
        "k": 0,
        "outcome_y": 0,
        "steps": [{"agent": "Orchestrator", "content": "Older v3 rollout start"}, {"agent": "Orchestrator", "content": "Older v3 answer"}],
    }
    r_dup = dict(r_v31, id="v3_dup_copy/frames/t1/k0")
    (d1 / "train.jsonl").write_text(json.dumps(r_v31) + "\n", encoding="utf-8")
    (d2 / "train.jsonl").write_text(json.dumps(r_v3) + "\n" + json.dumps(r_dup) + "\n", encoding="utf-8")
    loaded = _load_and_dedup_corpora([d1, d2], "train.jsonl")
    assert len(loaded) == 2
    assert {r["id"] for r in loaded} == {"v31_mix/frames/t1/k0", "v3_core/frames/t1/k0"}


def test_attach_surviving_last_rate_tracks_stripped_ww_ag_terminal_collapse() -> None:
    from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.train_p1e import _attach_surviving_last_rate
    from src.utils.standardize_v2 import evaluate_predictions_v2

    raw_rows = [
        {
            "id": "ww_ag_mock_1",
            "gt_orig": 0,
            "raw_num_steps": 4,
            "orig_step_map": [0, 1, 2, 3],
            "recast_excluded": False,
            "steps": [
                {"index": 0, "agent": "ExpertA", "content": "Run script."},
                {"index": 1, "agent": "Computer_terminal", "content": "exitcode: 0"},
                {"index": 2, "agent": "ExpertA", "content": "Final answer: 42."},
                {"index": 3, "agent": "ExpertA", "content": "TERMINATE"},
            ],
        }
    ]
    merged, _ = standardize_ww_ag_eval_v22(raw_rows, merge_computer_terminal=True, strip_trailing_standalone_terminate=True)
    assert len(merged[0]["steps"]) == 2 and merged[0]["orig_step_map"] == [0, 2]
    # Model always collapses to the last surviving step (local idx 1 -> orig idx 2 < raw_num_steps - 1 = 3)
    z_map = {"ww_ag_mock_1": [4.0, -4.0]}
    z0_map = {"ww_ag_mock_1": 4.0}
    res = evaluate_predictions_v2(merged, z_map, z0_by_id=z0_map)
    assert res["readouts"]["logit_drop"]["health"]["pred_last_rate"] == 0.0
    _attach_surviving_last_rate(res, merged, z_map, z0_map)
    assert res["readouts"]["logit_drop"]["health"]["pred_last_surviving_rate"] == 1.0
    assert res["readouts"]["neg_logit"]["health"]["pred_last_surviving_rate"] == 1.0


def test_p1e_4k_wave1_plus_wave2_forms_exact_symmetric_2x4_grid() -> None:
    import yaml

    cfg1_p = REPO / "scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/config_4k.yaml"
    cfg2_p = REPO / "scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/config_4k_sym_topup.yaml"
    c1 = yaml.safe_load(cfg1_p.read_text(encoding="utf-8"))
    c2 = yaml.safe_load(cfg2_p.read_text(encoding="utf-8"))
    assert c1["setup"] == c2["setup"]
    p1 = {k: v for k, v in c1["params"].items() if k != "arms"}
    p2 = {k: v for k, v in c2["params"].items() if k != "arms"}
    assert p1 == p2

    arms1 = c1["params"]["arms"]
    arms2 = c2["params"]["arms"]
    assert set(arms1.keys()).isdisjoint(set(arms2.keys()))
    all_arms = {**arms1, **arms2}
    assert len(all_arms) == 8
    grid = {(a["system_key"], a["objective"]) for a in all_arms.values()}
    expected = {
        (sys_k, obj)
        for sys_k in ("captain", "m1")
        for obj in ("dual_notail_sm05", "dual_notail_sm10", "dual_notail_botk3", "dual_notail_botk3_sm10")
    }
    assert grid == expected
    assert all(a["dataset_kind"] == "hybrid_75_25" for a in all_arms.values())
