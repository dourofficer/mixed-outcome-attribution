"""Unit tests for unified vs raw_output_only dataset loading and orig_step_map preservation."""
from __future__ import annotations

import json
from pathlib import Path

from baselines.shared.datasets import load_split


def _make_synthetic_dataset(root: Path) -> Path:
    # 1. WW-HC with filler step + harness footer + groundtruth key
    hc_dir = root / "Who&When" / "Hand-Crafted"
    hc_dir.mkdir(parents=True)
    (hc_dir / "1.json").write_text(
        json.dumps(
            {
                "question": "Find nearest dojo.",
                "groundtruth": "Renzo Gracie",
                "question_ID": "hc-1",
                "mistake_agent": "WebSurfer",
                "mistake_step": "3",
                "history": [
                    {"role": "human", "content": "Find nearest dojo."},
                    {"role": "Orchestrator (thought)", "content": "Initial plan: search web."},
                    {"role": "Orchestrator (thought)", "content": "Next speaker WebSurfer"},
                    {
                        "role": "WebSurfer",
                        "content": "I typed 'dojo' into '0 characters out of 2000'. Here is a screenshot of Bing.\nSCENARIO.PY COMPLETE !#!#",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 2. WW-AG with 14.json (ReCast-excluded) and 1.json (kept), agent name in `name`
    ag_dir = root / "Who&When" / "Algorithm-Generated"
    ag_dir.mkdir(parents=True)
    for stem, ms in [("1", "1"), ("14", "1"), ("59", "0")]:
        (ag_dir / f"{stem}.json").write_text(
            json.dumps(
                {
                    "question": f"Solve AG problem {stem}",
                    "ground_truth": "42",
                    "question_ID": f"ag-{stem}",
                    "mistake_agent": "Coder_Expert",
                    "mistake_step": ms,
                    "history": [
                        {"role": "assistant", "name": "Planner_Expert", "content": "Plan step.\nTERMINATE"},
                        {"role": "user", "name": "Coder_Expert", "content": "print(1/0)"},
                    ],
                }
            ),
            encoding="utf-8",
        )

    # 3. TE-M1 with 1 valid trace (tool_call + viewport/image obs diff in step 2) + 1 invalid "none" trace
    m1_gaia = root / "TraceElephant" / "magentic-runs-gaia" / "gaia_task_1"
    m1_gaia.mkdir(parents=True)
    (m1_gaia / "trace_metadata.json").write_text(
        json.dumps(
            {
                "task_id": "m1-g1",
                "task_instruction": "Find standard deviation on ScienceDirect.",
                "mistake_agent": "WebSurfer",
                "mistake_step": "1",
                "ground_truth": "0.269",
            }
        ),
        encoding="utf-8",
    )
    (m1_gaia / "step_records.json").write_text(
        json.dumps(
            [
                {
                    "step_id": 1,
                    "agent_name": "WebSurfer",
                    "input": {"messages": [{"role": "MagenticOneOrchestrator", "content": "Search ScienceDirect."}]},
                    "output": {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "c1",
                                            "type": "function",
                                            "function": {
                                                "name": "web_search",
                                                "arguments": '{"query": "ScienceDirect 2022", "reasoning": "Find data"}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                    "tool_logs": [{"name": "web_search"}],
                },
                {
                    "step_id": 2,
                    "agent_name": "MagenticOneOrchestrator",
                    "input": {
                        "messages": [
                            {"role": "MagenticOneOrchestrator", "content": "Search ScienceDirect."},
                            {
                                "role": "WebSurfer",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "The web browser is open to ScienceDirect.\nCAPTCHA blocked.\n\nConsider the following screenshot of the page. huge bbox dump",
                                    },
                                    {"type": "image", "image_file": "images/step_2_image_1.png"},
                                ],
                            },
                        ]
                    },
                    "output": {"choices": [{"message": {"role": "assistant", "content": "Aborting due to CAPTCHA."}}]},
                    "tool_logs": None,
                },
            ]
        ),
        encoding="utf-8",
    )

    m1_ab_valid = root / "TraceElephant" / "magentic-runs-assistant-bench" / "ab_task_1"
    m1_ab_valid.mkdir(parents=True)
    (m1_ab_valid / "trace_metadata.json").write_text(
        json.dumps(
            {
                "task_id": "m1-ab1",
                "task_instruction": "Find flight price.",
                "mistake_agent": "Orchestrator",
                "mistake_step": "Step 1",
                "ground_truth": "$100",
            }
        ),
        encoding="utf-8",
    )
    (m1_ab_valid / "step_records.json").write_text(
        json.dumps(
            [
                {
                    "step_id": 1,
                    "agent_name": "Orchestrator",
                    "input": {"messages": []},
                    "output": {"choices": [{"message": {"role": "assistant", "content": "Guessed $200."}}]},
                }
            ]
        ),
        encoding="utf-8",
    )

    m1_ab_none = root / "TraceElephant" / "magentic-runs-assistant-bench" / "assistant_bench_task_26_gpt_4o_r6uatbdru2pa"
    m1_ab_none.mkdir(parents=True)
    (m1_ab_none / "trace_metadata.json").write_text(
        json.dumps(
            {
                "task_id": "m1-ab26",
                "task_instruction": "Invalid none trace.",
                "mistake_agent": "none",
                "mistake_step": "none",
                "ground_truth": "N/A",
            }
        ),
        encoding="utf-8",
    )
    (m1_ab_none / "step_records.json").write_text(
        json.dumps(
            [{"step_id": 1, "agent_name": "Orchestrator", "input": {"messages": []}, "output": {"choices": [{"message": {"content": "hi"}}]}}]
        ),
        encoding="utf-8",
    )

    # 4. TE-Cap with Computer_terminal stdout diff in step 2
    cap_g = root / "TraceElephant" / "captain-runs-gaia" / "cap_gaia_1"
    cap_g.mkdir(parents=True)
    (cap_g / "trace_metadata.json").write_text(
        json.dumps(
            {
                "task_id": "cap-g1",
                "task_instruction": "Parse arXiv paper.",
                "mistake_agent": "WebServing_Expert",
                "mistake_step": "1",
                "ground_truth": "egalitarian",
            }
        ),
        encoding="utf-8",
    )
    (cap_g / "step_records.json").write_text(
        json.dumps(
            [
                {
                    "step_id": 1,
                    "agent_name": "WebServing_Expert",
                    "input": {"messages": []},
                    "output": {"choices": [{"message": {"content": "```python\nprint('hello')\n```"}}]},
                },
                {
                    "step_id": 2,
                    "agent_name": "Orchestrator",
                    "input": {
                        "messages": [
                            {"role": "user", "name": "Computer_terminal", "content": "exitcode: 1\nSyntaxError: invalid syntax"},
                            {"role": "user", "content": "Select next speaker."},
                        ]
                    },
                    "output": {"choices": [{"message": {"content": "WebServing_Expert"}}]},
                },
            ]
        ),
        encoding="utf-8",
    )

    cap_ab = root / "TraceElephant" / "captain-runs-assistantbench" / "cap_ab_1"
    cap_ab.mkdir(parents=True)
    (cap_ab / "trace_metadata.json").write_text(
        json.dumps(
            {
                "task_id": "cap-ab1",
                "task_instruction": "Check store hours.",
                "mistake_agent": "Orchestrator",
                "mistake_step": "1",
                "ground_truth": "9am",
            }
        ),
        encoding="utf-8",
    )
    (cap_ab / "step_records.json").write_text(
        json.dumps(
            [
                {
                    "step_id": 1,
                    "agent_name": "Orchestrator",
                    "input": {"messages": []},
                    "output": {"choices": [{"message": {"content": "Answered 10am."}}]},
                }
            ]
        ),
        encoding="utf-8",
    )
    return root


def test_ww_hc_unified_strips_filler_and_preserves_orig_map(tmp_path: Path) -> None:
    root = _make_synthetic_dataset(tmp_path)
    uni = load_split("ww_hc", root, trace_format="unified")
    raw = load_split("ww_hc", root, trace_format="raw_output_only")

    assert len(uni) == 1 and len(raw) == 1
    assert uni[0]["ground_truth"] == "Renzo Gracie"
    # Unified dropped step 2 ("Next speaker WebSurfer"), so local idx 2 maps to orig idx 3!
    assert uni[0]["orig_step_map"] == [0, 1, 3]
    assert raw[0]["orig_step_map"] == [0, 1, 2, 3]
    assert uni[0]["history"][1]["role"] == "Orchestrator"
    assert "SCENARIO.PY COMPLETE" not in uni[0]["history"][2]["content"]
    assert "SCENARIO.PY COMPLETE" in raw[0]["history"][3]["content"]


def test_ww_ag_agent_name_and_recast_flags(tmp_path: Path) -> None:
    root = _make_synthetic_dataset(tmp_path)
    recs = load_split("ww_ag", root, trace_format="unified")
    by_id = {r["id"]: r for r in recs}
    assert set(by_id.keys()) == {"1", "14", "59"}
    assert by_id["1"]["recast_excluded"] is False
    assert by_id["14"]["recast_excluded"] is True
    assert by_id["59"]["recast_excluded"] is True
    assert by_id["1"]["history"][0]["role"] == "Planner_Expert"
    assert by_id["1"]["history"][1]["role"] == "Coder_Expert"
    assert "TERMINATE" not in by_id["1"]["history"][0]["content"]


def test_te_m1_obs_diff_ocr_and_skip_none(tmp_path: Path) -> None:
    root = _make_synthetic_dataset(tmp_path)
    ocr_file = tmp_path / "ocr.json"
    ocr_file.write_text(json.dumps({"images/step_2_image_1.png": "Are you a robot? CAPTCHA"}), encoding="utf-8")

    uni_no_ocr = load_split("te_m1", root, trace_format="unified")
    uni_ocr = load_split("te_m1", root, trace_format="unified", ocr_cache_path=ocr_file)
    raw = load_split("te_m1", root, trace_format="raw_output_only")

    # Skips assistant_bench_task_26 ("none"), keeping 2 valid traces (1 gaia + 1 ab).
    assert len(uni_no_ocr) == 2
    assert len(raw) == 2
    gaia_uni = next(r for r in uni_no_ocr if "gaia_task_1" in r["id"])
    gaia_ocr = next(r for r in uni_ocr if "gaia_task_1" in r["id"])
    gaia_raw = next(r for r in raw if "gaia_task_1" in r["id"])

    # Step 0 in unified includes rendered ToolCall prose + viewport diff + screenshot placeholder, without bbox dump.
    s0_uni = gaia_uni["history"][0]["content"]
    assert "ScienceDirect 2022" in s0_uni
    assert "CAPTCHA blocked." in s0_uni
    assert "huge bbox dump" not in s0_uni
    assert "[Screenshot: images/step_2_image_1.png]" in s0_uni
    assert "[Screenshot OCR (images/step_2_image_1.png)]:\nAre you a robot? CAPTCHA" in gaia_ocr["history"][0]["content"]

    # Raw output only has ToolCalls/ToolLogs and NO step[t+1] viewport observation.
    assert "CAPTCHA blocked." not in gaia_raw["history"][0]["content"]
    assert "ToolCalls:" in gaia_raw["history"][0]["content"]
    assert gaia_uni["history"][1]["role"] == "Orchestrator"


def test_te_cap_terminal_diff_vs_raw(tmp_path: Path) -> None:
    root = _make_synthetic_dataset(tmp_path)
    uni = load_split("te_cap", root, trace_format="unified")
    raw = load_split("te_cap", root, trace_format="raw_output_only")

    assert len(uni) == 2
    cap_uni = next(r for r in uni if "cap_gaia_1" in r["id"])
    cap_raw = next(r for r in raw if "cap_gaia_1" in r["id"])

    assert "SyntaxError: invalid syntax" in cap_uni["history"][0]["content"]
    assert "[Computer_terminal Observation]:" in cap_uni["history"][0]["content"]
    assert "SyntaxError: invalid syntax" not in cap_raw["history"][0]["content"]
