"""Unit tests for canonical src/utils/magentic_align.py and Exp 14 cur10_consolidated invariants."""

from __future__ import annotations

import json
import random

from src.experiments.c009_agentic_mil_v2.consolidated_recipe_v1.build_cur10 import (
    compute_manifest,
    is_stale_fanoutqa_2026,
    select_cur10_records,
)
from src.utils.agentic_mil_engine import _set_adaptive_grad_ckpt
from src.utils.agentic_v2 import split_action_and_tool_output
from src.utils.magentic_align import (
    canonical_m1_role,
    normalize_mpbench_text,
    normalize_te_toolcalls,
    normalize_wwhc_ws_l3,
    score_mpbench_rigorous,
    score_readouts_orig,
    transform_split_m1_v04,
    unwrap_te_instruction_json,
)


def _make_rec(
    rid: str,
    tid: str,
    src: str,
    y: int,
    n_steps: int,
    *,
    is_timeout: bool = False,
    has_fs: bool = False,
) -> dict:
    steps = [
        {"index": i, "agent": "FileSurfer" if (has_fs and i == 1) else "WebSurfer", "content": f"step {i} text"}
        for i in range(n_steps)
    ]
    return {
        "id": rid,
        "task_id": tid,
        "source": src,
        "prompt": f"Question about {tid} in {src}",
        "steps": steps,
        "scoreable_mask": [True] * n_steps,
        "outcome_y": y,
        "is_timeout": is_timeout,
        "has_filesurfer": has_fs,
        "has_websurfer": True,
        "has_coder": False,
        "last_step_chars": 120,
        "n_steps": n_steps,
    }


def test_cur10_strict_source_timeout_and_nonmix_cap() -> None:
    rng = random.Random(7)
    pool = []
    # Mixed tasks across 3 sources
    for i in range(18):
        src = ("dsqa", "frames", "webwalkerqa")[i % 3]
        tid = f"mix_{i}"
        ln = rng.randint(14, 34)
        pool.append(_make_rec(f"{tid}_p", tid, src, 1, ln, is_timeout=(i % 6 == 0)))
        pool.append(_make_rec(f"{tid}_f", tid, src, 0, ln + 2, is_timeout=(i % 6 == 0)))
    # Skewed non-mixed tasks with up to 6 duplicates per task
    for i in range(20):
        src = ("dsqa", "frames", "webwalkerqa")[i % 3]
        for k in range(5):
            pool.append(_make_rec(f"nf_{i}_{k}", f"nf_{i}", src, 0, rng.randint(12, 40), is_timeout=(k == 0)))
    for i in range(12):
        src = ("dsqa", "frames", "webwalkerqa")[i % 3]
        for k in range(4):
            pool.append(_make_rec(f"np_{i}_{k}", f"np_{i}", src, 1, rng.randint(12, 40), is_timeout=(k == 0)))

    cur10 = select_cur10_records(pool, seed=42, max_per_nonmixed_task=2)
    m = compute_manifest(cur10, drops={})
    assert m["n_pass"] == m["n_fail"] and m["n_pass"] > 0
    assert abs(m["source_only_auroc"] - 0.5) < 1e-9
    assert abs(m["timeout_only_auroc"] - 0.5) < 1e-9
    assert m["non_mixed_max_per_task_observed"] <= 2
    for src, (nf, np_) in m["per_source_fail_pass"].items():
        assert nf == np_, f"Source {src} imbalanced: {nf} vs {np_}"


def test_stale_fanoutqa_detector() -> None:
    assert is_stale_fanoutqa_2026("fanoutqa", "As of 2026 the current governor is X.")
    assert not is_stale_fanoutqa_2026("dsqa", "As of 2026 the current governor is X.")
    assert not is_stale_fanoutqa_2026("fanoutqa", "As of 2024 the answer is Y.")


def test_magentic_align_wwhc_l3_and_action_split() -> None:
    raw_ws = "I typed 'python docs' into '0 characters out of 512'. Here is a screenshot of Example Page\nbody text"
    norm = normalize_wwhc_ws_l3("WebSurfer", raw_ws)
    assert "into the browser search bar." in norm
    assert "\n\nThe web browser is open to the page " in norm
    sp = split_action_and_tool_output("WebSurfer", norm)
    assert sp.has_tool_output and sp.tool_output_kind == "browser_viewport"

    row = {
        "id": "ww_1",
        "prompt": "Find X",
        "steps": [
            {"index": 0, "agent": "Orchestrator (thought)", "content": "Initial plan: search X"},
            {"index": 1, "agent": "Orchestrator (-> WebSurfer)", "content": "Next speaker WebSurfer"},
            {"index": 2, "agent": "WebSurfer", "content": raw_ws},
            {"index": 3, "agent": "Assistant", "content": "print(1)"},
            {"index": 4, "agent": "Orchestrator (termination condition)", "content": "TERMINATE"},
        ],
        "scoreable_mask": [True, True, True, True, True],
        "target_steps": [2],
    }
    aligned, omaps = transform_split_m1_v04("who_and_when_hc", [row], level="L4_m1_v04")
    assert omaps[0] == [0, 2, 3]
    assert aligned[0]["steps"][0]["agent"] == "Orchestrator"
    assert aligned[0]["steps"][2]["agent"] == "Coder"
    assert aligned[0]["target_steps"] == [1]

    # Exact index mapping back to raw target_steps=[2]
    scored = [{"step_logits": [1.0, -3.0, 0.5], "scoreable_mask": [True, True, True]}]
    metrics = score_readouts_orig([row], scored, omaps, target_key="target_steps")
    assert metrics["neg_logit"]["top1"] == 1.0


def test_magentic_align_te_and_mpbench_preserve_all_steps() -> None:
    tc_json = json.dumps([{"function": {"name": "web_search", "arguments": json.dumps({"query": "gaia test", "reasoning": "find fact"})}}])
    te_tool = f"ToolCalls: {tc_json}\nToolLogs: {tc_json}"
    rendered = normalize_te_toolcalls(te_tool)
    assert "I typed 'gaia test' into the browser search bar. (find fact)" == rendered

    ledger_json = json.dumps({"instruction_or_question": {"answer": "Search for the 2022 paper.", "reason": "need citation"}})
    unwrapped, ok = unwrap_te_instruction_json(ledger_json)
    assert ok and unwrapped == "Search for the 2022 paper."

    te_row = {
        "id": "te_1",
        "prompt": "Task",
        "steps": [
            {"index": 0, "agent": "WebSurfer", "content": ledger_json},
            {"index": 1, "agent": "WebSurfer", "content": te_tool},
        ],
        "scoreable_mask": [True, True],
        "target_steps": [0],
    }
    te_al, te_om = transform_split_m1_v04("traceelephant_m1_gaia", [te_row], level="L4_m1_v04", fix_te_role=True)
    assert te_om[0] == [0, 1]
    assert te_al[0]["steps"][0]["agent"] == "Orchestrator"
    assert te_al[0]["steps"][0]["content"] == "Search for the 2022 paper."
    assert te_al[0]["steps"][1]["agent"] == "WebSurfer"
    assert te_al[0]["steps"][1]["content"] == rendered

    mp_txt = "FINAL ANSWER: 42\nSCENARIO.PY COMPLETE !#!#\nRUN.SH COMPLETE !#!#"
    mp_clean = normalize_mpbench_text("Orchestrator", mp_txt)
    assert mp_clean == "## ANSWER 42"
    assert canonical_m1_role("Assistant") == "Coder"


def test_mpbench_rigorous_metrics_and_adaptive_gc() -> None:
    raw = [
        {
            "id": "mp_1",
            "steps": [{"index": i, "agent": "WebSurfer", "content": f"s{i}"} for i in range(5)],
            "scoreable_mask": [True] * 5,
            "target_steps_maj2": [1, 4],
            "per_annotator_steps": [[1, 4], [1, 2, 4]],
        }
    ]
    # Rank step 1 worst (-5.0), step 4 second (-2.0), clean steps positive
    scored = [{"step_logits": [2.0, -5.0, 1.5, 1.0, -2.0], "scoreable_mask": [True] * 5}]
    m = score_mpbench_rigorous(raw, scored, [[0, 1, 2, 3, 4]])["neg_logit"]
    assert m["maj2_top1"] == 1.0
    assert m["pred_last_rate"] == 0.0
    assert m["step_auroc"] == 1.0
    assert m["interior_step_auroc"] == 1.0
    assert m["interior_top1"] == 1.0
    assert m["first_error_t1"] == 1.0
    assert m["r_precision"] == 1.0

    class _DummyLayer:
        gradient_checkpointing: bool = True

    layers = [_DummyLayer() for _ in range(32)]
    _set_adaptive_grad_ckpt(layers, 4000, enabled=True)
    assert sum(l.gradient_checkpointing for l in layers) == 0
    _set_adaptive_grad_ckpt(layers, 6000, enabled=True)
    assert sum(l.gradient_checkpointing for l in layers) == 16
    _set_adaptive_grad_ckpt(layers, 7500, enabled=True)
    assert sum(l.gradient_checkpointing for l in layers) == 21
    _set_adaptive_grad_ckpt(layers, 9000, enabled=True)
    assert sum(l.gradient_checkpointing for l in layers) == 32
    _set_adaptive_grad_ckpt(layers, 4000, enabled=False)
    assert sum(l.gradient_checkpointing for l in layers) == 32
