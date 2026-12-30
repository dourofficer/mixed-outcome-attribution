"""ErrorProbe generator programs (default truncated Analyzer+Verifier, plus optional backward tracing).

Inputs
    record      normalized TraceRecord
    include_gt  whether to append ground-truth answer to task statement

Outputs
    {"predicted_agent", "predicted_step", "ranked_steps", "raw", "calls", ...}
"""
from __future__ import annotations

from typing import Any, Generator

from baselines.shared.common import strip_think

from .backward import TraceIndex, backward_trace
from .prompts import (
    build_analyzer_prompt,
    build_verifier_prompt,
    coerce_step,
    messages,
    parse_analysis,
    parse_verification,
    task_text,
)

METHOD = "errorprobe"
METHOD_BT = "errorprobe_bt"
WINDOW = 15

Program = Generator[list[list[dict[str, Any]]], list[str], dict[str, Any]]


def strip_names(record: dict[str, Any]) -> dict[str, Any]:
    """Ensure turns use the repo-standard `role` field cleanly."""
    return {
        **record,
        "history": [{k: v for k, v in t.items() if k != "name"} for t in record["history"]],
    }


def _combined_confidence(analysis: dict[str, Any], evidence: dict[str, Any]) -> float | None:
    try:
        return float(analysis["confidence"]) * float(
            evidence["probe_details"].get("verification_confidence", 0.5)
        )
    except (TypeError, ValueError, KeyError):
        return None


def _verify(record: dict[str, Any], analysis: dict[str, Any], calls: list[dict[str, Any]]):
    raw = strip_think((yield [messages(build_verifier_prompt(record, analysis))])[0])
    calls.append({"role": "verifier", "response": raw})
    return parse_verification(raw)


def errorprobe_program(
    record: dict[str, Any],
    *,
    include_gt: bool = False,
    **_: Any,
) -> Program:
    """Default ErrorProbe: Analyzer over last 15 turns + Verifier round."""
    record = strip_names(record)
    calls: list[dict[str, Any]] = []

    raw_analysis = strip_think(
        (yield [messages(build_analyzer_prompt(record, include_gt=include_gt))])[0]
    )
    calls.append({"role": "analyzer", "response": raw_analysis})
    analysis = parse_analysis(raw_analysis)

    evidence = yield from _verify(record, analysis, calls)

    start, end = analysis["error_step"]
    offset = max(0, len(record["history"]) - WINDOW)
    abs_start = start + offset
    abs_end = end + offset
    lo, hi = min(abs_start, abs_end), max(abs_start, abs_end)
    ranked = [abs_start]
    for s in range(lo, min(hi + 1, lo + 10)):
        if s not in ranked:
            ranked.append(s)

    return {
        "predicted_agent": str(analysis["tool_used"]),
        "predicted_step": abs_start,
        "ranked_steps": ranked,
        "raw": raw_analysis,
        "calls": calls,
        "error_family": analysis["error_family"],
        "error_reason": analysis["error_reason"],
        "predicted_span_raw": [start, end],
        "predicted_span": [abs_start, abs_end],
        "analysis_confidence": analysis["confidence"],
        "evidence": evidence,
        "hypothesis_confidence": _combined_confidence(analysis, evidence),
    }


def errorprobe_bt_program(
    record: dict[str, Any],
    *,
    include_gt: bool = False,
    **_: Any,
) -> Program:
    """Optional backward-tracing ErrorProbe mode + Verifier round."""
    record = strip_names(record)
    calls: list[dict[str, Any]] = []

    trace_index = TraceIndex(record)
    question = task_text(record, include_gt)

    walk = backward_trace(trace_index, question)
    try:
        meta, prompts = next(walk)
        while True:
            raws = yield prompts
            stripped = [strip_think(r) for r in raws]
            for s in stripped:
                calls.append({**meta, "response": s})
            meta, prompts = walk.send(stripped)
    except StopIteration as done:
        prediction = done.value

    try:
        step: int | None = coerce_step(prediction.get("mistake_step", 0))
    except ValueError:
        step = None

    analysis = {
        "error_step": (step or 0, step or 0),
        "error_family": prediction.get("mistake_type", "unknown"),
        "error_reason": prediction.get("mistake_reason", "No reason provided"),
        "confidence": prediction.get("confidence", 0.5),
        "tool_used": prediction.get("mistake_agent", "unknown"),
    }

    evidence = yield from _verify(record, analysis, calls)

    raw_synthesis = next((c["response"] for c in reversed(calls) if c["role"] == "synthesize"), None)
    ranked: list[int] = []
    if step is not None:
        ranked.append(step)
    for hs in prediction.get("hypothesis_steps") or []:
        if hs not in ranked:
            ranked.append(int(hs))

    return {
        "predicted_agent": str(analysis["tool_used"]),
        "predicted_step": step,
        "ranked_steps": ranked,
        "raw": raw_synthesis,
        "calls": calls,
        "error_family": analysis["error_family"],
        "error_reason": analysis["error_reason"],
        "analysis_confidence": analysis["confidence"],
        "evidence": evidence,
        "hypothesis_confidence": _combined_confidence(analysis, evidence),
        "bt_method": prediction.get("method"),
        "turns_examined": prediction.get("turns_examined"),
        "total_turns": prediction.get("total_turns"),
        "memory_summary": prediction.get("memory_summary"),
    }


METHODS = {METHOD: errorprobe_program, METHOD_BT: errorprobe_bt_program}
