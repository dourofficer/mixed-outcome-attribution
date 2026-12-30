"""SDBL (Sun et al., AAAI 2026) two-stage generator programs (EASD default and SSD option).

Inputs
    record         normalized TraceRecord
    strategy       'easd' (Expertise-Assisted Scope Delineation, default) or
                   'ssd' (Stepwise Scope Delineation)
    scope_size     maximum candidate scope size N (default 5)
    chunk_steps    max steps per EASD Stage-1 prompt chunk before sliding-window merge (default 40)
    chunk_overlap  overlap between adjacent EASD chunks (default 4)
    include_gt     whether to include ground-truth answer in Stage-1 and Stage-2 prompts

Outputs
    {"predicted_agent", "predicted_step", "ranked_steps", "raw", "calls",
     "strategy", "scope_size", "scope_steps", "scope_candidates", "in_scope", "stage2_fallback"}
"""
from __future__ import annotations

from typing import Any, Generator

from baselines.shared.common import strip_think

from .prompts import (
    build_easd_prompt,
    build_localization_prompt,
    build_ssd_step_prompt,
    messages,
    parse_easd_scope,
    parse_localization,
    parse_ssd_step,
)

METHOD = "sdbl"
METHOD_SSD = "sdbl_ssd"
DEFAULT_SCOPE_SIZE = 5
DEFAULT_CHUNK_STEPS = 40
DEFAULT_CHUNK_OVERLAP = 4

Program = Generator[list[list[dict[str, Any]]], list[str], dict[str, Any]]


def _agent_of(entry: dict[str, Any]) -> str:
    return str(entry.get("role") or "Unknown Agent")


def _build_chunks(n_steps: int, chunk_steps: int, chunk_overlap: int) -> list[list[int]]:
    if n_steps <= chunk_steps or chunk_steps <= 0:
        return [list(range(n_steps))]
    stride = max(1, chunk_steps - max(0, min(chunk_overlap, chunk_steps - 1)))
    chunks: list[list[int]] = []
    start = 0
    while start < n_steps:
        end = min(n_steps, start + chunk_steps)
        chunks.append(list(range(start, end)))
        if end >= n_steps:
            break
        start += stride
    return chunks


def _fallback_scope(history: list[dict[str, Any]], scope_size: int) -> list[dict[str, Any]]:
    """Deterministic fallback scope if Stage 1 yields zero parseable candidates."""
    n = len(history)
    if n == 0:
        return []
    start = max(0, n - scope_size)
    return [
        {
            "step_number": idx,
            "agent_name": _agent_of(history[idx]),
            "paradigm": "fallback",
            "suspicion_score": 0.1,
            "reason": "Fallback tail step because Stage 1 returned no explicit candidates.",
        }
        for idx in range(start, n)
    ]


def sdbl_program(
    record: dict[str, Any],
    *,
    strategy: str = "easd",
    scope_size: int = DEFAULT_SCOPE_SIZE,
    chunk_steps: int = DEFAULT_CHUNK_STEPS,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    include_gt: bool = False,
    **_: Any,
) -> Program:
    """Two-stage SDBL attribution: Stage 1 Scope Delineation -> Stage 2 Within-Scope Localization."""
    history = record["history"]
    n_steps = len(history)
    calls: list[dict[str, Any]] = []

    if n_steps == 0:
        return {
            "predicted_agent": None,
            "predicted_step": None,
            "ranked_steps": [],
            "raw": None,
            "calls": calls,
            "strategy": strategy,
            "scope_size": scope_size,
            "scope_steps": [],
            "scope_candidates": [],
            "in_scope": False,
            "stage2_fallback": False,
        }

    eff_scope_size = max(1, min(int(scope_size), n_steps))
    scope_candidates: list[dict[str, Any]] = []

    # ── Stage 1: Scope Delineation ───────────────────────────────────────────
    if strategy == "easd":
        chunks = _build_chunks(n_steps, chunk_steps, chunk_overlap)
        prompts = [
            messages(build_easd_prompt(record, chunk, scope_size=eff_scope_size, include_gt=include_gt))
            for chunk in chunks
        ]
        raws = yield prompts
        merged_by_step: dict[int, dict[str, Any]] = {}
        for chunk_idx, (chunk, raw) in enumerate(zip(chunks, raws)):
            cleaned = strip_think(raw)
            calls.append(
                {
                    "stage": 1,
                    "role": "sdbl_easd",
                    "chunk": chunk_idx,
                    "step_range": [chunk[0], chunk[-1]],
                    "response": cleaned,
                }
            )
            cands = parse_easd_scope(cleaned, chunk, history, scope_size=eff_scope_size)
            for cand in cands:
                s_num = int(cand["step_number"])
                prev = merged_by_step.get(s_num)
                if prev is None or float(cand["suspicion_score"]) > float(prev["suspicion_score"]):
                    merged_by_step[s_num] = cand
        scope_candidates = sorted(
            merged_by_step.values(),
            key=lambda c: (-float(c["suspicion_score"]), int(c["step_number"])),
        )[:eff_scope_size]

    elif strategy == "ssd":
        acc = ""
        for idx, entry in enumerate(history):
            ag = _agent_of(entry)
            acc += f"Step {idx} - {ag}: {entry.get('content', '')}\n"
            prompt = build_ssd_step_prompt(record, acc, idx, ag, include_gt=include_gt)
            raw = strip_think((yield [messages(prompt)])[0])
            calls.append({"stage": 1, "role": "sdbl_ssd", "step": idx, "agent": ag, "response": raw})
            in_scope, paradigm, score, reason = parse_ssd_step(raw)
            if in_scope:
                scope_candidates.append(
                    {
                        "step_number": idx,
                        "agent_name": ag,
                        "paradigm": paradigm,
                        "suspicion_score": score,
                        "reason": reason,
                    }
                )
                if len(scope_candidates) >= eff_scope_size:
                    break
        scope_candidates.sort(key=lambda c: (-float(c["suspicion_score"]), int(c["step_number"])))
    else:
        raise ValueError(f"Unknown SDBL strategy {strategy!r} (expected 'easd' or 'ssd')")

    if not scope_candidates:
        scope_candidates = _fallback_scope(history, eff_scope_size)

    scope_steps = [int(c["step_number"]) for c in scope_candidates]

    # ── Stage 2: Within-Scope Localization ───────────────────────────────────
    loc_prompt = build_localization_prompt(record, scope_candidates, include_gt=include_gt)
    raw_loc = strip_think((yield [messages(loc_prompt)])[0])
    calls.append({"stage": 2, "role": "sdbl_localize", "scope_steps": scope_steps, "response": raw_loc})

    pred_agent, pred_step, pred_reason = parse_localization(raw_loc)
    stage2_fallback = False
    if pred_step is None or not (0 <= pred_step < n_steps):
        # Graceful fallback to highest-suspicion Stage-1 candidate if Stage 2 failed to parse.
        top = scope_candidates[0]
        pred_step = int(top["step_number"])
        pred_agent = pred_agent or str(top["agent_name"])
        stage2_fallback = True
    elif not pred_agent:
        pred_agent = _agent_of(history[pred_step])

    in_scope = pred_step in set(scope_steps)
    ranked_steps: list[int] = [pred_step]
    for s_idx in scope_steps:
        if s_idx not in ranked_steps:
            ranked_steps.append(s_idx)

    return {
        "predicted_agent": pred_agent,
        "predicted_step": pred_step,
        "ranked_steps": ranked_steps,
        "raw": raw_loc,
        "calls": calls,
        "strategy": strategy,
        "scope_size": eff_scope_size,
        "scope_steps": scope_steps,
        "scope_candidates": scope_candidates,
        "in_scope": in_scope,
        "stage2_fallback": stage2_fallback,
        "reason": pred_reason,
    }


def sdbl_ssd_program(record: dict[str, Any], **kwargs: Any) -> Program:
    """Convenience alias running SDBL with Stepwise Scope Delineation (SSD)."""
    kwargs = dict(kwargs)
    kwargs["strategy"] = "ssd"
    return sdbl_program(record, **kwargs)


METHODS = {
    METHOD: sdbl_program,
    METHOD_SSD: sdbl_ssd_program,
}
