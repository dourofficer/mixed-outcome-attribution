"""RAFFLES generator program — iterative Judge + 3 parallel Evaluators + rule check.

Inputs
    record      normalized TraceRecord
    max_iters   refinement budget K (paper default: 2, running iterations 0..K)
    threshold   early-stop total confidence threshold out of 400 (paper default: 350)
    include_gt  whether to include ground-truth answer in prompts

Outputs
    {"predicted_agent", "predicted_step", "ranked_steps", "raw", "calls",
     "confidence", "n_iterations", "iterations"}
"""
from __future__ import annotations

from typing import Any, Generator

from baselines.shared.common import strip_think

from .prompts import (
    CRITERIA,
    build_evaluator_prompt,
    build_judge_prompt,
    messages,
    normalize_step,
    parse_evaluator,
    parse_judge,
    rule_check,
)

METHOD = "raffles"
MAX_ITERS = 2
THRESHOLD = 350

Program = Generator[list[list[dict[str, Any]]], list[str], dict[str, Any]]


def raffles_program(
    record: dict[str, Any],
    *,
    max_iters: int = MAX_ITERS,
    threshold: int = THRESHOLD,
    include_gt: bool = False,
    **_: Any,
) -> Program:
    history = record["history"]
    calls: list[dict[str, Any]] = []
    iterations: list[dict[str, Any]] = []
    feedback: list[dict[str, Any]] = []
    best: tuple[int, dict[str, Any], str] | None = None
    scored_candidates: list[tuple[int, int, int]] = []  # (total_conf, iteration_idx, step_int)

    for k in range(max_iters + 1):
        raw_judge = strip_think(
            (yield [messages(build_judge_prompt(record, feedback, include_gt=include_gt))])[0]
        )
        calls.append({"iteration": k, "role": "judge", "response": raw_judge})

        try:
            candidate = parse_judge(raw_judge)
        except ValueError as exc:
            iterations.append(
                {"iteration": k, "candidate": None, "total_confidence": None, "error": str(exc)}
            )
            feedback.append(
                {
                    "iteration": k,
                    "answer": raw_judge,
                    "evals": [
                        {
                            "criterion": 0,
                            "confidence": 0,
                            "reason": "This answer was not in the required json format. "
                            "Answer strictly in the Task Output format.",
                        }
                    ],
                }
            )
            continue

        eval_raws = yield [
            messages(build_evaluator_prompt(p, record, candidate, include_gt=include_gt))
            for p in sorted(CRITERIA)
        ]
        evals = []
        for p, raw in zip(sorted(CRITERIA), eval_raws):
            raw = strip_think(raw)
            calls.append({"iteration": k, "role": "evaluator", "criterion": p, "response": raw})
            reason, confidence = parse_evaluator(raw)
            evals.append({"criterion": p, "reason": reason, "confidence": confidence})
        reason, confidence = rule_check(history, candidate)
        evals.append({"criterion": 4, "reason": reason, "confidence": confidence})

        total = sum(e["confidence"] for e in evals)
        iterations.append(
            {"iteration": k, "candidate": candidate, "confidences": evals, "total_confidence": total}
        )
        step_num = normalize_step(candidate["step_number"])
        if step_num is not None:
            scored_candidates.append((total, k, step_num))

        if best is None or total >= best[0]:
            best = (total, candidate, raw_judge)
        if total > threshold:
            break
        feedback.append({"iteration": k, "answer": raw_judge, "evals": evals})

    if best is None:
        return {
            "predicted_agent": None,
            "predicted_step": None,
            "ranked_steps": [],
            "raw": None,
            "calls": calls,
            "confidence": None,
            "n_iterations": len(iterations),
            "iterations": iterations,
        }

    total, candidate, raw_judge = best
    primary_step = normalize_step(candidate["step_number"])
    ranked: list[int] = []
    if primary_step is not None:
        ranked.append(primary_step)
    for _score, _iter, s_idx in sorted(scored_candidates, key=lambda t: (t[0], t[1]), reverse=True):
        if s_idx not in ranked:
            ranked.append(s_idx)

    return {
        "predicted_agent": candidate["agent_name"],
        "predicted_step": primary_step,
        "ranked_steps": ranked,
        "raw": raw_judge,
        "calls": calls,
        "confidence": total,
        "n_iterations": len(iterations),
        "iterations": iterations,
    }


METHODS = {"raffles": raffles_program}
