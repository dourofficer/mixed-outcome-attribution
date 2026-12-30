"""CHIEF 6-stage generator program (hierarchical causal graph attribution).

Inputs
    record             normalized TraceRecord
    rag_text           optional precomputed Stage-1 exemplar text
    retriever          optional retriever object with .retrieve_text(question, top_k=2)
    include_gt         whether to include ground-truth answer in all 6 stage prompts
    include_step_hint  whether to include explicit 0-based indexing sentence (default True)

Outputs
    {"predicted_agent", "predicted_step", "ranked_steps", "raw", "calls", "rag_in_prompt"}
"""
from __future__ import annotations

from typing import Any, Generator

from baselines.shared.common import strip_think

from .stages import (
    build_dag_graph,
    build_step1,
    build_step2,
    build_step3,
    build_step4,
    build_step5,
    build_step6,
    messages,
    parse_step1,
    parse_step2,
    parse_step3,
    parse_step4,
    parse_step5,
    parse_step6,
)

METHOD = "chief"
Program = Generator[list[list[dict[str, Any]]], list[str], dict[str, Any]]


def chief_program(
    record: dict[str, Any],
    *,
    rag_text: str | None = None,
    retriever: Any = None,
    rag_top_k: int = 2,
    include_gt: bool = True,
    include_step_hint: bool = True,
    **_: Any,
) -> Program:
    # Keep only {'role', 'content'} entries so CHIEF's str(history) never leaks raw 1-based ids.
    history = [{"role": e.get("role", "Agent"), "content": e.get("content", "")} for e in record["history"]]
    question = str(record.get("question", ""))
    ground_truth = str(record.get("ground_truth", ""))
    calls: list[dict[str, Any]] = []

    if rag_text is None and retriever is not None:
        rag_text = retriever.retrieve_text(question, top_k=rag_top_k)

    def ask(stage: int, prompt: str):
        raw = strip_think((yield [messages(prompt)])[0])
        calls.append({"stage": stage, "role": f"chief_stage_{stage}", "response": raw})
        return raw

    def done(agent: str | None, step: int | None, ranked: list[int], raw: str | None) -> dict[str, Any]:
        return {
            "predicted_agent": agent,
            "predicted_step": step,
            "ranked_steps": ranked,
            "raw": raw,
            "calls": calls,
            "rag_in_prompt": rag_text is not None,
        }

    try:
        raw1 = yield from ask(
            1, build_step1(history, question, ground_truth, rag_text, include_gt, include_step_hint)
        )
        subtasks = parse_step1(raw1)

        raw2 = yield from ask(
            2, build_step2(history, question, ground_truth, subtasks, include_gt, include_step_hint)
        )
        edges = parse_step2(raw2)

        raw3 = yield from ask(
            3, build_step3(history, question, ground_truth, subtasks, include_gt, include_step_hint)
        )
        subtasks_agents = parse_step3(raw3, subtasks)

        raw4 = yield from ask(
            4, build_step4(history, question, ground_truth, subtasks_agents, include_gt, include_step_hint)
        )
        agent_edges = parse_step4(raw4)

        dag = build_dag_graph(subtasks_agents, edges["subtasks_edges"], agent_edges)

        raw5 = yield from ask(
            5, build_step5(history, question, ground_truth, dag, include_gt, include_step_hint)
        )
        candidate_set = parse_step5(raw5)

        raw6 = yield from ask(
            6, build_step6(history, question, ground_truth, candidate_set, dag, include_gt, include_step_hint)
        )
        final = parse_step6(raw6)
    except Exception as exc:  # noqa: BLE001 — malformed LLM output, not backend failure
        return done(None, None, [], f"[chief-error] after stage {len(calls)}: {type(exc).__name__}: {exc}")

    primary_step = final["final"]["mistake_step"]
    ranked: list[int] = []
    if primary_step is not None:
        ranked.append(primary_step)
    cand_steps = sorted(
        candidate_set.get("candidate_error_steps") or [],
        key=lambda item: float(item.get("confidence") or 0.0),
        reverse=True,
    )
    for item in cand_steps:
        sid = item.get("step_id")
        if isinstance(sid, int) and sid not in ranked:
            ranked.append(sid)

    return done(final["final"]["mistake_agent"], primary_step, ranked, final["raw"])


METHODS = {"chief": chief_program}
