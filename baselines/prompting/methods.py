"""Who&When prompting attribution methods (All-at-Once, Step-by-Step, Binary Search).

Inputs
    record      normalized TraceRecord with 'history', 'question', 'ground_truth'
    include_gt  whether to include 'The Answer for the problem is: <gt>' in prompts
    step_mode   for step_by_step: 'early_stop' (default for API, stops at first '1. Yes')
                or 'batch' (judges every step in one round; earliest '1. Yes' wins)

Outputs
    Generator programs yielding chat-message prompt batches and returning:
    {"predicted_agent", "predicted_step", "ranked_steps", "raw", "calls"}
"""
from __future__ import annotations

import re
from typing import Any, Generator

from baselines.shared.common import normalize_agent_name, strip_markdown, strip_think

AGENT_KEY = "role"
SYSTEM_PROMPT = "You are a helpful assistant skilled in analyzing conversations."

AGENT_RE = re.compile(r"Agent Name:\s*\(?\s*([\w_]+)\s*\)?", re.IGNORECASE)
STEP_RE = re.compile(r"Step Number:\s*\(?\s*(\d+)\s*\)?", re.IGNORECASE)
_AGENT_LINE_RE = re.compile(r"Agent Name:\s*\(?\s*([^\n]*)", re.IGNORECASE)
_FIELD_END_RE = re.compile(r"step number|reason|\.\s|;", re.IGNORECASE)

Program = Generator[list[list[dict[str, Any]]], list[str], dict[str, Any]]


def _agent_of(entry: dict[str, Any]) -> str:
    return str(entry.get(AGENT_KEY) or "Unknown Agent")


def agent_vocabulary(history: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(_agent_of(entry) for entry in history))


def _resolve_agent(capture: str, tail: str, agents: list[str]) -> str:
    known: dict[str, str] = {}
    for a in agents:
        n = normalize_agent_name(a)
        if n and (n not in known or len(str(a)) < len(known[n])):
            known[n] = str(a)
    m = _AGENT_LINE_RE.match(tail)
    field = (m.group(1) if m else "").lower()
    field = _FIELD_END_RE.split(field, maxsplit=1)[0]
    hits = []
    for n, spelled in known.items():
        found = re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", field)
        if found:
            hits.append((found.start(), -len(n), spelled))
    if not hits:
        return capture
    start, neg_len, spelled = min(hits)
    cap = normalize_agent_name(capture) or ""
    if any(n in cap for n in known) and not (start == 0 and -neg_len > len(cap)):
        return capture
    return spelled


def parse_all_at_once(raw: str, agents: list[str] | None = None) -> tuple[str | None, int | None]:
    """Extract (predicted_agent, predicted_step) from an All-at-Once completion."""
    answer = strip_markdown(strip_think(raw))
    agent_m = AGENT_RE.search(answer)
    step_m = STEP_RE.search(answer)
    agent = agent_m.group(1) if agent_m else None
    if agent is not None and agents:
        agent = _resolve_agent(agent, answer[agent_m.start() :], agents)
    return agent, (int(step_m.group(1)) if step_m else None)


def _messages(user_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_all_at_once_prompt(
    history: list[dict[str, Any]],
    problem: str,
    ground_truth: str,
    include_gt: bool = True,
) -> str:
    chat_content = "\n".join(
        f"{_agent_of(entry)}: {entry.get('content', '')}" for entry in history
    )
    gt_line = f"The Answer for the problem is: {ground_truth}\n" if include_gt and ground_truth else ""
    return (
        "You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem. "
        f"The problem is:  {problem} \n"
        + gt_line
        + "Identify which agent made an error, at which step, and explain the reason for the error. "
        "Here's the conversation:\n\n"
        + chat_content
        + "\n\nBased on this conversation, please predict the following:\n"
        "1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real world problem. If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly output the name of the Expert.\n"
        "2. In which step the mistake agent first made mistake. For example, in a conversation structured as follows: "
        '{\n"agent a": "xx",\n"agent b": "xxxx",\n"agent c": "xxxxx",\n"agent a": "xxxxxxx"\n},\n'
        "each entry represents a 'step' where an agent provides input. The 'x' symbolizes the speech of each agent. If the mistake is in agent c's speech, the step number is 2. If the second speech by 'agent a' contains the mistake, the step number is 3, and so on. Please determine the step number where the first mistake occurred.\n"
        "3. The reason for your prediction."
        "Please answer in the format: Agent Name: (Your prediction)\n, Step Number: (Your prediction)\n, Reason for Mistake: (Your reason)\n."
    )


def build_step_by_step_prompt(
    problem: str,
    ground_truth: str,
    current_conversation_history: str,
    idx: int,
    agent_name: str,
    include_gt: bool = True,
) -> str:
    gt_line = f"The Answer for the problem is: {ground_truth}\n" if include_gt and ground_truth else ""
    return (
        f"You are an AI assistant tasked with evaluating the correctness of each step in an ongoing multi-agent conversation aimed at solving a real-world problem. The problem being addressed is: {problem}. "
        + gt_line
        + f"Here is the conversation history up to the current step:\n{current_conversation_history}\n"
        f"The most recent step ({idx}) was by '{agent_name}'.\n"
        "Your task is to determine whether this most recent agent's action (Step {idx}) contains an error that could hinder the problem-solving process or lead to an incorrect solution. "
        "Please respond with 'Yes' or 'No' and provide a clear explanation for your judgment. "
        "Note: Please avoid being overly critical in your evaluation. Focus on errors that clearly derail the process."
        "Attention: Respond ONLY in the format: 1. Yes/No.\n2. Reason: [Your explanation here]"
    )


def build_binary_search_prompt(
    problem: str,
    answer: str,
    chat_segment_content: str,
    range_description: str,
    upper_half_desc: str,
    lower_half_desc: str,
    include_gt: bool = True,
) -> str:
    gt_line = f"The Answer for the problem is: {answer}\n" if include_gt and answer else ""
    return (
        "You are an AI assistant tasked with analyzing a segment of a multi-agent conversation. Multiple agents are collaborating to address a user query, with the goal of resolving the query through their collective dialogue.\n"
        "Your primary task is to identify the location of the most critical mistake within the provided segment. Determine which half of the segment contains the single step where this crucial error occurs, ultimately leading to the failure in resolving the user’s query.\n"
        f"The problem to address is as follows: {problem}\n"
        + gt_line
        + f"Review the following conversation segment {range_description}:\n\n{chat_segment_content}\n\n"
        f"Based on your analysis, predict whether the most critical error is more likely to be located in the upper half ({upper_half_desc}) or the lower half ({lower_half_desc}) of this segment.\n"
        "Please simply output either 'upper half' or 'lower half'. You should not output anything else."
    )


def _empty_pred() -> dict[str, Any]:
    return {
        "predicted_agent": None,
        "predicted_step": None,
        "ranked_steps": [],
        "raw": None,
        "calls": [],
    }


def all_at_once_program(
    record: dict[str, Any],
    *,
    include_gt: bool = True,
    **_: Any,
) -> Program:
    prompt = _messages(
        build_all_at_once_prompt(
            record["history"],
            record.get("question", ""),
            record.get("ground_truth", ""),
            include_gt=include_gt,
        )
    )
    raw = (yield [prompt])[0]
    agent, step = parse_all_at_once(raw, agent_vocabulary(record["history"]))
    return {
        "predicted_agent": agent,
        "predicted_step": step,
        "ranked_steps": [step] if step is not None else [],
        "raw": raw,
        "calls": [{"role": "all_at_once", "response": raw}],
    }


def _fires(raw: str) -> bool:
    return strip_think(raw).lower().strip().startswith("1. yes")


def step_by_step_program(
    record: dict[str, Any],
    *,
    step_mode: str = "early_stop",
    include_gt: bool = True,
    **_: Any,
) -> Program:
    prompts: list[list[dict[str, str]]] = []
    metas: list[tuple[int, str]] = []
    acc = ""
    for idx, entry in enumerate(record["history"]):
        agent_name = _agent_of(entry)
        content = entry.get("content", "")
        acc += f"Step {idx} - {agent_name}: {content}\n"
        prompts.append(
            _messages(
                build_step_by_step_prompt(
                    record.get("question", ""),
                    record.get("ground_truth", ""),
                    acc,
                    idx,
                    agent_name,
                    include_gt=include_gt,
                )
            )
        )
        metas.append((idx, agent_name))

    pred = _empty_pred()
    if step_mode == "batch":
        outputs = yield prompts
        pred["calls"] = [
            {"role": "step_by_step", "step": idx, "agent": agent, "response": raw}
            for (idx, agent), raw in zip(metas, outputs)
        ]
        fired_steps: list[int] = []
        for (idx, agent_name), raw in zip(metas, outputs):
            if _fires(raw):
                fired_steps.append(idx)
                if pred["predicted_step"] is None:
                    pred.update(predicted_agent=agent_name, predicted_step=idx, raw=raw)
        pred["ranked_steps"] = fired_steps
    elif step_mode == "early_stop":
        for (idx, agent_name), prompt in zip(metas, prompts):
            raw = (yield [prompt])[0]
            pred["calls"].append({"role": "step_by_step", "step": idx, "agent": agent_name, "response": raw})
            if _fires(raw):
                pred.update(
                    predicted_agent=agent_name,
                    predicted_step=idx,
                    ranked_steps=[idx],
                    raw=raw,
                )
                break
    else:
        raise ValueError(f"Unknown step_mode {step_mode!r} (expected 'early_stop' or 'batch')")
    return pred


def binary_search_program(
    record: dict[str, Any],
    *,
    include_gt: bool = True,
    **_: Any,
) -> Program:
    history = record["history"]
    pred = _empty_pred()
    start, end = 0, len(history) - 1

    round_no = 0
    while start < end:
        mid = start + (end - start) // 2
        segment = history[start : end + 1]
        chat_content = "\n".join(
            f"{_agent_of(entry)}: {entry.get('content', '')}" for entry in segment
        )
        prompt = build_binary_search_prompt(
            record.get("question", ""),
            record.get("ground_truth", ""),
            chat_content,
            range_description=f"from step {start} to step {end}",
            upper_half_desc=f"from step {start} to step {mid}",
            lower_half_desc=f"from step {mid + 1} to step {end}",
            include_gt=include_gt,
        )
        raw = (yield [_messages(prompt)])[0]
        pred["calls"].append(
            {"role": "binary_search", "round": round_no, "start": start, "end": end, "mid": mid, "response": raw}
        )
        pred["raw"] = raw
        result_lower = strip_think(raw).lower().strip()
        if "upper half" in result_lower:
            start, end = start, mid
        elif "lower half" in result_lower:
            start, end = min(mid + 1, end), end
        else:
            start, end = start, mid
        round_no += 1

    if history:
        step = start
        pred["predicted_agent"] = _agent_of(history[step])
        pred["predicted_step"] = step
        pred["ranked_steps"] = [step]
    return pred


METHODS = {
    "all_at_once": all_at_once_program,
    "step_by_step": step_by_step_program,
    "binary_search": binary_search_program,
}
