"""ErrorProbe Analyzer and Verifier prompts and parsers (ported verbatim from vendored ERRORPROBE).

Inputs
    record      normalized TraceRecord ('history', 'question', 'ground_truth')
    include_gt  whether to append 'The Answer for the problem is: <gt>' to the task text

Outputs
    build_analyzer_prompt   last-15-turn window, 500-char content cap, 14-mode MAST taxonomy
    parse_analysis          parses JSON span/agent/family/confidence with failure sentinel
    build_verifier_prompt   ±2-turn 300-char verification prompt around proposed span
    parse_verification      parses verification evidence dictionary
"""
from __future__ import annotations

import json
from typing import Any

MAST_FAMILIES = {
    # FC1: Design and Specification Failures
    "fail_task_spec": "Fails to follow task requirements/instructions",
    "fail_role_spec": "Fails to follow assigned agent role specifications",
    "step_repetition": "Repeats same steps due to rigid turn configurations",
    "context_loss": "Loses conversation history or critical context information",
    "unaware_stopping": "Fails to recognize task completion conditions",
    # FC2: Coordination and Communication Failures
    "conversation_reset": "Unexpected conversation restart losing prior context",
    "fail_clarification": "Proceeds with wrong assumptions instead of asking clarification",
    "task_derailment": "Deviates from original task objective",
    "info_withholding": "Withholds crucial information from other agents",
    "ignored_input": "Ignores inputs or feedback from other agents",
    "reasoning_action_mismatch": "Mismatch between stated reasoning and actual actions taken",
    # FC3: Verification and Termination Failures
    "premature_termination": "Terminates task before completion",
    "incomplete_verification": "No verification or only superficial checks performed",
    "incorrect_verification": "Verification process produces incorrect assessment",
}

ANALYSIS_FAILURE = {
    "error_step": (0, 0),
    "error_family": "unknown",
    "error_reason": "Failed to parse LLM response",
    "confidence": 0.0,
    "tool_used": "unknown",
    "context": {},
}


def messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def task_text(record: dict[str, Any], include_gt: bool = False) -> str:
    question = record.get("question", "Unknown task")
    gt = record.get("ground_truth", "")
    if include_gt and gt:
        return f"{question}\nThe Answer for the problem is: {gt}"
    return question


def agent_from_turn(turn: dict[str, Any]) -> str:
    agent = turn.get("name")
    if not agent:
        role_str = str(turn.get("role", ""))
        agent = role_str.split("(")[0].strip() if role_str else "Unknown"
        if agent.lower() in ["human", "assistant", "user", "system"]:
            agent = "Unknown"
    if not agent or agent == "":
        agent = "Unknown"
    return str(agent)


def collect_agent_names(history: list[dict[str, Any]]) -> list[str]:
    agent_names: list[str] = []
    seen: set[str] = set()
    for turn in history:
        agent = turn.get("name")
        if not agent:
            role_str = str(turn.get("role", ""))
            agent = role_str.split("(")[0].strip() if role_str else None
            if agent and agent.lower() not in ["human", "assistant", "user", "system", ""]:
                if agent not in seen:
                    seen.add(agent)
                    agent_names.append(agent)
        elif agent and agent != "Unknown":
            ag_s = str(agent)
            if ag_s not in seen:
                seen.add(ag_s)
                agent_names.append(ag_s)
    return agent_names if agent_names else ["Unknown"]


def format_agent_options(agent_names: list[str]) -> str:
    if not agent_names:
        return "No agents identified in trace"
    lines = ["Available agents in this trace:"]
    for i, name in enumerate(agent_names, 1):
        lines.append(f"  {i}. {name}")
    return "\n".join(lines)


def build_analyzer_prompt(record: dict[str, Any], include_gt: bool = False) -> str:
    history = record.get("history", [])
    task_goal = task_text(record, include_gt)

    agent_names = collect_agent_names(history)
    agent_options = format_agent_options(agent_names)

    conversation = []
    for idx, turn in enumerate(history[-15:]):
        agent = agent_from_turn(turn)
        content = str(turn.get("content", ""))[:500]
        conversation.append(
            f"""Turn {idx}:
  Agent: {agent}
  Content: {content}
---"""
        )
    conv_text = "\n".join(conversation)

    error_types_text = "\n".join(
        f"- {family}: {desc}" for family, desc in MAST_FAMILIES.items()
    )

    return f"""You are an expert at analyzing failed multi-agent execution traces.

TASK:
{task_goal}

CONVERSATION HISTORY (last 15 turns):
{conv_text}

{agent_options}

Based on the above trace, identify the error:
1. Which turn(s) contain the error?
2. Which agent caused the error?
3. What type of error occurred?
4. Why did it happen?

ERROR TAXONOMY:
{error_types_text}

RESPOND IN JSON FORMAT:
{{
  "error_start_turn": <number>,
  "error_end_turn": <number>,
  "error_family": "<type from taxonomy above>",
  "error_agent": "<agent name - must be from available agents list>",
  "error_reason": "<explanation>",
  "confidence": <0.0 to 1.0>
}}

Only output valid JSON, no other text."""


def _extract_json_block(response_text: str) -> str:
    if "```json" in response_text:
        return response_text.split("```json")[1].split("```")[0].strip()
    if "```" in response_text:
        return response_text.split("```")[1].strip()
    return response_text.strip()


def coerce_step(value: Any) -> int:
    return int(float(str(value).strip()))


def parse_analysis(response_text: str) -> dict[str, Any]:
    try:
        data = json.loads(_extract_json_block(response_text))
        agent = data.get("error_agent") or data.get("tool_or_component", "unknown")
        if "error_step" in data:
            step = coerce_step(data["error_step"])
            error_step = (step, step)
        elif "error_step_start" in data and "error_step_end" in data:
            error_step = (
                coerce_step(data["error_step_start"]),
                coerce_step(data["error_step_end"]),
            )
        elif "error_start_turn" in data or "error_end_turn" in data:
            error_step = (
                coerce_step(data.get("error_start_turn", 0)),
                coerce_step(data.get("error_end_turn", 0)),
            )
        else:
            error_step = (0, 0)
        return {
            "error_step": error_step,
            "error_family": data.get("error_family", "unknown"),
            "error_reason": data.get("error_reason", "No reason provided"),
            "confidence": float(data.get("confidence", 0.5)),
            "tool_used": agent,
            "context": data,
        }
    except Exception:
        return dict(ANALYSIS_FAILURE)


def build_verifier_prompt(record: dict[str, Any], analysis: dict[str, Any]) -> str:
    history = record.get("history", [])
    error_start, error_end = analysis["error_step"]

    context_turns = []
    for idx in range(max(0, error_start - 2), min(len(history), error_end + 3)):
        turn = history[idx]
        role = turn.get("role", "unknown")
        content = str(turn.get("content", ""))[:300]
        marker = " <<<ERROR TURN" if error_start <= idx <= error_end else ""
        context_turns.append(f"Turn {idx} [{role}]{marker}: {content}")
    context_text = "\n".join(context_turns)

    return f"""You are verifying an error analysis.

PROPOSED ERROR ANALYSIS:
- Error turns: {error_start} to {error_end}
- Error type: {analysis['error_family']}
- Reason: {analysis['error_reason']}
- Confidence: {analysis['confidence']}

TRACE CONTEXT:
{context_text}

TASK: Verify if this analysis is correct by:
1. Checking if the error turns make sense
2. Assessing if the error type is appropriate
3. Evaluating the reasoning quality
4. Estimating impact if this error were fixed (0.0 to 1.0)
5. Suggesting a fix (guard, rewrite, or prompt hint)

RESPOND IN JSON:
{{
  "verified": <true/false>,
  "verification_confidence": <0.0 to 1.0>,
  "impact_if_fixed": <0.0 to 1.0>,
  "evidence_count": <number of supporting evidence pieces>,
  "suggested_fix": {{
    "type": "guard|rewrite|hint",
    "fix_text": "<actual fix>"
  }},
  "verification_notes": "<why verified or not>"
}}

Only output valid JSON."""


def parse_verification(response_text: str) -> dict[str, Any]:
    try:
        data = json.loads(_extract_json_block(response_text))
        return {
            "ablation_gain": float(data.get("impact_if_fixed", 0.0)),
            "static_hits": int(data.get("evidence_count", 0)),
            "replays": 1,
            "verified": bool(data.get("verified", False)),
            "probe_details": {
                "verification_confidence": data.get("verification_confidence", 0.0),
                "suggested_fix": data.get("suggested_fix", {}),
                "notes": data.get("verification_notes", ""),
            },
        }
    except Exception as exc:
        return {
            "ablation_gain": 0.0,
            "static_hits": 0,
            "replays": 0,
            "verified": False,
            "probe_details": {"parse_error": str(exc)},
        }
