"""RAFFLES prompts and parsers (transcribed verbatim from EACL 2026 Appendix F.1/F.3).

Inputs
    record      normalized TraceRecord ('history', 'question', 'ground_truth')
    feedback    prior Judge/Evaluator iterations for iterative refinement
    include_gt  whether to include 'The Answer for the problem is: <gt>' in task log

Outputs
    build_judge_prompt      assembles Appendix F.1/F.3 Judge prompt
    build_evaluator_prompt  assembles Appendix F.3 criterion-scoped Evaluator prompt
    parse_judge             extracts candidate dict with agent_name, step_number, 3 rationales
    parse_evaluator         extracts (reason, confidence in [0, 100])
    rule_check              rule-based Evaluator 4 checking step bounds & agent match
"""
from __future__ import annotations

import json
import re
from typing import Any

from baselines.shared.common import extract_json_object, normalize_step_value, strip_think

AGENT_KEY = "role"

PROMPT_TEMPLATE = """You are an intelligent assistant that takes in a task description, and task output and complete based on requirements.

Task Description
{task_description}

Input Metadata
{input_metadata}

Task Output
{task_output}

Remember, that your output should only be a json and nothing else."""

JUDGE_TASK_DESCRIPTION = """You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem. Identify which agent made an error, at which step, and explain the reason for the error.
Based on this conversation, please predict the following:
1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real world problem. If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly output the name of the Expert.
2. In which step the mistake agent first made mistake.
**You must always output an agent name and a step number.** Null, None, or empty values are strictly forbidden for the "agent_name" and "step_number" fields.
Notice that you should point out the agent and the step such that all three of the following criteria are satisfied:
1. The agent made a mistake at that step.
2. It is the first mistake step that relates to the final wrong outcome.
3. The mistake was not corrected by or correctable by later agents.
## Handling Ambiguity (Fallback Procedure)
In cases where no single agent or step perfectly meets all three criteria (for example, if the error was collaborative or no obvious mistake exists), **you must apply the following logic to make a determination:**
Identify the agent whose contribution was the **most pivotal in setting the final, incorrect direction.** This could be the agent who introduced the flawed method, provided the key piece of wrong information, or signed off on the solution without a final critical review. Select the corresponding step. This ensures you always provide a "best guess" even in unclear situations."""

JUDGE_TASK_OUTPUT = """Please answer in the format:
```json
{
    "agent_name": "The name of the faulty agent you identified, satisfying all the three criteria.",
    "step_number": "The step number where the chosen agent made the mistake, satisfying all the three criteria.",
    "mistake_reason": "Briefly explain **why the agent made a mistake at that step.**. Reference the log as needed for clarity.",
    "first_mistake": "Briefly explain **why it is the first mistake step that relates to the final wrong outcome.** Reference the log as needed for clarity.",
    "mistake_not_corrected": "Briefly explain **how the mistake was not corrected by or correctable by later agents.** Reference the log as needed for clarity."
}
```"""

CRITERIA = {
    1: "correctly pointing out a faulty agent and step number",
    2: "finding the first mistake in the pipeline",
    3: "how this mistake was never corrected afterwards",
}
CRITERION_FIELDS = {1: "mistake_reason", 2: "first_mistake", 3: "mistake_not_corrected"}

EVALUATOR_TEMPLATE = """You are a rigorous and meticulous logic verifier, serving as a critical component within a reasoning system dedicated to fault attribution in complex system logs. Your specific assigned task is to verify the reasoning logic provided by your partner. Your sole purpose is to identify flaws, inconsistencies, and leaps in logic, and you must not be swayed by your partner's conclusion, but only by the soundness of their argument.
Your partner will identify the agent and the step such that all three of the following criteria are satisfied:
1. The agent made a mistake at that step.
2. It is the first mistake step that relates to the final wrong outcome.
3. The mistake was not corrected by or correctable by later agents.
Hence, you are provided with the following inputs:
- Task Log: A multi-agent conversation log
- Error Step: Output from your partner with candidate point of fault and their associated reasoning.
Your task is **ONLY** to think whether the argument provided by your partner for '{criterion}' is logical. You will try to verify the argument from the task log and give your reasons about whether this argument is logical or not. Then, you will give a confidence score between 0 to 100 indicating your confidence in the soundness of your partner's argument.
For example, general or non-specific reasoning that cannot be verified by a non-expert is less logical than specific reasoning that can be easily verified. Further, if you are unable to verify the correctness of the argument from the task log, you should give a low confidence score.
## Task Log ##
{task_log}
## Error Step ##
{error_step}
## Your output format ##
You should directly output a json in the following format:
```json
{{
    "reason": "Briefly explain why the given argument for '{criterion}' is sound or unsound. If unsound, identify the specific flaw.",
    "confidence": "Assign an integer score between 0 to 100 indicating your confidence in the **soundness and logical consistency of the partner's argument**. 100 means the argument is logical, specific, and fully supported by the log. 0 means the argument is illogical, non-specific, or contradicts the log."
}}
```"""


def messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def _agent_of(entry: dict[str, Any]) -> str:
    return str(entry.get(AGENT_KEY) or "Unknown Agent")


def _log_text(history: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"Step {idx} - {_agent_of(entry)}: {entry.get('content', '')}"
        for idx, entry in enumerate(history)
    )


def build_task_log(record: dict[str, Any], include_gt: bool = False) -> str:
    gt = record.get("ground_truth", "")
    gt_line = f"The Answer for the problem is: {gt}\n" if include_gt and gt else ""
    return (
        f"The problem is: {record.get('question', '')}\n"
        + gt_line
        + "The conversation is as follows:\n"
        + _log_text(record["history"])
    )


def _feedback_text(feedback: list[dict[str, Any]]) -> str:
    lines = [
        "## Feedback on your previous answers ##",
        "Independent verifiers reviewed each previous answer below. Use their "
        "feedback to propose a better candidate, or keep a previous one if "
        "the feedback supports it.",
    ]
    for entry in feedback:
        lines.append(f"### Iteration {entry['iteration']} answer ###")
        lines.append(entry["answer"])
        if entry.get("evals") is None:
            continue
        lines.append(f"### Iteration {entry['iteration']} feedback ###")
        for ev in entry["evals"]:
            name = CRITERIA.get(ev["criterion"], "candidate is consistent with the log")
            lines.append(f"- {name} (confidence {ev['confidence']}/100): {ev['reason']}")
    return "\n".join(lines)


def build_judge_prompt(
    record: dict[str, Any],
    feedback: list[dict[str, Any]] | None = None,
    include_gt: bool = False,
) -> str:
    input_metadata = build_task_log(record, include_gt=include_gt)
    if feedback:
        input_metadata += "\n\n" + _feedback_text(feedback)
    return PROMPT_TEMPLATE.format(
        task_description=JUDGE_TASK_DESCRIPTION,
        input_metadata=input_metadata,
        task_output=JUDGE_TASK_OUTPUT,
    )


def build_evaluator_prompt(
    criterion: int,
    record: dict[str, Any],
    candidate: dict[str, Any],
    include_gt: bool = False,
) -> str:
    field = CRITERION_FIELDS[criterion]
    error_step = json.dumps(
        {
            "agent_name": candidate.get("agent_name"),
            "step_number": candidate.get("step_number"),
            field: candidate.get(field, ""),
        },
        indent=4,
        ensure_ascii=False,
    )
    return EVALUATOR_TEMPLATE.format(
        criterion=CRITERIA[criterion],
        task_log=build_task_log(record, include_gt=include_gt),
        error_step=error_step,
    )


def parse_judge(raw: str) -> dict[str, Any]:
    obj = extract_json_object(raw)
    if obj.get("agent_name") in (None, "") or obj.get("step_number") in (None, ""):
        raise ValueError("judge response lacks agent_name/step_number")
    return {
        "agent_name": str(obj["agent_name"]),
        "step_number": obj["step_number"],
        **{f: str(obj.get(f, "")) for f in CRITERION_FIELDS.values()},
    }


def parse_evaluator(raw: str) -> tuple[str, int]:
    try:
        obj = extract_json_object(strip_think(raw))
    except ValueError:
        return "[unparseable evaluator response]", 0
    reason = str(obj.get("reason", ""))
    try:
        conf = int(float(str(obj.get("confidence")).strip().rstrip("%")))
    except (TypeError, ValueError):
        return reason, 0
    return reason, max(0, min(100, conf))


def normalize_step(x: Any) -> int | None:
    return normalize_step_value(x)


def _norm_agent(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x)).strip().lower()


def rule_check(history: list[dict[str, Any]], candidate: dict[str, Any]) -> tuple[str, int]:
    step = normalize_step(candidate.get("step_number"))
    if step is None:
        return "The candidate step number is not a number.", 0
    if not 0 <= step < len(history):
        return (
            f"The log has {len(history)} steps (0 to {len(history) - 1}), so step {step} does not exist.",
            0,
        )
    actual = _agent_of(history[step])
    if _norm_agent(actual) != _norm_agent(candidate.get("agent_name")):
        return (
            f"The agent at step {step} is '{actual}', not the candidate '{candidate.get('agent_name')}'.",
            0,
        )
    return f"Step {step} exists in the log and its agent is '{actual}'.", 100
