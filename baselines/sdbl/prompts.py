"""SDBL prompts and parsers (Sun et al., AAAI 2026: Scope Delineation Before Localization).

Inputs
    record          normalized TraceRecord ('history', 'question', 'ground_truth')
    scope_size      maximum candidate scope size N (default 5)
    include_gt      whether to include ground-truth answer line in prompts

Outputs
    build_easd_prompt         Stage 1 Expertise-Assisted Scope Delineation (Overstep + Loop + Execution paradigms)
    build_ssd_step_prompt     Stage 1 Stepwise Scope Delineation (intrinsic LLM stepwise screening)
    build_localization_prompt Stage 2 Within-Scope Localization strictly over delineated scope S
    parse_easd_scope          parses Stage 1 EASD candidate step list bounded to valid step indices
    parse_ssd_step            parses Stage 1 SSD single-step scope decision
    parse_localization        parses Stage 2 final (agent_name, step_number, reason) prediction
"""
from __future__ import annotations

import re
from typing import Any

from baselines.shared.common import extract_json_object, normalize_step_value, strip_markdown, strip_think

SYSTEM_PROMPT = "You are an expert debugging assistant specializing in failure attribution for multi-agent systems."

EXPERTISE_PARADIGMS: dict[str, str] = {
    "overstep": (
        "Overstep (Unauthorized Agent Actions): An agent issues or executes commands, decisions, or tool "
        "invocations outside its designated role authority or responsibility boundaries (e.g., an executor "
        "overriding planning directives, a non-coding agent fabricating terminal execution results, or an "
        "agent violating role-specific constraints)."
    ),
    "loop": (
        "Loop (Command / Execution Loops): Agents become trapped in repetitive or cyclic actions—issuing "
        "equivalent searches, repeatedly clicking/scrolling without new information, re-running failing code "
        "without fixing the root defect, or oscillating between agents without forward progress."
    ),
    "execution_error": (
        "Execution / Reasoning / Verification Deviation: An agent fabricates facts, misreads tool/browser/"
        "terminal observations, writes buggy code or malformed tool arguments, ignores critical upstream "
        "feedback, or terminates prematurely with an unverified or wrong conclusion."
    ),
}

_AGENT_FALLBACK_RE = re.compile(r"Agent Name:\s*\(?\s*([^\n\)]+)", re.IGNORECASE)
_STEP_FALLBACK_RE = re.compile(r"Step Number:\s*\(?\s*(\d+)\s*\)?", re.IGNORECASE)


def messages(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def _agent_of(entry: dict[str, Any]) -> str:
    return str(entry.get("role") or "Unknown Agent")


def _gt_line(record: dict[str, Any], include_gt: bool) -> str:
    gt = str(record.get("ground_truth") or "").strip()
    if include_gt and gt:
        return f"The Answer for the problem is: {gt}\n"
    return ""


def _format_steps_block(
    history: list[dict[str, Any]],
    indices: list[int],
    *,
    max_step_chars: int = 0,
) -> str:
    lines: list[str] = []
    for idx in indices:
        entry = history[idx]
        content = str(entry.get("content", ""))
        if max_step_chars > 0 and len(content) > max_step_chars:
            half = max_step_chars // 2
            content = f"{content[:half]}\n... [truncated] ...\n{content[-half:]}"
        lines.append(f"Step {idx} - {_agent_of(entry)}: {content}")
    return "\n".join(lines)


def build_easd_prompt(
    record: dict[str, Any],
    indices: list[int],
    *,
    scope_size: int = 5,
    include_gt: bool = False,
) -> str:
    """Stage 1 (Expertise-Assisted Scope Delineation): narrow log segment to <= N suspect steps."""
    history = record["history"]
    role_vocab = list(dict.fromkeys(_agent_of(e) for e in history))
    paradigms_text = "\n".join(f"- {name}: {desc}" for name, desc in EXPERTISE_PARADIGMS.items())
    segment_text = _format_steps_block(history, indices)
    lo, hi = indices[0], indices[-1]

    return (
        "You are performing **Stage 1: Expertise-Assisted Scope Delineation** for failure attribution in a "
        "failed multi-agent system execution.\n"
        "Your goal is NOT yet to commit to a single step, but to narrow the lengthy log down to a compact "
        f"candidate failure scope S containing at most {scope_size} most suspicious steps (from step {lo} to "
        f"step {hi}) where the decisive root-cause error most likely occurred.\n\n"
        f"Task: {record.get('question', '')}\n"
        + _gt_line(record, include_gt)
        + f"Agents present in trace: {', '.join(role_vocab)}\n"
        f"Total steps in full trace: {len(history)} (0-indexed: 0 to {len(history) - 1}).\n\n"
        "Apply the following multi-agent debugging expertise paradigms when delineating the failure scope:\n"
        f"{paradigms_text}\n\n"
        f"Execution Log Segment (steps {lo}..{hi}):\n"
        f"{segment_text}\n\n"
        f"Select between 1 and {scope_size} distinct step numbers from [{lo}, {hi}] that form the failure "
        "scope S, ordered from highest to lowest suspicion. Prioritize steps that exhibit Overstep, Loop "
        "entry/entrapment, or decisive Execution/Verification deviations that were never corrected.\n\n"
        "Respond ONLY with valid JSON in this exact format:\n"
        "```json\n"
        "{\n"
        '  "candidate_steps": [\n'
        "    {\n"
        '      "step_number": <integer step index>,\n'
        '      "agent_name": "<exact agent name at that step>",\n'
        '      "paradigm": "overstep | loop | execution_error",\n'
        '      "suspicion_score": <float between 0.0 and 1.0>,\n'
        '      "reason": "<concise 1-2 sentence rationale citing evidence from the step>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "```"
    )


def build_ssd_step_prompt(
    record: dict[str, Any],
    acc_history_text: str,
    idx: int,
    agent_name: str,
    *,
    include_gt: bool = False,
) -> str:
    """Stage 1 (Stepwise Scope Delineation): intrinsic stepwise screening for scope membership."""
    return (
        "You are performing **Stage 1: Stepwise Scope Delineation** for failure attribution in a failed "
        "multi-agent system execution.\n"
        "Rather than immediately finalizing a single blame step, decide whether the most recent step should "
        "be added to the candidate failure scope S for deeper Stage-2 localization.\n\n"
        f"Task: {record.get('question', '')}\n"
        + _gt_line(record, include_gt)
        + f"Conversation history up to Step {idx}:\n{acc_history_text}\n\n"
        f"Most recent step: Step {idx} by '{agent_name}'.\n"
        "Does Step "
        f"{idx} contain a substantive mistake, flawed assumption, unproductive loop trigger, or role "
        "violation that could have derailed the solution and therefore belongs in the failure scope S?\n\n"
        "Respond ONLY with valid JSON in this exact format:\n"
        "```json\n"
        "{\n"
        '  "in_scope": true or false,\n'
        '  "paradigm": "overstep | loop | execution_error | none",\n'
        '  "suspicion_score": <float between 0.0 and 1.0>,\n'
        '  "reason": "<brief justification>"\n'
        "}\n"
        "```"
    )


def build_localization_prompt(
    record: dict[str, Any],
    scope_candidates: list[dict[str, Any]],
    *,
    include_gt: bool = False,
) -> str:
    """Stage 2 (Within-Scope Localization): pinpoint exact root-cause step strictly within scope S."""
    history = record["history"]
    scope_steps = [int(c["step_number"]) for c in scope_candidates]
    scope_set = set(scope_steps)

    # Compact trace outline so Stage 2 preserves global temporal order without full-log bloat.
    outline_lines = []
    for idx, entry in enumerate(history):
        marker = " [IN SCOPE]" if idx in scope_set else ""
        snippet = re.sub(r"\s+", " ", str(entry.get("content", ""))).strip()[:160]
        outline_lines.append(f"Step {idx} ({_agent_of(entry)}){marker}: {snippet}")
    outline_text = "\n".join(outline_lines)

    # Detailed view of each scoped step plus immediate +-1 neighbor context.
    detail_blocks: list[str] = []
    for rank, cand in enumerate(scope_candidates, 1):
        s_idx = int(cand["step_number"])
        agent = _agent_of(history[s_idx])
        block_lines = [
            f"### Candidate {rank}: Step {s_idx} (Agent: {agent}, Paradigm: {cand.get('paradigm', 'unknown')}, "
            f"Stage-1 Suspicion: {float(cand.get('suspicion_score', 0.5)):.2f}) ###",
            f"Stage-1 Scope Rationale: {cand.get('reason', '')}",
        ]
        if s_idx - 1 >= 0:
            prev_txt = str(history[s_idx - 1].get("content", ""))[:600]
            block_lines.append(f"[Previous Step {s_idx - 1} - {_agent_of(history[s_idx - 1])}]: {prev_txt}")
        block_lines.append(f"[>>> TARGET STEP {s_idx} - {agent} <<<]:\n{history[s_idx].get('content', '')}")
        if s_idx + 1 < len(history):
            next_txt = str(history[s_idx + 1].get("content", ""))[:600]
            block_lines.append(f"[Next Step {s_idx + 1} - {_agent_of(history[s_idx + 1])}]: {next_txt}")
        detail_blocks.append("\n".join(block_lines))
    details_text = "\n\n".join(detail_blocks)

    return (
        "You are performing **Stage 2: Failure Localization** within the delineated failure scope S.\n"
        "Stage 1 has narrowed the multi-agent execution failure to a small set of candidate steps. "
        "Your task is to carefully compare the candidate steps inside S and pinpoint the SINGLE decisive "
        "root-cause failure step and responsible agent.\n\n"
        f"Task: {record.get('question', '')}\n"
        + _gt_line(record, include_gt)
        + f"Delineated Failure Scope S (allowed step numbers): {scope_steps}\n\n"
        "Full Trajectory Overview (compact):\n"
        f"{outline_text}\n\n"
        "Detailed Evidence for Candidate Steps in Scope S:\n"
        f"{details_text}\n\n"
        "Selection Criteria:\n"
        "1. Choose the step inside S where the agent committed the decisive root-cause error that caused the final wrong outcome.\n"
        "2. Prefer the earliest decisive mistake in S that derailed the trajectory and was not recovered by subsequent steps.\n"
        f"3. Your chosen step_number MUST be one of the delineated scope steps {scope_steps}.\n\n"
        "Respond ONLY with valid JSON in this exact format:\n"
        "```json\n"
        "{\n"
        '  "agent_name": "<exact agent name at the chosen step>",\n'
        '  "step_number": <integer step index from S>,\n'
        '  "reason": "<clear 2-3 sentence explanation of why this step in S is the decisive root cause>"\n'
        "}\n"
        "```"
    )


def parse_easd_scope(
    raw: str,
    valid_indices: list[int],
    history: list[dict[str, Any]],
    *,
    scope_size: int = 5,
) -> list[dict[str, Any]]:
    """Parse Stage-1 EASD JSON output into deduplicated, in-bounds candidate dicts."""
    valid_set = set(valid_indices)
    parsed: list[dict[str, Any]] = []
    seen: set[int] = set()

    try:
        obj = extract_json_object(raw)
        items = obj.get("candidate_steps") or obj.get("scope") or obj.get("steps") or []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, int):
                    s_num = item
                    paradigm = "execution_error"
                    score = 0.5
                    reason = ""
                elif isinstance(item, dict):
                    s_num = normalize_step_value(
                        item.get("step_number")
                        if item.get("step_number") is not None
                        else item.get("step")
                    )
                    paradigm = str(item.get("paradigm") or "execution_error").strip().lower()
                    try:
                        score = float(item.get("suspicion_score", 0.5))
                    except (TypeError, ValueError):
                        score = 0.5
                    reason = str(item.get("reason") or "").strip()
                else:
                    continue
                if s_num is None or s_num not in valid_set or s_num in seen:
                    continue
                seen.add(s_num)
                parsed.append(
                    {
                        "step_number": s_num,
                        "agent_name": _agent_of(history[s_num]),
                        "paradigm": paradigm,
                        "suspicion_score": max(0.0, min(1.0, score)),
                        "reason": reason,
                    }
                )
    except ValueError:
        # Regex fallback if model returned prose listing step numbers.
        text = strip_markdown(strip_think(raw))
        for m in re.finditer(r"(?:step|turn)\s*#?\s*(\d+)", text, re.IGNORECASE):
            s_num = int(m.group(1))
            if s_num in valid_set and s_num not in seen:
                seen.add(s_num)
                parsed.append(
                    {
                        "step_number": s_num,
                        "agent_name": _agent_of(history[s_num]),
                        "paradigm": "execution_error",
                        "suspicion_score": 0.5,
                        "reason": "Extracted via regex fallback from Stage-1 output.",
                    }
                )
                if len(parsed) >= scope_size:
                    break

    parsed.sort(key=lambda c: (-float(c["suspicion_score"]), int(c["step_number"])))
    return parsed[:scope_size]


def parse_ssd_step(raw: str) -> tuple[bool, str, float, str]:
    """Parse Stage-1 SSD single-step JSON verdict into (in_scope, paradigm, suspicion_score, reason)."""
    try:
        obj = extract_json_object(raw)
        in_scope_val = obj.get("in_scope", False)
        if isinstance(in_scope_val, str):
            in_scope = in_scope_val.strip().lower() in ("true", "yes", "1")
        else:
            in_scope = bool(in_scope_val)
        paradigm = str(obj.get("paradigm") or "execution_error").strip().lower()
        try:
            score = float(obj.get("suspicion_score", 0.8 if in_scope else 0.1))
        except (TypeError, ValueError):
            score = 0.8 if in_scope else 0.1
        reason = str(obj.get("reason") or "").strip()
        return in_scope, paradigm, max(0.0, min(1.0, score)), reason
    except ValueError:
        cleaned = strip_think(raw).lower().strip()
        if cleaned.startswith("yes") or cleaned.startswith("1. yes") or '"in_scope": true' in cleaned:
            return True, "execution_error", 0.7, cleaned[:200]
        return False, "none", 0.0, ""


def parse_localization(raw: str) -> tuple[str | None, int | None, str]:
    """Parse Stage-2 final (agent_name, step_number, reason) from JSON or fallback labels."""
    try:
        obj = extract_json_object(raw)
        agent = obj.get("agent_name") or obj.get("mistake_agent") or obj.get("agent")
        step = normalize_step_value(
            obj.get("step_number")
            if obj.get("step_number") is not None
            else obj.get("mistake_step", obj.get("step"))
        )
        reason = str(obj.get("reason") or obj.get("mistake_reason") or "").strip()
        return (str(agent).strip() if agent not in (None, "") else None), step, reason
    except ValueError:
        text = strip_markdown(strip_think(raw))
        ag_m = _AGENT_FALLBACK_RE.search(text)
        st_m = _STEP_FALLBACK_RE.search(text)
        agent = ag_m.group(1).strip() if ag_m else None
        step = int(st_m.group(1)) if st_m else None
        return agent, step, text[:300]
