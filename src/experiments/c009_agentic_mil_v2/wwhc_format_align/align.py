"""Deterministic, strictly pass/fail-symmetric AutoGen v0.4 -> v0.2 trajectory formatter for C009 Exp 6.

Inputs
    record      canonical C009 trajectory dict from trajectories-v2 (id, task_id, source, prompt, steps,
                scoreable_mask, outcome_y, ...)
    v02_frac    fraction of trajectories converted to AutoGen v0.2 schema (0.5 for dual-schema, 1.0 for pure v0.2)
    seed        deterministic task-level seed so pass/fail siblings of the same task share identical schema

Outputs
    convert_record_to_v02       converts one trajectory to faithful AutoGen v0.2 schema (Initial plan, 5-key
                                Updated Ledger JSON, Orchestrator (-> Agent), Next speaker Agent, WebSurfer
                                'Here is a screenshot of', Coder -> Assistant, symmetric termination turn)
                                without reading outcome_y or introducing any pass/fail shortcut
    build_aligned_dataset       writes deterministic train & matching held-out val JSONL files for an arm
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

from src.utils.agentic_v2 import (
    canonicalize_agent,
    is_scoreable_agent,
    split_action_and_tool_output,
)


_QUESTION_HDR_RE = re.compile(r"#\s*Question\s*\n+", re.IGNORECASE)
_ANSWER_HDR_RE = re.compile(r"##\s*ANSWER\b", re.IGNORECASE)
_REASON_HDR_RE = re.compile(r"\n+##\s*REASON\b", re.IGNORECASE)
_BROWSER_PHRASE_RE = re.compile(r"The web browser is open to the page\s+", re.IGNORECASE)
_BROWSER_ALT_RE = re.compile(r"The web browser is open to\s+", re.IGNORECASE)


def extract_clean_question(prompt: str) -> str:
    """Strip trajectories-v2 Linux/date wrapper so Task header matches Who&When HC's clean question."""
    text = str(prompt or "").strip()
    m = _QUESTION_HDR_RE.search(text)
    if m:
        q = text[m.end() :].strip()
        if q:
            return q
    return text


def _map_worker_agent_v02(agent: str) -> str:
    """Map v0.4 worker names to AutoGen v0.2 team names (Coder -> Assistant)."""
    canon = canonicalize_agent(agent)
    if canon == "Coder":
        return "Assistant"
    return canon


def _make_step(idx: int, agent: str, content: str) -> dict[str, Any]:
    """Construct a normalized C009 step dict with fresh action/tool-output spans."""
    canon = canonicalize_agent(agent)
    sp = split_action_and_tool_output(canon, content)
    return {
        "index": int(idx),
        "agent": str(agent),
        "canonical_agent": str(canon),
        "content": str(content),
        "action_char_end": int(sp.action_char_end),
        "action_plus_status_char_end": int(sp.action_plus_status_char_end),
        "has_tool_output": bool(sp.has_tool_output),
        "tool_output_kind": str(sp.tool_output_kind),
    }


def _make_updated_ledger(next_speaker: str, instruction: str, *, satisfied: bool = False) -> str:
    """Synthesize a compact, outcome-agnostic 5-key AutoGen v0.2 Updated Ledger JSON step."""
    instr_short = str(instruction or "").strip()
    if len(instr_short) > 400:
        instr_short = instr_short[:400].rstrip() + "..."
    if satisfied:
        obj = {
            "is_request_satisfied": {
                "reason": "The gathered information addresses the user request and a final answer is ready.",
                "answer": True,
            },
            "is_in_loop": {
                "reason": "We are not in a loop.",
                "answer": False,
            },
            "is_progress_being_made": {
                "reason": "The task has reached a conclusion.",
                "answer": True,
            },
            "next_speaker": {
                "reason": "No further agent action is required.",
                "answer": next_speaker,
            },
            "instruction_or_question": {
                "reason": "Provide the final response.",
                "answer": instr_short,
            },
        }
    else:
        obj = {
            "is_request_satisfied": {
                "reason": "The request is not yet fully satisfied; additional steps are needed.",
                "answer": False,
            },
            "is_in_loop": {
                "reason": "We are not in a loop and are continuing to work on the request.",
                "answer": False,
            },
            "is_progress_being_made": {
                "reason": "Progress is being made toward resolving the request.",
                "answer": True,
            },
            "next_speaker": {
                "reason": f"{next_speaker} is the most appropriate team member for the next step.",
                "answer": next_speaker,
            },
            "instruction_or_question": {
                "reason": f"Instruct {next_speaker} on the next action.",
                "answer": instr_short,
            },
        }
    return "Updated Ledger:\n" + json.dumps(obj, indent=2, ensure_ascii=False)


def _format_websurfer_v02(content: str) -> str:
    """Harmonize WebSurfer browser-open header to AutoGen v0.2 screenshot phrasing."""
    s = str(content or "")
    if _BROWSER_PHRASE_RE.search(s):
        return _BROWSER_PHRASE_RE.sub("Here is a screenshot of ", s, count=1)
    if _BROWSER_ALT_RE.search(s):
        return _BROWSER_ALT_RE.sub("Here is a screenshot of ", s, count=1)
    return s


def _extract_final_answer_line(content: str) -> str:
    """Extract concise final answer text from v0.4 ## ANSWER / ## REASON block."""
    s = str(content or "").strip()
    m_ans = _ANSWER_HDR_RE.search(s)
    if m_ans:
        tail = s[m_ans.end() :].strip()
        m_rea = _REASON_HDR_RE.search(tail)
        if m_rea:
            tail = tail[: m_rea.start()].strip()
        return tail if tail else s
    return s


def _is_initial_or_replan(content: str) -> bool:
    head = str(content or "").lstrip()[:160].lower()
    return head.startswith("we are working to address the following user request")


def _is_final_answer_step(content: str, is_last: bool) -> bool:
    s = str(content or "").strip()
    if _ANSWER_HDR_RE.search(s):
        return True
    if is_last and len(s) > 0:
        return True
    return False


def convert_record_to_v02(record: dict[str, Any], *, include_final_answer: bool = True) -> dict[str, Any]:
    """Deterministically convert one v0.4 trajectories-v2 record into AutoGen v0.2 (WW-HC) schema.

    Guarantee: NEVER reads `outcome_y` or any pass/fail metadata; identical structural mapping
    for both passing and failing rollouts so zero label shortcut is possible.
    When `include_final_answer=False`, symmetrically omits the terminal post-execution answer/termination
    turns on both pass and fail traces so MIL cannot shortcut off final-answer hedging.
    """
    out = copy.deepcopy(record)
    clean_q = extract_clean_question(str(record.get("prompt") or ""))
    out["prompt"] = clean_q
    out["schema_variant"] = "autogen_v02"

    raw_steps = list(record.get("steps") or [])
    new_steps: list[dict[str, Any]] = []
    seen_initial_plan = False
    delegation_round = 0

    n_raw = len(raw_steps)
    for i, st in enumerate(raw_steps):
        ag_raw = str(st.get("agent") or st.get("canonical_agent") or "Agent")
        ag_canon = canonicalize_agent(ag_raw)
        txt = str(st.get("content") or "")

        if ag_canon == "user":
            new_steps.append(_make_step(len(new_steps), "human", clean_q))
            continue

        if ag_canon == "Orchestrator":
            is_last = i == n_raw - 1

            # 1. Initial plan or mid-trace replan
            if _is_initial_or_replan(txt):
                cleaned_plan = txt.replace("Coder:", "Assistant:").replace("Coder ", "Assistant ")
                if not seen_initial_plan:
                    seen_initial_plan = True
                    new_steps.append(
                        _make_step(len(new_steps), "Orchestrator (thought)", "Initial plan:\n\n" + cleaned_plan.lstrip())
                    )
                else:
                    new_steps.append(_make_step(len(new_steps), "Orchestrator (thought)", "Stalled.... Replanning..."))
                    new_steps.append(
                        _make_step(len(new_steps), "Orchestrator (thought)", "New plan:\n\n" + cleaned_plan.lstrip())
                    )
                continue

            # 2. Look ahead to see if next step is a worker turn (delegation)
            next_worker: str | None = None
            if i + 1 < n_raw:
                nxt_canon = canonicalize_agent(str(raw_steps[i + 1].get("agent") or ""))
                if nxt_canon not in ("Orchestrator", "user"):
                    next_worker = _map_worker_agent_v02(nxt_canon)

            if next_worker is not None:
                delegation_round += 1
                new_steps.append(
                    _make_step(
                        len(new_steps),
                        "Orchestrator (thought)",
                        _make_updated_ledger(next_worker, txt, satisfied=False),
                    )
                )
                new_steps.append(_make_step(len(new_steps), f"Orchestrator (-> {next_worker})", txt))
                # Matches WW-HC's exact round-2+ boilerplate step between delegation and worker
                if delegation_round >= 2:
                    new_steps.append(_make_step(len(new_steps), "Orchestrator (thought)", f"Next speaker {next_worker}"))
                continue

            # 3. Terminal / final answer turn (symmetric across pass & fail!)
            if _is_final_answer_step(txt, is_last=is_last):
                if not include_final_answer and len(new_steps) >= 2:
                    continue
                ans_text = _extract_final_answer_line(txt)
                new_steps.append(
                    _make_step(
                        len(new_steps),
                        "Orchestrator (thought)",
                        _make_updated_ledger("Orchestrator", ans_text, satisfied=True),
                    )
                )
                new_steps.append(
                    _make_step(
                        len(new_steps),
                        "Orchestrator (termination condition)",
                        f"No agent selected.\nFINAL ANSWER: {ans_text}",
                    )
                )
                continue

            # 4. Fallback orchestrator message
            new_steps.append(_make_step(len(new_steps), "Orchestrator (thought)", txt))
            continue

        # Worker step: WebSurfer / Assistant (from Coder) / FileSurfer / ComputerTerminal
        worker_ag = _map_worker_agent_v02(ag_canon)
        worker_txt = _format_websurfer_v02(txt) if worker_ag == "WebSurfer" else txt
        new_steps.append(_make_step(len(new_steps), worker_ag, worker_txt))

    out["steps"] = new_steps
    out["n_steps"] = len(new_steps)
    out["scoreable_mask"] = [is_scoreable_agent(s["agent"]) for s in new_steps]
    return out


def _task_select_v02(task_id: str, v02_frac: float, seed: int) -> bool:
    """Deterministic task-level selector so pass & fail siblings of a mixed task ALWAYS share schema."""
    if v02_frac <= 0.0:
        return False
    if v02_frac >= 1.0:
        return True
    h = hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "big") / float(1 << 64)
    return u < float(v02_frac)


def build_aligned_jsonl(
    src_jsonl: Path,
    dst_jsonl: Path,
    *,
    v02_frac: float,
    seed: int = 20261218,
    include_final_answer: bool = True,
) -> dict[str, int]:
    """Build deterministic v0.2/v0.4 aligned JSONL from a source curation or val split."""
    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_total = 0
    n_v02 = 0
    n_v04 = 0
    with src_jsonl.open(encoding="utf-8") as fin, dst_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            use_v02 = _task_select_v02(str(rec.get("task_id") or rec.get("id") or ""), v02_frac=v02_frac, seed=seed)
            out_rec = convert_record_to_v02(rec, include_final_answer=include_final_answer) if use_v02 else rec
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            n_total += 1
            if use_v02:
                n_v02 += 1
            else:
                n_v04 += 1
    return {"n_total": n_total, "n_v02": n_v02, "n_v04": n_v04}
