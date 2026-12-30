"""Shared schema-alignment, action/tool-output parsing, and encoding utilities for C009 agentic MIL v2.

Inputs
    agent / content  raw step agent name and text from trajectories-v2 or OOD benchmarks
                     (Who&When HC, TraceElephant M1 GAIA/AB, MP-Bench M1 GAIA)
    record           normalized trajectory dict (id, task_id, source, prompt, steps,
                     scoreable_mask, outcome_y, target_steps, ...)
    tokenizer        fast HuggingFace tokenizer (e.g., Qwen3.5-9B)

Outputs
    canonicalize_agent              harmonizes agent names across train and eval (e.g. MagenticOneOrchestrator -> Orchestrator)
    strip_termination_boilerplate   removes trailing TERMINATE shortcut markers without altering answer text
    split_action_and_tool_output    deterministically locates agent-action vs tool-output character boundaries
    AgenticEncodedTrace             tokenized trace with exact step_spans, action_spans, action_status_spans,
                                    and orig_step_indices mapping back to raw step positions
    format_and_encode_agentic_v2    encodes aligned trajectories (optionally dropping redundant leading user/human
                                    step 0 so all 5 corpora share an identical step-0 schema) while preserving action tokens
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from src.utils.agentic_m3 import DEFAULT_OBS_AGENTS, _is_obs_agent, _truncate_ids_head_tail


_TRAILING_TERMINATE_RE = re.compile(r"(?:\s*\bTERMINATE\b\s*\.?\s*)+$", re.IGNORECASE)
_WS_BROWSER_DELIMS = (
    "\n\nThe web browser is open",
    "\n\nHere is a screenshot",
    "\nThe web browser is open",
    "\nHere is a screenshot",
    "  Here is a screenshot",
    " Here is a screenshot",
)
_CT_OUTPUT_DELIMS = (
    "\nIts output was:",
    "\nCode output:",
)
_FS_VIEWPORT_DELIM = "=======================\n"


@dataclass(frozen=True)
class ActionToolSplit:
    """Character-level boundaries separating agent action, brief status header, and tool output."""

    action_char_end: int
    action_plus_status_char_end: int
    has_tool_output: bool
    tool_output_kind: str


@dataclass
class AgenticEncodedTrace:
    """Encoded agentic trajectory with aligned step, action, and action+status token spans."""

    input_ids: list[int]
    prompt_len: int
    step_spans: list[tuple[int, int]]
    action_spans: list[tuple[int, int]]
    action_status_spans: list[tuple[int, int]]
    orig_step_indices: list[int]
    scoreable_mask: list[bool]
    truncated: bool


def is_scoreable_agent(agent: str) -> bool:
    """Exclude raw user/human task prompt turns from MIL pooling and error ranking."""
    return str(agent or "").strip().lower() not in ("user", "human")


def canonicalize_agent(agent: str) -> str:
    """Harmonize agent role labels across trajectories-v2, Who&When HC, TraceElephant M1, and MP-Bench."""
    raw = str(agent or "Agent").strip()
    low = raw.lower()
    if low in ("user", "human"):
        return "user"
    if low == "magenticoneorchestrator":
        return "Orchestrator"
    if low == "orchestrator":
        return "Orchestrator"
    if low.startswith("magenticoneorchestrator "):
        return "Orchestrator" + raw[len("MagenticOneOrchestrator") :]
    return raw


def strip_termination_boilerplate(text: str) -> str:
    """Strip trailing standalone TERMINATE markers that create timeout-vs-non-timeout shortcuts."""
    s = str(text or "")
    cleaned = _TRAILING_TERMINATE_RE.sub("", s).rstrip()
    return cleaned if cleaned else s.strip()


def _end_of_first_line(text: str, start: int, max_extra_chars: int = 260) -> int:
    """Return char offset right after the first non-empty line starting at `start`."""
    n = len(text)
    pos = start
    while pos < n and text[pos] in "\r\n":
        pos += 1
    nl = text.find("\n", pos)
    if nl == -1:
        return min(n, pos + max_extra_chars)
    return min(nl, pos + max_extra_chars)


def split_action_and_tool_output(agent: str, content: str) -> ActionToolSplit:
    """Deterministically locate agent-action vs tool-output boundaries across all 5 M1 corpora.

    Guarantees:
        0 <= action_char_end <= action_plus_status_char_end <= len(content)
        and action_char_end > 0 whenever content is non-empty.
    """
    text = str(content or "")
    n = len(text)
    if n == 0:
        return ActionToolSplit(0, 0, False, "empty")

    low_ag = canonicalize_agent(agent).lower()

    # 1. TraceElephant ToolCalls + ToolLogs schema (applies to WebSurfer, FileSurfer, etc.)
    tl_idx = text.find("\nToolLogs:")
    if tl_idx > 0:
        status_end = _end_of_first_line(text, tl_idx + 1, max_extra_chars=240)
        return ActionToolSplit(
            action_char_end=tl_idx,
            action_plus_status_char_end=max(tl_idx, status_end),
            has_tool_output=True,
            tool_output_kind="tool_logs",
        )

    # 2. WebSurfer action line + browser viewport / screenshot dump (v2, Who&When HC, MP-Bench)
    if "websurfer" in low_ag:
        for delim in _WS_BROWSER_DELIMS:
            idx = text.find(delim)
            if idx > 0:
                status_end = _end_of_first_line(text, idx, max_extra_chars=280)
                return ActionToolSplit(
                    action_char_end=idx,
                    action_plus_status_char_end=max(idx, status_end),
                    has_tool_output=True,
                    tool_output_kind="browser_viewport",
                )
        return ActionToolSplit(n, n, False, "pure_action")

    # 3. FileSurfer header (Path + Viewport position) + raw file dump
    if "filesurfer" in low_ag:
        idx = text.find(_FS_VIEWPORT_DELIM)
        if idx > 0:
            header_end = idx
            status_end = _end_of_first_line(text, idx + len(_FS_VIEWPORT_DELIM), max_extra_chars=240)
            return ActionToolSplit(
                action_char_end=header_end,
                action_plus_status_char_end=max(header_end, status_end),
                has_tool_output=True,
                tool_output_kind="file_viewport",
            )
        return ActionToolSplit(n, n, False, "pure_action")

    # 4. ComputerTerminal exit-status header + stdout/traceback payload
    if "computerterminal" in low_ag:
        for delim in _CT_OUTPUT_DELIMS:
            idx = text.find(delim)
            if idx > 0:
                status_end = _end_of_first_line(text, idx + len(delim), max_extra_chars=240)
                return ActionToolSplit(
                    action_char_end=idx,
                    action_plus_status_char_end=max(idx, status_end),
                    has_tool_output=True,
                    tool_output_kind="terminal_stdout",
                )
        return ActionToolSplit(n, n, False, "pure_action")

    # 4b. Inline [ComputerTerminal]: (TE-M1 / te_m1_view_v24, incl. Orchestrator ledger + terminal stdout)
    for ct_delim in ("\n\n[ComputerTerminal]:", "\n[ComputerTerminal]:"):
        ct_idx = text.find(ct_delim)
        if ct_idx > 0:
            status_end = _end_of_first_line(text, ct_idx + len(ct_delim), max_extra_chars=240)
            return ActionToolSplit(
                action_char_end=ct_idx,
                action_plus_status_char_end=max(ct_idx, status_end),
                has_tool_output=True,
                tool_output_kind="merged_computer_terminal",
            )

    # 4c. Merged CaptainAgent Expert step with inline [Computer_terminal]: execution block
    if "orchestrator" not in low_ag:
        for ct_delim in ("\n\n[Computer_terminal]:", "\n[Computer_terminal]:"):
            ct_idx = text.find(ct_delim)
            if ct_idx > 0:
                status_end = _end_of_first_line(text, ct_idx + len(ct_delim), max_extra_chars=240)
                return ActionToolSplit(
                    action_char_end=ct_idx,
                    action_plus_status_char_end=max(ct_idx, status_end),
                    has_tool_output=True,
                    tool_output_kind="merged_computer_terminal",
                )

    # 5. Pure reasoning / delegation / code-generation steps (Orchestrator, Coder, Assistant, user)
    return ActionToolSplit(n, n, False, "pure_action")


def format_and_encode_agentic_v2(
    prompt: str,
    steps: Sequence[dict[str, Any]],
    tokenizer,
    *,
    max_seq_len: int = 16384,
    obs_max_tokens: int = 512,
    reason_max_tokens: int = 1024,
    head_ratio: float = 0.6,
    obs_agents: Sequence[str] | None = None,
    dynamic_shrink_to_fit: bool = True,
    max_prompt_tokens: int = 1024,
    drop_leading_user_step: bool = True,
    drop_final_answer_turn: bool = False,
    use_canonical_agents: bool = True,
    strip_terminate: bool = True,
    append_eos: bool = False,
) -> AgenticEncodedTrace:
    """Tokenize an agentic trajectory with exact step, action, and action+status spans.

    When `drop_leading_user_step=True`, any leading non-scoreable `user`/`human` step 0 is folded
    into the `Task:` prompt header rather than emitted as `[Step 0 | user]`, so trajectories-v2,
    Who&When HC, TraceElephant M1, and MP-Bench all start identically at their first agent turn.
    `orig_step_indices` preserves the exact 0-based index into the input `steps` list.
    """
    if len(steps) == 0:
        raise ValueError("Agentic trace must contain at least one step")

    obs_set = frozenset(a.lower() for a in obs_agents) if obs_agents is not None else DEFAULT_OBS_AGENTS
    ellipsis_ids: list[int] = list(tokenizer.encode("\n... [truncated] ...\n", add_special_tokens=False))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_reserve = 1 if (append_eos and eos_id is not None) else 0

    # Filter leading non-scoreable user/human turn if requested, preserving original indices.
    kept_pairs: list[tuple[int, dict[str, Any]]] = []
    prompt_str = str(prompt or "").strip()
    for orig_idx, st in enumerate(steps):
        ag_raw = str(st.get("agent") or st.get("role") or "Agent").strip()
        if drop_leading_user_step and orig_idx == 0 and not is_scoreable_agent(ag_raw):
            if not prompt_str:
                prompt_str = str(st.get("content") or "").strip()
            continue
        kept_pairs.append((orig_idx, st))

    if not kept_pairs:
        raise ValueError("Agentic trace has zero steps after dropping leading user step")

    # Symmetrically drop trailing post-termination Orchestrator final-answer wrapper turn
    # (used only on trajectories-v2 train/val, never on OOD eval) so MIL cannot cheat off final-answer hedging.
    if drop_final_answer_turn and len(kept_pairs) >= 2:
        last_ag = canonicalize_agent(str(kept_pairs[-1][1].get("agent") or kept_pairs[-1][1].get("role") or ""))
        if last_ag == "Orchestrator":
            kept_pairs = kept_pairs[:-1]

    prompt_text = f"Task:\n{prompt_str}\n\nTrajectory:"
    prompt_ids: list[int] = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    prompt_cap = min(max_prompt_tokens, max(64, max_seq_len // 8))
    prompt_ids, prompt_trunc = _truncate_ids_head_tail(prompt_ids, prompt_cap, head_ratio, ellipsis_ids)
    if len(prompt_ids) == 0:
        prompt_ids = list(tokenizer.encode("Task:", add_special_tokens=False)) or [0]

    # Tokenize headers, action segments, status segments, and tool-output tails separately so
    # truncation always preserves the agent's action tokens first.
    header_ids_list: list[list[int]] = []
    action_ids_list: list[list[int]] = []
    status_extra_ids_list: list[list[int]] = []
    tool_tail_ids_list: list[list[int]] = []
    role_caps: list[int] = []
    orig_indices: list[int] = []
    sc_mask: list[bool] = []

    for pos_idx, (orig_idx, st) in enumerate(kept_pairs):
        ag_raw = str(st.get("agent") or st.get("role") or "Agent").strip()
        ag_disp = canonicalize_agent(ag_raw) if use_canonical_agents else ag_raw
        content = str(st.get("content") or "").strip()
        if strip_terminate:
            content = strip_termination_boilerplate(content)

        # Always use sequential 1-based step numbering when dropping leading user step so
        # trajectories-v2, Who&When HC, TraceElephant M1, and MP-Bench have matching headers.
        disp_step_idx = (pos_idx + 1) if drop_leading_user_step else int(st.get("index", pos_idx))
        hdr_prefix = "\n\n" if pos_idx > 0 else "\n"
        hdr_ids = list(tokenizer.encode(f"{hdr_prefix}[Step {disp_step_idx} | {ag_disp}]\n", add_special_tokens=False))

        sp = split_action_and_tool_output(ag_disp, content)
        a_end = sp.action_char_end
        s_end = sp.action_plus_status_char_end
        a_txt = content[:a_end]
        s_extra_txt = content[a_end:s_end]
        tail_txt = content[s_end:]

        a_ids = list(tokenizer.encode(a_txt, add_special_tokens=False)) if a_txt else []
        s_extra_ids = list(tokenizer.encode(s_extra_txt, add_special_tokens=False)) if s_extra_txt else []
        tail_ids = list(tokenizer.encode(tail_txt, add_special_tokens=False)) if tail_txt else []

        cap = int(obs_max_tokens) if _is_obs_agent(ag_disp, obs_set) else int(reason_max_tokens)
        header_ids_list.append(hdr_ids)
        action_ids_list.append(a_ids)
        status_extra_ids_list.append(s_extra_ids)
        tool_tail_ids_list.append(tail_ids)
        role_caps.append(cap)
        orig_indices.append(orig_idx)
        sc_mask.append(is_scoreable_agent(ag_raw))

    def _cap_step_segments(
        a_ids: list[int],
        s_ids: list[int],
        t_ids: list[int],
        cap: int,
    ) -> tuple[list[int], int, int, bool]:
        """Cap combined (action + status + tool_tail) to <= cap while preserving action tokens first.

        Returns (combined_ids, n_action_tokens, n_action_plus_status_tokens, was_truncated).
        """
        tot = len(a_ids) + len(s_ids) + len(t_ids)
        if tot <= cap:
            return a_ids + s_ids + t_ids, len(a_ids), len(a_ids) + len(s_ids), False

        # Pure action step (no tool output): standard head+tail truncation
        if not s_ids and not t_ids:
            a_tr, _ = _truncate_ids_head_tail(a_ids, cap, head_ratio, ellipsis_ids)
            return a_tr, len(a_tr), len(a_tr), True

        # Mixed action + tool output: protect action tokens up to 50% of cap, then status up to 20%,
        # then allocate remaining budget to head+tail of tool output.
        a_budget = min(len(a_ids), max(8, cap // 2))
        a_kept, _ = _truncate_ids_head_tail(a_ids, a_budget, head_ratio, ellipsis_ids) if len(a_ids) > a_budget else (a_ids, False)
        rem = max(0, cap - len(a_kept))

        s_budget = min(len(s_ids), max(0, min(rem, max(8, cap // 4)))) if s_ids and rem > 0 else 0
        s_kept = s_ids[:s_budget] if s_budget > 0 else []
        rem = max(0, cap - len(a_kept) - len(s_kept))

        if t_ids and rem > 0:
            t_kept, _ = _truncate_ids_head_tail(t_ids, rem, head_ratio, ellipsis_ids)
        else:
            t_kept = []

        comb = a_kept + s_kept + t_kept
        return comb, len(a_kept), len(a_kept) + len(s_kept), True

    any_truncated = bool(prompt_trunc)
    capped_contents: list[list[int]] = []
    capped_a_lens: list[int] = []
    capped_s_lens: list[int] = []

    for a_ids, s_ids, t_ids, cap in zip(action_ids_list, status_extra_ids_list, tool_tail_ids_list, role_caps):
        comb, n_a, n_s, was_tr = _cap_step_segments(a_ids, s_ids, t_ids, cap)
        capped_contents.append(comb)
        capped_a_lens.append(n_a)
        capped_s_lens.append(n_s)
        any_truncated = any_truncated or was_tr

    # Dynamic proportional shrink if total exceeds max_seq_len so zero steps are ever dropped.
    header_total = sum(len(h) for h in header_ids_list)
    content_total = sum(len(c) for c in capped_contents)
    avail_for_content = max_seq_len - eos_reserve - len(prompt_ids) - header_total

    if dynamic_shrink_to_fit and content_total > avail_for_content:
        any_truncated = True
        if avail_for_content <= len(kept_pairs) * 4:
            min_c = max(1, avail_for_content // max(1, len(kept_pairs)))
            new_c: list[list[int]] = []
            new_a: list[int] = []
            new_s: list[int] = []
            for comb, n_a, n_s in zip(capped_contents, capped_a_lens, capped_s_lens):
                c_tr = comb[:min_c]
                new_c.append(c_tr)
                new_a.append(min(n_a, len(c_tr)))
                new_s.append(min(n_s, len(c_tr)))
            capped_contents, capped_a_lens, capped_s_lens = new_c, new_a, new_s
        else:
            lo, hi = 0.0, 1.0
            lens_c = [len(c) for c in capped_contents]
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                tot = sum(min(ln, max(8, int(ln * mid))) for ln in lens_c)
                if tot <= avail_for_content:
                    lo = mid
                else:
                    hi = mid
            new_c = []
            new_a = []
            new_s = []
            for a_ids, s_ids, t_ids, comb in zip(action_ids_list, status_extra_ids_list, tool_tail_ids_list, capped_contents):
                target = min(len(comb), max(8, int(len(comb) * lo)))
                c_tr, n_a, n_s, _ = _cap_step_segments(a_ids, s_ids, t_ids, target)
                new_c.append(c_tr)
                new_a.append(n_a)
                new_s.append(n_s)
            capped_contents, capped_a_lens, capped_s_lens = new_c, new_a, new_s

    input_ids: list[int] = list(prompt_ids)
    prompt_len = len(prompt_ids)
    step_spans: list[tuple[int, int]] = []
    action_spans: list[tuple[int, int]] = []
    action_status_spans: list[tuple[int, int]] = []

    for hdr_ids, c_ids, n_a, n_s in zip(header_ids_list, capped_contents, capped_a_lens, capped_s_lens):
        start = len(input_ids)
        hdr_end = start + len(hdr_ids)
        step_ids = hdr_ids + c_ids
        if not step_ids:
            step_spans.append((start, start))
            action_spans.append((start, start))
            action_status_spans.append((start, start))
            continue
        if len(input_ids) + len(step_ids) > max_seq_len - eos_reserve:
            rem = max(0, max_seq_len - eos_reserve - len(input_ids))
            if rem <= 0:
                any_truncated = True
                step_spans.append((len(input_ids), len(input_ids)))
                action_spans.append((len(input_ids), len(input_ids)))
                action_status_spans.append((len(input_ids), len(input_ids)))
                continue
            step_ids = step_ids[:rem]
            any_truncated = True

        input_ids.extend(step_ids)
        end = len(input_ids)
        step_spans.append((start, end))

        # Action span covers the content's action tokens (falling back to full step if empty/clipped).
        if n_a > 0 and hdr_end < end:
            a_s = hdr_end
            a_e = min(end, hdr_end + n_a)
        else:
            a_s, a_e = start, end

        if n_s > 0 and hdr_end < end:
            s_s = hdr_end
            s_e = min(end, hdr_end + n_s)
        else:
            s_s, s_e = a_s, a_e

        action_spans.append((a_s, max(a_s + 1, a_e) if end > start else start))
        action_status_spans.append((s_s, max(s_s + 1, s_e) if end > start else start))

    if append_eos and eos_id is not None and len(input_ids) < max_seq_len:
        input_ids.append(int(eos_id))

    return AgenticEncodedTrace(
        input_ids=input_ids,
        prompt_len=prompt_len,
        step_spans=step_spans,
        action_spans=action_spans,
        action_status_spans=action_status_spans,
        orig_step_indices=orig_indices,
        scoreable_mask=sc_mask,
        truncated=any_truncated,
    )
