"""Unified dataset loader for full Who&When (WW-HC, WW-AG) and full TraceElephant (TE-M1, TE-Cap).

Inputs
    split          one of 'ww_hc', 'ww_ag', 'te_m1', 'te_cap'
    data_root      root directory containing Who&When and TraceElephant benchmarks
    trace_format   'unified' (default lossless aligned format with TE env-obs diffs)
                   or 'raw_output_only' (ReCast-compatible output-only TE + raw WW)
    ocr_cache      optional JSON file mapping image keys to precomputed OCR strings
    max_obs_chars  head+tail cap for appended TE environment observations (0 = unlimited)

Outputs
    load_split     returns list[TraceRecord] (dict-compatible records) with exact
                   orig_step_map[local_idx] -> orig_step_idx (0-based index in raw trace)
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from .common import truncate_head_tail

logger = logging.getLogger(__name__)

ALL_SPLITS: tuple[str, ...] = ("ww_hc", "ww_ag", "te_m1", "te_cap")
TRACE_FORMATS: tuple[str, ...] = ("unified", "raw_output_only")

# ReCast excludes 14.json and 59.json from WW-AG due to agent/step misalignment in upstream labels.
RECAST_WW_AG_EXCLUDED: frozenset[str] = frozenset({"14", "59"})

_HARNESS_FOOTER_RE = re.compile(
    r"(?:\n|^)\s*(?:SCENARIO\.PY\s+COMPLETE|SCENARIO\.PY\s+RUNTIME:|RUN\.SH\s+COMPLETE)[^\n]*!#!#[^\n]*",
    re.IGNORECASE,
)
_PYTHON_WARN_RE = re.compile(
    r"(?:\n|^)\s*/usr/local/lib/python[^\n]*autogen_magentic_one[^\n]*UserWarning:[^\n]*(?:\n\s*response\s*=\s*await[^\n]*)?",
    re.IGNORECASE,
)
_TRAILING_TERMINATE_RE = re.compile(r"(?:\s*\bTERMINATE\b\s*\.?\s*)+$", re.IGNORECASE)
_WS_BBOX_PROMPT_DELIM = "Consider the following screenshot of the page."


class TraceRecord(dict):
    """Dictionary-compatible normalized trajectory record with exact original step mapping."""


def _sort_key_numeric(path: Path) -> tuple[int, str]:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return (int(digits) if digits else 0, path.name)


def _strip_harness_footers(text: str) -> str:
    return _HARNESS_FOOTER_RE.sub("", str(text or "")).strip()


def _strip_python_warnings(text: str) -> str:
    return _PYTHON_WARN_RE.sub("", str(text or "")).strip()


def _strip_trailing_terminate(text: str) -> str:
    s = str(text or "")
    cleaned = _TRAILING_TERMINATE_RE.sub("", s).rstrip()
    return cleaned if cleaned else s.strip()


def _is_wwhc_filler(role: str, content: str) -> bool:
    """Deterministic AutoGen v0.2 speaker-routing / termination filler absent in v0.4."""
    txt = str(content or "").strip()
    ag = str(role or "").strip().lower()
    return (txt.startswith("Next speaker ") and len(txt) < 80) or ("termination condition" in ag)


def _canonical_m1_role(agent: str) -> str:
    """Canonical Magentic-One role names without overwriting distinct worker roles."""
    raw = str(agent or "Agent").strip()
    low = raw.lower()
    if low in ("user", "human"):
        return "user"
    if "orchestrator" in low:
        return "Orchestrator"
    if "websurfer" in low or "web_surfer" in low:
        return "WebSurfer"
    if "filesurfer" in low or "file_surfer" in low:
        return "FileSurfer"
    if low == "assistant" or "coder" in low:
        return "Coder"
    if "terminal" in low or "executor" in low:
        return "ComputerTerminal"
    return raw


def _normalize_wwhc_websurfer(role: str, text: str) -> str:
    txt = str(text or "")
    if role == "WebSurfer":
        txt = re.sub(r"into '0 characters out of \d+'\.?\s*", "into the browser search bar.\n\n", txt)
        txt = re.sub(r"\s*Here is a screenshot of\s*", "\n\nThe web browser is open to the page ", txt)
    return txt


def _render_te_toolcall(fn_name: str, args_obj: dict[str, Any]) -> str:
    rsn = str(args_obj.get("reasoning") or "").strip()
    suffix = f" ({rsn})" if rsn else ""
    fn = fn_name.lower()
    if fn == "web_search":
        return f"I typed '{str(args_obj.get('query') or '').strip()}' into the browser search bar.{suffix}"
    if fn == "click":
        return f"I clicked element {args_obj.get('target_id', '')}.{suffix}"
    if fn == "scroll_down":
        return f"I scrolled down one page in the browser.{suffix}"
    if fn == "scroll_up":
        return f"I scrolled up one page in the browser.{suffix}"
    if fn == "visit_url":
        return f"I visited the URL '{str(args_obj.get('url') or '').strip()}'.{suffix}"
    if fn == "input_text":
        txt = str(args_obj.get("text") or args_obj.get("input_text") or "").strip()
        return f"I typed '{txt}' into input field {args_obj.get('input_field_id', '')}.{suffix}"
    if fn == "open_path":
        return f"I opened the file '{str(args_obj.get('path') or '').strip()}'.{suffix}"
    if fn == "summarize_page":
        return f"I summarized the current webpage.{suffix}"
    if fn == "answer_question":
        return f"I answered the question '{str(args_obj.get('question') or '').strip()}' from the current page.{suffix}"
    if fn == "find_on_page_ctrl_f":
        return f"I searched the page for '{str(args_obj.get('search_string') or '').strip()}'.{suffix}"
    if fn == "history_back":
        return f"I went back one page in the browser.{suffix}"
    if fn == "hover":
        return f"I hovered over element {args_obj.get('target_id', '')}.{suffix}"
    return f"I executed {fn_name}({json.dumps(args_obj, ensure_ascii=False)})."


def _render_tool_calls_list(tool_calls: list[dict[str, Any]]) -> list[str]:
    rendered: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        fn_block = call.get("function")
        if not isinstance(fn_block, dict):
            continue
        raw_args = fn_block.get("arguments") or "{}"
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except json.JSONDecodeError:
                args_obj = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        rendered.append(_render_te_toolcall(str(fn_block.get("name") or ""), args_obj))
    return rendered


def _format_te_output_raw(step: dict[str, Any]) -> str:
    """ReCast-compatible output-only serialization of one TraceElephant step."""
    out = step.get("output") or {}
    choices = out.get("choices") or [{}]
    msg = (choices[0] or {}).get("message") or {} if choices else {}
    parts: list[str] = []
    if msg.get("content"):
        parts.append(str(msg["content"]))
    if msg.get("tool_calls"):
        parts.append("ToolCalls: " + json.dumps(msg["tool_calls"], ensure_ascii=False))
    if step.get("tool_logs"):
        parts.append("ToolLogs: " + json.dumps(step["tool_logs"], ensure_ascii=False))
    return "\n".join(parts).strip()


def _format_te_output_unified(step: dict[str, Any]) -> str:
    """Clean unified serialization of one TraceElephant step's own output (before env diff)."""
    out = step.get("output") or {}
    choices = out.get("choices") or [{}]
    msg = (choices[0] or {}).get("message") or {} if choices else {}
    parts: list[str] = []
    content = str(msg.get("content") or "").strip()
    if content:
        content = _strip_python_warnings(_strip_harness_footers(content))
        parts.append(content)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        rendered = _render_tool_calls_list(tool_calls)
        if rendered:
            parts.extend(rendered)
        else:
            parts.append("ToolCalls: " + json.dumps(tool_calls, ensure_ascii=False))
    return "\n".join(p for p in parts if p).strip()


def _lookup_ocr(ocr_cache: dict[str, str], trace_id: str, run_id: str, image_file: str) -> str | None:
    if not ocr_cache:
        return None
    for key in (
        f"{trace_id}/{image_file}",
        f"{run_id}/{image_file}",
        f"{trace_id}:{image_file}",
        image_file,
    ):
        val = ocr_cache.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def _render_te_m1_message_content(
    content: Any,
    *,
    ocr_cache: dict[str, str],
    trace_id: str,
    run_id: str,
) -> tuple[str, str]:
    """Extract clean viewport/observation text + optional OCR from a TE-M1 input message.

    Returns (rendered_text, dedup_signature). Strips WebSurfer's interactive bounding-box
    selector prompt tail while keeping the visible viewport text.
    """
    text_parts: list[str] = []
    image_notes: list[str] = []

    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "").lower()
            if itype == "text":
                txt = str(item.get("text") or "").strip()
                if _WS_BBOX_PROMPT_DELIM in txt:
                    txt = txt.split(_WS_BBOX_PROMPT_DELIM, 1)[0].strip()
                if txt:
                    text_parts.append(txt)
            elif itype in ("image", "image_url"):
                img_ref = str(item.get("image_file") or item.get("url") or "screenshot").strip()
                ocr = _lookup_ocr(ocr_cache, trace_id, run_id, img_ref)
                if ocr:
                    image_notes.append(f"[Screenshot OCR ({img_ref})]:\n{ocr}")
                else:
                    image_notes.append(f"[Screenshot: {img_ref}]")
    else:
        txt = str(content or "").strip()
        if _WS_BBOX_PROMPT_DELIM in txt:
            txt = txt.split(_WS_BBOX_PROMPT_DELIM, 1)[0].strip()
        if txt:
            text_parts.append(txt)

    core_text = "\n".join(text_parts).strip()
    # Signature keys on the core textual observation (ignoring screenshot step filenames that repeat the same viewport).
    sig_source = re.sub(r"\s+", " ", core_text).strip()
    if not sig_source and image_notes:
        sig_source = " ".join(image_notes)
    sig = hashlib.sha1(sig_source.encode("utf-8")).hexdigest() if sig_source else ""
    combined = "\n".join([p for p in [core_text, *image_notes] if p]).strip()
    return combined, sig


def _extract_te_m1_obs_diff(
    next_step: dict[str, Any],
    seen_obs: set[str],
    *,
    step_role: str,
    ocr_cache: dict[str, str],
    trace_id: str,
    run_id: str,
    max_obs_chars: int,
) -> str:
    """Extract immediate unseen role-matched post-action env observation from step[t+1]['input']['messages'].

    Matches StandardizeV2:
    - WebSurfer action -> last non-pre-action WebSurfer msg (skips 'Your web browser is open...' prompts)
    - FileSurfer action -> last FileSurfer msg
    - Coder / Orchestrator -> last ComputerTerminal stdout
    """
    allowed_roles: tuple[str, ...] = (
        ("WebSurfer",)
        if step_role == "WebSurfer"
        else ("FileSurfer",)
        if step_role == "FileSurfer"
        else ("ComputerTerminal",)
        if step_role in ("Coder", "Orchestrator")
        else ()
    )
    if not allowed_roles:
        return ""
    msgs = (next_step.get("input") or {}).get("messages") or []
    cands: list[tuple[str, dict[str, Any]]] = []
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        mrole = str(msg.get("role") or "").strip()
        if mrole not in allowed_roles:
            continue
        if mrole == "WebSurfer":
            c = msg.get("content")
            if isinstance(c, list):
                first_txt = " ".join(
                    str(x.get("text") or "") for x in c if isinstance(x, dict) and str(x.get("type") or "").lower() == "text"
                ).strip()
            else:
                first_txt = str(c or "").strip()
            if first_txt.startswith("Your web browser is open"):
                continue
        cands.append((mrole, msg))
    if not cands:
        return ""
    mrole, last_msg = cands[-1]
    rendered, sig = _render_te_m1_message_content(
        last_msg.get("content"),
        ocr_cache=ocr_cache,
        trace_id=trace_id,
        run_id=run_id,
    )
    if not rendered or not sig or sig in seen_obs:
        return ""
    seen_obs.add(sig)
    rendered = _strip_python_warnings(_strip_harness_footers(rendered))
    if max_obs_chars > 0:
        rendered = truncate_head_tail(rendered, max_obs_chars)
    return f"[Environment Observation ({mrole})]:\n{rendered}"


def _extract_te_cap_obs_diff(
    next_step: dict[str, Any],
    seen_obs: set[str],
    *,
    max_obs_chars: int,
) -> str:
    """Extract immediate unseen Computer_terminal stdout from step[t+1]['input']['messages']."""
    msgs = (next_step.get("input") or {}).get("messages") or []
    new_chunks: list[str] = []
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        name = str(msg.get("name") or "").strip()
        role = str(msg.get("role") or "").strip()
        if name != "Computer_terminal" and role != "Computer_terminal":
            continue
        stdout = _strip_harness_footers(str(msg.get("content") or "").strip())
        if not stdout:
            continue
        sig = hashlib.sha1(stdout.encode("utf-8")).hexdigest()
        if sig in seen_obs:
            continue
        seen_obs.add(sig)
        if max_obs_chars > 0:
            stdout = truncate_head_tail(stdout, max_obs_chars)
        new_chunks.append(f"[Computer_terminal Observation]:\n{stdout}")
    return "\n\n".join(new_chunks)


def _resolve_ww_dir(data_root: Path, subdir_name: str) -> Path:
    candidates = [
        data_root / "Who&When" / subdir_name,
        data_root / "who_and_when" / "Who&When" / subdir_name,
        data_root / "who_and_when" / subdir_name,
        data_root / subdir_name,
        data_root / "ww" / subdir_name.lower(),
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find Who&When {subdir_name!r} under {data_root}. Checked: {searched}")


def _resolve_te_group_dir(data_root: Path, group_name: str) -> Path:
    candidates = [
        data_root / "TraceElephant" / group_name,
        data_root / "TraceElephant" / "data" / group_name,
        data_root / "TraceElephant" / "extracted" / "data" / group_name,
        data_root / "traceelephant" / "extracted" / "data" / group_name,
        data_root / "traceelephant" / "data" / group_name,
        data_root / "traceelephant" / group_name,
        data_root / group_name,
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find TraceElephant {group_name!r} under {data_root}. Checked: {searched}")


def _load_ocr_cache(ocr_cache_path: str | Path | None) -> dict[str, str]:
    if not ocr_cache_path:
        return {}
    p = Path(ocr_cache_path)
    if not p.is_file():
        raise FileNotFoundError(f"OCR cache file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"OCR cache must be a JSON object mapping image keys to OCR text: {p}")
    return {str(k): str(v) for k, v in data.items()}


def _load_who_and_when(
    data_root: Path,
    split: str,
    *,
    trace_format: str,
) -> list[TraceRecord]:
    is_hc = split == "ww_hc"
    subdir_name = "Hand-Crafted" if is_hc else "Algorithm-Generated"
    split_dir = _resolve_ww_dir(data_root, subdir_name)

    records: list[TraceRecord] = []
    for fp in sorted(split_dir.glob("*.json"), key=_sort_key_numeric):
        raw = json.loads(fp.read_text(encoding="utf-8"))
        raw_hist = raw.get("history") or []
        if not raw_hist:
            continue

        gold_step = int(str(raw["mistake_step"]).strip())
        gold_agent = str(raw.get("mistake_agent") or "").strip()
        ground_truth = str(raw.get("ground_truth") or raw.get("groundtruth") or "").strip()
        question = str(raw.get("question") or "").strip()
        question_id = str(raw.get("question_ID") or raw.get("question_id") or fp.stem)

        history: list[dict[str, Any]] = []
        orig_step_map: list[int] = []

        for orig_idx, entry in enumerate(raw_hist):
            # In WW-AG, the true agent identity lives in `name` while `role` is generic ("assistant"/"user").
            if is_hc:
                raw_agent = str(entry.get("role") or entry.get("name") or "Unknown Agent").strip()
            else:
                raw_agent = str(entry.get("name") or entry.get("role") or "Unknown Agent").strip()
            raw_content = str(entry.get("content") or "")

            if trace_format == "unified":
                if is_hc and _is_wwhc_filler(raw_agent, raw_content):
                    continue
                role = _canonical_m1_role(raw_agent) if is_hc else raw_agent
                content = _strip_python_warnings(_strip_harness_footers(raw_content))
                if is_hc:
                    content = _normalize_wwhc_websurfer(role, content)
                else:
                    content = _strip_trailing_terminate(content)
            else:
                role = raw_agent
                content = raw_content

            history.append(
                {
                    "role": role,
                    "content": content,
                    "orig_step_idx": orig_idx,
                }
            )
            orig_step_map.append(orig_idx)

        if not history:
            continue

        records.append(
            TraceRecord(
                id=fp.stem,
                split=split,
                source_group=subdir_name,
                filename=fp.name,
                question_id=question_id,
                question=question,
                ground_truth=ground_truth,
                history=history,
                orig_step_map=orig_step_map,
                raw_num_steps=len(raw_hist),
                gold_step=gold_step,
                gold_step_raw_id=gold_step,
                gold_agent=gold_agent,
                trace_format=trace_format,
                recast_excluded=(split == "ww_ag" and fp.stem in RECAST_WW_AG_EXCLUDED),
            )
        )
    return records


def _load_traceelephant(
    data_root: Path,
    split: str,
    *,
    trace_format: str,
    ocr_cache: dict[str, str],
    max_obs_chars: int,
) -> list[TraceRecord]:
    if split == "te_m1":
        groups = ("magentic-runs-gaia", "magentic-runs-assistant-bench")
        is_m1 = True
    elif split == "te_cap":
        groups = ("captain-runs-gaia", "captain-runs-assistantbench")
        is_m1 = False
    else:
        raise ValueError(f"Unsupported TraceElephant split: {split!r}")

    records: list[TraceRecord] = []
    for group in groups:
        gdir = _resolve_te_group_dir(data_root, group)
        for rdir in sorted([p for p in gdir.iterdir() if p.is_dir()], key=lambda p: p.name):
            meta_path = rdir / "trace_metadata.json"
            steps_path = rdir / "step_records.json"
            if not meta_path.is_file() or not steps_path.is_file():
                logger.warning("[%s] Skipping %s/%s: missing metadata or step_records", split, group, rdir.name)
                continue

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw_steps = json.loads(steps_path.read_text(encoding="utf-8"))
            raw_ms = meta.get("mistake_step")
            m = re.search(r"\d+", str(raw_ms or ""))
            if not m:
                logger.warning(
                    "[%s] Skipping invalid TraceElephant trace %s/%s (mistake_step=%r)",
                    split,
                    group,
                    rdir.name,
                    raw_ms,
                )
                continue

            ms_step_id = int(m.group(0))
            step_ids = [int(st["step_id"]) for st in raw_steps]
            if ms_step_id not in step_ids:
                logger.warning(
                    "[%s] Skipping %s/%s: mistake_step=%d not in step_ids",
                    split,
                    group,
                    rdir.name,
                    ms_step_id,
                )
                continue

            gold_step_0based = step_ids.index(ms_step_id)
            gold_agent = str(meta.get("mistake_agent") or "").strip()
            ground_truth = str(meta.get("ground_truth") or meta.get("groundtruth") or "").strip()
            question = str(meta.get("task_instruction") or meta.get("question") or "").strip()
            trace_id = f"{group}__{rdir.name}"
            run_id = str(meta.get("run_id") or rdir.name)

            history: list[dict[str, Any]] = []
            orig_step_map: list[int] = []
            seen_obs: set[str] = set()

            for idx, st in enumerate(raw_steps):
                raw_agent = str(st.get("agent_name") or "Agent").strip()
                if trace_format == "unified":
                    role = _canonical_m1_role(raw_agent) if is_m1 else raw_agent
                    body = _format_te_output_unified(st)
                    if idx + 1 < len(raw_steps):
                        if is_m1:
                            # TE-M1 sometimes logs Orchestrator progress-ledger JSON under agent_name='WebSurfer'
                            eff_role = (
                                "Orchestrator"
                                if (body.lstrip().startswith("{") and '"instruction_or_question"' in body[:300])
                                else role
                            )
                            obs = _extract_te_m1_obs_diff(
                                raw_steps[idx + 1],
                                seen_obs,
                                step_role=eff_role,
                                ocr_cache=ocr_cache,
                                trace_id=trace_id,
                                run_id=run_id,
                                max_obs_chars=max_obs_chars,
                            )
                        else:
                            obs = _extract_te_cap_obs_diff(
                                raw_steps[idx + 1],
                                seen_obs,
                                max_obs_chars=max_obs_chars,
                            )
                        if obs:
                            body = f"{body}\n\n{obs}" if body else obs
                else:
                    role = raw_agent
                    body = _format_te_output_raw(st)

                history.append(
                    {
                        "role": role,
                        "content": body,
                        "orig_step_idx": idx,
                        "orig_step_id": int(st["step_id"]),
                    }
                )
                orig_step_map.append(idx)

            records.append(
                TraceRecord(
                    id=trace_id,
                    split=split,
                    source_group=group,
                    filename=rdir.name,
                    question_id=str(meta.get("task_id") or rdir.name),
                    question=question,
                    ground_truth=ground_truth,
                    history=history,
                    orig_step_map=orig_step_map,
                    raw_num_steps=len(raw_steps),
                    gold_step=gold_step_0based,
                    gold_step_raw_id=ms_step_id,
                    gold_agent=gold_agent,
                    trace_format=trace_format,
                    recast_excluded=False,
                )
            )
    return records


def load_split(
    split: str,
    data_root: str | Path,
    *,
    trace_format: str = "unified",
    ocr_cache_path: str | Path | None = None,
    max_obs_chars: int = 12000,
    limit: int | None = None,
) -> list[TraceRecord]:
    """Load one official benchmark split into method-ready records with exact step index maps."""
    if split not in ALL_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {ALL_SPLITS}")
    if trace_format not in TRACE_FORMATS:
        raise ValueError(f"Unknown trace_format {trace_format!r}; expected one of {TRACE_FORMATS}")

    root = Path(data_root)
    if split in ("ww_hc", "ww_ag"):
        records = _load_who_and_when(root, split, trace_format=trace_format)
    else:
        ocr_cache = _load_ocr_cache(ocr_cache_path)
        records = _load_traceelephant(
            root,
            split,
            trace_format=trace_format,
            ocr_cache=ocr_cache,
            max_obs_chars=max_obs_chars,
        )

    if limit is not None and limit > 0:
        records = records[:limit]
    return records
