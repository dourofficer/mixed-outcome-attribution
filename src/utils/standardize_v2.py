"""Unified lossless StandardizeV2 formatting, Captain dual-view rendering, and z_t health evaluation
for Campaign C010 across full Who&When (WW-HC, WW-AG) and full TraceElephant (TE-M1, TE-Cap).

Inputs
    data_root        path to attribution benchmarks (Who&When + TraceElephant)
    ocr_cache_path   JSON mapping '<trace_id>/images/<file>.png' -> RapidOCR text (TE-M1)
    raw traces       Magentic-One / Captain-Agent benchmark files or trajectories-v3 rollout dirs
    per-trace logits z_t [T] (and optional prompt-prior z_0) per trajectory

Outputs
    load_all_eval_splits_v2(...)       loads ww_hc (58), ww_ag (126 / recast 124), te_m1 (90), te_cap (85)
    standardize_m1_train_trace(...)    applies identical StandardizeV2 hygiene to trajectories-v3-m1
    render_captain_dual_views(...)     renders both WW-AG (messages.jsonl) and TE-Cap (llm_calls/*.json) views
    compute_readout_scores_v2(...)     computes all readouts (incl. prompt-anchored logit_drop_z0)
    evaluate_predictions_v2(...)       Top-1/3/5/Within-1/MRR + health metrics (pred_last, bounce, step-conc, role-gap)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.utils.magentic_align import (
    canonical_m1_role,
    is_wwhc_filler,
    normalize_te_toolcalls,
    normalize_wwhc_ws_l3,
    strip_harness_footers,
    unwrap_te_instruction_json,
)

# ---- Canonical constants matching trajectories-v3 (../multi-step-synthetic/src/utils/{ocr,shortcut_gate}.py)

WW_OCR_PREFIX = "Automatic OCR of the page screenshot has detected the following text:"
MAX_OCR_CHARS = 4000
RECAST_WW_AG_EXCLUDED: frozenset[str] = frozenset({"14", "59"})
ALL_EVAL_SPLITS: tuple[str, ...] = ("ww_hc", "ww_ag", "te_m1", "te_cap")

_INLINE_BASE64_RE = re.compile(r"data:image/[a-zA-Z0-9.+_-]+;base64,[A-Za-z0-9+/=]+", re.IGNORECASE)
_TRAILING_TERMINATE_RE = re.compile(r"(?:\s*\bTERMINATE\b\s*\.?\s*)+$", re.IGNORECASE)
_EXTRA_FOOTER_RE = re.compile(r"\[CaptainRunner\]\s*Finished\s+\d+\s+task\.?", re.IGNORECASE)
_ANSWER_REASON_HDR_RE = re.compile(r"(?m)^[ \t]*##[ \t]*(?:ANSWER|REASON)[ \t]*$", re.IGNORECASE)
_HOST_WORK_PATH_RE = re.compile(r"/local/thanhdo/(?:m1_work|captain_work)/[^/\s'\"`]+", re.IGNORECASE)
_WEBPAGE_META_RE = re.compile(
    r"\n?The following metadata was extracted from the webpage:\s*\n.*?"
    r"(?=\nHere is a screenshot|\n" + re.escape(WW_OCR_PREFIX) + r"|\nThe web browser is open|\Z)",
    re.DOTALL,
)
_DOM_VIEWPORT_RE = re.compile(
    r"\n?The following text is visible in the viewport:\s*\n.*?"
    r"(?=\nThe following metadata was extracted|\nHere is a screenshot|\n" + re.escape(WW_OCR_PREFIX) + r"|\Z)",
    re.DOTALL,
)
_WS_BBOX_PROMPT_DELIM = "Consider the following screenshot of the page."
_ENV_ACTION_LINE_RE = re.compile(
    r"^I (?:clicked|typed|scrolled|visited|went back|hovered|opened|summarized|answered|searched)\b",
    re.IGNORECASE,
)
_CAP_SPEAKER_SEL_RE = re.compile(r"^[A-Za-z0-9_ -]{2,48}$")
_CAP_CONV_TERM_RE = re.compile(
    r"(?:^|\n)Computer_terminal:\s*\n?(exitcode:.*?)(?=\n[A-Z][A-Za-z0-9_ ]+:\s|\Z)",
    re.DOTALL,
)


# ==================== A. Global Hygiene Helpers ====================


def strip_inline_base64(text: str) -> str:
    s = str(text or "")
    if "base64," not in s.lower():
        return s
    return _INLINE_BASE64_RE.sub("<data:image_omitted>", s)


def strip_trailing_terminate(text: str) -> str:
    s = str(text or "")
    if "terminate" not in s.lower():
        return s.strip()
    cleaned = _TRAILING_TERMINATE_RE.sub("", s).rstrip()
    return cleaned if cleaned else s.strip()


def strip_answer_reason_headers(text: str) -> str:
    """Losslessly remove literal '## ANSWER' / '## REASON' markdown tags while keeping full content."""
    s = str(text or "")
    if "##" not in s:
        return s.strip()
    s = _ANSWER_REASON_HDR_RE.sub("", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def anonymize_host_paths(text: str) -> str:
    s = str(text or "")
    if "/local/thanhdo/" not in s.lower():
        return s
    return _HOST_WORK_PATH_RE.sub("/workspace", s)


def strip_webpage_metadata(text: str) -> str:
    s = str(text or "")
    if "The following metadata was extracted from the webpage:" not in s:
        return s.strip()
    cleaned = _WEBPAGE_META_RE.sub("\n", s)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def strip_duplicate_dom_viewport(text: str) -> str:
    """Remove duplicate DOM viewport text when a non-empty WW-HC OCR block is present."""
    if WW_OCR_PREFIX not in text or "(no text detected)" in text:
        return text
    cleaned = _DOM_VIEWPORT_RE.sub("\n", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def format_wwhc_ocr_block(ocr_text: str, *, max_chars: int = MAX_OCR_CHARS) -> str:
    cleaned = "\n".join(line.strip() for line in (ocr_text or "").splitlines() if line.strip())
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "\n...[truncated]"
    if not cleaned:
        cleaned = "(no text detected)"
    return f"{WW_OCR_PREFIX}\n{cleaned}\n<Image>"


def apply_global_hygiene(
    text: str,
    *,
    strip_metadata: bool = False,
    strip_headers: bool = True,
    strip_terminate: bool = True,
) -> str:
    s = strip_inline_base64(text)
    s = strip_harness_footers(s)
    if "CaptainRunner" in s or "captainrunner" in s.lower():
        s = _EXTRA_FOOTER_RE.sub("", s)
    if strip_metadata:
        s = strip_webpage_metadata(s)
    if strip_headers:
        s = strip_answer_reason_headers(s)
    s = anonymize_host_paths(s)
    if strip_terminate:
        s = strip_trailing_terminate(s)
    return s.strip()


# ==================== B. Shared Path & OCR Loaders ====================


def _sort_key_numeric(path: Path) -> tuple[int, str]:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return (int(digits) if digits else 0, path.name)


def load_ocr_cache(path: str | Path | None) -> dict[str, str]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"OCR cache not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"OCR cache must be a JSON object: {p}")
    return {str(k): str(v) for k, v in data.items()}


def _lookup_ocr(ocr_cache: dict[str, str], trace_id: str, run_id: str, img_ref: str) -> str | None:
    if not ocr_cache or not img_ref:
        return None
    base = Path(img_ref).name
    for key in (
        f"{trace_id}/{img_ref}",
        f"{trace_id}/images/{base}",
        f"{trace_id}/{base}",
        f"{run_id}/{img_ref}",
        f"{run_id}/images/{base}",
        f"{run_id}/{base}",
    ):
        if key in ocr_cache:
            return ocr_cache[key]
    return None


def _render_te_output_raw(step: dict[str, Any]) -> str:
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


def _extract_env_text_only(content: Any) -> str:
    """Extract only text items (no image/OCR) from a TE-M1 env message for image-invariant deduplication."""
    text_parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and str(item.get("type") or "").lower() == "text":
                txt = str(item.get("text") or "").strip()
                if _WS_BBOX_PROMPT_DELIM in txt:
                    txt = txt.split(_WS_BBOX_PROMPT_DELIM, 1)[0].strip()
                if txt:
                    text_parts.append(txt)
    else:
        txt = str(content or "").strip()
        if _WS_BBOX_PROMPT_DELIM in txt:
            txt = txt.split(_WS_BBOX_PROMPT_DELIM, 1)[0].strip()
        if txt:
            text_parts.append(txt)
    return "\n\n".join(text_parts).strip()


def _render_te_m1_env_msg(
    content: Any,
    *,
    ocr_cache: dict[str, str],
    trace_id: str,
    run_id: str,
) -> tuple[str, str, int, int]:
    """Render one TE-M1 environment message (WebSurfer/FileSurfer/ComputerTerminal) into trajectories-v3 style.

    Returns (rendered, image_invariant_sig, n_imgs, n_ocred). The signature is computed solely from the
    non-OCR text so that AutoGen stripping images from older turns in later history never looks like a new obs.
    """
    parts: list[str] = []
    text_only_parts: list[str] = []
    n_imgs, n_ocred = 0, 0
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
                    parts.append(txt)
                    text_only_parts.append(txt)
            elif itype in ("image", "image_url"):
                n_imgs += 1
                img_ref = str(item.get("image_file") or item.get("url") or "").strip()
                ocr_txt = _lookup_ocr(ocr_cache, trace_id, run_id, img_ref)
                if ocr_txt is not None:
                    n_ocred += 1
                    parts.append(format_wwhc_ocr_block(ocr_txt))
                else:
                    parts.append("<Image>")
    else:
        txt = str(content or "").strip()
        if _WS_BBOX_PROMPT_DELIM in txt:
            txt = txt.split(_WS_BBOX_PROMPT_DELIM, 1)[0].strip()
        if txt:
            parts.append(txt)
            text_only_parts.append(txt)

    rendered = "\n\n".join(p for p in parts if p).strip()
    if n_ocred > 0:
        rendered = strip_duplicate_dom_viewport(rendered)
    rendered = apply_global_hygiene(rendered, strip_metadata=True, strip_headers=True, strip_terminate=True)
    sig_base = apply_global_hygiene(
        "\n\n".join(text_only_parts), strip_metadata=True, strip_headers=True, strip_terminate=True
    )
    sig_src = re.sub(r"\s+", " ", sig_base or rendered).strip()
    sig = hashlib.sha1(sig_src.encode("utf-8")).hexdigest() if sig_src else ""
    return rendered, sig, n_imgs, n_ocred


def _dedup_te_m1_action_with_obs(action_body: str, obs_chunks: list[str]) -> str:
    """Avoid duplicating 'I clicked/typed...' when the attached env message starts with it, retaining (reasoning)."""
    if not obs_chunks:
        return action_body
    obs_text = "\n\n".join(obs_chunks)
    if not action_body:
        return obs_text
    if _ENV_ACTION_LINE_RE.match(action_body.strip()) and _ENV_ACTION_LINE_RE.match(obs_chunks[0].strip()):
        reasons = re.findall(r"\(([^()]{8,})\)\s*$", action_body, flags=re.M)
        if reasons:
            return "Reasoning: " + " | ".join(r.strip() for r in reasons) + "\n\n" + obs_text
        return obs_text
    return f"{action_body}\n\n{obs_text}"


def _is_captain_speaker_select(text: str) -> bool:
    s = str(text or "").strip()
    return bool(s) and len(s) <= 64 and "\n" not in s and bool(_CAP_SPEAKER_SEL_RE.match(s))


def _canonicalize_speaker_select(text: str) -> str:
    s = str(text or "").strip()
    if s.startswith("Select next speaker:"):
        return s
    return f"Select next speaker: {s}"


# ==================== C. Official Benchmark Loaders (StandardizeV2) ====================


def load_ww_hc_v2(data_root: str | Path, *, unified: bool = True) -> list[dict[str, Any]]:
    d = Path(data_root) / "who_and_when/Who&When/Hand-Crafted"
    if not d.is_dir():
        d = Path(data_root) / "Who&When/Hand-Crafted"
    rows: list[dict[str, Any]] = []
    for fp in sorted(d.glob("*.json"), key=_sort_key_numeric):
        raw = json.loads(fp.read_text(encoding="utf-8"))
        hist = raw.get("history") or []
        gt_orig = int(str(raw["mistake_step"]).strip())
        steps: list[dict[str, Any]] = []
        omap: list[int] = []
        for idx, entry in enumerate(hist):
            raw_ag = str(entry.get("role") or entry.get("name") or "Agent").strip()
            raw_c = str(entry.get("content") or "")
            if unified:
                if is_wwhc_filler({"agent": raw_ag, "content": raw_c}):
                    continue
                role = canonical_m1_role(raw_ag)
                c = apply_global_hygiene(raw_c, strip_metadata=True, strip_headers=True, strip_terminate=True)
                c = normalize_wwhc_ws_l3(role, c)
                c = strip_duplicate_dom_viewport(c)
            else:
                role = raw_ag
                c = raw_c
            steps.append({"index": len(steps), "orig_idx": idx, "agent": role, "raw_agent": raw_ag, "content": c})
            omap.append(idx)
        gt_local = omap.index(gt_orig) if gt_orig in omap else -1
        rows.append(
            {
                "id": f"ww_hc_{fp.stem}",
                "split": "ww_hc",
                "system": "magentic_one",
                "prompt": str(raw.get("question") or "").strip(),
                "steps": steps,
                "orig_step_map": omap,
                "raw_num_steps": len(hist),
                "gt_orig": gt_orig,
                "gt_local": gt_local,
                "gt_agent": str(raw.get("mistake_agent") or "").strip(),
                "gt_reason": str(raw.get("mistake_reason") or "").strip(),
                "recast_excluded": False,
            }
        )
    return rows


def load_ww_ag_v2(data_root: str | Path, *, unified: bool = True) -> list[dict[str, Any]]:
    d = Path(data_root) / "who_and_when/Who&When/Algorithm-Generated"
    if not d.is_dir():
        d = Path(data_root) / "Who&When/Algorithm-Generated"
    rows: list[dict[str, Any]] = []
    for fp in sorted(d.glob("*.json"), key=_sort_key_numeric):
        raw = json.loads(fp.read_text(encoding="utf-8"))
        hist = raw.get("history") or []
        gt_orig = int(str(raw["mistake_step"]).strip())
        steps: list[dict[str, Any]] = []
        omap: list[int] = []
        for idx, entry in enumerate(hist):
            # Critical: WW-AG stores true agent identity in `name`, while `role` is generic 'user'/'assistant'.
            raw_ag = str(entry.get("name") or entry.get("role") or "Agent").strip()
            raw_c = str(entry.get("content") or "")
            c = apply_global_hygiene(raw_c, strip_metadata=False, strip_headers=True, strip_terminate=True) if unified else raw_c
            steps.append({"index": idx, "orig_idx": idx, "agent": raw_ag, "raw_agent": raw_ag, "content": c})
            omap.append(idx)
        rows.append(
            {
                "id": f"ww_ag_{fp.stem}",
                "split": "ww_ag",
                "system": "captain_agent",
                "prompt": str(raw.get("question") or "").strip(),
                "steps": steps,
                "orig_step_map": omap,
                "raw_num_steps": len(hist),
                "gt_orig": gt_orig,
                "gt_local": gt_orig,
                "gt_agent": str(raw.get("mistake_agent") or "").strip(),
                "gt_reason": str(raw.get("mistake_reason") or "").strip(),
                "recast_excluded": fp.stem in RECAST_WW_AG_EXCLUDED,
            }
        )
    return rows


def _resolve_te_dir(data_root: Path, group: str) -> Path:
    for cand in (
        data_root / "traceelephant/extracted/data" / group,
        data_root / "TraceElephant" / group,
        data_root / "traceelephant" / group,
    ):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"TraceElephant group {group!r} not found under {data_root}")


def _clean_json_strings_v2(obj: Any) -> Any:
    if isinstance(obj, str):
        return apply_global_hygiene(obj, strip_metadata=True, strip_headers=True, strip_terminate=True)
    if isinstance(obj, list):
        return [_clean_json_strings_v2(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clean_json_strings_v2(v) for k, v in obj.items()}
    return obj


def format_te_progress_ledger_json(text: str) -> tuple[str, bool]:
    """Losslessly preserve TraceElephant progress-ledger JSON as 'Updated Ledger:\\n{...}' matching WW-HC."""
    txt = str(text or "").strip()
    if not txt.startswith("{") or '"instruction_or_question"' not in txt or '"is_request_satisfied"' not in txt:
        return txt, False
    try:
        obj = json.loads(txt)
    except Exception:
        return txt, False
    if not isinstance(obj, dict) or "is_request_satisfied" not in obj or "instruction_or_question" not in obj:
        return txt, False
    cleaned = _clean_json_strings_v2(obj)
    return "Updated Ledger:\n" + json.dumps(cleaned, indent=2, ensure_ascii=False), True


def is_te_m1_orchestrator_call(step_record: dict[str, Any], raw_body: str = "") -> bool:
    """Deterministically detect Magentic-One Orchestrator internal LLM calls in raw TE-M1 (zero label usage)."""
    body = str(raw_body or "").lstrip()
    if body.startswith("{") and '"is_request_satisfied"' in body and '"instruction_or_question"' in body:
        return True
    if body.startswith(("1. GIVEN OR VERIFIED FACTS", "Here's the updated fact sheet", "### Root Cause of Failure")):
        return True
    msgs = (step_record.get("input") or {}).get("messages") or []
    last_in = str(msgs[-1].get("content") or "").lower() if msgs and isinstance(msgs[-1], dict) else ""
    if "we are working to address the following user request" in last_in and "answer the following questions" in last_in:
        return True
    if "update the fact sheet" in last_in or ("given or verified facts" in last_in and "facts to look up" in last_in):
        return True
    if "please devise a short bullet-point plan" in last_in or "devise an updated plan" in last_in:
        return True
    if "provide the final answer to the original request" in last_in or "phrased as if you were speaking to the user" in last_in:
        return True
    return False


def load_te_m1_v2(
    data_root: str | Path,
    *,
    ocr_cache: dict[str, str] | None = None,
    unified: bool = True,
    preserve_ledgers: bool = False,
    fix_all_orchestrator_roles: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = Path(data_root)
    cache = ocr_cache or {}
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    leak_violations: list[str] = []

    for grp in ("magentic-runs-gaia", "magentic-runs-assistant-bench"):
        gdir = _resolve_te_dir(root, grp)
        for rdir in sorted(p for p in gdir.iterdir() if p.is_dir()):
            meta = json.loads((rdir / "trace_metadata.json").read_text(encoding="utf-8"))
            raw_steps = json.loads((rdir / "step_records.json").read_text(encoding="utf-8"))
            m = re.search(r"\d+", str(meta.get("mistake_step") or ""))
            if not m:
                stats["skipped_invalid_gt"] += 1
                continue
            ms_id = int(m.group(0))
            step_ids = [int(s["step_id"]) for s in raw_steps]
            if ms_id not in step_ids:
                stats["skipped_missing_gt_id"] += 1
                continue
            gt_idx = step_ids.index(ms_id)
            trace_id = f"{grp}__{rdir.name}"
            run_id = str(meta.get("run_id") or rdir.name)
            seen_obs: set[str] = set()
            steps: list[dict[str, Any]] = []
            omap: list[int] = []

            for idx, st in enumerate(raw_steps):
                raw_ag = str(st.get("agent_name") or "Agent").strip()
                raw_body = _render_te_output_raw(st)
                has_tc = bool(((st.get("output") or {}).get("choices") or [{}])[0].get("message", {}).get("tool_calls"))
                obs_attached = False
                obs_roles: list[str] = []

                if unified:
                    canon_ag = canonical_m1_role(raw_ag)
                    is_orch = bool(fix_all_orchestrator_roles and is_te_m1_orchestrator_call(st, raw_body))
                    role = "Orchestrator" if is_orch else canon_ag
                    if is_orch and canon_ag != "Orchestrator":
                        stats["orchestrator_roles_fixed"] += 1

                    if preserve_ledgers:
                        body, preserved = format_te_progress_ledger_json(raw_body)
                        if preserved:
                            role = "Orchestrator"
                            stats["preserved_ledgers"] += 1
                        else:
                            body = apply_global_hygiene(raw_body, strip_metadata=True, strip_headers=True, strip_terminate=True)
                            body = normalize_te_toolcalls(body)
                    else:
                        body = apply_global_hygiene(raw_body, strip_metadata=True, strip_headers=True, strip_terminate=True)
                        body = normalize_te_toolcalls(body)
                        body, unwrapped = unwrap_te_instruction_json(body)
                        if unwrapped:
                            role = "Orchestrator"
                            stats["unwrapped_ledgers"] += 1
                    if idx + 1 < len(raw_steps):
                        nxt_msgs = (raw_steps[idx + 1].get("input") or {}).get("messages") or []
                        nxt_out_text = _render_te_output_raw(raw_steps[idx + 1])
                        # Strict role-matched immediate post-action observation attachment:
                        # - WebSurfer action -> last non-pre-action WebSurfer env msg in step[idx+1].input
                        # - FileSurfer action -> last FileSurfer env msg in step[idx+1].input
                        # - Coder/Orchestrator -> last ComputerTerminal stdout in step[idx+1].input
                        # Never attach pre-action "Your web browser is open..." or WebSurfer/FileSurfer
                        # history messages onto Orchestrator or mismatched roles.
                        allowed_mroles: tuple[str, ...] = (
                            ("WebSurfer",)
                            if role == "WebSurfer"
                            else ("FileSurfer",)
                            if role == "FileSurfer"
                            else ("ComputerTerminal",)
                            if role in ("Coder", "Orchestrator")
                            else ()
                        )
                        cand_msgs: list[tuple[str, dict[str, Any]]] = []
                        for msg in nxt_msgs:
                            if not isinstance(msg, dict):
                                continue
                            mrole = str(msg.get("role") or "").strip()
                            if mrole not in allowed_mroles:
                                continue
                            if mrole == "WebSurfer":
                                raw_txt = _extract_env_text_only(msg.get("content"))
                                if raw_txt.startswith("Your web browser is open"):
                                    continue
                            cand_msgs.append((mrole, msg))
                        new_chunks: list[str] = []
                        if cand_msgs:
                            mrole, last_msg = cand_msgs[-1]
                            rendered, sig, nf, no = _render_te_m1_env_msg(
                                last_msg.get("content"), ocr_cache=cache, trace_id=trace_id, run_id=run_id
                            )
                            stats["env_imgs_seen"] += nf
                            stats["env_imgs_ocred"] += no
                            if rendered and sig and sig not in seen_obs:
                                if len(nxt_out_text) >= 40 and nxt_out_text[:80] in rendered:
                                    leak_violations.append(f"{trace_id}:step{idx}")
                                seen_obs.add(sig)
                                obs_roles.append(mrole)
                                if mrole == "ComputerTerminal":
                                    new_chunks.append(f"[ComputerTerminal]:\n{rendered}")
                                else:
                                    new_chunks.append(rendered)
                        if new_chunks:
                            obs_attached = True
                            stats["steps_with_env_obs"] += 1
                            body = _dedup_te_m1_action_with_obs(body, new_chunks)
                else:
                    role = raw_ag
                    body = raw_body

                steps.append(
                    {
                        "index": idx,
                        "orig_idx": idx,
                        "step_id": int(st["step_id"]),
                        "agent": role,
                        "raw_agent": raw_ag,
                        "has_toolcall": has_tc,
                        "obs_attached": obs_attached,
                        "obs_roles": obs_roles,
                        "content": body,
                    }
                )
                omap.append(idx)

            rows.append(
                {
                    "id": trace_id,
                    "split": "te_m1",
                    "source_group": grp,
                    "system": "magentic_one",
                    "prompt": str(meta.get("task_instruction") or "").strip(),
                    "steps": steps,
                    "orig_step_map": omap,
                    "raw_num_steps": len(raw_steps),
                    "gt_orig": gt_idx,
                    "gt_local": gt_idx,
                    "gt_step_id": ms_id,
                    "gt_agent": str(meta.get("mistake_agent") or "").strip(),
                    "gt_reason": str(meta.get("mistake_reason") or "").strip(),
                    "recast_excluded": False,
                }
            )
    return rows, {"counts": dict(stats), "leak_violations": leak_violations}


def load_te_m1_v24(
    data_root: str | Path,
    *,
    ocr_cache: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """StandardizeV2.4 TE-M1 loader: preserves full Updated Ledger JSONs & fixes all mislabeled Orchestrator calls."""
    return load_te_m1_v2(
        data_root,
        ocr_cache=ocr_cache,
        unified=True,
        preserve_ledgers=True,
        fix_all_orchestrator_roles=True,
    )


def load_te_cap_v2(
    data_root: str | Path,
    *,
    unified: bool = True,
    drop_speaker_select: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = Path(data_root)
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    leak_violations: list[str] = []

    for grp in ("captain-runs-gaia", "captain-runs-assistantbench"):
        gdir = _resolve_te_dir(root, grp)
        for rdir in sorted(p for p in gdir.iterdir() if p.is_dir()):
            meta = json.loads((rdir / "trace_metadata.json").read_text(encoding="utf-8"))
            raw_steps = json.loads((rdir / "step_records.json").read_text(encoding="utf-8"))
            m = re.search(r"\d+", str(meta.get("mistake_step") or ""))
            if not m:
                stats["skipped_invalid_gt"] += 1
                continue
            ms_id = int(m.group(0))
            step_ids = [int(s["step_id"]) for s in raw_steps]
            if ms_id not in step_ids:
                stats["skipped_missing_gt_id"] += 1
                continue
            gt_idx = step_ids.index(ms_id)
            trace_id = f"{grp}__{rdir.name}"
            seen_obs: set[str] = set()
            steps: list[dict[str, Any]] = []
            omap: list[int] = []

            for idx, st in enumerate(raw_steps):
                raw_ag = str(st.get("agent_name") or "Agent").strip()
                raw_body = _render_te_output_raw(st)
                obs_attached = False
                is_spk_sel = False

                if unified:
                    body = apply_global_hygiene(raw_body, strip_metadata=False, strip_headers=True, strip_terminate=True)
                    is_spk_sel = (raw_ag == "Orchestrator") and _is_captain_speaker_select(body)
                    if is_spk_sel and drop_speaker_select:
                        stats["dropped_speaker_select"] += 1
                        continue
                    if is_spk_sel:
                        stats["canonicalized_speaker_select"] += 1
                        body = _canonicalize_speaker_select(body)
                    if idx + 1 < len(raw_steps):
                        nxt_msgs = (raw_steps[idx + 1].get("input") or {}).get("messages") or []
                        nxt_out_text = _render_te_output_raw(raw_steps[idx + 1])
                        new_chunks: list[str] = []
                        for msg in nxt_msgs:
                            if not isinstance(msg, dict):
                                continue
                            mname = str(msg.get("name") or "").strip()
                            mrole = str(msg.get("role") or "").strip()
                            mc = str(msg.get("content") or "").strip()
                            if mname == "Computer_terminal" or mrole == "Computer_terminal":
                                stdout = apply_global_hygiene(mc, strip_metadata=False, strip_headers=False, strip_terminate=True)
                                if not stdout:
                                    continue
                                sig = hashlib.sha1(stdout.encode("utf-8")).hexdigest()
                                if sig in seen_obs:
                                    continue
                                if len(nxt_out_text) >= 40 and nxt_out_text[:80] in stdout:
                                    leak_violations.append(f"{trace_id}:step{idx}")
                                seen_obs.add(sig)
                                new_chunks.append(f"[Computer_terminal]:\n{stdout}")
                            elif "Conversation history:" in mc and "exitcode:" in mc:
                                for blk in _CAP_CONV_TERM_RE.findall(mc):
                                    stdout = apply_global_hygiene(blk, strip_metadata=False, strip_headers=False, strip_terminate=True)
                                    sig = hashlib.sha1(stdout.encode("utf-8")).hexdigest()
                                    if stdout and sig not in seen_obs:
                                        if len(nxt_out_text) >= 40 and nxt_out_text[:80] in stdout:
                                            leak_violations.append(f"{trace_id}:step{idx}_fallback")
                                        seen_obs.add(sig)
                                        stats["cap_conv_hist_fallback_hits"] += 1
                                        new_chunks.append(f"[Computer_terminal]:\n{stdout}")
                        if new_chunks:
                            obs_attached = True
                            stats["steps_with_term_obs"] += 1
                            body = f"{body}\n\n" + "\n\n".join(new_chunks) if body else "\n\n".join(new_chunks)
                else:
                    body = raw_body

                steps.append(
                    {
                        "index": len(steps),
                        "orig_idx": idx,
                        "step_id": int(st["step_id"]),
                        "agent": raw_ag,
                        "raw_agent": raw_ag,
                        "is_speaker_select": is_spk_sel,
                        "obs_attached": obs_attached,
                        "content": body,
                    }
                )
                omap.append(idx)

            gt_local = omap.index(gt_idx) if gt_idx in omap else -1
            rows.append(
                {
                    "id": trace_id,
                    "split": "te_cap",
                    "source_group": grp,
                    "system": "captain_agent",
                    "prompt": str(meta.get("task_instruction") or "").strip(),
                    "steps": steps,
                    "orig_step_map": omap,
                    "raw_num_steps": len(raw_steps),
                    "gt_orig": gt_idx,
                    "gt_local": gt_local,
                    "gt_step_id": ms_id,
                    "gt_agent": str(meta.get("mistake_agent") or "").strip(),
                    "gt_reason": str(meta.get("mistake_reason") or "").strip(),
                    "recast_excluded": False,
                }
            )
    return rows, {"counts": dict(stats), "leak_violations": leak_violations}


def load_all_eval_splits_v2(
    data_root: str | Path,
    *,
    ocr_cache_path: str | Path | None = None,
    unified: bool = True,
    te_cap_drop_speaker_select: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    ocr_cache = load_ocr_cache(ocr_cache_path) if (unified and ocr_cache_path) else {}
    ww_hc = load_ww_hc_v2(data_root, unified=unified)
    ww_ag = load_ww_ag_v2(data_root, unified=unified)
    te_m1, te_m1_diag = load_te_m1_v2(data_root, ocr_cache=ocr_cache, unified=unified)
    te_cap, te_cap_diag = load_te_cap_v2(data_root, unified=unified, drop_speaker_select=te_cap_drop_speaker_select)
    return (
        {"ww_hc": ww_hc, "ww_ag": ww_ag, "te_m1": te_m1, "te_cap": te_cap},
        {"ocr_cache_entries": len(ocr_cache), "te_m1_diag": te_m1_diag, "te_cap_diag": te_cap_diag},
    )


# ==================== D. Training-Side StandardizeV2 & Captain Dual-View Renderers ====================


def standardize_m1_train_trace(record: dict[str, Any]) -> dict[str, Any]:
    """Apply exact StandardizeV2 hygiene to one trajectories-v3-m1 training/validation record."""
    out = dict(record)
    raw_steps = record["steps"] if isinstance(record["steps"], list) else json.loads(record["steps"])
    steps: list[dict[str, Any]] = []
    for st in raw_steps:
        role = canonical_m1_role(str(st.get("agent") or st.get("source") or "Agent"))
        c = apply_global_hygiene(
            str(st.get("content") or ""),
            strip_metadata=True,
            strip_headers=True,
            strip_terminate=True,
        )
        c = strip_duplicate_dom_viewport(c)
        if not c.strip():
            continue
        steps.append({"index": len(steps), "agent": role, "content": c})
    out["steps"] = steps
    out["n_steps"] = len(steps)
    return out


def _infer_captain_llm_call_agent(call_doc: dict[str, Any], out_text: str) -> str:
    """Infer Orchestrator vs Expert agent name on Captain llm_calls/*.json logs matching TraceElephant."""
    explicit = str(call_doc.get("agent_name") or "").strip()
    if explicit:
        return explicit
    # Inspect system prompt first: Captain group-chat experts explicitly declare '**Your role is**: <Agent>'
    msgs = (call_doc.get("input") or {}).get("messages") or []
    for m in msgs[:2]:
        if isinstance(m, dict) and str(m.get("role") or "") == "system":
            sys_txt = str(m.get("content") or "")
            mm_role = re.search(r"\*\*Your role is\*\*:\s*([A-Za-z0-9_\-]+)", sys_txt)
            if mm_role:
                return mm_role.group(1).strip()
            mm_exp = re.search(r"You are (?:an? )?([A-Za-z0-9_]+_Expert)\b", sys_txt)
            if mm_exp:
                return mm_exp.group(1).strip()
            if (
                "You are a perfect manager" in sys_txt
                or "You are in a role play game" in sys_txt
                or "Match roles in the role set" in sys_txt
            ):
                return "Orchestrator"
    # Fallback: team-build JSON, speaker-selection, manager plan, and summary calls belong to Orchestrator
    t = out_text.strip()
    if _is_captain_speaker_select(t):
        return "Orchestrator"
    if t.startswith("```json") or ("## Task" in t[:40] and "## Results" in t):
        return "Orchestrator"
    return "Orchestrator"


def render_captain_dual_views(
    record: dict[str, Any],
    *,
    llm_calls_dir: str | Path | None = None,
    k0_team_assemble_step: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Render both lossless Captain-Agent training views from the same rollout:
      - 'ww_ag_view': GroupChat.messages view (Expert + Computer_terminal, no Orchestrator speaker-select;
                      drops leading source='user' step when Step 1 already holds manager/task prompt).
      - 'te_cap_view': self-contained record['te_cap_steps'] when present (preferred; cleaned through
                       apply_global_hygiene), or fallback llm_calls/*.json rendering (Step-0 team-assemble
                       JSON + Orchestrator speaker-select canonicalized as 'Select next speaker: <Agent>'
                       + Expert turns with attached [Computer_terminal] stdout diffs).
    """
    raw_steps = record["steps"] if isinstance(record["steps"], list) else json.loads(record["steps"])
    base_meta = {k: v for k, v in record.items() if k not in ("te_cap_steps", "n_te_cap_steps")}

    # 1. WW-AG view (messages.jsonl)
    chat_steps: list[dict[str, Any]] = []
    start_idx = 0
    if (
        len(raw_steps) >= 2
        and str(raw_steps[0].get("agent") or raw_steps[0].get("source") or "").strip().lower() == "user"
        and ("# General Task" in str(raw_steps[1].get("content") or "") or "# Task" in str(raw_steps[1].get("content") or ""))
    ):
        start_idx = 1
    for st in raw_steps[start_idx:]:
        ag = str(st.get("agent") or st.get("source") or "Agent").strip()
        c = apply_global_hygiene(str(st.get("content") or ""), strip_metadata=False, strip_headers=True, strip_terminate=True)
        if not c.strip():
            continue
        chat_steps.append({"index": len(chat_steps), "agent": ag, "content": c})

    ww_ag_rec = {
        **base_meta,
        "id": f"{record['id']}::ww_ag_view",
        "view": "ww_ag_view",
        "steps": chat_steps,
        "n_steps": len(chat_steps),
    }
    views: dict[str, dict[str, Any]] = {"ww_ag_view": ww_ag_rec}

    # 2a. Prefer self-contained record['te_cap_steps'] (trajectories-v3-captain v2+)
    raw_te_field = record.get("te_cap_steps")
    if raw_te_field:
        parsed_te = raw_te_field if isinstance(raw_te_field, list) else json.loads(raw_te_field)
        if parsed_te:
            te_steps_clean: list[dict[str, Any]] = []
            for st in parsed_te:
                ag = str(st.get("agent") or "Orchestrator").strip()
                body = apply_global_hygiene(
                    str(st.get("content") or ""),
                    strip_metadata=False,
                    strip_headers=True,
                    strip_terminate=True,
                )
                if not body.strip():
                    continue
                if ag == "Orchestrator" and _is_captain_speaker_select(body):
                    body = _canonicalize_speaker_select(body)
                te_steps_clean.append({"index": len(te_steps_clean), "agent": ag, "content": body})
            if te_steps_clean:
                views["te_cap_view"] = {
                    **base_meta,
                    "id": f"{record['id']}::te_cap_view",
                    "view": "te_cap_view",
                    "steps": te_steps_clean,
                    "n_steps": len(te_steps_clean),
                }
                return views

    # 2b. Fallback: TE-Cap view from llm_calls/*.json on disk
    lc_dir = Path(llm_calls_dir) if llm_calls_dir else Path(str(record.get("raw_llm_calls_dir") or ""))
    if str(lc_dir) and lc_dir.is_dir():
        call_files = sorted(lc_dir.glob("*.json"))
        raw_calls = [json.loads(p.read_text(encoding="utf-8")) for p in call_files]
        if raw_calls:
            seen_obs: set[str] = set()
            te_steps: list[dict[str, Any]] = []
            for idx, call_doc in enumerate(raw_calls):
                raw_body = _render_te_output_raw(call_doc)
                ag = _infer_captain_llm_call_agent(call_doc, raw_body)
                body = apply_global_hygiene(raw_body, strip_metadata=False, strip_headers=True, strip_terminate=True)
                if ag == "Orchestrator" and _is_captain_speaker_select(body):
                    body = _canonicalize_speaker_select(body)
                if idx + 1 < len(raw_calls):
                    nxt_msgs = (raw_calls[idx + 1].get("input") or {}).get("messages") or []
                    new_chunks: list[str] = []
                    for msg in nxt_msgs:
                        if not isinstance(msg, dict):
                            continue
                        if str(msg.get("name") or "").strip() == "Computer_terminal" or str(msg.get("role") or "").strip() == "Computer_terminal":
                            stdout = apply_global_hygiene(str(msg.get("content") or ""), strip_metadata=False, strip_headers=False, strip_terminate=True)
                            sig = hashlib.sha1(stdout.encode("utf-8")).hexdigest() if stdout else ""
                            if stdout and sig not in seen_obs:
                                seen_obs.add(sig)
                                new_chunks.append(f"[Computer_terminal]:\n{stdout}")
                    if new_chunks:
                        body = f"{body}\n\n" + "\n\n".join(new_chunks) if body else "\n\n".join(new_chunks)
                if not body.strip():
                    continue
                te_steps.append({"index": len(te_steps), "agent": ag, "content": body})

            # Prepend saved k=0 Step-0 team-assemble JSON onto k >= 1 so 100% of TE-Cap view matches TE-Cap Step 0
            has_s0_team = bool(te_steps) and te_steps[0]["agent"] == "Orchestrator" and ("```json" in te_steps[0]["content"][:80] or te_steps[0]["content"].startswith("{"))
            if not has_s0_team and k0_team_assemble_step is not None:
                prep = {
                    "index": 0,
                    "agent": "Orchestrator",
                    "content": apply_global_hygiene(str(k0_team_assemble_step.get("content") or ""), strip_metadata=False, strip_headers=True, strip_terminate=True),
                }
                te_steps = [prep] + [{**st, "index": i + 1} for i, st in enumerate(te_steps)]

            views["te_cap_view"] = {
                **base_meta,
                "id": f"{record['id']}::te_cap_view",
                "view": "te_cap_view",
                "steps": te_steps,
                "n_steps": len(te_steps),
            }
    return views


# ==================== E. Readouts & z_t Health Evaluation ====================


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def compute_readout_scores_v2(
    z_steps: Sequence[float],
    *,
    z_prompt: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute all standard inference readouts over local steps [0..T-1], including prompt-anchored logit_drop_z0."""
    z = np.asarray(z_steps, dtype=np.float64)
    n = len(z)
    if n == 0:
        return {}
    p = _sigmoid(z)

    # Legacy C009 logit_drop (z_0 = 0.0) for exact apples-to-apples continuity
    z_prev_zero = np.concatenate([[0.0], z[:-1]])
    logit_drop = z_prev_zero - z

    # Fixed boundary logit_drop_z0: uses prompt-level z_0 if provided, else max(0.0, z[0]) (matching docstring!)
    z0_base = float(z_prompt) if z_prompt is not None else float(max(0.0, z[0]))
    z_prev_z0 = np.concatenate([[z0_base], z[:-1]])
    logit_drop_z0 = z_prev_z0 - z

    # prob_drop (p_0 = 1.0) & prob_drop_med0 (centered at trace median logit)
    p_prev = np.concatenate([[1.0], p[:-1]])
    prob_drop = p_prev - p

    zc = z - float(np.median(z))
    pc = _sigmoid(zc)
    pc_prev = np.concatenate([[1.0], pc[:-1]])
    prob_drop_med0 = pc_prev - pc

    # first_error_post: log(1 - p_t) + sum_{j<t} log(p_j)
    eps = 1e-7
    log_p = np.log(np.clip(p, eps, 1.0))
    log_1mp = np.log(np.clip(1.0 - p, eps, 1.0))
    cum_log_p = np.concatenate([[0.0], np.cumsum(log_p[:-1])])
    first_error_post = log_1mp + cum_log_p

    # first_thresh_05
    below = np.where(p < 0.5)[0]
    first_thresh_05 = -z.copy()
    if len(below) > 0:
        first_thresh_05[int(below[0])] += 1e3

    return {
        "logit_drop": logit_drop,
        "logit_drop_z0": logit_drop_z0,
        "prob_drop": prob_drop,
        "prob_drop_med0": prob_drop_med0,
        "first_error_post": first_error_post,
        "first_thresh_05": first_thresh_05,
        "neg_logit": -z,
    }


def evaluate_predictions_v2(
    records: Sequence[dict[str, Any]],
    z_by_id: dict[str, Sequence[float]],
    *,
    z0_by_id: dict[str, float] | None = None,
    exclude_recast_ids: bool = False,
) -> dict[str, Any]:
    """Evaluate all readouts mapped back to original indices + compute per-trace z_t health diagnostics."""
    z0_map = z0_by_id or {}
    eval_recs = [r for r in records if not (exclude_recast_ids and r.get("recast_excluded"))]
    n_total = len(eval_recs)
    if n_total == 0:
        return {"n": 0, "readouts": {}}

    readout_names = ("logit_drop", "logit_drop_z0", "prob_drop", "prob_drop_med0", "first_error_post", "first_thresh_05", "neg_logit")
    accum: dict[str, dict[str, Any]] = {
        rn: {
            "top1": 0,
            "top3": 0,
            "top5": 0,
            "within1": 0,
            "mrr_sum": 0.0,
            "pred_last": 0,
            "pred_step0": 0,
            "bounce_hits": 0,
            "bounce_denom": 0,
            "pred_step_hist": Counter(),
            "role_hits": Counter(),
            "role_tot": Counter(),
            "ws_tc_hits": 0,
            "ws_tc_tot": 0,
        }
        for rn in readout_names
    }

    role_z_vals: dict[str, list[float]] = defaultdict(list)

    for rec in eval_recs:
        rid = str(rec["id"])
        z_in = np.asarray(z_by_id[rid], dtype=np.float64)
        omap_all = list(rec["orig_step_map"])
        gt_orig = int(rec["gt_orig"])
        raw_n = int(rec["raw_num_steps"])
        steps_all = rec["steps"]

        # Align scoreable steps (excludes non-scoreable user/human prompt turns like WW-HC step 0)
        sc_idx = [i for i, st in enumerate(steps_all) if str(st.get("agent") or "").strip().lower() not in ("user", "human")]
        if len(z_in) == len(steps_all):
            z = z_in[sc_idx]
        elif len(z_in) == len(sc_idx):
            z = z_in
        else:
            raise AssertionError(
                f"Length mismatch for {rid}: got {len(z_in)} logits vs {len(steps_all)} all / {len(sc_idx)} scoreable steps"
            )
        omap = [omap_all[i] for i in sc_idx]
        steps = [steps_all[i] for i in sc_idx]

        for st, zv in zip(steps, z):
            role_z_vals[str(st["agent"])].append(float(zv))

        gt_sc_pos = omap.index(gt_orig) if gt_orig in omap else -1
        gt_role = str(steps[gt_sc_pos]["agent"]) if 0 <= gt_sc_pos < len(steps) else str(rec.get("gt_agent") or "Unknown")
        gt_is_ws_tc = bool(0 <= gt_sc_pos < len(steps) and steps[gt_sc_pos].get("has_toolcall") and "WebSurfer" in gt_role)

        ro_scores = compute_readout_scores_v2(z, z_prompt=z0_map.get(rid))
        for rn in readout_names:
            sc = ro_scores[rn]
            order_local = np.argsort(-sc, kind="mergesort")
            ranked_orig = [omap[int(i)] for i in order_local]
            pred_local = int(order_local[0])
            pred_orig = ranked_orig[0]

            a = accum[rn]
            a["role_tot"][gt_role] += 1
            if gt_is_ws_tc:
                a["ws_tc_tot"] += 1

            if pred_orig == gt_orig:
                a["top1"] += 1
                a["role_hits"][gt_role] += 1
                if gt_is_ws_tc:
                    a["ws_tc_hits"] += 1
            if gt_orig in ranked_orig[:3]:
                a["top3"] += 1
            if gt_orig in ranked_orig[:5]:
                a["top5"] += 1
            if abs(pred_orig - gt_orig) <= 1:
                a["within1"] += 1
            if gt_orig in ranked_orig:
                a["mrr_sum"] += 1.0 / (ranked_orig.index(gt_orig) + 1)

            if pred_orig == raw_n - 1:
                a["pred_last"] += 1
            if pred_orig == 0:
                a["pred_step0"] += 1
            a["pred_step_hist"][pred_orig] += 1

            # Bounce diagnostic: does z immediately snap back >50% of the drop at pred_local + 1?
            if 0 < pred_local < len(z) - 1:
                drop = float(z[pred_local - 1] - z[pred_local])
                if drop > 0.25:
                    a["bounce_denom"] += 1
                    rebound = float(z[pred_local + 1] - z[pred_local])
                    if rebound > 0.5 * drop:
                        a["bounce_hits"] += 1

    # Cross-role logit offsets
    role_means = {ag: round(float(np.mean(vs)), 4) for ag, vs in sorted(role_z_vals.items()) if vs}
    orch_ws_gap = (
        round(role_means["Orchestrator"] - role_means["WebSurfer"], 4)
        if ("Orchestrator" in role_means and "WebSurfer" in role_means)
        else None
    )
    expert_vals = [v for ag, vs in role_z_vals.items() if ag not in ("Orchestrator", "user", "Computer_terminal") for v in vs]
    orch_exp_gap = (
        round(role_means["Orchestrator"] - float(np.mean(expert_vals)), 4)
        if ("Orchestrator" in role_means and expert_vals)
        else None
    )

    out_ro: dict[str, Any] = {}
    for rn, a in accum.items():
        top_step_idx, top_step_cnt = a["pred_step_hist"].most_common(1)[0]
        per_role_top1 = {
            ag: f"{a['role_hits'][ag]}/{tot} ({100.0 * a['role_hits'][ag] / tot:.1f}%)"
            for ag, tot in a["role_tot"].most_common()
        }
        out_ro[rn] = {
            "top1": round(a["top1"] / n_total, 4),
            "top3": round(a["top3"] / n_total, 4),
            "top5": round(a["top5"] / n_total, 4),
            "within1": round(a["within1"] / n_total, 4),
            "mrr": round(a["mrr_sum"] / n_total, 4),
            "health": {
                "pred_last_rate": round(a["pred_last"] / n_total, 4),
                "pred_step0_rate": round(a["pred_step0"] / n_total, 4),
                "max_single_step_idx": int(top_step_idx),
                "max_single_step_rate": round(top_step_cnt / n_total, 4),
                "bounce_rate": round(a["bounce_hits"] / max(1, a["bounce_denom"]), 4),
                "ws_toolcall_top1": f"{a['ws_tc_hits']}/{a['ws_tc_tot']}" if a["ws_tc_tot"] else None,
                "per_role_top1": per_role_top1,
            },
        }

    return {
        "n": n_total,
        "role_mean_z": role_means,
        "orch_minus_ws_z": orch_ws_gap,
        "orch_minus_expert_z": orch_exp_gap,
        "readouts": out_ro,
    }
