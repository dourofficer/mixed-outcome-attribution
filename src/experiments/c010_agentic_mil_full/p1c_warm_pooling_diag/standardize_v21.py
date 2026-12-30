"""StandardizeV2.1 helpers for C010 Pillar 1C (`p1c_warm_pooling_diag`).

Self-contained module (leaves live `src/utils/standardize_v2.py` untouched while Pillar 1B runs).

Inputs
    record               raw trajectories-v3 M1 or Captain record (or eval_suite_v2 WW-AG record)
    synthetic_repo_root  path to ../multi-step-synthetic containing M1 raw_llm_calls_dir

Outputs
    clean_text_v21                   anonymizes /local/thanhdo/* & /export/home* paths, strips raw PNG base64,
                                     strips synthetic rollout-harness wrappers, tightens ## ANSWER:/## REASON:
    is_infra_crash_trace             symmetrically flags Enroot mount/disk-full & OpenAI-400 context-overflow crashes
    is_captain_ww_ag_eligible        symmetric filter excluding timed-out / unexecuted-search / orch-failed / phantom-rescue traces from ww_ag_view
    assign_fixed_dual_view           deterministic 50/50 task-level view assignment (fixed across all epochs)
    render_m1_dual_views_v21         renders both 'te_m1_view' and 'ww_hc_view' (interleaving 'Updated Ledger:\\n{...}' + 'Initial plan:\\n\\n')
    merge_computer_terminal_steps    canonical TE-Cap merging of Computer_terminal(t+1) into preceding Expert(t)
    clean_te_cap_steps_v21           strips erroneous [Computer_terminal] on Orchestrator/speaker-select & drops orphaned Computer_terminal selects
    render_captain_dual_views_v21    renders final-groupchat-sliced canonical-merged 'ww_ag_view_merged' and cleaned 'te_cap_view'
    standardize_ww_ag_eval_v21       applies identical canonical Computer_terminal merging to WW-AG eval (gt_local=None if lost; **TERMINATE** handled)
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

from src.utils.standardize_v2 import (
    apply_global_hygiene,
    render_captain_dual_views,
    standardize_m1_train_trace,
)

# ---- Global path, base64, header, and synthetic harness wrapper patterns ----

_LOCAL_HOST_PATH_RE = re.compile(r"/local/thanhdo(?:/[^\s'\"`)\]]*)?", re.IGNORECASE)
_EXPORT_HOME_PATH_RE = re.compile(r"/export/home\d*(?:/[^\s'\"`)\]]*)?", re.IGNORECASE)
_RAW_PNG_B64_RE = re.compile(r"iVBORw0KGgo[A-Za-z0-9+/=]{100,}")
_INLINE_ANSWER_REASON_HDR_RE = re.compile(
    r"(?m)^[ \t]*##[ \t]*(?:ANSWER|REASON)[ \t]*:?[ \t]*",
    re.IGNORECASE,
)

# Synthetic rollout-harness prompt wrappers (present in 100% of synthetic train/val, 0% of official eval)
_HARNESS_DATE_SYS_RE = re.compile(
    r"Today's date is \d{4}-\d{2}-\d{2}\.[ \t]*(?:\nSystem:[ \t]*Linux[^\n]*)?[ \t]*\n*",
    re.IGNORECASE,
)
_HARNESS_TASK_Q_HDR_RE = re.compile(
    r"(?m)^# Task[ \t]*\nYou need to solve the below question given by a user\.[^\n]*\n+# Question[ \t]*\n+",
    re.IGNORECASE,
)
_HARNESS_CONSTRAINT_RE = re.compile(
    r"(?m)\n*# Important Constraint[ \t]*\nYou MUST solve this problem within \d+ rounds of conversation\.[^\n]*\n*",
    re.IGNORECASE,
)
_HARNESS_OUTPUT_FMT_RE = re.compile(
    r"\n*# Output format \(MANDATORY\)[ \t]*\nPlease respond in the following structure:[ \t]*"
    r"(?:\n+[ \t]*(?:##[ \t]*ANSWER[ \t]*\n+)?\[concise final answer\][ \t]*)?"
    r"(?:\n+[ \t]*(?:##[ \t]*REASON[ \t]*\n+)?\[brief reasoning or evidence used to reach the answer\][ \t]*)?"
    r"(?:\n+If you obtain and output the final answer, please output 'terminate' in \*\*uppercase\*\* format\.?)?",
    re.IGNORECASE,
)
_HARNESS_TERMINATE_INSTR_RE = re.compile(
    r"\n*If you obtain and output the final answer, please output 'terminate' in \*\*uppercase\*\* format\.?",
    re.IGNORECASE,
)

# ---- Infra crash & Captain phantom-rescue / structural detectors ----

_INFRA_CAP_RE = re.compile(
    r"enroot-mount:\s*failed to mount|No space left on device",
    re.IGNORECASE,
)
_INFRA_M1_RE = re.compile(
    r"enroot-mount:\s*failed to mount|No space left on device|"
    r"BadRequestError:\s*Error code:\s*400|"
    r"exceeds model's maximum context length|"
    r"maximum context length is \d+ tokens",
    re.IGNORECASE,
)
_CAP_SEARCH_KWS: tuple[str, ...] = (
    "perform_web_search",
    "requests.get",
    "BeautifulSoup",
    "scrape_wikipedia",
    "get_wikipedia",
    "urllib.request",
    "arxiv_search",
)
_CAP_ORCH_FAIL_RE = re.compile(
    r"Task Not Completed|expert(?:s| team| group)?\s+(?:failed|did not|could not|unable|hallucinated)|"
    r"failed to retrieve|previous attempt failed|tools are failing|exhausted multiple search|"
    r"unable to find|could not find the (?:exact|specific)|did not complete",
    re.IGNORECASE,
)
_CAP_GIVEUP_RE = re.compile(
    r"cannot provide a verified answer|exhausted multiple search|terminate the conversation as I cannot|"
    r"unable to proceed|cannot proceed further",
    re.IGNORECASE,
)
_CAP_MGR_START_PREFIX = "You are given: (1) a task and advises from your manager"
_STANDALONE_TERM_RE = re.compile(r"^[\s*_`'\"]*TERMINATE[\s*_`'\".!]*$", re.IGNORECASE)
_SEL_SPK_CT_RE = re.compile(r"^Select next speaker:\s*Computer_?terminal\b", re.IGNORECASE)
_CT_BLOCK_MARKER = "\n\n[Computer_terminal]:"


def clean_text_v21(text: str, *, strip_m1_boilerplate: bool = False, strip_synthetic_wrappers: bool = False) -> str:
    """Apply lossless V2.1 text cleanup symmetrically across train & eval.

    Note: `strip_m1_boilerplate` is kept as a backwards-compatible alias that enables `strip_synthetic_wrappers`.
    """
    s = str(text or "")
    strip_wrap = bool(strip_m1_boilerplate or strip_synthetic_wrappers)
    if strip_wrap:
        if "Today's date is " in s:
            s = _HARNESS_DATE_SYS_RE.sub("\n\n", s)
        if "# Task" in s and "# Question" in s:
            s = _HARNESS_TASK_Q_HDR_RE.sub("\n\n", s)
        if "# Important Constraint" in s:
            s = _HARNESS_CONSTRAINT_RE.sub("\n\n", s)
        if "# Output format (MANDATORY)" in s:
            s = _HARNESS_OUTPUT_FMT_RE.sub("", s)
        if "please output 'terminate' in **uppercase** format" in s.lower():
            s = _HARNESS_TERMINATE_INSTR_RE.sub("", s)
    if "/local/thanhdo" in s.lower():
        s = _LOCAL_HOST_PATH_RE.sub("/workspace", s)
    if "/export/home" in s.lower():
        s = _EXPORT_HOME_PATH_RE.sub("/workspace", s)
    if "iVBORw0KGgo" in s:
        s = _RAW_PNG_B64_RE.sub("<image_omitted>", s)
    if "##" in s:
        s = _INLINE_ANSWER_REASON_HDR_RE.sub("", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def is_infra_crash_trace(record: dict[str, Any], *, system: str) -> bool:
    """Symmetrically flag infrastructure crashes (Enroot mount/disk-full, OpenAI-400 context overflow)."""
    pat = _INFRA_M1_RE if system == "magentic_one" else _INFRA_CAP_RE
    raw_steps = record.get("steps") or []
    for st in raw_steps:
        if pat.search(str(st.get("content") or "")):
            return True
    if system != "magentic_one":
        raw_te = record.get("te_cap_steps") or []
        if isinstance(raw_te, str):
            try:
                raw_te = json.loads(raw_te)
            except Exception:
                raw_te = []
        for st in raw_te:
            if pat.search(str(st.get("content") or "")):
                return True
    return False


def is_captain_ww_ag_eligible(record: dict[str, Any]) -> bool:
    """Symmetric eligibility gate for Captain `ww_ag_view_merged` (prevents phantom-rescue false-passes AND timeout shortcuts).

    Rejects (symmetrically across y=0 and y=1) traces where:
      1. `is_timeout` is True (nested groupchat hit max_round cutoff), OR
      2. Last non-Computer_terminal step ends with unexecuted search/scrape Python code (truncated mid-search), OR
      3. Outer Orchestrator's final summary (`te_cap_steps`) reports expert failure / incompleteness / hallucination, OR
      4. `outcome_y == 1` and the final expert step explicitly gives up.
    Such tasks remain fully usable in `te_cap_view`, where the outer Orchestrator's recovery/failure is visible.
    """
    if bool(record.get("is_timeout")):
        return False
    steps = record.get("steps") or []
    if not steps:
        return False
    last_is_ct = _is_computer_terminal_role(str(steps[-1].get("agent") or steps[-1].get("source") or ""))
    non_ct = [s for s in steps if not _is_computer_terminal_role(str(s.get("agent") or s.get("source") or ""))]
    last_txt = str(non_ct[-1].get("content") or "") if non_ct else ""
    if (not last_is_ct) and ("```python" in last_txt) and any(kw in last_txt for kw in _CAP_SEARCH_KWS):
        return False
    if int(record.get("outcome_y", 0)) == 1 and _CAP_GIVEUP_RE.search(last_txt):
        return False
    raw_te = record.get("te_cap_steps") or []
    if isinstance(raw_te, str):
        try:
            raw_te = json.loads(raw_te)
        except Exception:
            raw_te = []
    if raw_te:
        te_tail = "\n".join(
            str(s.get("content") or "")
            for s in raw_te[-3:]
            if str(s.get("agent") or "") == "Orchestrator"
        )
        if te_tail and _CAP_ORCH_FAIL_RE.search(te_tail):
            return False
    return True


def assign_fixed_dual_view(task_id: str, view_a: str, view_b: str) -> str:
    """Deterministic fixed 50/50 task-level view assignment (NEVER alternates across epochs)."""
    h = int(hashlib.sha1(str(task_id).encode("utf-8")).hexdigest()[:8], 16)
    return view_a if (h % 2 == 0) else view_b


def _clean_json_strings(obj: Any, *, strip_synthetic_wrappers: bool = True) -> Any:
    if isinstance(obj, str):
        s = apply_global_hygiene(obj, strip_metadata=True, strip_headers=True, strip_terminate=True)
        return clean_text_v21(s, strip_synthetic_wrappers=strip_synthetic_wrappers)
    if isinstance(obj, dict):
        return {k: _clean_json_strings(v, strip_synthetic_wrappers=strip_synthetic_wrappers) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json_strings(v, strip_synthetic_wrappers=strip_synthetic_wrappers) for v in obj]
    return obj


def _extract_output_content_fast(fp: Path) -> str:
    """Fast tail-first extraction of output.choices[0].message.content without parsing multi-MB input.messages."""
    try:
        size = fp.stat().st_size
        with fp.open("rb") as f:
            if size > 24576:
                f.seek(size - 24576)
                tail = f.read().decode("utf-8", errors="ignore")
                if "is_request_satisfied" not in tail:
                    return ""
                pos = tail.rfind('"output"')
                if pos >= 0:
                    frag = "{" + tail[pos:]
                    try:
                        doc = json.loads(frag)
                        out = ((doc.get("output") or {}).get("choices") or [{}])[0].get("message", {}).get("content") or ""
                        return out if isinstance(out, str) else ""
                    except Exception:
                        pass
            f.seek(0)
            raw = f.read().decode("utf-8", errors="ignore")
        if "is_request_satisfied" not in raw:
            return ""
        doc = json.loads(raw)
        out = ((doc.get("output") or {}).get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return out if isinstance(out, str) else ""
    except Exception:
        return ""


def _extract_m1_ledgers(llm_calls_dir: Path | None) -> list[tuple[str, str]]:
    """Extract chronological list of (instruction_answer_prefix, formatted_updated_ledger_text) from M1 llm_calls."""
    if llm_calls_dir is None or not llm_calls_dir.is_dir():
        return []
    ledgers: list[tuple[str, str]] = []
    for fp in sorted(llm_calls_dir.glob("*.json")):
        out = _extract_output_content_fast(fp)
        if not out or "is_request_satisfied" not in out:
            continue
        i0, i1 = out.find("{"), out.rfind("}")
        if i0 < 0 or i1 <= i0:
            continue
        try:
            obj = json.loads(out[i0 : i1 + 1])
        except Exception:
            continue
        if not isinstance(obj, dict) or "is_request_satisfied" not in obj:
            continue
        cleaned = _clean_json_strings(obj, strip_synthetic_wrappers=True)
        inst_obj = cleaned.get("instruction_or_question")
        inst_ans = str(inst_obj.get("answer") or "") if isinstance(inst_obj, dict) else ""
        inst_norm = re.sub(r"\s+", " ", inst_ans).strip().lower()[:60]
        # Match WW-HC exact syntax: "Updated Ledger:\n{..."
        formatted = "Updated Ledger:\n" + json.dumps(cleaned, indent=2, ensure_ascii=False)
        ledgers.append((inst_norm, formatted))
    return ledgers


def _is_m1_initial_plan(text: str) -> bool:
    t = text.lstrip()
    return (
        t.startswith("We are working to address the following user request:")
        or t.startswith("Initial plan:")
        or "1. GIVEN OR VERIFIED FACTS" in t[:250]
    )


def render_m1_dual_views_v21(
    record: dict[str, Any],
    *,
    synthetic_repo_root: Path | None = None,
    need_ww_hc_view: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Render both StandardizeV2.1 M1 views from one trajectories-v3-m1 rollout:
      - 'te_m1_view': cleaned StandardizeV2.1 messages + OCR (mirrors TE-M1)
      - 'ww_hc_view': interleaves real 'Updated Ledger:\\n{...JSON...}' turns from raw_llm_calls_dir
                      immediately before each post-plan Orchestrator turn + 'Initial plan:\\n\\n' header (mirrors WW-HC)
    """
    base = standardize_m1_train_trace(record)
    base["prompt"] = clean_text_v21(str(base.get("prompt") or ""), strip_synthetic_wrappers=True)
    cleaned_steps: list[dict[str, Any]] = []
    for st in base["steps"]:
        c = clean_text_v21(str(st.get("content") or ""), strip_synthetic_wrappers=True)
        if not c:
            continue
        cleaned_steps.append({"index": len(cleaned_steps), "agent": st["agent"], "content": c})

    te_view = dict(base)
    te_view["steps"] = cleaned_steps
    te_view["n_steps"] = len(cleaned_steps)
    te_view["last_step_chars"] = len(cleaned_steps[-1]["content"]) if cleaned_steps else 0
    te_view["view"] = "te_m1_view"

    if not need_ww_hc_view:
        return te_view, te_view, {"n_ledgers_found": 0, "n_ledgers_inserted": 0, "has_ledgers": 0}

    raw_dir = str(record.get("raw_llm_calls_dir") or "").strip()
    lc_dir: Path | None = None
    if raw_dir:
        p = Path(raw_dir)
        lc_dir = p if p.is_absolute() else (synthetic_repo_root / p if synthetic_repo_root is not None else p)
    ledgers = _extract_m1_ledgers(lc_dir)

    # Interleave each ledger immediately before its corresponding post-plan Orchestrator instruction
    ww_steps: list[dict[str, Any]] = []
    led_ptr = 0
    n_inserted = 0
    seen_initial_plan = False
    for st in cleaned_steps:
        ag = str(st.get("agent") or "")
        txt = str(st.get("content") or "")
        if ag == "Orchestrator":
            if not seen_initial_plan and _is_m1_initial_plan(txt):
                seen_initial_plan = True
                plan_txt = txt if txt.lstrip().startswith("Initial plan:") else f"Initial plan:\n\n{txt}"
                ww_steps.append({"index": len(ww_steps), "agent": ag, "content": plan_txt})
                continue
            if led_ptr < len(ledgers):
                txt_norm = re.sub(r"\s+", " ", txt).strip().lower()[:60]
                chosen = led_ptr
                for look in range(led_ptr, min(len(ledgers), led_ptr + 3)):
                    l_pref = ledgers[look][0]
                    if l_pref and (l_pref[:30] in txt_norm or txt_norm[:30] in l_pref):
                        chosen = look
                        break
                ww_steps.append({"index": len(ww_steps), "agent": "Orchestrator", "content": ledgers[chosen][1]})
                n_inserted += 1
                led_ptr = chosen + 1
        ww_steps.append({"index": len(ww_steps), "agent": ag, "content": txt})

    ww_view = dict(base)
    ww_view["steps"] = ww_steps
    ww_view["n_steps"] = len(ww_steps)
    ww_view["last_step_chars"] = len(ww_steps[-1]["content"]) if ww_steps else 0
    ww_view["view"] = "ww_hc_view"

    stats = {
        "n_ledgers_found": len(ledgers),
        "n_ledgers_inserted": n_inserted,
        "has_ledgers": 1 if n_inserted > 0 else 0,
    }
    return te_view, ww_view, stats


def _is_computer_terminal_role(role: str) -> bool:
    r = str(role or "").strip().lower().replace(" ", "_")
    return r in ("computer_terminal", "computerterminal", "terminal")


def merge_computer_terminal_steps(
    steps: Sequence[dict[str, Any]],
    orig_step_map: Sequence[int] | None = None,
    *,
    drop_standalone_terminate: bool = False,
) -> tuple[list[dict[str, Any]], list[int], dict[str, int]]:
    """Canonically merge Computer_terminal(t+1) into preceding Expert(t) following TE-Cap convention.

    - When step i is Computer_terminal and the immediately preceding kept step is a non-user Expert/agent,
      appends '\\n\\n[Computer_terminal]:\\n<content>' to that preceding step and keeps orig_step_map
      pointing to the Expert's original step index.
    - Standalone Computer_terminal with no preceding agent step is preserved untouched.
    - If `drop_standalone_terminate=True`, drops standalone 'TERMINATE' / '**TERMINATE**' steps while preserving orig_step_map.
    """
    omap_in = list(orig_step_map) if orig_step_map is not None else list(range(len(steps)))
    if len(omap_in) != len(steps):
        raise ValueError(f"steps ({len(steps)}) and orig_step_map ({len(omap_in)}) length mismatch")

    merged_steps: list[dict[str, Any]] = []
    merged_omap: list[int] = []
    n_merged_ct = 0
    n_standalone_ct = 0
    n_dropped_term = 0

    for st, oi in zip(steps, omap_in):
        role = str(st.get("agent") or "Agent").strip()
        content = str(st.get("content") or "").strip()
        if drop_standalone_terminate and _STANDALONE_TERM_RE.match(content):
            n_dropped_term += 1
            continue
        if _is_computer_terminal_role(role):
            if (
                merged_steps
                and str(merged_steps[-1].get("agent") or "").strip().lower() not in ("user", "human")
                and not _is_computer_terminal_role(str(merged_steps[-1].get("agent") or ""))
            ):
                prev_c = str(merged_steps[-1].get("content") or "").rstrip()
                merged_steps[-1]["content"] = (prev_c + "\n\n[Computer_terminal]:\n" + content).strip()
                n_merged_ct += 1
                continue
            n_standalone_ct += 1
        st2 = dict(st)
        st2["index"] = len(merged_steps)
        st2["content"] = content
        merged_steps.append(st2)
        merged_omap.append(int(oi))

    return (
        merged_steps,
        merged_omap,
        {
            "n_merged_ct": n_merged_ct,
            "n_standalone_ct": n_standalone_ct,
            "n_dropped_term": n_dropped_term,
        },
    )


def slice_last_captain_groupchat(steps: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep only the final nested groupchat segment in Captain ww_ag_view so it matches single-groupchat WW-AG."""
    starts = [
        i
        for i, st in enumerate(steps)
        if str(st.get("content") or "").lstrip().startswith(_CAP_MGR_START_PREFIX)
    ]
    if len(starts) <= 1:
        return [dict(st, index=i) for i, st in enumerate(steps)], 0

    # Pick the last segment with >= 2 steps (avoid degenerate 1-step trailing restart)
    chosen_start = starts[-1]
    if len(steps) - chosen_start < 2:
        for s_idx in reversed(starts[:-1]):
            if len(steps) - s_idx >= 2:
                chosen_start = s_idx
                break
    sliced = [dict(st, index=i) for i, st in enumerate(steps[chosen_start:])]
    return sliced, 1


def clean_te_cap_steps_v21(steps: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Clean Captain `te_cap_view` structural artifacts so it matches official `TE-Cap`:
      1. Strip erroneous [Computer_terminal] stdout blocks attached to Orchestrator ToolCalls / speaker-select steps.
      2. Drop orphaned `Select next speaker: Computer_terminal` turns.
      3. Collapse consecutive identical `Select next speaker: <Agent>` duplicates.
    """
    cleaned: list[dict[str, Any]] = []
    n_orch_ct_stripped = 0
    n_sel_ct_dropped = 0
    n_dup_sel_dropped = 0

    for st in steps:
        ag = str(st.get("agent") or "Orchestrator").strip()
        c = clean_text_v21(str(st.get("content") or ""), strip_synthetic_wrappers=True)
        if not c:
            continue
        is_sel = c.startswith("Select next speaker:")
        if (ag == "Orchestrator" or is_sel) and _CT_BLOCK_MARKER in c:
            if is_sel or "ToolCalls:" in c or "seek_experts_help" in c:
                c = c.split(_CT_BLOCK_MARKER, 1)[0].strip()
                n_orch_ct_stripped += 1
        if not c:
            continue
        if _SEL_SPK_CT_RE.match(c):
            n_sel_ct_dropped += 1
            continue
        if (
            c.startswith("Select next speaker:")
            and cleaned
            and cleaned[-1]["agent"] == ag
            and cleaned[-1]["content"] == c
        ):
            n_dup_sel_dropped += 1
            continue
        cleaned.append({"index": len(cleaned), "agent": ag, "content": c})

    return cleaned, {
        "n_orch_ct_stripped": n_orch_ct_stripped,
        "n_sel_ct_dropped": n_sel_ct_dropped,
        "n_dup_sel_dropped": n_dup_sel_dropped,
    }


def render_captain_dual_views_v21(
    record: dict[str, Any],
    *,
    merge_computer_terminal: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Render StandardizeV2.1 Captain dual views:
      - 'ww_ag_view_merged': final-groupchat-sliced GroupChat messages with wrapper stripping & canonical CT merge
      - 'te_cap_view': cleaned self-contained te_cap_steps (zero Orchestrator CT corruption, zero Computer_terminal selects)
    """
    views = render_captain_dual_views(record)
    ww = dict(views["ww_ag_view"])
    ww["prompt"] = clean_text_v21(str(ww.get("prompt") or ""), strip_synthetic_wrappers=True)
    ww_steps_clean = []
    for st in ww["steps"]:
        c = clean_text_v21(str(st.get("content") or ""), strip_synthetic_wrappers=True)
        if not c:
            continue
        ww_steps_clean.append({"index": len(ww_steps_clean), "agent": st["agent"], "content": c})

    ww_steps_clean, was_sliced = slice_last_captain_groupchat(ww_steps_clean)
    ct_stats = {"n_merged_ct": 0, "n_standalone_ct": 0, "n_dropped_term": 0}
    if merge_computer_terminal:
        ww_steps_clean, _, ct_stats = merge_computer_terminal_steps(
            ww_steps_clean, drop_standalone_terminate=False
        )
    ww["steps"] = ww_steps_clean
    ww["n_steps"] = len(ww_steps_clean)
    ww["last_step_chars"] = len(ww_steps_clean[-1]["content"]) if ww_steps_clean else 0
    ww["view"] = "ww_ag_view_merged" if merge_computer_terminal else "ww_ag_view"

    te_ok = "te_cap_view" in views
    te = dict(views["te_cap_view"] if te_ok else ww)
    te["prompt"] = clean_text_v21(str(te.get("prompt") or ""), strip_synthetic_wrappers=True)
    te_steps_clean, te_clean_stats = clean_te_cap_steps_v21(te["steps"])
    te["steps"] = te_steps_clean
    te["n_steps"] = len(te_steps_clean)
    te["last_step_chars"] = len(te_steps_clean[-1]["content"]) if te_steps_clean else 0
    te["view"] = "te_cap_view" if te_ok else "ww_ag_fallback"

    return ww, te, {
        "te_cap_ok": 1 if te_ok else 0,
        "ww_sliced_multi_gc": was_sliced,
        **ct_stats,
        **te_clean_stats,
    }


def standardize_ww_ag_eval_v21(
    rows: Sequence[dict[str, Any]],
    *,
    merge_computer_terminal: bool = True,
    drop_standalone_terminate: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply canonical Computer_terminal merging (and optional TERMINATE drop) to WW-AG eval traces."""
    out: list[dict[str, Any]] = []
    tot_merged = 0
    tot_standalone = 0
    tot_term = 0
    gt_preserved = 0
    gt_on_merged_ct = 0

    for r in rows:
        steps_in = []
        for st in r["steps"]:
            st2 = dict(st)
            st2["content"] = clean_text_v21(str(st.get("content") or ""), strip_synthetic_wrappers=False)
            steps_in.append(st2)
        if merge_computer_terminal or drop_standalone_terminate:
            new_steps, new_omap, st_info = merge_computer_terminal_steps(
                steps_in,
                r.get("orig_step_map"),
                drop_standalone_terminate=drop_standalone_terminate,
            )
            tot_merged += st_info["n_merged_ct"]
            tot_standalone += st_info["n_standalone_ct"]
            tot_term += st_info["n_dropped_term"]
        else:
            new_steps = steps_in
            new_omap = list(r.get("orig_step_map") or range(len(steps_in)))
        gt_orig = int(r["gt_orig"])
        # Store None (never -1) when gt_orig sat on a merged Computer_terminal step so steps[-1] can never be indexed.
        gt_local: int | None = new_omap.index(gt_orig) if gt_orig in new_omap else None
        if gt_local is not None:
            gt_preserved += 1
        else:
            gt_on_merged_ct += 1
        r2 = dict(r)
        r2["steps"] = new_steps
        r2["orig_step_map"] = new_omap
        r2["gt_local"] = gt_local
        out.append(r2)

    return out, {
        "n_traces": len(out),
        "n_merged_ct": tot_merged,
        "n_standalone_ct": tot_standalone,
        "n_dropped_term": tot_term,
        "gt_preserved": gt_preserved,
        "gt_lost_to_ct_merge": gt_on_merged_ct,
    }
