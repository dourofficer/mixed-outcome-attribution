"""StandardizeV2.2 helpers for C010 Pillar 1E (`p1e_scaled_clean_p1_push`).

Self-contained module importing only from `src.utils.*` (never edits or imports from P1C/P1D).

Inputs
    record               raw trajectories-v3 / v3.1 M1 or Captain record (or eval_suite_v2 eval record)
    synthetic_repo_root  path to ../multi-step-synthetic containing M1 raw_llm_calls_dir

Outputs
    clean_text_v22                   anonymizes host paths, strips raw PNG base64, synthetic wrappers/echoes, ## ANSWER/## REASON, canonicalizes SERP brands
    normalize_serp_brand_v22         canonicalizes Google/Bing/DuckDuckGo SERP headers & URLs symmetrically across train/val/test
    strip_trailing_standalone_terminate_steps  symmetrically pops trailing standalone TERMINATE stop turns while preserving interior turns
    is_infra_crash_trace             symmetrically flags Enroot mount/disk-full & OpenAI-400 context-overflow crashes
    is_captain_clean_eligible        symmetric filter applied to BOTH ww_ag_view_merged AND te_cap_view (0 timeout rescues!)
    is_m1_timeout_rescue             flags M1 is_timeout & outcome_y==1 traces for symmetric cleanup
    classify_m1_serp_engine          returns 'only_google' | 'only_ddg' | 'both_or_other' | 'no_serp'
    split_m1_te_initial_plan         splits te_m1_view's merged initial Orchestrator turn into Step-0 Fact Sheet + Step-1 Plan
    fix_te_m1_eval_step1_role        losslessly fixes TE-M1 eval step[1] Initial Plan turns mislabeled WebSurfer/Coder
    assign_fixed_dual_view           deterministic 50/50 task-level view assignment (fixed across all epochs)
    render_m1_dual_views_v22         renders 'te_m1_view_v22' (Step-0/1 split + WebSurfer Reasoning) and 'ww_hc_view' (Updated Ledger)
    render_captain_dual_views_v22    renders 'ww_ag_view_merged' and cleaned 'te_cap_view' with trailing TERMINATE stripped
    standardize_ww_ag_eval_v22       canonical Computer_terminal merge + trailing TERMINATE strip on WW-AG eval (gt_local=None if lost)
    standardize_eval_split_v22       unified StandardizeV2.2 eval transform for WW-HC, TE-M1, and TE-Cap (0 gold steps lost)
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
    strip_trailing_terminate,
)

# ---- Global path, base64, header, and synthetic harness wrapper patterns ----

_LOCAL_HOST_PATH_RE = re.compile(r"/local/thanhdo(?:/[^\s'\"`)\]]*)?", re.IGNORECASE)
_EXPORT_HOME_PATH_RE = re.compile(r"/export/home\d*(?:/[^\s'\"`)\]]*)?", re.IGNORECASE)
_RAW_PNG_B64_RE = re.compile(r"iVBORw0KGgo[A-Za-z0-9+/=]{100,}")
_INLINE_ANSWER_REASON_HDR_RE = re.compile(
    r"(?m)^[ \t]*##[ \t]*(?:ANSWER|REASON)[ \t]*:?[ \t]*",
    re.IGNORECASE,
)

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
_PRE_SURVEY_MARKER_RE = re.compile(r"(?m)^[ \t]*\[Pre-survey response provided below\][ \t]*\n?", re.IGNORECASE)
_FACT_SYNTH_DATE_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*•]|\d+\.)?[ \t]*\*{0,2}(?:Current Date|Today's date)\*{0,2}:?[ \t]*\*{0,2}[ \t]*2026-12-\d{2}[^\n]*\n?",
    re.IGNORECASE,
)
_FACT_SYNTH_SYS_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*•]|\d+\.)?[ \t]*\*{0,2}System(?: Environment)?\*{0,2}:?[ \t]*\*{0,2}[ \t]*Linux 6\.8\.0-51-generic[^\n]*\n?",
    re.IGNORECASE,
)
_FACT_SYNTH_SUDO_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*•]|\d+\.)?[ \t]*(?:\*{0,2}Constraint\*{0,2}:?[ \t]*\*{0,2}[ \t]*)?(?:No `?sudo`? usage allowed|Do not use `?sudo`?)[^\n]*\n?",
    re.IGNORECASE,
)
_FACT_SYNTH_OUTFMT_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*•]|\d+\.)?[ \t]*\*{0,2}Output format(?: requirement)?\*{0,2}:?[^\n]*(?:##[ \t]*ANSWER|'terminate')[^\n]*\n?",
    re.IGNORECASE,
)

# ---- Symmetric SERP brand canonicalization patterns (Google / Bing / DuckDuckGo) ----

_SERP_HOMEPAGE_MD_RE = re.compile(
    r"\[(?:Google|Bing|DuckDuckGo)\]\(https?://(?:www\.)?(?:google\.[a-z.]+|bing\.com|duckduckgo\.com)/?\)",
    re.IGNORECASE,
)
_SERP_RESULT_MD_RE = re.compile(
    r"\[([^\]]+)\]\((https?://(?:www\.)?(?:google\.[a-z.]+/search|bing\.com/search|(?:html\.|lite\.)?duckduckgo\.com/)\?[^)\s]+)\)",
    re.IGNORECASE,
)
_SERP_BARE_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:google\.[a-z.]+/search|bing\.com/search|(?:html\.|lite\.)?duckduckgo\.com/)\?(?:[^\s)\"']*?&)?q=([^&\s)\"']+)[^\s)\"']*",
    re.IGNORECASE,
)
_SERP_TITLE_SUFFIX_RE = re.compile(
    r"\s*(?:-\s*(?:Google Search|Bing|DuckDuckGo|Search)|at\s+DuckDuckGo)\s*$",
    re.IGNORECASE,
)
_SERP_Q_PARAM_RE = re.compile(r"[?&]q=([^&\s)\"']+)")
_WS_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "web_search",
        "visit_url",
        "click",
        "scroll_down",
        "scroll_up",
        "input_text",
        "summarize_page",
        "answer_question",
        "find_on_page_ctrl_f",
        "history_back",
        "hover",
        "sleep",
        "stop_action",
    }
)

# ---- Infra crash & Captain phantom-rescue / structural detectors ----

_INFRA_CAP_RE = re.compile(
    r"enroot-mount:\s*failed to mount|No space left on device|too many open files|errno 23",
    re.IGNORECASE,
)
_INFRA_M1_RE = re.compile(
    r"enroot-mount:\s*failed to mount|No space left on device|too many open files|errno 23|"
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
    r"unable to find|could not find the (?:exact|specific)|did not complete|"
    r"continues to fail|sufficient historical knowledge|unable to access",
    re.IGNORECASE,
)
_CAP_GIVEUP_RE = re.compile(
    r"cannot provide a verified answer|exhausted multiple search|terminate the conversation as I cannot|"
    r"unable to proceed|cannot proceed further|"
    r"continues to fail.*(?:however|sufficient)|sufficient historical knowledge|"
    r"tools are failing|unable to access",
    re.IGNORECASE,
)
_CAP_MGR_START_PREFIX = "You are given: (1) a task and advises from your manager"
_STANDALONE_TERM_RE = re.compile(r"^[\s*_`'\"]*TERMINATE[\s*_`'\".!]*$", re.IGNORECASE)
_SEL_SPK_CT_RE = re.compile(r"^Select next speaker:\s*Computer_?terminal\b", re.IGNORECASE)
_CT_BLOCK_MARKER = "\n\n[Computer_terminal]:"

# ---- M1 te_m1_view Step-0 / Step-1 split & TE-M1 eval role-fix patterns ----

_M1_FACT_MARKER = "Here is an initial fact sheet to consider:"
_M1_PLAN_MARKER = "Here is the plan to follow as best as possible:"
_M1_PLAN_PREAMBLE_RE = re.compile(
    r"^Here is the plan to (?:address|solve)[^\n]*:\s*",
    re.IGNORECASE,
)
_M1_BROWSER_ACTION_START_RE = re.compile(
    r"^(?:Reasoning:\s.*?\n\n)?I (?:typed|clicked|scrolled|visited|went back|hovered|opened|summarized|answered|searched)\b",
    re.IGNORECASE | re.DOTALL,
)


def normalize_serp_brand_v22(text: str) -> str:
    """Symmetrically canonicalize Google/Bing/DuckDuckGo SERP headers & query URLs across train/val/test.

    Preserves 100% of search queries (q=...) and all non-SERP webpage titles, snippets, and URLs.
    """
    s = str(text or "")
    low = s.lower()
    if ("google." not in low) and ("bing.com" not in low) and ("duckduckgo.com" not in low):
        return s

    s = _SERP_HOMEPAGE_MD_RE.sub("[Search Engine](https://search.local/)", s)

    def _repl_serp_md(m: re.Match[str]) -> str:
        raw_title = m.group(1)
        raw_url = m.group(2)
        q_m = _SERP_Q_PARAM_RE.search(raw_url)
        canon_url = f"https://search.local/search?q={q_m.group(1)}" if q_m else "https://search.local/search"
        clean_title = _SERP_TITLE_SUFFIX_RE.sub("", raw_title).strip()
        label = f"{clean_title} - Web Search" if clean_title else "Web Search"
        return f"[{label}]({canon_url})"

    s = _SERP_RESULT_MD_RE.sub(_repl_serp_md, s)
    s = _SERP_BARE_URL_RE.sub(r"https://search.local/search?q=\1", s)
    return s


def strip_trailing_standalone_terminate_steps(
    steps: Sequence[dict[str, Any]],
    orig_step_map: Sequence[int] | None = None,
    *,
    strip_trailing_empty: bool = False,
) -> tuple[list[dict[str, Any]], list[int], int]:
    """Symmetrically strip trailing standalone TERMINATE stop turns while preserving all interior turns.

    Keeps orig_step_map exact and never empties a 1-step trajectory.
    """
    out_steps = [dict(st) for st in steps]
    out_omap = list(orig_step_map) if orig_step_map is not None else list(range(len(out_steps)))
    if len(out_omap) != len(out_steps):
        raise ValueError(f"steps ({len(out_steps)}) and orig_step_map ({len(out_omap)}) length mismatch")

    n_stripped = 0
    while len(out_steps) > 1:
        tail_txt = str(out_steps[-1].get("content") or "").strip()
        if (strip_trailing_empty and not tail_txt) or _STANDALONE_TERM_RE.match(tail_txt):
            out_steps.pop()
            out_omap.pop()
            n_stripped += 1
        else:
            break

    if out_steps:
        last_txt = str(out_steps[-1].get("content") or "")
        cleaned_last = strip_trailing_terminate(last_txt)
        if cleaned_last:
            out_steps[-1]["content"] = cleaned_last

    for idx, st in enumerate(out_steps):
        st["index"] = idx
    return out_steps, out_omap, n_stripped


def clean_text_v22(text: str, *, strip_synthetic_wrappers: bool = False) -> str:
    """Apply lossless V2.2 text cleanup symmetrically across train & eval."""
    s = str(text or "")
    if strip_synthetic_wrappers:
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
        if "pre-survey response provided below" in s.lower():
            s = _PRE_SURVEY_MARKER_RE.sub("", s)
        if "2026-12-" in s:
            s = _FACT_SYNTH_DATE_LINE_RE.sub("", s)
        if "Linux 6.8.0-51-generic" in s:
            s = _FACT_SYNTH_SYS_LINE_RE.sub("", s)
        if "sudo" in s.lower():
            s = _FACT_SYNTH_SUDO_LINE_RE.sub("", s)
        if "output format" in s.lower():
            s = _FACT_SYNTH_OUTFMT_LINE_RE.sub("", s)
    if "/local/thanhdo" in s.lower():
        s = _LOCAL_HOST_PATH_RE.sub("/workspace", s)
    if "/export/home" in s.lower():
        s = _EXPORT_HOME_PATH_RE.sub("/workspace", s)
    if "iVBORw0KGgo" in s:
        s = _RAW_PNG_B64_RE.sub("<image_omitted>", s)
    if "##" in s:
        s = _INLINE_ANSWER_REASON_HDR_RE.sub("", s)
    s = normalize_serp_brand_v22(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _is_computer_terminal_role(role: str) -> bool:
    r = str(role or "").strip().lower().replace(" ", "_")
    return r in ("computer_terminal", "computerterminal", "terminal")


def is_infra_crash_trace(record: dict[str, Any], *, system: str) -> bool:
    """Symmetrically flag infrastructure crashes (Enroot mount/disk-full, ENFILE, OpenAI-400)."""
    pat = _INFRA_M1_RE if system == "magentic_one" else _INFRA_CAP_RE
    for st in record.get("steps") or []:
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


def is_captain_clean_eligible(record: dict[str, Any]) -> bool:
    """Symmetric eligibility gate for BOTH Captain views (`ww_ag_view_merged` AND `te_cap_view`).

    Eliminates P1D's 156/700 (22.3%) `te_cap_view` timeout-rescue false-pass contamination symmetrically across y=0/1:
      1. Rejects all `is_timeout == True` cutoffs (prevents broken-tool parametric rescues and timeout shortcuts),
      2. Rejects traces ending with unexecuted search/scrape Python code,
      3. Rejects traces where outer Orchestrator's final summary (`te_cap_steps`) reports failure/tool breakage/rescue,
      4. Rejects `outcome_y == 1` traces where final non-CT step explicitly gives up or rescues from parametric memory.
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
            for s in raw_te[-4:]
            if str(s.get("agent") or "") == "Orchestrator"
        )
        if te_tail and _CAP_ORCH_FAIL_RE.search(te_tail):
            return False
    return True


def is_m1_timeout_rescue(record: dict[str, Any]) -> bool:
    """Flag M1 traces that hit max-round timeout yet were still labeled outcome_y == 1."""
    return bool(record.get("is_timeout")) and int(record.get("outcome_y", 0)) == 1


def classify_m1_serp_engine(steps: Sequence[dict[str, Any]]) -> str:
    """Classify which search engine appears in M1 WebSurfer steps to enable 50/50 SERP stratification."""
    tl_parts = [
        str(st.get("content") or "").lower()
        for st in steps
        if "websurfer" in str(st.get("agent") or st.get("source") or "").lower()
    ]
    tl = "\n".join(tl_parts)
    has_google = ("google.com" in tl) or ("google search" in tl)
    has_ddg = ("duckduckgo" in tl) or ("duck.ai" in tl)
    has_bing = ("bing.com" in tl)
    if (has_google and has_ddg) or has_bing:
        return "both_or_other"
    if has_google:
        return "only_google"
    if has_ddg:
        return "only_ddg"
    return "no_serp"


def split_m1_te_initial_plan(steps: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Split `te_m1_view`'s merged initial Orchestrator turn into Step-0 Fact Sheet + Step-1 Plan.

    Strips the ~4.5k-char team-assembly boilerplate ('We are working to address... To answer this request...')
    so `te_m1_view_v22` matches `TE-M1` eval's exact Step-0 (Facts) / Step-1 (Plan) / Step-2 (Command) / Step-3 (WebSurfer) layout.
    """
    out: list[dict[str, Any]] = []
    did_split = 0
    for st in steps:
        ag = str(st.get("agent") or "")
        txt = str(st.get("content") or "")
        if (
            not did_split
            and ag == "Orchestrator"
            and _M1_FACT_MARKER in txt
            and _M1_PLAN_MARKER in txt
        ):
            p_fact = txt.find(_M1_FACT_MARKER)
            p_plan = txt.find(_M1_PLAN_MARKER, p_fact + len(_M1_FACT_MARKER))
            if p_fact >= 0 and p_plan > p_fact:
                fact_txt = txt[p_fact + len(_M1_FACT_MARKER) : p_plan].strip()
                plan_txt = txt[p_plan + len(_M1_PLAN_MARKER) :].strip()
                plan_txt = _M1_PLAN_PREAMBLE_RE.sub("", plan_txt).strip()
                if fact_txt and plan_txt:
                    st0 = dict(st)
                    st0["index"] = len(out)
                    st0["agent"] = "Orchestrator"
                    st0["content"] = fact_txt
                    out.append(st0)

                    st1 = dict(st)
                    st1["index"] = len(out)
                    st1["agent"] = "Orchestrator"
                    st1["content"] = plan_txt
                    out.append(st1)
                    did_split = 1
                    continue
        st_c = dict(st)
        st_c["index"] = len(out)
        out.append(st_c)
    return out, did_split


def fix_te_m1_eval_step1_role(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Losslessly fix raw TraceElephant `TE-M1` step[1] Initial Plan turns mis-tagged as WebSurfer/Coder.

    Only re-tags step[1] -> Orchestrator when:
      - len(steps) >= 3, steps[0].agent == 'Orchestrator', steps[1].agent != 'Orchestrator',
      - not has_toolcall, not obs_attached,
      - content does not start with a browser/tool action ('I typed/clicked/scrolled/visited/...').
    Preserves orig_step_map, gt_orig, and step count 100% identically.
    """
    out: list[dict[str, Any]] = []
    n_fixed = 0
    for r in rows:
        steps = [dict(st) for st in r["steps"]]
        if (
            len(steps) >= 3
            and str(steps[0].get("agent") or "") == "Orchestrator"
            and str(steps[1].get("agent") or "") != "Orchestrator"
            and not bool(steps[1].get("has_toolcall"))
            and not bool(steps[1].get("obs_attached"))
            and not _M1_BROWSER_ACTION_START_RE.match(str(steps[1].get("content") or "").lstrip())
        ):
            steps[1]["orig_raw_agent_before_v22"] = steps[1]["agent"]
            steps[1]["agent"] = "Orchestrator"
            n_fixed += 1
        r2 = dict(r)
        r2["steps"] = steps
        out.append(r2)
    return out, {"n_traces": len(out), "n_step1_fixed": n_fixed}


def assign_fixed_dual_view(task_id: str, view_a: str, view_b: str) -> str:
    """Deterministic fixed 50/50 task-level view assignment (NEVER alternates across epochs)."""
    h = int(hashlib.sha1(str(task_id).encode("utf-8")).hexdigest()[:8], 16)
    return view_a if (h % 2 == 0) else view_b


def _clean_json_strings(obj: Any, *, strip_synthetic_wrappers: bool = True) -> Any:
    if isinstance(obj, str):
        s = apply_global_hygiene(obj, strip_metadata=True, strip_headers=True, strip_terminate=True)
        return clean_text_v22(s, strip_synthetic_wrappers=strip_synthetic_wrappers)
    if isinstance(obj, dict):
        return {k: _clean_json_strings(v, strip_synthetic_wrappers=strip_synthetic_wrappers) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json_strings(v, strip_synthetic_wrappers=strip_synthetic_wrappers) for v in obj]
    return obj


def _extract_output_content_fast(fp: Path) -> str:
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


def _extract_m1_websurfer_reasonings(llm_calls_dir: Path | None) -> list[tuple[str, str]]:
    """Extract chronological WebSurfer (action_prefix, 'Reasoning: <thought>') pairs from raw llm_calls/*.json."""
    if llm_calls_dir is None or not llm_calls_dir.is_dir():
        return []
    out: list[tuple[str, str]] = []
    for fp in sorted(llm_calls_dir.glob("*.json")):
        try:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if '"tool_calls"' not in raw and "'tool_calls'" not in raw:
            continue
        try:
            doc = json.loads(raw)
        except Exception:
            continue
        msg = ((doc.get("output") or {}).get("choices") or [{}])[0].get("message") or {}
        if not isinstance(msg, dict):
            continue
        tcs = msg.get("tool_calls") or []
        if not isinstance(tcs, list) or not tcs:
            continue
        fn_obj = (tcs[0] or {}).get("function") if isinstance(tcs[0], dict) else None
        if not isinstance(fn_obj, dict):
            continue
        fn_name = str(fn_obj.get("name") or "").strip().lower()
        if fn_name not in _WS_TOOL_NAMES:
            continue
        raw_args = fn_obj.get("arguments") or "{}"
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = {}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        if not isinstance(args_obj, dict):
            args_obj = {}

        thought = str(msg.get("content") or "").strip()
        if (not thought) or thought.startswith("{"):
            thought = str(args_obj.get("reasoning") or args_obj.get("explanation") or "").strip()
        if not thought:
            continue
        thought = clean_text_v22(thought, strip_synthetic_wrappers=True)
        thought = re.sub(r"^Reasoning:\s*", "", thought, flags=re.IGNORECASE).strip()
        if not thought:
            continue

        act_pref = ""
        if fn_name == "web_search":
            q = str(args_obj.get("query") or "").strip().lower()[:28]
            act_pref = f"i typed '{q}" if q else "i typed '"
        elif fn_name == "visit_url":
            act_pref = "i visited"
        elif fn_name == "click":
            act_pref = "i clicked"
        elif fn_name == "scroll_down":
            act_pref = "i scrolled down"
        elif fn_name == "scroll_up":
            act_pref = "i scrolled up"
        elif fn_name == "input_text":
            act_pref = "i typed '"
        elif fn_name == "summarize_page":
            act_pref = "i summarized"
        elif fn_name == "answer_question":
            act_pref = "i answered"
        elif fn_name == "find_on_page_ctrl_f":
            act_pref = "i searched"
        elif fn_name == "history_back":
            act_pref = "i went back"
        elif fn_name == "hover":
            act_pref = "i hovered"

        out.append((act_pref, f"Reasoning: {thought}"))
    return out


def render_m1_dual_views_v22(
    record: dict[str, Any],
    *,
    synthetic_repo_root: Path | None = None,
    need_ww_hc_view: bool = True,
    need_te_m1_view: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Render StandardizeV2.2 M1 views:
      - 'te_m1_view_v22': Step-0 Fact Sheet + Step-1 Plan split + WebSurfer 'Reasoning:' prefix (matches TE-M1)
      - 'ww_hc_view': interleaves real 'Updated Ledger:\\n{...JSON...}' turns + 'Initial plan:\\n\\n' header (mirrors WW-HC)
    """
    base = standardize_m1_train_trace(record)
    base["prompt"] = clean_text_v22(str(base.get("prompt") or ""), strip_synthetic_wrappers=True)
    cleaned_steps: list[dict[str, Any]] = []
    for st in base["steps"]:
        c = clean_text_v22(str(st.get("content") or ""), strip_synthetic_wrappers=True)
        if not c:
            continue
        cleaned_steps.append({"index": len(cleaned_steps), "agent": st["agent"], "content": c})

    cleaned_steps, _, n_term_stripped = strip_trailing_standalone_terminate_steps(cleaned_steps)

    raw_dir = str(record.get("raw_llm_calls_dir") or "").strip()
    lc_dir: Path | None = None
    if raw_dir:
        p = Path(raw_dir)
        lc_dir = p if p.is_absolute() else (synthetic_repo_root / p if synthetic_repo_root is not None else p)

    te_steps, did_split = split_m1_te_initial_plan(cleaned_steps)
    ws_rsns = _extract_m1_websurfer_reasonings(lc_dir) if need_te_m1_view else []
    n_ws_rsn = 0
    if ws_rsns:
        ws_ptr = 0
        for st in te_steps:
            if st["agent"] != "WebSurfer":
                continue
            txt = str(st["content"])
            if txt.lstrip().startswith("Reasoning:") or ws_ptr >= len(ws_rsns):
                continue
            low_txt = txt.lstrip().lower()
            matched_idx: int | None = None
            for look in range(ws_ptr, min(len(ws_rsns), ws_ptr + 3)):
                pref = ws_rsns[look][0]
                if (pref and low_txt.startswith(pref)) or (pref == "" and look == ws_ptr):
                    matched_idx = look
                    break
            if matched_idx is not None:
                st["content"] = f"{ws_rsns[matched_idx][1]}\n\n{txt}"
                n_ws_rsn += 1
                ws_ptr = matched_idx + 1

    te_view = dict(base)
    te_view["steps"] = te_steps
    te_view["n_steps"] = len(te_steps)
    te_view["last_step_chars"] = len(te_steps[-1]["content"]) if te_steps else 0
    te_view["view"] = "te_m1_view_v22"

    if not need_ww_hc_view:
        return (
            te_view,
            te_view,
            {
                "n_ledgers_found": 0,
                "n_ledgers_inserted": 0,
                "has_ledgers": 0,
                "te_split_init": did_split,
                "n_ws_reasoning_inserted": n_ws_rsn,
                "n_trailing_term_stripped": n_term_stripped,
            },
        )

    ledgers = _extract_m1_ledgers(lc_dir)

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

    ww_steps, _, n_ww_term = strip_trailing_standalone_terminate_steps(ww_steps)
    ww_view = dict(base)
    ww_view["steps"] = ww_steps
    ww_view["n_steps"] = len(ww_steps)
    ww_view["last_step_chars"] = len(ww_steps[-1]["content"]) if ww_steps else 0
    ww_view["view"] = "ww_hc_view"

    stats = {
        "n_ledgers_found": len(ledgers),
        "n_ledgers_inserted": n_inserted,
        "has_ledgers": 1 if n_inserted > 0 else 0,
        "te_split_init": did_split,
        "n_ws_reasoning_inserted": n_ws_rsn,
        "n_trailing_term_stripped": n_term_stripped + n_ww_term,
    }
    return te_view, ww_view, stats


def _is_satisfied_ledger_text(ledger_text: str) -> bool:
    """Detect Magentic-One's final is_request_satisfied=true progress ledger."""
    low = ledger_text.lower()
    idx = low.find('"is_request_satisfied"')
    if idx < 0:
        return False
    window = low[idx : idx + 600]
    return '"answer": true' in window


def _is_m1_plan_or_facts_step(text: str) -> bool:
    t = text.lstrip()
    return _is_m1_initial_plan(t) or t.startswith(("Here's the updated fact sheet", "### Root Cause of Failure"))


def upgrade_te_m1_steps_to_v24(
    te_steps: Sequence[dict[str, Any]],
    ledgers: Sequence[tuple[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Upgrade te_m1_view_v22 steps into StandardizeV2.4 te_m1_view_v24 mirroring fixed eval_te_m1_v24:
      1. Keeps Step-0 Fact Sheet, Step-1 Initial Plan, mid-stall replans, and final Orchestrator synthesis.
      2. Replaces each intermediate Orchestrator delegation 1-for-1 with its full 'Updated Ledger:\\n{JSON}'.
      3. Inserts trailing is_request_satisfied=true ledger right before final Orchestrator synthesis when present.
      4. Merges standalone ComputerTerminal steps inline as '\\n\\n[ComputerTerminal]:\\n<stdout>'.
    """
    raw = [dict(st) for st in te_steps]
    n_raw = len(raw)
    if n_raw == 0:
        return [], {"n_ledgers_found": len(ledgers), "n_ledgers_replaced": 0, "n_final_ledger_inserted": 0, "n_ct_merged": 0}

    # Identify the first two non-user Orchestrator steps (Step-0 facts + Step-1 initial plan) and final Orchestrator synthesis.
    non_user_indices = [i for i, st in enumerate(raw) if str(st.get("agent") or "").strip().lower() not in ("user", "human")]
    init_orch_set: set[int] = set()
    for pos_k, idx in enumerate(non_user_indices[:2]):
        if str(raw[idx].get("agent") or "") == "Orchestrator":
            if pos_k == 0 or _is_m1_plan_or_facts_step(str(raw[idx].get("content") or "")) or (
                pos_k == 1 and str(raw[non_user_indices[0]].get("agent") or "") == "Orchestrator"
            ):
                init_orch_set.add(idx)
    final_orch_idx = non_user_indices[-1] if (non_user_indices and str(raw[non_user_indices[-1]].get("agent") or "") == "Orchestrator") else -1

    # Pre-count remaining intermediate Orchestrator delegation slots for safe fallback matching.
    deleg_indices = [
        i
        for i, st in enumerate(raw)
        if str(st.get("agent") or "") == "Orchestrator"
        and i not in init_orch_set
        and i != final_orch_idx
        and not _is_m1_plan_or_facts_step(str(st.get("content") or ""))
    ]
    deleg_set = set(deleg_indices)

    out_steps: list[dict[str, Any]] = []
    led_ptr = 0
    n_replaced = 0
    n_final_inserted = 0
    n_ct_merged = 0

    for i, st in enumerate(raw):
        ag = str(st.get("agent") or "")
        txt = str(st.get("content") or "").strip()
        if not txt:
            continue

        if _is_computer_terminal_role(ag):
            if (
                out_steps
                and str(out_steps[-1].get("agent") or "").strip().lower() not in ("user", "human")
                and not _is_computer_terminal_role(str(out_steps[-1].get("agent") or ""))
            ):
                out_steps[-1]["content"] = (str(out_steps[-1]["content"]).rstrip() + "\n\n[ComputerTerminal]:\n" + txt).strip()
                n_ct_merged += 1
                continue

        if i == final_orch_idx and led_ptr < len(ledgers):
            # Insert trailing is_request_satisfied=true ledger right before final Orchestrator synthesis.
            for look in range(led_ptr, len(ledgers)):
                if _is_satisfied_ledger_text(ledgers[look][1]):
                    out_steps.append({"index": len(out_steps), "agent": "Orchestrator", "content": ledgers[look][1]})
                    n_final_inserted += 1
                    led_ptr = look + 1
                    break

        if i in deleg_set and led_ptr < len(ledgers):
            txt_norm = re.sub(r"\s+", " ", txt).strip().lower()[:60]
            chosen: int | None = None
            for look in range(led_ptr, min(len(ledgers), led_ptr + 4)):
                l_pref = ledgers[look][0]
                if l_pref and (l_pref[:30] in txt_norm or txt_norm[:30] in l_pref):
                    chosen = look
                    break
            if chosen is None and not _is_satisfied_ledger_text(ledgers[led_ptr][1]):
                chosen = led_ptr
            if chosen is not None:
                out_steps.append({"index": len(out_steps), "agent": "Orchestrator", "content": ledgers[chosen][1]})
                n_replaced += 1
                led_ptr = chosen + 1
                continue

        out_steps.append({"index": len(out_steps), "agent": ag, "content": txt})

    out_steps, _, _ = strip_trailing_standalone_terminate_steps(out_steps, strip_trailing_empty=True)
    return out_steps, {
        "n_ledgers_found": len(ledgers),
        "n_ledgers_replaced": n_replaced,
        "n_final_ledger_inserted": n_final_inserted,
        "n_ct_merged": n_ct_merged,
    }


def render_m1_dual_views_v24(
    record: dict[str, Any],
    *,
    synthetic_repo_root: Path | None = None,
    need_ww_hc_view: bool = True,
    need_te_m1_view: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Render StandardizeV2.4 M1 views: unified full-ledger 'te_m1_view_v24' + 'ww_hc_view'."""
    te_v22, ww_view, base_stats = render_m1_dual_views_v22(
        record,
        synthetic_repo_root=synthetic_repo_root,
        need_ww_hc_view=need_ww_hc_view,
        need_te_m1_view=need_te_m1_view,
    )
    if not need_te_m1_view:
        return te_v22, ww_view, base_stats

    raw_dir = str(record.get("raw_llm_calls_dir") or "").strip()
    lc_dir: Path | None = None
    if raw_dir:
        p = Path(raw_dir)
        lc_dir = p if p.is_absolute() else (synthetic_repo_root / p if synthetic_repo_root is not None else p)
    ledgers = _extract_m1_ledgers(lc_dir)
    te_steps_v24, up_stats = upgrade_te_m1_steps_to_v24(te_v22["steps"], ledgers)
    te_v24 = dict(te_v22)
    te_v24["steps"] = te_steps_v24
    te_v24["n_steps"] = len(te_steps_v24)
    te_v24["last_step_chars"] = len(te_steps_v24[-1]["content"]) if te_steps_v24 else 0
    te_v24["view"] = "te_m1_view_v24"

    merged_stats = dict(base_stats)
    merged_stats.update({f"te_v24_{k}": v for k, v in up_stats.items()})
    return te_v24, ww_view, merged_stats


def merge_computer_terminal_steps(
    steps: Sequence[dict[str, Any]],
    orig_step_map: Sequence[int] | None = None,
    *,
    drop_standalone_terminate: bool = False,
) -> tuple[list[dict[str, Any]], list[int], dict[str, int]]:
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
    starts = [
        i
        for i, st in enumerate(steps)
        if str(st.get("content") or "").lstrip().startswith(_CAP_MGR_START_PREFIX)
    ]
    if len(starts) <= 1:
        return [dict(st, index=i) for i, st in enumerate(steps)], 0

    chosen_start = starts[-1]
    if len(steps) - chosen_start < 2:
        for s_idx in reversed(starts[:-1]):
            if len(steps) - s_idx >= 2:
                chosen_start = s_idx
                break
    sliced = [dict(st, index=i) for i, st in enumerate(steps[chosen_start:])]
    return sliced, 1


def clean_te_cap_steps_v22(steps: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cleaned: list[dict[str, Any]] = []
    n_orch_ct_stripped = 0
    n_sel_ct_dropped = 0
    n_dup_sel_dropped = 0

    for st in steps:
        ag = str(st.get("agent") or "Orchestrator").strip()
        c = clean_text_v22(str(st.get("content") or ""), strip_synthetic_wrappers=True)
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


def render_captain_dual_views_v22(
    record: dict[str, Any],
    *,
    merge_computer_terminal: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Render StandardizeV2.2 Captain dual views: `ww_ag_view_merged` and cleaned `te_cap_view`."""
    views = render_captain_dual_views(record)
    ww = dict(views["ww_ag_view"])
    ww["prompt"] = clean_text_v22(str(ww.get("prompt") or ""), strip_synthetic_wrappers=True)
    ww_steps_clean = []
    for st in ww["steps"]:
        c = clean_text_v22(str(st.get("content") or ""), strip_synthetic_wrappers=True)
        if not c:
            continue
        ww_steps_clean.append({"index": len(ww_steps_clean), "agent": st["agent"], "content": c})

    ww_steps_clean, was_sliced = slice_last_captain_groupchat(ww_steps_clean)
    ww_steps_clean, _, n_tr_term_pre = strip_trailing_standalone_terminate_steps(ww_steps_clean)
    ct_stats = {"n_merged_ct": 0, "n_standalone_ct": 0, "n_dropped_term": 0}
    if merge_computer_terminal:
        ww_steps_clean, _, ct_stats = merge_computer_terminal_steps(
            ww_steps_clean, drop_standalone_terminate=False
        )
    ww_steps_clean, _, n_tr_term_post = strip_trailing_standalone_terminate_steps(ww_steps_clean)
    ww["steps"] = ww_steps_clean
    ww["n_steps"] = len(ww_steps_clean)
    ww["last_step_chars"] = len(ww_steps_clean[-1]["content"]) if ww_steps_clean else 0
    ww["view"] = "ww_ag_view_merged" if merge_computer_terminal else "ww_ag_view"

    te_ok = "te_cap_view" in views
    te = dict(views["te_cap_view"] if te_ok else ww)
    te["prompt"] = clean_text_v22(str(te.get("prompt") or ""), strip_synthetic_wrappers=True)
    te_steps_clean, te_clean_stats = clean_te_cap_steps_v22(te["steps"])
    te_steps_clean, _, n_te_term = strip_trailing_standalone_terminate_steps(te_steps_clean)
    te["steps"] = te_steps_clean
    te["n_steps"] = len(te_steps_clean)
    te["last_step_chars"] = len(te_steps_clean[-1]["content"]) if te_steps_clean else 0
    te["view"] = "te_cap_view" if te_ok else "ww_ag_fallback"

    return ww, te, {
        "te_cap_ok": 1 if te_ok else 0,
        "ww_sliced_multi_gc": was_sliced,
        "n_trailing_term_stripped": n_tr_term_pre + n_tr_term_post + n_te_term,
        **ct_stats,
        **te_clean_stats,
    }


def standardize_ww_ag_eval_v22(
    rows: Sequence[dict[str, Any]],
    *,
    merge_computer_terminal: bool = True,
    strip_trailing_standalone_terminate: bool = True,
    strip_trailing_empty: bool = False,
    drop_standalone_terminate: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out: list[dict[str, Any]] = []
    tot_merged = 0
    tot_standalone = 0
    tot_term = 0
    tot_trailing_term = 0
    gt_preserved = 0
    gt_on_merged_ct = 0

    for r in rows:
        steps_in = []
        omap_in = list(r.get("orig_step_map") or range(len(r["steps"])))
        for st in r["steps"]:
            st2 = dict(st)
            st2["content"] = clean_text_v22(str(st.get("content") or ""), strip_synthetic_wrappers=False)
            steps_in.append(st2)
        if strip_trailing_standalone_terminate:
            steps_in, omap_in, n_tr = strip_trailing_standalone_terminate_steps(
                steps_in, omap_in, strip_trailing_empty=strip_trailing_empty
            )
            tot_trailing_term += n_tr
        if merge_computer_terminal or drop_standalone_terminate:
            new_steps, new_omap, st_info = merge_computer_terminal_steps(
                steps_in,
                omap_in,
                drop_standalone_terminate=drop_standalone_terminate,
            )
            tot_merged += st_info["n_merged_ct"]
            tot_standalone += st_info["n_standalone_ct"]
            tot_term += st_info["n_dropped_term"]
        else:
            new_steps = steps_in
            new_omap = omap_in
        if strip_trailing_standalone_terminate:
            new_steps, new_omap, n_tr2 = strip_trailing_standalone_terminate_steps(
                new_steps, new_omap, strip_trailing_empty=strip_trailing_empty
            )
            tot_trailing_term += n_tr2
        gt_orig = int(r["gt_orig"])
        gt_local: int | None = new_omap.index(gt_orig) if gt_orig in new_omap else None
        if gt_local is not None:
            gt_preserved += 1
        else:
            gt_on_merged_ct += 1
        r2 = dict(r)
        r2["prompt"] = clean_text_v22(str(r.get("prompt") or ""), strip_synthetic_wrappers=False)
        r2["steps"] = new_steps
        r2["orig_step_map"] = new_omap
        r2["gt_local"] = gt_local
        out.append(r2)

    return out, {
        "n_traces": len(out),
        "n_merged_ct": tot_merged,
        "n_standalone_ct": tot_standalone,
        "n_dropped_term": tot_term,
        "n_trailing_term_stripped": tot_trailing_term,
        "gt_preserved": gt_preserved,
        "gt_lost_to_ct_merge": gt_on_merged_ct,
    }


def standardize_eval_split_v22(
    rows: Sequence[dict[str, Any]],
    *,
    fix_te_m1_step1_role: bool = False,
    strip_trailing_standalone_terminate: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply symmetric StandardizeV2.2 text cleanup, SERP brand canonicalization, and trailing TERMINATE strip to eval splits."""
    work_rows: list[dict[str, Any]] = [dict(r) for r in rows]
    n_step1_fixed = 0
    if fix_te_m1_step1_role:
        work_rows, rf_stats = fix_te_m1_eval_step1_role(work_rows)
        n_step1_fixed = int(rf_stats["n_step1_fixed"])

    out: list[dict[str, Any]] = []
    tot_trailing_term = 0
    gt_preserved = 0
    gt_missing = 0
    for r in work_rows:
        omap = list(r.get("orig_step_map") or range(len(r["steps"])))
        steps_clean: list[dict[str, Any]] = []
        for idx, st in enumerate(r["steps"]):
            st2 = dict(st)
            st2["index"] = idx
            st2["content"] = clean_text_v22(str(st.get("content") or ""), strip_synthetic_wrappers=False)
            steps_clean.append(st2)
        if strip_trailing_standalone_terminate:
            steps_clean, omap, n_tr = strip_trailing_standalone_terminate_steps(steps_clean, omap)
            tot_trailing_term += n_tr
        gt_orig = int(r["gt_orig"])
        gt_local: int | None = omap.index(gt_orig) if gt_orig in omap else None
        if gt_local is not None:
            gt_preserved += 1
        else:
            gt_missing += 1
        r2 = dict(r)
        r2["prompt"] = clean_text_v22(str(r.get("prompt") or ""), strip_synthetic_wrappers=False)
        r2["steps"] = steps_clean
        r2["orig_step_map"] = omap
        r2["gt_local"] = gt_local
        out.append(r2)

    return out, {
        "n_traces": len(out),
        "n_step1_fixed": n_step1_fixed,
        "n_trailing_term_stripped": tot_trailing_term,
        "gt_preserved": gt_preserved,
        "gt_missing": gt_missing,
    }
