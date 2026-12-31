"""StandardizeV2.6 curation, vibe-check defect purge, lossless dual-view rendering, and 6K Joint (3K Cap + 3K M1) builder.

Inputs
    cap_pool_jsonl      ../multi-step-synthetic/trajectories-v3.2-captain/train_pool_clean.jsonl
    m1_pool_jsonl       ../multi-step-synthetic/trajectories-v3.2-m1/train_pool_clean.jsonl
    cap_val_jsonl       ../multi-step-synthetic/trajectories-v3.2-captain/val_mixed_clean.jsonl
    m1_val_jsonl        ../multi-step-synthetic/trajectories-v3.2-m1/val_mixed_clean.jsonl
    gold_map            task_id -> gold answer string loaded from ../multi-step-synthetic/data/task_sources/{v4.0,v3*,v2*,v1*}
    frozen_v25_dir      assets/experiments/c010_agentic_mil_full/p234_method_design/prepared_4k_v25 (read-only eval & val ref)

Outputs
    <dst>/joint/train_6k_v26.jsonl              6,000 (3,000 Captain + 3,000 M1) 100%-mixed, cell-1:1 balanced dual-view rows
    <dst>/captain/train_3k_v26.jsonl            3,000 Captain rows (50/50 ww_ag_view_merged & te_cap_view_v25)
    <dst>/m1/train_3k_v26.jsonl                 3,000 M1 rows (50/50 ww_hc_view & te_m1_view_v24)
    <dst>/{captain,m1}/val_v32_*_view.jsonl     defect-purged v3.2 dual-view validation files
    <dst>/eval_*.jsonl, val_v25_*               symlinks to frozen StandardizeV2.5 official eval & v25 val benchmarks
    <dst>/v26_curation_audit.json               complete defect-purge counts, source/era/serp breakdown, and hard gate audit
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence
from urllib.parse import unquote_plus

import numpy as np

from src.utils.standardize_v2 import (
    apply_global_hygiene,
    render_captain_dual_views,
    standardize_m1_train_trace,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SYN_ROOT = REPO.parent / "multi-step-synthetic"
DEFAULT_FROZEN_V25 = REPO / "assets/experiments/c010_agentic_mil_full/p234_method_design/prepared_4k_v25"
DEFAULT_DST_V26 = REPO / "assets/experiments/c010_agentic_mil_full/prepared_5k4_v26"

PROTECTED_SOURCES: frozenset[str] = frozenset(
    {
        "frames",
        "dsqa",
        "webwalkerqa",
        "taskcraft",
        "fanoutqa",
        "hotpotqa",
        "2wikimultihopqa",
        "qasper_pdf",
        "kramabench",
        "databench_xlsx",
        "dabench",
        "scibench",
    }
)

# ---- Text hygiene & SERP brand canonicalization (self-contained in src/utils) ----

_LOCAL_HOST_PATH_RE = re.compile(r"/local/thanhdo(?:/[^\s'\"`)\]]*)?", re.IGNORECASE)
_EXPORT_HOME_PATH_RE = re.compile(r"/export/home\d*(?:/[^\s'\"`)\]]*)?", re.IGNORECASE)
_RAW_PNG_B64_RE = re.compile(r"iVBORw0KGgo[A-Za-z0-9+/=]{100,}")
_INLINE_ANSWER_REASON_HDR_RE = re.compile(r"(?m)^[ \t]*##[ \t]*(?:ANSWER|REASON)[ \t]*:?[ \t]*", re.IGNORECASE)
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

_STANDALONE_TERM_RE = re.compile(r"^[\s*`'\"]*(?:TERMINATE|terminate)[\s*`'\".,!]*$")
_PROXY_MSG_RE = re.compile(r"I'm a proxy and I can only execute your tool", re.IGNORECASE)
_CAP_MGR_START_PREFIX = "You are given: (1) a task and advises from your manager with a specific plan"
_CT_BLOCK_MARKER = "[Computer_terminal]:"
_SEL_SPK_CT_RE = re.compile(r"^Select next speaker:\s*Computer_?terminal\b", re.IGNORECASE)
_DATABENCH_TABLE_RE = re.compile(r"^(\d+_[A-Za-z0-9-]+?)_\d+$")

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


def normalize_serp_brand_v26(text: str) -> str:
    """Canonicalize Google/Bing/DuckDuckGo SERP headers & URLs symmetrically."""
    s = str(text or "")
    if not any(k in s.lower() for k in ("google.", "bing.com", "duckduckgo")):
        return s
    s = _SERP_HOMEPAGE_MD_RE.sub("[Search Engine](https://search.engine/)", s)

    def _repl_md(m: re.Match[str]) -> str:
        title = _SERP_TITLE_SUFFIX_RE.sub("", m.group(1)).strip()
        qm = _SERP_Q_PARAM_RE.search(m.group(2))
        q = qm.group(1) if qm else ""
        if not title and q:
            title = unquote_plus(q)
        return f"[{title} - Search](https://search.engine/search?q={q})"

    s = _SERP_RESULT_MD_RE.sub(_repl_md, s)
    s = _SERP_BARE_URL_RE.sub(r"https://search.engine/search?q=\1", s)
    return s


def clean_text_v26(text: str, *, strip_synthetic_wrappers: bool = True) -> str:
    """Apply symmetric path/base64/header/wrapper/SERP hygiene."""
    s = str(text or "")
    if not s:
        return ""
    if "/local/thanhdo" in s.lower():
        s = _LOCAL_HOST_PATH_RE.sub("/workspace", s)
    if "/export/home" in s.lower():
        s = _EXPORT_HOME_PATH_RE.sub("/workspace", s)
    if "iVBORw0KGgo" in s:
        s = _RAW_PNG_B64_RE.sub("<png_base64_omitted>", s)
    if "##" in s:
        s = _INLINE_ANSWER_REASON_HDR_RE.sub("", s)
    if strip_synthetic_wrappers:
        s = _HARNESS_DATE_SYS_RE.sub("", s)
        s = _HARNESS_TASK_Q_HDR_RE.sub("", s)
        s = _HARNESS_CONSTRAINT_RE.sub("\n", s)
        s = _HARNESS_OUTPUT_FMT_RE.sub("", s)
        s = _HARNESS_TERMINATE_INSTR_RE.sub("", s)
        s = _PRE_SURVEY_MARKER_RE.sub("", s)
        s = _FACT_SYNTH_DATE_LINE_RE.sub("", s)
        s = _FACT_SYNTH_SYS_LINE_RE.sub("", s)
        s = _FACT_SYNTH_SUDO_LINE_RE.sub("", s)
        s = _FACT_SYNTH_OUTFMT_LINE_RE.sub("", s)
    s = normalize_serp_brand_v26(s)
    s = apply_global_hygiene(s, strip_metadata=False, strip_headers=True, strip_terminate=True)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def strip_trailing_standalone_terminate(steps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pop trailing empty or standalone TERMINATE turns while keeping interior turns intact."""
    kept = [dict(st) for st in steps]
    while len(kept) > 1:
        c = str(kept[-1].get("content") or "").strip()
        if (not c) or bool(_STANDALONE_TERM_RE.match(c)):
            kept.pop()
            continue
        break
    for i, st in enumerate(kept):
        st["index"] = i
    return kept


def _is_ct_role(role: str) -> bool:
    r = str(role or "").strip().lower().replace(" ", "_")
    return r in ("computer_terminal", "computerterminal", "terminal")


# ---- 1. Vibe-Check Defect Detectors (Caught in v3.2 Spotcheck) ----


def load_gold_answer_map(syn_root: Path = DEFAULT_SYN_ROOT) -> dict[str, str]:
    """Load task_id -> gold answer across v4.0, v3.1, v3.0, and v2.0 task pools (skipping shared_files attachments)."""
    gold_map: dict[str, str] = {}
    patterns = [
        str(syn_root / "data/task_sources/v4.0/captain_core/*.jsonl"),
        str(syn_root / "data/task_sources/v4.0/m1_core/*.jsonl"),
        str(syn_root / "data/task_sources/v3.1/*.jsonl"),
        str(syn_root / "data/task_sources/v3.1/*/*.jsonl"),
        str(syn_root / "data/task_sources/v3.0/*.jsonl"),
        str(syn_root / "data/task_sources/v3.0/*/*.jsonl"),
        str(syn_root / "data/task_sources/v2.0/*.jsonl"),
    ]
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            if "/shared_files/" in p or "/files/" in p:
                continue
            with open(p, "r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    d = json.loads(ln)
                    tid = d.get("task_id") or d.get("id")
                    ans = d.get("answer", d.get("gold_answer", d.get("target", d.get("ground_truth"))))
                    if tid and ans is not None:
                        gold_map.setdefault(str(tid), str(ans))
                        if "/" not in str(tid) and d.get("source"):
                            gold_map.setdefault(f"{d['source']}/{tid}", str(ans))
    return gold_map


def extract_declared_final_answer(txt: str) -> str:
    """Extract the explicit final conclusion line/phrase from an Orchestrator or Expert closing turn."""
    s = re.sub(r"(?:\s*\**\bTERMINATE\b\**\s*\.?\s*)+$", "", str(txt or "").strip(), flags=re.IGNORECASE).strip()
    if not s:
        return ""
    tail = s[-400:]
    m = re.search(
        r"(?:##\s*ANSWER|\*{0,2}Final Answer\*{0,2}|\*{0,2}Answer\*{0,2})\s*[:\-]?\s*(.+)$",
        tail,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]
        if lines:
            return lines[0]
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def is_captain_no_groupchat_or_proxy(row: dict[str, Any]) -> bool:
    """Detect outer-proxy-only Captain traces (no group chat spawned, 95.7% FAIL shortcut)."""
    st = row.get("steps") or []
    te = row.get("te_cap_steps") or []
    ag_st = {str(s.get("agent") or "") for s in st}
    te_nosel = [s for s in te if not str(s.get("content") or "").strip().startswith("Select next speaker:")]
    ag_te = {str(s.get("agent") or "") for s in te_nosel}
    if "assistant" in ag_st or "assistant" in ag_te:
        return True
    if any(_PROXY_MSG_RE.search(str(s.get("content") or "")) for s in st + te):
        return True
    if (ag_te <= {"Orchestrator"}) or len(te_nosel) < 3:
        return True
    return False


def is_captain_broken_speaker_select(row: dict[str, Any]) -> bool:
    """Detect Captain traces ending on 'Select next speaker:' or selecting a non-agent answer token (e.g. 'True')."""
    te = row.get("te_cap_steps") or []
    st = row.get("steps") or []
    if not te:
        return True
    if str(te[-1].get("content") or "").strip().startswith("Select next speaker:"):
        return True
    valid_roles = {str(s.get("agent") or "") for s in st} | set(row.get("team_agents") or []) | {"Orchestrator"}
    for s in te:
        c = str(s.get("content") or "").strip()
        if c.startswith("Select next speaker:"):
            tgt = c.split(":", 1)[1].strip()
            if tgt not in valid_roles:
                return True
    return False


def is_false_negative_fail_trace(
    row: dict[str, Any],
    *,
    system: str,
    gold_map: dict[str, str],
) -> tuple[bool, str]:
    """Detect outcome_y==0 traces whose closing synthesis states the exact gold answer (label-noise poison)."""
    if int(row.get("outcome_y", 0)) != 0:
        return False, ""
    if str(row.get("source") or "").lower() == "bigcodebench":
        return False, ""
    gold = gold_map.get(str(row.get("task_id") or ""))
    if gold is None:
        return False, ""
    g_clean = re.sub(r"[^a-z0-9.+-]+", " ", gold.lower()).strip()
    if not g_clean:
        return False, ""

    txts: list[str] = []
    if system == "captain":
        if row.get("te_cap_steps"):
            txts.append(str(row["te_cap_steps"][-1].get("content") or ""))
        if row.get("steps"):
            txts.append(str(row["steps"][-1].get("content") or ""))
    else:
        if row.get("steps"):
            txts.append(str(row["steps"][-1].get("content") or ""))

    for t in txts:
        decl = extract_declared_final_answer(t)
        d_clean = re.sub(r"[^a-z0-9.+-]+", " ", decl.lower()).strip().removeprefix("list ").strip()
        if not d_clean:
            continue
        if d_clean == g_clean:
            return True, f"exact_decl:{decl[:60]!r}=={gold!r}"
        if len(g_clean) >= 2 and len(decl) <= 140 and f"**{gold.strip().lower()}**" in decl.lower():
            if not re.search(r"\b(?:not|neither|rather than|instead of|unable|cannot)\b", decl.lower()):
                return True, f"bold_decl:{decl[:80]!r}~={gold!r}"
    return False, ""


def purge_v32_defects(
    rows: Sequence[dict[str, Any]],
    *,
    system: str,
    gold_map: dict[str, str],
    require_mixed_tasks: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter structural & false-negative grading defects and re-enforce 100% mixed tasks."""
    drops: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    for r in rows:
        if system == "captain":
            if is_captain_no_groupchat_or_proxy(r):
                drops["no_groupchat_or_proxy"] += 1
                continue
            if is_captain_broken_speaker_select(r):
                drops["broken_select_speaker"] += 1
                continue
        is_fn, _ = is_false_negative_fail_trace(r, system=system, gold_map=gold_map)
        if is_fn:
            drops["false_negative_fail"] += 1
            continue
        kept.append(r)

    if not require_mixed_tasks:
        return kept, dict(drops)

    by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in kept:
        by_t[str(r["task_id"])].append(r)
    mixed_kept: list[dict[str, Any]] = []
    for tid in sorted(by_t):
        rs = by_t[tid]
        ys = {int(x["outcome_y"]) for x in rs}
        if ys == {0, 1}:
            mixed_kept.extend(rs)
        else:
            drops["became_unmixed_after_purge"] += len(rs)
    return mixed_kept, dict(drops)


# ---- 2. Lossless StandardizeV2.6 Dual-View Rendering (M1 V2.4 + Captain V2.5) ----


def assign_fixed_dual_view(task_id: str, view_a: str, view_b: str) -> str:
    """Deterministic fixed 50/50 task-level view assignment so same-task siblings share the exact same view."""
    h = int(hashlib.sha1(str(task_id).encode("utf-8")).hexdigest()[:8], 16)
    return view_a if (h % 2 == 0) else view_b


def _clean_json_obj_v26(obj: Any) -> Any:
    if isinstance(obj, str):
        s = apply_global_hygiene(obj, strip_metadata=True, strip_headers=True, strip_terminate=True)
        return clean_text_v26(s, strip_synthetic_wrappers=True)
    if isinstance(obj, dict):
        return {k: _clean_json_obj_v26(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json_obj_v26(v) for v in obj]
    return obj


def _format_embedded_m1_ledgers(raw_ledgers: Sequence[Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in raw_ledgers:
        obj = item
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except Exception:
                continue
        if not isinstance(obj, dict) or "is_request_satisfied" not in obj:
            continue
        cleaned = _clean_json_obj_v26(obj)
        inst_obj = cleaned.get("instruction_or_question")
        inst_ans = str(inst_obj.get("answer") or "") if isinstance(inst_obj, dict) else ""
        inst_norm = re.sub(r"\s+", " ", inst_ans).strip().lower()[:60]
        formatted = "Updated Ledger:\n" + json.dumps(cleaned, indent=2, ensure_ascii=False)
        out.append((inst_norm, formatted))
    return out


def _format_embedded_m1_ws_calls(raw_ws_calls: Sequence[Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in raw_ws_calls:
        if not isinstance(item, dict):
            continue
        fn_name = str(item.get("fn_name") or item.get("name") or "").strip().lower()
        if fn_name not in _WS_TOOL_NAMES:
            continue
        raw_args = item.get("arguments") or "{}"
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
        thought = str(item.get("reasoning") or args_obj.get("reasoning") or args_obj.get("explanation") or "").strip()
        if not thought:
            continue
        thought = clean_text_v26(thought, strip_synthetic_wrappers=True)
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


def _is_m1_initial_plan(text: str) -> bool:
    t = text.lstrip()
    return (
        t.startswith("We are working to address the following user request:")
        or t.startswith("Initial plan:")
        or "1. GIVEN OR VERIFIED FACTS" in t[:250]
    )


def _is_m1_plan_or_facts_step(text: str) -> bool:
    t = text.lstrip()
    return _is_m1_initial_plan(t) or t.startswith(("Here's the updated fact sheet", "### Root Cause of Failure"))


def _is_satisfied_ledger_text(ledger_text: str) -> bool:
    low = ledger_text.lower()
    idx = low.find('"is_request_satisfied"')
    if idx < 0:
        return False
    return '"answer": true' in low[idx : idx + 600]


def _split_m1_te_initial_plan(steps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split merged initial M1 Orchestrator turn into Step-0 Fact Sheet + Step-1 Initial Plan matching TE-M1."""
    if not steps:
        return []
    out: list[dict[str, Any]] = []
    did_split = False
    for st in steps:
        ag = str(st.get("agent") or "")
        txt = str(st.get("content") or "")
        if (not did_split) and ag == "Orchestrator" and "We are working to address the following user request:" in txt[:120]:
            m = re.search(r"\n+(?=We are working to address the following user request:)", txt[20:])
            if m:
                cut = 20 + m.start()
                p0, p1 = txt[:cut].strip(), txt[cut:].strip()
                if p0 and p1:
                    out.append({"index": len(out), "agent": "Orchestrator", "content": p0})
                    out.append({"index": len(out), "agent": "Orchestrator", "content": p1})
                    did_split = True
                    continue
            # Also split Fact Sheet vs Plan when 'Here is the plan to follow' appears inside turn 0
            m2 = re.search(r"\n+(?=Here is the plan to follow as best as possible:)", txt)
            if m2:
                p0, p1 = txt[: m2.start()].strip(), txt[m2.start() :].strip()
                if p0 and p1:
                    out.append({"index": len(out), "agent": "Orchestrator", "content": p0})
                    out.append({"index": len(out), "agent": "Orchestrator", "content": p1})
                    did_split = True
                    continue
        out.append({"index": len(out), "agent": ag, "content": txt})
    return out


def render_m1_record_v26(record: dict[str, Any], *, target_view: str) -> dict[str, Any]:
    """Render one M1 record into either 'ww_hc_view' or 'te_m1_view_v24' directly from embedded v3.2 fields."""
    base = standardize_m1_train_trace(record)
    prompt_clean = clean_text_v26(str(base.get("prompt") or record.get("question_raw") or ""), strip_synthetic_wrappers=True)
    cleaned_steps: list[dict[str, Any]] = []
    for st in base["steps"]:
        ag = str(st.get("agent") or "")
        if ag.strip().lower() in ("user", "human"):
            # Drop leading user echo turn so step[0] is the first agent turn (matching WW-HC and TE-M1 eval splits!)
            if not cleaned_steps:
                continue
        c = clean_text_v26(str(st.get("content") or ""), strip_synthetic_wrappers=True)
        if not c:
            continue
        cleaned_steps.append({"index": len(cleaned_steps), "agent": ag, "content": c})
    cleaned_steps = strip_trailing_standalone_terminate(cleaned_steps)

    ledgers = _format_embedded_m1_ledgers(record.get("m1_ledgers") or [])

    if target_view == "ww_hc_view":
        ww_steps: list[dict[str, Any]] = []
        led_ptr = 0
        seen_init = False
        for st in cleaned_steps:
            ag = str(st.get("agent") or "")
            txt = str(st.get("content") or "")
            if ag == "Orchestrator":
                if not seen_init and _is_m1_initial_plan(txt):
                    seen_init = True
                    plan_txt = txt if txt.lstrip().startswith("Initial plan:") else f"Initial plan:\n\n{txt}"
                    ww_steps.append({"index": len(ww_steps), "agent": ag, "content": plan_txt})
                    continue
                if led_ptr < len(ledgers):
                    txt_norm = re.sub(r"\s+", " ", txt).strip().lower()[:60]
                    chosen = led_ptr
                    for look in range(led_ptr, min(len(ledgers), led_ptr + 3)):
                        lp = ledgers[look][0]
                        if lp and (lp[:30] in txt_norm or txt_norm[:30] in lp):
                            chosen = look
                            break
                    ww_steps.append({"index": len(ww_steps), "agent": "Orchestrator", "content": ledgers[chosen][1]})
                    led_ptr = chosen + 1
            ww_steps.append({"index": len(ww_steps), "agent": ag, "content": txt})
        ww_steps = strip_trailing_standalone_terminate(ww_steps)
        final_steps = ww_steps
    elif target_view == "te_m1_view_v24":
        te_steps = _split_m1_te_initial_plan(cleaned_steps)
        ws_rsns = _format_embedded_m1_ws_calls(record.get("m1_ws_calls") or [])
        if ws_rsns:
            ws_ptr = 0
            for st in te_steps:
                if st["agent"] != "WebSurfer":
                    continue
                txt = str(st["content"])
                if txt.lstrip().startswith("Reasoning:") or ws_ptr >= len(ws_rsns):
                    continue
                low_txt = txt.lstrip().lower()
                matched: int | None = None
                for look in range(ws_ptr, min(len(ws_rsns), ws_ptr + 3)):
                    pref = ws_rsns[look][0]
                    if (pref and low_txt.startswith(pref)) or (pref == "" and look == ws_ptr):
                        matched = look
                        break
                if matched is not None:
                    st["content"] = f"{ws_rsns[matched][1]}\n\n{txt}"
                    ws_ptr = matched + 1

        # Upgrade to V2.4 full-ledger TE-M1 view
        non_user = [i for i, st in enumerate(te_steps) if str(st.get("agent") or "").lower() not in ("user", "human")]
        init_orch: set[int] = set()
        for pos_k, idx in enumerate(non_user[:2]):
            if te_steps[idx]["agent"] == "Orchestrator":
                if pos_k == 0 or _is_m1_plan_or_facts_step(te_steps[idx]["content"]) or (
                    pos_k == 1 and te_steps[non_user[0]]["agent"] == "Orchestrator"
                ):
                    init_orch.add(idx)
        final_orch_idx = non_user[-1] if (non_user and te_steps[non_user[-1]]["agent"] == "Orchestrator") else -1
        deleg_set = {
            i
            for i, st in enumerate(te_steps)
            if st["agent"] == "Orchestrator"
            and i not in init_orch
            and i != final_orch_idx
            and not _is_m1_plan_or_facts_step(st["content"])
        }
        out_steps: list[dict[str, Any]] = []
        led_ptr = 0
        for i, st in enumerate(te_steps):
            ag = str(st.get("agent") or "")
            txt = str(st.get("content") or "").strip()
            if not txt:
                continue
            if _is_ct_role(ag):
                if out_steps and not _is_ct_role(out_steps[-1]["agent"]):
                    out_steps[-1]["content"] = (out_steps[-1]["content"].rstrip() + "\n\n[ComputerTerminal]:\n" + txt).strip()
                    continue
            if i == final_orch_idx and led_ptr < len(ledgers):
                for look in range(led_ptr, len(ledgers)):
                    if _is_satisfied_ledger_text(ledgers[look][1]):
                        out_steps.append({"index": len(out_steps), "agent": "Orchestrator", "content": ledgers[look][1]})
                        led_ptr = look + 1
                        break
            if i in deleg_set and led_ptr < len(ledgers):
                txt_norm = re.sub(r"\s+", " ", txt).strip().lower()[:60]
                chosen_l: int | None = None
                for look in range(led_ptr, min(len(ledgers), led_ptr + 4)):
                    lp = ledgers[look][0]
                    if lp and (lp[:30] in txt_norm or txt_norm[:30] in lp):
                        chosen_l = look
                        break
                if chosen_l is None and not _is_satisfied_ledger_text(ledgers[led_ptr][1]):
                    chosen_l = led_ptr
                if chosen_l is not None:
                    out_steps.append({"index": len(out_steps), "agent": "Orchestrator", "content": ledgers[chosen_l][1]})
                    led_ptr = chosen_l + 1
                    continue
            out_steps.append({"index": len(out_steps), "agent": ag, "content": txt})
        final_steps = strip_trailing_standalone_terminate(out_steps)
    else:
        raise ValueError(f"Unknown M1 view: {target_view}")

    return {
        "id": f"{record['id']}::{target_view}",
        "raw_id": str(record["id"]),
        "system": "m1",
        "view": target_view,
        "task_id": str(record["task_id"]),
        "source": str(record["source"]),
        "bucket": str(record.get("bucket") or ""),
        "gen_era": str(record.get("gen_era") or "v3.2"),
        "serp_bucket": str(record.get("serp_bucket") or "no_serp"),
        "base_table": str(record.get("base_table") or ""),
        "outcome_y": int(record["outcome_y"]),
        "k": int(record.get("k", 0) or 0),
        "prompt": prompt_clean,
        "steps": final_steps,
        "n_steps": len(final_steps),
        "last_step_chars": len(final_steps[-1]["content"]) if final_steps else 0,
    }


def render_captain_record_v26(record: dict[str, Any], *, target_view: str) -> dict[str, Any]:
    """Render one Captain record into 'ww_ag_view_merged' or 'te_cap_view_v25' (with Select-next-speaker omitted)."""
    views = render_captain_dual_views(record)
    prompt_clean = clean_text_v26(str(record.get("prompt") or record.get("question_raw") or ""), strip_synthetic_wrappers=True)

    if target_view == "ww_ag_view_merged":
        ww = views["ww_ag_view"]
        cleaned: list[dict[str, Any]] = []
        for st in ww["steps"]:
            ag = str(st.get("agent") or "Agent").strip()
            if ag.lower() in ("user", "human") and not cleaned:
                continue
            c = clean_text_v26(str(st.get("content") or ""), strip_synthetic_wrappers=True)
            if not c:
                continue
            cleaned.append({"index": len(cleaned), "agent": ag, "content": c})

        # Slice last groupchat if multi-GC restart occurred
        starts = [i for i, st in enumerate(cleaned) if st["content"].lstrip().startswith(_CAP_MGR_START_PREFIX)]
        if len(starts) > 1:
            chosen_start = starts[-1]
            if len(cleaned) - chosen_start < 2:
                for s_idx in reversed(starts[:-1]):
                    if len(cleaned) - s_idx >= 2:
                        chosen_start = s_idx
                        break
            cleaned = [dict(st, index=i) for i, st in enumerate(cleaned[chosen_start:])]

        cleaned = strip_trailing_standalone_terminate(cleaned)
        merged: list[dict[str, Any]] = []
        for st in cleaned:
            ag = st["agent"]
            c = st["content"]
            if _is_ct_role(ag) and merged and not _is_ct_role(merged[-1]["agent"]):
                merged[-1]["content"] = (merged[-1]["content"].rstrip() + "\n\n[Computer_terminal]:\n" + c).strip()
                continue
            merged.append({"index": len(merged), "agent": ag, "content": c})
        final_steps = strip_trailing_standalone_terminate(merged)

    elif target_view == "te_cap_view_v25":
        te = views["te_cap_view"]
        te_steps: list[dict[str, Any]] = []
        for st in te["steps"]:
            ag = str(st.get("agent") or "Orchestrator").strip()
            c = clean_text_v26(str(st.get("content") or ""), strip_synthetic_wrappers=True)
            if not c:
                continue
            is_sel = c.startswith("Select next speaker:")
            if (ag == "Orchestrator" or is_sel) and _CT_BLOCK_MARKER in c:
                if is_sel or "ToolCalls:" in c or "seek_experts_help" in c:
                    c = c.split(_CT_BLOCK_MARKER, 1)[0].strip()
            if not c or _SEL_SPK_CT_RE.match(c):
                continue
            # StandardizeV2.5: omit ONLY AutoGen "Select next speaker: ..." routing turns
            if c.startswith("Select next speaker:"):
                continue
            te_steps.append({"index": len(te_steps), "agent": ag, "content": c})
        final_steps = strip_trailing_standalone_terminate(te_steps)
    else:
        raise ValueError(f"Unknown Captain view: {target_view}")

    return {
        "id": f"{record['id']}::{target_view}",
        "raw_id": str(record["id"]),
        "system": "captain",
        "view": target_view,
        "task_id": str(record["task_id"]),
        "source": str(record["source"]),
        "bucket": str(record.get("bucket") or ""),
        "gen_era": str(record.get("gen_era") or "v3.2"),
        "serp_bucket": str(record.get("serp_bucket") or "no_serp"),
        "base_table": str(record.get("base_table") or ""),
        "outcome_y": int(record["outcome_y"]),
        "k": int(record.get("k", 0) or 0),
        "prompt": prompt_clean,
        "steps": final_steps,
        "n_steps": len(final_steps),
        "last_step_chars": len(final_steps[-1]["content"]) if final_steps else 0,
    }


def _render_one_v26(args: tuple[dict[str, Any], str]) -> dict[str, Any] | None:
    r, system = args
    tid = str(r["task_id"])
    if system == "captain":
        v = assign_fixed_dual_view(tid, "ww_ag_view_merged", "te_cap_view_v25")
        rec = render_captain_record_v26(r, target_view=v)
    elif system == "m1":
        v = assign_fixed_dual_view(tid, "ww_hc_view", "te_m1_view_v24")
        rec = render_m1_record_v26(r, target_view=v)
    else:
        raise ValueError(f"Unknown system: {system}")
    return rec if rec["n_steps"] >= 2 else None


def render_pool_dual_views_v26(
    rows: Sequence[dict[str, Any]],
    *,
    system: str,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Render every record in a clean pool to its deterministic task-assigned V2.6 dual view (capped at <=4 workers)."""
    workers = max(1, min(4, int(max_workers)))
    if workers <= 1 or len(rows) < 64:
        out = [_render_one_v26((r, system)) for r in rows]
        return [x for x in out if x is not None]
    items = [(r, system) for r in rows]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_render_one_v26, items, chunksize=64))
    return [x for x in res if x is not None]


# ---- 3. Exact 3,000 + 3,000 = 6,000 100%-Mixed Cell-1:1 Balanced Sampler ----


def roc_auc_binary(y_true: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos = float(np.sum(ranks[y == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def group_auroc(rows: Sequence[dict[str, Any]], key_fn) -> float:
    if not rows:
        return 0.5
    by_g: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        by_g[str(key_fn(r))].append(int(r["outcome_y"]))
    rates = {g: sum(ys) / len(ys) for g, ys in by_g.items()}
    return round(roc_auc_binary([int(r["outcome_y"]) for r in rows], [rates[str(key_fn(r))] for r in rows]), 4)


def len_auroc(rows: Sequence[dict[str, Any]]) -> float:
    if not rows:
        return 0.5
    return round(roc_auc_binary([int(r["outcome_y"]) for r in rows], [float(r["n_steps"]) for r in rows]), 4)


def _extract_base_table(row: dict[str, Any]) -> str:
    bt = str(row.get("base_table") or "").strip()
    if bt:
        return bt
    src = str(row.get("source") or "").lower()
    if src not in ("databench", "databench_xlsx"):
        return ""
    local = str(row.get("task_id") or "").partition("/")[2]
    m = _DATABENCH_TABLE_RE.match(local)
    if m:
        return m.group(1)
    parts = local.rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else local


def _greedy_len_match(
    ps: list[dict[str, Any]],
    fs: list[dict[str, Any]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    m = min(len(ps), len(fs))
    if m == 0:
        return [], list(ps), list(fs)
    cands = sorted(
        (abs(p["n_steps"] - f["n_steps"]), abs(p["last_step_chars"] - f["last_step_chars"]), pi, fi)
        for pi, p in enumerate(ps)
        for fi, f in enumerate(fs)
    )
    used_p: set[int] = set()
    used_f: set[int] = set()
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for _, _, pi, fi in cands:
        if pi not in used_p and fi not in used_f:
            used_p.add(pi)
            used_f.add(fi)
            pairs.append((ps[pi], fs[fi]))
            if len(pairs) == m:
                break
    rem_p = [ps[i] for i in range(len(ps)) if i not in used_p]
    rem_f = [fs[i] for i in range(len(fs)) if i not in used_f]
    return pairs, rem_p, rem_f


def select_balanced_system_v26(
    rendered_pool: Sequence[dict[str, Any]],
    *,
    target_rows: int = 3000,
    max_musique_rows: int = 300,
    max_bcb_rows: int = 600,
    databench_max_per_table: int = 3,
    seed: int = 20261231,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select exact `target_rows` (even) with 100% mixed tasks, exact 1:1 per (gen_era, source, serp_bucket), and len AUROC in [0.485, 0.515]."""
    if target_rows % 2 != 0:
        raise ValueError(f"target_rows must be even, got {target_rows}")
    target_pairs = target_rows // 2
    rng = random.Random(seed)

    # 1. Re-verify mixed tasks & cap plain databench <= 3 tasks per base table
    by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rendered_pool:
        by_tid[str(r["task_id"])].append(r)
    by_tid = {t: rs for t, rs in by_tid.items() if {int(x["outcome_y"]) for x in rs} == {0, 1}}

    db_tbls: dict[str, list[str]] = defaultdict(list)
    for tid, rs in sorted(by_tid.items()):
        if rs[0]["source"] == "databench":
            db_tbls[_extract_base_table(rs[0]) or tid].append(tid)
    dropped_db: set[str] = set()
    for bt, tids in sorted(db_tbls.items()):
        if len(tids) > databench_max_per_table:
            v4 = [t for t in tids if by_tid[t][0]["gen_era"] == "v4_fresh"]
            v31 = [t for t in tids if by_tid[t][0]["gen_era"] != "v4_fresh"]
            rng.shuffle(v4)
            rng.shuffle(v31)
            keep = set((v4 + v31)[:databench_max_per_table])
            dropped_db.update(set(tids) - keep)
    for t in dropped_db:
        by_tid.pop(t, None)

    # 2. Build Tier-A exact within-task, same-(gen_era, source, serp_bucket) pairs + Tier-B cell-matched extra sibling pairs
    #    (strictly drawn from tasks that ALREADY have >=1 Tier-A within-task pair so 100% of tasks stay mixed!)
    tier_a_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rem_p_by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    rem_f_by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    unused_same_task: dict[tuple[str, str], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

    for tid, rs in sorted(by_tid.items()):
        by_sb: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rs:
            by_sb[r["serp_bucket"]].append(r)
        task_has_pair = False
        task_rems: list[tuple[tuple[str, str, str], list[dict[str, Any]], list[dict[str, Any]]]] = []
        for sb, srows in sorted(by_sb.items()):
            ps = [x for x in srows if x["outcome_y"] == 1]
            fs = [x for x in srows if x["outcome_y"] == 0]
            pairs, rp, rf = _greedy_len_match(ps, fs)
            cell = (srows[0]["gen_era"], srows[0]["source"], sb)
            if pairs:
                task_has_pair = True
                for p_r, f_r in pairs:
                    tier_a_by_tid[tid].append(
                        {"tier": 0, "tid_p": tid, "tid_f": tid, "cell": cell, "source": cell[1], "gen_era": cell[0], "p": p_r, "f": f_r}
                    )
            task_rems.append((cell, rp, rf))
            unused_same_task[(tid, sb)] = (list(rp), list(rf))
        if task_has_pair:
            for cell, rp, rf in task_rems:
                rem_p_by_cell[cell].extend(rp)
                rem_f_by_cell[cell].extend(rf)

    tier_b_pairs: list[dict[str, Any]] = []
    for cell in sorted(set(rem_p_by_cell) | set(rem_f_by_cell)):
        pairs_b, _, _ = _greedy_len_match(rem_p_by_cell[cell], rem_f_by_cell[cell])
        for p_r, f_r in pairs_b:
            tier_b_pairs.append(
                {
                    "tier": 1,
                    "tid_p": p_r["task_id"],
                    "tid_f": f_r["task_id"],
                    "cell": cell,
                    "source": cell[1],
                    "gen_era": cell[0],
                    "p": p_r,
                    "f": f_r,
                }
            )

    # 3. Priority ordering of pairs so we hit exact `target_pairs`:
    #    Priority 1: non-BCB, non- excess-musique Tier-A round 0 (1 pair per unique task, v4_fresh first!)
    #    Priority 2: remaining non-BCB Tier-A rounds 1..k (v4_fresh first)
    #    Priority 3: non-BCB Tier-B cell-matched mixed-task extra sibling pairs (v4_fresh first)
    #    Priority 4: BCB Tier-A round 0..k & Tier-B up to `max_bcb_rows // 2`
    max_mus_pairs = max_musique_rows // 2
    max_bcb_pairs = max_bcb_rows // 2

    # Build round-robin ordered Tier-A list
    tids_order = sorted(
        tier_a_by_tid.keys(),
        key=lambda t: (
            0 if tier_a_by_tid[t][0]["gen_era"] == "v4_fresh" else 1,
            0 if tier_a_by_tid[t][0]["source"] in PROTECTED_SOURCES else 1,
            rng.random(),
        ),
    )
    for t in tids_order:
        tier_a_by_tid[t].sort(key=lambda pr: (abs(pr["p"]["n_steps"] - pr["f"]["n_steps"]), pr["p"]["id"]))

    ordered_tier_a_round0: list[dict[str, Any]] = []
    ordered_tier_a_later: list[dict[str, Any]] = []
    max_r = max((len(v) for v in tier_a_by_tid.values()), default=0)
    for r_idx in range(max_r):
        for t in tids_order:
            if r_idx < len(tier_a_by_tid[t]):
                if r_idx == 0:
                    ordered_tier_a_round0.append(tier_a_by_tid[t][r_idx])
                else:
                    ordered_tier_a_later.append(tier_a_by_tid[t][r_idx])

    tier_b_sorted = sorted(
        tier_b_pairs,
        key=lambda pr: (
            0 if pr["gen_era"] == "v4_fresh" else 1,
            0 if pr["source"] in PROTECTED_SOURCES else 1,
            abs(pr["p"]["n_steps"] - pr["f"]["n_steps"]),
            rng.random(),
        ),
    )

    buckets = [
        [pr for pr in ordered_tier_a_round0 if pr["source"] != "bigcodebench"],
        [pr for pr in ordered_tier_a_later if pr["source"] != "bigcodebench"],
        [pr for pr in tier_b_sorted if pr["source"] != "bigcodebench"],
        [pr for pr in ordered_tier_a_round0 if pr["source"] == "bigcodebench"],
        [pr for pr in ordered_tier_a_later if pr["source"] == "bigcodebench"],
        [pr for pr in tier_b_sorted if pr["source"] == "bigcodebench"],
    ]

    selected: list[dict[str, Any]] = []
    selected_tier_a_tids: set[str] = set()
    src_pair_counts: Counter[str] = Counter()

    for b_list in buckets:
        for pr in b_list:
            if len(selected) >= target_pairs:
                break
            src = pr["source"]
            if src == "musique" and src_pair_counts[src] >= max_mus_pairs:
                continue
            if src == "bigcodebench" and src_pair_counts[src] >= max_bcb_pairs:
                continue
            # A Tier-B pair is only eligible if BOTH its pass task and fail task already have a Tier-A pair in `selected`!
            if pr["tier"] == 1:
                if pr["tid_p"] not in selected_tier_a_tids or pr["tid_f"] not in selected_tier_a_tids:
                    continue
            selected.append(pr)
            src_pair_counts[src] += 1
            if pr["tier"] == 0:
                selected_tier_a_tids.add(pr["tid_p"])
        if len(selected) >= target_pairs:
            break

    if len(selected) != target_pairs:
        raise RuntimeError(f"Could only select {2 * len(selected)} rows < target {target_rows} (check caps)")

    # 4. Zero-drop length-AUROC fine-tuning via unused same-task sibling swaps (or unused candidate-pair swaps)
    used_ids = {pr["p"]["id"] for pr in selected} | {pr["f"]["id"] for pr in selected}

    def _flat(prs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        out_r: list[dict[str, Any]] = []
        for x in prs:
            out_r.append(x["p"])
            out_r.append(x["f"])
        return out_r

    n_swaps = 0
    for _ in range(300):
        cur = len_auroc(_flat(selected))
        if 0.492 <= cur <= 0.508:
            break
        want_longer_pass = cur < 0.50
        best_gain = 0
        best_move = None
        for idx, pr in enumerate(selected):
            if pr["tier"] != 0:
                continue
            rp, rf = unused_same_task.get((pr["tid_p"], pr["cell"][2]), ([], []))
            for ri, cp in enumerate(rp):
                if cp["id"] in used_ids:
                    continue
                gain = (cp["n_steps"] - pr["p"]["n_steps"]) if want_longer_pass else (pr["p"]["n_steps"] - cp["n_steps"])
                if gain > best_gain:
                    best_gain = gain
                    best_move = ("p", idx, cp)
            for ri, cf in enumerate(rf):
                if cf["id"] in used_ids:
                    continue
                gain = (pr["f"]["n_steps"] - cf["n_steps"]) if want_longer_pass else (cf["n_steps"] - pr["f"]["n_steps"])
                if gain > best_gain:
                    best_gain = gain
                    best_move = ("f", idx, cf)
        if best_move is None:
            break
        side, idx, cand = best_move
        old = selected[idx][side]
        used_ids.remove(old["id"])
        used_ids.add(cand["id"])
        selected[idx][side] = cand
        n_swaps += 1

    rows_out = _flat(selected)
    rows_out.sort(key=lambda r: (r["gen_era"], r["source"], r["task_id"], r["outcome_y"], r["k"], r["id"]))
    n_tier_a = sum(1 for pr in selected if pr["tier"] == 0)
    n_tier_b = sum(1 for pr in selected if pr["tier"] == 1)
    stats = {
        "target_rows": target_rows,
        "selected_rows": len(rows_out),
        "n_within_task_pairs": n_tier_a,
        "n_cell_matched_extra_pairs": n_tier_b,
        "within_task_pair_row_frac": round(2 * n_tier_a / max(1, len(rows_out)), 4),
        "n_len_swaps": n_swaps,
        "databench_tables_capped_tasks_dropped": len(dropped_db),
    }
    return rows_out, stats


# ---- 4. Audit & End-to-End Prepared Dir Builder ----


def _norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(q or "").lower())).strip()


def audit_v26_split(
    rows: Sequence[dict[str, Any]],
    *,
    forbid_tids: set[str],
    forbid_qs: set[str],
) -> dict[str, Any]:
    """Compute complete shortcut, balance, view, and zero-leakage diagnostics on a rendered V2.6 split."""
    n = len(rows)
    n_pass = sum(1 for r in rows if r["outcome_y"] == 1)
    n_fail = n - n_pass
    by_t: dict[tuple[str, str], set[int]] = defaultdict(set)
    for r in rows:
        by_t[(r["system"], r["task_id"])].add(int(r["outcome_y"]))
    n_tasks = len(by_t)
    n_mixed_tasks = sum(1 for ys in by_t.values() if ys == {0, 1})
    mixed_rows = sum(1 for r in rows if by_t[(r["system"], r["task_id"])] == {0, 1})

    cell_pf: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        ck = f"{r['system']}|{r['gen_era']}|{r['source']}|{r['serp_bucket']}"
        cell_pf[ck][int(r["outcome_y"])] += 1
    unbalanced = {k: v for k, v in cell_pf.items() if v[0] != v[1]}

    empty_steps = sum(1 for r in rows for s in r["steps"] if not str(s.get("content") or "").strip())
    sel_spk_hits = sum(
        1 for r in rows for s in r["steps"] if str(s.get("content") or "").lstrip().startswith("Select next speaker:")
    )
    proxy_hits = sum(
        1
        for r in rows
        if r["system"] == "captain"
        and (
            any(_PROXY_MSG_RE.search(str(s.get("content") or "")) for s in r["steps"])
            or any(str(s.get("agent") or "") == "assistant" for s in r["steps"])
        )
    )
    host_hits = sum(
        1
        for r in rows
        for s in r["steps"]
        if "/local/thanhdo" in str(s.get("content") or "").lower()
        or "/export/home" in str(s.get("content") or "").lower()
    )

    tid_leaks = sum(1 for r in rows if str(r["task_id"]) in forbid_tids)
    q_leaks = sum(1 for r in rows if _norm_q(r["prompt"]) in forbid_qs)

    src_counts = Counter(r["source"] for r in rows)
    era_counts = Counter(r["gen_era"] for r in rows)
    view_counts = Counter(r["view"] for r in rows)
    sys_counts = Counter(r["system"] for r in rows)

    return {
        "n_rows": n,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_unique_tasks": n_tasks,
        "n_mixed_tasks": n_mixed_tasks,
        "mixed_trace_frac": round(mixed_rows / max(1, n), 4),
        "unbalanced_cells": unbalanced,
        "system_only_auroc": group_auroc(rows, lambda r: r["system"]),
        "era_only_auroc": group_auroc(rows, lambda r: r["gen_era"]),
        "source_only_auroc": group_auroc(rows, lambda r: r["source"]),
        "serp_only_auroc": group_auroc(rows, lambda r: r["serp_bucket"]),
        "view_only_auroc": group_auroc(rows, lambda r: r["view"]),
        "len_only_auroc": len_auroc(rows),
        "bigcodebench_frac": round(src_counts.get("bigcodebench", 0) / max(1, n), 4),
        "musique_frac": round(src_counts.get("musique", 0) / max(1, n), 4),
        "empty_steps": empty_steps,
        "select_next_speaker_hits": sel_spk_hits,
        "captain_proxy_or_assistant_hits": proxy_hits,
        "host_path_hits": host_hits,
        "forbid_tid_leaks": tid_leaks,
        "forbid_question_leaks": q_leaks,
        "systems": dict(sys_counts),
        "views": dict(view_counts),
        "eras": dict(era_counts),
        "sources": dict(src_counts.most_common()),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.open("r", encoding="utf-8") if ln.strip()]


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _ensure_symlink(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    os.symlink(target.resolve(), link_path)


def build_prepared_6k_v26(
    *,
    syn_root: Path = DEFAULT_SYN_ROOT,
    frozen_v25_dir: Path = DEFAULT_FROZEN_V25,
    dst_dir: Path = DEFAULT_DST_V26,
    cap_target: int = 2400,
    m1_target: int = 3000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Curate, defect-purge, render, audit, and write the 5,400-trajectory (2.4K Cap + 3.0K M1) StandardizeV2.6 dataset."""
    t0 = time.time()
    gold_map = load_gold_answer_map(syn_root)

    cap_pool_raw = _read_jsonl(syn_root / "trajectories-v3.2-captain/train_pool_clean.jsonl")
    m1_pool_raw = _read_jsonl(syn_root / "trajectories-v3.2-m1/train_pool_clean.jsonl")
    cap_val_raw = _read_jsonl(syn_root / "trajectories-v3.2-captain/val_mixed_clean.jsonl")
    m1_val_raw = _read_jsonl(syn_root / "trajectories-v3.2-m1/val_mixed_clean.jsonl")

    # 0. Collect forbidden task_ids & questions across ALL 4 official eval benchmarks + UNION of v3.2 Captain & M1 val splits
    #    (excludes cross-system train_cap ∩ val_m1 and train_m1 ∩ val_cap overlaps so Joint 6K has 0% val leakage!)
    eval_files = [
        "eval_ww_hc_v22.jsonl",
        "eval_ww_ag_merged.jsonl",
        "eval_ww_ag_merged_raw_term.jsonl",
        "eval_te_m1_v22.jsonl",
        "eval_te_m1_raw_role_v22.jsonl",
        "eval_te_m1_ledger_only_diag.jsonl",
        "eval_te_cap_v25.jsonl",
    ]
    forbid_tids: set[str] = set()
    forbid_qs: set[str] = set()
    for ef in eval_files:
        ep = frozen_v25_dir / ef
        if ep.exists():
            for r in _read_jsonl(ep):
                if r.get("id"):
                    forbid_tids.add(str(r["id"]))
                if r.get("prompt"):
                    forbid_qs.add(_norm_q(r["prompt"]))
    for r in cap_val_raw + m1_val_raw:
        if r.get("task_id"):
            forbid_tids.add(str(r["task_id"]))
        q = _norm_q(r.get("question_raw") or r.get("prompt") or "")
        if q:
            forbid_qs.add(q)

    def _strip_cross_val_overlap(pool: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        kept_p: list[dict[str, Any]] = []
        n_drop = 0
        for r in pool:
            tid = str(r.get("task_id") or "")
            q = _norm_q(r.get("question_raw") or r.get("prompt") or "")
            if (tid in forbid_tids) or (q and q in forbid_qs):
                n_drop += 1
                continue
            kept_p.append(r)
        return kept_p, n_drop

    cap_pool_disjoint, n_cap_xval = _strip_cross_val_overlap(cap_pool_raw)
    m1_pool_disjoint, n_m1_xval = _strip_cross_val_overlap(m1_pool_raw)

    # 1. Purge defects discovered during v3.2 vibe check
    cap_clean, cap_drops = purge_v32_defects(cap_pool_disjoint, system="captain", gold_map=gold_map, require_mixed_tasks=True)
    m1_clean, m1_drops = purge_v32_defects(m1_pool_disjoint, system="m1", gold_map=gold_map, require_mixed_tasks=True)
    cap_drops["cross_system_val_overlap_excluded"] = n_cap_xval
    m1_drops["cross_system_val_overlap_excluded"] = n_m1_xval
    cap_val_clean, cap_val_drops = purge_v32_defects(cap_val_raw, system="captain", gold_map=gold_map, require_mixed_tasks=True)
    m1_val_clean, m1_val_drops = purge_v32_defects(m1_val_raw, system="m1", gold_map=gold_map, require_mixed_tasks=True)

    # 2. Render clean pools into V2.6 dual views
    cap_rendered = render_pool_dual_views_v26(cap_clean, system="captain")
    m1_rendered = render_pool_dual_views_v26(m1_clean, system="m1")

    # 3. Select exact 2,400 Captain + 3,000 M1 = 5,400 Joint balanced rows (BCB <= 6% on both systems, musique <= 10% jointly!)
    cap_3k, cap_sel_stats = select_balanced_system_v26(
        cap_rendered,
        target_rows=cap_target,
        max_musique_rows=int(0.175 * cap_target),
        max_bcb_rows=int(0.06 * cap_target),
        databench_max_per_table=5,
        seed=seed,
    )
    m1_3k, m1_sel_stats = select_balanced_system_v26(
        m1_rendered,
        target_rows=m1_target,
        max_musique_rows=int(0.04 * m1_target),
        max_bcb_rows=0,
        databench_max_per_table=3,
        seed=seed + 1,
    )
    joint_6k = cap_3k + m1_3k

    # 4. Render clean v3.2 dual-view val files (both views for each val trace, matching v25 convention)
    cap_val_ww = [render_captain_record_v26(r, target_view="ww_ag_view_merged") for r in cap_val_clean]
    cap_val_te = [render_captain_record_v26(r, target_view="te_cap_view_v25") for r in cap_val_clean]
    m1_val_ww = [render_m1_record_v26(r, target_view="ww_hc_view") for r in m1_val_clean]
    m1_val_te = [render_m1_record_v26(r, target_view="te_m1_view_v24") for r in m1_val_clean]

    # 5. Audit Captain 3k, M1 3k, and Joint 6k against full eval + union(v3.2 Cap val, v3.2 M1 val)
    audit_cap = audit_v26_split(cap_3k, forbid_tids=forbid_tids, forbid_qs=forbid_qs)
    audit_m1 = audit_v26_split(m1_3k, forbid_tids=forbid_tids, forbid_qs=forbid_qs)
    audit_joint = audit_v26_split(joint_6k, forbid_tids=forbid_tids, forbid_qs=forbid_qs)

    gates = {
        "exact_target_joint_rows": (audit_joint["n_rows"] == cap_target + m1_target),
        "exact_target_system_split": (audit_cap["n_rows"] == cap_target and audit_m1["n_rows"] == m1_target),
        "mixed_trace_frac_1_0_all": (
            audit_cap["mixed_trace_frac"] == 1.0
            and audit_m1["mixed_trace_frac"] == 1.0
            and audit_joint["mixed_trace_frac"] == 1.0
        ),
        "exact_1to1_per_cell_all": (len(audit_joint["unbalanced_cells"]) == 0),
        "zero_shortcut_group_aurocs": (
            audit_joint["system_only_auroc"] == 0.5
            and audit_joint["era_only_auroc"] == 0.5
            and audit_joint["source_only_auroc"] == 0.5
            and audit_joint["serp_only_auroc"] == 0.5
        ),
        "len_auroc_in_0_485_0_515_all": (
            0.485 <= audit_cap["len_only_auroc"] <= 0.515
            and 0.485 <= audit_m1["len_only_auroc"] <= 0.515
            and 0.485 <= audit_joint["len_only_auroc"] <= 0.515
        ),
        "bcb_le_6pct_each_and_musique_le_10pct_joint": (
            audit_cap["bigcodebench_frac"] <= 0.06
            and audit_m1["bigcodebench_frac"] <= 0.06
            and audit_joint["musique_frac"] <= 0.10
        ),
        "zero_empty_or_select_or_proxy_or_host_hits": (
            audit_joint["empty_steps"] == 0
            and audit_joint["select_next_speaker_hits"] == 0
            and audit_joint["captain_proxy_or_assistant_hits"] == 0
            and audit_joint["host_path_hits"] == 0
        ),
        "zero_eval_and_val_leakage": (
            audit_joint["forbid_tid_leaks"] == 0 and audit_joint["forbid_question_leaks"] == 0
        ),
    }
    if not all(gates.values()):
        raise AssertionError(f"StandardizeV2.6 hard gates failed: {gates}")

    # 7. Write outputs & symlink frozen official eval benchmarks
    dst_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(cap_3k, dst_dir / "captain/train_v26.jsonl")
    _write_jsonl(m1_3k, dst_dir / "m1/train_v26.jsonl")
    _write_jsonl(joint_6k, dst_dir / "joint/train_5k4_v26.jsonl")
    _write_jsonl(cap_val_ww, dst_dir / "captain/val_clean_ww_ag_view.jsonl")
    _write_jsonl(cap_val_te, dst_dir / "captain/val_clean_te_cap_view.jsonl")
    _write_jsonl(m1_val_ww, dst_dir / "m1/val_clean_ww_hc_view.jsonl")
    _write_jsonl(m1_val_te, dst_dir / "m1/val_clean_te_m1_view_v24.jsonl")

    for ef in eval_files:
        if (frozen_v25_dir / ef).exists():
            _ensure_symlink(frozen_v25_dir / ef, dst_dir / ef)

    report = {
        "version": "StandardizeV2.6",
        "elapsed_sec": round(time.time() - t0, 2),
        "gold_answers_loaded": len(gold_map),
        "purge_drops": {
            "captain_train_pool": cap_drops,
            "m1_train_pool": m1_drops,
            "captain_val": cap_val_drops,
            "m1_val": m1_val_drops,
        },
        "selection_stats": {
            "captain": cap_sel_stats,
            "m1": m1_sel_stats,
        },
        "audits": {
            "captain_3k": audit_cap,
            "m1_3k": audit_m1,
            "joint_6k": audit_joint,
        },
        "val_v32_counts": {
            "captain_per_view": len(cap_val_clean),
            "m1_per_view": len(m1_val_clean),
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    (dst_dir / "v26_curation_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build 5,400-trajectory (2.4K Cap + 3.0K M1) StandardizeV2.6 dataset from trajectories-v3.2.")
    ap.add_argument("--syn-root", type=Path, default=DEFAULT_SYN_ROOT)
    ap.add_argument("--frozen-v25-dir", type=Path, default=DEFAULT_FROZEN_V25)
    ap.add_argument("--dst-dir", type=Path, default=DEFAULT_DST_V26)
    ap.add_argument("--cap-target", type=int, default=2400)
    ap.add_argument("--m1-target", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args(argv)
    rep = build_prepared_6k_v26(
        syn_root=args.syn_root,
        frozen_v25_dir=args.frozen_v25_dir,
        dst_dir=args.dst_dir,
        cap_target=args.cap_target,
        m1_target=args.m1_target,
        seed=args.seed,
    )
    print(json.dumps({"gates": rep["gates"], "all_gates_passed": rep["all_gates_passed"], "elapsed_sec": rep["elapsed_sec"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
