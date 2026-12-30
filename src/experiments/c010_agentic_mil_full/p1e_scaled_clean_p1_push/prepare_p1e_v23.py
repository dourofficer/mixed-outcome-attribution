"""Standalone CPU builder for redesigned StandardizeV2.2/V2.3 4K datasets (`prepared_4k_v23/`).

Zero edits to live `prepare_p1e.py`, `prepare_p1e_scaled.py`, `standardize_v22.py`, `train_p1e.py`,
or `prepared_4k/`.

Inputs
    --config       resolved YAML config (`prepared_4k_v23/config.resolved.yaml`)
    --out-dir      experiment output root (`assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push`)
    --prep-subdir  output subdirectory under `--out-dir` (default: `prepared_4k_v23`)
    --system       m1 | captain | both (default: both)

Outputs
    <out>/<prep-subdir>/m1/{clean_hybrid_75_25_fixed_dual.jsonl,val_clean_ww_hc_view.jsonl,val_clean_te_m1_view_v22.jsonl,subsets_manifest.json}
    <out>/<prep-subdir>/captain/{clean_hybrid_75_25_fixed_dual.jsonl,val_clean_ww_ag_view.jsonl,val_clean_te_cap_view.jsonl,subsets_manifest.json}
    <out>/<prep-subdir>/eval_{ww_hc_v22,ww_ag_merged,ww_ag_merged_raw_term,te_m1_raw_role_v22,te_m1_v22,te_cap_v22}.jsonl
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.prepare_p1e import (  # noqa: E402
    _assign_fixed_dual_view_rows,
    _load_and_dedup_corpora,
    _load_eval_overlap_sets,
    _norm_question,
    _read_jsonl,
    _render_cap_record_pair,
    _render_m1_record_pair,
    _task_key,
    _write_jsonl,
    compute_subset_audit,
)
from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.prepare_p1e_scaled import (  # noqa: E402
    _build_ranked_pairs_in_bucket,
    _select_proportional_pairs,
)
from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.standardize_v22 import (  # noqa: E402
    classify_m1_serp_engine,
    is_captain_clean_eligible,
    is_infra_crash_trace,
    is_m1_timeout_rescue,
    standardize_eval_split_v22,
    standardize_ww_ag_eval_v22,
)
from src.utils.agentic_m3 import build_balanced_paired_batches  # noqa: E402

# ---- Self-contained hygiene / crash / te_cap helpers mirroring C004 curate_export_v3 ----

_INLINE_BASE64_RE = re.compile(
    r"(?:data:image/[a-zA-Z0-9.+_-]+;base64,[A-Za-z0-9+/=]+|iVBORw0KGgo[A-Za-z0-9+/=]{20,}|/9j/4AAQ[A-Za-z0-9+/=]{40,})",
    re.IGNORECASE,
)
_HOST_PATH_RE = re.compile(r"(?:(?<!/usr)/local/[^\s'\"`)\]]+|/export/home\d*(?:/[^\s'\"`)\]]*)?)", re.IGNORECASE)
_TRAILING_TERMINATE_RE = re.compile(r"(?:\s*\bTERMINATE\b\s*\.?\s*)+$", re.IGNORECASE)
_HARNESS_FOOTER_RE = re.compile(
    r"(?:SCENARIO\.PY COMPLETE !#!#|RUN\.SH COMPLETE !#!#|\[CaptainRunner\] Finished \d+ task\.?)",
    re.IGNORECASE,
)
_HARNESS_CRASH_RE = re.compile(
    r"(playwright\._impl|patchright\._impl|target page, context or browser has been closed|"
    r"browser has been closed|429 too many requests|connection refused|"
    r"h2 connection driver error|search warning:.*(?:timed out|connection refused|unexpected-eof)|"
    r"sandboxerror|enroot:\s*error|enroot-mount:\s*failed|no space left on device|"
    r"middlewareerror|browserlauncherror|too many open files|errno 23|"
    r"badrequesterror:\s*error code:\s*400|exceeds model's maximum context length|"
    r"maximum context length is \d+ tokens|context_length_exceeded)",
    re.IGNORECASE,
)
_TRANSIENT_WEB_ERR_RE = re.compile(
    r"(web surfing error:|timeout\s*\d+ms\s*exceeded|net::err_|err_connection)",
    re.IGNORECASE,
)
_GIVEUP_FINAL_RE = re.compile(
    r"(unable to|could not|cannot find|not been able|i apologize|i'm sorry|i am sorry|"
    r"insufficient information|max.?round|max.?turn|cannot determine|failed to retrieve|"
    r"no information found|not available in the|cannot be determined)",
    re.IGNORECASE,
)
_CAP_SPEAKER_SEL_RE = re.compile(r"^[A-Za-z0-9_ -]{2,48}$")
_SEL_CT_RE = re.compile(r"^Select next speaker:\s*Computer_?terminal\b", re.IGNORECASE)
_SAFE_TID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_CAP_MAX_ROUND_RE = re.compile(r"\bmax(?:imum)?\s*(?:_|\s)*(?:number\s+of\s+)?(?:turns?|rounds?|messages?)\b", re.IGNORECASE)
_AUDIT_HOST_PATH_RE = re.compile(r"(?:(?<!/usr)/local/thanhdo|/export/home\d*)", re.IGNORECASE)
_AUDIT_RAW_B64_RE = re.compile(r"iVBORw0KGgo[A-Za-z0-9+/=]{100,}")


def _strip_hygiene_c004(text: str, *, strip_terminate: bool = True, anonymize_paths: bool = True) -> str:
    s = str(text or "")
    s = _INLINE_BASE64_RE.sub("<data:image_omitted>", s)
    s = _HARNESS_FOOTER_RE.sub("", s)
    if anonymize_paths and ("/local/" in s.lower() or "/export/home" in s.lower()):
        s = _HOST_PATH_RE.sub("/workspace", s)
    if strip_terminate:
        s = _TRAILING_TERMINATE_RE.sub("", s).rstrip()
    return s


def _has_harness_crash_c004(steps: Sequence[dict[str, Any]]) -> bool:
    transient_hits = 0
    last_ws_transient = False
    for st in steps:
        ag = str(st.get("agent") or st.get("source") or "")
        txt = str(st.get("content") or "")
        snippet = txt if len(txt) <= 2400 else (txt[:1200] + "\n" + txt[-1200:])
        if _HARNESS_CRASH_RE.search(snippet):
            return True
        if "WebSurfer" in ag:
            is_tr = bool(_TRANSIENT_WEB_ERR_RE.search(snippet))
            if is_tr:
                transient_hits += 1
            last_ws_transient = is_tr
    return transient_hits >= 2 or last_ws_transient


def _has_giveup_ending_c004(steps: Sequence[dict[str, Any]]) -> bool:
    if not steps:
        return True
    last_txt = str(steps[-1].get("content") or "")
    return bool(_GIVEUP_FINAL_RE.search(last_txt[:600]))


def _render_call_output(call_doc: dict[str, Any]) -> str:
    out = call_doc.get("output") or {}
    choices = out.get("choices") or [{}]
    msg = (choices[0] or {}).get("message") or {} if choices else {}
    parts: list[str] = []
    if msg.get("content"):
        parts.append(str(msg["content"]))
    if msg.get("tool_calls"):
        parts.append("ToolCalls: " + json.dumps(msg["tool_calls"], ensure_ascii=False))
    if call_doc.get("tool_logs"):
        parts.append("ToolLogs: " + json.dumps(call_doc["tool_logs"], ensure_ascii=False))
    return "\n".join(parts).strip()


def _is_speaker_select(text: str) -> bool:
    s = str(text or "").strip()
    return bool(s) and len(s) <= 64 and "\n" not in s and bool(_CAP_SPEAKER_SEL_RE.match(s))


def _infer_agent(call_doc: dict[str, Any]) -> str:
    explicit = str(call_doc.get("agent_name") or "").strip()
    if explicit:
        return explicit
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
    return "Orchestrator"


def _synthesize_step0_from_team_state(rdir: Path, src: str, local_tid: str, team_agents: list[str]) -> str | None:
    safe_tid = _SAFE_TID_RE.sub("_", local_tid)
    bases = []
    if len(rdir.parents) >= 3:
        bases.append(rdir.parents[2] / "_team_states" / src)
    for base in bases:
        if not base.is_dir():
            continue
        for cand_name in (f"{local_tid}.json", f"{safe_tid}.json"):
            fp = base / cand_name
            if fp.is_file():
                try:
                    ts = json.loads(fp.read_text(encoding="utf-8"))
                    bh = ts.get("build_history") or {}
                    entry = next(iter(bh.values()), {}) if isinstance(bh, dict) and bh else {}
                    btask = str(entry.get("building_task") or ts.get("building_task") or "")
                    skills = [ln.lstrip("- ").strip() for ln in btask.splitlines() if ln.strip()]
                    agents = list(team_agents or [])
                    if not agents and isinstance(entry.get("agent_configs"), list):
                        agents = [
                            str(a.get("name") or "")
                            for a in entry["agent_configs"]
                            if isinstance(a, dict) and a.get("name")
                        ]
                    if skills and agents:
                        mapping = {skills[i]: agents[min(i, len(agents) - 1)] for i in range(len(skills))}
                    elif agents:
                        mapping = {f"Role {i + 1}": a for i, a in enumerate(agents)}
                    else:
                        return None
                    return "```json\n" + json.dumps(mapping, indent=4, ensure_ascii=False) + "\n```"
                except Exception:
                    continue
    if team_agents:
        mapping = {f"Role {i + 1}": a for i, a in enumerate(team_agents)}
        return "```json\n" + json.dumps(mapping, indent=4, ensure_ascii=False) + "\n```"
    return None


def _find_task_step0(rdir: Path, src: str, local_tid: str, team_agents: list[str]) -> str | None:
    task_dir = rdir.parent
    if task_dir.is_dir():
        k_dirs = sorted(
            [d for d in task_dir.iterdir() if d.is_dir() and d.name.startswith("k") and d.name[1:].isdigit()],
            key=lambda d: int(d.name[1:]),
        )
        for kd in k_dirs:
            lc = kd / "llm_calls"
            if not lc.is_dir():
                continue
            cfs = sorted(lc.glob("*.json"))
            if not cfs:
                continue
            try:
                doc = json.loads(cfs[0].read_text(encoding="utf-8"))
                msgs = (doc.get("input") or {}).get("messages") or []
                sys_txt = str(msgs[0].get("content") or "") if msgs else ""
                body = _render_call_output(doc).strip()
                if ("Match roles in the role set" in sys_txt) or body.startswith("```json") or body.startswith("{"):
                    return _strip_hygiene_c004(body, strip_terminate=True, anonymize_paths=True).strip()
            except Exception:
                continue
    return _synthesize_step0_from_team_state(rdir, src, local_tid, team_agents)


def build_clean_te_cap_steps_v23(
    rdir: Path,
    task_id: str,
    source: str,
    team_agents: list[str] | None = None,
    *,
    step0_cache: dict[str, str | None] | None = None,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Self-contained mirror of C004 `build_clean_te_cap_steps` with strict expert-only CT attachment."""
    lc = rdir / "llm_calls"
    if not lc.is_dir():
        return [], False, False
    call_files = sorted(lc.glob("*.json"))
    if not call_files:
        return [], False, False
    try:
        raw_calls = [json.loads(p.read_text(encoding="utf-8")) for p in call_files]
    except Exception:
        return [], False, False

    seen_obs: set[str] = set()
    te_steps: list[dict[str, Any]] = []
    last_expert_idx: int | None = None
    last_code_expert_idx: int | None = None

    for idx, call_doc in enumerate(raw_calls):
        raw_body = _render_call_output(call_doc)
        ag = _infer_agent(call_doc)
        body = _strip_hygiene_c004(raw_body, strip_terminate=True, anonymize_paths=True).strip()
        is_sel = False
        if ag == "Orchestrator" and _is_speaker_select(body):
            is_sel = True
            if not body.startswith("Select next speaker:"):
                body = f"Select next speaker: {body}"

        new_ct_chunks: list[str] = []
        if idx + 1 < len(raw_calls):
            nxt_msgs = (raw_calls[idx + 1].get("input") or {}).get("messages") or []
            for msg in nxt_msgs:
                if not isinstance(msg, dict):
                    continue
                mname = str(msg.get("name") or "").strip()
                mrole = str(msg.get("role") or "").strip()
                if mname == "Computer_terminal" or mrole == "Computer_terminal":
                    stdout = _strip_hygiene_c004(str(msg.get("content") or ""), strip_terminate=True, anonymize_paths=True).strip()
                    if not stdout:
                        continue
                    sig = hashlib.sha1(stdout.encode("utf-8")).hexdigest()
                    if sig not in seen_obs:
                        seen_obs.add(sig)
                        new_ct_chunks.append(f"[Computer_terminal]:\n{stdout}")

        drop_this = bool(is_sel and _SEL_CT_RE.match(body))
        if not drop_this and is_sel and te_steps and te_steps[-1]["agent"] == ag and te_steps[-1]["content"] == body:
            drop_this = True

        if not drop_this and body:
            cur_idx = len(te_steps)
            te_steps.append({"index": cur_idx, "agent": ag, "content": body})
            if ag not in ("Orchestrator", "Computer_terminal", "user"):
                last_expert_idx = cur_idx
                if "```" in body:
                    last_code_expert_idx = cur_idx

        if new_ct_chunks:
            target_idx = last_code_expert_idx if last_code_expert_idx is not None else last_expert_idx
            if target_idx is not None and 0 <= target_idx < len(te_steps):
                te_steps[target_idx]["content"] = (
                    te_steps[target_idx]["content"].rstrip() + "\n\n" + "\n\n".join(new_ct_chunks)
                ).strip()
                last_code_expert_idx = None

    has_s0 = False
    if raw_calls and te_steps:
        first_msgs = (raw_calls[0].get("input") or {}).get("messages") or []
        first_sys = str(first_msgs[0].get("content") or "") if first_msgs else ""
        if "Match roles in the role set" in first_sys:
            has_s0 = True
        elif te_steps[0]["agent"] == "Orchestrator" and (
            te_steps[0]["content"].startswith("```json")
            or te_steps[0]["content"].startswith("{")
            or "```json" in te_steps[0]["content"][:200]
        ):
            has_s0 = True

    if not has_s0:
        local_tid = task_id.partition("/")[2] if "/" in task_id else task_id
        cache = step0_cache if step0_cache is not None else {}
        if task_id not in cache:
            cache[task_id] = _find_task_step0(rdir, source, local_tid, list(team_agents or []))
        s0_txt = cache[task_id]
        if not s0_txt:
            specs = sorted({st["agent"] for st in te_steps if st["agent"] not in ("Orchestrator", "Computer_terminal", "user")})
            if specs:
                s0_txt = "```json\n" + json.dumps({f"Role {i + 1}": a for i, a in enumerate(specs)}, indent=4, ensure_ascii=False) + "\n```"
        if s0_txt:
            te_steps = [{"index": 0, "agent": "Orchestrator", "content": s0_txt}] + [
                {**st, "index": i + 1} for i, st in enumerate(te_steps)
            ]
            has_s0 = True

    for i, st in enumerate(te_steps):
        st["index"] = i
    return te_steps, True, has_s0


def load_full_eval_leakage_sets(
    eval_dir: Path,
    extra_leakage_files: Sequence[Path] = (),
) -> tuple[set[str], set[str]]:
    """Load task_ids and normalized questions from all 4 eval benchmarks plus full GAIA val & AB dev."""
    eval_ids, eval_qs = _load_eval_overlap_sets(eval_dir)
    for fp in extra_leakage_files:
        if not fp.is_file():
            continue
        for r in _read_jsonl(fp):
            tid = str(r.get("task_id") or r.get("id") or "").strip()
            if tid:
                eval_ids.add(tid)
                if "/" in tid:
                    eval_ids.add(tid.partition("/")[2])
            nq = _norm_question(r.get("question") or r.get("prompt") or "")
            if len(nq) >= 12:
                eval_qs.add(nq)
    return eval_ids, eval_qs


def _has_eval_overlap(
    rec: dict[str, Any],
    eval_ids: set[str],
    eval_qs: set[str],
) -> bool:
    tid = str(rec.get("task_id") or "").strip()
    if tid and (tid in eval_ids or ("/" in tid and tid.partition("/")[2] in eval_ids)):
        return True
    nq = _norm_question(rec.get("question_raw") or rec.get("prompt") or "")
    return len(nq) >= 12 and nq in eval_qs


def _load_task_map(pool_dirs: Sequence[Path]) -> dict[str, dict[str, Any]]:
    tasks: dict[str, dict[str, Any]] = {}
    for pd in pool_dirs:
        if not pd.is_dir():
            continue
        for p in sorted(pd.glob("*.jsonl")):
            for line in p.open("r", encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    tid = str(r.get("task_id") or "")
                    if tid and tid not in tasks:
                        tasks[tid] = r
    return tasks


def _enforce_fixed_team_captain(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep majority team_sha256 per task_id; preserve legacy rows if no hash exists for a task."""
    by_tid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_tid[str(r["task_id"])].append(r)
    kept: list[dict[str, Any]] = []
    n_dropped = 0
    for tid in sorted(by_tid.keys()):
        xs = by_tid[tid]
        hashes = collections.Counter(str(r.get("team_sha256") or "") for r in xs if str(r.get("team_sha256") or ""))
        if not hashes:
            kept.extend(xs)
            continue
        top_hash = max(hashes.keys(), key=lambda h: (hashes[h], h))
        for r in xs:
            rh = str(r.get("team_sha256") or "")
            if not rh or rh == top_hash:
                kept.append(r)
            else:
                n_dropped += 1
    return kept, n_dropped


def prune_stage1_candidates_for_te_cap(
    dedup_ok: Sequence[dict[str, Any]],
    existing_rows: Sequence[dict[str, Any]],
    *,
    mixed_cap: int = 6,
    nonmixed_cap: int = 2,
    source_buffer: int = 48,
    seed: int = 20261229,
) -> list[dict[str, Any]]:
    """Prune unpairable excess raw candidates BEFORE expensive NFS llm_calls parsing."""
    rng = random.Random(seed)
    existing_non_to = [r for r in existing_rows if not bool(r.get("is_timeout"))]

    by_tk_ys: dict[str, set[int]] = collections.defaultdict(set)
    exist_tk_y: dict[tuple[str, int], int] = collections.Counter()
    for r in existing_non_to:
        tk = _task_key(r)
        y = int(r["outcome_y"])
        by_tk_ys[tk].add(y)
        exist_tk_y[(tk, y)] += 1
    for r in dedup_ok:
        by_tk_ys[_task_key(r)].add(int(r["outcome_y"]))
    mixed_tids = {tk for tk, ys in by_tk_ys.items() if 0 in ys and 1 in ys}

    # 1. Per-(task_key, outcome_y) pruning with +1..+2 buffer for Stage-2 rejections
    cand_by_tk_y: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in dedup_ok:
        cand_by_tk_y[(_task_key(r), int(r["outcome_y"]))].append(r)

    task_pruned: list[dict[str, Any]] = []
    for key in sorted(cand_by_tk_y.keys()):
        tk, y = key
        lst = list(cand_by_tk_y[key])
        rng.shuffle(lst)
        limit = (int(mixed_cap) + 2) if tk in mixed_tids else (int(nonmixed_cap) + 1)
        need = max(0, limit - exist_tk_y.get(key, 0))
        if need > 0:
            task_pruned.extend(lst[:need])

    # 2. Per-source 1:1 minority-side pruning with generous buffer so excess majority passes/fails
    #    never waste thousands of NFS llm_calls JSON opens.
    exist_src_y: dict[tuple[str, int], int] = collections.Counter()
    for (tk, y), cnt in exist_tk_y.items():
        src = tk.split("::", 1)[0]
        cap_k = int(mixed_cap) if tk in mixed_tids else int(nonmixed_cap)
        exist_src_y[(src, y)] += min(cnt, cap_k)

    cand_src_y: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in task_pruned:
        src = str(r.get("source") or "unknown").strip().lower()
        cand_src_y[(src, int(r["outcome_y"]))].append(r)

    srcs = sorted({s for s, _ in exist_src_y.keys()} | {s for s, _ in cand_src_y.keys()})
    pruned: list[dict[str, Any]] = []
    for src in srcs:
        tot_0 = exist_src_y.get((src, 0), 0) + len(cand_src_y.get((src, 0), []))
        tot_1 = exist_src_y.get((src, 1), 0) + len(cand_src_y.get((src, 1), []))
        max_p_src = min(tot_0, tot_1)
        for y in (0, 1):
            cands = list(cand_src_y.get((src, y), []))
            if not cands:
                continue
            rng.shuffle(cands)
            cands.sort(key=lambda r: 0 if _task_key(r) in mixed_tids else 1)
            need_s = max(0, (max_p_src + int(source_buffer)) - exist_src_y.get((src, y), 0))
            if need_s > 0:
                pruned.extend(cands[:need_s])
    return pruned


def load_extra_captain_v3_noncode_rollouts(
    rollout_roots: Sequence[Path],
    task_pool_dirs: Sequence[Path],
    noncode_sources: Sequence[str],
    *,
    seen_task_k: set[tuple[str, int]],
    eval_ids: set[str],
    eval_qs: set[str],
    existing_rows: Sequence[dict[str, Any]] = (),
    mixed_cap: int = 6,
    nonmixed_cap: int = 2,
    seed: int = 20261229,
    n_workers: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read-only ingestion of unexported clean non-timeout non-coding C004 Captain rollouts."""
    t0 = time.time()
    task_map = _load_task_map(task_pool_dirs)
    allowed_srcs = {str(s).strip().lower() for s in noncode_sources}
    cand_dirs: list[tuple[Path, str, str]] = []
    for root in rollout_roots:
        if not root.is_dir():
            continue
        exp_name = root.parent.name
        for src_dir in sorted(root.iterdir()):
            if not src_dir.is_dir():
                continue
            src = src_dir.name.strip().lower()
            if src not in allowed_srcs:
                continue
            for tdir in sorted(src_dir.iterdir()):
                if not tdir.is_dir():
                    continue
                for kdir in sorted(tdir.iterdir()):
                    if not kdir.is_dir() or not kdir.name.startswith("k"):
                        continue
                    if (kdir / ".done").exists():
                        cand_dirs.append((kdir, exp_name, src))

    drops: collections.Counter[str] = collections.Counter()

    def _stage1_parse(item: tuple[Path, str, str]) -> tuple[str, dict[str, Any] | None]:
        rdir, exp_name, src_folder = item
        rp = rdir / "result.json"
        gp = rdir / "grade_v3.json"
        mp = rdir / "messages.jsonl"
        if not (rp.is_file() and gp.is_file() and mp.is_file()):
            return ("missing_files", None)
        try:
            res = json.loads(rp.read_text(encoding="utf-8"))
            g = json.loads(gp.read_text(encoding="utf-8"))
        except Exception:
            return ("corrupt_json", None)

        tid = str(res.get("task_id") or "").strip()
        src = str(res.get("source") or src_folder).strip().lower()
        k_val = int(res.get("k") or 0)
        if not tid or src not in allowed_srcs:
            return ("excluded_src", None)
        if (tid, k_val) in seen_task_k:
            return ("already_in_exported", None)
        if res.get("error") or res.get("infra_error") or g.get("status") != "graded":
            return ("rollout_or_grade_err", None)
        det = g.get("detail") or {}
        if det.get("parse_ok") is False or det.get("disputed_fail"):
            return ("judge_parse_or_disputed", None)
        if det.get("is_strict_pass"):
            y = 1
        elif det.get("fail_agreed"):
            y = 0
        else:
            return ("non_strict_or_unagreed", None)

        trec = task_map.get(tid) or {}
        q_raw = str(trec.get("question") or "").strip()
        if tid in eval_ids or ("/" in tid and tid.partition("/")[2] in eval_ids):
            return ("eval_leakage", None)
        if q_raw and len(_norm_question(q_raw)) >= 12 and _norm_question(q_raw) in eval_qs:
            return ("eval_leakage", None)

        try:
            raw_msgs = [json.loads(line) for line in mp.open("r", encoding="utf-8") if line.strip()]
        except Exception:
            return ("corrupt_messages", None)

        steps: list[dict[str, Any]] = []
        raw_last_c = ""
        for m in raw_msgs:
            raw_c = str(m.get("content") or "")
            c = _strip_hygiene_c004(raw_c, strip_terminate=True, anonymize_paths=True)
            if c:
                raw_last_c = raw_c
                steps.append({"index": len(steps), "agent": str(m.get("source") or "Agent").strip(), "content": c})
        if len(steps) < 5:
            return ("ultra_short_lt5", None)
        if not q_raw:
            q_raw = steps[0]["content"]
            if len(_norm_question(q_raw)) >= 12 and _norm_question(q_raw) in eval_qs:
                return ("eval_leakage", None)

        max_lim = int(res.get("max_round_limit") or 30)
        term = str(res.get("termination_reason") or "").lower()
        n_rds = int(res.get("n_rounds") or 0)
        has_clean_ans = ("## ANSWER" in raw_last_c) or ("## ANSWER" in steps[-1]["content"])
        hit_cap = bool(_CAP_MAX_ROUND_RE.search(term) or n_rds >= max_lim)
        is_to = bool("wall_time" in term or (hit_cap and not has_clean_ans))
        if is_to:
            return ("timeout", None)
        if _has_harness_crash_c004(steps):
            return ("harness_crash", None)
        if _has_giveup_ending_c004(steps):
            return ("giveup_ending", None)

        rec: dict[str, Any] = {
            "id": f"{exp_name}/{tid}/k{k_val}",
            "task_id": tid,
            "source": src,
            "experiment": exp_name,
            "k": k_val,
            "prompt": q_raw,
            "question_raw": q_raw,
            "steps": steps,
            "outcome_y": y,
            "is_timeout": False,
            "n_rounds": n_rds,
            "n_steps": len(steps),
            "last_step_chars": len(steps[-1]["content"]),
            "has_filesurfer": False,
            "has_websurfer": False,
            "has_coder": any(("Coder" in st["agent"] or "Computer_terminal" in st["agent"]) for st in steps),
            "raw_llm_calls_dir": str(rdir / "llm_calls") if (rdir / "llm_calls").is_dir() else "",
            "team_sha256": str(res.get("team_sha256") or ""),
            "team_agents": list(res.get("team_agents") or []),
            "_rdir": str(rdir),
        }
        return ("ok", rec)

    stage1_ok: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(4, max(1, int(n_workers)))) as ex:
        for status, rec in ex.map(_stage1_parse, cand_dirs):
            if status == "ok" and rec is not None:
                stage1_ok.append(rec)
            else:
                drops[status] += 1

    # Deduplicate any duplicate (tid, k) across captain_rollouts_v3 and captain_env_pilot
    dedup_ok: list[dict[str, Any]] = []
    local_seen: set[tuple[str, int]] = set()
    for r in stage1_ok:
        key = (str(r["task_id"]), int(r["k"]))
        if key in local_seen:
            drops["dup_across_roots"] += 1
            continue
        local_seen.add(key)
        dedup_ok.append(r)

    t1 = time.time()
    stage2_cands = prune_stage1_candidates_for_te_cap(
        dedup_ok,
        existing_rows,
        mixed_cap=mixed_cap,
        nonmixed_cap=nonmixed_cap,
        source_buffer=48,
        seed=seed,
    )
    drops["pruned_unpairable_before_stage2"] += len(dedup_ok) - len(stage2_cands)
    print(
        f"[captain_raw_topup] stage1 done in {t1 - t0:.1f}s: scanned={len(cand_dirs)} -> "
        f"dedup_ok={len(dedup_ok)} -> pruned_for_stage2={len(stage2_cands)}",
        flush=True,
    )

    def _stage2_te_cap(rec: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        rdir = Path(rec["_rdir"])
        te_steps, ok_lc, ok_s0 = build_clean_te_cap_steps_v23(
            rdir, str(rec["task_id"]), str(rec["source"]), list(rec.get("team_agents") or [])
        )
        if not ok_lc or not te_steps or not ok_s0:
            return ("missing_te_cap_or_s0", None)
        if _has_harness_crash_c004(te_steps):
            return ("harness_crash_te_cap", None)
        for st in te_steps:
            ag = str(st.get("agent") or "")
            txt = str(st.get("content") or "")
            if ag == "Orchestrator" and "[Computer_terminal]:" in txt:
                return ("te_cap_orch_ct_defect", None)
            if ag == "Orchestrator" and _SEL_CT_RE.match(txt.strip()):
                return ("te_cap_sel_ct_defect", None)
        out_r = {k: v for k, v in rec.items() if k != "_rdir"}
        out_r["te_cap_steps"] = te_steps
        out_r["n_te_cap_steps"] = len(te_steps)
        if is_infra_crash_trace(out_r, system="captain_agent"):
            return ("infra_crash_v22", None)
        if not is_captain_clean_eligible(out_r):
            return ("cap_ineligible_v22", None)
        return ("ok", out_r)

    final_extra: list[dict[str, Any]] = []
    accepted_by_src: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    with ThreadPoolExecutor(max_workers=min(4, max(1, int(n_workers)))) as ex:
        for status, rec in ex.map(_stage2_te_cap, stage2_cands):
            if status == "ok" and rec is not None:
                final_extra.append(rec)
                accepted_by_src[str(rec["source"])][int(rec["outcome_y"])] += 1
            else:
                drops[status] += 1

    print(
        f"[captain_raw_topup] stage2 done in {time.time() - t1:.1f}s (total {time.time() - t0:.1f}s): "
        f"accepted={len(final_extra)} by_src={ {s: [v[0], v[1]] for s, v in sorted(accepted_by_src.items())} }",
        flush=True,
    )
    stats = {
        "n_done_dirs_scanned": len(cand_dirs),
        "n_stage1_passed": len(dedup_ok),
        "n_stage2_candidates": len(stage2_cands),
        "n_accepted_extra": len(final_extra),
        "accepted_by_source_fail_pass": {s: [v[0], v[1]] for s, v in sorted(accepted_by_src.items())},
        "drop_counts": dict(sorted(drops.items())),
    }
    return final_extra, stats


def _build_same_task_first_pairs_in_bucket(
    bucket_rows: Sequence[dict[str, Any]],
    *,
    meta_map: dict[int, tuple[int, int]],
    rng: random.Random,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair exact same-task (pass, fail) siblings first, then length-matched remaining rows in bucket."""
    by_tk: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = collections.defaultdict(lambda: ([], []))
    for r in bucket_rows:
        if int(r["outcome_y"]) == 1:
            by_tk[_task_key(r)][0].append(r)
        else:
            by_tk[_task_key(r)][1].append(r)

    same_task_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    rem_rows: list[dict[str, Any]] = []
    for tk in sorted(by_tk.keys()):
        ps, fs = by_tk[tk]
        if ps and fs:
            ps_l = list(ps)
            fs_l = list(fs)
            rng.shuffle(ps_l)
            rng.shuffle(fs_l)
            ps_l.sort(key=lambda r: meta_map[id(r)])
            fs_l.sort(key=lambda r: meta_map[id(r)])
            m = min(len(ps_l), len(fs_l))
            # Greedy length matching among the top-m ranked pass/fail rollouts of this task
            chosen_p = ps_l[:m]
            chosen_f = fs_l[:m]
            rem_f = list(chosen_f)
            for p_row in sorted(chosen_p, key=lambda r: int(r.get("n_steps") or len(r.get("steps") or [])), reverse=True):
                pl = int(p_row.get("n_steps") or len(p_row.get("steps") or []))
                bi = min(
                    range(len(rem_f)),
                    key=lambda i: (abs(int(rem_f[i].get("n_steps") or len(rem_f[i].get("steps") or [])) - pl), meta_map[id(rem_f[i])]),
                )
                same_task_pairs.append((p_row, rem_f.pop(bi)))
            rem_rows.extend(ps_l[m:])
            rem_rows.extend(fs_l[m:])
        else:
            rem_rows.extend(ps)
            rem_rows.extend(fs)

    def _same_pair_rank(pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple[int, int, int]:
        mp, mf = meta_map[id(pair[0])], meta_map[id(pair[1])]
        lp = int(pair[0].get("n_steps") or len(pair[0].get("steps") or []))
        lf = int(pair[1].get("n_steps") or len(pair[1].get("steps") or []))
        return (max(mp[1], mf[1]), min(mp[1], mf[1]), abs(lp - lf))

    same_task_pairs.sort(key=_same_pair_rank)
    other_pairs = _build_ranked_pairs_in_bucket(rem_rows, meta_map=meta_map, rng=rng)
    return same_task_pairs + other_pairs


def build_clean_balanced_v23_subset(
    clean_rows: Sequence[dict[str, Any]],
    *,
    system: str,
    mixed_cap_per_class_per_task: int = 6,
    nonmixed_cap_per_task: int = 2,
    target_total: int | None = 4000,
    source_max_traces: dict[str, int] | None = None,
    source_fallback_max_traces: dict[str, int] | None = None,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Build redesigned v2.3 zero-timeout exact-source-balanced subset with differentiated task & source caps."""
    rng = random.Random(seed)
    source_rows = [r for r in clean_rows if not bool(r.get("is_timeout"))]
    src_caps = {str(k).strip().lower(): int(v) for k, v in (source_max_traces or {}).items()}
    src_fb_caps = {str(k).strip().lower(): int(v) for k, v in (source_fallback_max_traces or {}).items()}

    by_task: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in source_rows:
        by_task[_task_key(r)][int(r["outcome_y"])] += 1
    mixed_tids = {t for t, (nf, np_) in by_task.items() if nf > 0 and np_ > 0}

    def _bucket_key(r: dict[str, Any]) -> tuple[Any, ...]:
        src = str(r.get("source") or "unknown").strip().lower()
        if system == "m1":
            sb = str(r.get("serp_bucket") or classify_m1_serp_engine(r.get("steps") or []))
            return (src, sb, 0)
        return (src, 0)

    # Enforce differentiated per-task caps globally BEFORE bucketing
    by_tk_y: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in source_rows:
        by_tk_y[(_task_key(r), int(r["outcome_y"]))].append(r)

    capped_rows: list[dict[str, Any]] = []
    meta_map: dict[int, tuple[int, int]] = {}
    for key in sorted(by_tk_y.keys()):
        tk, _y = key
        lst = list(by_tk_y[key])
        rng.shuffle(lst)
        is_mix = 0 if tk in mixed_tids else 1
        cap_k = int(mixed_cap_per_class_per_task) if is_mix == 0 else int(nonmixed_cap_per_task)
        kept = lst[:cap_k]
        for rr_rank, row in enumerate(kept):
            meta_map[id(row)] = (is_mix, rr_rank)
            capped_rows.append(row)

    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in capped_rows:
        buckets[_bucket_key(r)].append(r)

    # Stage 1: Same-task-first pairing inside (source, serp_bucket) [M1] or (source,) [Captain]
    raw_s1_by_bk: dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any]]]] = {
        bk: _build_same_task_first_pairs_in_bucket(buckets[bk], meta_map=meta_map, rng=rng)
        for bk in sorted(buckets.keys())
    }

    def _apply_source_cap_to_bks(
        pairs_by_bk: dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any]]]],
        caps_traces: dict[str, int],
    ) -> tuple[
        dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any]]]],
        dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    ]:
        kept_by_bk: dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        overflow_by_src: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        bks_by_src: dict[str, list[tuple[Any, ...]]] = collections.defaultdict(list)
        for bk in sorted(pairs_by_bk.keys()):
            bks_by_src[str(bk[0])].append(bk)
        for src, bks in sorted(bks_by_src.items()):
            tot_p = sum(len(pairs_by_bk[bk]) for bk in bks)
            if src not in caps_traces or tot_p <= (caps_traces[src] // 2):
                for bk in bks:
                    kept_by_bk[bk] = list(pairs_by_bk[bk])
            else:
                cap_p = max(0, caps_traces[src] // 2)
                sub_map = {bk: list(pairs_by_bk[bk]) for bk in bks}
                exact = {bk: len(sub_map[bk]) * cap_p / float(tot_p) for bk in bks}
                alloc = {bk: int(math.floor(exact[bk])) for bk in bks}
                rem = cap_p - sum(alloc.values())
                order = sorted(
                    [bk for bk in bks if alloc[bk] < len(sub_map[bk])],
                    key=lambda bk: (-(exact[bk] - alloc[bk]), bk),
                )
                for bk in order[:rem]:
                    alloc[bk] += 1
                ov: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for bk in bks:
                    kept_by_bk[bk] = sub_map[bk][: alloc[bk]]
                    ov.extend(sub_map[bk][alloc[bk] :])
                overflow_by_src[src] = ov
        return kept_by_bk, overflow_by_src

    s1_capped_by_bk, overflow_capped_by_src = _apply_source_cap_to_bks(raw_s1_by_bk, src_caps)
    s1_uncapped_pairs = sum(len(v) for bk, v in s1_capped_by_bk.items() if str(bk[0]) not in src_caps)
    s1_total_pairs = sum(len(v) for v in s1_capped_by_bk.values())

    if target_total is None:
        chosen = [x for bk in sorted(s1_capped_by_bk.keys()) for pair in s1_capped_by_bk[bk] for x in pair]
        rng.shuffle(chosen)
        diag = {
            "s1_uncapped_pairs": s1_uncapped_pairs,
            "s1_total_pairs": s1_total_pairs,
            "s15_same_source_pairs_added": 0,
            "fallback_pairs_added": {},
        }
        return chosen, compute_subset_audit(chosen), diag

    if target_total <= 0 or target_total % 2 != 0:
        raise ValueError(f"target_total must be a positive even integer, got {target_total}")
    target_pairs = target_total // 2
    s15_added = 0
    fb_added: dict[str, int] = {}

    if s1_total_pairs >= target_pairs:
        selected_pairs = _select_proportional_pairs(s1_capped_by_bk, target_pairs)
    else:
        selected_pairs = [p for bk in sorted(s1_capped_by_bk.keys()) for p in s1_capped_by_bk[bk]]
        used_obj_ids = {id(x) for pair in selected_pairs for x in pair}

        # Stage 1.5 (strictly within source! Relax SERP bucket on M1 only; never cross sources!)
        need_more = target_pairs - len(selected_pairs)
        if need_more > 0 and system == "m1":
            rem_by_src: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for r in capped_rows:
                if id(r) in used_obj_ids:
                    continue
                src = str(r.get("source") or "unknown").strip().lower()
                if src in src_caps:
                    continue
                rem_by_src[src].append(r)
            s15_by_src = {
                src: _build_same_task_first_pairs_in_bucket(rs, meta_map=meta_map, rng=rng)
                for src, rs in sorted(rem_by_src.items())
            }
            avail_s15 = sum(len(v) for v in s15_by_src.values())
            take_s15 = min(need_more, avail_s15)
            if take_s15 > 0:
                picked_s15 = _select_proportional_pairs(s15_by_src, take_s15)
                selected_pairs.extend(picked_s15)
                s15_added = len(picked_s15)
                for pair in picked_s15:
                    used_obj_ids.add(id(pair[0]))
                    used_obj_ids.add(id(pair[1]))

        # Fallback guard: unlock capped source (e.g., bigcodebench) ONLY up to fallback_max_traces if deficit > 0
        need_fb = target_pairs - len(selected_pairs)
        if need_fb > 0 and src_fb_caps:
            for src in sorted(src_fb_caps.keys()):
                if need_fb <= 0:
                    break
                cur_cap_p = src_caps.get(src, 0) // 2
                fb_cap_p = src_fb_caps[src] // 2
                extra_allow = max(0, fb_cap_p - cur_cap_p)
                ov_list = overflow_capped_by_src.get(src, [])
                take = min(need_fb, extra_allow, len(ov_list))
                if take > 0:
                    selected_pairs.extend(ov_list[:take])
                    fb_added[src] = take
                    need_fb -= take

        if len(selected_pairs) < target_pairs:
            per_src_avail = {
                src: sum(len(v) for bk, v in s1_capped_by_bk.items() if str(bk[0]) == src)
                for src in sorted({str(bk[0]) for bk in s1_capped_by_bk.keys()})
            }
            raise ValueError(
                f"[{system}] Insufficient clean source-balanced pairs for target_total={target_total}: "
                f"need {target_pairs} pairs, have {len(selected_pairs)} "
                f"(s1_uncapped={s1_uncapped_pairs}, s1_total={s1_total_pairs}, s15={s15_added}, fb={fb_added}, "
                f"per_src_s1_pairs={per_src_avail})"
            )

    chosen_exact = [x for pair in selected_pairs for x in pair]
    assert len(chosen_exact) == target_total, f"Expected {target_total}, got {len(chosen_exact)}"
    rng.shuffle(chosen_exact)
    diag = {
        "s1_uncapped_pairs": s1_uncapped_pairs,
        "s1_total_pairs": s1_total_pairs,
        "s15_same_source_pairs_added": s15_added,
        "fallback_pairs_added": fb_added,
    }
    return chosen_exact, compute_subset_audit(chosen_exact), diag


def build_clean_disjoint_val_and_train_v23(
    clean_train_pool: Sequence[dict[str, Any]],
    clean_val_pool: Sequence[dict[str, Any]],
    *,
    system: str,
    mixed_cap_per_class_per_task: int = 6,
    nonmixed_cap_per_task: int = 2,
    train_target: int = 4000,
    val_cap: int = 3,
    val_target: int = 440,
    train_source_max_traces: dict[str, int] | None = None,
    train_source_fallback_max_traces: dict[str, int] | None = None,
    val_source_max_traces: dict[str, int] | None = None,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Build strictly task- & question-disjoint zero-timeout val (val_target) and train (train_target)."""
    if val_target <= 0 or val_target % 2 != 0:
        raise ValueError(f"val_target must be a positive even integer, got {val_target}")

    rng = random.Random(seed + 17)
    seen_ids: set[str] = set()
    all_non_to: list[dict[str, Any]] = []
    orig_val_tids: set[str] = set()
    for is_v, seq in ((True, clean_val_pool), (False, clean_train_pool)):
        for r in seq:
            if bool(r.get("is_timeout")):
                continue
            rid = str(r.get("id") or "")
            if rid and rid in seen_ids:
                continue
            if rid:
                seen_ids.add(rid)
            if is_v:
                orig_val_tids.add(_task_key(r))
            all_non_to.append(r)

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_non_to:
        by_task[_task_key(r)].append(r)

    def _is_mixed(rows_t: Sequence[dict[str, Any]]) -> bool:
        ys = {int(x["outcome_y"]) for x in rows_t}
        return 0 in ys and 1 in ys

    val_caps = {str(k).strip().lower(): int(v) for k, v in (val_source_max_traces or {}).items()}
    orig_val_mixed = sorted(tk for tk in orig_val_tids if tk in by_task and _is_mixed(by_task[tk]))
    # Prioritize non-capped-source mixed tasks for validation top-ups so BCB never starves val non-code tasks
    other_small_noncap = [
        tk
        for tk in sorted(by_task.keys())
        if tk not in orig_val_tids
        and _is_mixed(by_task[tk])
        and len(by_task[tk]) <= 6
        and tk.split("::", 1)[0] not in val_caps
    ]
    other_large_noncap = [
        tk
        for tk in sorted(by_task.keys())
        if tk not in orig_val_tids
        and _is_mixed(by_task[tk])
        and len(by_task[tk]) > 6
        and tk.split("::", 1)[0] not in val_caps
    ]
    other_capped_mixed = [
        tk
        for tk in sorted(by_task.keys())
        if tk not in orig_val_tids and _is_mixed(by_task[tk]) and tk.split("::", 1)[0] in val_caps
    ]
    rng.shuffle(other_small_noncap)
    rng.shuffle(other_large_noncap)
    rng.shuffle(other_capped_mixed)
    ordered_val_tasks = orig_val_mixed + other_small_noncap + other_large_noncap + other_capped_mixed

    cand_val_rows: list[dict[str, Any]] = []
    init_n = len(orig_val_mixed)
    for tk in ordered_val_tasks[:init_n]:
        cand_val_rows.extend(by_task[tk])
    idx_ptr = init_n

    def _stage1_val_avail(rows_c: Sequence[dict[str, Any]]) -> int:
        if not rows_c:
            return 0
        _, au, _ = build_clean_balanced_v23_subset(
            rows_c,
            system=system,
            mixed_cap_per_class_per_task=val_cap,
            nonmixed_cap_per_task=0,
            target_total=None,
            source_max_traces=val_caps,
            seed=seed + 17,
        )
        return int(au.get("n_traces", 0))

    margin = max(4, min(20, val_target // 10))
    step_t = 4 if val_target >= 200 else 1
    while idx_ptr < len(ordered_val_tasks) and _stage1_val_avail(cand_val_rows) < (val_target + margin):
        batch_tks = ordered_val_tasks[idx_ptr : idx_ptr + step_t]
        for tk in batch_tks:
            cand_val_rows.extend(by_task[tk])
        idx_ptr += len(batch_tks)

    val_chosen, val_raw_audit, _ = build_clean_balanced_v23_subset(
        cand_val_rows,
        system=system,
        mixed_cap_per_class_per_task=val_cap,
        nonmixed_cap_per_task=0,
        target_total=val_target,
        source_max_traces=val_caps,
        seed=seed + 17,
    )
    final_val_tids = {_task_key(r) for r in val_chosen}
    final_val_qs = {
        _norm_question(r.get("question_raw") or r.get("prompt") or "")
        for r in val_chosen
        if len(_norm_question(r.get("question_raw") or r.get("prompt") or "")) >= 12
    }
    rem_train_pool = [
        r
        for r in all_non_to
        if _task_key(r) not in final_val_tids
        and _norm_question(r.get("question_raw") or r.get("prompt") or "") not in final_val_qs
    ]
    train_chosen, train_raw_audit, train_diag = build_clean_balanced_v23_subset(
        rem_train_pool,
        system=system,
        mixed_cap_per_class_per_task=mixed_cap_per_class_per_task,
        nonmixed_cap_per_task=nonmixed_cap_per_task,
        target_total=train_target,
        source_max_traces=train_source_max_traces,
        source_fallback_max_traces=train_source_fallback_max_traces,
        seed=seed,
    )
    assert not ({_task_key(r) for r in train_chosen} & final_val_tids), "Task overlap between train and val!"
    return train_chosen, train_raw_audit, train_diag, val_chosen, val_raw_audit


def compute_paired_batch_audit(rows: Sequence[dict[str, Any]], *, batch_size: int = 16, seed: int = 101) -> dict[str, Any]:
    """Audit `build_balanced_paired_batches` in-batch same-task and same-source pair structure."""
    batches = build_balanced_paired_batches(rows, batch_size=batch_size, seed=seed, epoch=0)
    half = batch_size // 2
    n_tot_pairs = 0
    n_same_task = 0
    n_same_src = 0
    n_dups = 0
    same_task_per_batch: list[int] = []
    for b in batches:
        if len(set(b)) != len(b):
            n_dups += len(b) - len(set(b))
        st_b = 0
        for j in range(half):
            rp = rows[b[j]]
            rn = rows[b[half + j]]
            n_tot_pairs += 1
            if str(rp.get("task_id")) == str(rn.get("task_id")):
                n_same_task += 1
                st_b += 1
            if str(rp.get("source") or "").lower() == str(rn.get("source") or "").lower():
                n_same_src += 1
        same_task_per_batch.append(st_b)
    return {
        "batch_size": int(batch_size),
        "n_batches": len(batches),
        "n_total_pairs": n_tot_pairs,
        "n_same_task_pairs": n_same_task,
        "same_task_pair_frac": round(n_same_task / max(1, n_tot_pairs), 4),
        "n_same_source_pairs": n_same_src,
        "same_source_pair_frac": round(n_same_src / max(1, n_tot_pairs), 4),
        "mean_same_task_pairs_per_batch": round(float(np.mean(same_task_per_batch)), 3) if same_task_per_batch else 0.0,
        "n_intra_batch_dups": n_dups,
    }


def compute_modality_and_hygiene_audit(rows: Sequence[dict[str, Any]], *, system: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute tool-use modality profile and strict V2.2/V2.3 text hygiene invariants."""
    n = max(1, len(rows))
    lens: list[int] = []
    has_web = has_file = has_code = 0
    n_term_last = 0
    n_host_path = 0
    n_raw_b64 = 0
    n_orch_ct = 0
    n_sel_ct = 0
    min_scoreable = 10**9

    for r in rows:
        steps = r.get("steps") or []
        lens.append(len(steps))
        scoreable = [st for st in steps if str(st.get("agent") or "").strip().lower() not in ("user", "human")]
        min_scoreable = min(min_scoreable, len(scoreable))
        if steps:
            last_c = str(steps[-1].get("content") or "").strip()
            if last_c.upper() == "TERMINATE":
                n_term_last += 1
        txt_all = "\n".join(f"{st.get('agent', '')} {st.get('content', '')}" for st in steps)
        low = txt_all.lower()
        if any(k in low for k in ("websurfer", "search.local", "http://", "https://", "perform_web_search", "requests.get", "wikipedia")):
            has_web += 1
        if any(k in low for k in ("filesurfer", "/workspace", ".csv", ".xlsx", ".pdf", ".docx", ".pptx", ".zip", "pandas", "read_csv", "read_excel")):
            has_file += 1
        if any(k in low for k in ("```python", "computerterminal", "computer_terminal", "exitcode:")):
            has_code += 1
        if _AUDIT_HOST_PATH_RE.search(txt_all):
            n_host_path += 1
        if _AUDIT_RAW_B64_RE.search(txt_all):
            n_raw_b64 += 1
        if system == "captain":
            for st in steps:
                ag = str(st.get("agent") or "")
                c = str(st.get("content") or "")
                if ag == "Orchestrator" and "[Computer_terminal]:" in c:
                    n_orch_ct += 1
                if ag == "Orchestrator" and _SEL_CT_RE.match(c.strip()):
                    n_sel_ct += 1

    modality = {
        "n_traces": len(rows),
        "med_steps": int(np.median(lens)) if lens else 0,
        "p90_steps": int(np.percentile(lens, 90)) if lens else 0,
        "web_frac": round(has_web / float(n), 4),
        "file_frac": round(has_file / float(n), 4),
        "code_exec_frac": round(has_code / float(n), 4),
    }
    hygiene = {
        "n_trailing_terminate_last": n_term_last,
        "n_host_path_hits": n_host_path,
        "n_raw_b64_hits": n_raw_b64,
        "min_scoreable_steps": int(min_scoreable if lens else 0),
        "n_te_cap_orch_ct_defects": n_orch_ct,
        "n_te_cap_sel_ct_defects": n_sel_ct,
    }
    return modality, hygiene


def _prepare_v23_system(
    sys_key: str,
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    eval_ids: set[str],
    eval_qs: set[str],
    prep_subdir: str = "prepared_4k_v23",
) -> dict[str, Any]:
    params = cfg["params"]
    ds_by_id = {entry["id"]: entry["content"] for entry in cfg["setup"]["dataset"]}
    syn_root = REPO / str(params["synthetic_repo_root"])
    corpus_dirs = [REPO / str(p) for p in params["corpus_dirs_by_system"][sys_key]]
    exclude_sources = {str(s).strip().lower() for s in params.get("exclude_sources", ["tablebench", "da_code", "math", "mbpp_plus"])}
    train_target = int(params.get("target_total", 4000))
    val_target = int(params.get("val_target_total", 440))
    mixed_cap_by_sys = dict(params.get("mixed_cap_by_system") or {})
    mixed_cap = int(mixed_cap_by_sys.get(sys_key, params.get("mixed_cap_per_class_per_task", 6)))
    nonmixed_cap = int(params.get("nonmixed_cap_per_task", 2))
    val_cap = int(params.get("val_cap_per_class_per_task", 3))
    train_src_caps = dict(params.get("train_source_max_traces") or {})
    train_src_fb_caps = dict(params.get("train_source_fallback_max_traces") or {})
    val_src_caps = dict(params.get("val_source_max_traces") or {})
    seed = int(params.get("prepare_seed", 20261229))
    batch_pair_seed = int(params.get("batch_pair_seed", 101))
    n_workers = min(4, int(params.get("cpu_workers", 4)))

    raw_train = _load_and_dedup_corpora(corpus_dirs, "train.jsonl")
    raw_val = _load_and_dedup_corpora(corpus_dirs, "val_mixed_clean.jsonl")

    raw_topup_stats: dict[str, Any] = {}
    if sys_key == "captain" and "trajectories_v31_captain_raw_noncode_v1" in ds_by_id:
        rcfg = ds_by_id["trajectories_v31_captain_raw_noncode_v1"]
        seen_tk = {(str(r.get("task_id") or ""), int(r.get("k") or 0)) for r in (raw_train + raw_val)}
        extra_cap, raw_topup_stats = load_extra_captain_v3_noncode_rollouts(
            [REPO / p for p in rcfg["rollout_roots"]],
            [REPO / p for p in rcfg["task_pool_dirs"]],
            rcfg["noncode_sources"],
            seen_task_k=seen_tk,
            eval_ids=eval_ids,
            eval_qs=eval_qs,
            existing_rows=raw_train + raw_val,
            mixed_cap=mixed_cap,
            nonmixed_cap=nonmixed_cap,
            seed=seed,
            n_workers=n_workers,
        )
        raw_train.extend(extra_cap)

    drop_counts: collections.Counter[str] = collections.Counter()
    clean_train: list[dict[str, Any]] = []
    for r in raw_train:
        src = str(r.get("source") or "unknown").strip().lower()
        if src in exclude_sources:
            drop_counts[f"excl_src_{src}"] += 1
            continue
        if _has_eval_overlap(r, eval_ids, eval_qs):
            drop_counts["eval_overlap"] += 1
            continue
        if is_infra_crash_trace(r, system=("magentic_one" if sys_key == "m1" else "captain_agent")):
            drop_counts["infra_crash"] += 1
            continue
        if sys_key == "captain":
            if not is_captain_clean_eligible(r):
                drop_counts["cap_ineligible_pass" if int(r["outcome_y"]) == 1 else "cap_ineligible_fail"] += 1
                continue
        else:
            if is_m1_timeout_rescue(r):
                drop_counts["m1_timeout_rescue_pass"] += 1
                continue
        r2 = dict(r)
        if sys_key == "m1":
            r2["serp_bucket"] = classify_m1_serp_engine(r2.get("steps") or [])
        clean_train.append(r2)

    val_drop_counts: collections.Counter[str] = collections.Counter()
    clean_val_raw: list[dict[str, Any]] = []
    for r in raw_val:
        src = str(r.get("source") or "unknown").strip().lower()
        if src in exclude_sources:
            val_drop_counts[f"excl_src_{src}"] += 1
            continue
        if _has_eval_overlap(r, eval_ids, eval_qs):
            val_drop_counts["eval_overlap"] += 1
            continue
        if is_infra_crash_trace(r, system=("magentic_one" if sys_key == "m1" else "captain_agent")):
            val_drop_counts["infra_crash"] += 1
            continue
        if sys_key == "captain" and not is_captain_clean_eligible(r):
            val_drop_counts["cap_ineligible"] += 1
            continue
        if sys_key == "m1" and is_m1_timeout_rescue(r):
            val_drop_counts["m1_timeout_rescue_pass"] += 1
            continue
        r2 = dict(r)
        if sys_key == "m1":
            r2["serp_bucket"] = classify_m1_serp_engine(r2.get("steps") or [])
        clean_val_raw.append(r2)

    if sys_key == "captain":
        # Enforce team_sha256 consistency jointly across clean_train + clean_val_raw
        tagged = [(True, r) for r in clean_val_raw] + [(False, r) for r in clean_train]
        kept_all, n_tm_drop = _enforce_fixed_team_captain([r for _, r in tagged])
        kept_ids = {id(r) for r in kept_all}
        clean_val_raw = [r for is_v, r in tagged if is_v and id(r) in kept_ids]
        clean_train = [r for is_v, r in tagged if (not is_v) and id(r) in kept_ids]
        if n_tm_drop:
            drop_counts["captain_team_hash_mismatch"] += n_tm_drop

    train_selected, train_raw_audit, train_diag, val_selected, _ = build_clean_disjoint_val_and_train_v23(
        clean_train,
        clean_val_raw,
        system=sys_key,
        mixed_cap_per_class_per_task=mixed_cap,
        nonmixed_cap_per_task=nonmixed_cap,
        train_target=train_target,
        val_cap=val_cap,
        val_target=val_target,
        train_source_max_traces=train_src_caps,
        train_source_fallback_max_traces=train_src_fb_caps,
        val_source_max_traces=val_src_caps,
        seed=seed,
    )

    view_a, view_b = ("ww_hc_view", "te_m1_view_v22") if sys_key == "m1" else ("ww_ag_view_merged", "te_cap_view")
    val_a_name, val_b_name = (
        ("val_clean_ww_hc_view.jsonl", "val_clean_te_m1_view_v22.jsonl")
        if sys_key == "m1"
        else ("val_clean_ww_ag_view.jsonl", "val_clean_te_cap_view.jsonl")
    )
    t_view_map = _assign_fixed_dual_view_rows(train_selected, view_a, view_b)

    sys_out = out_dir / prep_subdir / sys_key
    cache_dirs = []
    if params.get("render_cache_dir"):
        cache_dirs.append(REPO / str(params["render_cache_dir"]) / sys_key)
    cache_dirs.append(sys_out)

    render_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for cdir in cache_dirs:
        for cfn in ("clean_hybrid_75_25_fixed_dual.jsonl", val_a_name, val_b_name):
            cfp = cdir / cfn
            if cfp.is_file():
                for row_c in _read_jsonl(cfp):
                    bid = str(row_c.get("id") or "").split("::")[0]
                    vname = str(row_c.get("view") or "")
                    if bid and vname:
                        render_cache[(bid, vname)] = row_c

    render_stats: collections.Counter[str] = collections.Counter()
    if sys_key == "m1":
        m1_slots: list[dict[str, Any] | None] = [None] * len(train_selected)
        uncached_idx: list[int] = []
        uncached_tasks: list[tuple[dict[str, Any], Path, bool, bool]] = []
        for idx, r in enumerate(train_selected):
            need_ww = t_view_map[_task_key(r)] == "ww_hc_view"
            tv = "ww_hc_view" if need_ww else "te_m1_view_v22"
            bid = str(r["id"]).split("::")[0]
            if (bid, tv) in render_cache:
                cached = dict(render_cache[(bid, tv)])
                cached["serp_bucket"] = r["serp_bucket"]
                m1_slots[idx] = cached
                render_stats["train_cache_hits"] += 1
            else:
                uncached_idx.append(idx)
                uncached_tasks.append((r, syn_root, need_ww, not need_ww))
        if uncached_tasks:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for slot_i, (r_orig, _, need_ww, _), (te_v, ww_v, st) in zip(
                    uncached_idx, uncached_tasks, ex.map(_render_m1_record_pair, uncached_tasks)
                ):
                    chosen = ww_v if need_ww else te_v
                    chosen["serp_bucket"] = r_orig["serp_bucket"]
                    m1_slots[slot_i] = chosen
                    for k, v in st.items():
                        render_stats[k] += int(v)
        rendered_train = [x for x in m1_slots if x is not None]
    else:
        cap_slots: list[dict[str, Any] | None] = [None] * len(train_selected)
        uncached_idx = []
        uncached_cap: list[dict[str, Any]] = []
        for idx, r in enumerate(train_selected):
            tv = "ww_ag_view_merged" if t_view_map[_task_key(r)] == "ww_ag_view_merged" else "te_cap_view"
            bid = str(r["id"]).split("::")[0]
            if (bid, tv) in render_cache:
                cap_slots[idx] = dict(render_cache[(bid, tv)])
                render_stats["train_cache_hits"] += 1
            else:
                uncached_idx.append(idx)
                uncached_cap.append(r)
        if uncached_cap:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for slot_i, r_orig, (ww_v, te_v, st) in zip(
                    uncached_idx, uncached_cap, ex.map(_render_cap_record_pair, uncached_cap)
                ):
                    cap_slots[slot_i] = ww_v if t_view_map[_task_key(r_orig)] == "ww_ag_view_merged" else te_v
                    for k, v in st.items():
                        render_stats[k] += int(v)
        rendered_train = [x for x in cap_slots if x is not None]

    val_a_slots: list[dict[str, Any] | None] = [None] * len(val_selected)
    val_b_slots: list[dict[str, Any] | None] = [None] * len(val_selected)
    if sys_key == "m1":
        unc_vi: list[int] = []
        unc_vt: list[tuple[dict[str, Any], Path, bool, bool]] = []
        for idx, r in enumerate(val_selected):
            bid = str(r["id"]).split("::")[0]
            if (bid, view_a) in render_cache and (bid, view_b) in render_cache:
                va_c = dict(render_cache[(bid, view_a)])
                vb_c = dict(render_cache[(bid, view_b)])
                va_c["serp_bucket"] = r["serp_bucket"]
                vb_c["serp_bucket"] = r["serp_bucket"]
                val_a_slots[idx] = va_c
                val_b_slots[idx] = vb_c
                render_stats["val_cache_hits"] += 1
            else:
                unc_vi.append(idx)
                unc_vt.append((r, syn_root, True, True))
        if unc_vt:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for slot_i, (r_orig, _, _, _), (te_v, ww_v, _) in zip(
                    unc_vi, unc_vt, ex.map(_render_m1_record_pair, unc_vt)
                ):
                    ww_v["serp_bucket"] = r_orig["serp_bucket"]
                    te_v["serp_bucket"] = r_orig["serp_bucket"]
                    val_a_slots[slot_i] = ww_v
                    val_b_slots[slot_i] = te_v
    else:
        unc_vi = []
        unc_vc: list[dict[str, Any]] = []
        for idx, r in enumerate(val_selected):
            bid = str(r["id"]).split("::")[0]
            if (bid, view_a) in render_cache and (bid, view_b) in render_cache:
                val_a_slots[idx] = dict(render_cache[(bid, view_a)])
                val_b_slots[idx] = dict(render_cache[(bid, view_b)])
                render_stats["val_cache_hits"] += 1
            else:
                unc_vi.append(idx)
                unc_vc.append(r)
        if unc_vc:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for slot_i, _r_orig, (ww_v, te_v, _) in zip(
                    unc_vi, unc_vc, ex.map(_render_cap_record_pair, unc_vc)
                ):
                    val_a_slots[slot_i] = ww_v
                    val_b_slots[slot_i] = te_v
    val_a_rows = [x for x in val_a_slots if x is not None]
    val_b_rows = [x for x in val_b_slots if x is not None]

    # Strict final leakage assertions
    for r in rendered_train + val_a_rows:
        assert not _has_eval_overlap(r, eval_ids, eval_qs), f"Eval leakage detected in {sys_key}: {r.get('id')}"
    tr_tks = {_task_key(r) for r in rendered_train}
    va_tks = {_task_key(r) for r in val_a_rows}
    assert not (tr_tks & va_tks), f"Train/val task_key overlap detected in {sys_key}!"
    tr_qs_final = {_norm_question(r.get("question_raw") or r.get("prompt") or "") for r in rendered_train}
    va_qs_final = {_norm_question(r.get("question_raw") or r.get("prompt") or "") for r in val_a_rows}
    assert not ({q for q in tr_qs_final if len(q) >= 12} & {q for q in va_qs_final if len(q) >= 12}), (
        f"Train/val question overlap detected in {sys_key}!"
    )

    _write_jsonl(rendered_train, sys_out / "clean_hybrid_75_25_fixed_dual.jsonl")
    _write_jsonl(val_a_rows, sys_out / val_a_name)
    _write_jsonl(val_b_rows, sys_out / val_b_name)

    final_audit = compute_subset_audit(rendered_train)
    val_audit = compute_subset_audit(val_b_rows)
    paired_batch_audit = compute_paired_batch_audit(rendered_train, batch_size=16, seed=batch_pair_seed)
    tr_mod, tr_hyg = compute_modality_and_hygiene_audit(rendered_train, system=sys_key)
    va_mod, va_hyg = compute_modality_and_hygiene_audit(val_b_rows, system=sys_key)

    manifest = {
        "system": sys_key,
        "mixed_cap_per_class_per_task": mixed_cap,
        "nonmixed_cap_per_task": nonmixed_cap,
        "val_cap_per_class_per_task": val_cap,
        "target_total": train_target,
        "val_target_total": val_target,
        "train_source_max_traces": train_src_caps,
        "val_source_max_traces": val_src_caps,
        "corpora": [str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p) for p in corpus_dirs],
        "n_raw_train_combined": len(raw_train),
        "n_clean_train_pool": len(clean_train),
        "n_raw_val": len(raw_val),
        "n_clean_val": len(val_selected),
        "raw_topup_stats": raw_topup_stats,
        "train_drop_counts": dict(sorted(drop_counts.items())),
        "val_drop_counts": dict(sorted(val_drop_counts.items())),
        "selection_diag": train_diag,
        "render_stats": dict(sorted(render_stats.items())),
        "scaled_audit": final_audit,
        "scaled_raw_audit": train_raw_audit,
        "val_audit": val_audit,
        "paired_batch_audit": paired_batch_audit,
        "modality_profile": {"train": tr_mod, "val": va_mod},
        "hygiene_audit": {"train": tr_hyg, "val": va_hyg},
        "zero_eval_overlap_verified": True,
        "zero_val_overlap_verified": True,
    }
    (sys_out / "subsets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[prepare_p1e_v23:{sys_key}] pool={len(clean_train)} | N={final_audit['n_traces']} "
        f"({final_audit['n_unique_tasks']} tasks, avg={final_audit['avg_traces_per_task']}, "
        f"mix_tasks={final_audit['n_shared_pass_fail_tasks']}, mix={final_audit['mixed_trace_frac'] * 100:.1f}%, "
        f"1to1_pairs={final_audit['n_1to1_pairs']}, src={final_audit['source_only_auroc']}, "
        f"serp={final_audit['serp_only_auroc']}, to={final_audit['timeout_pass_fail']}, "
        f"len={final_audit['len_only_auroc']}) | "
        f"batches={paired_batch_audit['n_batches']} same_task={paired_batch_audit['mean_same_task_pairs_per_batch']}/8 "
        f"same_src={paired_batch_audit['same_source_pair_frac'] * 100:.1f}% | "
        f"mod(web={tr_mod['web_frac'] * 100:.1f}%, file={tr_mod['file_frac'] * 100:.1f}%, "
        f"code={tr_mod['code_exec_frac'] * 100:.1f}%, med={tr_mod['med_steps']}, p90={tr_mod['p90_steps']}) | "
        f"val={val_audit['n_traces']} (mix={val_audit['mixed_trace_frac'] * 100:.1f}%, src={val_audit['source_only_auroc']}, "
        f"to={val_audit['timeout_pass_fail']}, len={val_audit['len_only_auroc']})",
        flush=True,
    )
    return manifest


def _build_and_verify_eval_splits(eval_dir: Path, prep_root: Path, ref_dir: Path | None) -> None:
    ww_hc_v22, _ = standardize_eval_split_v22(_read_jsonl(eval_dir / "ww_hc.jsonl"), fix_te_m1_step1_role=False)
    ww_ag_raw = _read_jsonl(eval_dir / "ww_ag.jsonl")
    ww_ag_m, _ = standardize_ww_ag_eval_v22(ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=True)
    ww_ag_rt, _ = standardize_ww_ag_eval_v22(ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=False)
    te_m1_raw = _read_jsonl(eval_dir / "te_m1.jsonl")
    te_m1_rr, _ = standardize_eval_split_v22(te_m1_raw, fix_te_m1_step1_role=False)
    te_m1_v22, _ = standardize_eval_split_v22(te_m1_raw, fix_te_m1_step1_role=True)
    te_cap_v22, _ = standardize_eval_split_v22(_read_jsonl(eval_dir / "te_cap.jsonl"), fix_te_m1_step1_role=False)

    out_map = {
        "eval_ww_hc_v22.jsonl": ww_hc_v22,
        "eval_ww_ag_merged.jsonl": ww_ag_m,
        "eval_ww_ag_merged_raw_term.jsonl": ww_ag_rt,
        "eval_te_m1_raw_role_v22.jsonl": te_m1_rr,
        "eval_te_m1_v22.jsonl": te_m1_v22,
        "eval_te_cap_v22.jsonl": te_cap_v22,
    }
    for fn, rows in out_map.items():
        _write_jsonl(rows, prep_root / fn)
        if ref_dir is not None and (ref_dir / fn).is_file():
            ref_rows = _read_jsonl(ref_dir / fn)
            assert len(rows) == len(ref_rows), f"Eval count mismatch on {fn}: {len(rows)} vs {len(ref_rows)}"
            for a, b in zip(rows, ref_rows):
                assert a["id"] == b["id"] and a.get("gt_local") == b.get("gt_local") and len(a["steps"]) == len(b["steps"]), (
                    f"Eval parity mismatch on {fn} id={a.get('id')}"
                )


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare redesigned v2.3 4K clean datasets for M1 and Captain.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prep-subdir", default="prepared_4k_v23")
    ap.add_argument("--system", choices=("m1", "captain", "both"), default="both")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_by_id = {entry["id"]: entry["content"] for entry in cfg["setup"]["dataset"]}
    eval_dir = REPO / ds_by_id["agentic_eval_benchmarks_v2"]["output_dir"]
    extra_leak_files = [
        REPO / p for p in (ds_by_id.get("trajectories_v31_captain_raw_noncode_v1", {}).get("extra_leakage_files") or [])
    ]
    eval_ids, eval_qs = load_full_eval_leakage_sets(eval_dir, extra_leak_files)

    prep_root = args.out_dir / args.prep_subdir
    prep_root.mkdir(parents=True, exist_ok=True)
    ref_dir = REPO / str(cfg["params"]["render_cache_dir"]) if cfg["params"].get("render_cache_dir") else None
    _build_and_verify_eval_splits(eval_dir, prep_root, ref_dir)

    systems = ("m1", "captain") if args.system == "both" else (args.system,)
    for sk in systems:
        _prepare_v23_system(sk, cfg, args.out_dir, eval_ids=eval_ids, eval_qs=eval_qs, prep_subdir=args.prep_subdir)


if __name__ == "__main__":
    main()
