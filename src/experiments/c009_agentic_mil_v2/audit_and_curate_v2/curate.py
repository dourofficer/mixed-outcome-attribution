"""Audit trajectories-v2 quality and benchmark alignment, build canonical val split and 4 pure-agentic curations.

Inputs
    config          resolved YAML config referencing agentic_trajectories_v2_curations_v1
                    and agentic_eval_benchmarks_v1
    raw_parquet     local path to nguyenthanhdo/trajectories-v2 train parquet
    attr_dir        path to attribution benchmarks dir (data/attribution)

Outputs
    val_mixed.jsonl                 canonical held-out strict-mixed validation split (zero task overlap)
    curations/<name>.jsonl          4 pure-agentic training curations (cur1..cur4)
    eval/<benchmark>.jsonl          4 normalized & annotated OOD eval splits (WW-HC, TE-GAIA, TE-AB, MP-Bench)
    manifest.json                   machine-readable audit statistics and leakage invariants
    audit_report.md, summary.md     quality + benchmark-alignment tables (length shortcut AUROC, agent mix,
                                    action-vs-tool-output stats, timeout shares, mixed-pair stats)
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml
from tqdm import tqdm

from src.utils.agentic_v2 import (
    canonicalize_agent,
    is_scoreable_agent,
    split_action_and_tool_output,
    strip_termination_boilerplate,
)


_AGENT_DELIMITER = re.compile(r"^-{10} (.+?) -{10}$")
_UUID_RE = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", re.I)


def norm_question(text: str) -> str:
    """Normalize question text for conservative zero-leakage checking."""
    return re.sub(r"\s+", " ", str(text or "").strip().lower())[:160]


def is_timeout_v2(row: dict[str, Any]) -> bool:
    """Detect max-rounds timeout on both keep_fail and unpaired no_passing_sibling rows."""
    if bool(row.get("fail_timeout")):
        return True
    if int(row.get("n_rounds") or 0) >= 20:
        return True
    term = (str(row.get("termination_reason") or "") + " " + str(row.get("stop_reason") or "")).lower()
    return ("max round" in term) or ("max turn" in term) or ("max_round" in term)


def compute_auroc_from_scores(y_true_pos: list[int], scores: list[float]) -> float:
    """Exact rank-based AUROC without sklearn dependency; returns 0.5 if single-class."""
    n = len(y_true_pos)
    if n == 0:
        return 0.5
    n_pos = sum(y_true_pos)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(ranks[idx] for idx, y in enumerate(y_true_pos) if y == 1)
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def annotate_steps(raw_steps: list[dict[str, Any]], *, strip_terminate: bool = True) -> tuple[list[dict[str, Any]], list[bool]]:
    """Canonicalize agent names, optionally strip trailing TERMINATE, and annotate action vs tool-output spans."""
    steps: list[dict[str, Any]] = []
    scoreable_mask: list[bool] = []
    for pos, st in enumerate(raw_steps):
        ag_raw = str(st.get("agent") or st.get("source") or st.get("role") or "Agent").strip()
        ag_canon = canonicalize_agent(ag_raw)
        txt_raw = str(st.get("content") or "")
        txt = strip_termination_boilerplate(txt_raw) if strip_terminate else txt_raw
        sp = split_action_and_tool_output(ag_canon, txt)
        steps.append(
            {
                "index": int(st.get("index", pos)),
                "agent": ag_raw,
                "canonical_agent": ag_canon,
                "content": txt,
                "action_char_end": int(sp.action_char_end),
                "action_plus_status_char_end": int(sp.action_plus_status_char_end),
                "has_tool_output": bool(sp.has_tool_output),
                "tool_output_kind": str(sp.tool_output_kind),
            }
        )
        scoreable_mask.append(is_scoreable_agent(ag_raw))
    return steps, scoreable_mask


def normalize_v2_row(r: dict[str, Any], *, strip_terminate: bool = True) -> dict[str, Any]:
    """Convert one trajectories-v2 Parquet row into canonical C009 trajectory record."""
    msgs = r.get("messages") or []
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    raw_steps = [
        {"index": int(m.get("index", idx)), "agent": str(m.get("source") or "Agent"), "content": str(m.get("content") or "")}
        for idx, m in enumerate(msgs)
    ]
    steps, sc_mask = annotate_steps(raw_steps, strip_terminate=strip_terminate)

    q_parts = [str(r.get("question") or "").strip()]
    instr = str(r.get("instructions") or "").strip()
    if instr and instr not in q_parts[0]:
        q_parts.append(instr)
    start_url = str(r.get("start_url") or "").strip()
    if start_url:
        q_parts.append(f"Start URL: {start_url}")

    is_strict_pass = bool(r.get("is_strict_pass"))
    keep_fail = bool(r.get("keep_fail"))
    correct_v2 = bool(r.get("correct_v2"))
    outcome_y = 1 if (is_strict_pass or correct_v2) else 0

    src = str(r.get("source") or "")
    domain_group = "coding_math" if src in ("math", "dabench") else "web_hybrid"

    return {
        "id": str(r["trajectory_id"]),
        "task_id": str(r["task_id"]),
        "source": src,
        "domain_group": domain_group,
        "experiment": str(r.get("experiment") or ""),
        "prompt": "\n\n".join(p for p in q_parts if p),
        "question_raw": str(r.get("question") or ""),
        "steps": steps,
        "scoreable_mask": sc_mask,
        "outcome_y": int(outcome_y),
        "is_strict_pass": is_strict_pass,
        "keep_pass": bool(r.get("keep_pass")),
        "keep_fail": keep_fail,
        "drop_reason": str(r.get("drop_reason") or ""),
        "fail_agreed": bool(r.get("fail_agreed")),
        "disputed_fail": bool(r.get("disputed_fail")),
        "has_rollout_error": bool(r.get("has_rollout_error")),
        "judge_parse_ok": bool(r.get("judge_parse_ok")),
        "is_timeout": is_timeout_v2(r),
        "task_is_mixed_strict_v2": bool(r.get("task_is_mixed_strict_v2")),
        "task_is_mixed_v2": bool(r.get("task_is_mixed_v2")),
        "n_rounds": int(r.get("n_rounds") or 0),
        "n_steps": len(steps),
        "n_scoreable": int(sum(sc_mask)),
    }


def split_canonical_val_tasks(
    records: list[dict[str, Any]],
    *,
    val_fraction: float = 0.15,
    min_tasks_per_source: int = 4,
    seed: int = 20261218,
) -> tuple[set[str], list[dict[str, Any]]]:
    """Stratified task-level holdout from strict-mixed tasks, shared across all C009 curations."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["task_is_mixed_strict_v2"] and (r["is_strict_pass"] or r["keep_fail"]) and r["n_scoreable"] >= 2:
            by_task[r["task_id"]].append(r)

    valid_by_src: dict[str, list[str]] = defaultdict(list)
    for tid, grp in by_task.items():
        has_p = any(x["is_strict_pass"] for x in grp)
        has_f = any(x["keep_fail"] for x in grp)
        if has_p and has_f:
            valid_by_src[grp[0]["source"]].append(tid)

    rng = random.Random(int(seed))
    val_tids: set[str] = set()
    for src in sorted(valid_by_src):
        tids = sorted(valid_by_src[src])
        rng.shuffle(tids)
        k = max(min(len(tids) // 3, int(min_tasks_per_source)), int(round(len(tids) * float(val_fraction))))
        k = min(k, max(0, len(tids) - 1))
        val_tids.update(tids[:k])

    val_rows = sorted(
        [r for tid in val_tids for r in by_task[tid]],
        key=lambda x: x["id"],
    )
    return val_tids, val_rows


def _cap_timeouts_preserving_tasks(
    fails: list[dict[str, Any]],
    *,
    max_timeout_ratio: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Cap timeout fails to <= max_timeout_ratio of kept fails while maximizing task coverage."""
    if max_timeout_ratio >= 1.0 or not fails:
        return list(fails)
    nto = [r for r in fails if not r["is_timeout"]]
    to = [r for r in fails if r["is_timeout"]]
    if max_timeout_ratio <= 0.0:
        return nto
    max_to = int(len(nto) * max_timeout_ratio / max(1e-9, 1.0 - max_timeout_ratio))
    if len(to) <= max_to:
        return nto + to

    tasks_with_nto = {r["task_id"] for r in nto}
    to_unique_task: list[dict[str, Any]] = []
    to_extra: list[dict[str, Any]] = []
    by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in to:
        by_tid[r["task_id"]].append(r)

    for tid in sorted(by_tid):
        grp = sorted(by_tid[tid], key=lambda x: x["id"])
        rng.shuffle(grp)
        if tid not in tasks_with_nto:
            to_unique_task.append(grp[0])
            to_extra.extend(grp[1:])
        else:
            to_extra.extend(grp)

    # Stratify selection across sources inside priority tiers.
    def _strat_pick(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if k <= 0 or not pool:
            return []
        if k >= len(pool):
            return list(pool)
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            by_src[r["source"]].append(r)
        for s in sorted(by_src):
            by_src[s].sort(key=lambda x: x["id"])
            rng.shuffle(by_src[s])
        tot = len(pool)
        counts: dict[str, int] = {}
        rems: list[tuple[float, str]] = []
        for s in sorted(by_src):
            exact = k * len(by_src[s]) / tot
            base = min(len(by_src[s]), int(exact))
            counts[s] = base
            rems.append((exact - base, s))
        left = k - sum(counts.values())
        rems.sort(key=lambda x: (-x[0], x[1]))
        for _, s in rems:
            if left <= 0:
                break
            if counts[s] < len(by_src[s]):
                counts[s] += 1
                left -= 1
        out: list[dict[str, Any]] = []
        for s in sorted(by_src):
            out.extend(by_src[s][: counts[s]])
        return out

    if len(to_unique_task) >= max_to:
        kept_to = _strat_pick(to_unique_task, max_to)
    else:
        kept_to = list(to_unique_task) + _strat_pick(to_extra, max_to - len(to_unique_task))
    return nto + kept_to


def _keep_only_mixed_tasks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop any task that no longer has both >= 1 pass and >= 1 fail after filtering."""
    by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_t[r["task_id"]].append(r)
    out: list[dict[str, Any]] = []
    for tid in sorted(by_t):
        grp = by_t[tid]
        if any(x["outcome_y"] == 1 for x in grp) and any(x["outcome_y"] == 0 for x in grp):
            out.extend(grp)
    out.sort(key=lambda x: x["id"])
    return out


def build_curation_strict_mixed(
    records: list[dict[str, Any]],
    val_tids: set[str],
    cfg: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    """Build strict-mixed curation (cur1_strict_mixed or cur2_web_aligned_mixed)."""
    rng = random.Random(int(seed))
    inc_src = set(cfg["include_sources"])
    min_sc = int(cfg.get("min_scoreable_steps", 2))
    max_to_ratio = float(cfg.get("max_timeout_fail_ratio", 1.0))

    passes: list[dict[str, Any]] = []
    fails: list[dict[str, Any]] = []
    for r in records:
        if r["task_id"] in val_tids:
            continue
        if not r["task_is_mixed_strict_v2"]:
            continue
        if r["source"] not in inc_src:
            continue
        if r["n_scoreable"] < min_sc:
            continue
        if r["is_strict_pass"]:
            passes.append(r)
        elif r["keep_fail"]:
            fails.append(r)

    # First ensure we only consider fails whose task actually has a surviving pass.
    pass_tids = {r["task_id"] for r in passes}
    fails = [r for r in fails if r["task_id"] in pass_tids]
    fails = _cap_timeouts_preserving_tasks(fails, max_timeout_ratio=max_to_ratio, rng=rng)
    return _keep_only_mixed_tasks(passes + fails)


def build_curation_length_matched_mixed(
    records: list[dict[str, Any]],
    val_tids: set[str],
    cfg: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    """Build anti-shortcut strict-mixed curation keeping length-ratio-matched pass/fail siblings (cur3)."""
    rng = random.Random(int(seed))
    inc_src = set(cfg["include_sources"])
    min_sc = int(cfg.get("min_scoreable_steps", 2))
    r_min = float(cfg.get("length_ratio_min", 0.5))
    r_max = float(cfg.get("length_ratio_max", 2.0))
    max_to_ratio = float(cfg.get("max_timeout_fail_ratio", 0.15))

    by_t: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = defaultdict(lambda: ([], []))
    for r in records:
        if r["task_id"] in val_tids or not r["task_is_mixed_strict_v2"]:
            continue
        if r["source"] not in inc_src or r["n_scoreable"] < min_sc:
            continue
        if r["is_strict_pass"]:
            by_t[r["task_id"]][0].append(r)
        elif r["keep_fail"]:
            by_t[r["task_id"]][1].append(r)

    kept_passes: list[dict[str, Any]] = []
    kept_fails: list[dict[str, Any]] = []
    for tid in sorted(by_t):
        ps, fs = by_t[tid]
        if not ps or not fs:
            continue
        good_p_ids: set[str] = set()
        good_f_ids: set[str] = set()
        for p in ps:
            lp = max(1, p["n_scoreable"])
            for f in fs:
                ratio = f["n_scoreable"] / float(lp)
                if r_min <= ratio <= r_max:
                    good_p_ids.add(p["id"])
                    good_f_ids.add(f["id"])
        for p in ps:
            if p["id"] in good_p_ids:
                kept_passes.append(p)
        for f in fs:
            if f["id"] in good_f_ids:
                kept_fails.append(f)

    kept_fails = _cap_timeouts_preserving_tasks(kept_fails, max_timeout_ratio=max_to_ratio, rng=rng)
    # Re-filter passes to those still length-matched to at least one surviving fail.
    surv_by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in kept_fails:
        surv_by_t[f["task_id"]].append(f)
    final_passes: list[dict[str, Any]] = []
    for p in kept_passes:
        fs_t = surv_by_t.get(p["task_id"]) or []
        lp = max(1, p["n_scoreable"])
        if any(r_min <= (f["n_scoreable"] / float(lp)) <= r_max for f in fs_t):
            final_passes.append(p)
    return _keep_only_mixed_tasks(final_passes + kept_fails)


def build_curation_expanded_web_balanced(
    records: list[dict[str, Any]],
    val_tids: set[str],
    cfg: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    """Build high-quantity web/code curation: strict mixed + source/length-bin-matched clean unpaired (cur4)."""
    rng = random.Random(int(seed))
    inc_src = set(cfg["include_sources"])
    unp_fail_src = set(cfg.get("unpaired_fail_sources", inc_src))
    min_sc = int(cfg.get("min_scoreable_steps", 4))
    max_to_ratio = float(cfg.get("max_timeout_fail_ratio", 0.35))
    bins = [int(b) for b in cfg.get("length_bins", [0, 8, 16, 28, 40, 10000])]

    # 1. Start from strict-mixed web/code core (with timeout cap).
    core = build_curation_strict_mixed(
        records,
        val_tids,
        {
            "include_sources": list(inc_src),
            "min_scoreable_steps": min_sc,
            "max_timeout_fail_ratio": max_to_ratio,
        },
        seed=seed,
    )
    core_tids = {r["task_id"] for r in core}

    # 2. Gather clean unpaired web_hybrid fails (dual-judge agreed, zero rollout/parse/disputed issues).
    unp_fails_all: list[dict[str, Any]] = []
    unp_passes_all: list[dict[str, Any]] = []
    for r in records:
        if r["task_id"] in val_tids or r["task_id"] in core_tids:
            continue
        if r["n_scoreable"] < min_sc:
            continue
        if r["has_rollout_error"] or not r["judge_parse_ok"] or r["disputed_fail"]:
            continue
        if r["source"] in unp_fail_src and r["drop_reason"] == "no_passing_sibling" and r["fail_agreed"] and r["outcome_y"] == 0:
            unp_fails_all.append(r)
        elif r["source"] in unp_fail_src and r["is_strict_pass"] and r["outcome_y"] == 1:
            unp_passes_all.append(r)

    # Cap unpaired timeouts to <= max_to_ratio (so overall timeout share stays <= max_to_ratio).
    unp_fails = _cap_timeouts_preserving_tasks(unp_fails_all, max_timeout_ratio=max_to_ratio, rng=rng)

    def _bin_idx(n_sc: int) -> int:
        return max(0, min(len(bins) - 2, bisect.bisect_right(bins, n_sc) - 1))

    # 3. Match unpaired fails 1-to-1 with unpaired passes in the SAME source and SAME (or adjacent) length bin
    #    so expanding scale never introduces a length or domain shortcut.
    pass_pool: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for p in unp_passes_all:
        pass_pool[(p["source"], _bin_idx(p["n_scoreable"]))].append(p)
    for key in sorted(pass_pool):
        pass_pool[key].sort(key=lambda x: x["id"])
        rng.shuffle(pass_pool[key])

    unp_fails_sorted = sorted(unp_fails, key=lambda x: (1 if x["is_timeout"] else 0, x["id"]))
    rng_shuf = random.Random(int(seed) + 17)
    nto_u = [x for x in unp_fails_sorted if not x["is_timeout"]]
    to_u = [x for x in unp_fails_sorted if x["is_timeout"]]
    rng_shuf.shuffle(nto_u)
    rng_shuf.shuffle(to_u)

    # Process non-timeout fails first, then timeout fails up to overall timeout budget.
    matched_fails: list[dict[str, Any]] = []
    matched_passes: list[dict[str, Any]] = []
    n_core_nto = sum(1 for r in core if r["outcome_y"] == 0 and not r["is_timeout"])
    n_core_to = sum(1 for r in core if r["outcome_y"] == 0 and r["is_timeout"])

    def _pop_matched_pass(src: str, b: int) -> dict[str, Any] | None:
        # Try exact bin first, then +/-1 adjacent bin within the SAME source.
        for delta in (0, -1, 1):
            nb = b + delta
            if 0 <= nb <= len(bins) - 2 and pass_pool[(src, nb)]:
                return pass_pool[(src, nb)].pop()
        return None

    for f in nto_u:
        p = _pop_matched_pass(f["source"], _bin_idx(f["n_scoreable"]))
        if p is not None:
            matched_fails.append(f)
            matched_passes.append(p)

    tot_nto = n_core_nto + len(matched_fails)
    max_total_to = int(tot_nto * max_to_ratio / max(1e-9, 1.0 - max_to_ratio))
    rem_to_budget = max(0, max_total_to - n_core_to)

    added_to = 0
    for f in to_u:
        if added_to >= rem_to_budget:
            break
        p = _pop_matched_pass(f["source"], _bin_idx(f["n_scoreable"]))
        if p is not None:
            matched_fails.append(f)
            matched_passes.append(p)
            added_to += 1

    combined = core + matched_fails + matched_passes
    combined.sort(key=lambda x: x["id"])
    return combined


def parse_mp_console_log(content: str) -> list[dict[str, Any]]:
    """Parse MAST/AutoGen console_log.txt into turns matching MP-Bench step indices."""
    marker = "SCENARIO.PY STARTING !#!#"
    pos = content.find(marker)
    if pos != -1:
        content = content[pos + len(marker) :]
    turns: list[dict[str, Any]] = []
    cur_agent: str | None = None
    cur_lines: list[str] = []
    for line in content.splitlines():
        m = _AGENT_DELIMITER.match(line.strip())
        if m:
            if cur_agent is not None:
                turns.append({"index": len(turns), "agent": cur_agent, "content": "\n".join(cur_lines).strip()})
            cur_agent = m.group(1).strip()
            cur_lines = []
        elif cur_agent is not None:
            cur_lines.append(line)
    if cur_agent is not None:
        turns.append({"index": len(turns), "agent": cur_agent, "content": "\n".join(cur_lines).strip()})
    return turns


def load_who_and_when_hc(attr_dir: Path, *, strip_terminate: bool = True) -> list[dict[str, Any]]:
    ww_dir = attr_dir / "who_and_when" / "Who&When" / "Hand-Crafted"
    records: list[dict[str, Any]] = []
    for fp in sorted(ww_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
        d = json.loads(fp.read_text(encoding="utf-8"))
        hist = d.get("history") or []
        ms = int(d["mistake_step"])
        raw_steps = [
            {"index": idx, "agent": str(m.get("role") or m.get("name") or "Agent"), "content": str(m.get("content") or "")}
            for idx, m in enumerate(hist)
        ]
        steps, sc_mask = annotate_steps(raw_steps, strip_terminate=strip_terminate)
        if not (0 <= ms < len(steps)) or not sc_mask[ms]:
            raise ValueError(f"Who&When {fp.name}: invalid mistake_step={ms}")
        records.append(
            {
                "id": f"ww_hc_{fp.stem}",
                "task_id": str(d.get("question_ID") or fp.stem),
                "source": "who_and_when_hc",
                "prompt": str(d.get("question") or ""),
                "question_raw": str(d.get("question") or ""),
                "steps": steps,
                "scoreable_mask": sc_mask,
                "outcome_y": 0,
                "target_steps": [ms],
                "mistake_agent": str(d.get("mistake_agent") or ""),
                "n_steps": len(steps),
                "n_scoreable": int(sum(sc_mask)),
            }
        )
    return records


def load_traceelephant_subset(
    attr_dir: Path, subdir: str, split_name: str, *, strip_terminate: bool = True
) -> tuple[list[dict[str, Any]], list[str]]:
    sdir = attr_dir / "traceelephant" / "extracted" / "data" / subdir
    records: list[dict[str, Any]] = []
    skipped: list[str] = []
    for rdir in sorted([p for p in sdir.iterdir() if p.is_dir()]):
        meta = json.loads((rdir / "trace_metadata.json").read_text(encoding="utf-8"))
        raw_json = json.loads((rdir / "step_records.json").read_text(encoding="utf-8"))
        m = re.search(r"\d+", str(meta.get("mistake_step") or ""))
        if not m:
            skipped.append(f"{rdir.name} (mistake_step={meta.get('mistake_step')!r})")
            continue
        ms_1based = int(m.group(0))
        sids = [int(st["step_id"]) for st in raw_json]
        if ms_1based not in sids:
            raise ValueError(f"TraceElephant {rdir.name}: step_id {ms_1based} missing")
        target_0based = sids.index(ms_1based)

        raw_steps: list[dict[str, Any]] = []
        for st in raw_json:
            ag = str(st.get("agent_name") or "Agent")
            out = st.get("output") or {}
            msg = (out.get("choices") or [{}])[0].get("message") or {}
            parts: list[str] = []
            if msg.get("content"):
                parts.append(str(msg["content"]))
            if msg.get("tool_calls"):
                parts.append("ToolCalls: " + json.dumps(msg["tool_calls"], ensure_ascii=False))
            if st.get("tool_logs"):
                parts.append("ToolLogs: " + json.dumps(st["tool_logs"], ensure_ascii=False))
            raw_steps.append({"index": int(st["step_id"]), "agent": ag, "content": "\n".join(parts).strip()})

        steps, sc_mask = annotate_steps(raw_steps, strip_terminate=strip_terminate)
        if not sc_mask[target_0based]:
            raise ValueError(f"TraceElephant {rdir.name}: target {target_0based} is non-scoreable")

        records.append(
            {
                "id": f"{split_name}_{rdir.name}",
                "task_id": str(meta.get("task_id") or rdir.name),
                "source": split_name,
                "prompt": str(meta.get("task_instruction") or ""),
                "question_raw": str(meta.get("task_instruction") or ""),
                "steps": steps,
                "scoreable_mask": sc_mask,
                "outcome_y": 0,
                "target_steps": [target_0based],
                "mistake_agent": str(meta.get("mistake_agent") or ""),
                "n_steps": len(steps),
                "n_scoreable": int(sum(sc_mask)),
            }
        )
    return records, skipped


def load_mp_bench_m1_gaia(attr_dir: Path, *, strip_terminate: bool = True) -> tuple[list[dict[str, Any]], dict[str, int]]:
    mp_root = attr_dir / "mp_bench"
    idx_data = json.loads((mp_root / "sources" / "index.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    skipped_zero = 0
    n_maj2 = 0

    for src_hash in sorted(idx_data.keys()):
        entry = idx_data[src_hash]
        log_source = str(entry.get("log_source") or "")
        if "MagenticOne" not in log_source or "MAST" not in log_source:
            continue
        src_dir = mp_root / "sources" / src_hash
        turns_raw = parse_mp_console_log((src_dir / "console_log.txt").read_text(encoding="utf-8", errors="replace"))
        prompt_path = src_dir / "prompt.txt"
        prompt_text = prompt_path.read_text(encoding="utf-8", errors="replace").strip() if prompt_path.exists() else ""
        if not prompt_text and turns_raw:
            prompt_text = turns_raw[0]["content"]

        steps, sc_mask = annotate_steps(turns_raw, strip_terminate=strip_terminate)
        step_votes: Counter[int] = Counter()
        per_ann_steps: list[list[int]] = []
        for ref in entry.get("refs") or []:
            af = mp_root / "adobe_multi-agent-eval-bench" / ref
            if not af.exists():
                continue
            ann_obj = json.loads(af.read_text(encoding="utf-8"))
            seen_this_ann: set[int] = set()
            for a in ann_obj.get("annotation") or []:
                if str(a.get("fail_annotation", "1")) == "1" and str(a.get("step", "")).isdigit():
                    s_idx = int(a["step"])
                    if not (0 <= s_idx < len(steps)) or not sc_mask[s_idx]:
                        raise ValueError(f"MP-Bench {src_hash} ({ref}): invalid step {s_idx}")
                    seen_this_ann.add(s_idx)
            for s_idx in seen_this_ann:
                step_votes[s_idx] += 1
            per_ann_steps.append(sorted(seen_this_ann))

        union_steps = sorted(s for s, cnt in step_votes.items() if cnt >= 1)
        maj2_steps = sorted(s for s, cnt in step_votes.items() if cnt >= 2)
        if not union_steps:
            skipped_zero += 1
            continue
        if maj2_steps:
            n_maj2 += 1

        m_uuid = _UUID_RE.search(log_source)
        gaia_uuid = m_uuid.group(1) if m_uuid else src_hash
        file_stem = Path((entry.get("refs") or [f"{src_hash}.json"])[0]).stem
        records.append(
            {
                "id": f"mp_m1_{file_stem}_{src_hash[:8]}",
                "task_id": gaia_uuid,
                "mp_bench_file_id": file_stem,
                "source": "mp_bench_m1_gaia",
                "prompt": prompt_text,
                "question_raw": prompt_text,
                "steps": steps,
                "scoreable_mask": sc_mask,
                "outcome_y": 0,
                "target_steps": maj2_steps,
                "target_steps_maj2": maj2_steps,
                "target_steps_union": union_steps,
                "per_annotator_steps": per_ann_steps,
                "n_steps": len(steps),
                "n_scoreable": int(sum(sc_mask)),
            }
        )
    return records, {"skipped_zero_annotations": skipped_zero, "n_union": len(records), "n_maj2": n_maj2}


def assert_zero_leakage(corpus_records: list[dict[str, Any]], eval_splits: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """Assert 0 GAIA/AB rows in corpus and 0 task-ID / normalized-question overlap with any eval split."""
    bad_src = [r["id"] for r in corpus_records if r["source"] in ("gaia", "assistantbench", "assistant_bench")]
    if bad_src:
        raise AssertionError(f"Leakage error: {len(bad_src)} GAIA/AB rows found in trajectories-v2 corpus")

    train_uuids: set[str] = set()
    train_qs: set[str] = set()
    for r in corpus_records:
        tid = str(r["task_id"])
        train_uuids.add(tid)
        train_uuids.add(tid.split("/")[-1])
        m = _UUID_RE.search(tid)
        if m:
            train_uuids.add(m.group(1).lower())
        q = norm_question(r.get("question_raw") or r.get("prompt") or "")
        if q:
            train_qs.add(q)

    overlaps: dict[str, int] = {}
    for sname, rows in eval_splits.items():
        ov = 0
        for r in rows:
            tid = str(r["task_id"])
            q = norm_question(r.get("question_raw") or r.get("prompt") or "")
            if (tid in train_uuids) or (tid.lower() in train_uuids) or bool(q and q in train_qs):
                ov += 1
        overlaps[sname] = ov
        if ov > 0:
            raise AssertionError(f"Leakage detected: {ov} overlapping tasks with {sname}")
    return overlaps


def summarize_cohort(rows: list[dict[str, Any]], *, is_eval: bool = False) -> dict[str, Any]:
    """Compute quality, shortcut, agent-mix, and action-vs-tool-output stats for a cohort."""
    n = len(rows)
    if n == 0:
        return {"n_traces": 0}
    passes = [r for r in rows if int(r["outcome_y"]) == 1]
    fails = [r for r in rows if int(r["outcome_y"]) == 0]
    p_lens = [r["n_scoreable"] for r in passes]
    f_lens = [r["n_scoreable"] for r in fails]

    # Mixed task & sibling pair stats
    by_t: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = defaultdict(lambda: ([], []))
    for r in rows:
        if int(r["outcome_y"]) == 1:
            by_t[r["task_id"]][0].append(r)
        else:
            by_t[r["task_id"]][1].append(r)
    mixed_tids = [t for t, (ps, fs) in by_t.items() if ps and fs]
    pair_gt: list[int] = []
    pair_ratios: list[float] = []
    for t in mixed_tids:
        for p in by_t[t][0]:
            for f in by_t[t][1]:
                pair_gt.append(1 if f["n_scoreable"] > p["n_scoreable"] else 0)
                pair_ratios.append(f["n_scoreable"] / max(1.0, float(p["n_scoreable"])))

    # Length-only AUROC predicting failure (y=0) from step count alone (0.50 = zero length shortcut!)
    len_auroc = compute_auroc_from_scores(
        [1 if int(r["outcome_y"]) == 0 else 0 for r in rows],
        [float(r["n_scoreable"]) for r in rows],
    )

    # Agent distribution & action vs tool-output character stats across scoreable steps
    ag_counts: Counter[str] = Counter()
    tool_out_steps = 0
    total_sc_steps = 0
    ws_steps = 0
    ws_tool_out = 0
    ws_act_chars: list[int] = []
    ws_tot_chars: list[int] = []
    for r in rows:
        for st, sc in zip(r["steps"], r["scoreable_mask"]):
            if not sc:
                continue
            total_sc_steps += 1
            ag = st["canonical_agent"]
            ag_group = "Orchestrator" if ag.startswith("Orchestrator") else ag
            ag_counts[ag_group] += 1
            if st["has_tool_output"]:
                tool_out_steps += 1
            if ag_group == "WebSurfer":
                ws_steps += 1
                if st["has_tool_output"]:
                    ws_tool_out += 1
                ws_act_chars.append(int(st["action_char_end"]))
                ws_tot_chars.append(len(st["content"]))

    src_counts = Counter(r["source"] for r in rows)
    n_web_hybrid = sum(1 for r in rows if r.get("domain_group") == "web_hybrid")
    n_fail_to = sum(1 for r in fails if bool(r.get("is_timeout")))

    out: dict[str, Any] = {
        "n_traces": n,
        "n_pass": len(passes),
        "n_fail": len(fails),
        "n_tasks": len(by_t),
        "n_mixed_tasks": len(mixed_tids),
        "n_mixed_pairs": len(pair_gt),
        "fail_timeout_share": round(n_fail_to / max(1, len(fails)), 4) if not is_eval else None,
        "med_steps_pass": round(float(np.median(p_lens)), 1) if p_lens else None,
        "med_steps_fail": round(float(np.median(f_lens)), 1) if f_lens else None,
        "p90_steps_fail": round(float(np.percentile(f_lens, 90)), 1) if f_lens else None,
        "length_only_fail_auroc": round(len_auroc, 4) if not is_eval else None,
        "pair_p_fail_longer": round(float(np.mean(pair_gt)), 4) if pair_gt else None,
        "pair_med_len_ratio": round(float(np.median(pair_ratios)), 3) if pair_ratios else None,
        "web_hybrid_share": round(n_web_hybrid / max(1, n), 4) if not is_eval else 1.0,
        "by_source": dict(sorted(src_counts.items())),
        "agent_step_share": {k: round(v / max(1, total_sc_steps), 4) for k, v in ag_counts.most_common()},
        "tool_output_step_share": round(tool_out_steps / max(1, total_sc_steps), 4),
        "websurfer_tool_output_share": round(ws_tool_out / max(1, ws_steps), 4) if ws_steps else 0.0,
        "websurfer_med_action_chars": round(float(np.median(ws_act_chars)), 1) if ws_act_chars else 0.0,
        "websurfer_med_total_chars": round(float(np.median(ws_tot_chars)), 1) if ws_tot_chars else 0.0,
    }
    if is_eval:
        mist_ag: Counter[str] = Counter()
        rel_pos: list[float] = []
        for r in rows:
            tsteps = r.get("target_steps") or r.get("target_steps_maj2") or []
            sc_idx = [i for i, m in enumerate(r["scoreable_mask"]) if m]
            sc_pos = {orig: j for j, orig in enumerate(sc_idx)}
            for ts in tsteps:
                if 0 <= ts < len(r["steps"]):
                    ag = r["steps"][ts]["canonical_agent"]
                    mist_ag["Orchestrator" if ag.startswith("Orchestrator") else ag] += 1
                if ts in sc_pos and len(sc_idx) > 1:
                    rel_pos.append(sc_pos[ts] / float(len(sc_idx) - 1))
        tot_m = sum(mist_ag.values())
        out["mistake_agent_share"] = {k: round(v / max(1, tot_m), 4) for k, v in mist_ag.most_common()}
        out["mistake_med_rel_pos"] = round(float(np.median(rel_pos)), 3) if rel_pos else None
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def render_audit_report(
    curation_stats: dict[str, dict[str, Any]],
    val_stats: dict[str, Any],
    eval_stats: dict[str, dict[str, Any]],
    overlaps: dict[str, int],
    *,
    smoke: bool,
) -> str:
    """Build markdown quality + benchmark-alignment report comparing curations vs OOD eval splits."""
    lines = [
        "# C009 `audit_and_curate_v2` — Quality & Benchmark-Alignment Audit",
        "",
        f"- **Smoke:** `{smoke}`",
        f"- **Eval Leakage Overlaps (train/val vs OOD benchmarks):** `{overlaps}` (all verified `0`).",
        "",
        "## 1. Curations & Val Split vs. OOD Benchmarks (Scale, Length Shortcut & Timeout Alignment)",
        "",
        "| Cohort | Traces (Pass/Fail) | Tasks (Mixed) | Pairs | Timeout Fail % | Med Steps (P / F) | Len-Only AUROC | Pair P(F>P) / Med F/P | Web-Hybrid % |",
        "| --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |",
    ]

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "—"
        return f"{100.0 * float(v):.1f}%" if pct else str(v)

    for name, st in [("val_mixed", val_stats)] + list(curation_stats.items()):
        pf_str = f"{st['n_traces']} ({st['n_pass']}/{st['n_fail']})"
        tm_str = f"{st['n_tasks']} ({st['n_mixed_tasks']})"
        med_str = f"{st['med_steps_pass']} / {st['med_steps_fail']}"
        pair_str = f"{_fmt(st['pair_p_fail_longer'], True)} / {_fmt(st['pair_med_len_ratio'])}"
        lines.append(
            f"| `{name}` | {pf_str} | {tm_str} | {st['n_mixed_pairs']} | {_fmt(st['fail_timeout_share'], True)} | "
            f"{med_str} | {_fmt(st['length_only_fail_auroc'])} | {pair_str} | {_fmt(st['web_hybrid_share'], True)} |"
        )
    for name, st in eval_stats.items():
        lines.append(
            f"| `{name}` *(OOD)* | {st['n_traces']} (0/{st['n_fail']}) | {st['n_tasks']} (—) | — | — | "
            f"— / {st['med_steps_fail']} | — | — | 100.0% |"
        )

    lines += [
        "",
        "## 2. Agent-Role Mix & Action vs. Tool-Output Token Structure (Why Step Pooling Matters)",
        "",
        "| Cohort | Orch % | WebSurfer % | Coder/Asst % | FileSurfer % | Terminal % | ToolOut Steps % | WS ToolOut % | WS Med Action / Total Chars | Mistake-Agent Top-2 (OOD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
    ]
    all_rows = [("val_mixed", val_stats)] + list(curation_stats.items()) + list(eval_stats.items())
    for name, st in all_rows:
        ag = st.get("agent_step_share") or {}
        orch = ag.get("Orchestrator", 0.0)
        ws = ag.get("WebSurfer", 0.0)
        ca = ag.get("Coder", 0.0) + ag.get("Assistant", 0.0)
        fs = ag.get("FileSurfer", 0.0)
        ct = ag.get("ComputerTerminal", 0.0)
        ma = st.get("mistake_agent_share")
        ma_str = ", ".join(f"{k} {100*v:.0f}%" for k, v in list(ma.items())[:2]) if ma else "—"
        lines.append(
            f"| `{name}` | {100*orch:.1f}% | {100*ws:.1f}% | {100*ca:.1f}% | {100*fs:.1f}% | {100*ct:.1f}% | "
            f"{100*st['tool_output_step_share']:.1f}% | {100*st['websurfer_tool_output_share']:.1f}% | "
            f"{st['websurfer_med_action_chars']:.0f} / {st['websurfer_med_total_chars']:.0f} | {ma_str} |"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--raw-parquet", type=Path, required=True)
    ap.add_argument("--attr-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    by_ds = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    v2_cfg = by_ds["agentic_trajectories_v2_curations_v1"]
    seed = int(v2_cfg.get("seed", 20261218))
    strip_term = bool(v2_cfg.get("alignment", {}).get("strip_termination_phrases", True))

    raw_rows = pq.read_table(args.raw_parquet).to_pylist()
    if args.smoke:
        # Take a deterministic stratified slice across all 7 sources covering mixed + unpaired rows.
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in raw_rows:
            by_src[str(r.get("source") or "")].append(r)
        smoke_raw: list[dict[str, Any]] = []
        for s in sorted(by_src):
            mix = [x for x in by_src[s] if x.get("task_is_mixed_strict_v2")]
            unp = [x for x in by_src[s] if not x.get("task_is_mixed_strict_v2")]
            smoke_raw.extend(mix[:60] + unp[:30])
        raw_rows = smoke_raw

    records = [normalize_v2_row(r, strip_terminate=strip_term) for r in tqdm(raw_rows, desc="Normalize trajectories-v2")]

    ww_hc = load_who_and_when_hc(args.attr_dir, strip_terminate=strip_term)
    te_gaia, te_gaia_skip = load_traceelephant_subset(
        args.attr_dir, "magentic-runs-gaia", "traceelephant_m1_gaia", strip_terminate=strip_term
    )
    te_ab, te_ab_skip = load_traceelephant_subset(
        args.attr_dir, "magentic-runs-assistant-bench", "traceelephant_m1_ab", strip_terminate=strip_term
    )
    mp_m1, mp_stats = load_mp_bench_m1_gaia(args.attr_dir, strip_terminate=strip_term)
    eval_splits = {
        "who_and_when_hc": ww_hc,
        "traceelephant_m1_gaia": te_gaia,
        "traceelephant_m1_ab": te_ab,
        "mp_bench_m1_gaia": mp_m1,
    }
    overlaps = assert_zero_leakage(records, eval_splits)

    val_cfg = v2_cfg["validation"]
    val_tids, val_rows = split_canonical_val_tasks(
        records,
        val_fraction=float(val_cfg.get("val_fraction", 0.15)),
        min_tasks_per_source=1 if args.smoke else int(val_cfg.get("min_tasks_per_source", 4)),
        seed=seed,
    )

    cur_cfgs = v2_cfg["curations"]
    curations: dict[str, list[dict[str, Any]]] = {}
    for cname, ccfg in cur_cfgs.items():
        mode = str(ccfg["mode"])
        if mode == "strict_mixed":
            curations[cname] = build_curation_strict_mixed(records, val_tids, ccfg, seed=seed)
        elif mode == "length_matched_mixed":
            curations[cname] = build_curation_length_matched_mixed(records, val_tids, ccfg, seed=seed)
        elif mode == "expanded_web_balanced":
            curations[cname] = build_curation_expanded_web_balanced(records, val_tids, ccfg, seed=seed)
        else:
            raise ValueError(f"Unknown curation mode: {mode}")
        # Strict invariant: zero task overlap with canonical validation split.
        overlap_val = {r["task_id"] for r in curations[cname]} & val_tids
        if overlap_val:
            raise AssertionError(f"Curation {cname} leaked {len(overlap_val)} val tasks!")

    if args.smoke:
        eval_splits = {k: v[:8] for k, v in eval_splits.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.out / "val_mixed.jsonl", val_rows)
    for cname, rows in curations.items():
        _write_jsonl(args.out / "curations" / f"{cname}.jsonl", rows)
    for sname, rows in eval_splits.items():
        _write_jsonl(args.out / "eval" / f"{sname}.jsonl", rows)

    val_stats = summarize_cohort(val_rows, is_eval=False)
    cur_stats = {cname: summarize_cohort(rows, is_eval=False) for cname, rows in curations.items()}
    eval_stats = {sname: summarize_cohort(rows, is_eval=True) for sname, rows in eval_splits.items()}
    eval_stats["mp_bench_m1_gaia"]["n_maj2"] = sum(len(r["target_steps_maj2"]) > 0 for r in eval_splits["mp_bench_m1_gaia"])
    eval_stats["mp_bench_m1_gaia"]["n_union"] = sum(len(r["target_steps_union"]) > 0 for r in eval_splits["mp_bench_m1_gaia"])
    eval_stats["mp_bench_m1_gaia"]["skipped_zero_annotations"] = mp_stats["skipped_zero_annotations"]
    eval_stats["traceelephant_m1_gaia"]["skipped"] = te_gaia_skip
    eval_stats["traceelephant_m1_ab"]["skipped"] = te_ab_skip

    manifest = {
        "smoke": bool(args.smoke),
        "seed": seed,
        "n_raw_rows_loaded": len(records),
        "leakage_overlaps": overlaps,
        "val_mixed": val_stats,
        "curations": cur_stats,
        "eval": eval_stats,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    report = render_audit_report(cur_stats, val_stats, eval_stats, overlaps, smoke=bool(args.smoke))
    (args.out / "audit_report.md").write_text(report, encoding="utf-8")
    (args.out / "summary.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
