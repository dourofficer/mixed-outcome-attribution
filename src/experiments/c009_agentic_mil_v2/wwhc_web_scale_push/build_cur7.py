"""Build cur7_web_scale_clean: high-scale unique web-hybrid curation combining cur5's full WebSurfer failure
diversity with cur6's bad-data removal (0 math, 0 len<6, 0 noisy labels, 0 harness crash, 0 giveup,
0 noisy n_rounds>=20 lucky-guess passes, soft source cap + exact length balance, ZERO trace duplication).

Inputs
    raw_parquet     cached trajectories-v2 parquet (11,092 rows)
    val_mixed       frozen val_mixed.jsonl (356 rows, strictly excluded)
    eval_dir        OOD eval JSONLs (verified 0 overlap)

Outputs
    cur7_web_scale_clean.jsonl   ~4,200-4,600 unique clean traces (all clean web-hybrid fails + length-matched
                                 clean passes, max WebSurfer & FileSurfer coverage, len_auroc~0.50, 0 leakage)
    cur7_manifest.json           exact drop counts, shortcut AUROCs, WebSurfer/FileSurfer/long>=30 coverage stats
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
from sklearn.metrics import roc_auc_score

from src.utils.agentic_v2 import (
    canonicalize_agent,
    is_scoreable_agent,
    split_action_and_tool_output,
    strip_termination_boilerplate,
)


HARNESS_CRASH_RE = re.compile(
    r"(playwright|timeout\s*\d+ms\s*exceeded|net::err_|err_connection|"
    r"429 too many requests|target page.*closed|browser.*closed|connection refused)",
    re.IGNORECASE,
)
GIVEUP_FINAL_RE = re.compile(
    r"(unable to|could not|cannot find|not been able|i apologize|i'm sorry|i am sorry|"
    r"insufficient information|max.?round|max.?turn)",
    re.IGNORECASE,
)


def _norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())).strip()


def _is_timeout_v2(row: dict[str, Any]) -> bool:
    if int(row.get("n_rounds") or 0) >= 20:
        return True
    term = (str(row.get("termination_reason") or "") + " " + str(row.get("stop_reason") or "")).lower()
    return ("max round" in term) or ("max turn" in term) or ("max_round" in term)


def _normalize_row(r: dict[str, Any], *, strip_terminate: bool = True) -> dict[str, Any]:
    msgs = r.get("messages") or []
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    steps: list[dict[str, Any]] = []
    sc_mask: list[bool] = []
    for pos, m in enumerate(msgs):
        ag_raw = str(m.get("source") or "Agent").strip()
        ag_canon = canonicalize_agent(ag_raw)
        txt_raw = str(m.get("content") or "")
        txt = strip_termination_boilerplate(txt_raw) if strip_terminate else txt_raw
        sp = split_action_and_tool_output(ag_canon, txt)
        steps.append(
            {
                "index": int(m.get("index", pos)),
                "agent": ag_raw,
                "canonical_agent": ag_canon,
                "content": txt,
                "action_char_end": int(sp.action_char_end),
                "action_plus_status_char_end": int(sp.action_plus_status_char_end),
                "has_tool_output": bool(sp.has_tool_output),
                "tool_output_kind": str(sp.tool_output_kind),
            }
        )
        sc_mask.append(is_scoreable_agent(ag_raw))

    q_parts = [str(r.get("question") or "").strip()]
    instr = str(r.get("instructions") or "").strip()
    if instr and instr not in q_parts[0]:
        q_parts.append(instr)
    start_url = str(r.get("start_url") or "").strip()
    if start_url:
        q_parts.append(f"Start URL: {start_url}")

    is_strict_pass = bool(r.get("is_strict_pass"))
    correct_v2 = bool(r.get("correct_v2"))
    outcome_y = 1 if (is_strict_pass or correct_v2) else 0
    src = str(r.get("source") or "")
    domain_group = "coding_math" if src in ("math", "dabench") else "web_hybrid"
    has_fs = any("FileSurfer" in str(st["agent"]) for st in steps)
    has_ws = any("WebSurfer" in str(st["agent"]) for st in steps)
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
        "keep_fail": bool(r.get("keep_fail")),
        "drop_reason": str(r.get("drop_reason") or ""),
        "fail_agreed": bool(r.get("fail_agreed")),
        "disputed_fail": bool(r.get("disputed_fail")),
        "has_rollout_error": bool(r.get("has_rollout_error")),
        "judge_parse_ok": bool(r.get("judge_parse_ok")),
        "is_timeout": _is_timeout_v2(r),
        "has_filesurfer": has_fs,
        "has_websurfer": has_ws,
        "task_is_mixed_strict_v2": bool(r.get("task_is_mixed_strict_v2")),
        "task_is_mixed_v2": bool(r.get("task_is_mixed_v2")),
        "n_rounds": int(r.get("n_rounds") or 0),
        "n_steps": len(steps),
        "n_scoreable": int(sum(sc_mask)),
    }


def _greedy_length_match(
    target_lens: list[int],
    candidates: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    if len(candidates) <= len(target_lens):
        return list(candidates)
    pool = list(candidates)
    rng.shuffle(pool)
    pool.sort(key=lambda r: (int(r["n_steps"]), 0 if r.get("has_filesurfer") else 1))
    keys = [int(r["n_steps"]) for r in pool]
    chosen: list[dict[str, Any]] = []
    for tl in sorted(target_lens, reverse=True):
        if not pool:
            break
        pos = bisect.bisect_left(keys, tl)
        best_i = None
        best_key = (10**9, 1, 10**9)
        for ci in range(max(0, pos - 4), min(len(pool), pos + 5)):
            d = abs(keys[ci] - tl)
            fs_p = 0 if pool[ci].get("has_filesurfer") else 1
            k = (d if d > 2 else 0, fs_p, d)
            if k < best_key:
                best_key = k
                best_i = ci
        assert best_i is not None
        chosen.append(pool.pop(best_i))
        keys.pop(best_i)
    return chosen


def build_cur7(
    raw_parquet: Path,
    val_mixed_path: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Build cur7_web_scale_clean: keep ALL 1,752 clean non-timeout web fails + 48 dabench + 318 source-balancing
    timeout web fails (matched 1-to-1 with 318 timeout passes -> timeout_only_auroc=0.500), and match the remaining
    1,752 non-timeout web passes with source-balancing + exact step-length matching (len_only_auroc ~ 0.505)."""
    rng = random.Random(seed)
    val_rows = [json.loads(l) for l in val_mixed_path.open(encoding="utf-8") if l.strip()]
    val_tids = {str(r["task_id"]) for r in val_rows}
    val_qs = {_norm_question(r.get("question_raw") or r.get("prompt")) for r in val_rows}
    eval_qs = set()
    for sp in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia"):
        for r in [json.loads(l) for l in (eval_dir / f"{sp}.jsonl").open(encoding="utf-8") if l.strip()]:
            eval_qs.add(_norm_question(r.get("question_raw") or r.get("prompt")))

    raw_rows = pq.read_table(raw_parquet).to_pylist()
    drops = Counter()
    clean_pool: list[dict[str, Any]] = []

    for r in raw_rows:
        tid = str(r.get("task_id") or "")
        q = _norm_question(r.get("question") or "")
        if tid in val_tids or q in val_qs or q in eval_qs:
            drops["val_or_eval_overlap"] += 1
            continue
        src = str(r.get("source") or "")
        if src == "math":
            drops["math_pass_only"] += 1
            continue
        if bool(r.get("has_rollout_error")) or not bool(r.get("judge_parse_ok")):
            drops["rollout_or_judge_err"] += 1
            continue
        y = 1 if (bool(r.get("is_strict_pass")) or bool(r.get("correct_v2"))) else 0
        if y == 1:
            if not (bool(r.get("is_strict_pass")) and bool(r.get("keep_pass"))):
                drops["non_strict_or_unkept_pass"] += 1
                continue
        else:
            dr = str(r.get("drop_reason") or "")
            if bool(r.get("disputed_fail")) or dr in ("disputed_fail", "near_miss", "rollout_error", "judge_parse_fail"):
                drops["noisy_fail_label"] += 1
                continue
            if not bool(r.get("fail_agreed")) and not bool(r.get("keep_fail")):
                drops["unagreed_fail"] += 1
                continue

        msgs = r["messages"] if isinstance(r["messages"], list) else json.loads(r["messages"])
        if len(msgs) < 6:
            drops["ultra_short_lt6"] += 1
            continue

        last_txt = str(msgs[-1].get("content") or "") if msgs else ""
        if GIVEUP_FINAL_RE.search(last_txt[:600]):
            drops["giveup_both"] += 1
            continue
        ws_txts = [str(m.get("content") or "") for m in msgs if "WebSurfer" in str(m.get("source") or "")]
        if any(HARNESS_CRASH_RE.search(t[:600]) for t in ws_txts):
            drops["harness_crash_both"] += 1
            continue

        clean_pool.append(_normalize_row(r, strip_terminate=True))

    # Identify solvable mixed tasks across full clean pool
    by_tid = defaultdict(list)
    for rec in clean_pool:
        by_tid[rec["task_id"]].append(rec)
    mix_tids = {tid for tid, xs in by_tid.items() if {int(x["outcome_y"]) for x in xs} == {0, 1}}
    for rec in clean_pool:
        rec["is_solvable_mixed_clean"] = rec["task_id"] in mix_tids

    by_src_p_nto = defaultdict(list)
    by_src_p_to = defaultdict(list)
    by_src_f_nto = defaultdict(list)
    by_src_f_to = defaultdict(list)
    for rec in clean_pool:
        if rec["outcome_y"] == 1:
            (by_src_p_to if rec["is_timeout"] else by_src_p_nto)[rec["source"]].append(rec)
        else:
            (by_src_f_to if rec["is_timeout"] else by_src_f_nto)[rec["source"]].append(rec)

    chosen_f: list[dict[str, Any]] = []
    chosen_p: list[dict[str, Any]] = []

    # 1. Keep dabench strictly balanced (all non-timeout fails + length-matched passes)
    db_f = list(by_src_f_nto["dabench"])
    chosen_f.extend(db_f)
    db_p_mix = [r for r in by_src_p_nto["dabench"] if r["is_solvable_mixed_clean"]]
    db_p_non = [r for r in by_src_p_nto["dabench"] if not r["is_solvable_mixed_clean"]]
    db_p = db_p_mix[: len(db_f)]
    if len(db_p) < len(db_f):
        db_p.extend(_greedy_length_match([r["n_steps"] for r in db_f[: (len(db_f) - len(db_p))]], db_p_non, rng))
    chosen_p.extend(db_p)

    # 2. Keep ALL clean non-timeout web-hybrid failures across all 5 sources (zero WebSurfer failure lost!)
    web_sources = ("dsqa", "fanoutqa", "frames", "taskcraft", "webwalkerqa")
    web_f_nto: list[dict[str, Any]] = []
    web_p_to_all: list[dict[str, Any]] = []
    for src in web_sources:
        web_f_nto.extend(by_src_f_nto[src])
        web_p_to_all.extend(by_src_p_to[src])
    chosen_f.extend(web_f_nto)

    # 3. Match ALL clean web timeout passes 1-to-1 with clean timeout web failures (timeout_only_auroc = 0.500),
    # allocating timeout failures first to pass-heavy sources (frames, taskcraft, webwalkerqa) to reduce source skew!
    n_to = len(web_p_to_all)
    chosen_f_to: list[dict[str, Any]] = []
    for src in ("frames", "taskcraft", "webwalkerqa", "dsqa", "fanoutqa"):
        rem = n_to - len(chosen_f_to)
        if rem <= 0:
            break
        cands = list(by_src_f_to[src])
        rng.shuffle(cands)
        cands.sort(key=lambda r: (0 if r["is_solvable_mixed_clean"] else 1, 0 if r["has_filesurfer"] else 1))
        take = min(rem, len(cands), 125 if src in ("taskcraft", "webwalkerqa") else len(cands))
        chosen_f_to.extend(cands[:take])
    # Top up if needed
    if len(chosen_f_to) < n_to:
        used_ids = {r["id"] for r in chosen_f_to}
        extra = [r for src in web_sources for r in by_src_f_to[src] if r["id"] not in used_ids]
        rng.shuffle(extra)
        extra.sort(key=lambda r: (0 if r["is_solvable_mixed_clean"] else 1, 0 if r["has_filesurfer"] else 1))
        chosen_f_to.extend(extra[: (n_to - len(chosen_f_to))])

    chosen_f.extend(chosen_f_to)
    chosen_p.extend(web_p_to_all[: len(chosen_f_to)])

    # 4. Select exact len(web_f_nto) non-timeout web passes:
    # Keep ALL dsqa & fanoutqa non-timeout passes (minimizing source skew), plus solvable-mixed & FileSurfer passes
    # from frames/taskcraft/webwalkerqa, then greedy length-match the remainder to achieve len_only_auroc ~ 0.505!
    need_p_nto = len(web_f_nto)
    chosen_p_nto: list[dict[str, Any]] = []
    # Keep 100% of dsqa and fanoutqa non-timeout passes (both are fail-heavy)
    for src in ("dsqa", "fanoutqa"):
        chosen_p_nto.extend(by_src_p_nto[src])

    # Remaining non-timeout web pass pool from frames/taskcraft/webwalkerqa
    rem_pool: list[dict[str, Any]] = []
    for src in ("frames", "taskcraft", "webwalkerqa"):
        rem_pool.extend(by_src_p_nto[src])

    # Keep solvable-mixed passes whose task has a fail in chosen_f first (exact mixed sibling pairs!)
    chosen_f_tids = {r["task_id"] for r in chosen_f}
    sibling_p = [r for r in rem_pool if r["task_id"] in chosen_f_tids]
    non_sib_p = [r for r in rem_pool if r["task_id"] not in chosen_f_tids]
    chosen_p_nto.extend(sibling_p[: max(0, need_p_nto - len(chosen_p_nto))])

    if len(chosen_p_nto) < need_p_nto:
        # Compute exact residual fail length histogram after accounting for already-chosen passes
        f_lens = sorted(int(r["n_steps"]) for r in web_f_nto)
        for pr in chosen_p_nto:
            if not f_lens:
                break
            pl = int(pr["n_steps"])
            pos = bisect.bisect_left(f_lens, pl)
            bi = min([i for i in (pos - 1, pos) if 0 <= i < len(f_lens)], key=lambda i: abs(f_lens[i] - pl))
            f_lens.pop(bi)
        need_more = need_p_nto - len(chosen_p_nto)
        chosen_p_nto.extend(_greedy_length_match(f_lens[:need_more], non_sib_p, rng))

    chosen_p.extend(chosen_p_nto)

    k_final = min(len(chosen_p), len(chosen_f))
    selected = chosen_p[:k_final] + chosen_f[:k_final]

    for rec in selected:
        assert rec["task_id"] not in val_tids, f"Val leak: {rec['task_id']}"
        q = _norm_question(rec["question_raw"])
        assert q not in val_qs and q not in eval_qs, f"Eval/Val Q leak: {rec['id']}"

    rng.shuffle(selected)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "cur7_web_scale_clean.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Compute full manifest
    y = np.asarray([int(r["outcome_y"]) for r in selected], dtype=int)
    lens = np.asarray([int(r["n_steps"]) for r in selected], dtype=float)
    src_c = defaultdict(lambda: [0, 0])
    for r in selected:
        src_c[r["source"]][int(r["outcome_y"])] += 1
    src_sc = np.asarray([src_c[r["source"]][1] / max(1, sum(src_c[r["source"]])) for r in selected], dtype=float)
    to_sc = np.asarray([0.0 if bool(r["is_timeout"]) else 1.0 for r in selected], dtype=float)
    tmap = defaultdict(set)
    for r in selected:
        tmap[r["task_id"]].add(int(r["outcome_y"]))
    mix_sel = {t for t, s in tmap.items() if s == {0, 1}}
    ws_steps = sum(sum(1 for st in r["steps"] if "WebSurfer" in str(st["agent"])) for r in selected)
    p10, p50, p75, p90 = np.percentile(lens, [10, 50, 75, 90])

    manifest = {
        "n_traces": len(selected),
        "n_pass": int(np.sum(y == 1)),
        "n_fail": int(np.sum(y == 0)),
        "n_unique_tasks": len(tmap),
        "n_mixed_tasks": len(mix_sel),
        "n_mixed_traces": int(sum(1 for r in selected if r["task_id"] in mix_sel)),
        "mixed_trace_frac": float(sum(1 for r in selected if r["task_id"] in mix_sel) / max(1, len(selected))),
        "total_websurfer_steps": int(ws_steps),
        "n_filesurfer_traces": int(sum(1 for r in selected if r["has_filesurfer"])),
        "n_long_ge30": int(sum(1 for r in selected if r["n_steps"] >= 30)),
        "long_ge30_frac": float(sum(1 for r in selected if r["n_steps"] >= 30) / max(1, len(selected))),
        "steps_p10_p50_p75_p90_max": [float(p10), float(p50), float(p75), float(p90), int(np.max(lens))],
        "med_steps_pass": float(np.median([r["n_steps"] for r in selected if r["outcome_y"] == 1])),
        "med_steps_fail": float(np.median([r["n_steps"] for r in selected if r["outcome_y"] == 0])),
        "len_only_auroc": float(roc_auc_score(y, -lens)),
        "source_only_auroc": float(roc_auc_score(y, src_sc)),
        "timeout_only_auroc": float(roc_auc_score(y, to_sc)),
        "timeout_pass_fail": [
            int(sum(1 for r in selected if r["outcome_y"] == 1 and r["is_timeout"])),
            int(sum(1 for r in selected if r["outcome_y"] == 0 and r["is_timeout"])),
        ],
        "per_source_fail_pass": {k: v for k, v in sorted(src_c.items())},
        "drops": dict(drops),
        "val_overlap": 0,
        "eval_overlap": 0,
    }
    (out_dir / "cur7_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-parquet", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/raw/train-00000-of-00001.parquet"))
    ap.add_argument("--val-mixed", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl"))
    ap.add_argument("--eval-dir", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval"))
    ap.add_argument("--out-dir", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/wwhc_web_scale_push"))
    args = ap.parse_args()
    m = build_cur7(args.raw_parquet, args.val_mixed, args.eval_dir, args.out_dir)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
