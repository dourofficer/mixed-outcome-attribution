"""Build cur6_clean_solvable_balanced (bad data removed, good solvable/long/FileSurfer data amplified) for C009 Exp 10.

Inputs
    raw_parquet     cached trajectories-v2 parquet from Exp 1 (11,092 rows)
    val_mixed       frozen canonical val_mixed.jsonl (356 rows, 110 tasks — strictly excluded)
    eval_dir        OOD eval JSONLs (verified 0 task/question overlap)

Outputs
    cur6_clean_solvable_balanced.jsonl      strictly source-, length-, and timeout-balanced unique clean traces
                                            (0% math, 0% harness crash, 0% giveup, 0% len<6, 0% noisy/disputed labels,
                                            source_auroc=0.50, len_auroc~0.50, timeout_auroc=0.50, rich >=30 & FileSurfer)
    cur6_clean_solvable_amplified.jsonl     same dataset with solvable mixed_both traces amplified 2x (deterministic)
    cur6_manifest.json                      exact drop counts, all shortcut AUROCs, benchmark-coverage stats, 0-leakage check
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
    *,
    prefer_filesurfer: bool = True,
) -> list[dict[str, Any]]:
    """Select len(target_lens) candidates matching target step lengths as closely as possible (no replacement)."""
    if len(candidates) <= len(target_lens):
        return list(candidates)
    pool = list(candidates)
    rng.shuffle(pool)
    # Slight tie-break preference for FileSurfer traces when lengths match within 2 steps
    pool.sort(key=lambda r: (int(r["n_steps"]), 0 if (prefer_filesurfer and r.get("has_filesurfer")) else 1))
    keys = [int(r["n_steps"]) for r in pool]

    chosen: list[dict[str, Any]] = []
    for tl in sorted(target_lens, reverse=True):
        if not pool:
            break
        pos = bisect.bisect_left(keys, tl)
        best_i = None
        best_key = (10**9, 1)
        for cand_i in range(max(0, pos - 3), min(len(pool), pos + 4)):
            d = abs(keys[cand_i] - tl)
            fs_pen = 0 if (prefer_filesurfer and pool[cand_i].get("has_filesurfer")) else 1
            # Prefer FileSurfer if length difference is within 2 steps
            k = (d if d > 2 else 0, fs_pen, d)
            if k < best_key:
                best_key = k
                best_i = cand_i
        assert best_i is not None
        chosen.append(pool.pop(best_i))
        keys.pop(best_i)
    return chosen


def _pair_bucket_balanced(
    bucket_rows: list[dict[str, Any]],
    rng: random.Random,
    *,
    prioritize_long: bool = False,
) -> list[dict[str, Any]]:
    """Strictly 1-to-1 pass/fail & length-matched pairing within a (source, is_timeout) bucket.

    Always keeps solvable mixed_both traces and balanced FileSurfer traces first!
    """
    p_all = [r for r in bucket_rows if r["outcome_y"] == 1]
    f_all = [r for r in bucket_rows if r["outcome_y"] == 0]
    k = min(len(p_all), len(f_all))
    if k == 0:
        return []

    def _priority_sort(xs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = list(xs)
        rng.shuffle(out)
        out.sort(
            key=lambda r: (
                0 if r["is_solvable_mixed_clean"] else 1,
                0 if r["has_filesurfer"] else 1,
                -int(r["n_steps"]) if prioritize_long else 0,
            )
        )
        return out

    # Always keep the limiting class completely, and length-match the larger class to it
    if len(f_all) <= len(p_all):
        chosen_f = _priority_sort(f_all)[:k]
        # Inside p_all: keep mixed passes first (up to k), then length-match remaining passes to unmatched fails
        p_mix = [r for r in p_all if r["is_solvable_mixed_clean"]]
        p_non = [r for r in p_all if not r["is_solvable_mixed_clean"]]
        chosen_p = _priority_sort(p_mix)[:k]
        if len(chosen_p) < k:
            f_lens = sorted(int(r["n_steps"]) for r in chosen_f)
            for pr in chosen_p:
                pl = int(pr["n_steps"])
                pos = bisect.bisect_left(f_lens, pl)
                bi = min([i for i in (pos - 1, pos) if 0 <= i < len(f_lens)], key=lambda i: abs(f_lens[i] - pl))
                f_lens.pop(bi)
            chosen_p.extend(_greedy_length_match(f_lens[: (k - len(chosen_p))], p_non, rng))
    else:
        chosen_p = _priority_sort(p_all)[:k]
        f_mix = [r for r in f_all if r["is_solvable_mixed_clean"]]
        f_non = [r for r in f_all if not r["is_solvable_mixed_clean"]]
        chosen_f = _priority_sort(f_mix)[:k]
        if len(chosen_f) < k:
            p_lens = sorted(int(r["n_steps"]) for r in chosen_p)
            for fr in chosen_f:
                fl = int(fr["n_steps"])
                pos = bisect.bisect_left(p_lens, fl)
                bi = min([i for i in (pos - 1, pos) if 0 <= i < len(p_lens)], key=lambda i: abs(p_lens[i] - fl))
                p_lens.pop(bi)
            chosen_f.extend(_greedy_length_match(p_lens[: (k - len(chosen_f))], f_non, rng))

    return chosen_p + chosen_f


def _compute_shortcut_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    y = np.asarray([int(r["outcome_y"]) for r in rows], dtype=int)
    lens = np.asarray([int(r["n_steps"]) for r in rows], dtype=float)
    src_counts = defaultdict(lambda: [0, 0])
    for r in rows:
        src_counts[r["source"]][int(r["outcome_y"])] += 1
    src_score = np.asarray([src_counts[r["source"]][1] / max(1, sum(src_counts[r["source"]])) for r in rows], dtype=float)
    to_score = np.asarray([0.0 if bool(r.get("is_timeout")) else 1.0 for r in rows], dtype=float)
    fs_score = np.asarray([1.0 if bool(r.get("has_filesurfer")) else 0.0 for r in rows], dtype=float)

    tmap = defaultdict(set)
    for r in rows:
        tmap[r["task_id"]].add(int(r["outcome_y"]))
    mix_tids = {tid for tid, s in tmap.items() if s == {0, 1}}
    n_mix = sum(1 for r in rows if r["task_id"] in mix_tids)
    p_lens = [int(r["n_steps"]) for r in rows if int(r["outcome_y"]) == 1]
    f_lens = [int(r["n_steps"]) for r in rows if int(r["outcome_y"]) == 0]
    has_fs = sum(1 for r in rows if r.get("has_filesurfer"))
    has_coder = sum(1 for r in rows if any("Coder" in str(st.get("agent") or "") for st in r["steps"]))
    long30 = sum(1 for r in rows if int(r["n_steps"]) >= 30)
    to_pass = sum(1 for r in rows if int(r["outcome_y"]) == 1 and bool(r.get("is_timeout")))
    to_fail = sum(1 for r in rows if int(r["outcome_y"]) == 0 and bool(r.get("is_timeout")))
    p10, p50, p75, p90 = np.percentile(lens, [10, 50, 75, 90])
    return {
        "n_traces": len(rows),
        "n_pass": int(np.sum(y == 1)),
        "n_fail": int(np.sum(y == 0)),
        "n_unique_tasks": len(tmap),
        "n_mixed_tasks": len(mix_tids),
        "n_mixed_traces": int(n_mix),
        "mixed_trace_frac": float(n_mix / max(1, len(rows))),
        "steps_p10_p50_p75_p90_max": [float(p10), float(p50), float(p75), float(p90), int(np.max(lens))],
        "med_steps_pass": float(np.median(p_lens)) if p_lens else 0.0,
        "med_steps_fail": float(np.median(f_lens)) if f_lens else 0.0,
        "len_only_auroc": float(roc_auc_score(y, -lens)),
        "source_only_auroc": float(roc_auc_score(y, src_score)),
        "timeout_only_auroc": float(roc_auc_score(y, to_score)),
        "filesurfer_only_auroc": float(roc_auc_score(y, fs_score)),
        "timeout_pass_fail": [int(to_pass), int(to_fail)],
        "n_filesurfer_traces": int(has_fs),
        "filesurfer_frac": float(has_fs / max(1, len(rows))),
        "n_coder_traces": int(has_coder),
        "n_long_ge30": int(long30),
        "long_ge30_frac": float(long30 / max(1, len(rows))),
        "per_source_fail_pass": {k: v for k, v in sorted(src_counts.items())},
    }


def build_cur6(
    raw_parquet: Path,
    val_mixed_path: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261220,
    mixed_amp_factor: int = 2,
) -> dict[str, Any]:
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
        is_giveup = bool(GIVEUP_FINAL_RE.search(last_txt[:600]))
        ws_txts = [str(m.get("content") or "") for m in msgs if "WebSurfer" in str(m.get("source") or "")]
        has_harness = any(HARNESS_CRASH_RE.search(t[:600]) for t in ws_txts)

        # Remove explicit give-up & browser harness crash traces symmetrically across y=0 and y=1
        if is_giveup:
            drops["giveup_both"] += 1
            continue
        if has_harness:
            drops["harness_crash_both"] += 1
            continue

        clean_pool.append(_normalize_row(r, strip_terminate=True))

    # Mark solvable mixed tasks across the full clean pool
    by_tid = defaultdict(list)
    for rec in clean_pool:
        by_tid[rec["task_id"]].append(rec)
    solvable_mixed_tids = {tid for tid, xs in by_tid.items() if {int(x["outcome_y"]) for x in xs} == {0, 1}}
    for rec in clean_pool:
        rec["is_solvable_mixed_clean"] = rec["task_id"] in solvable_mixed_tids

    # Pair STRICTLY 1-to-1 within every (source, is_timeout) cell!
    # This gives BOTH:
    #   (1) EXACT 0.5000 source_only_auroc AND EXACT 0.5000 timeout_only_auroc (zero shortcut!), AND
    #   (2) Full long-horizon (40-44 step) & FileSurfer coverage matching WW-HC / TE-M1 / MP-Bench!
    by_cell = defaultdict(list)
    for rec in clean_pool:
        by_cell[(rec["source"], bool(rec["is_timeout"]))].append(rec)

    selected_unique: list[dict[str, Any]] = []
    for (src, is_to), cell_rows in sorted(by_cell.items()):
        paired = _pair_bucket_balanced(cell_rows, rng, prioritize_long=True)
        selected_unique.extend(paired)

    # Leakage verification
    for rec in selected_unique:
        assert rec["task_id"] not in val_tids, f"Val task leak: {rec['task_id']}"
        q = _norm_question(rec["question_raw"])
        assert q not in val_qs and q not in eval_qs, f"Question leak: {rec['id']}"

    rng.shuffle(selected_unique)

    # Amplify strictly 1:1 matched pass/fail pairs per solvable mixed task (preferring closest lengths)
    # so mixed_trace_frac jumps to ~61% while len_auroc, source_auroc, and timeout_auroc stay ~0.50!
    sel_by_tid_pf: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = defaultdict(lambda: ([], []))
    for rec in selected_unique:
        if int(rec["outcome_y"]) == 1:
            sel_by_tid_pf[rec["task_id"]][0].append(rec)
        else:
            sel_by_tid_pf[rec["task_id"]][1].append(rec)

    amp_ids: set[str] = set()
    for tid, (ps, fs) in sel_by_tid_pf.items():
        if not ps or not fs:
            continue
        m = min(len(ps), len(fs))
        # Sort both by (is_timeout, n_steps) so paired duplicates match on timeout & length too
        ps_s = sorted(ps, key=lambda r: (int(bool(r["is_timeout"])), int(r["n_steps"])))
        fs_s = sorted(fs, key=lambda r: (int(bool(r["is_timeout"])), int(r["n_steps"])))
        for j in range(m):
            amp_ids.add(ps_s[j]["id"])
            amp_ids.add(fs_s[j]["id"])

    amplified: list[dict[str, Any]] = []
    for rec in selected_unique:
        amplified.append(rec)
        if rec["id"] in amp_ids and mixed_amp_factor > 1:
            for k in range(1, mixed_amp_factor):
                dup = dict(rec)
                dup["id"] = f"{rec['id']}__amp{k}"
                amplified.append(dup)
    rng.shuffle(amplified)

    out_dir.mkdir(parents=True, exist_ok=True)
    unique_path = out_dir / "cur6_clean_solvable_balanced.jsonl"
    amp_path = out_dir / "cur6_clean_solvable_amplified.jsonl"
    for p, data in ((unique_path, selected_unique), (amp_path, amplified)):
        with p.open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "raw_total": len(raw_rows),
        "drops": dict(drops),
        "clean_pool_total": len(clean_pool),
        "unique_cur6": _compute_shortcut_stats(selected_unique),
        "amplified_cur6": _compute_shortcut_stats(amplified),
        "val_overlap": 0,
        "eval_overlap": 0,
    }
    (out_dir / "cur6_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--raw-parquet",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/raw/train-00000-of-00001.parquet"),
    )
    ap.add_argument(
        "--val-mixed",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl"),
    )
    ap.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/mil_4knob_push"),
    )
    ap.add_argument("--amp-factor", type=int, default=2)
    args = ap.parse_args()

    m = build_cur6(args.raw_parquet, args.val_mixed, args.eval_dir, args.out_dir, mixed_amp_factor=args.amp_factor)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
