"""Build cur10_consolidated: fuses cur6_uniq's strict zero-shortcut balance (source=0.500, timeout=0.500,
len<=0.51, ~48% mixed) with cur8/cur9's cleanups (0 stale-2026 fanoutqa false negatives, max 2 traces per
non-mixed task, high clean WebSurfer & FileSurfer coverage, 0 val/eval overlap).

Inputs
    raw_parquet     cached trajectories-v2 parquet (11,092 rows)
    val_mixed       frozen val_mixed.jsonl (356 rows, strictly excluded)
    eval_dir        frozen OOD eval JSONLs (verified 0 overlap)

Outputs
    cur10_consolidated.jsonl   ~2,500-2,700 unique clean traces (source=0.500, timeout=0.500, len~0.50)
    cur10_manifest.json        complete coverage & shortcut AUROC audit (source, timeout, len, prompt, last1)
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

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


def is_stale_fanoutqa_2026(source: str, last_step_text: str) -> bool:
    return str(source or "").lower() == "fanoutqa" and ("2026" in str(last_step_text or ""))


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
    outcome_y = 1 if (bool(r.get("is_strict_pass")) or bool(r.get("correct_v2"))) else 0
    src = str(r.get("source") or "")
    return {
        "id": str(r["trajectory_id"]),
        "task_id": str(r["task_id"]),
        "source": src,
        "domain_group": "coding_math" if src in ("math", "dabench") else "web_hybrid",
        "experiment": str(r.get("experiment") or ""),
        "prompt": "\n\n".join(p for p in q_parts if p),
        "question_raw": str(r.get("question") or ""),
        "steps": steps,
        "scoreable_mask": sc_mask,
        "outcome_y": int(outcome_y),
        "is_timeout": _is_timeout_v2(r),
        "has_filesurfer": any("FileSurfer" in str(st["agent"]) for st in steps),
        "has_websurfer": any("WebSurfer" in str(st["agent"]) for st in steps),
        "has_coder": any(("Coder" in str(st["agent"]) or "Assistant" in str(st["agent"])) for st in steps),
        "last_step_chars": len(str(steps[-1]["content"])) if steps else 0,
        "n_rounds": int(r.get("n_rounds") or 0),
        "n_steps": len(steps),
        "n_scoreable": int(sum(sc_mask)),
    }


def _pair_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    to_pen = 80.0 if bool(a["is_timeout"]) != bool(b["is_timeout"]) else 0.0
    coder_pen = 6.0 if bool(a["has_coder"]) != bool(b["has_coder"]) else 0.0
    len_pen = abs(float(a["n_steps"]) - float(b["n_steps"])) / 3.0
    last_pen = abs(float(a["last_step_chars"]) - float(b["last_step_chars"])) / 120.0
    return to_pen + coder_pen + len_pen + last_pen


def _greedy_length_match(
    target_lens: list[int],
    candidates: list[dict[str, Any]],
    rng: random.Random,
    *,
    prefer_filesurfer: bool = True,
) -> list[dict[str, Any]]:
    if len(candidates) <= len(target_lens):
        return list(candidates)
    pool = list(candidates)
    rng.shuffle(pool)
    pool.sort(key=lambda r: (int(r["n_steps"]), 0 if (prefer_filesurfer and r.get("has_filesurfer")) else 1))
    keys = [int(r["n_steps"]) for r in pool]
    chosen: list[dict[str, Any]] = []
    for tl in sorted(target_lens, reverse=True):
        if not pool:
            break
        pos = bisect.bisect_left(keys, tl)
        best_i = None
        best_key = (10**9, 1, 10**9)
        for cand_i in range(max(0, pos - 4), min(len(pool), pos + 5)):
            d = abs(keys[cand_i] - tl)
            fs_pen = 0 if (prefer_filesurfer and pool[cand_i].get("has_filesurfer")) else 1
            k = (d if d > 2 else 0, fs_pen, d)
            if k < best_key:
                best_key = k
                best_i = cand_i
        assert best_i is not None
        chosen.append(pool.pop(best_i))
        keys.pop(best_i)
    return chosen


def _tfidf_auroc(texts: list[str], y: np.ndarray, groups: np.ndarray | None = None) -> float:
    if len(set(y.tolist())) < 2 or len(y) < 30:
        return 0.5
    vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=1.0, max_iter=300, solver="liblinear")
    if groups is not None:
        probs = cross_val_predict(clf, X, y, cv=GroupKFold(n_splits=5), groups=groups, method="predict_proba")[:, 1]
    else:
        probs = cross_val_predict(clf, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, probs))


def select_cur10_records(
    clean_pool: list[dict[str, Any]],
    *,
    seed: int = 20261221,
    max_per_nonmixed_task: int = 2,
) -> list[dict[str, Any]]:
    """Select cur10_consolidated:
    1. Keep clean mixed-outcome sibling pairs (same-timeout first, plus bounded cross-timeout mixed pairs)
       so every mixed task contributes balanced 1:1 pass/fail siblings within its own source.
    2. Cap non-mixed tasks at max_per_nonmixed_task unique traces (preventing 3-8x prompt memorization).
    3. Strictly balance EVERY (source, is_timeout) bucket 1-to-1 pass/fail with greedy length matching
       (preferring FileSurfer on ties) — guaranteeing exact source_only_auroc=0.500, exact
       timeout_only_auroc=0.500, and len_only_auroc~0.50 simultaneously.
    """
    rng = random.Random(seed)
    by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clean_pool:
        by_tid[rec["task_id"]].append(rec)

    # Step 1: Extract matched mixed sibling pairs (always 1:1 per source) + non-mixed task groups
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    non_by_bucket: dict[tuple[str, bool], dict[int, list[dict[str, Any]]]] = defaultdict(lambda: {0: [], 1: []})

    # Track per-(source, is_timeout) surplus from cross-timeout mixed pairs so we neutralize it cleanly per source
    mix_bucket_counts: dict[tuple[str, bool], list[int]] = defaultdict(lambda: [0, 0])  # [fail, pass]

    for tid in sorted(by_tid.keys()):
        xs = by_tid[tid]
        ps = [r for r in xs if int(r["outcome_y"]) == 1]
        fs = [r for r in xs if int(r["outcome_y"]) == 0]
        if ps and fs:
            rem_p = list(ps)
            rem_f = list(fs)
            k = min(len(rem_p), len(rem_f))
            for _ in range(k):
                best_ij = (0, 0)
                best_d = 1e18
                for i, pr in enumerate(rem_p):
                    for j, fr in enumerate(rem_f):
                        d = _pair_distance(pr, fr)
                        if d < best_d:
                            best_d = d
                            best_ij = (i, j)
                pr = rem_p.pop(best_ij[0])
                fr = rem_f.pop(best_ij[1])
                # Keep all same-timeout pairs immediately; keep cross-timeout pairs only when both are same source
                if bool(pr["is_timeout"]) == bool(fr["is_timeout"]):
                    selected.extend([pr, fr])
                    used_ids.add(pr["id"])
                    used_ids.add(fr["id"])
                    mix_bucket_counts[(pr["source"], bool(pr["is_timeout"]))][1] += 1
                    mix_bucket_counts[(fr["source"], bool(fr["is_timeout"]))][0] += 1
                else:
                    # Put cross-timeout mixed siblings into a candidate list handled below per source
                    non_by_bucket[(pr["source"], bool(pr["is_timeout"]))][1].append({**pr, "_is_mix_sib": True})
                    non_by_bucket[(fr["source"], bool(fr["is_timeout"]))][0].append({**fr, "_is_mix_sib": True})
            # Keep at most 1 extra unpaired sibling per side so no task ever exceeds cap=2 if unpaired
            for pr in rem_p[:1]:
                non_by_bucket[(pr["source"], bool(pr["is_timeout"]))][1].append({**pr, "_is_mix_sib": True})
            for fr in rem_f[:1]:
                non_by_bucket[(fr["source"], bool(fr["is_timeout"]))][0].append({**fr, "_is_mix_sib": True})
        else:
            # Non-mixed task: cap at max_per_nonmixed_task unique traces, preferring FileSurfer & non-extreme length
            cands = list(xs)
            rng.shuffle(cands)
            cands.sort(key=lambda r: (0 if r["has_filesurfer"] else 1, abs(int(r["n_steps"]) - 26)))
            for r in cands[:max_per_nonmixed_task]:
                non_by_bucket[(r["source"], bool(r["is_timeout"]))][int(r["outcome_y"])].append({**r, "_is_mix_sib": False})

    # Step 2: Strictly 1-to-1 pass/fail & length-matched pairing inside EVERY (source, is_timeout) bucket
    for bucket_key in sorted(non_by_bucket.keys()):
        p_all = [r for r in non_by_bucket[bucket_key][1] if r["id"] not in used_ids]
        f_all = [r for r in non_by_bucket[bucket_key][0] if r["id"] not in used_ids]
        k = min(len(p_all), len(f_all))
        if k == 0:
            continue

        def _prio(xs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = list(xs)
            rng.shuffle(out)
            out.sort(key=lambda r: (0 if r.get("_is_mix_sib") else 1, 0 if r["has_filesurfer"] else 1))
            return out

        if len(f_all) <= len(p_all):
            chosen_f = _prio(f_all)[:k]
            p_mix = [r for r in p_all if r.get("_is_mix_sib")]
            p_non = [r for r in p_all if not r.get("_is_mix_sib")]
            chosen_p = _prio(p_mix)[:k]
            if len(chosen_p) < k:
                f_lens = sorted(int(r["n_steps"]) for r in chosen_f)
                for pr in chosen_p:
                    pl = int(pr["n_steps"])
                    pos = bisect.bisect_left(f_lens, pl)
                    bi = min([i for i in (pos - 1, pos) if 0 <= i < len(f_lens)], key=lambda i: abs(f_lens[i] - pl))
                    f_lens.pop(bi)
                chosen_p.extend(_greedy_length_match(f_lens[: (k - len(chosen_p))], p_non, rng))
        else:
            chosen_p = _prio(p_all)[:k]
            f_mix = [r for r in f_all if r.get("_is_mix_sib")]
            f_non = [r for r in f_all if not r.get("_is_mix_sib")]
            chosen_f = _prio(f_mix)[:k]
            if len(chosen_f) < k:
                p_lens = sorted(int(r["n_steps"]) for r in chosen_p)
                for fr in chosen_f:
                    fl = int(fr["n_steps"])
                    pos = bisect.bisect_left(p_lens, fl)
                    bi = min([i for i in (pos - 1, pos) if 0 <= i < len(p_lens)], key=lambda i: abs(p_lens[i] - fl))
                    p_lens.pop(bi)
                chosen_f.extend(_greedy_length_match(p_lens[: (k - len(chosen_f))], f_non, rng))

        for r in chosen_p + chosen_f:
            clean_r = {kk: vv for kk, vv in r.items() if kk != "_is_mix_sib"}
            selected.append(clean_r)
            used_ids.add(clean_r["id"])

    rng.shuffle(selected)
    return selected


def compute_manifest(rows: list[dict[str, Any]], drops: dict[str, int]) -> dict[str, Any]:
    y = np.asarray([int(r["outcome_y"]) for r in rows], dtype=int)
    lens = np.asarray([int(r["n_steps"]) for r in rows], dtype=float)
    last_lens = np.asarray([int(r["last_step_chars"]) for r in rows], dtype=float)
    groups = np.asarray([str(r["task_id"]) for r in rows])
    src_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        src_counts[r["source"]][int(r["outcome_y"])] += 1
    src_score = np.asarray([src_counts[r["source"]][1] / max(1, sum(src_counts[r["source"]])) for r in rows], dtype=float)
    to_score = np.asarray([0.0 if r["is_timeout"] else 1.0 for r in rows], dtype=float)
    coder_score = np.asarray([1.0 if r["has_coder"] else 0.0 for r in rows], dtype=float)

    tmap = defaultdict(set)
    t_counts: Counter[str] = Counter()
    for r in rows:
        tmap[r["task_id"]].add(int(r["outcome_y"]))
        t_counts[r["task_id"]] += 1
    mix_tids = {tid for tid, s in tmap.items() if s == {0, 1}}
    nonmix_max = max((t_counts[tid] for tid, s in tmap.items() if s != {0, 1}), default=0)
    n_mix = sum(1 for r in rows if r["task_id"] in mix_tids)
    ws_steps = sum(1 for r in rows for st in r["steps"] if "WebSurfer" in str(st.get("agent") or ""))
    fs_traces = sum(1 for r in rows if r["has_filesurfer"])
    long30 = sum(1 for r in rows if int(r["n_steps"]) >= 30)
    to_pass = sum(1 for r in rows if int(r["outcome_y"]) == 1 and r["is_timeout"])
    to_fail = sum(1 for r in rows if int(r["outcome_y"]) == 0 and r["is_timeout"])
    prompts = [str(r["prompt"])[:1200] for r in rows]
    last1 = [str(r["steps"][-1]["content"])[:1500] if r["steps"] else "" for r in rows]

    return {
        "n_traces": len(rows),
        "n_pass": int(np.sum(y == 1)),
        "n_fail": int(np.sum(y == 0)),
        "n_unique_tasks": len(tmap),
        "n_mixed_tasks": len(mix_tids),
        "n_mixed_traces": int(n_mix),
        "mixed_trace_frac": float(n_mix / max(1, len(rows))),
        "non_mixed_max_per_task_observed": int(nonmix_max),
        "total_websurfer_steps": int(ws_steps),
        "n_filesurfer_traces": int(fs_traces),
        "n_long_ge30": int(long30),
        "long_ge30_frac": float(long30 / max(1, len(rows))),
        "med_steps_pass": float(np.median(lens[y == 1])) if np.any(y == 1) else 0.0,
        "med_steps_fail": float(np.median(lens[y == 0])) if np.any(y == 0) else 0.0,
        "med_last_chars_pass": float(np.median(last_lens[y == 1])) if np.any(y == 1) else 0.0,
        "med_last_chars_fail": float(np.median(last_lens[y == 0])) if np.any(y == 0) else 0.0,
        "len_only_auroc": float(roc_auc_score(y, -lens)),
        "last_step_len_auroc": float(roc_auc_score(y, -last_lens)),
        "source_only_auroc": float(roc_auc_score(y, src_score)),
        "timeout_only_auroc": float(roc_auc_score(y, to_score)),
        "has_coder_auroc": float(roc_auc_score(y, coder_score)),
        "prompt_only_rand_cv_auroc": _tfidf_auroc(prompts, y, groups=None),
        "prompt_only_group_cv_auroc": _tfidf_auroc(prompts, y, groups=groups),
        "last1_only_rand_cv_auroc": _tfidf_auroc(last1, y, groups=None),
        "last1_only_group_cv_auroc": _tfidf_auroc(last1, y, groups=groups),
        "timeout_pass_fail": [int(to_pass), int(to_fail)],
        "per_source_fail_pass": {k: v for k, v in sorted(src_counts.items())},
        "drops": dict(drops),
    }


def build_cur10(
    raw_parquet: Path,
    val_mixed_path: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261221,
    max_per_nonmixed_task: int = 2,
) -> dict[str, Any]:
    val_rows = [json.loads(l) for l in val_mixed_path.open(encoding="utf-8") if l.strip()]
    val_tids = {str(r["task_id"]) for r in val_rows}
    val_qs = {_norm_question(r.get("question_raw") or r.get("prompt")) for r in val_rows}
    eval_qs = set()
    for sp in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia"):
        for r in [json.loads(l) for l in (eval_dir / f"{sp}.jsonl").open(encoding="utf-8") if l.strip()]:
            eval_qs.add(_norm_question(r.get("question_raw") or r.get("prompt")))

    raw_rows = pq.read_table(raw_parquet).to_pylist()
    drops: Counter[str] = Counter()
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
        if is_stale_fanoutqa_2026(src, last_txt):
            drops["fanoutqa_stale_2026_both"] += 1
            continue
        ws_txts = [str(m.get("content") or "") for m in msgs if "WebSurfer" in str(m.get("source") or "")]
        if any(HARNESS_CRASH_RE.search(t[:600]) for t in ws_txts):
            drops["harness_crash_both"] += 1
            continue

        clean_pool.append(_normalize_row(r, strip_terminate=True))

    cur10 = select_cur10_records(clean_pool, seed=seed, max_per_nonmixed_task=max_per_nonmixed_task)
    cur10_tids = {r["task_id"] for r in cur10}
    cur10_qs = {_norm_question(r.get("question_raw") or r.get("prompt")) for r in cur10}
    assert not (cur10_tids & val_tids), "Leakage into val_mixed task_ids!"
    assert not (cur10_qs & val_qs), "Leakage into val_mixed questions!"
    assert not (cur10_qs & eval_qs), "Leakage into OOD eval questions!"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cur10_consolidated.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in cur10:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = compute_manifest(cur10, drops)
    manifest["val_overlap"] = 0
    manifest["eval_overlap"] = 0
    (out_dir / "cur10_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-parquet", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/raw/train-00000-of-00001.parquet"))
    ap.add_argument("--val-mixed", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl"))
    ap.add_argument("--eval-dir", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval"))
    ap.add_argument("--out-dir", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1"))
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--max-per-nonmixed-task", type=int, default=2)
    args = ap.parse_args()
    m = build_cur10(
        args.raw_parquet,
        args.val_mixed,
        args.eval_dir,
        args.out_dir,
        seed=args.seed,
        max_per_nonmixed_task=args.max_per_nonmixed_task,
    )
    print(json.dumps(m, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
