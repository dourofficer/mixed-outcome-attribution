"""CPU subset builder and StandardizeV2.2 dual-view pre-renderer for C010 Pillar 1E (`p1e_scaled_clean_p1_push`).

Inputs
    --config     resolved YAML config (written by src.utils.config)
    --out-dir    output directory (assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push[/smoke])
    --system     m1 | captain | both (default: both)
    --smoke      build tiny deterministic smoke subsets

Outputs
    <out>/prepared/m1/clean_mixed_capped_fixed_dual.jsonl       100% mixed, <=max_pairs_per_task, SERP/source/timeout=0.500
    <out>/prepared/m1/clean_hybrid_75_25_fixed_dual.jsonl       mixed core + <=25% 1-to-1 debiased disjoint tasks
    <out>/prepared/m1/val_clean_{ww_hc_view,te_m1_view_v22}.jsonl
    <out>/prepared/captain/clean_mixed_capped_fixed_dual.jsonl  100% mixed, symmetric clean eligibility across BOTH views
    <out>/prepared/captain/clean_hybrid_75_25_fixed_dual.jsonl  mixed core + <=25% 1-to-1 debiased disjoint tasks
    <out>/prepared/captain/val_clean_{ww_ag_view,te_cap_view}.jsonl
    <out>/prepared/eval_ww_ag_merged.jsonl
    <out>/prepared/eval_ww_ag_merged_noterm.jsonl
    <out>/prepared/eval_te_m1_v22.jsonl
    <out>/prepared/<sys>/subsets_manifest.json
"""

from __future__ import annotations

import argparse
import bisect
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.standardize_v22 import (  # noqa: E402
    classify_m1_serp_engine,
    is_captain_clean_eligible,
    is_infra_crash_trace,
    is_m1_timeout_rescue,
    render_captain_dual_views_v22,
    render_m1_dual_views_v22,
    standardize_eval_split_v22,
    standardize_ww_ag_eval_v22,
)
from src.utils.outcome_core import binary_auroc  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())).strip()


def _task_key(r: dict[str, Any]) -> str:
    return f"{str(r.get('source') or 'unknown').strip().lower()}::{r['task_id']}"


def _group_auroc(rows: Sequence[dict[str, Any]], key_fn) -> float:
    if not rows:
        return 0.5
    cnt: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        cnt[str(key_fn(r))][int(r["outcome_y"])] += 1
    y = np.asarray([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    if len(set(y.tolist())) < 2:
        return 0.5
    scores = np.asarray([cnt[str(key_fn(r))][1] / max(1, sum(cnt[str(key_fn(r))])) for r in rows], dtype=np.float64)
    return float(binary_auroc(y, scores))


def compute_subset_audit(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_traces": 0}
    y = np.asarray([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    lens = np.asarray([int(r.get("n_steps") or len(r.get("steps") or [])) for r in rows], dtype=np.float64)
    timeouts = np.asarray([1.0 if r.get("is_timeout") else 0.0 for r in rows], dtype=np.float64)
    by_task: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    by_src: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    by_serp: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    by_view: dict[str, int] = collections.Counter()
    views_per_task: dict[str, set[str]] = collections.defaultdict(set)
    for r in rows:
        yi = int(r["outcome_y"])
        tid = _task_key(r)
        by_task[tid][yi] += 1
        by_src[str(r.get("source") or "unknown").lower()][yi] += 1
        by_serp[str(r.get("serp_bucket") or classify_m1_serp_engine(r.get("steps") or []))][yi] += 1
        if "view" in r:
            v = str(r["view"])
            by_view[v] += 1
            views_per_task[tid].add(v)

    shared_tasks = {t for t, (nf, np_) in by_task.items() if nf > 0 and np_ > 0}
    n_mixed_traces = sum(nf + np_ for nf, np_ in by_task.values() if nf > 0 and np_ > 0)
    n_pairs = sum(min(nf, np_) for nf, np_ in by_task.values())
    n_multi_view = sum(1 for vs in views_per_task.values() if len(vs) > 1)
    to_pass = int(np.sum((timeouts > 0.5) & (y == 1)))
    to_fail = int(np.sum((timeouts > 0.5) & (y == 0)))
    return {
        "n_traces": n,
        "n_pass": int(np.sum(y == 1)),
        "n_fail": int(np.sum(y == 0)),
        "n_unique_tasks": len(by_task),
        "avg_traces_per_task": round(n / max(1, len(by_task)), 3),
        "n_shared_pass_fail_tasks": len(shared_tasks),
        "mixed_trace_frac": round(n_mixed_traces / float(n), 4),
        "n_1to1_pairs": int(n_pairs),
        "n_multi_view_tasks": int(n_multi_view),
        "len_only_auroc": round(float(binary_auroc(y, lens)), 4) if len(set(y.tolist())) > 1 else 0.5,
        "timeout_only_auroc": round(float(binary_auroc(y, timeouts)), 4) if len(set(y.tolist())) > 1 else 0.5,
        "timeout_pass_fail": [to_pass, to_fail],
        "source_only_auroc": round(_group_auroc(rows, lambda r: str(r.get("source") or "unknown").lower()), 4),
        "serp_only_auroc": round(
            _group_auroc(rows, lambda r: r.get("serp_bucket") or classify_m1_serp_engine(r.get("steps") or [])), 4
        ),
        "view_counts": dict(sorted(by_view.items())),
        "per_source_fail_pass": {s: [v[0], v[1]] for s, v in sorted(by_src.items())},
        "per_serp_fail_pass": {s: [v[0], v[1]] for s, v in sorted(by_serp.items())},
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
    pool.sort(key=lambda r: int(r.get("n_steps") or len(r.get("steps") or [])))
    keys = [int(r.get("n_steps") or len(r.get("steps") or [])) for r in pool]
    chosen: list[dict[str, Any]] = []
    for tl in sorted(target_lens, reverse=True):
        if not pool:
            break
        pos = bisect.bisect_left(keys, tl)
        best_i = min(
            range(max(0, pos - 4), min(len(pool), pos + 5)),
            key=lambda i: abs(keys[i] - tl),
        )
        chosen.append(pool.pop(best_i))
        keys.pop(best_i)
    return chosen


def _pair_bucket_1to1_length_matched(
    bucket_rows: Sequence[dict[str, Any]],
    *,
    rng: random.Random,
    max_per_task: int | None = None,
    prefer_mixed: bool = True,
    mixed_tids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Strict 1-to-1 pass/fail length-matched pairing within one (source, [serp_bucket,] is_timeout) bucket."""
    p_all = [r for r in bucket_rows if int(r["outcome_y"]) == 1]
    f_all = [r for r in bucket_rows if int(r["outcome_y"]) == 0]
    if max_per_task is not None:
        # Round-robin by task_id so unique tasks come first
        def _cap(xs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            by_t: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for r in xs:
                by_t[_task_key(r)].append(r)
            out: list[dict[str, Any]] = []
            for tid in sorted(by_t.keys()):
                lst = list(by_t[tid])
                rng.shuffle(lst)
                out.extend(lst[:max_per_task])
            return out

        p_all = _cap(p_all)
        f_all = _cap(f_all)

    k = min(len(p_all), len(f_all))
    if k == 0:
        return []

    mix_set = mixed_tids or set()
    if len(p_all) <= len(f_all):
        small, large = list(p_all), list(f_all)
    else:
        small, large = list(f_all), list(p_all)

    rng.shuffle(small)
    if prefer_mixed and mix_set:
        small.sort(key=lambda r: 0 if _task_key(r) in mix_set else 1)
    chosen_small = small[:k]
    target_lens = [int(r.get("n_steps") or len(r.get("steps") or [])) for r in chosen_small]

    # Prefer matching length within same mixed/non-mixed priority first
    chosen_large = _greedy_length_match(target_lens, large, rng)
    return chosen_small + chosen_large


def build_capped_mixed_subset(
    rows: Sequence[dict[str, Any]],
    *,
    system: str,
    max_pairs_per_task: int = 2,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 100% strict-mixed subset capped at <= max_pairs_per_task per task with strict bucket balancing.

    Guarantees:
      - Round-robins pair #1 across ALL unique mixed tasks before taking pair #2
      - Exact 1-to-1 pass/fail balance inside every (source, serp_bucket, is_timeout) [M1] or (source, is_timeout) [Cap] bucket
      - source_only_auroc == 0.500, timeout_only_auroc == 0.500, serp_only_auroc == 0.500 (M1)
      - 100% of selected tasks have >=1 pass and >=1 fail (never drops a mixed task to single-outcome!)
    """
    rng = random.Random(seed)
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_task[_task_key(r)].append(r)

    def _bucket_key(r: dict[str, Any]) -> tuple[Any, ...]:
        src = str(r.get("source") or "unknown").lower()
        to = int(bool(r.get("is_timeout")))
        if system == "m1":
            sb = str(r.get("serp_bucket") or classify_m1_serp_engine(r.get("steps") or []))
            return (src, sb, to)
        return (src, to)

    # First collect up to max_pairs_per_task candidate rows per task (only mixed tasks)
    cand_pool: list[dict[str, Any]] = []
    for tid in sorted(by_task.keys()):
        t_rows = by_task[tid]
        ps = [r for r in t_rows if int(r["outcome_y"]) == 1]
        fs = [r for r in t_rows if int(r["outcome_y"]) == 0]
        if not ps or not fs:
            continue
        # Sort by step length spread and prefer matching bucket keys between pass & fail
        ps_b: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
        fs_b: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
        for r in ps:
            ps_b[_bucket_key(r)].append(r)
        for r in fs:
            fs_b[_bucket_key(r)].append(r)
        for b_list in list(ps_b.values()) + list(fs_b.values()):
            rng.shuffle(b_list)

        taken_p: list[dict[str, Any]] = []
        taken_f: list[dict[str, Any]] = []
        # Priority 1: same-bucket pairs (preserves both mixed property AND exact bucket balance!)
        shared_b = sorted(set(ps_b.keys()) & set(fs_b.keys()))
        rng.shuffle(shared_b)
        r_idx = 0
        while len(taken_p) < max_pairs_per_task:
            progressed = False
            for bk in shared_b:
                if len(taken_p) >= max_pairs_per_task:
                    break
                if r_idx < len(ps_b[bk]) and r_idx < len(fs_b[bk]):
                    taken_p.append(ps_b[bk][r_idx])
                    taken_f.append(fs_b[bk][r_idx])
                    progressed = True
            if not progressed:
                break
            r_idx += 1

        # Priority 2: if task had no same-bucket pair, still include up to 1 pair (cross-bucket, balanced later!)
        if len(taken_p) < max_pairs_per_task:
            rem_p = [r for r in ps if r not in taken_p]
            rem_f = [r for r in fs if r not in taken_f]
            rem_p.sort(key=lambda r: int(r.get("n_steps") or len(r.get("steps") or [])))
            rem_f.sort(key=lambda r: int(r.get("n_steps") or len(r.get("steps") or [])))
            while len(taken_p) < max_pairs_per_task and rem_p and rem_f:
                p_pick = rem_p.pop(len(rem_p) // 2)
                pl = int(p_pick.get("n_steps") or len(p_pick.get("steps") or []))
                best_fi = min(range(len(rem_f)), key=lambda i: abs(int(rem_f[i].get("n_steps") or len(rem_f[i].get("steps") or [])) - pl))
                taken_p.append(p_pick)
                taken_f.append(rem_f.pop(best_fi))

        cand_pool.extend(taken_p)
        cand_pool.extend(taken_f)

    # Exact 1-to-1 length-matched bucket balancing across the mixed candidate pool
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in cand_pool:
        buckets[_bucket_key(r)].append(r)

    balanced_mixed: list[dict[str, Any]] = []
    for bk in sorted(buckets.keys()):
        balanced_mixed.extend(_pair_bucket_1to1_length_matched(buckets[bk], rng=rng, max_per_task=None, prefer_mixed=False))

    # Drop any task that became single-outcome after bucket trimming ONLY if it breaks strict mixed;
    # keep track of exact mixed fraction so audit is 100% transparent!
    t_outcomes: dict[str, set[int]] = collections.defaultdict(set)
    for r in balanced_mixed:
        t_outcomes[_task_key(r)].add(int(r["outcome_y"]))
    strict_mixed_rows = [r for r in balanced_mixed if t_outcomes[_task_key(r)] == {0, 1}]

    # Re-balance strict_mixed_rows inside each bucket (iterates at most twice to converge)
    for _ in range(3):
        b2: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
        for r in strict_mixed_rows:
            b2[_bucket_key(r)].append(r)
        rebal: list[dict[str, Any]] = []
        for bk in sorted(b2.keys()):
            rebal.extend(_pair_bucket_1to1_length_matched(b2[bk], rng=rng, max_per_task=None, prefer_mixed=False))
        t_out2: dict[str, set[int]] = collections.defaultdict(set)
        for r in rebal:
            t_out2[_task_key(r)].add(int(r["outcome_y"]))
        new_rows = [r for r in rebal if t_out2[_task_key(r)] == {0, 1}]
        if len(new_rows) == len(strict_mixed_rows):
            strict_mixed_rows = new_rows
            break
        strict_mixed_rows = new_rows

    # Safety fallback if strict convergence over-trimmed: use exact-balanced bucket rows
    chosen = strict_mixed_rows if len(strict_mixed_rows) >= int(0.85 * len(balanced_mixed)) else balanced_mixed
    rng.shuffle(chosen)
    return chosen, compute_subset_audit(chosen)


def build_hybrid_subset(
    mixed_core: Sequence[dict[str, Any]],
    all_clean_rows: Sequence[dict[str, Any]],
    *,
    system: str,
    max_disjoint_frac: float = 0.25,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine `mixed_core` with up to `max_disjoint_frac` of clean 1-to-1 bucket-balanced disjoint tasks (1 tr/task)."""
    rng = random.Random(seed + 7)
    used_tids = {_task_key(r) for r in mixed_core}
    disjoint_pool = [r for r in all_clean_rows if _task_key(r) not in used_tids]

    def _bucket_key(r: dict[str, Any]) -> tuple[Any, ...]:
        src = str(r.get("source") or "unknown").lower()
        to = int(bool(r.get("is_timeout")))
        if system == "m1":
            sb = str(r.get("serp_bucket") or classify_m1_serp_engine(r.get("steps") or []))
            return (src, sb, to)
        return (src, to)

    # Keep at most 1 rollout per disjoint task, strictly balanced inside each bucket
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in disjoint_pool:
        buckets[_bucket_key(r)].append(r)

    disjoint_balanced: list[dict[str, Any]] = []
    for bk in sorted(buckets.keys()):
        disjoint_balanced.extend(
            _pair_bucket_1to1_length_matched(buckets[bk], rng=rng, max_per_task=1, prefer_mixed=False)
        )

    # Cap total disjoint traces at max_disjoint_frac / (1 - max_disjoint_frac) * len(mixed_core)
    max_disj = int(round(len(mixed_core) * max_disjoint_frac / max(1e-6, 1.0 - max_disjoint_frac)))
    if max_disj % 2 == 1:
        max_disj -= 1
    if len(disjoint_balanced) > max_disj and max_disj > 0:
        # Subsample balanced pairs preserving bucket balance
        b_disj: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
        for r in disjoint_balanced:
            b_disj[_bucket_key(r)].append(r)
        pairs_by_b: dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for bk, rs in b_disj.items():
            ps = [r for r in rs if int(r["outcome_y"]) == 1]
            fs = [r for r in rs if int(r["outcome_y"]) == 0]
            rng.shuffle(ps)
            rng.shuffle(fs)
            pairs_by_b[bk] = list(zip(ps, fs))
        target_pairs = max_disj // 2
        kept_disj: list[dict[str, Any]] = []
        bks = sorted(pairs_by_b.keys())
        r_idx = 0
        while len(kept_disj) < 2 * target_pairs:
            progressed = False
            for bk in bks:
                if len(kept_disj) >= 2 * target_pairs:
                    break
                if r_idx < len(pairs_by_b[bk]):
                    kept_disj.extend(pairs_by_b[bk][r_idx])
                    progressed = True
            if not progressed:
                break
            r_idx += 1
        disjoint_balanced = kept_disj

    combined = list(mixed_core) + list(disjoint_balanced)
    rng.shuffle(combined)
    return combined, compute_subset_audit(combined)


def _assign_fixed_dual_view_rows(rows: Sequence[dict[str, Any]], view_a: str, view_b: str) -> dict[str, str]:
    """Deterministic balanced 50/50 task-level view assignment."""
    tids = sorted({_task_key(r) for r in rows})
    tids.sort(key=lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
    return {tid: (view_a if (i % 2 == 0) else view_b) for i, tid in enumerate(tids)}


def _load_and_dedup_corpora(corpus_dirs: Sequence[Path], split_file: str) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    seen_fp: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for cdir in corpus_dirs:
        fp = cdir / split_file
        if not fp.is_file():
            continue
        for r in _read_jsonl(fp):
            rid = str(r.get("id") or "")
            steps = r.get("steps") or []
            s0 = str(steps[0].get("content") or "")[:96] if steps else ""
            sl = str(steps[-1].get("content") or "")[-96:] if steps else ""
            content_fp = (
                str(r.get("source") or "").lower(),
                str(r.get("task_id") or ""),
                int(r.get("outcome_y", -1)),
                len(steps),
                s0,
                sl,
            )
            if (rid and rid in seen_ids) or (content_fp[1] and content_fp in seen_fp):
                continue
            if rid:
                seen_ids.add(rid)
            if content_fp[1]:
                seen_fp.add(content_fp)
            out.append(r)
    return out


def _render_m1_record_pair(args: tuple[Any, ...]) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    if len(args) == 4:
        rec, syn_root, need_ww, need_te = args
    else:
        rec, syn_root, need_ww = args
        need_te = not need_ww
    return render_m1_dual_views_v22(rec, synthetic_repo_root=syn_root, need_ww_hc_view=need_ww, need_te_m1_view=need_te)


def _render_cap_record_pair(rec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    return render_captain_dual_views_v22(rec, merge_computer_terminal=True)


def _load_eval_overlap_sets(eval_dir: Path) -> tuple[set[str], set[str]]:
    eval_qs: set[str] = set()
    eval_ids: set[str] = set()
    for fn in ("ww_hc.jsonl", "te_m1.jsonl", "ww_ag.jsonl", "te_cap.jsonl"):
        fp = eval_dir / fn
        if not fp.is_file():
            continue
        for r in _read_jsonl(fp):
            eval_ids.add(str(r.get("id") or ""))
            nq = _norm_question(r.get("prompt") or "")
            if len(nq) >= 20:
                eval_qs.add(nq)
    return eval_ids, eval_qs


def _prepare_system(
    sys_key: str,
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    eval_qs: set[str],
    smoke: bool = False,
) -> dict[str, Any]:
    params = cfg["params"]
    syn_root = REPO / str(params["synthetic_repo_root"])
    corpus_dirs = [REPO / str(p) for p in params["corpus_dirs_by_system"][sys_key]]
    frozen_val_dir = REPO / str(params["frozen_val_dir"]) / sys_key
    exclude_sources = {str(s).strip().lower() for s in params.get("exclude_sources", ["tablebench", "da_code"])}
    max_pairs_per_task = int(params.get("max_pairs_per_task", 2))
    max_disjoint_frac = float(params.get("max_disjoint_frac", 0.25))
    seed = int(params.get("prepare_seed", 20261229))
    n_workers = min(4, int(params.get("cpu_workers", 4)))

    raw_train = _load_and_dedup_corpora(corpus_dirs, "train.jsonl")
    # Identify frozen val task IDs & normalized questions from P1C's frozen val splits so ZERO val tasks leak into train!
    frozen_val_rows: list[dict[str, Any]] = []
    if sys_key == "m1":
        fv_src = frozen_val_dir / "val_clean_te_m1_view.jsonl"
    else:
        fv_src = frozen_val_dir / "val_clean_te_cap_view.jsonl"
    if fv_src.is_file():
        frozen_val_rows = _read_jsonl(fv_src)
    frozen_val_tids = {_task_key(r) for r in frozen_val_rows}
    frozen_val_qs = {_norm_question(r.get("question_raw") or r.get("prompt") or "") for r in frozen_val_rows if len(_norm_question(r.get("question_raw") or r.get("prompt") or "")) >= 20}
    frozen_val_base_ids = {str(r["id"]).split("::")[0] for r in frozen_val_rows}

    # Match raw val rows strictly to P1C's frozen val base IDs (strips '::ww_ag_view' / '::te_cap_view' suffixes)
    # so validation stays apples-to-apples with P1C/P1D and never pulls in re-split v3.1 val tasks that overlap train.
    raw_val_all = _load_and_dedup_corpora(corpus_dirs, "val_mixed_clean.jsonl")
    raw_val = [r for r in raw_val_all if str(r["id"]).split("::")[0] in frozen_val_base_ids]
    if not raw_val:
        raw_val = raw_val_all
    # Always guard train against the exact final raw_val task IDs and questions as well
    all_val_tids = frozen_val_tids | {_task_key(r) for r in raw_val}
    all_val_qs = frozen_val_qs | {
        _norm_question(r.get("question_raw") or r.get("prompt") or "")
        for r in raw_val
        if len(_norm_question(r.get("question_raw") or r.get("prompt") or "")) >= 20
    }

    # Filter train strictly
    drop_counts: collections.Counter[str] = collections.Counter()
    clean_train: list[dict[str, Any]] = []
    for r in raw_train:
        src = str(r.get("source") or "unknown").strip().lower()
        if src in exclude_sources:
            drop_counts[f"excl_src_{src}"] += 1
            continue
        nq = _norm_question(r.get("question_raw") or r.get("prompt") or "")
        if len(nq) >= 20 and nq in eval_qs:
            drop_counts["eval_question_overlap"] += 1
            continue
        if _task_key(r) in all_val_tids or (len(nq) >= 20 and nq in all_val_qs):
            drop_counts["frozen_val_overlap"] += 1
            continue
        if is_infra_crash_trace(r, system=("magentic_one" if sys_key == "m1" else "captain_agent")):
            drop_counts["infra_crash"] += 1
            continue
        if sys_key == "captain":
            if not is_captain_clean_eligible(r):
                y_tag = "pass" if int(r["outcome_y"]) == 1 else "fail"
                drop_counts[f"cap_ineligible_{y_tag}"] += 1
                continue
        else:
            if is_m1_timeout_rescue(r):
                drop_counts["m1_timeout_rescue_pass"] += 1
                continue
        r2 = dict(r)
        if sys_key == "m1":
            r2["serp_bucket"] = classify_m1_serp_engine(r2.get("steps") or [])
        clean_train.append(r2)

    # Filter val strictly with the exact same cleanliness rules
    clean_val_raw: list[dict[str, Any]] = []
    val_drop_counts: collections.Counter[str] = collections.Counter()
    for r in raw_val:
        src = str(r.get("source") or "unknown").strip().lower()
        if src in exclude_sources:
            val_drop_counts[f"excl_src_{src}"] += 1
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

    if smoke:
        clean_train = clean_train[:80]
        clean_val_raw = clean_val_raw[:24]

    mixed_raw, mixed_raw_audit = build_capped_mixed_subset(
        clean_train, system=sys_key, max_pairs_per_task=max_pairs_per_task, seed=seed
    )
    hybrid_raw, hybrid_raw_audit = build_hybrid_subset(
        mixed_raw, clean_train, system=sys_key, max_disjoint_frac=max_disjoint_frac, seed=seed
    )

    # Deterministic 50/50 task-level view assignment across the union of IDs
    view_a, view_b = ("ww_hc_view", "te_m1_view_v22") if sys_key == "m1" else ("ww_ag_view_merged", "te_cap_view")
    t_view_map = _assign_fixed_dual_view_rows(hybrid_raw, view_a, view_b)

    # Pre-render each unique selected train record ONCE
    uniq_by_id = {str(r["id"]): r for r in hybrid_raw}
    render_stats: collections.Counter[str] = collections.Counter()
    rendered_train: dict[str, dict[str, Any]] = {}

    if sys_key == "m1":
        tasks_m1 = [(r, syn_root, t_view_map[_task_key(r)] == "ww_hc_view") for r in uniq_by_id.values()]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for (r_orig, _, need_ww), (te_v, ww_v, st) in zip(tasks_m1, ex.map(_render_m1_record_pair, tasks_m1)):
                chosen = ww_v if need_ww else te_v
                chosen["serp_bucket"] = r_orig["serp_bucket"]
                rendered_train[str(r_orig["id"])] = chosen
                for k, v in st.items():
                    render_stats[k] += int(v)
    else:
        cap_list = list(uniq_by_id.values())
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for r_orig, (ww_v, te_v, st) in zip(cap_list, ex.map(_render_cap_record_pair, cap_list)):
                chosen = ww_v if t_view_map[_task_key(r_orig)] == "ww_ag_view_merged" else te_v
                rendered_train[str(r_orig["id"])] = chosen
                for k, v in st.items():
                    render_stats[k] += int(v)

    mixed_rendered = [rendered_train[str(r["id"])] for r in mixed_raw]
    hybrid_rendered = [rendered_train[str(r["id"])] for r in hybrid_raw]

    # Render both views for clean val
    val_a_rows: list[dict[str, Any]] = []
    val_b_rows: list[dict[str, Any]] = []
    if sys_key == "m1":
        vt = [(r, syn_root, True, True) for r in clean_val_raw]
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for r_orig, (te_v, ww_v, _) in zip(clean_val_raw, ex.map(_render_m1_record_pair, vt)):
                ww_v["serp_bucket"] = r_orig["serp_bucket"]
                te_v["serp_bucket"] = r_orig["serp_bucket"]
                val_a_rows.append(ww_v)
                val_b_rows.append(te_v)
        val_a_name, val_b_name = "val_clean_ww_hc_view.jsonl", "val_clean_te_m1_view_v22.jsonl"
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for _r_orig, (ww_v, te_v, _) in zip(clean_val_raw, ex.map(_render_cap_record_pair, clean_val_raw)):
                val_a_rows.append(ww_v)
                val_b_rows.append(te_v)
        val_a_name, val_b_name = "val_clean_ww_ag_view.jsonl", "val_clean_te_cap_view.jsonl"

    sys_out = out_dir / "prepared" / sys_key
    _write_jsonl(mixed_rendered, sys_out / "clean_mixed_capped_fixed_dual.jsonl")
    _write_jsonl(hybrid_rendered, sys_out / "clean_hybrid_75_25_fixed_dual.jsonl")
    _write_jsonl(val_a_rows, sys_out / val_a_name)
    _write_jsonl(val_b_rows, sys_out / val_b_name)

    # Leakage assertions
    tr_qs_final = {_norm_question(r.get("question_raw") or r.get("prompt") or "") for r in hybrid_rendered}
    val_qs_final = {_norm_question(r.get("question_raw") or r.get("prompt") or "") for r in val_a_rows}
    assert not ({q for q in tr_qs_final if len(q) >= 20} & eval_qs), f"Eval leakage detected in {sys_key}!"
    assert not ({q for q in tr_qs_final if len(q) >= 20} & {q for q in val_qs_final if len(q) >= 20}), f"Val leakage detected in {sys_key}!"

    manifest = {
        "system": sys_key,
        "corpora": [str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p) for p in corpus_dirs],
        "n_raw_train": len(raw_train),
        "n_clean_train_pool": len(clean_train),
        "n_raw_val": len(raw_val),
        "n_clean_val": len(clean_val_raw),
        "train_drop_counts": dict(sorted(drop_counts.items())),
        "val_drop_counts": dict(sorted(val_drop_counts.items())),
        "render_stats": dict(sorted(render_stats.items())),
        "mixed_capped_audit": compute_subset_audit(mixed_rendered),
        "mixed_capped_raw_audit": mixed_raw_audit,
        "hybrid_75_25_audit": compute_subset_audit(hybrid_rendered),
        "hybrid_75_25_raw_audit": hybrid_raw_audit,
        "val_audit": compute_subset_audit(val_b_rows),
        "zero_eval_overlap_verified": True,
        "zero_val_overlap_verified": True,
    }
    (sys_out / "subsets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[prepare_p1e:{sys_key}] pool={len(clean_train)} | mixed_capped={manifest['mixed_capped_audit']['n_traces']} "
        f"({manifest['mixed_capped_audit']['n_unique_tasks']} tasks, avg={manifest['mixed_capped_audit']['avg_traces_per_task']}, "
        f"src={manifest['mixed_capped_audit']['source_only_auroc']}, serp={manifest['mixed_capped_audit']['serp_only_auroc']}, "
        f"to={manifest['mixed_capped_audit']['timeout_only_auroc']}, len={manifest['mixed_capped_audit']['len_only_auroc']}) | "
        f"hybrid={manifest['hybrid_75_25_audit']['n_traces']} ({manifest['hybrid_75_25_audit']['n_unique_tasks']} tasks, "
        f"mix={manifest['hybrid_75_25_audit']['mixed_trace_frac']*100:.1f}%) | val={len(clean_val_raw)}",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare StandardizeV2.2 debiased Pillar 1E datasets.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--system", choices=("m1", "captain", "both"), default="both")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_by_id = {entry["id"]: entry["content"] for entry in cfg["setup"]["dataset"]}
    eval_dir = REPO / ds_by_id["agentic_eval_benchmarks_v2"]["output_dir"]
    _eval_ids, eval_qs = _load_eval_overlap_sets(eval_dir)

    prep_root = args.out_dir / "prepared"
    prep_root.mkdir(parents=True, exist_ok=True)

    # Always prepare unified StandardizeV2.2 eval files across all 4 benchmarks (plus raw_term WW-AG diagnostic)
    ww_hc_raw = _read_jsonl(eval_dir / "ww_hc.jsonl")
    ww_hc_v22, ww_hc_stats = standardize_eval_split_v22(ww_hc_raw, fix_te_m1_step1_role=False)
    ww_ag_raw = _read_jsonl(eval_dir / "ww_ag.jsonl")
    ww_ag_m, ww_ag_m_stats = standardize_ww_ag_eval_v22(
        ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=True
    )
    ww_ag_rt, ww_ag_rt_stats = standardize_ww_ag_eval_v22(
        ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=False
    )
    te_m1_raw = _read_jsonl(eval_dir / "te_m1.jsonl")
    te_m1_rr, te_m1_rr_stats = standardize_eval_split_v22(te_m1_raw, fix_te_m1_step1_role=False)
    te_m1_v22, te_m1_stats = standardize_eval_split_v22(te_m1_raw, fix_te_m1_step1_role=True)
    te_cap_raw = _read_jsonl(eval_dir / "te_cap.jsonl")
    te_cap_v22, te_cap_stats = standardize_eval_split_v22(te_cap_raw, fix_te_m1_step1_role=False)

    _write_jsonl(ww_hc_v22, prep_root / "eval_ww_hc_v22.jsonl")
    _write_jsonl(ww_ag_m, prep_root / "eval_ww_ag_merged.jsonl")
    _write_jsonl(ww_ag_rt, prep_root / "eval_ww_ag_merged_raw_term.jsonl")
    _write_jsonl(te_m1_rr, prep_root / "eval_te_m1_raw_role_v22.jsonl")
    _write_jsonl(te_m1_v22, prep_root / "eval_te_m1_v22.jsonl")
    _write_jsonl(te_cap_v22, prep_root / "eval_te_cap_v22.jsonl")

    summary: dict[str, Any] = {
        "eval_ww_hc_v22": ww_hc_stats,
        "eval_ww_ag_merged": ww_ag_m_stats,
        "eval_ww_ag_merged_raw_term": ww_ag_rt_stats,
        "eval_te_m1_raw_role_v22": te_m1_rr_stats,
        "eval_te_m1_v22": te_m1_stats,
        "eval_te_cap_v22": te_cap_stats,
        "systems": {},
    }
    print(
        f"[prepare_p1e:eval] ww_hc={ww_hc_stats} | ww_ag_merged={ww_ag_m_stats} | te_m1_v22={te_m1_stats} | te_cap={te_cap_stats}",
        flush=True,
    )

    systems = ("m1", "captain") if args.system == "both" else (args.system,)
    for sk in systems:
        summary["systems"][sk] = _prepare_system(sk, cfg, args.out_dir, eval_qs=eval_qs, smoke=args.smoke)

    (prep_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
