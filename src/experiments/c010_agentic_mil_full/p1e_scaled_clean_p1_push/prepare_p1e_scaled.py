"""Standalone CPU builder for scaled clean balanced Pillar 1E datasets (`prepared_scaled/`).

Zero edits to live `prepare_p1e.py`, `train_p1e.py`, `pooling_p1e.py`, or `prepared/`.

Inputs
    --config     resolved YAML config (`scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/config_scaled.yaml`)
    --out-dir    experiment output root (`assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push`)
    --system     captain | m1 | both

Outputs
    <out>/prepared_scaled/<sys>/clean_hybrid_75_25_fixed_dual.jsonl   C009-style clean balanced scaled dataset
    <out>/prepared_scaled/<sys>/val_clean_{ww_ag_view,te_cap_view}.jsonl (or M1 views)
    <out>/prepared_scaled/<sys>/subsets_manifest.json
    <out>/prepared_scaled/{eval_ww_ag_merged.jsonl,eval_ww_ag_merged_noterm.jsonl,eval_te_m1_v22.jsonl}
"""

from __future__ import annotations

import argparse
import bisect
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.prepare_p1e import (  # noqa: E402
    _assign_fixed_dual_view_rows,
    _load_and_dedup_corpora,
    _load_eval_overlap_sets,
    _norm_question,
    _pair_bucket_1to1_length_matched,
    _read_jsonl,
    _render_cap_record_pair,
    _render_m1_record_pair,
    _task_key,
    _write_jsonl,
    compute_subset_audit,
)
from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.standardize_v22 import (  # noqa: E402
    classify_m1_serp_engine,
    is_captain_clean_eligible,
    is_infra_crash_trace,
    is_m1_timeout_rescue,
    standardize_eval_split_v22,
    standardize_ww_ag_eval_v22,
)


def _build_ranked_pairs_in_bucket(
    bucket_rows: Sequence[dict[str, Any]],
    *,
    meta_map: dict[int, tuple[int, int]],
    rng: random.Random,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Form 1-to-1 length-matched (pass, fail) pairs prioritizing mixed tasks and lower per-task rank."""
    passes = [r for r in bucket_rows if int(r["outcome_y"]) == 1]
    fails = [r for r in bucket_rows if int(r["outcome_y"]) == 0]
    k = min(len(passes), len(fails))
    if k == 0:
        return []

    rng.shuffle(passes)
    rng.shuffle(fails)
    passes.sort(key=lambda r: meta_map[id(r)])
    fails.sort(key=lambda r: meta_map[id(r)])

    pass_is_small = len(passes) <= len(fails)
    chosen_small = passes[:k] if pass_is_small else fails[:k]
    large_pool = list(fails if pass_is_small else passes)

    rng.shuffle(large_pool)
    large_pool.sort(key=lambda r: (int(r.get("n_steps") or len(r.get("steps") or [])), meta_map[id(r)]))
    keys = [int(r.get("n_steps") or len(r.get("steps") or [])) for r in large_pool]

    small_ordered = sorted(
        chosen_small,
        key=lambda r: int(r.get("n_steps") or len(r.get("steps") or [])),
        reverse=True,
    )
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for s_row in small_ordered:
        if not large_pool:
            break
        tl = int(s_row.get("n_steps") or len(s_row.get("steps") or []))
        pos = bisect.bisect_left(keys, tl)
        best_i = min(
            range(max(0, pos - 4), min(len(large_pool), pos + 5)),
            key=lambda i: (abs(keys[i] - tl), meta_map[id(large_pool[i])]),
        )
        l_row = large_pool.pop(best_i)
        keys.pop(best_i)
        pairs.append((s_row, l_row) if pass_is_small else (l_row, s_row))

    def _pair_rank(pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple[int, int, int, int]:
        mp, mf = meta_map[id(pair[0])], meta_map[id(pair[1])]
        return (max(mp[0], mf[0]), min(mp[0], mf[0]), max(mp[1], mf[1]), min(mp[1], mf[1]))

    pairs.sort(key=_pair_rank)
    return pairs


def _select_proportional_pairs(
    pairs_by_bucket: dict[Any, list[tuple[dict[str, Any], dict[str, Any]]]],
    need_pairs: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Proportionally select exact `need_pairs` across buckets via largest-remainder allocation."""
    total_avail = sum(len(v) for v in pairs_by_bucket.values())
    if total_avail < need_pairs:
        raise ValueError(f"Insufficient clean pairs to reach target: need {need_pairs}, have {total_avail}")
    if need_pairs == 0:
        return []
    if total_avail == need_pairs:
        return [p for bk in sorted(pairs_by_bucket.keys()) for p in pairs_by_bucket[bk]]

    exact = {bk: len(v) * need_pairs / float(total_avail) for bk, v in pairs_by_bucket.items()}
    alloc = {bk: int(math.floor(exact[bk])) for bk in pairs_by_bucket}
    rem = need_pairs - sum(alloc.values())
    order = sorted(
        [bk for bk, v in pairs_by_bucket.items() if alloc[bk] < len(v)],
        key=lambda bk: (-(exact[bk] - alloc[bk]), bk),
    )
    for bk in order[:rem]:
        alloc[bk] += 1
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for bk in sorted(pairs_by_bucket.keys()):
        out.extend(pairs_by_bucket[bk][: alloc[bk]])
    return out


def build_clean_balanced_scaled_subset(
    clean_rows: Sequence[dict[str, Any]],
    *,
    system: str,
    cap_per_class_per_task: int = 4,
    target_total: int | None = None,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build C009-style bucketed 1-to-1 length-matched balanced subset prioritizing mixed tasks.

    When `target_total` is None: pairs strictly inside every (source, [serp_bucket,] is_timeout) bucket.
    When `target_total` is set (must be even): uses non-timeout traces with Stage 1 strict
    (source, [serp_bucket,] 0) pairing; if Stage 1 >= target_total/2, downsamples proportionally across
    buckets keeping mixed tasks and round-robin unique tasks first; if Stage 1 < target_total/2, keeps
    all Stage 1 pairs and tops up the remaining pairs strictly inside `serp_bucket` (0 timeouts).
    """
    rng = random.Random(seed)
    source_rows = [r for r in clean_rows if not bool(r.get("is_timeout"))] if target_total is not None else list(clean_rows)
    by_task: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in source_rows:
        by_task[_task_key(r)][int(r["outcome_y"])] += 1
    mixed_tids = {t for t, (nf, np_) in by_task.items() if nf > 0 and np_ > 0}

    def _bucket_key(r: dict[str, Any]) -> tuple[Any, ...]:
        src = str(r.get("source") or "unknown").strip().lower()
        to = int(bool(r.get("is_timeout")))
        if system == "m1":
            sb = str(r.get("serp_bucket") or classify_m1_serp_engine(r.get("steps") or []))
            return (src, sb, to)
        return (src, to)

    # Enforce cap_per_class_per_task globally per (task_key, outcome_y) BEFORE bucketing
    # so multi-SERP M1 tasks can never exceed the cap across separate SERP buckets.
    by_tk_y: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in source_rows:
        by_tk_y[(_task_key(r), int(r["outcome_y"]))].append(r)
    capped_rows: list[dict[str, Any]] = []
    meta_map: dict[int, tuple[int, int]] = {}
    for key in sorted(by_tk_y.keys()):
        lst = list(by_tk_y[key])
        rng.shuffle(lst)
        kept = lst[:cap_per_class_per_task]
        is_mix = 0 if key[0] in mixed_tids else 1
        for rr_rank, row in enumerate(kept):
            meta_map[id(row)] = (is_mix, rr_rank)
            capped_rows.append(row)

    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in capped_rows:
        buckets[_bucket_key(r)].append(r)

    if target_total is None:
        chosen: list[dict[str, Any]] = []
        for bk in sorted(buckets.keys()):
            chosen.extend(
                _pair_bucket_1to1_length_matched(
                    buckets[bk],
                    rng=rng,
                    max_per_task=None,
                    prefer_mixed=True,
                    mixed_tids=mixed_tids,
                )
            )
        rng.shuffle(chosen)
        return chosen, compute_subset_audit(chosen)

    if target_total <= 0 or target_total % 2 != 0:
        raise ValueError(f"target_total must be a positive even integer, got {target_total}")
    target_pairs = target_total // 2

    s1_pairs_by_bk: dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any]]]] = {
        bk: _build_ranked_pairs_in_bucket(buckets[bk], meta_map=meta_map, rng=rng)
        for bk in sorted(buckets.keys())
    }
    total_s1 = sum(len(v) for v in s1_pairs_by_bk.values())
    if total_s1 >= target_pairs:
        selected_pairs = _select_proportional_pairs(s1_pairs_by_bk, target_pairs)
    else:
        selected_pairs = [p for bk in sorted(s1_pairs_by_bk.keys()) for p in s1_pairs_by_bk[bk]]
        used_obj_ids = {id(x) for pair in selected_pairs for x in pair}
        rem_rows = [r for r in capped_rows if id(r) not in used_obj_ids]
        need_s2 = target_pairs - len(selected_pairs)

        s2_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in rem_rows:
            sb = str(r.get("serp_bucket") or classify_m1_serp_engine(r.get("steps") or [])) if system == "m1" else "all"
            s2_buckets[sb].append(r)
        s2_pairs_by_bk = {
            bk: _build_ranked_pairs_in_bucket(s2_buckets[bk], meta_map=meta_map, rng=rng)
            for bk in sorted(s2_buckets.keys())
        }
        selected_pairs.extend(_select_proportional_pairs(s2_pairs_by_bk, need_s2))

    chosen_exact = [x for pair in selected_pairs for x in pair]
    assert len(chosen_exact) == target_total, f"Expected {target_total}, got {len(chosen_exact)}"
    rng.shuffle(chosen_exact)
    return chosen_exact, compute_subset_audit(chosen_exact)


def build_clean_disjoint_val_and_train(
    clean_train_pool: Sequence[dict[str, Any]],
    clean_val_pool: Sequence[dict[str, Any]],
    *,
    system: str,
    train_cap: int = 8,
    train_target: int | None = 4000,
    val_cap: int = 3,
    val_target: int = 440,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Build strictly task-disjoint, zero-timeout balanced validation (val_target) and train (train_target) sets."""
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

    orig_val_mixed = sorted(tk for tk in orig_val_tids if tk in by_task and _is_mixed(by_task[tk]))
    other_small_mixed = [tk for tk in sorted(by_task.keys()) if tk not in orig_val_tids and _is_mixed(by_task[tk]) and len(by_task[tk]) <= 6]
    other_large_mixed = [tk for tk in sorted(by_task.keys()) if tk not in orig_val_tids and _is_mixed(by_task[tk]) and len(by_task[tk]) > 6]
    rng.shuffle(other_small_mixed)
    rng.shuffle(other_large_mixed)
    ordered_val_tasks = orig_val_mixed + other_small_mixed + other_large_mixed

    cand_val_rows: list[dict[str, Any]] = []
    idx_ptr = 0
    # Start with all orig_val_mixed tasks, then top up in small batches until Stage 1 exact pairing >= val_target + 60
    init_n = len(orig_val_mixed)
    for tk in ordered_val_tasks[:init_n]:
        cand_val_rows.extend(by_task[tk])
    idx_ptr = init_n

    def _stage1_avail(rows_c: Sequence[dict[str, Any]]) -> int:
        if not rows_c:
            return 0
        _, au = build_clean_balanced_scaled_subset(
            rows_c, system=system, cap_per_class_per_task=val_cap, target_total=None, seed=seed + 17
        )
        return int(au.get("n_traces", 0))

    margin = max(4, min(20, val_target // 10))
    step_t = 4 if val_target >= 200 else 1
    while idx_ptr < len(ordered_val_tasks) and _stage1_avail(cand_val_rows) < (val_target + margin):
        batch_tks = ordered_val_tasks[idx_ptr : idx_ptr + step_t]
        for tk in batch_tks:
            cand_val_rows.extend(by_task[tk])
        idx_ptr += len(batch_tks)

    val_chosen, val_raw_audit = build_clean_balanced_scaled_subset(
        cand_val_rows,
        system=system,
        cap_per_class_per_task=val_cap,
        target_total=val_target,
        seed=seed + 17,
    )
    final_val_tids = {_task_key(r) for r in val_chosen}
    final_val_qs = {
        _norm_question(r.get("question_raw") or r.get("prompt") or "")
        for r in val_chosen
        if len(_norm_question(r.get("question_raw") or r.get("prompt") or "")) >= 20
    }
    rem_train_pool = [
        r
        for r in all_non_to
        if _task_key(r) not in final_val_tids
        and _norm_question(r.get("question_raw") or r.get("prompt") or "") not in final_val_qs
    ]
    train_chosen, train_raw_audit = build_clean_balanced_scaled_subset(
        rem_train_pool,
        system=system,
        cap_per_class_per_task=train_cap,
        target_total=train_target,
        seed=seed,
    )
    assert not ({_task_key(r) for r in train_chosen} & final_val_tids), "Task overlap between train and val!"
    return train_chosen, train_raw_audit, val_chosen, val_raw_audit


def _prepare_scaled_system(
    sys_key: str,
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    eval_qs: set[str],
    prep_subdir: str = "prepared_scaled",
) -> dict[str, Any]:
    params = cfg["params"]
    syn_root = REPO / str(params["synthetic_repo_root"])
    corpus_dirs = [REPO / str(p) for p in params["corpus_dirs_by_system"][sys_key]]
    raw_fvd = params.get("frozen_val_dir")
    frozen_val_dir = (REPO / str(raw_fvd) / sys_key) if raw_fvd else None
    exclude_sources = {str(s).strip().lower() for s in params.get("exclude_sources", ["tablebench", "da_code", "math"])}
    cap_by_sys = params.get("cap_per_class_by_system") or {}
    cap_per_cls = int(cap_by_sys.get(sys_key, params.get("cap_per_class_per_task", 4)))
    raw_target = params.get("target_total")
    target_total = int(raw_target) if raw_target is not None else None
    raw_val_target = params.get("val_target_total")
    val_target_total = int(raw_val_target) if raw_val_target is not None else None
    val_cap_per_cls = int(params.get("val_cap_per_class_per_task", 3))
    seed = int(params.get("prepare_seed", 20261229))
    n_workers = min(4, int(params.get("cpu_workers", 4)))

    raw_train = _load_and_dedup_corpora(corpus_dirs, "train.jsonl")
    if frozen_val_dir is not None:
        fv_src = frozen_val_dir / ("val_clean_te_m1_view.jsonl" if sys_key == "m1" else "val_clean_te_cap_view.jsonl")
        frozen_val_rows = _read_jsonl(fv_src) if fv_src.is_file() else []
        frozen_val_tids = {_task_key(r) for r in frozen_val_rows}
        frozen_val_qs = {
            _norm_question(r.get("question_raw") or r.get("prompt") or "")
            for r in frozen_val_rows
            if len(_norm_question(r.get("question_raw") or r.get("prompt") or "")) >= 20
        }
        frozen_val_base_ids = {str(r["id"]).split("::")[0] for r in frozen_val_rows}
        raw_val_all = _load_and_dedup_corpora(corpus_dirs, "val_mixed_clean.jsonl")
        raw_val = [r for r in raw_val_all if str(r["id"]).split("::")[0] in frozen_val_base_ids]
        if not raw_val:
            raw_val = raw_val_all
    else:
        frozen_val_tids = set()
        frozen_val_qs = set()
        raw_val = _load_and_dedup_corpora(corpus_dirs if val_target_total is not None else [corpus_dirs[0]], "val_mixed_clean.jsonl")
        if not raw_val:
            raw_val = _load_and_dedup_corpora(corpus_dirs, "val_mixed_clean.jsonl")
    all_val_tids = frozen_val_tids | {_task_key(r) for r in raw_val}
    all_val_qs = frozen_val_qs | {
        _norm_question(r.get("question_raw") or r.get("prompt") or "")
        for r in raw_val
        if len(_norm_question(r.get("question_raw") or r.get("prompt") or "")) >= 20
    }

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
        if val_target_total is None and (_task_key(r) in all_val_tids or (len(nq) >= 20 and nq in all_val_qs)):
            drop_counts["frozen_val_overlap"] += 1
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

    clean_val_raw: list[dict[str, Any]] = []
    val_drop_counts: collections.Counter[str] = collections.Counter()
    for r in raw_val:
        src = str(r.get("source") or "unknown").strip().lower()
        if src in exclude_sources:
            val_drop_counts[f"excl_src_{src}"] += 1
            continue
        nq = _norm_question(r.get("question_raw") or r.get("prompt") or "")
        if len(nq) >= 20 and nq in eval_qs:
            val_drop_counts["eval_question_overlap"] += 1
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

    if val_target_total is not None:
        scaled_raw, scaled_raw_audit, clean_val_selected, _ = build_clean_disjoint_val_and_train(
            clean_train,
            clean_val_raw,
            system=sys_key,
            train_cap=cap_per_cls,
            train_target=target_total,
            val_cap=val_cap_per_cls,
            val_target=val_target_total,
            seed=seed,
        )
    else:
        clean_val_selected = clean_val_raw
        scaled_raw, scaled_raw_audit = build_clean_balanced_scaled_subset(
            clean_train,
            system=sys_key,
            cap_per_class_per_task=cap_per_cls,
            target_total=target_total,
            seed=seed,
        )

    view_a, view_b = ("ww_hc_view", "te_m1_view_v22") if sys_key == "m1" else ("ww_ag_view_merged", "te_cap_view")
    val_a_name, val_b_name = (
        ("val_clean_ww_hc_view.jsonl", "val_clean_te_m1_view_v22.jsonl")
        if sys_key == "m1"
        else ("val_clean_ww_ag_view.jsonl", "val_clean_te_cap_view.jsonl")
    )
    t_view_map = _assign_fixed_dual_view_rows(scaled_raw, view_a, view_b)

    sys_out = out_dir / prep_subdir / sys_key
    # Reuse already-rendered revised StandardizeV2.2 records in sys_out by (base_id, view) for fast incremental rebuilds
    render_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for cfn in ("clean_hybrid_75_25_fixed_dual.jsonl", val_a_name, val_b_name):
        cfp = sys_out / cfn
        if cfp.is_file():
            for row_c in _read_jsonl(cfp):
                bid = str(row_c.get("id") or "").split("::")[0]
                vname = str(row_c.get("view") or "")
                if bid and vname:
                    render_cache[(bid, vname)] = row_c

    render_stats: collections.Counter[str] = collections.Counter()
    rendered_train: list[dict[str, Any]] = []
    if sys_key == "m1":
        m1_slots: list[dict[str, Any] | None] = [None] * len(scaled_raw)
        uncached_idx: list[int] = []
        uncached_tasks: list[tuple[dict[str, Any], Path, bool, bool]] = []
        for idx, r in enumerate(scaled_raw):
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
        cap_slots: list[dict[str, Any] | None] = [None] * len(scaled_raw)
        uncached_idx = []
        uncached_cap: list[dict[str, Any]] = []
        for idx, r in enumerate(scaled_raw):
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

    val_a_slots: list[dict[str, Any] | None] = [None] * len(clean_val_selected)
    val_b_slots: list[dict[str, Any] | None] = [None] * len(clean_val_selected)
    if sys_key == "m1":
        unc_vi: list[int] = []
        unc_vt: list[tuple[dict[str, Any], Path, bool, bool]] = []
        for idx, r in enumerate(clean_val_selected):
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
        for idx, r in enumerate(clean_val_selected):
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

    # Reuse train_p1e.py's existing `dataset_kind: hybrid_75_25` loader cleanly
    _write_jsonl(rendered_train, sys_out / "clean_hybrid_75_25_fixed_dual.jsonl")
    _write_jsonl(val_a_rows, sys_out / val_a_name)
    _write_jsonl(val_b_rows, sys_out / val_b_name)

    tr_qs_final = {_norm_question(r.get("question_raw") or r.get("prompt") or "") for r in rendered_train}
    val_qs_final = {_norm_question(r.get("question_raw") or r.get("prompt") or "") for r in val_a_rows}
    assert not ({q for q in tr_qs_final if len(q) >= 20} & eval_qs), f"Eval leakage detected in {sys_key}!"
    assert not ({q for q in tr_qs_final if len(q) >= 20} & {q for q in val_qs_final if len(q) >= 20}), f"Val leakage detected in {sys_key}!"

    final_audit = compute_subset_audit(rendered_train)
    val_audit = compute_subset_audit(val_b_rows)
    manifest = {
        "system": sys_key,
        "cap_per_class_per_task": cap_per_cls,
        "target_total": target_total,
        "val_target_total": val_target_total,
        "corpora": [str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p) for p in corpus_dirs],
        "n_raw_train": len(raw_train),
        "n_clean_train_pool": len(clean_train),
        "n_raw_val": len(raw_val),
        "n_clean_val": len(clean_val_selected),
        "train_drop_counts": dict(sorted(drop_counts.items())),
        "val_drop_counts": dict(sorted(val_drop_counts.items())),
        "render_stats": dict(sorted(render_stats.items())),
        "scaled_audit": final_audit,
        "scaled_raw_audit": scaled_raw_audit,
        "val_audit": val_audit,
        "zero_eval_overlap_verified": True,
        "zero_val_overlap_verified": True,
    }
    (sys_out / "subsets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[prepare_p1e_scaled:{sys_key}] pool={len(clean_train)} | N={final_audit['n_traces']} "
        f"({final_audit['n_unique_tasks']} tasks, avg={final_audit['avg_traces_per_task']}, "
        f"mix_tasks={final_audit['n_shared_pass_fail_tasks']}, mix={final_audit['mixed_trace_frac']*100:.1f}%, "
        f"src={final_audit['source_only_auroc']}, serp={final_audit['serp_only_auroc']}, "
        f"to={final_audit['timeout_only_auroc']} {final_audit['timeout_pass_fail']}, len={final_audit['len_only_auroc']}, "
        f"multi_view={final_audit['n_multi_view_tasks']}) | val={val_audit['n_traces']} "
        f"({val_audit['n_pass']}P/{val_audit['n_fail']}F, tasks={val_audit['n_unique_tasks']}, mix={val_audit['mixed_trace_frac']*100:.1f}%, "
        f"src={val_audit['source_only_auroc']}, serp={val_audit['serp_only_auroc']}, to={val_audit['timeout_pass_fail']}, len={val_audit['len_only_auroc']})",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare scaled clean balanced Pillar 1E datasets.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--system", choices=("m1", "captain", "both"), default="captain")
    ap.add_argument("--prep-subdir", default="prepared_scaled")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_by_id = {entry["id"]: entry["content"] for entry in cfg["setup"]["dataset"]}
    eval_dir = REPO / ds_by_id["agentic_eval_benchmarks_v2"]["output_dir"]
    _eval_ids, eval_qs = _load_eval_overlap_sets(eval_dir)

    prep_root = args.out_dir / args.prep_subdir
    prep_root.mkdir(parents=True, exist_ok=True)
    ww_hc_raw = _read_jsonl(eval_dir / "ww_hc.jsonl")
    ww_hc_v22, _ = standardize_eval_split_v22(ww_hc_raw, fix_te_m1_step1_role=False)
    ww_ag_raw = _read_jsonl(eval_dir / "ww_ag.jsonl")
    ww_ag_m, _ = standardize_ww_ag_eval_v22(
        ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=True
    )
    ww_ag_rt, _ = standardize_ww_ag_eval_v22(
        ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=False
    )
    te_m1_raw = _read_jsonl(eval_dir / "te_m1.jsonl")
    te_m1_rr, _ = standardize_eval_split_v22(te_m1_raw, fix_te_m1_step1_role=False)
    te_m1_v22, _ = standardize_eval_split_v22(te_m1_raw, fix_te_m1_step1_role=True)
    te_cap_raw = _read_jsonl(eval_dir / "te_cap.jsonl")
    te_cap_v22, _ = standardize_eval_split_v22(te_cap_raw, fix_te_m1_step1_role=False)

    _write_jsonl(ww_hc_v22, prep_root / "eval_ww_hc_v22.jsonl")
    _write_jsonl(ww_ag_m, prep_root / "eval_ww_ag_merged.jsonl")
    _write_jsonl(ww_ag_rt, prep_root / "eval_ww_ag_merged_raw_term.jsonl")
    _write_jsonl(te_m1_rr, prep_root / "eval_te_m1_raw_role_v22.jsonl")
    _write_jsonl(te_m1_v22, prep_root / "eval_te_m1_v22.jsonl")
    _write_jsonl(te_cap_v22, prep_root / "eval_te_cap_v22.jsonl")

    systems = ("m1", "captain") if args.system == "both" else (args.system,)
    for sk in systems:
        _prepare_scaled_system(sk, cfg, args.out_dir, eval_qs=eval_qs, prep_subdir=args.prep_subdir)


if __name__ == "__main__":
    main()
