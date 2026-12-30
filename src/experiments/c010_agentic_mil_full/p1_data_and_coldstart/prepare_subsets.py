"""CPU subset builder and StandardizeV2 / Captain dual-view pre-renderer for C010 Pillar 1.

Inputs
    --config          resolved YAML config (written by src.utils.config)
    --out-dir         output directory (assets/experiments/c010_agentic_mil_full/p1_data_and_coldstart[/smoke])
    --system          m1 | captain | both (default: both)
    --skip-missing    skip a system whose trajectories-v3 export has not finished writing yet
    --smoke           build tiny deterministic smoke subsets (16 train / 8 val per system)

Outputs
    <out>/prepared/<sys>/strict_mixed_2400[_<view>].jsonl       exact N=2,400 (1,200 pass + 1,200 fail) 100%-paired subset
    <out>/prepared/<sys>/strict_disjoint_2400[_<view>].jsonl    exact N=2,400 (1,200 pass + 1,200 fail) 0%-overlap subset
    <out>/prepared/<sys>/val_mixed_clean[_<view>].jsonl         StandardizeV2 validation split (both views for Captain)
    <out>/prepared/<sys>/subsets_manifest.json                  exact shortcut & task-overlap audit for every subset
"""

from __future__ import annotations

import argparse
import collections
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

from src.utils.outcome_core import binary_auroc  # noqa: E402
from src.utils.standardize_v2 import (  # noqa: E402
    _render_te_output_raw,
    render_captain_dual_views,
    standardize_m1_train_trace,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _source_auroc(rows: Sequence[dict[str, Any]]) -> float:
    """Compute exact source-only prior AUROC (0.500 when every source has equal pass/fail ratio)."""
    if not rows:
        return 0.5
    cnt: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        cnt[str(r.get("source") or "unknown")][int(r["outcome_y"])] += 1
    y = np.asarray([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    scores = np.asarray(
        [cnt[str(r.get("source") or "unknown")][1] / max(1, sum(cnt[str(r.get("source") or "unknown")])) for r in rows],
        dtype=np.float64,
    )
    return float(binary_auroc(y, scores))


def compute_subset_audit(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Verify exact pass/fail balance, task overlap, and surface shortcut AUROCs on a subset."""
    n = len(rows)
    if n == 0:
        return {"n_traces": 0}
    y = np.asarray([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    lens = np.asarray([int(r.get("n_steps") or len(r.get("steps") or [])) for r in rows], dtype=np.float64)
    timeouts = np.asarray([1.0 if r.get("is_timeout") else 0.0 for r in rows], dtype=np.float64)

    by_task: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    by_src: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        yi = int(r["outcome_y"])
        by_task[str(r["task_id"])][yi] += 1
        by_src[str(r.get("source") or "unknown")][yi] += 1

    pass_tasks = {t for t, (nf, np_) in by_task.items() if np_ > 0}
    fail_tasks = {t for t, (nf, np_) in by_task.items() if nf > 0}
    shared_tasks = pass_tasks & fail_tasks
    n_mixed_traces = sum(nf + np_ for t, (nf, np_) in by_task.items() if nf > 0 and np_ > 0)
    exact_equal_pairs = all(nf == np_ for nf, np_ in by_task.values())

    pass_lens = [int(r.get("n_steps") or len(r.get("steps") or [])) for r in rows if int(r["outcome_y"]) == 1]
    fail_lens = [int(r.get("n_steps") or len(r.get("steps") or [])) for r in rows if int(r["outcome_y"]) == 0]

    return {
        "n_traces": n,
        "n_pass": int(np.sum(y == 1)),
        "n_fail": int(np.sum(y == 0)),
        "n_unique_tasks": len(by_task),
        "n_pass_tasks": len(pass_tasks),
        "n_fail_tasks": len(fail_tasks),
        "n_shared_pass_fail_tasks": len(shared_tasks),
        "mixed_trace_frac": round(n_mixed_traces / float(n), 4),
        "exact_equal_per_task_pairs": bool(exact_equal_pairs),
        "med_steps_pass": float(np.median(pass_lens)) if pass_lens else 0.0,
        "med_steps_fail": float(np.median(fail_lens)) if fail_lens else 0.0,
        "len_only_auroc": round(float(binary_auroc(y, lens)), 4),
        "timeout_only_auroc": round(float(binary_auroc(y, timeouts)), 4),
        "source_only_auroc": round(_source_auroc(rows), 4),
        "per_source_fail_pass": {s: [v[0], v[1]] for s, v in sorted(by_src.items())},
    }


def _allocate_proportional_quotas(capacities: dict[str, int], target_total: int) -> dict[str, int]:
    """Allocate integer quotas summing to target_total, proportional to capacities and never exceeding them."""
    total_cap = sum(capacities.values())
    if total_cap < target_total:
        raise ValueError(f"Insufficient capacity ({total_cap}) for target_total={target_total}")
    if target_total == 0:
        return {k: 0 for k in capacities}

    quotas = {k: min(cap, int(cap * target_total // total_cap)) for k, cap in capacities.items()}
    rem = target_total - sum(quotas.values())
    # Distribute remainder by largest fractional part, deterministic tie-break by source key
    order = sorted(
        capacities.keys(),
        key=lambda k: (-(capacities[k] * target_total / float(total_cap) - quotas[k]), k),
    )
    while rem > 0:
        progressed = False
        for k in order:
            if quotas[k] < capacities[k] and rem > 0:
                quotas[k] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def build_strict_mixed_subset(
    rows: Sequence[dict[str, Any]],
    *,
    target_n: int = 2400,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact N=target_n (N/2 pass + N/2 fail) subset with 100% matched same-task pass/fail pairs.

    Matches pairs within each task by (is_timeout, n_steps) and samples round-robin across tasks
    within each source to maximize unique task diversity while maintaining exact source balance.
    """
    if target_n % 2 != 0:
        raise ValueError(f"target_n must be even, got {target_n}")
    target_pairs = target_n // 2
    rng = random.Random(seed)

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(r)

    # Form length/timeout-matched (pass, fail) pairs per mixed task, grouped by source,
    # and keep leftover mixed-task rollouts in case exact 1-to-1 pairs < target_pairs.
    pairs_by_src_task: dict[str, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]] = collections.defaultdict(dict)
    extra_pass_by_src: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    extra_fail_by_src: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for tid in sorted(by_task.keys()):
        t_rows = by_task[tid]
        ps = sorted(
            [r for r in t_rows if int(r["outcome_y"]) == 1],
            key=lambda r: (int(bool(r.get("is_timeout"))), int(r.get("n_steps") or len(r.get("steps") or [])), str(r["id"])),
        )
        fs = sorted(
            [r for r in t_rows if int(r["outcome_y"]) == 0],
            key=lambda r: (int(bool(r.get("is_timeout"))), int(r.get("n_steps") or len(r.get("steps") or [])), str(r["id"])),
        )
        m = min(len(ps), len(fs))
        if m == 0:
            continue
        src = str(t_rows[0].get("source") or "unknown")
        # Spread matched pair indices across the full sorted range; keep unused items as mixed-task top-up pool
        if len(ps) > m:
            idx_p = set(np.linspace(0, len(ps) - 1, m).round().astype(int).tolist())
            while len(idx_p) < m:
                for k in range(len(ps)):
                    if k not in idx_p:
                        idx_p.add(k)
                        if len(idx_p) == m:
                            break
            ps_matched = [ps[i] for i in sorted(idx_p)]
            extra_pass_by_src[src].extend(ps[i] for i in range(len(ps)) if i not in idx_p)
        else:
            ps_matched = ps
        if len(fs) > m:
            idx_f = set(np.linspace(0, len(fs) - 1, m).round().astype(int).tolist())
            while len(idx_f) < m:
                for k in range(len(fs)):
                    if k not in idx_f:
                        idx_f.add(k)
                        if len(idx_f) == m:
                            break
            fs_matched = [fs[i] for i in sorted(idx_f)]
            extra_fail_by_src[src].extend(fs[i] for i in range(len(fs)) if i not in idx_f)
        else:
            fs_matched = fs
        pair_list = list(zip(ps_matched, fs_matched))
        rng.shuffle(pair_list)
        pairs_by_src_task[src][tid] = pair_list

    pair_caps = {src: sum(len(pl) for pl in tmap.values()) for src, tmap in pairs_by_src_task.items()}
    total_pair_cap = sum(pair_caps.values())

    selected: list[dict[str, Any]] = []
    if total_pair_cap >= target_pairs:
        quotas = _allocate_proportional_quotas(pair_caps, target_pairs)
        for src in sorted(quotas.keys()):
            q = quotas[src]
            tids = sorted(pairs_by_src_task[src].keys())
            rng.shuffle(tids)
            taken = 0
            round_idx = 0
            while taken < q:
                progressed = False
                for tid in tids:
                    pl = pairs_by_src_task[src][tid]
                    if round_idx < len(pl):
                        p_row, f_row = pl[round_idx]
                        selected.append(p_row)
                        selected.append(f_row)
                        taken += 1
                        progressed = True
                        if taken >= q:
                            break
                if not progressed:
                    break
                round_idx += 1
    else:
        # Take ALL exact 1-to-1 matched pairs first, then top up remaining (target_pairs - total_pair_cap)
        # strictly from leftover rollouts of those same mixed tasks, keeping exact source balance.
        for src in sorted(pairs_by_src_task.keys()):
            for tid in sorted(pairs_by_src_task[src].keys()):
                for p_row, f_row in pairs_by_src_task[src][tid]:
                    selected.append(p_row)
                    selected.append(f_row)
        need = target_pairs - total_pair_cap
        extra_caps = {
            src: min(len(extra_pass_by_src[src]), len(extra_fail_by_src[src]))
            for src in sorted(pairs_by_src_task.keys())
        }
        extra_quotas = _allocate_proportional_quotas(extra_caps, need)
        for src in sorted(extra_quotas.keys()):
            eq = extra_quotas[src]
            if eq == 0:
                continue
            ep = sorted(
                extra_pass_by_src[src],
                key=lambda r: (int(bool(r.get("is_timeout"))), int(r.get("n_steps") or len(r.get("steps") or [])), str(r["id"])),
            )
            ef = sorted(
                extra_fail_by_src[src],
                key=lambda r: (int(bool(r.get("is_timeout"))), int(r.get("n_steps") or len(r.get("steps") or [])), str(r["id"])),
            )
            for pool_arr in (ep, ef):
                idxs = np.linspace(0, len(pool_arr) - 1, eq).round().astype(int).tolist()
                seen_i: set[int] = set()
                for idx in idxs:
                    while idx in seen_i and idx + 1 < len(pool_arr):
                        idx += 1
                    if idx not in seen_i:
                        seen_i.add(idx)
                        selected.append(pool_arr[idx])
                if len(seen_i) < eq:
                    for idx in range(len(pool_arr)):
                        if idx not in seen_i:
                            seen_i.add(idx)
                            selected.append(pool_arr[idx])
                            if len(seen_i) == eq:
                                break

    audit = compute_subset_audit(selected)
    assert audit["n_traces"] == target_n, f"Strict-mixed size mismatch: {audit['n_traces']} != {target_n}"
    assert audit["n_pass"] == target_pairs and audit["n_fail"] == target_pairs
    assert audit["mixed_trace_frac"] == 1.0, f"Strict-mixed must have 100% mixed traces, got {audit['mixed_trace_frac']}"
    return selected, audit


def _select_matched_side_traces(
    pass_cands: Sequence[tuple[int, dict[str, Any]]],
    fail_cands: Sequence[tuple[int, dict[str, Any]]],
    quota: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select `quota` pass and `quota` fail traces via greedy 1-to-1 (is_timeout, n_steps) matching,
    preferring mixed-origin tasks (tier=0) so strict-disjoint maintains len_only_auroc ≈ 0.50 and timeout_only_auroc ≈ 0.50."""
    if quota <= 0:
        return [], []
    p_pool = list(pass_cands)
    f_pool = list(fail_cands)

    # Sort the smaller side first (tier=0 first, then timeout, then length) and match nearest partner on the larger side
    def _n_steps(r: dict[str, Any]) -> int:
        return int(r.get("n_steps") or len(r.get("steps") or []))

    def _is_to(r: dict[str, Any]) -> int:
        return int(bool(r.get("is_timeout")))

    # Compute all candidate pair costs greedily: prioritize matching timeout, minimizing |len_p - len_f|,
    # and softly preferring mixed-origin tasks (tier=0).
    # Fast O(quota * |pool|) greedy bipartite matching per source (each source pool is <= ~500 items).
    p_avail = list(p_pool)
    f_avail = list(f_pool)
    chosen_p: list[dict[str, Any]] = []
    chosen_f: list[dict[str, Any]] = []

    # Sort both pools deterministically by (tier, is_timeout, n_steps, id)
    p_avail.sort(key=lambda x: (x[0], _is_to(x[1]), _n_steps(x[1]), str(x[1]["id"])))
    f_avail.sort(key=lambda x: (x[0], _is_to(x[1]), _n_steps(x[1]), str(x[1]["id"])))

    # Anchor on whichever side has fewer total candidates (all or spread across sorted pool),
    # and greedily pick the closest (timeout, n_steps, tier) partner from the larger side.
    if len(p_avail) <= len(f_avail):
        anchors, partners, swapped = p_avail, f_avail, False
    else:
        anchors, partners, swapped = f_avail, p_avail, True

    # Spread anchors across tier=0 first, then tier=1 if needed
    a_t0 = [x for x in anchors if x[0] == 0]
    a_t1 = [x for x in anchors if x[0] == 1]

    def _spread_pick(arr: list[tuple[int, dict[str, Any]]], k: int) -> list[tuple[int, dict[str, Any]]]:
        if k <= 0:
            return []
        if k >= len(arr):
            return list(arr)
        idxs = np.linspace(0, len(arr) - 1, k).round().astype(int).tolist()
        seen: set[int] = set()
        out: list[tuple[int, dict[str, Any]]] = []
        for idx in idxs:
            while idx in seen and idx + 1 < len(arr):
                idx += 1
            if idx not in seen:
                seen.add(idx)
                out.append(arr[idx])
        if len(out) < k:
            for idx in range(len(arr)):
                if idx not in seen:
                    seen.add(idx)
                    out.append(arr[idx])
                    if len(out) == k:
                        break
        return out

    picked_anchors = _spread_pick(a_t0, min(quota, len(a_t0)))
    if len(picked_anchors) < quota:
        picked_anchors.extend(_spread_pick(a_t1, quota - len(picked_anchors)))

    # Match each picked anchor to its nearest unused partner in (timeout mismatch, |len diff|, partner tier)
    rem_partners = list(partners)
    for _, anc_r in picked_anchors:
        a_to = _is_to(anc_r)
        a_len = _n_steps(anc_r)
        best_j = min(
            range(len(rem_partners)),
            key=lambda j: (
                abs(_is_to(rem_partners[j][1]) - a_to) * 1000
                + abs(_n_steps(rem_partners[j][1]) - a_len) * 10
                + rem_partners[j][0] * 3
            ),
        )
        _, par_r = rem_partners.pop(best_j)
        if swapped:
            chosen_f.append(anc_r)
            chosen_p.append(par_r)
        else:
            chosen_p.append(anc_r)
            chosen_f.append(par_r)

    return chosen_p, chosen_f


def build_strict_disjoint_subset(
    rows: Sequence[dict[str, Any]],
    *,
    target_n: int = 2400,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact N=target_n (N/2 pass + N/2 fail) subset with ZERO shared tasks between pass and fail.

    Within each source, mixed tasks are partitioned 50/50 into pass-only vs fail-only halves first
    (minimizing task-difficulty shift), and non-mixed pass-only / fail-only tasks are assigned to their
    natural side as top-ups, maintaining exact source_only_auroc == 0.500 and matched step lengths.
    """
    if target_n % 2 != 0:
        raise ValueError(f"target_n must be even, got {target_n}")
    target_half = target_n // 2
    rng = random.Random(seed)

    by_src_task: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        src = str(r.get("source") or "unknown")
        by_src_task[src][str(r["task_id"])].append(r)

    cand_pass_by_src: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    cand_fail_by_src: dict[str, list[tuple[int, dict[str, Any]]]] = {}

    for src in sorted(by_src_task.keys()):
        tmap = by_src_task[src]
        mixed_tids: list[str] = []
        p_only_tids: list[str] = []
        f_only_tids: list[str] = []
        for tid in sorted(tmap.keys()):
            ys = {int(r["outcome_y"]) for r in tmap[tid]}
            if ys == {0, 1}:
                mixed_tids.append(tid)
            elif ys == {1}:
                p_only_tids.append(tid)
            elif ys == {0}:
                f_only_tids.append(tid)

        rng.shuffle(mixed_tids)
        p_cands: list[tuple[int, dict[str, Any]]] = []
        f_cands: list[tuple[int, dict[str, Any]]] = []

        # 1. Split exactly-balanced mixed tasks (n_p == n_f) 50/50 with zero difficulty bias
        eq_tids = [t for t in mixed_tids if sum(r["outcome_y"] == 1 for r in tmap[t]) == sum(r["outcome_y"] == 0 for r in tmap[t])]
        neq_tids = [t for t in mixed_tids if t not in set(eq_tids)]
        eq_tids.sort(key=lambda tid: -len(tmap[tid]))
        for tid in eq_tids:
            ps = [r for r in tmap[tid] if int(r["outcome_y"]) == 1]
            fs = [r for r in tmap[tid] if int(r["outcome_y"]) == 0]
            if len(p_cands) <= len(f_cands):
                p_cands.extend((0, r) for r in ps)
            else:
                f_cands.extend((0, r) for r in fs)

        # 2. Assign imbalanced mixed tasks (n_p != n_f) to maximize disjoint capacity without throwing away the majority side
        for tid in neq_tids:
            ps = [r for r in tmap[tid] if int(r["outcome_y"]) == 1]
            fs = [r for r in tmap[tid] if int(r["outcome_y"]) == 0]
            if len(ps) > len(fs):
                p_cands.extend((0, r) for r in ps)
            else:
                f_cands.extend((0, r) for r in fs)

        for tid in p_only_tids:
            p_cands.extend((1, r) for r in tmap[tid])
        for tid in f_only_tids:
            f_cands.extend((1, r) for r in tmap[tid])

        cand_pass_by_src[src] = p_cands
        cand_fail_by_src[src] = f_cands

    capacities = {src: min(len(cand_pass_by_src[src]), len(cand_fail_by_src[src])) for src in sorted(by_src_task.keys())}
    quotas = _allocate_proportional_quotas(capacities, target_half)

    selected: list[dict[str, Any]] = []
    for src in sorted(quotas.keys()):
        q = quotas[src]
        if q == 0:
            continue
        chosen_p, chosen_f = _select_matched_side_traces(cand_pass_by_src[src], cand_fail_by_src[src], q)
        selected.extend(chosen_p)
        selected.extend(chosen_f)

    audit = compute_subset_audit(selected)
    assert audit["n_traces"] == target_n, f"Strict-disjoint size mismatch: {audit['n_traces']} != {target_n}"
    assert audit["n_pass"] == target_half and audit["n_fail"] == target_half
    assert audit["n_shared_pass_fail_tasks"] == 0, f"Leakage! Shared tasks: {audit['n_shared_pass_fail_tasks']}"
    return selected, audit


_K_DIR_RE = re.compile(r"/k\d+/llm_calls/?$")


def resolve_captain_k0_step(
    record: dict[str, Any],
    synthetic_repo_root: Path,
    cache: dict[str, dict[str, Any] | None],
) -> dict[str, Any] | None:
    """Resolve and cache the k=0 Step-0 Orchestrator team-assemble JSON step for a Captain task."""
    tid = str(record["task_id"])
    if tid in cache:
        return cache[tid]
    raw_dir = str(record.get("raw_llm_calls_dir") or "").strip()
    if not raw_dir:
        cache[tid] = None
        return None
    k0_rel = _K_DIR_RE.sub("/k0/llm_calls", raw_dir)
    k0_dir = Path(k0_rel) if Path(k0_rel).is_absolute() else (synthetic_repo_root / k0_rel)
    if not k0_dir.is_dir():
        cache[tid] = None
        return None
    call_files = sorted(k0_dir.glob("*.json"))
    if not call_files:
        cache[tid] = None
        return None
    doc = json.loads(call_files[0].read_text(encoding="utf-8"))
    body = _render_te_output_raw(doc).strip()
    if body.startswith("```json") or body.startswith("{"):
        cache[tid] = {"agent": "Orchestrator", "content": body}
    else:
        cache[tid] = None
    return cache[tid]


def prerender_split_records(
    rows: Sequence[dict[str, Any]],
    *,
    system: str,
    synthetic_repo_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Apply StandardizeV2 to M1 records or pre-render aligned (ww_ag_view, te_cap_view) pairs for Captain."""
    stats: dict[str, int] = collections.Counter()
    if system == "magentic_one":
        out = [standardize_m1_train_trace(r) for r in rows]
        stats["n_rendered"] = len(out)
        return {"standard": out}, dict(stats)

    if system != "captain_agent":
        raise ValueError(f"Unknown system: {system}")

    from concurrent.futures import ThreadPoolExecutor

    k0_cache: dict[str, dict[str, Any] | None] = {}
    # Pre-resolve unique k0 Step-0 team-assemble steps only for legacy records lacking self-contained te_cap_steps
    for r in rows:
        if not r.get("te_cap_steps") and int(r.get("k", 0)) >= 1:
            resolve_captain_k0_step(r, synthetic_repo_root, k0_cache)

    def _render_one(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool, bool, bool]:
        from_field = bool(r.get("te_cap_steps"))
        if from_field:
            views = render_captain_dual_views(r)
            ww = views["ww_ag_view"]
            if "te_cap_view" in views:
                return ww, views["te_cap_view"], True, False, True
        raw_dir = str(r.get("raw_llm_calls_dir") or "").strip()
        lc_dir = (
            Path(raw_dir)
            if (raw_dir and Path(raw_dir).is_absolute())
            else (synthetic_repo_root / raw_dir if raw_dir else None)
        )
        k0_step = k0_cache.get(str(r["task_id"])) if int(r.get("k", 0)) >= 1 else None
        views = render_captain_dual_views(r, llm_calls_dir=lc_dir, k0_team_assemble_step=k0_step)
        ww = views["ww_ag_view"]
        if "te_cap_view" in views:
            return ww, views["te_cap_view"], True, bool(int(r.get("k", 0)) >= 1 and k0_step is not None), False
        fallback = dict(ww)
        fallback["view"] = "ww_ag_fallback"
        return ww, fallback, False, False, False

    ww_rows: list[dict[str, Any]] = []
    te_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for ww, te, ok, prep, from_field in ex.map(_render_one, rows):
            ww_rows.append(ww)
            te_rows.append(te)
            if ok:
                stats["te_cap_view_ok"] += 1
                if from_field:
                    stats["te_cap_from_field"] += 1
                if prep:
                    stats["te_cap_k0_prepended"] += 1
            else:
                stats["te_cap_view_fallback"] += 1
    stats["n_rendered"] = len(rows)
    return {"ww_ag_view": ww_rows, "te_cap_view": te_rows}, dict(stats)


def prepare_one_system(
    ds_cfg: dict[str, Any],
    *,
    sys_key: str,
    out_dir: Path,
    target_n: int,
    seed: int,
    smoke: bool = False,
) -> dict[str, Any]:
    train_path = REPO / ds_cfg["train_jsonl"]
    val_path = REPO / ds_cfg["val_jsonl"]
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Missing trajectories-v3 export for {sys_key}: {train_path} / {val_path}")

    synthetic_repo_root = (REPO / ds_cfg["synthetic_repo_root"]).resolve()
    system = str(ds_cfg["system"])
    train_rows = _read_jsonl(train_path)
    val_rows = _read_jsonl(val_path)

    eff_n = 16 if smoke else int(target_n)
    if smoke:
        # Keep first 8 val rows (4 pass + 4 fail from mixed tasks)
        v_by_t: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in val_rows:
            v_by_t[str(r["task_id"])].append(r)
        smoke_val: list[dict[str, Any]] = []
        for tid in sorted(v_by_t.keys()):
            ps = [r for r in v_by_t[tid] if int(r["outcome_y"]) == 1]
            fs = [r for r in v_by_t[tid] if int(r["outcome_y"]) == 0]
            if ps and fs:
                smoke_val.extend([ps[0], fs[0]])
            if len(smoke_val) >= 8:
                break
        val_rows = smoke_val

    mixed_rows, mixed_audit = build_strict_mixed_subset(train_rows, target_n=eff_n, seed=seed)
    disjoint_rows, disjoint_audit = build_strict_disjoint_subset(train_rows, target_n=eff_n, seed=seed)
    val_audit = compute_subset_audit(val_rows)

    sys_dir = out_dir / "prepared" / sys_key
    sys_dir.mkdir(parents=True, exist_ok=True)

    render_stats: dict[str, Any] = {}
    for split_name, split_rows in (
        ("strict_mixed_2400", mixed_rows),
        ("strict_disjoint_2400", disjoint_rows),
        ("val_mixed_clean", val_rows),
    ):
        rendered_views, rstats = prerender_split_records(
            split_rows, system=system, synthetic_repo_root=synthetic_repo_root
        )
        render_stats[split_name] = rstats
        for view_name, vrows in rendered_views.items():
            suffix = "" if view_name == "standard" else f"_{view_name}"
            _write_jsonl(vrows, sys_dir / f"{split_name}{suffix}.jsonl")

    manifest = {
        "system_key": sys_key,
        "system": system,
        "smoke": smoke,
        "target_n": eff_n,
        "seed": seed,
        "source_train_jsonl": str(train_path),
        "source_val_jsonl": str(val_path),
        "full_pool_n": len(train_rows),
        "strict_mixed_2400": mixed_audit,
        "strict_disjoint_2400": disjoint_audit,
        "val_mixed_clean": val_audit,
        "render_stats": render_stats,
    }
    (sys_dir / "subsets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Pillar 1 N=2,400 strict-mixed & strict-disjoint subsets + dual views.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--system", choices=("m1", "captain", "both"), default="both")
    ap.add_argument("--skip-missing", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_list = cfg["setup"]["dataset"]
    by_sys = {str(entry["content"].get("system") or ""): entry["content"] for entry in ds_list}
    params = cfg["params"]
    target_n = int(params["subset_n"])
    seed = int(params["subset_seed"])

    sys_map = {
        "m1": by_sys["magentic_one"],
        "captain": by_sys["captain_agent"],
    }
    wanted = ["m1", "captain"] if args.system == "both" else [args.system]

    summaries: dict[str, Any] = {}
    for sk in wanted:
        ds_cfg = sys_map[sk]
        train_path = REPO / ds_cfg["train_jsonl"]
        if args.skip_missing and not train_path.exists():
            print(f"[prepare_subsets] Skipping {sk} (export not present yet: {train_path})", flush=True)
            continue
        m = prepare_one_system(ds_cfg, sys_key=sk, out_dir=args.out_dir, target_n=target_n, seed=seed, smoke=args.smoke)
        summaries[sk] = m
        sm = m["strict_mixed_2400"]
        sd = m["strict_disjoint_2400"]
        print(
            f"[prepare_subsets] {sk}: mixed N={sm['n_traces']} ({sm['n_unique_tasks']} tasks, "
            f"src={sm['source_only_auroc']}, len={sm['len_only_auroc']}, to={sm['timeout_only_auroc']}) | "
            f"disjoint N={sd['n_traces']} ({sd['n_unique_tasks']} tasks, shared={sd['n_shared_pass_fail_tasks']}, "
            f"src={sd['source_only_auroc']}, len={sd['len_only_auroc']}, to={sd['timeout_only_auroc']})",
            flush=True,
        )

    if not summaries:
        raise RuntimeError("No systems prepared!")
    (args.out_dir / "prepared" / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
