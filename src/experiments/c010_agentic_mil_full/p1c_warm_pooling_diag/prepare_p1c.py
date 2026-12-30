"""CPU subset builder and fixed 50/50 dual-view pre-renderer for C010 Pillar 1C (`p1c_warm_pooling_diag`).

Inputs
    --config    resolved YAML config (written by src.utils.config)
    --out-dir   output directory (assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag[/smoke])
    --system    m1 | captain | both (default: both)
    --smoke     build tiny deterministic smoke subsets (16 train / 8 val per system)

Outputs
    <out>/prepared/m1/clean_mixed_3200_fixed_dual.jsonl        exact 50/50 disjoint-task split (ww_hc_view + te_m1_view)
    <out>/prepared/m1/val_clean_{ww_hc_view,te_m1_view}.jsonl  both views on clean M1 val (0 infra crashes)
    <out>/prepared/captain/clean_mixed_3200_fixed_dual.jsonl   exact 50/50 disjoint-task split (clean ww_ag_view_merged + te_cap_view)
    <out>/prepared/captain/val_clean_{ww_ag_view,te_cap_view}.jsonl  clean ww_ag val (0 phantom rescues) + full te_cap val
    <out>/prepared/eval_ww_ag_merged.jsonl                     canonical Computer_terminal-merged WW-AG eval (n=126)
    <out>/prepared/eval_ww_ag_merged_noterm.jsonl              diagnostic flag variant (also drops standalone TERMINATE/**TERMINATE**)
    <out>/prepared/<sys>/subsets_manifest.json                 exact audit, filter & view balance stats
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1c_warm_pooling_diag.standardize_v21 import (  # noqa: E402
    is_captain_ww_ag_eligible,
    is_infra_crash_trace,
    render_captain_dual_views_v21,
    render_m1_dual_views_v21,
    standardize_ww_ag_eval_v21,
)
from src.utils.outcome_core import binary_auroc  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def filter_excluded_sources(
    rows: Sequence[dict[str, Any]],
    exclude_sources: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    ex = {str(s).strip().lower() for s in exclude_sources if str(s).strip()}
    kept: list[dict[str, Any]] = []
    dropped: dict[str, int] = collections.Counter()
    for r in rows:
        src = str(r.get("source") or "unknown").strip().lower()
        if src in ex:
            dropped[src] += 1
        else:
            kept.append(r)
    return kept, dict(sorted(dropped.items()))


def filter_infra_crashes(
    rows: Sequence[dict[str, Any]],
    *,
    system: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    dropped_y = [0, 0]
    for r in rows:
        if is_infra_crash_trace(r, system=system):
            dropped_y[int(r["outcome_y"])] += 1
        else:
            kept.append(r)
    return kept, {"dropped_fail": dropped_y[0], "dropped_pass": dropped_y[1], "dropped_total": sum(dropped_y)}


def _source_auroc(rows: Sequence[dict[str, Any]]) -> float:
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
    n = len(rows)
    if n == 0:
        return {"n_traces": 0}
    y = np.asarray([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    lens = np.asarray([int(r.get("n_steps") or len(r.get("steps") or [])) for r in rows], dtype=np.float64)
    timeouts = np.asarray([1.0 if r.get("is_timeout") else 0.0 for r in rows], dtype=np.float64)

    by_task: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    by_src: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    by_view: dict[str, int] = collections.Counter()
    views_per_task: dict[str, set[str]] = collections.defaultdict(set)
    for r in rows:
        yi = int(r["outcome_y"])
        tid = f"{r.get('source', '')}::{r['task_id']}"
        by_task[tid][yi] += 1
        by_src[str(r.get("source") or "unknown")][yi] += 1
        if "view" in r:
            v = str(r["view"])
            by_view[v] += 1
            views_per_task[tid].add(v)

    pass_tasks = {t for t, (nf, np_) in by_task.items() if np_ > 0}
    fail_tasks = {t for t, (nf, np_) in by_task.items() if nf > 0}
    shared_tasks = pass_tasks & fail_tasks
    n_mixed_traces = sum(nf + np_ for t, (nf, np_) in by_task.items() if nf > 0 and np_ > 0)
    n_1to1_pairs = sum(min(nf, np_) for nf, np_ in by_task.values())
    n_multi_view_tasks = sum(1 for vs in views_per_task.values() if len(vs) > 1)

    return {
        "n_traces": n,
        "n_pass": int(np.sum(y == 1)),
        "n_fail": int(np.sum(y == 0)),
        "n_unique_tasks": len(by_task),
        "n_shared_pass_fail_tasks": len(shared_tasks),
        "mixed_trace_frac": round(n_mixed_traces / float(n), 4),
        "n_1to1_pairs": int(n_1to1_pairs),
        "exact_1to1_trace_frac": round((2 * n_1to1_pairs) / float(n), 4),
        "n_multi_view_tasks": int(n_multi_view_tasks),
        "len_only_auroc": round(float(binary_auroc(y, lens)), 4),
        "timeout_only_auroc": round(float(binary_auroc(y, timeouts)), 4),
        "source_only_auroc": round(_source_auroc(rows), 4),
        "view_counts": dict(sorted(by_view.items())),
        "per_source_fail_pass": {s: [v[0], v[1]] for s, v in sorted(by_src.items())},
    }


def _allocate_proportional_quotas(capacities: dict[str, int], target_total: int) -> dict[str, int]:
    total_cap = sum(capacities.values())
    if total_cap < target_total:
        raise ValueError(f"Insufficient capacity ({total_cap}) for target_total={target_total}")
    if target_total == 0:
        return {k: 0 for k in capacities}
    quotas = {k: min(cap, int(cap * target_total // total_cap)) for k, cap in capacities.items()}
    rem = target_total - sum(quotas.values())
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


def _sort_key_match(r: dict[str, Any]) -> tuple[int, int, str]:
    return (int(bool(r.get("is_timeout"))), int(r.get("n_steps") or len(r.get("steps") or [])), str(r["id"]))


def _pick_spread_indices(n_total: int, k: int) -> set[int]:
    if k >= n_total:
        return set(range(n_total))
    idx = set(np.linspace(0, n_total - 1, k).round().astype(int).tolist())
    for i in range(n_total):
        if len(idx) >= k:
            break
        idx.add(i)
    return idx


def _task_hash(tid: str) -> str:
    return hashlib.sha1(str(tid).encode("utf-8")).hexdigest()


def build_clean_mixed_subset(
    rows: Sequence[dict[str, Any]],
    *,
    target_n: int = 3200,
    seed: int = 20261228,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if target_n % 2 != 0:
        raise ValueError(f"target_n must be even, got {target_n}")
    target_pairs = target_n // 2
    rng = random.Random(seed)

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_task[f"{r.get('source', '')}::{r['task_id']}"].append(r)

    pairs_by_src_task: dict[str, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]] = collections.defaultdict(dict)
    extra_pass_by_src: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    extra_fail_by_src: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for tid in sorted(by_task.keys()):
        t_rows = by_task[tid]
        ps = sorted([r for r in t_rows if int(r["outcome_y"]) == 1], key=_sort_key_match)
        fs = sorted([r for r in t_rows if int(r["outcome_y"]) == 0], key=_sort_key_match)
        m = min(len(ps), len(fs))
        if m == 0:
            continue
        src = str(t_rows[0].get("source") or "unknown")
        idx_p = _pick_spread_indices(len(ps), m)
        idx_f = _pick_spread_indices(len(fs), m)
        extra_pass_by_src[src].extend(ps[i] for i in range(len(ps)) if i not in idx_p)
        extra_fail_by_src[src].extend(fs[i] for i in range(len(fs)) if i not in idx_f)
        plist = list(zip([ps[i] for i in sorted(idx_p)], [fs[i] for i in sorted(idx_f)]))
        rng.shuffle(plist)
        pairs_by_src_task[src][tid] = plist

    pair_caps = {src: sum(len(pl) for pl in tmap.values()) for src, tmap in pairs_by_src_task.items()}
    total_1to1 = sum(pair_caps.values())
    selected: list[dict[str, Any]] = []

    if total_1to1 >= target_pairs:
        quotas = _allocate_proportional_quotas(pair_caps, target_pairs)
        for src in sorted(quotas.keys()):
            q = quotas[src]
            tids = sorted(pairs_by_src_task[src].keys())
            rng.shuffle(tids)
            taken, ridx = 0, 0
            while taken < q:
                progressed = False
                for tid in tids:
                    pl = pairs_by_src_task[src][tid]
                    if ridx < len(pl) and taken < q:
                        selected.extend(pl[ridx])
                        taken += 1
                        progressed = True
                if not progressed:
                    break
                ridx += 1
    else:
        for src in sorted(pairs_by_src_task.keys()):
            for tid in sorted(pairs_by_src_task[src].keys()):
                for p_row, f_row in pairs_by_src_task[src][tid]:
                    selected.extend([p_row, f_row])
        rem_pairs = target_pairs - total_1to1

        src_extra_caps: dict[str, int] = {}
        src_extra_pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        rem_global_pass: list[dict[str, Any]] = []
        rem_global_fail: list[dict[str, Any]] = []
        for src in sorted(set(extra_pass_by_src.keys()) | set(extra_fail_by_src.keys())):
            ep = sorted(extra_pass_by_src.get(src, []), key=_sort_key_match)
            ef = sorted(extra_fail_by_src.get(src, []), key=_sort_key_match)
            m_ex = min(len(ep), len(ef))
            if m_ex > 0:
                ip = _pick_spread_indices(len(ep), m_ex)
                if_ = _pick_spread_indices(len(ef), m_ex)
                pl_ex = list(zip([ep[i] for i in sorted(ip)], [ef[i] for i in sorted(if_)]))
                rng.shuffle(pl_ex)
                src_extra_pairs[src] = pl_ex
                src_extra_caps[src] = m_ex
                rem_global_pass.extend(ep[i] for i in range(len(ep)) if i not in ip)
                rem_global_fail.extend(ef[i] for i in range(len(ef)) if i not in if_)
            else:
                rem_global_pass.extend(ep)
                rem_global_fail.extend(ef)

        total_t2 = sum(src_extra_caps.values())
        if total_t2 >= rem_pairs:
            quotas_t2 = _allocate_proportional_quotas(src_extra_caps, rem_pairs)
            for src in sorted(quotas_t2.keys()):
                for p_row, f_row in src_extra_pairs[src][: quotas_t2[src]]:
                    selected.extend([p_row, f_row])
            rem_pairs = 0
        else:
            for src in sorted(src_extra_pairs.keys()):
                for p_row, f_row in src_extra_pairs[src]:
                    selected.extend([p_row, f_row])
            rem_pairs -= total_t2

        if rem_pairs > 0:
            rem_global_pass.sort(key=_sort_key_match)
            rem_global_fail.sort(key=_sort_key_match)
            if min(len(rem_global_pass), len(rem_global_fail)) < rem_pairs:
                raise ValueError(
                    f"Insufficient mixed-task capacity for target_n={target_n} "
                    f"(have {len(selected)} + 2*{min(len(rem_global_pass), len(rem_global_fail))})"
                )
            ip3 = _pick_spread_indices(len(rem_global_pass), rem_pairs)
            if3 = _pick_spread_indices(len(rem_global_fail), rem_pairs)
            for p_row, f_row in zip(
                [rem_global_pass[i] for i in sorted(ip3)],
                [rem_global_fail[i] for i in sorted(if3)],
            ):
                selected.extend([p_row, f_row])

    rng.shuffle(selected)
    audit = compute_subset_audit(selected)
    if len(selected) != target_n or audit["n_pass"] != target_pairs or audit["n_fail"] != target_pairs:
        raise RuntimeError(f"Subset balance assertion failed: {audit}")
    if audit["mixed_trace_frac"] != 1.0:
        raise RuntimeError(f"Non-mixed trace leaked: {audit}")
    return selected, audit


def _mixed_pool_capacity(rows: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """Return (max_balanced_traces, n_1to1_pairs) achievable from strictly mixed tasks in `rows`."""
    by_t: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_t[f"{r.get('source', '')}::{r['task_id']}"][int(r["outcome_y"])] += 1
    tot_f, tot_p, pairs = 0, 0, 0
    for nf, np_ in by_t.values():
        if nf > 0 and np_ > 0:
            tot_f += nf
            tot_p += np_
            pairs += min(nf, np_)
    return 2 * min(tot_f, tot_p), pairs


def partition_disjoint_dual_view_pools(
    clean_rows: Sequence[dict[str, Any]],
    *,
    system: str,
    target_per_view: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deterministically split tasks into two strictly disjoint pools (view_a vs view_b) that each support `target_per_view`.

    - For M1 (`ww_hc_view` vs `te_m1_view`): hash-ordered alternating task split stratified by source.
    - For Captain (`ww_ag_view_merged` vs `te_cap_view`):
        * `te_only` tasks (no non-phantom clean ww_ag mixed pair) go exclusively to `te_cap_view`.
        * Clean `ww_ag`-eligible tasks are assigned deterministically (source-stratified hash order) to `ww_ag_view`
          until `ww_ag_view` comfortably covers `target_per_view`, with all remaining tasks assigned to `te_cap_view`.
        * Inside the `ww_ag_view` pool, ONLY `is_captain_ww_ag_eligible` traces are retained (0% phantom rescue,
          0% timeout shortcut, 0% unexecuted-search shortcut).
    """
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in clean_rows:
        by_task[f"{r.get('source', '')}::{r['task_id']}"].append(r)

    if system == "magentic_one":
        by_src_tasks: dict[str, list[str]] = collections.defaultdict(list)
        for tid, rs in by_task.items():
            nf = sum(1 for r in rs if int(r["outcome_y"]) == 0)
            np_ = sum(1 for r in rs if int(r["outcome_y"]) == 1)
            if nf > 0 and np_ > 0:
                by_src_tasks[str(rs[0].get("source") or "unknown")].append(tid)
        tids_a: set[str] = set()
        tids_b: set[str] = set()
        for src in sorted(by_src_tasks.keys()):
            ordered = sorted(by_src_tasks[src], key=_task_hash)
            for idx, tid in enumerate(ordered):
                if idx % 2 == 0:
                    tids_a.add(tid)
                else:
                    tids_b.add(tid)
        pool_a = [r for tid in sorted(tids_a) for r in by_task[tid]]
        pool_b = [r for tid in sorted(tids_b) for r in by_task[tid]]
        cap_a, p_a = _mixed_pool_capacity(pool_a)
        cap_b, p_b = _mixed_pool_capacity(pool_b)
        return pool_a, pool_b, {
            "n_tasks_view_a": len(tids_a),
            "n_tasks_view_b": len(tids_b),
            "cap_balanced_view_a": cap_a,
            "cap_balanced_view_b": cap_b,
            "pairs_1to1_view_a": p_a,
            "pairs_1to1_view_b": p_b,
        }

    # Captain: separate strict-symmetric ww_ag-eligible tasks from te_only tasks
    ww_elig_by_task: dict[str, list[dict[str, Any]]] = {}
    te_only_tids: set[str] = set()
    by_src_ww_tasks: dict[str, list[str]] = collections.defaultdict(list)
    n_inelig_traces = 0

    for tid, rs in by_task.items():
        nf_all = sum(1 for r in rs if int(r["outcome_y"]) == 0)
        np_all = sum(1 for r in rs if int(r["outcome_y"]) == 1)
        if nf_all == 0 or np_all == 0:
            continue
        elig = [r for r in rs if is_captain_ww_ag_eligible(r)]
        n_inelig_traces += len(rs) - len(elig)
        nf_e = sum(1 for r in elig if int(r["outcome_y"]) == 0)
        np_e = sum(1 for r in elig if int(r["outcome_y"]) == 1)
        if nf_e > 0 and np_e > 0:
            ww_elig_by_task[tid] = elig
            by_src_ww_tasks[str(rs[0].get("source") or "unknown")].append(tid)
        else:
            te_only_tids.add(tid)

    # Determine fraction of ww_elig tasks needed for view_a so view_a >= target_per_view AND view_b >= target_per_view.
    # For small smoke target_per_view (e.g. 8), simple 50/50 suffices; for full 1600, ~67% of ww_elig tasks -> view_a.
    tot_ww_cap, _ = _mixed_pool_capacity([r for rs in ww_elig_by_task.values() for r in rs])
    ww_frac = 0.50 if target_per_view * 2.2 <= tot_ww_cap else min(0.76, max(0.60, (target_per_view * 1.08) / max(1, tot_ww_cap)))

    tids_a = set()
    tids_b = set(te_only_tids)
    for src in sorted(by_src_ww_tasks.keys()):
        ordered = sorted(by_src_ww_tasks[src], key=_task_hash)
        n_take = max(1, int(round(len(ordered) * ww_frac))) if len(ordered) > 1 else 1
        for tid in ordered[:n_take]:
            tids_a.add(tid)
        for tid in ordered[n_take:]:
            tids_b.add(tid)

    # Ensure view_a has enough balanced capacity (move extra ww_elig tasks deterministically if tight)
    pool_a = [r for tid in sorted(tids_a) for r in ww_elig_by_task[tid]]
    pool_b = [r for tid in sorted(tids_b) for r in by_task[tid]]
    cap_a, p_a = _mixed_pool_capacity(pool_a)
    if cap_a < target_per_view:
        movable = sorted((t for t in tids_b if t in ww_elig_by_task), key=_task_hash)
        for tid in movable:
            tids_b.remove(tid)
            tids_a.add(tid)
            pool_a.extend(ww_elig_by_task[tid])
            cap_a, p_a = _mixed_pool_capacity(pool_a)
            if cap_a >= target_per_view:
                break
        pool_b = [r for tid in sorted(tids_b) for r in by_task[tid]]

    cap_b, p_b = _mixed_pool_capacity(pool_b)
    return pool_a, pool_b, {
        "ww_frac_used": round(ww_frac, 4),
        "n_ww_eligible_tasks_total": len(ww_elig_by_task),
        "n_te_only_tasks": len(te_only_tids),
        "n_ww_ineligible_traces_in_mixed": n_inelig_traces,
        "n_tasks_view_a_ww_ag": len(tids_a),
        "n_tasks_view_b_te_cap": len(tids_b),
        "cap_balanced_view_a": cap_a,
        "cap_balanced_view_b": cap_b,
        "pairs_1to1_view_a": p_a,
        "pairs_1to1_view_b": p_b,
    }


def _build_balanced_val_pairs(rows: Sequence[dict[str, Any]], *, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Return balanced 1:1 mixed-task pass/fail validation pairs (used for clean Captain ww_ag val & smoke val)."""
    by_t: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_t[f"{r.get('source', '')}::{r['task_id']}"].append(r)
    out: list[dict[str, Any]] = []
    for tid in sorted(by_t.keys()):
        ps = sorted([r for r in by_t[tid] if int(r["outcome_y"]) == 1], key=_sort_key_match)
        fs = sorted([r for r in by_t[tid] if int(r["outcome_y"]) == 0], key=_sort_key_match)
        m = min(len(ps), len(fs))
        for p_r, f_r in zip(ps[:m], fs[:m]):
            out.extend([p_r, f_r])
            if max_rows is not None and len(out) >= max_rows:
                return out[:max_rows]
    return out


def prepare_one_system(
    ds_cfg: dict[str, Any],
    *,
    sys_key: str,
    out_dir: Path,
    exclude_sources: Sequence[str],
    target_n: int,
    seed: int,
    merge_ct_ww_ag: bool,
    smoke: bool = False,
) -> dict[str, Any]:
    train_path = REPO / ds_cfg["train_jsonl"]
    val_path = REPO / ds_cfg["val_jsonl"]
    syn_root = (REPO / ds_cfg["synthetic_repo_root"]).resolve()
    system = str(ds_cfg["system"])

    raw_train = _read_jsonl(train_path)
    raw_val = _read_jsonl(val_path)
    clean_train, dropped_train = filter_excluded_sources(raw_train, exclude_sources)
    clean_val, dropped_val = filter_excluded_sources(raw_val, exclude_sources)
    clean_train, infra_train = filter_infra_crashes(clean_train, system=system)
    clean_val, infra_val = filter_infra_crashes(clean_val, system=system)

    eff_n = 16 if smoke else int(target_n)
    half_n = eff_n // 2
    if smoke:
        clean_val = _build_balanced_val_pairs(clean_val, max_rows=8)

    pool_a, pool_b, part_stats = partition_disjoint_dual_view_pools(
        clean_train, system=system, target_per_view=half_n
    )
    sel_a, _ = build_clean_mixed_subset(pool_a, target_n=half_n, seed=seed)
    sel_b, _ = build_clean_mixed_subset(pool_b, target_n=half_n, seed=seed + 1)

    sys_dir = out_dir / "prepared" / sys_key
    sys_dir.mkdir(parents=True, exist_ok=True)
    train_stem = f"clean_mixed_{target_n}_fixed_dual"
    rng = random.Random(seed + 777)

    render_stats: dict[str, Any] = {}
    if system == "magentic_one":
        def _render_m1_ww(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
            _, ww_r, st = render_m1_dual_views_v21(r, synthetic_repo_root=syn_root, need_ww_hc_view=True)
            return ww_r, st

        def _render_m1_te(r: dict[str, Any]) -> dict[str, Any]:
            te_r, _, _ = render_m1_dual_views_v21(r, synthetic_repo_root=syn_root, need_ww_hc_view=False)
            return te_r

        def _render_m1_val(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
            return render_m1_dual_views_v21(r, synthetic_repo_root=syn_root, need_ww_hc_view=True)

        with ThreadPoolExecutor(max_workers=4) as ex:
            tr_ww_res = list(ex.map(_render_m1_ww, sel_a))
            tr_te_res = list(ex.map(_render_m1_te, sel_b))
            va_res = list(ex.map(_render_m1_val, clean_val))

        fixed_train = [x[0] for x in tr_ww_res] + list(tr_te_res)
        rng.shuffle(fixed_train)

        val_te = [x[0] for x in va_res]
        val_ww = [x[1] for x in va_res]
        _write_jsonl(fixed_train, sys_dir / f"{train_stem}.jsonl")
        _write_jsonl(val_ww, sys_dir / "val_clean_ww_hc_view.jsonl")
        _write_jsonl(val_te, sys_dir / "val_clean_te_m1_view.jsonl")
        render_stats = {
            "train_ww_hc_view": len(tr_ww_res),
            "train_te_m1_view": len(tr_te_res),
            "train_ww_with_ledgers": sum(st["has_ledgers"] for _, st in tr_ww_res),
            "train_ledgers_inserted": sum(st["n_ledgers_inserted"] for _, st in tr_ww_res),
            "val_with_ledgers": sum(1 for _, _, st in va_res if st["has_ledgers"]),
            "val_ledgers_inserted": sum(st["n_ledgers_inserted"] for _, _, st in va_res),
        }
        train_audit = compute_subset_audit(fixed_train)
        val_audit = {"ww_hc_view": compute_subset_audit(val_ww), "te_m1_view": compute_subset_audit(val_te)}
    else:
        def _render_cap(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
            return render_captain_dual_views_v21(r, merge_computer_terminal=merge_ct_ww_ag)

        # Clean Captain ww_ag val excludes phantom-rescue / timed-out / unexec-search traces symmetrically
        clean_val_ww_raw = _build_balanced_val_pairs(
            [r for r in clean_val if is_captain_ww_ag_eligible(r)],
            max_rows=8 if smoke else None,
        )
        if smoke and not clean_val_ww_raw:
            clean_val_ww_raw = clean_val

        with ThreadPoolExecutor(max_workers=4) as ex:
            tr_ww_res = list(ex.map(_render_cap, sel_a))
            tr_te_res = list(ex.map(_render_cap, sel_b))
            va_ww_res = list(ex.map(_render_cap, clean_val_ww_raw))
            va_te_res = list(ex.map(_render_cap, clean_val))

        fixed_train = [x[0] for x in tr_ww_res] + [x[1] for x in tr_te_res]
        rng.shuffle(fixed_train)

        val_ww = [x[0] for x in va_ww_res]
        val_te = [x[1] for x in va_te_res]
        _write_jsonl(fixed_train, sys_dir / f"{train_stem}.jsonl")
        _write_jsonl(val_ww, sys_dir / "val_clean_ww_ag_view.jsonl")
        _write_jsonl(val_te, sys_dir / "val_clean_te_cap_view.jsonl")
        render_stats = {
            "train_ww_ag_view": len(tr_ww_res),
            "train_te_cap_view": len(tr_te_res),
            "train_ww_merged_ct_steps": sum(st["n_merged_ct"] for _, _, st in tr_ww_res),
            "train_ww_sliced_multi_gc": sum(st["ww_sliced_multi_gc"] for _, _, st in tr_ww_res),
            "train_te_cap_ok": sum(st["te_cap_ok"] for _, _, st in tr_te_res),
            "train_te_orch_ct_stripped": sum(st["n_orch_ct_stripped"] for _, _, st in tr_te_res),
            "train_te_sel_ct_dropped": sum(st["n_sel_ct_dropped"] for _, _, st in tr_te_res),
            "val_ww_n": len(val_ww),
            "val_te_n": len(val_te),
            "val_ww_sliced_multi_gc": sum(st["ww_sliced_multi_gc"] for _, _, st in va_ww_res),
            "val_te_orch_ct_stripped": sum(st["n_orch_ct_stripped"] for _, _, st in va_te_res),
        }
        train_audit = compute_subset_audit(fixed_train)
        train_audit["per_view"] = {
            "ww_ag_view_merged": compute_subset_audit([x[0] for x in tr_ww_res]),
            "te_cap_view": compute_subset_audit([x[1] for x in tr_te_res]),
        }
        val_audit = {"ww_ag_view": compute_subset_audit(val_ww), "te_cap_view": compute_subset_audit(val_te)}

    if train_audit.get("n_multi_view_tasks", 0) != 0:
        raise RuntimeError(f"Multi-view task overlap detected: {train_audit['n_multi_view_tasks']}")

    manifest = {
        "system_key": sys_key,
        "system": system,
        "smoke": smoke,
        "exclude_sources": list(exclude_sources),
        "target_n": eff_n,
        "train_stem": train_stem,
        "seed": seed,
        "dropped_train_sources": dropped_train,
        "dropped_val_sources": dropped_val,
        "dropped_train_infra": infra_train,
        "dropped_val_infra": infra_val,
        "partition_stats": part_stats,
        "train_audit": train_audit,
        "val_audit": val_audit,
        "render_stats": render_stats,
    }
    (sys_dir / "subsets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def prepare_canonical_ww_ag_eval(eval_cfg: dict[str, Any], out_dir: Path, *, merge_ct: bool) -> dict[str, Any]:
    """Build canonical Computer_terminal-merged WW-AG eval JSONL (+ optional noterm diagnostic)."""
    eval_dir = REPO / eval_cfg["output_dir"]
    ww_ag_raw = _read_jsonl(eval_dir / "ww_ag.jsonl")
    merged, st_m = standardize_ww_ag_eval_v21(ww_ag_raw, merge_computer_terminal=merge_ct, drop_standalone_terminate=False)
    merged_nt, st_nt = standardize_ww_ag_eval_v21(ww_ag_raw, merge_computer_terminal=merge_ct, drop_standalone_terminate=True)
    _write_jsonl(merged, out_dir / "prepared" / "eval_ww_ag_merged.jsonl")
    _write_jsonl(merged_nt, out_dir / "prepared" / "eval_ww_ag_merged_noterm.jsonl")
    return {"ww_ag_merged": st_m, "ww_ag_merged_noterm": st_nt}


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Pillar 1C clean fixed 50/50 dual-view subsets + merged WW-AG eval.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--system", choices=("m1", "captain", "both"), default="both")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    by_sys = {str(entry["content"].get("system") or ""): entry["content"] for entry in cfg["setup"]["dataset"]}
    by_id = {entry["id"]: entry["content"] for entry in cfg["setup"]["dataset"]}
    params = cfg["params"]
    exclude_sources = list(params.get("exclude_sources") or [])
    default_n = int(params["subset_n"])
    n_by_sys = dict(params.get("subset_n_by_system") or {})
    seed = int(params["subset_seed"])
    merge_ct = bool(params.get("merge_computer_terminal_ww_ag", True))

    sys_map = {"m1": by_sys["magentic_one"], "captain": by_sys["captain_agent"]}
    wanted = ["m1", "captain"] if args.system == "both" else [args.system]

    summaries: dict[str, Any] = {}
    for sk in wanted:
        target_n = int(n_by_sys.get(sk, default_n))
        m = prepare_one_system(
            sys_map[sk],
            sys_key=sk,
            out_dir=args.out_dir,
            exclude_sources=exclude_sources,
            target_n=target_n,
            seed=seed,
            merge_ct_ww_ag=merge_ct,
            smoke=args.smoke,
        )
        summaries[sk] = m
        ta = m["train_audit"]
        print(
            f"[prepare_p1c] {sk}: N={ta['n_traces']} ({ta['n_unique_tasks']} mixed tasks, "
            f"views={ta['view_counts']}, multi_view={ta['n_multi_view_tasks']}, "
            f"src={ta['source_only_auroc']}, len={ta['len_only_auroc']}, to={ta['timeout_only_auroc']}) | "
            f"infra_drop={m['dropped_train_infra']} | render={m['render_stats']}",
            flush=True,
        )

    ww_ag_info = prepare_canonical_ww_ag_eval(by_id["agentic_eval_benchmarks_v2"], args.out_dir, merge_ct=merge_ct)
    summaries["eval_ww_ag_v21"] = ww_ag_info
    print(f"[prepare_p1c] eval_ww_ag_v21: {ww_ag_info}", flush=True)
    (args.out_dir / "prepared" / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
