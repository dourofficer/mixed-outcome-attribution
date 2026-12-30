"""CPU clean subset builder and StandardizeV2 / Captain dual-view pre-renderer for C010 Pillar 1B.

Inputs
    --config    resolved YAML config (written by src.utils.config)
    --out-dir   output directory (assets/experiments/c010_agentic_mil_full/p1b_clean_pooling[/smoke])
    --system    m1 | captain | both (default: both)
    --smoke     build tiny deterministic smoke subsets (16 train / 8 val per system)

Outputs
    <out>/prepared/<sys>/clean_mixed_3200[_<view>].jsonl   exact N=3,200 (1,600P+1,600F) 100%-mixed-task clean subset
    <out>/prepared/<sys>/val_clean[_<view>].jsonl          clean val_mixed_clean excluding tablebench/da_code
    <out>/prepared/<sys>/subsets_manifest.json             exact shortcut, source, and pairing audit
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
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

from src.utils.outcome_core import binary_auroc  # noqa: E402
from src.utils.standardize_v2 import render_captain_dual_views, standardize_m1_train_trace  # noqa: E402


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
    """Filter out rows whose `source` (case-insensitive) appears in `exclude_sources`."""
    ex = {str(s).strip().lower() for s in exclude_sources if str(s).strip()}
    kept: list[dict[str, Any]] = []
    dropped_counts: dict[str, int] = collections.Counter()
    for r in rows:
        src = str(r.get("source") or "unknown").strip().lower()
        if src in ex:
            dropped_counts[src] += 1
        else:
            kept.append(r)
    return kept, dict(sorted(dropped_counts.items()))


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
    """Verify exact pass/fail balance, 100% mixed-task coverage, and surface shortcut AUROCs."""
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
        tid = f"{r.get('source', '')}::{r['task_id']}"
        by_task[tid][yi] += 1
        by_src[str(r.get("source") or "unknown")][yi] += 1

    pass_tasks = {t for t, (nf, np_) in by_task.items() if np_ > 0}
    fail_tasks = {t for t, (nf, np_) in by_task.items() if nf > 0}
    shared_tasks = pass_tasks & fail_tasks
    n_mixed_traces = sum(nf + np_ for t, (nf, np_) in by_task.items() if nf > 0 and np_ > 0)
    n_1to1_pairs = sum(min(nf, np_) for nf, np_ in by_task.values())

    pass_lens = [int(r.get("n_steps") or len(r.get("steps") or [])) for r in rows if int(r["outcome_y"]) == 1]
    fail_lens = [int(r.get("n_steps") or len(r.get("steps") or [])) for r in rows if int(r["outcome_y"]) == 0]

    return {
        "n_traces": n,
        "n_pass": int(np.sum(y == 1)),
        "n_fail": int(np.sum(y == 0)),
        "n_unique_tasks": len(by_task),
        "n_shared_pass_fail_tasks": len(shared_tasks),
        "mixed_trace_frac": round(n_mixed_traces / float(n), 4),
        "n_1to1_pairs": int(n_1to1_pairs),
        "exact_1to1_trace_frac": round((2 * n_1to1_pairs) / float(n), 4),
        "med_steps_pass": float(np.median(pass_lens)) if pass_lens else 0.0,
        "med_steps_fail": float(np.median(fail_lens)) if fail_lens else 0.0,
        "len_only_auroc": round(float(binary_auroc(y, lens)), 4),
        "timeout_only_auroc": round(float(binary_auroc(y, timeouts)), 4),
        "source_only_auroc": round(_source_auroc(rows), 4),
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


def build_clean_mixed_subset(
    rows: Sequence[dict[str, Any]],
    *,
    target_n: int = 3200,
    seed: int = 20261228,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact N=target_n (N/2 pass + N/2 fail) subset using strictly 100% mixed-outcome tasks.

    Three-tier selection (preserving maximum 1:1 per-task matching and minimal surface shortcuts):
      1. Exact 1:1 per-task matched (pass, fail) pairs matched by (is_timeout, n_steps), sampled round-robin
         proportionally across sources.
      2. If total 1:1 pairs < target_n/2, add per-source balanced leftover mixed-task pairs matched by length.
      3. If still < target_n/2, pair remaining global leftover mixed-task passes & fails sorted by (is_timeout, n_steps).
    """
    if target_n % 2 != 0:
        raise ValueError(f"target_n must be even, got {target_n}")
    target_pairs = target_n // 2
    rng = random.Random(seed)

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        tid = f"{r.get('source', '')}::{r['task_id']}"
        by_task[tid].append(r)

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
        ps_m = [ps[i] for i in sorted(idx_p)]
        fs_m = [fs[i] for i in sorted(idx_f)]
        extra_pass_by_src[src].extend(ps[i] for i in range(len(ps)) if i not in idx_p)
        extra_fail_by_src[src].extend(fs[i] for i in range(len(fs)) if i not in idx_f)
        plist = list(zip(ps_m, fs_m))
        rng.shuffle(plist)
        pairs_by_src_task[src][tid] = plist

    pair_caps = {src: sum(len(pl) for pl in tmap.values()) for src, tmap in pairs_by_src_task.items()}
    total_1to1 = sum(pair_caps.values())

    selected: list[dict[str, Any]] = []
    tier_counts = {"tier1_exact_1to1_pairs": 0, "tier2_same_src_extra_pairs": 0, "tier3_global_extra_pairs": 0}

    if total_1to1 >= target_pairs:
        quotas = _allocate_proportional_quotas(pair_caps, target_pairs)
        for src in sorted(quotas.keys()):
            q = quotas[src]
            tids = sorted(pairs_by_src_task[src].keys())
            rng.shuffle(tids)
            taken = 0
            ridx = 0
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
        tier_counts["tier1_exact_1to1_pairs"] = target_pairs
    else:
        # Take all exact 1:1 matched pairs first
        for src in sorted(pairs_by_src_task.keys()):
            for tid in sorted(pairs_by_src_task[src].keys()):
                for p_row, f_row in pairs_by_src_task[src][tid]:
                    selected.extend([p_row, f_row])
        tier_counts["tier1_exact_1to1_pairs"] = total_1to1
        rem_pairs = target_pairs - total_1to1

        # Tier 2: per-source balanced leftover mixed-task pairs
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
            tier_counts["tier2_same_src_extra_pairs"] = rem_pairs
            rem_pairs = 0
        else:
            for src in sorted(src_extra_pairs.keys()):
                for p_row, f_row in src_extra_pairs[src]:
                    selected.extend([p_row, f_row])
            tier_counts["tier2_same_src_extra_pairs"] = total_t2
            rem_pairs -= total_t2

        # Tier 3: global length/timeout-matched leftover mixed-task pairs
        if rem_pairs > 0:
            rem_global_pass.sort(key=_sort_key_match)
            rem_global_fail.sort(key=_sort_key_match)
            avail_t3 = min(len(rem_global_pass), len(rem_global_fail))
            if avail_t3 < rem_pairs:
                raise ValueError(
                    f"Insufficient mixed-task capacity for target_n={target_n}: "
                    f"1to1={total_1to1}, t2={total_t2}, t3_avail={avail_t3} < need={rem_pairs}"
                )
            ip3 = _pick_spread_indices(len(rem_global_pass), rem_pairs)
            if3 = _pick_spread_indices(len(rem_global_fail), rem_pairs)
            for p_row, f_row in zip(
                [rem_global_pass[i] for i in sorted(ip3)],
                [rem_global_fail[i] for i in sorted(if3)],
            ):
                selected.extend([p_row, f_row])
            tier_counts["tier3_global_extra_pairs"] = rem_pairs

    rng.shuffle(selected)
    audit = compute_subset_audit(selected)
    audit["selection_tiers"] = tier_counts
    if len(selected) != target_n or audit["n_pass"] != target_pairs or audit["n_fail"] != target_pairs:
        raise RuntimeError(f"Subset balance assertion failed: {audit}")
    if audit["mixed_trace_frac"] != 1.0:
        raise RuntimeError(f"Non-mixed trace leaked into clean_mixed subset: {audit}")
    return selected, audit


def prerender_split_records(
    rows: Sequence[dict[str, Any]],
    *,
    system: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Pre-render StandardizeV2 records for M1 or Captain dual-view (`ww_ag_view` + `te_cap_view`)."""
    if system == "magentic_one":
        with ThreadPoolExecutor(max_workers=4) as ex:
            rendered = list(ex.map(standardize_m1_train_trace, rows))
        return {"standard": rendered}, {"n_rendered": len(rendered), "view": "standard"}

    if system != "captain_agent":
        raise ValueError(f"Unsupported system={system!r}")

    def _render_cap(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
        views = render_captain_dual_views(r)
        ww = views["ww_ag_view"]
        if "te_cap_view" in views:
            return ww, views["te_cap_view"], True
        fb = dict(ww)
        fb["view"] = "ww_ag_fallback"
        return ww, fb, False

    ww_rows: list[dict[str, Any]] = []
    te_rows: list[dict[str, Any]] = []
    n_ok = 0
    n_fb = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for ww, te, ok in ex.map(_render_cap, rows):
            ww_rows.append(ww)
            te_rows.append(te)
            if ok:
                n_ok += 1
            else:
                n_fb += 1
    return (
        {"ww_ag_view": ww_rows, "te_cap_view": te_rows},
        {"n_rendered": len(rows), "te_cap_view_ok": n_ok, "te_cap_view_fallback": n_fb},
    )


def prepare_one_system(
    ds_cfg: dict[str, Any],
    *,
    sys_key: str,
    out_dir: Path,
    exclude_sources: Sequence[str],
    target_n: int,
    seed: int,
    smoke: bool = False,
) -> dict[str, Any]:
    train_path = REPO / ds_cfg["train_jsonl"]
    val_path = REPO / ds_cfg["val_jsonl"]
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Missing trajectories-v3 export for {sys_key}: {train_path} / {val_path}")

    system = str(ds_cfg["system"])
    raw_train = _read_jsonl(train_path)
    raw_val = _read_jsonl(val_path)

    clean_train, dropped_train = filter_excluded_sources(raw_train, exclude_sources)
    clean_val, dropped_val = filter_excluded_sources(raw_val, exclude_sources)

    eff_n = 16 if smoke else int(target_n)
    if smoke:
        v_by_t: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in clean_val:
            v_by_t[f"{r.get('source', '')}::{r['task_id']}"].append(r)
        smoke_val: list[dict[str, Any]] = []
        for tid in sorted(v_by_t.keys()):
            ps = [r for r in v_by_t[tid] if int(r["outcome_y"]) == 1]
            fs = [r for r in v_by_t[tid] if int(r["outcome_y"]) == 0]
            if ps and fs:
                smoke_val.extend([ps[0], fs[0]])
            if len(smoke_val) >= 8:
                break
        clean_val = smoke_val

    mixed_rows, mixed_audit = build_clean_mixed_subset(clean_train, target_n=eff_n, seed=seed)
    val_audit = compute_subset_audit(clean_val)

    # Assert zero excluded sources remain
    ex_set = {str(s).strip().lower() for s in exclude_sources}
    for r in list(mixed_rows) + list(clean_val):
        if str(r.get("source") or "").strip().lower() in ex_set:
            raise RuntimeError(f"Excluded source leaked: {r.get('source')}")

    sys_dir = out_dir / "prepared" / sys_key
    sys_dir.mkdir(parents=True, exist_ok=True)
    train_stem = f"clean_mixed_{target_n}"

    render_stats: dict[str, Any] = {}
    for split_name, split_rows in ((train_stem, mixed_rows), ("val_clean", clean_val)):
        rendered_views, rstats = prerender_split_records(split_rows, system=system)
        render_stats[split_name] = rstats
        for view_name, vrows in rendered_views.items():
            suffix = "" if view_name == "standard" else f"_{view_name}"
            _write_jsonl(vrows, sys_dir / f"{split_name}{suffix}.jsonl")

    manifest = {
        "system_key": sys_key,
        "system": system,
        "smoke": smoke,
        "exclude_sources": list(exclude_sources),
        "target_n": eff_n,
        "train_stem": train_stem,
        "seed": seed,
        "raw_train_n": len(raw_train),
        "clean_train_pool_n": len(clean_train),
        "dropped_train_sources": dropped_train,
        "raw_val_n": len(raw_val),
        "clean_val_n": len(clean_val),
        "dropped_val_sources": dropped_val,
        train_stem: mixed_audit,
        "val_clean": val_audit,
        "render_stats": render_stats,
    }
    (sys_dir / "subsets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Pillar 1B clean N=3,200 strict-mixed subsets (dropping tablebench + da_code).")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--system", choices=("m1", "captain", "both"), default="both")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    by_sys = {str(entry["content"].get("system") or ""): entry["content"] for entry in cfg["setup"]["dataset"]}
    params = cfg["params"]
    exclude_sources = list(params.get("exclude_sources") or [])
    target_n = int(params["subset_n"])
    seed = int(params["subset_seed"])

    sys_map = {"m1": by_sys["magentic_one"], "captain": by_sys["captain_agent"]}
    wanted = ["m1", "captain"] if args.system == "both" else [args.system]

    summaries: dict[str, Any] = {}
    for sk in wanted:
        m = prepare_one_system(
            sys_map[sk],
            sys_key=sk,
            out_dir=args.out_dir,
            exclude_sources=exclude_sources,
            target_n=target_n,
            seed=seed,
            smoke=args.smoke,
        )
        summaries[sk] = m
        sm = m[m["train_stem"]]
        vm = m["val_clean"]
        print(
            f"[prepare_p1b] {sk}: train N={sm['n_traces']} ({sm['n_unique_tasks']} mixed tasks, "
            f"1to1_frac={sm['exact_1to1_trace_frac']}, src={sm['source_only_auroc']}, "
            f"len={sm['len_only_auroc']}, to={sm['timeout_only_auroc']}) | "
            f"val N={vm['n_traces']} ({vm['n_unique_tasks']} tasks, dropped={m['dropped_val_sources']})",
            flush=True,
        )

    (args.out_dir / "prepared" / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
