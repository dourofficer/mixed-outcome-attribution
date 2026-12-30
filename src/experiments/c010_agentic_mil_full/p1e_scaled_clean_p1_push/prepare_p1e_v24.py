"""Fast, zero-confound StandardizeV2.4 builder producing `prepared_4k_v24/` from raw benchmarks + `prepared_4k_v23/`.

Inputs
    --out-dir           experiment output root (assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push)
    --src-prep-subdir   source prepared subdir (default: prepared_4k_v23; never mutated)
    --dst-prep-subdir   destination prepared subdir (default: prepared_4k_v24)
    --max-workers       thread workers for reading M1 llm_calls/*.json (default: 4)

Outputs
    <out>/<dst>/eval_{ww_hc_v22,ww_ag_merged,ww_ag_merged_raw_term,te_m1_raw_role_v22,te_m1_v22,te_m1_ledger_only_diag,te_cap_v22}.jsonl
    <out>/<dst>/m1/{clean_hybrid_75_25_fixed_dual.jsonl,val_clean_ww_hc_view.jsonl,val_clean_te_m1_view_v22.jsonl,subsets_manifest.json}
    <out>/<dst>/captain/{clean_hybrid_75_25_fixed_dual.jsonl,val_clean_ww_ag_view.jsonl,val_clean_te_cap_view.jsonl,subsets_manifest.json}
    <out>/<dst>/v24_upgrade_audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.standardize_v22 import (  # noqa: E402
    _extract_m1_ledgers,
    standardize_eval_split_v22,
    standardize_ww_ag_eval_v22,
    upgrade_te_m1_steps_to_v24,
)
from src.utils.standardize_v2 import (  # noqa: E402
    load_te_cap_v2,
    load_te_m1_v2,
    load_te_m1_v24,
    load_ww_ag_v2,
    load_ww_hc_v2,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _count_empty_steps(rows: Sequence[dict[str, Any]]) -> int:
    return sum(1 for r in rows for st in r.get("steps") or [] if not str(st.get("content") or "").strip())


def _build_eval_splits_v24(data_root: Path, ocr_cache_path: Path, dst_root: Path) -> dict[str, Any]:
    ocr_cache = json.loads(ocr_cache_path.read_text(encoding="utf-8"))

    ww_hc_raw = load_ww_hc_v2(data_root, unified=True)
    ww_hc_v24, ww_hc_st = standardize_eval_split_v22(ww_hc_raw, fix_te_m1_step1_role=False)

    ww_ag_raw = load_ww_ag_v2(data_root, unified=True)
    ww_ag_m, ww_ag_m_st = standardize_ww_ag_eval_v22(
        ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=True, strip_trailing_empty=True
    )
    ww_ag_rt, ww_ag_rt_st = standardize_ww_ag_eval_v22(
        ww_ag_raw, merge_computer_terminal=True, strip_trailing_standalone_terminate=False
    )

    # StandardizeV2.4 primary TE-M1: full Updated Ledger JSON + all Orchestrator calls fixed before obs attachment.
    te_m1_v24_raw, te_m1_v24_load = load_te_m1_v24(data_root, ocr_cache=ocr_cache)
    te_m1_v24, te_m1_v24_st = standardize_eval_split_v22(te_m1_v24_raw, fix_te_m1_step1_role=False)

    # Diagnostic TE-M1: full Updated Ledger JSON only (without the 164 non-ledger Orchestrator role fixes).
    te_m1_led_raw, te_m1_led_load = load_te_m1_v2(
        data_root, ocr_cache=ocr_cache, unified=True, preserve_ledgers=True, fix_all_orchestrator_roles=False
    )
    te_m1_led, te_m1_led_st = standardize_eval_split_v22(te_m1_led_raw, fix_te_m1_step1_role=True)

    te_cap_raw, te_cap_load = load_te_cap_v2(data_root, unified=True, drop_speaker_select=False)
    te_cap_v24, te_cap_st = standardize_eval_split_v22(te_cap_raw, fix_te_m1_step1_role=False)

    out_map = {
        "eval_ww_hc_v22.jsonl": ww_hc_v24,
        "eval_ww_ag_merged.jsonl": ww_ag_m,
        "eval_ww_ag_merged_raw_term.jsonl": ww_ag_rt,
        "eval_te_m1_raw_role_v22.jsonl": te_m1_v24,
        "eval_te_m1_v22.jsonl": te_m1_v24,
        "eval_te_m1_ledger_only_diag.jsonl": te_m1_led,
        "eval_te_cap_v22.jsonl": te_cap_v24,
    }
    for fn, rows in out_map.items():
        _write_jsonl(rows, dst_root / fn)

    # Strict invariants across all 359 official traces
    assert len(ww_hc_v24) == 58 and _count_empty_steps(ww_hc_v24) == 0
    assert len(ww_ag_m) == 126 and _count_empty_steps(ww_ag_m) == 0
    assert len(te_m1_v24) == 90 and _count_empty_steps(te_m1_v24) == 0
    assert len(te_cap_v24) == 85 and _count_empty_steps(te_cap_v24) == 0
    assert te_m1_v24_st["gt_preserved"] == 90 and te_m1_v24_st["gt_missing"] == 0
    assert not te_m1_v24_load["leak_violations"]
    assert not te_cap_load["leak_violations"]

    te_m1_last_roles = Counter(r["steps"][-1]["agent"] for r in te_m1_v24)
    te_m1_ledger_steps = sum(1 for r in te_m1_v24 for s in r["steps"] if s["content"].startswith("Updated Ledger:\n"))
    te_m1_gt_ledgers = sum(
        1 for r in te_m1_v24 if r["steps"][r["gt_local"]]["content"].startswith("Updated Ledger:\n")
    )
    assert te_m1_last_roles == {"Orchestrator": 90}, f"Expected 90/90 Orchestrator endings on TE-M1, got {te_m1_last_roles}"
    assert te_m1_gt_ledgers >= 40, f"Expected >=40 ledger GTs on TE-M1, got {te_m1_gt_ledgers}"

    return {
        "ww_hc": {"n": len(ww_hc_v24), "empty_steps": 0, **ww_hc_st},
        "ww_ag_merged": {"n": len(ww_ag_m), "empty_steps": 0, **ww_ag_m_st},
        "ww_ag_raw_term": {"n": len(ww_ag_rt), "empty_steps": _count_empty_steps(ww_ag_rt), **ww_ag_rt_st},
        "te_m1_v24": {
            "n": len(te_m1_v24),
            "empty_steps": 0,
            "last_step_roles": dict(te_m1_last_roles),
            "n_updated_ledger_steps": te_m1_ledger_steps,
            "n_gt_on_updated_ledger": te_m1_gt_ledgers,
            "load_counts": te_m1_v24_load["counts"],
            **te_m1_v24_st,
        },
        "te_m1_ledger_only_diag": {
            "n": len(te_m1_led),
            "empty_steps": _count_empty_steps(te_m1_led),
            "last_step_roles": dict(Counter(r["steps"][-1]["agent"] for r in te_m1_led)),
            "load_counts": te_m1_led_load["counts"],
            **te_m1_led_st,
        },
        "te_cap_v24": {"n": len(te_cap_v24), "empty_steps": 0, "load_counts": te_cap_load["counts"], **te_cap_st},
    }


def _upgrade_single_m1_row(args: tuple[dict[str, Any], Path]) -> tuple[dict[str, Any], dict[str, int]]:
    row, syn_root = args
    if str(row.get("view") or "") != "te_m1_view_v22":
        return row, {"skipped_non_te_view": 1}
    raw_dir = str(row.get("raw_llm_calls_dir") or "").strip()
    lc_dir: Path | None = None
    if raw_dir:
        p = Path(raw_dir)
        lc_dir = p if p.is_absolute() else (syn_root / p)
    ledgers = _extract_m1_ledgers(lc_dir)
    new_steps, st = upgrade_te_m1_steps_to_v24(row["steps"], ledgers)
    r2 = dict(row)
    r2["steps"] = new_steps
    r2["n_steps"] = len(new_steps)
    r2["last_step_chars"] = len(new_steps[-1]["content"]) if new_steps else 0
    r2["view"] = "te_m1_view_v24"
    return r2, st


def _upgrade_m1_split(
    src_m1: Path,
    dst_m1: Path,
    syn_root: Path,
    *,
    max_workers: int,
) -> dict[str, Any]:
    dst_m1.mkdir(parents=True, exist_ok=True)
    tr_in = _read_jsonl(src_m1 / "clean_hybrid_75_25_fixed_dual.jsonl")
    va_ww_in = _read_jsonl(src_m1 / "val_clean_ww_hc_view.jsonl")
    va_te_in = _read_jsonl(src_m1 / "val_clean_te_m1_view_v22.jsonl")

    t0 = time.time()
    tr_stats: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        tr_out: list[dict[str, Any]] = []
        for r2, st in ex.map(_upgrade_single_m1_row, [(r, syn_root) for r in tr_in]):
            tr_out.append(r2)
            for k, v in st.items():
                tr_stats[k] += int(v)

        va_te_out: list[dict[str, Any]] = []
        va_stats: Counter[str] = Counter()
        for r2, st in ex.map(_upgrade_single_m1_row, [(r, syn_root) for r in va_te_in]):
            va_te_out.append(r2)
            for k, v in st.items():
                va_stats[k] += int(v)

    _write_jsonl(tr_out, dst_m1 / "clean_hybrid_75_25_fixed_dual.jsonl")
    _write_jsonl(va_ww_in, dst_m1 / "val_clean_ww_hc_view.jsonl")
    _write_jsonl(va_te_out, dst_m1 / "val_clean_te_m1_view_v22.jsonl")

    # Verify strict 1:1 ID/task/outcome parity and ledger coverage
    assert [r["id"] for r in tr_out] == [r["id"] for r in tr_in]
    assert [r["outcome_y"] for r in tr_out] == [r["outcome_y"] for r in tr_in]
    assert [r["id"] for r in va_te_out] == [r["id"] for r in va_te_in]
    assert _count_empty_steps(tr_out) == 0 and _count_empty_steps(va_ww_in) == 0 and _count_empty_steps(va_te_out) == 0

    tr_has_ledger = sum(1 for r in tr_out if any(s["content"].startswith("Updated Ledger:\n") for s in r["steps"]))
    va_te_has_ledger = sum(1 for r in va_te_out if any(s["content"].startswith("Updated Ledger:\n") for s in r["steps"]))
    tr_te_ct_standalone = sum(
        1
        for r in tr_out
        if r.get("view") == "te_m1_view_v24"
        for s in r["steps"]
        if str(s.get("agent") or "").lower().replace("_", "") == "computerterminal"
    )
    assert tr_te_ct_standalone == 0, f"Found {tr_te_ct_standalone} standalone ComputerTerminal steps in te_m1_view_v24!"

    manifest = json.loads((src_m1 / "subsets_manifest.json").read_text(encoding="utf-8"))
    manifest["standardize_version"] = "StandardizeV2.4"
    manifest["v24_m1_upgrade"] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_train": len(tr_out),
        "train_views": dict(Counter(r.get("view") for r in tr_out)),
        "train_traces_with_updated_ledger": tr_has_ledger,
        "train_ledger_coverage_frac": round(tr_has_ledger / len(tr_out), 5),
        "val_te_traces_with_updated_ledger": va_te_has_ledger,
        "val_te_ledger_coverage_frac": round(va_te_has_ledger / len(va_te_out), 5),
        "te_m1_view_v24_standalone_ct": tr_te_ct_standalone,
        "train_upgrade_stats": dict(tr_stats),
        "val_te_upgrade_stats": dict(va_stats),
    }
    (dst_m1 / "subsets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest["v24_m1_upgrade"]


def _copy_and_verify_captain(src_cap: Path, dst_cap: Path) -> dict[str, Any]:
    dst_cap.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Any] = {}
    for fn in ("clean_hybrid_75_25_fixed_dual.jsonl", "val_clean_ww_ag_view.jsonl", "val_clean_te_cap_view.jsonl"):
        rows = _read_jsonl(src_cap / fn)
        n_empty = _count_empty_steps(rows)
        assert n_empty == 0, f"Unexpected {n_empty} empty steps in Captain {fn}"
        shutil.copy2(src_cap / fn, dst_cap / fn)
        counts[fn] = {"n": len(rows), "empty_steps": n_empty}
    manifest = json.loads((src_cap / "subsets_manifest.json").read_text(encoding="utf-8"))
    manifest["standardize_version"] = "StandardizeV2.4"
    (dst_cap / "subsets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-confound StandardizeV2.4 datasets in prepared_4k_v24/.")
    ap.add_argument("--out-dir", type=Path, default=REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push")
    ap.add_argument("--src-prep-subdir", default="prepared_4k_v23")
    ap.add_argument("--dst-prep-subdir", default="prepared_4k_v24")
    ap.add_argument("--max-workers", type=int, default=4)
    args = ap.parse_args()

    src_root = args.out_dir / args.src_prep_subdir
    dst_root = args.out_dir / args.dst_prep_subdir
    dst_root.mkdir(parents=True, exist_ok=True)
    if (src_root / "config.resolved.yaml").is_file():
        shutil.copy2(src_root / "config.resolved.yaml", dst_root / "config.resolved.yaml")

    t0 = time.time()
    eval_audit = _build_eval_splits_v24(
        data_root=REPO / "data/attribution",
        ocr_cache_path=REPO / "baselines/assets/te_m1_ocr_cache.json",
        dst_root=dst_root,
    )
    syn_root = REPO.parent / "multi-step-synthetic"
    m1_audit = _upgrade_m1_split(src_root / "m1", dst_root / "m1", syn_root, max_workers=max(1, min(4, args.max_workers)))
    cap_audit = _copy_and_verify_captain(src_root / "captain", dst_root / "captain")

    summary = {
        "standardize_version": "StandardizeV2.4",
        "src_prep": str(src_root.relative_to(REPO)),
        "dst_prep": str(dst_root.relative_to(REPO)),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "eval_audit": eval_audit,
        "m1_audit": m1_audit,
        "captain_audit": cap_audit,
    }
    (dst_root / "v24_upgrade_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
