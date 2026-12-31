"""Build StandardizeV2.5 (`prepared_4k_v25/`) omitting ONLY Captain `"Select next speaker: ..."` steps.

Inputs
    --src-prep   frozen StandardizeV2.4 prepared dir (`prepared_4k_v24/`) — read-only, never modified
    --dst-prep   new StandardizeV2.5 prepared dir (`assets/experiments/c010_agentic_mil_full/p234_method_design/prepared_4k_v25`)

Outputs
    <dst>/eval_te_cap_v25.jsonl                    all n=85 TE-Cap traces with Select-next-speaker steps omitted
                                                   (orig_step_map preserved so 4/85 GT routing steps stay in n=85 as misses)
    <dst>/captain/clean_hybrid_75_25_fixed_dual.jsonl   4,000 Captain train traces with Select-next-speaker omitted
    <dst>/captain/val_clean_te_cap_view.jsonl           440 Captain TE-Cap val traces with Select-next-speaker omitted
    <dst>/captain/val_clean_ww_ag_view.jsonl            symlink to v24 (0 Select-next-speaker steps)
    <dst>/m1, eval_ww_hc_v22.jsonl, eval_te_m1_*.jsonl, eval_ww_ag_merged*.jsonl   symlinks to untouched v24 files
    <dst>/v25_upgrade_audit.json                   exact step/GT/integrity audit report
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[4]
DEFAULT_SRC = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepared_4k_v24"
DEFAULT_DST = REPO / "assets/experiments/c010_agentic_mil_full/p234_method_design/prepared_4k_v25"


def is_select_next_speaker_step(step: dict[str, Any]) -> bool:
    """Return True strictly for AutoGen GroupChatManager `"Select next speaker: ..."` routing calls."""
    content = str(step.get("content") or "").strip()
    return content.startswith("Select next speaker:")


def strip_select_next_speaker_record(rec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Omit ONLY `"Select next speaker: ..."` steps from one trajectory record, preserving orig_step_map alignment."""
    steps_in = list(rec.get("steps") or [])
    orig_map_in = rec.get("orig_step_map")
    if orig_map_in is not None and len(orig_map_in) != len(steps_in):
        raise ValueError(
            f"Record {rec.get('id')}: orig_step_map length {len(orig_map_in)} != steps length {len(steps_in)}"
        )

    kept_steps: list[dict[str, Any]] = []
    kept_omap: list[int] = []
    n_removed = 0
    for idx, st in enumerate(steps_in):
        if is_select_next_speaker_step(st):
            n_removed += 1
            continue
        new_st = dict(st)
        new_st["index"] = len(kept_steps)
        kept_steps.append(new_st)
        if orig_map_in is not None:
            kept_omap.append(int(orig_map_in[idx]))

    if not kept_steps:
        raise ValueError(f"Record {rec.get('id')} has 0 steps remaining after removing Select-next-speaker steps")

    out = dict(rec)
    out["steps"] = kept_steps
    out["n_steps"] = len(kept_steps)
    if orig_map_in is not None:
        out["orig_step_map"] = kept_omap

    gt_preserved = 0
    gt_omitted = 0
    if "gt_orig" in out and orig_map_in is not None:
        if int(out["gt_orig"]) in kept_omap:
            gt_preserved = 1
        else:
            gt_omitted = 1

    return out, {
        "steps_before": len(steps_in),
        "steps_after": len(kept_steps),
        "steps_removed": n_removed,
        "gt_preserved": gt_preserved,
        "gt_omitted": gt_omitted,
    }


def _filter_jsonl(src_path: Path, dst_path: Path) -> dict[str, Any]:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    steps_before = 0
    steps_after = 0
    steps_removed = 0
    gt_preserved = 0
    gt_omitted = 0
    omitted_gt_ids: list[str] = []

    with src_path.open("r", encoding="utf-8") as fin, dst_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            new_rec, st = strip_select_next_speaker_record(rec)
            fout.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
            n_rows += 1
            steps_before += st["steps_before"]
            steps_after += st["steps_after"]
            steps_removed += st["steps_removed"]
            gt_preserved += st["gt_preserved"]
            gt_omitted += st["gt_omitted"]
            if st["gt_omitted"]:
                omitted_gt_ids.append(str(rec.get("id")))

    return {
        "n_rows": n_rows,
        "steps_before": steps_before,
        "steps_after": steps_after,
        "steps_removed": steps_removed,
        "gt_preserved": gt_preserved,
        "gt_omitted_select_next_speaker": gt_omitted,
        "omitted_gt_ids": omitted_gt_ids,
    }


def _ensure_symlink(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    os.symlink(target.resolve(), link_path)


def build_prepared_v25(src_prep: Path, dst_prep: Path) -> dict[str, Any]:
    t0 = time.time()
    dst_prep.mkdir(parents=True, exist_ok=True)
    (dst_prep / "captain").mkdir(parents=True, exist_ok=True)

    # Symlink untouched M1 data & non-TE-Cap evaluation splits directly from frozen prepared_4k_v24/.
    _ensure_symlink(src_prep / "m1", dst_prep / "m1")
    for fname in (
        "eval_ww_hc_v22.jsonl",
        "eval_te_m1_v22.jsonl",
        "eval_te_m1_raw_role_v22.jsonl",
        "eval_te_m1_ledger_only_diag.jsonl",
        "eval_ww_ag_merged.jsonl",
        "eval_ww_ag_merged_raw_term.jsonl",
    ):
        _ensure_symlink(src_prep / fname, dst_prep / fname)
    _ensure_symlink(src_prep / "captain" / "val_clean_ww_ag_view.jsonl", dst_prep / "captain" / "val_clean_ww_ag_view.jsonl")
    if (src_prep / "captain" / "subsets_manifest.json").is_file():
        _ensure_symlink(src_prep / "captain" / "subsets_manifest.json", dst_prep / "captain" / "subsets_manifest.json")

    audit = {
        "standardize_version": "StandardizeV2.5",
        "change": "Omit ONLY Captain AutoGen 'Select next speaker: ...' routing steps from TE-Cap eval, val_clean_te_cap_view, and Captain training data while keeping all n=85 TE-Cap traces and exact orig_step_map indices.",
        "src_prep": str(src_prep),
        "dst_prep": str(dst_prep),
        "files": {
            "eval_te_cap_v25.jsonl": _filter_jsonl(src_prep / "eval_te_cap_v22.jsonl", dst_prep / "eval_te_cap_v25.jsonl"),
            "captain/val_clean_te_cap_view.jsonl": _filter_jsonl(
                src_prep / "captain" / "val_clean_te_cap_view.jsonl",
                dst_prep / "captain" / "val_clean_te_cap_view.jsonl",
            ),
            "captain/clean_hybrid_75_25_fixed_dual.jsonl": _filter_jsonl(
                src_prep / "captain" / "clean_hybrid_75_25_fixed_dual.jsonl",
                dst_prep / "captain" / "clean_hybrid_75_25_fixed_dual.jsonl",
            ),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (dst_prep / "v25_upgrade_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build StandardizeV2.5 prepared_4k_v25 without Select-next-speaker steps.")
    parser.add_argument("--src-prep", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst-prep", type=Path, default=DEFAULT_DST)
    args = parser.parse_args()

    audit = build_prepared_v25(args.src_prep, args.dst_prep)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
