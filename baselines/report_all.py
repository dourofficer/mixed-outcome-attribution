"""Aggregate all cached predictions.jsonl runs into unified JSON and Markdown tables.

Usage
-----
    python -m baselines.report_all --output-root baselines/outputs --data-root /path/to/data
    python -m baselines.report_all --output-root baselines/outputs --save-prefix baselines/outputs/final_report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Support running both as `python -m baselines.report_all` and `python baselines/report_all.py`.
_REPO_PARENT = str(Path(__file__).resolve().parents[1])
if _REPO_PARENT not in sys.path:
    sys.path.insert(0, _REPO_PARENT)

from baselines.shared.datasets import ALL_SPLITS, RECAST_WW_AG_EXCLUDED, load_split
from baselines.shared.evaluator import evaluate_predictions, format_markdown_table
from baselines.shared.runner import TraceCacheWriter


def discover_prediction_files(output_root: Path) -> list[Path]:
    return sorted(output_root.rglob("predictions.jsonl"))


def aggregate_reports(
    output_root: str | Path,
    *,
    data_root: str | Path | None = None,
    models: set[str] | None = None,
    splits: set[str] | None = None,
    methods: set[str] | None = None,
    trace_formats: set[str] | None = None,
    gt_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Scan output_root for predictions.jsonl files and evaluate every (format, gt, model, split, method)."""
    root = Path(output_root)
    expected_cache: dict[tuple[str, str], tuple[list[str], list[str]]] = {}

    def _get_expected(split: str, trace_format: str) -> tuple[list[str] | None, list[str] | None]:
        if data_root is None or split not in ALL_SPLITS:
            return None, None
        key = (split, trace_format)
        if key not in expected_cache:
            recs = load_split(split, data_root, trace_format=trace_format)
            all_ids = [r["id"] for r in recs]
            rc_ids = [r["id"] for r in recs if not r.get("recast_excluded", False)]
            expected_cache[key] = (all_ids, rc_ids)
        return expected_cache[key]

    rows: list[dict[str, Any]] = []
    for pred_path in discover_prediction_files(root):
        run_dir = pred_path.parent
        meta_path = run_dir / "_run_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        rel_parts = run_dir.relative_to(root).parts
        # Standard layout: <trace_format>/<gt_tag>/<model>/<split>/<method>
        if len(rel_parts) >= 5:
            trace_format = meta.get("trace_format") or rel_parts[-5]
            gt_tag = rel_parts[-4]
            model = meta.get("model") or rel_parts[-3]
            split = meta.get("split") or rel_parts[-2]
            method = meta.get("method") or rel_parts[-1]
            include_gt = bool(meta.get("gt_in_prompt", gt_tag == "with_gt"))
        else:
            trace_format = str(meta.get("trace_format") or "unified")
            model = str(meta.get("model") or "unknown")
            split = str(meta.get("split") or "unknown")
            method = str(meta.get("method") or run_dir.name)
            include_gt = bool(meta.get("gt_in_prompt", False))

        if models and model not in models:
            continue
        if splits and split not in splits:
            continue
        if methods and method not in methods:
            continue
        if trace_formats and trace_format not in trace_formats:
            continue
        if gt_filter == "with_gt" and not include_gt:
            continue
        if gt_filter == "no_gt" and include_gt:
            continue

        preds = TraceCacheWriter(run_dir).load_existing()
        exp_all, exp_recast = _get_expected(split, trace_format)

        metrics = evaluate_predictions(preds, expected_ids=exp_all)
        rows.append(
            {
                "model": model,
                "split": split,
                "method": method,
                "trace_format": trace_format,
                "gt_in_prompt": include_gt,
                "predictions_path": str(pred_path),
                **metrics,
            }
        )

        # Always report the WW-AG ReCast n=124 subset (excluding 14.json and 59.json) alongside full WW-AG.
        if split == "ww_ag":
            if exp_recast is not None:
                rc_ids = exp_recast
            else:
                rc_ids = sorted(
                    tid
                    for tid, doc in preds.items()
                    if not doc.get("recast_excluded", False) and str(tid) not in RECAST_WW_AG_EXCLUDED
                )
            if rc_ids and len(rc_ids) < metrics["n_expected"]:
                rc_metrics = evaluate_predictions(preds, expected_ids=rc_ids)
                rows.append(
                    {
                        "model": model,
                        "split": "ww_ag_recast124",
                        "method": method,
                        "trace_format": trace_format,
                        "gt_in_prompt": include_gt,
                        "predictions_path": str(pred_path),
                        **rc_metrics,
                    }
                )

    rows.sort(
        key=lambda r: (
            str(r["trace_format"]),
            not bool(r["gt_in_prompt"]),
            str(r["model"]),
            str(r["split"]),
            str(r["method"]),
        )
    )
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Aggregate prompting baseline results into JSON and Markdown tables.")
    p.add_argument("--output-root", default="baselines/outputs", help="Root directory holding cached runs.")
    p.add_argument("--data-root", default=None,
                   help="Optional data root to verify exact expected trace denominators (recommended).")
    p.add_argument("--models", nargs="+", default=None, help="Filter to specific model names.")
    p.add_argument("--splits", nargs="+", default=None, help="Filter to specific splits.")
    p.add_argument("--methods", nargs="+", default=None, help="Filter to specific methods.")
    p.add_argument("--trace-formats", nargs="+", default=None, help="Filter to specific trace formats.")
    p.add_argument("--gt", choices=["with_gt", "no_gt"], default=None, help="Filter to with_gt or no_gt.")
    p.add_argument("--save-prefix", default=None,
                   help="Prefix for writing <prefix>.json and <prefix>.md (default: <output-root>/summary).")
    args = p.parse_args(argv)

    rows = aggregate_reports(
        args.output_root,
        data_root=args.data_root,
        models=set(args.models) if args.models else None,
        splits=set(args.splits) if args.splits else None,
        methods=set(args.methods) if args.methods else None,
        trace_formats=set(args.trace_formats) if args.trace_formats else None,
        gt_filter=args.gt,
    )

    if not rows:
        print(f"No predictions.jsonl files found under {args.output_root}")
        return

    md_table = format_markdown_table(rows)
    print(md_table)

    prefix = Path(args.save_prefix) if args.save_prefix else (Path(args.output_root) / "summary")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")

    json_path.write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(
        "# Prompting Baselines Evaluation Summary\n\n" + md_table + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
