"""Download and normalize Qwen/ProcessBench into unified JSONL format.

Inputs
    config.resolved.yaml   resolved setup/dataset/processbench_v1.yaml and params

Outputs
    <out>/processbench_test.jsonl   one JSON object per ProcessBench trace matching prm800k/actprm schema
    <out>/stats.json                per-subset counts (total, erroneous, correct, step length stats)
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml
from datasets import load_dataset
from tqdm import tqdm


def normalize_processbench_row(row: dict, subset: str) -> dict:
    """Convert one HuggingFace Qwen/ProcessBench row into the repo's unified rollout schema."""
    steps = [str(s) for s in row["steps"]]
    label = int(row["label"])
    if label < -1 or label >= len(steps):
        raise ValueError(f"Invalid label {label} for trace {row.get('id')} with {len(steps)} steps")
    has_error = label >= 0
    orig_id = str(row["id"])
    return {
        "id": f"processbench__{subset}__{orig_id}",
        "task_id": f"processbench__{subset}__{orig_id}",
        "split": "test",
        "rollout_idx": 0,
        "prompt": str(row["problem"]),
        "steps": steps,
        "num_steps": len(steps),
        "outcome_y": 0 if has_error else 1,
        "task_pass_rate": 0.0 if has_error else 1.0,
        "has_error": has_error,
        "first_error_step": label,
        "error_steps": [label] if has_error else [],
        "subset": subset,
        "final_answer_correct": bool(row.get("final_answer_correct", not has_error)),
        "generator": str(row.get("generator", "")),
        "step_char_lens": [len(s) for s in steps],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ds_setup = cfg["setup"]["dataset"]["content"]
    hf_name = ds_setup["hf_dataset"]
    subsets = list(ds_setup["subsets"])
    smoke_per_subset = int((cfg.get("params") or {}).get("smoke_per_subset", 16))

    args.out.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out / "processbench_test.jsonl"
    out_stats = args.out / "stats.json"

    records: list[dict] = []
    stats: dict[str, dict] = {}
    for subset in tqdm(subsets, desc="ProcessBench subsets"):
        ds = load_dataset(hf_name, split=subset)
        if args.smoke:
            ds = ds.select(range(min(smoke_per_subset, len(ds))))
        sub_recs = [normalize_processbench_row(row, subset) for row in ds]
        records.extend(sub_recs)
        n_err = sum(1 for r in sub_recs if r["has_error"])
        n_cor = len(sub_recs) - n_err
        lens = [r["num_steps"] for r in sub_recs]
        stats[subset] = {
            "total": len(sub_recs),
            "n_err": n_err,
            "n_cor": n_cor,
            "mean_steps": float(statistics.mean(lens)) if lens else 0.0,
            "max_steps": max(lens) if lens else 0,
        }

    with out_jsonl.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats["overall"] = {
        "total": len(records),
        "n_err": sum(s["n_err"] for s in stats.values()),
        "n_cor": sum(s["n_cor"] for s in stats.values()),
    }
    out_stats.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
