"""Evaluate all Gate-1b step-matched, multi-seed, and component ablation runs."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils.step_value_lora import (
    evaluate_validity_scores,
    load_c005_eval_datasets,
    load_sharded_validity_scores,
)


def _metric_row(ev: dict) -> dict[str, float]:
    return {
        "val_auroc": float(ev["val"]["val_outcome_auroc_surv"]),
        "prm_step1": float(ev["prm800k_test"]["first_error_post"]["overall"]["all"]["step1"]),
        "prm_early": float(ev["prm800k_test"]["first_error_post"]["overall"]["early"]["step1"]),
        "prm_auroc1": float(ev["prm800k_test"]["first_error_post"]["overall"]["all"]["auroc_1st"]),
        "prm_offset": float(ev["prm800k_test"]["first_error_post"]["overall"]["all"]["offset"]),
        "prm_phat0": float(ev["prm800k_test"]["first_error_post"]["strata"]["p_hat_0"]["all"]["step1"])
        if "p_hat_0" in ev["prm800k_test"]["first_error_post"]["strata"]
        else float("nan"),
        "pb_loc": float(ev["processbench_test"]["localization"]["first_error_post"]["overall"]["step1"]),
        "pb_f1_youden": float(ev["processbench_test"]["f1_surv_youden"]["macro_f1"]["f1"]),
        "pb_f1_rawf1": float(ev["processbench_test"]["f1_surv_rawf1"]["macro_f1"]["f1"]),
        "act_step1": float(ev["actprm_test"]["first_error_post"]["overall"]["all"]["step1"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    datasets = load_c005_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    results: dict = {"smoke": args.smoke, "runs": {}, "grouped": {}}
    grouped_rows: dict[tuple[str, str], list[dict[str, float]]] = collections.defaultdict(list)

    for run_id in args.runs:
        ckpt_dir = args.out / "checkpoints" / run_id
        meta = json.loads((ckpt_dir / "train_metrics.json").read_text())
        best_step = int(meta["best_opt_step"])
        w_pos = float(meta["w_pos"])
        w_neg = float(meta["w_neg"])
        arm = str(meta["arm"])
        results["runs"][run_id] = {"train_meta": {k: meta[k] for k in ("arm", "seed", "best_opt_step", "best_val_bal_nll", "elapsed_min")}, "tags": {}}

        for tag in args.tags:
            actual_tag = f"step{best_step}" if (tag == "best" and f"step{best_step}" in args.tags) else tag
            scores_dir = args.out / "scores" / run_id / actual_tag
            if not scores_dir.exists():
                continue
            scored = {
                sname: load_sharded_validity_scores(scores_dir, sname, {str(r["id"]) for r in rows})
                for sname, rows in datasets.items()
            }
            ev = evaluate_validity_scores(datasets, scored, cal_split="prm800k_val", w_pos=w_pos, w_neg=w_neg)
            results["runs"][run_id]["tags"][tag] = ev
            grouped_rows[(arm, tag)].append(_metric_row(ev))

    for (arm, tag), rows in sorted(grouped_rows.items()):
        agg = {}
        for k in rows[0]:
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            agg[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals)), "n": int(len(rows))}
        results["grouped"].setdefault(arm, {})[tag] = agg

    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    lines = [
        "# C005 Gate-1b: Step-Matched, Multi-Seed & Component Ablation Summary",
        "",
        "| Arm | Checkpoint | n | Val AUROC | PRM800K Step@1 | PRM800K `p_hat=0` | PRM Offset | PB OOD Loc | PB Macro F1 (Youden / raw) | ActPRM OOD |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, by_tag in results["grouped"].items():
        for tag in args.tags:
            if tag not in by_tag:
                continue
            a = by_tag[tag]
            n = a["prm_step1"]["n"]
            sd = lambda k: f"±{a[k]['std']:.3f}" if n > 1 else ""
            lines.append(
                f"| `{arm}` | `{tag}` | {n} | {a['val_auroc']['mean']:.3f} | "
                f"**{a['prm_step1']['mean']:.3f}{sd('prm_step1')}** | {a['prm_phat0']['mean']:.3f}{sd('prm_phat0')} | "
                f"{a['prm_offset']['mean']:+.2f} | {a['pb_loc']['mean']:.3f}{sd('pb_loc')} | "
                f"**{a['pb_f1_youden']['mean']:.3f}{sd('pb_f1_youden')}** / {a['pb_f1_rawf1']['mean']:.3f} | "
                f"{a['act_step1']['mean']:.3f}{sd('act_step1')} |"
            )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
