"""Evaluate all Gate-2 scale-up arms across PRM800K test, ProcessBench OOD, and ActPRM test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.utils.step_value_lora import (
    evaluate_validity_scores,
    load_c005_eval_datasets,
    load_sharded_validity_scores,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    datasets = load_c005_eval_datasets(
        cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]), include_actprm_val=True
    )

    results: dict = {"smoke": args.smoke, "arms": {}}
    lines = [
        "# C005 Gate-2: ActPRM & Combined PRM800K+ActPRM Scale-Up Summary",
        "",
        "| Arm | Best Step | Val AUROC (cal) | PRM800K Step@1 (early) | PB OOD Loc | PB Macro F1 (Youden-cal / raw) | ActPRM Step@1 (early) | ActPRM Offset |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in args.arms:
        scores_dir = args.out / "scores" / arm
        scored = {
            sname: load_sharded_validity_scores(scores_dir, sname, {str(r["id"]) for r in rows})
            for sname, rows in datasets.items()
        }
        meta = json.loads((args.out / "checkpoints" / arm / "train_metrics.json").read_text())
        cal_split = "actprm_val" if arm.startswith("actprm_") else "prm800k_val"
        ev_primary = evaluate_validity_scores(
            datasets, scored, cal_split=cal_split, w_pos=float(meta["w_pos"]), w_neg=float(meta["w_neg"])
        )
        # Also evaluate alternate val calibration for full comparability
        alt_cal = "prm800k_val" if cal_split == "actprm_val" else "actprm_val"
        ev_alt = evaluate_validity_scores(
            datasets, scored, cal_split=alt_cal, w_pos=float(meta["w_pos"]), w_neg=float(meta["w_neg"])
        )
        results["arms"][arm] = {
            "train_meta": {
                k: meta[k] for k in ("best_opt_step", "best_val_bal_nll", "n_train_traces", "n_train_pairs", "elapsed_min")
            },
            "primary": ev_primary,
            "alt_cal_pb_f1_youden": ev_alt["processbench_test"]["f1_surv_youden"]["macro_f1"]["f1"],
            "alt_cal_split": alt_cal,
        }
        p_all = ev_primary["prm800k_test"]["first_error_post"]["overall"]["all"]
        p_ear = ev_primary["prm800k_test"]["first_error_post"]["overall"]["early"]
        pb_loc = ev_primary["processbench_test"]["localization"]["first_error_post"]["overall"]["step1"]
        pb_y = ev_primary["processbench_test"]["f1_surv_youden"]["macro_f1"]["f1"]
        pb_r = ev_primary["processbench_test"]["f1_surv_rawf1"]["macro_f1"]["f1"]
        a_all = ev_primary["actprm_test"]["first_error_post"]["overall"]["all"]
        a_ear = ev_primary["actprm_test"]["first_error_post"]["overall"]["early"]
        lines.append(
            f"| `{arm}` | {meta['best_opt_step']} | {ev_primary['val']['val_outcome_auroc_surv']:.3f} ({cal_split}) | "
            f"**{p_all['step1']:.3f}** ({p_ear['step1']:.3f}) | **{pb_loc:.3f}** | "
            f"**{pb_y:.3f}** / {pb_r:.3f} | **{a_all['step1']:.3f}** ({a_ear['step1']:.3f}) | {a_all['offset']:+.2f} |"
        )

    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
