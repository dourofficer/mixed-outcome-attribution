"""Evaluate step_supervised_lora across PRM800K test, ProcessBench OOD, and ActPRM OOD."""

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
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    datasets = load_c005_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))
    scores_dir = args.out / "scores"
    scored = {
        name: load_sharded_validity_scores(scores_dir, name, {str(r["id"]) for r in rows})
        for name, rows in datasets.items()
    }
    train_meta = json.loads((args.out / "checkpoints" / "train_metrics.json").read_text())
    ev = evaluate_validity_scores(datasets, scored, cal_split="prm800k_val", w_pos=1.0, w_neg=1.0)
    results = {
        "arm": "step_supervised_lora",
        "smoke": args.smoke,
        "train_meta": {
            "best_opt_step": train_meta["best_opt_step"],
            "best_val_step_nll": train_meta["best_val_step_nll"],
            "elapsed_min": train_meta["elapsed_min"],
        },
        **ev,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    p_all = ev["prm800k_test"]["first_error_post"]["overall"]["all"]
    p_ear = ev["prm800k_test"]["first_error_post"]["overall"]["early"]
    p_nz = ev["prm800k_test"]["neg_logit"]["overall"]["all"]["step1"]
    pb_loc = ev["processbench_test"]["localization"]["first_error_post"]["overall"]["step1"]
    pb_nz = ev["processbench_test"]["localization"]["neg_logit"]["overall"]["step1"]
    pb_y = ev["processbench_test"]["f1_surv_youden"]["macro_f1"]["f1"]
    pb_r = ev["processbench_test"]["f1_surv_rawf1"]["macro_f1"]["f1"]
    a_all = ev["actprm_test"]["first_error_post"]["overall"]["all"]
    a_ear = ev["actprm_test"]["first_error_post"]["overall"]["early"]

    summary = "\n".join(
        [
            "# C005 Matched-Architecture Step-Level Supervised LoRA Reference",
            "",
            f"Best val step-NLL @ step `{train_meta['best_opt_step']}` (`{train_meta['best_val_step_nll']:.4f}`, val outcome AUROC `{ev['val']['val_outcome_auroc_surv']:.3f}`).",
            "",
            "| Readout | PRM800K Step@1 (early) | PRM800K AUROC-1st | PRM800K Offset | PB OOD Loc | PB Macro F1 (Youden / raw-F1) | ActPRM OOD Step@1 (early) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| `first_error_post` | **{p_all['step1']:.3f}** ({p_ear['step1']:.3f}) | {p_all['auroc_1st']:.3f} | {p_all['offset']:+.2f} | **{pb_loc:.3f}** | **{pb_y:.3f}** / {pb_r:.3f} | **{a_all['step1']:.3f}** ({a_ear['step1']:.3f}) |",
            f"| `neg_logit` | {p_nz:.3f} | {ev['prm800k_test']['neg_logit']['overall']['all']['auroc_1st']:.3f} | {ev['prm800k_test']['neg_logit']['overall']['all']['offset']:+.2f} | {pb_nz:.3f} | — | {ev['actprm_test']['neg_logit']['overall']['all']['step1']:.3f} |",
            "",
        ]
    )
    (args.out / "summary.md").write_text(summary)
    print(
        f"[step_supervised_lora] val_auc={ev['val']['val_outcome_auroc_surv']:.3f} | "
        f"PRM={p_all['step1']:.3f} (negz={p_nz:.3f}, auc={p_all['auroc_1st']:.3f}) | "
        f"PB_loc={pb_loc:.3f} PB_F1(Y)={pb_y:.3f} | ActPRM={a_all['step1']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
