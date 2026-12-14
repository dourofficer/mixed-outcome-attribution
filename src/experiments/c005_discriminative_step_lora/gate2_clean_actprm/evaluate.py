"""Evaluate all Clean Gate-2 arms across clean ActPRM, locked ActPRM, PRM800K OOD, and ProcessBench OOD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.utils.step_value_lora import (
    eval_failed_split_scores,
    evaluate_validity_scores,
    load_sharded_validity_scores,
)


def _pos_logit_profile(rows: list[dict], scored: dict[str, dict]) -> dict[str, float]:
    firsts, mids, lasts = [], [], []
    for r in rows:
        z = scored[str(r["id"])]["validity_logits"]
        if len(z) >= 3:
            firsts.append(float(z[0]))
            mids.append(float(np.mean(z[1:-1])))
            lasts.append(float(z[-1]))
    return {
        "first": round(float(np.mean(firsts)), 2) if firsts else float("nan"),
        "mid": round(float(np.mean(mids)), 2) if mids else float("nan"),
        "last": round(float(np.mean(lasts)), 2) if lasts else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--tags", nargs="+", default=["end", "best_auroc"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    results: dict = {"smoke": args.smoke, "arms": {}}
    lines = [
        "# C005 Clean Gate-2: Clean Mixed ActPRM (5k Tasks = 10k Traces) Summary",
        "",
        "| Arm | Ckpt (step) | Clean Val AUROC | ActPRM Clean Step@1 (early) | ActPRM Locked Step@1 (early) | ActPRM Offset | PRM800K OOD (early) | PB OOD Loc | PB Macro F1 (Youden / raw) | Logits `first/mid/last` (ActPRM) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for arm in args.arms:
        meta = json.loads((args.out / "checkpoints" / arm / "train_metrics.json").read_text())
        results["arms"][arm] = {
            "train_meta": {
                k: meta[k]
                for k in (
                    "arm",
                    "seed",
                    "n_train_pairs",
                    "n_train_traces",
                    "total_opt_steps",
                    "best_auroc_step",
                    "best_val_auroc",
                    "best_nll_step",
                    "best_val_bal_nll",
                    "elapsed_min",
                )
            },
            "tags": {},
        }
        for tag in args.tags:
            actual_tag = "end" if (tag == "best_auroc" and int(meta["best_auroc_step"]) == int(meta["total_opt_steps"]) and not (args.out / "scores" / arm / "best_auroc").exists()) else tag
            sdir = args.out / "scores" / arm / actual_tag
            if not sdir.exists():
                continue
            scored = {
                sname: load_sharded_validity_scores(sdir, sname, {str(r["id"]) for r in rows})
                for sname, rows in datasets.items()
            }
            ev = evaluate_validity_scores(
                datasets,
                scored,
                cal_split="actprm_clean_val",
                w_pos=float(meta["w_pos"]),
                w_neg=float(meta["w_neg"]),
            )
            ev["actprm_clean_test"] = eval_failed_split_scores(datasets["actprm_clean_test"], scored["actprm_clean_test"])
            ev["logit_profile_actprm_clean_test"] = _pos_logit_profile(
                datasets["actprm_clean_test"], scored["actprm_clean_test"]
            )
            ev["logit_profile_prm800k_test"] = _pos_logit_profile(datasets["prm800k_test"], scored["prm800k_test"])
            results["arms"][arm]["tags"][tag] = ev

            step_num = int(meta["total_opt_steps"]) if tag == "end" else int(meta["best_auroc_step"])
            val_auc = float(ev["val"]["val_outcome_auroc_surv"])
            ac_all = ev["actprm_clean_test"]["first_error_post"]["overall"]["all"]
            ac_ear = ev["actprm_clean_test"]["first_error_post"]["overall"]["early"]
            al_all = ev["actprm_test"]["first_error_post"]["overall"]["all"]
            al_ear = ev["actprm_test"]["first_error_post"]["overall"]["early"]
            prm_all = ev["prm800k_test"]["first_error_post"]["overall"]["all"]
            prm_ear = ev["prm800k_test"]["first_error_post"]["overall"]["early"]
            pb_loc = float(ev["processbench_test"]["localization"]["first_error_post"]["overall"]["step1"])
            pb_f1_y = float(ev["processbench_test"]["f1_surv_youden"]["macro_f1"]["f1"])
            pb_f1_r = float(ev["processbench_test"]["f1_surv_rawf1"]["macro_f1"]["f1"])
            lp = ev["logit_profile_actprm_clean_test"]
            lines.append(
                f"| `{arm}` | `{tag}` ({step_num}) | {val_auc:.3f} | "
                f"**{ac_all['step1']:.3f}** ({ac_ear['step1']:.3f}) | "
                f"**{al_all['step1']:.3f}** ({al_ear['step1']:.3f}) | {ac_all['offset']:+.2f} | "
                f"**{prm_all['step1']:.3f}** ({prm_ear['step1']:.3f}) | **{pb_loc:.3f}** | "
                f"**{pb_f1_y:.3f}** / {pb_f1_r:.3f} | "
                f"`{lp['first']:+.2f} / {lp['mid']:+.2f} / {lp['last']:+.2f}` |"
            )

    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
