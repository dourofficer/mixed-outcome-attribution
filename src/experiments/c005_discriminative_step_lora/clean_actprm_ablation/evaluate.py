"""Evaluate clean_actprm_ablation arms on failed-trace localization (Step@1, AUROC-1st, offset)."""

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
    ap.add_argument("--results-name", default="results.json")
    ap.add_argument("--summary-name", default="summary.md")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    results: dict = {"smoke": args.smoke, "arms": {}}
    lines = [
        "# C005 Clean ActPRM 5k Controlled Ablation — Failed-Trace Localization",
        "",
        "| Arm | Ckpt (step) | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | PRM800K Step@1 (early) / AUROC-1st | PB Loc Step@1 / AUROC-1st | ActPRM Offset | Logits `f/m/l` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for arm in args.arms:
        meta_path = args.out / "checkpoints" / arm / "train_metrics.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        best_tag = str(meta.get("best_tag", "best_auroc"))
        tags = ["end", best_tag]
        results["arms"][arm] = {
            "train_meta": {
                k: meta.get(k)
                for k in (
                    "arm", "seed", "n_train_pairs", "n_train_traces",
                    "lambda_pair", "lambda_match", "total_opt_steps",
                    "best_tag", "best_step", "best_val_auroc", "best_val_step_nll", "elapsed_min",
                )
            },
            "tags": {},
        }
        for tag in tags:
            actual_tag = (
                "end"
                if (
                    tag == best_tag
                    and int(meta.get("best_step", -1)) == int(meta["total_opt_steps"])
                    and not (args.out / "scores" / arm / best_tag).exists()
                )
                else tag
            )
            sdir = args.out / "scores" / arm / actual_tag
            if not sdir.exists():
                continue
            scored = {
                sname: load_sharded_validity_scores(sdir, sname, {str(r["id"]) for r in rows})
                for sname, rows in datasets.items()
            }
            ev = evaluate_validity_scores(
                datasets, scored, cal_split="actprm_clean_val",
                w_pos=float(meta["w_pos"]), w_neg=float(meta["w_neg"]),
            )
            ev["actprm_clean_test"] = eval_failed_split_scores(datasets["actprm_clean_test"], scored["actprm_clean_test"])
            ev["logit_profile_actprm_clean_test"] = _pos_logit_profile(
                datasets["actprm_clean_test"], scored["actprm_clean_test"]
            )
            results["arms"][arm]["tags"][tag] = ev

            step_num = int(meta["total_opt_steps"]) if tag == "end" else int(meta.get("best_step", 0))
            ac_all = ev["actprm_clean_test"]["first_error_post"]["overall"]["all"]
            ac_ear = ev["actprm_clean_test"]["first_error_post"]["overall"]["early"]
            al_all = ev["actprm_test"]["first_error_post"]["overall"]["all"]
            prm_all = ev["prm800k_test"]["first_error_post"]["overall"]["all"]
            prm_ear = ev["prm800k_test"]["first_error_post"]["overall"]["early"]
            pb_ov = ev["processbench_test"]["localization"]["first_error_post"]["overall"]
            lp = ev["logit_profile_actprm_clean_test"]
            lines.append(
                f"| `{arm}` | `{tag}` ({step_num}) | "
                f"**{ac_all['step1']:.3f}** ({ac_ear['step1']:.3f}) / {ac_all['auroc_1st']:.3f} | "
                f"{al_all['step1']:.3f} / {al_all['auroc_1st']:.3f} | "
                f"**{prm_all['step1']:.3f}** ({prm_ear['step1']:.3f}) / {prm_all['auroc_1st']:.3f} | "
                f"**{pb_ov['step1']:.3f}** / {pb_ov['auroc_1st']:.3f} | "
                f"{ac_all['offset']:+.2f} | "
                f"`{lp['first']:+.2f}/{lp['mid']:+.2f}/{lp['last']:+.2f}` |"
            )

    (args.out / args.results_name).write_text(json.dumps(results, indent=2) + "\n")
    (args.out / args.summary_name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
