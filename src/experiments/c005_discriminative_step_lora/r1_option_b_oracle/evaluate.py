"""Evaluate C005 Option B Step-Supervised Oracles alongside Soft-Min MIL and prior R1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.evaluate import (
    _eval_split_all_readouts,
)
from src.experiments.c005_discriminative_step_lora.r1_option_b_oracle.train import ORACLE_ARMS
from src.utils.step_value_lora import load_sharded_validity_scores

REFERENCE_ARMS = (
    ("r1_masked_bce_prev", "assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/scores/r1_step_supervised/end"),
    ("m3_softmin_mixed", "assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/scores/m3_mil_softmin_lse/end"),
)


def _eval_arm_dir(datasets: dict[str, list[dict]], sdir: Path) -> dict:
    out: dict = {"splits": {}}
    for sp in ("actprm_clean_test", "actprm_test", "prm800k_test", "processbench_test"):
        rows = datasets[sp]
        sc = load_sharded_validity_scores(sdir, sp, {str(r["id"]) for r in rows})
        ev = _eval_split_all_readouts(rows, sc)

        # Logit profile on failed traces
        f_rows = [r for r in rows if int(r.get("first_error_step", -1)) >= 0]
        pre_z, fe_z, post_z, last_min = [], [], [], []
        for r in f_rows:
            z = np.array(sc[str(r["id"])]["validity_logits"], dtype=np.float64)
            fe = int(r["first_error_step"])
            if fe >= len(z):
                continue
            fe_z.append(float(z[fe]))
            if fe > 0:
                pre_z.append(float(z[:fe].mean()))
            if fe < len(z) - 1:
                post_z.append(float(z[fe + 1 :].mean()))
            last_min.append(1.0 if int(np.argmin(z)) == len(z) - 1 else 0.0)
        ev["logit_profile"] = {
            "pre_mean": float(np.mean(pre_z)) if pre_z else float("nan"),
            "fe_mean": float(np.mean(fe_z)) if fe_z else float("nan"),
            "post_mean": float(np.mean(post_z)) if post_z else float("nan"),
            "argmin_last_frac": float(np.mean(last_min)) if last_min else float("nan"),
        }
        out["splits"][sp] = ev
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ORACLE_ARMS))
    ap.add_argument("--tags", nargs="+", default=["end", "best_val"])
    ap.add_argument("--results-name", default="results.json")
    ap.add_argument("--summary-name", default="summary.md")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    results: dict = {"arms": {}, "references": {}}
    for arm in args.arms:
        results["arms"][arm] = {}
        tm_path = args.out / "checkpoints" / arm / "train_metrics.json"
        best_step = None
        total_steps = None
        if tm_path.exists():
            tm = json.loads(tm_path.read_text())
            best_step = int(tm["best_val_step"])
            total_steps = int(tm["total_opt_steps"])
        for tag in args.tags:
            sdir = args.out / "scores" / arm / tag
            if not sdir.exists() and tag == "best_val" and best_step == total_steps:
                sdir = args.out / "scores" / arm / "end"
            if sdir.exists():
                results["arms"][arm][tag] = _eval_arm_dir(datasets, sdir)

    if not args.smoke:
        for ref_name, ref_path in REFERENCE_ARMS:
            p = Path(ref_path)
            if p.exists():
                results["references"][ref_name] = _eval_arm_dir(datasets, p)

    (args.out / args.results_name).write_text(json.dumps(results, indent=2) + "\n")

    lines = [
        "# C005 Option B Step-Supervised Oracles (10k Failed Traces: Non-First-Error BCE & 1-of-T Softmax)",
        "",
        "| Arm (`ckpt_end`) | Readout | `actprm_test` Step@1 / AUROC | `prm800k_test` Step@1 / AUROC | `processbench` Step@1 / AUROC | `actprm_clean` Step@1 / AUROC | `argmin==last` (ActPRM) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _append_rows(label: str, ev_arm: dict) -> None:
        ro_keys = [k for k in ("neg_logit", "prob_drop", "first_error_post") if k in ev_arm["splits"]["actprm_test"]["readouts"]]
        last_frac = ev_arm["splits"]["actprm_test"]["logit_profile"]["argmin_last_frac"]
        for rk in ro_keys:
            at = ev_arm["splits"]["actprm_test"]["readouts"][rk]["overall"]["all"]
            pr = ev_arm["splits"]["prm800k_test"]["readouts"][rk]["overall"]["all"]
            pb = ev_arm["splits"]["processbench_test"]["readouts"][rk]["overall"]["all"]
            ac = ev_arm["splits"]["actprm_clean_test"]["readouts"][rk]["overall"]["all"]
            lines.append(
                f"| `{label}` | `{rk}` | "
                f"**{at['step1']:.3f}** / {at['auroc_1st']:.3f} | "
                f"**{pr['step1']:.3f}** / {pr['auroc_1st']:.3f} | "
                f"**{pb['step1']:.3f}** / {pb['auroc_1st']:.3f} | "
                f"**{ac['step1']:.3f}** / {ac['auroc_1st']:.3f} | "
                f"{last_frac:.3f} |"
            )

    for arm in args.arms:
        if "end" in results["arms"][arm]:
            _append_rows(arm, results["arms"][arm]["end"])
        if "best_val" in results["arms"][arm] and results["arms"][arm]["best_val"] != results["arms"][arm].get("end"):
            _append_rows(f"{arm} (best_val)", results["arms"][arm]["best_val"])
    for ref_name in results["references"]:
        _append_rows(ref_name, results["references"][ref_name])

    summary = "\n".join(lines) + "\n"
    (args.out / args.summary_name).write_text(summary)
    print(summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
