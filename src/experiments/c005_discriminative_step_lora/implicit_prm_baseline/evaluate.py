"""Evaluate Implicit PRM baselines (I1 CE, I2 DPO) across all readouts and all 4 failed-trace benchmarks."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import yaml

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.core import (
    compute_implicit_prm_readouts,
)
from src.utils.outcome_core import binary_auroc, eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import load_sharded_validity_scores

READOUT_ORDER = ("neg_step_reward", "neg_step_reward_norm", "neg_prefix_reward", "first_error_post")


def _eval_split(rows: list[dict], scored: dict[str, dict], beta: float) -> dict:
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(int(r["outcome_y"]))
    task_mixed = {tid: (0 < sum(ys) < len(ys)) for tid, ys in by_task.items()}

    fail_rows = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    fe = np.array([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in fail_rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    mixed_flags = np.array([task_mixed[str(r["task_id"])] for r in fail_rows], dtype=bool)

    by_ro: dict[str, list[np.ndarray]] = {k: [] for k in READOUT_ORDER}
    for r in fail_rows:
        rec = scored[str(r["id"])]
        ro = compute_implicit_prm_readouts(
            rec["pol_step_logps"], rec["ref_step_logps"], rec["step_tok_lens"], beta
        )
        for k in READOUT_ORDER:
            by_ro[k].append(np.asarray(ro[k], dtype=np.float64))

    out: dict = {"n_total": len(rows), "n_failed_labeled": len(fail_rows), "readouts": {}}
    for rname, sc_list in by_ro.items():
        res = eval_scores_all_and_early(sc_list, fe, lens, ems)
        strata = {}
        for sname, mask in (("p_hat_0", ~mixed_flags), ("mixed", mixed_flags)):
            idx = np.where(mask)[0]
            if len(idx) > 0:
                strata[sname] = eval_scores_all_and_early(
                    [sc_list[i] for i in idx], fe[idx], lens[idx], [ems[i] for i in idx]
                )
        out["readouts"][rname] = {"overall": res, "strata": strata}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--tags", nargs="+", default=["end", "best_auroc"])
    ap.add_argument("--results-name", default="results.json")
    ap.add_argument("--summary-name", default="summary.md")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    beta = float(params["beta"])
    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    results: dict = {"smoke": args.smoke, "beta": beta, "arms": {}}
    lines = [
        "# C005 Implicit PRM Baselines (Yuan et al., 2024: I1 CE & I2 DPO)",
        "",
        f"All arms trained on Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `seed=20261209`, `beta={beta}`).",
        "",
        "| Arm (ckpt) | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for arm in args.arms:
        meta = json.loads((args.out / "checkpoints" / arm / "train_metrics.json").read_text())
        results["arms"][arm] = {
            "train_meta": {
                k: meta[k]
                for k in (
                    "arm",
                    "seed",
                    "beta",
                    "lr_lora",
                    "n_train_pairs",
                    "n_train_traces",
                    "total_opt_steps",
                    "best_auroc_step",
                    "best_val_auroc",
                    "best_bce_step",
                    "best_val_bce",
                    "elapsed_min",
                )
            },
            "tags": {},
        }
        for tag in args.tags:
            actual_tag = (
                "end"
                if (
                    tag == "best_auroc"
                    and int(meta["best_auroc_step"]) == int(meta["total_opt_steps"])
                    and not (args.out / "scores" / arm / "best_auroc").exists()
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

            val_rows = datasets["actprm_clean_val"]
            val_y = np.array([int(r["outcome_y"]) for r in val_rows], dtype=np.int64)
            val_r = np.array([float(scored["actprm_clean_val"][str(r["id"])]["traj_reward"]) for r in val_rows], dtype=np.float64)
            val_err = -val_r
            val_is_err = 1 - val_y
            val_auroc = float(binary_auroc(val_y, val_r)) if (val_y.sum() > 0 and val_y.sum() < len(val_y)) else float("nan")
            thr_y = float(calibrate_youden_threshold(val_err, val_is_err))
            thr_r = float(calibrate_error_threshold(val_err, val_is_err))

            pb_rows = datasets["processbench_test"]
            pb_by_ro: dict[str, list[np.ndarray]] = {k: [] for k in READOUT_ORDER}
            pb_err: list[float] = []
            for r in pb_rows:
                rec = scored["processbench_test"][str(r["id"])]
                ro = compute_implicit_prm_readouts(
                    rec["pol_step_logps"], rec["ref_step_logps"], rec["step_tok_lens"], beta
                )
                for k in READOUT_ORDER:
                    pb_by_ro[k].append(np.asarray(ro[k], dtype=np.float64))
                pb_err.append(-float(rec["traj_reward"]))

            ev = {
                "val": {"n_total": len(val_rows), "val_outcome_auroc": val_auroc, "thr_youden": thr_y, "thr_rawf1": thr_r},
                "actprm_clean_test": _eval_split(datasets["actprm_clean_test"], scored["actprm_clean_test"], beta),
                "actprm_test": _eval_split(datasets["actprm_test"], scored["actprm_test"], beta),
                "prm800k_test": _eval_split(datasets["prm800k_test"], scored["prm800k_test"], beta),
                "processbench_test": {
                    "n_total": len(pb_rows),
                    "localization": {k: eval_processbench_localization(pb_rows, sc) for k, sc in pb_by_ro.items()},
                    "f1_youden": {
                        k: eval_processbench_f1(pb_rows, sc, threshold=thr_y, traj_scores=pb_err, mode="argmax_if_above")
                        for k, sc in pb_by_ro.items()
                    },
                    "f1_rawf1": {
                        k: eval_processbench_f1(pb_rows, sc, threshold=thr_r, traj_scores=pb_err, mode="argmax_if_above")
                        for k, sc in pb_by_ro.items()
                    },
                },
            }
            results["arms"][arm]["tags"][tag] = ev

            step_num = int(meta["total_opt_steps"]) if tag == "end" else int(meta["best_auroc_step"])
            for ro in READOUT_ORDER:
                ac_a = ev["actprm_clean_test"]["readouts"][ro]["overall"]["all"]
                ac_e = ev["actprm_clean_test"]["readouts"][ro]["overall"]["early"]
                al_a = ev["actprm_test"]["readouts"][ro]["overall"]["all"]
                pr_a = ev["prm800k_test"]["readouts"][ro]["overall"]["all"]
                pr_e = ev["prm800k_test"]["readouts"][ro]["overall"]["early"]
                pb_loc = ev["processbench_test"]["localization"][ro]["overall"]
                pb_f1 = float(ev["processbench_test"]["f1_youden"][ro]["macro_f1"]["f1"])
                lines.append(
                    f"| `{arm} ({tag}@{step_num})` | `{ro}` | {val_auroc:.3f} | "
                    f"**{ac_a['step1']:.3f}** ({ac_e['step1']:.3f}) / {ac_a['auroc_1st']:.3f} | "
                    f"{al_a['step1']:.3f} / {al_a['auroc_1st']:.3f} | {ac_a['offset']:+.2f} | "
                    f"**{pr_a['step1']:.3f}** ({pr_e['step1']:.3f}) / {pr_a['auroc_1st']:.3f} | "
                    f"**{pb_loc['step1']:.3f}** / {pb_loc['auroc_1st']:.3f} | {pb_f1:.3f} |"
                )

    (args.out / args.results_name).write_text(json.dumps(results, indent=2) + "\n")
    (args.out / args.summary_name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
