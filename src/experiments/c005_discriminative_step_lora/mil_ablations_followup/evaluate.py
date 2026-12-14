"""Evaluate C005 MIL Ablation arms side by side with existing mixed & disjoint MIL references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.mil_ablations_followup.train import ABLATION_ARMS
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.evaluate import (
    _eval_split_all_readouts,
)
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.heads import (
    compute_all_readouts_from_record,
)
from src.utils.outcome_core import binary_auroc
from src.utils.processbench_eval import (
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import load_sharded_validity_scores

REFERENCE_ARMS = (
    ("m1_mil_mean_mixed", "assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/scores/m1_mil_mean/end"),
    ("m2_mil_hardmin_mixed", "assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/scores/m2_mil_hardmin/end"),
    ("m4_mil_abmil_mixed", "assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/scores/m4_mil_abmil/end"),
    ("m3_softmin_mixed", "assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/scores/m3_mil_softmin_lse/end"),
    ("m3_softmin_disjoint", "assets/experiments/c005_discriminative_step_lora/m3_softmin_followup/scores/m3_softmin_disjoint/end"),
)


def _eval_arm_dir(datasets: dict[str, list[dict]], sdir: Path) -> dict:
    out: dict = {"splits": {}}
    val_rows = datasets["actprm_clean_val"]
    val_sc = load_sharded_validity_scores(sdir, "actprm_clean_val", {str(r["id"]) for r in val_rows})
    ys = np.array([int(r["outcome_y"]) for r in val_rows], dtype=np.int64)
    bag_logits = np.array(
        [
            float(val_sc[str(r["id"])].get("bag_logit", val_sc[str(r["id"])].get("log_p_pass", 0.0)))
            for r in val_rows
        ],
        dtype=np.float64,
    )
    has_both = bool(ys.sum() > 0 and ys.sum() < len(ys))
    val_auroc = float(binary_auroc(ys, bag_logits)) if has_both else float("nan")
    thr_youden = float(calibrate_youden_threshold(-bag_logits, 1 - ys)) if has_both else 0.0
    out["val_outcome_auroc"] = val_auroc
    out["thr_youden"] = thr_youden

    for sp in ("actprm_clean_test", "actprm_test", "prm800k_test", "processbench_test"):
        rows = datasets[sp]
        sc = load_sharded_validity_scores(sdir, sp, {str(r["id"]) for r in rows})
        ev = _eval_split_all_readouts(rows, sc)
        if sp == "processbench_test":
            sample_ro = list(compute_all_readouts_from_record(sc[str(rows[0]["id"])]).keys())
            f1_by_ro: dict[str, float] = {}
            err_traj = [
                -float(sc[str(r["id"])].get("bag_logit", sc[str(r["id"])].get("log_p_pass", 0.0)))
                for r in rows
            ]
            for rk in sample_ro:
                sc_list = [compute_all_readouts_from_record(sc[str(r["id"])])[rk] for r in rows]
                f1_res = eval_processbench_f1(rows, sc_list, threshold=thr_youden, traj_scores=err_traj, mode="argmax_if_above")
                f1_by_ro[rk] = float(f1_res["macro_f1"]["f1"])
            ev["pb_f1_youden"] = f1_by_ro
            ev["pb_by_subset_prob_drop"] = eval_processbench_localization(
                rows, [compute_all_readouts_from_record(sc[str(r["id"])])["prob_drop"] for r in rows]
            )
        out["splits"][sp] = ev
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ABLATION_ARMS))
    ap.add_argument("--tags", nargs="+", default=["end", "best_auroc"])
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
            best_step = int(tm["best_auroc_step"])
            total_steps = int(tm["total_opt_steps"])
        for tag in args.tags:
            sdir = args.out / "scores" / arm / tag
            if not sdir.exists() and tag == "best_auroc" and best_step == total_steps:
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
        "# C005 MIL Ablations Follow-Up (Unnormalized Soft-Min + Disjoint Mean/Hard-Min/ABMIL)",
        "",
        "| Arm (`ckpt_end`) | Readout | Val AUROC | `actprm_test` Step@1 / AUROC | `prm800k_test` Step@1 / AUROC | `processbench` Step@1 / AUROC | `actprm_clean` Step@1 / AUROC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _append_rows(label: str, ev_arm: dict) -> None:
        vauc = ev_arm["val_outcome_auroc"]
        ro_keys = list(ev_arm["splits"]["actprm_test"]["readouts"].keys())
        for rk in ro_keys:
            at = ev_arm["splits"]["actprm_test"]["readouts"][rk]["overall"]["all"]
            pr = ev_arm["splits"]["prm800k_test"]["readouts"][rk]["overall"]["all"]
            pb = ev_arm["splits"]["processbench_test"]["readouts"][rk]["overall"]["all"]
            ac = ev_arm["splits"]["actprm_clean_test"]["readouts"][rk]["overall"]["all"]
            lines.append(
                f"| `{label}` | `{rk}` | {vauc:.4f} | "
                f"**{at['step1']:.3f}** / {at['auroc_1st']:.3f} | "
                f"**{pr['step1']:.3f}** / {pr['auroc_1st']:.3f} | "
                f"**{pb['step1']:.3f}** / {pb['auroc_1st']:.3f} | "
                f"**{ac['step1']:.3f}** / {ac['auroc_1st']:.3f} |"
            )

    for arm in args.arms:
        if "end" in results["arms"][arm]:
            _append_rows(arm, results["arms"][arm]["end"])
    for ref_name in results["references"]:
        _append_rows(ref_name, results["references"][ref_name])

    summary = "\n".join(lines) + "\n"
    (args.out / args.summary_name).write_text(summary)
    print(summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
