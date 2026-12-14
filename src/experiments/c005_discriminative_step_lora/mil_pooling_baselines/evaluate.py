"""Evaluate MIL Pooling Baselines and build the full Training-Aggregator x Test-Time-Readout matrix.

Evaluates every MIL arm (M1 Mean, M2 Hard-Min, M3 Smooth-Min LSE, M4 Gated-Attn ABMIL) under all
parameter-free test-time readouts:
  - neg_logit        : -z_t
  - prob_drop        : p_{t-1} - p_t  (p_t = sigmoid(z_t), p_{-1} = 1)
  - first_error_post : log q_t = -softplus(z_t) - sum_{u<t} softplus(-z_u)
  - abmil_attn       : a_t  (M4 only)
  - abmil_signed     : -a_t * (w_c^T h_t)  (M4 only)

In full (non-smoke) mode, also loads existing saved ckpt_end scores from C005 survival / step-supervised
arms (A2 L_surv, A4 L_surv+L_match, A5, A6, R1) when present on disk to emit a unified side-by-side
Training-Aggregator x Test-Time-Readout table across actprm_clean_test, actprm_test, prm800k_test, and
processbench_test.
"""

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
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.heads import (
    compute_all_readouts_from_record,
)
from src.utils.outcome_core import binary_auroc, eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import (
    compute_step_value_readouts,
    load_sharded_validity_scores,
    step_logit_diagnostics,
)

REFERENCE_SURVIVAL_ARMS = (
    ("A2_surv", "assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm/scores/clean_actprm_pooled_survival/end"),
    ("A4_surv_match", "assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/scores/a4_surv_match/end"),
    ("A5_surv_pair_match", "assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm/scores/clean_actprm_match_anchor_only/end"),
    ("A6_surv_divpair_match", "assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm/scores/clean_actprm_divergence_aligned/end"),
    ("R1_step_supervised", "assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/scores/r1_step_supervised/end"),
)


def _eval_split_all_readouts(rows: list[dict], scored: dict[str, dict]) -> dict:
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(int(r["outcome_y"]))
    task_mixed = {tid: (0 < sum(ys) < len(ys)) for tid, ys in by_task.items()}

    fail_rows = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    fe = np.array([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in fail_rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    mixed_flags = np.array([task_mixed[str(r["task_id"])] for r in fail_rows], dtype=bool)

    readout_keys = list(compute_all_readouts_from_record(scored[str(fail_rows[0]["id"])]).keys()) if fail_rows else []
    by_ro: dict[str, list[np.ndarray]] = {k: [] for k in readout_keys}
    for r in fail_rows:
        ro = compute_all_readouts_from_record(scored[str(r["id"])])
        for k in readout_keys:
            by_ro[k].append(ro[k])

    out: dict = {
        "n_total": len(rows),
        "n_failed_labeled": len(fail_rows),
        "diagnostics": step_logit_diagnostics(rows, scored, is_pb=False),
        "readouts": {},
    }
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


def _eval_pb_all_readouts(
    pb_rows: list[dict],
    pb_scored: dict[str, dict],
    val_rows: list[dict],
    val_scored: dict[str, dict],
) -> dict:
    # Determine native trajectory pass score (bag_logit if present, else survival log_p_pass)
    def _traj_pass_score(rec: dict) -> float:
        if "bag_logit" in rec and rec["bag_logit"] is not None:
            return float(rec["bag_logit"])
        ro = compute_step_value_readouts(np.asarray(rec["validity_logits"]), np.asarray(rec["step_tok_lens"]))
        return -float(ro["traj_err_surv"])

    val_y = np.array([int(r["outcome_y"]) for r in val_rows], dtype=np.int64)
    val_pass = np.array([_traj_pass_score(val_scored[str(r["id"])]) for r in val_rows], dtype=np.float64)
    val_err = -val_pass
    val_is_err = 1 - val_y
    val_auroc = float(binary_auroc(val_y, val_pass)) if (val_y.sum() > 0 and val_y.sum() < len(val_y)) else float("nan")
    thr_youden = float(calibrate_youden_threshold(val_err, val_is_err))
    thr_rawf1 = float(calibrate_error_threshold(val_err, val_is_err))

    sample_keys = list(compute_all_readouts_from_record(pb_scored[str(pb_rows[0]["id"])]).keys())
    pb_by_ro: dict[str, list[np.ndarray]] = {k: [] for k in sample_keys}
    pb_err_traj: list[float] = []
    for r in pb_rows:
        rec = pb_scored[str(r["id"])]
        ro = compute_all_readouts_from_record(rec)
        for k in sample_keys:
            pb_by_ro[k].append(ro[k])
        pb_err_traj.append(-_traj_pass_score(rec))

    loc_by_ro: dict[str, dict] = {}
    f1_youden_by_ro: dict[str, dict] = {}
    f1_rawf1_by_ro: dict[str, dict] = {}
    for k, sc_list in pb_by_ro.items():
        loc_by_ro[k] = eval_processbench_localization(pb_rows, sc_list)
        f1_youden_by_ro[k] = eval_processbench_f1(
            pb_rows, sc_list, threshold=thr_youden, traj_scores=pb_err_traj, mode="argmax_if_above"
        )
        f1_rawf1_by_ro[k] = eval_processbench_f1(
            pb_rows, sc_list, threshold=thr_rawf1, traj_scores=pb_err_traj, mode="argmax_if_above"
        )

    return {
        "val": {
            "n_total": len(val_rows),
            "val_outcome_auroc": val_auroc,
            "thr_youden": thr_youden,
            "thr_rawf1": thr_rawf1,
        },
        "processbench_test": {
            "n_total": len(pb_rows),
            "diagnostics": step_logit_diagnostics(pb_rows, pb_scored, is_pb=True),
            "localization": loc_by_ro,
            "f1_youden": f1_youden_by_ro,
            "f1_rawf1": f1_rawf1_by_ro,
        },
    }


def evaluate_score_dir(datasets: dict[str, list[dict]], sdir: Path) -> dict:
    scored = {
        sname: load_sharded_validity_scores(sdir, sname, {str(r["id"]) for r in rows})
        for sname, rows in datasets.items()
    }
    pb_and_val = _eval_pb_all_readouts(
        datasets["processbench_test"],
        scored["processbench_test"],
        datasets["actprm_clean_val"],
        scored["actprm_clean_val"],
    )
    return {
        "val": pb_and_val["val"],
        "actprm_clean_test": _eval_split_all_readouts(datasets["actprm_clean_test"], scored["actprm_clean_test"]),
        "actprm_test": _eval_split_all_readouts(datasets["actprm_test"], scored["actprm_test"]),
        "prm800k_test": _eval_split_all_readouts(datasets["prm800k_test"], scored["prm800k_test"]),
        "processbench_test": pb_and_val["processbench_test"],
    }


def _format_matrix_rows(label: str, ev: dict, readouts: tuple[str, ...]) -> list[str]:
    val_auc = float(ev["val"]["val_outcome_auroc"])
    rows_out: list[str] = []
    avail = ev["actprm_clean_test"]["readouts"]
    for ro in readouts:
        if ro not in avail:
            continue
        ac_a = ev["actprm_clean_test"]["readouts"][ro]["overall"]["all"]
        ac_e = ev["actprm_clean_test"]["readouts"][ro]["overall"]["early"]
        al_a = ev["actprm_test"]["readouts"][ro]["overall"]["all"]
        pr_a = ev["prm800k_test"]["readouts"][ro]["overall"]["all"]
        pr_e = ev["prm800k_test"]["readouts"][ro]["overall"]["early"]
        pb_loc = ev["processbench_test"]["localization"][ro]["overall"]
        pb_f1 = float(ev["processbench_test"]["f1_youden"][ro]["macro_f1"]["f1"])
        rows_out.append(
            f"| `{label}` | `{ro}` | {val_auc:.3f} | "
            f"**{ac_a['step1']:.3f}** ({ac_e['step1']:.3f}) / {ac_a['auroc_1st']:.3f} | "
            f"{al_a['step1']:.3f} / {al_a['auroc_1st']:.3f} | {ac_a['offset']:+.2f} | "
            f"**{pr_a['step1']:.3f}** ({pr_e['step1']:.3f}) / {pr_a['auroc_1st']:.3f} | "
            f"**{pb_loc['step1']:.3f}** / {pb_loc['auroc_1st']:.3f} | {pb_f1:.3f} |"
        )
    return rows_out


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
    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    results: dict = {"smoke": args.smoke, "arms": {}, "reference_arms": {}}
    lines = [
        "# C005 MIL Pooling Baselines & Training-Aggregator x Test-Time-Readout Matrix",
        "",
        "All arms trained on the exact same Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `seed=20261209`).",
        "",
        "## 1. MIL Pooling Baselines (All Checkpoints & Readouts)",
        "",
        "| Arm (ckpt) | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    all_ro_order = ("neg_logit", "prob_drop", "first_error_post", "abmil_attn", "abmil_signed")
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
            ev = evaluate_score_dir(datasets, sdir)
            results["arms"][arm]["tags"][tag] = ev
            step_num = int(meta["total_opt_steps"]) if tag == "end" else int(meta["best_auroc_step"])
            lines.extend(_format_matrix_rows(f"{arm} ({tag}@{step_num})", ev, all_ro_order))

    # Build unified 2x2 matrix at ckpt_end (MIL arms + existing survival/supervised arms when available)
    if not args.smoke:
        lines.extend(
            [
                "",
                "## 2. Unified Training-Aggregator x Test-Time-Readout Matrix (`ckpt_end`, step 312)",
                "",
                "| Training Aggregator | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm in args.arms:
            if "end" in results["arms"][arm]["tags"]:
                lines.extend(_format_matrix_rows(arm, results["arms"][arm]["tags"]["end"], all_ro_order))
        for ref_label, ref_rel in REFERENCE_SURVIVAL_ARMS:
            ref_dir = Path(ref_rel)
            if ref_dir.exists() and (ref_dir / ".scored").exists():
                try:
                    ref_ev = evaluate_score_dir(datasets, ref_dir)
                    results["reference_arms"][ref_label] = ref_ev
                    lines.extend(
                        _format_matrix_rows(ref_label, ref_ev, ("neg_logit", "prob_drop", "first_error_post"))
                    )
                except RuntimeError:
                    pass

    (args.out / args.results_name).write_text(json.dumps(results, indent=2) + "\n")
    (args.out / args.summary_name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
