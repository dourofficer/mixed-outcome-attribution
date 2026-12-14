"""Merge sharded scores and evaluate all gen_ab_shared_contrastive arms on ActPRM, PRM800K, and ProcessBench.

Evaluates the 4 Stage-2 arms (shared_gen_ab, shared_gedi_sum, shared_gedi_min, shared_dpo_min)
plus the Stage-1 pi_style single-adapter sanity baseline under the exact same metrics,
splits, and readouts as gen_ab_sft_pilot for direct apples-to-apples comparison.

Outputs
    <out>/results.json
    <out>/summary.md
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

from src.utils.gen_ab_lora import compute_all_readouts, fit_val_calibrator
from src.utils.outcome_core import compute_metrics, eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)

ALL_ARMS = ("pi_style", "shared_gen_ab", "shared_gedi_sum", "shared_gedi_min", "shared_dpo_min")
READOUT_ORDER = (
    "prob_drop",
    "prob_drop_cal",
    "prob_drop_tok_cal",
    "neg_llr",
    "neg_llr_per_tok",
    "changepoint_llr",
    "neg_logp_a",
    "neg_logp_a_per_tok",
    "neg_logp_b",
    "neg_logp_b_per_tok",
)


def merge_shards(score_dir: Path, dataset_name: str) -> list[dict]:
    shard_files = sorted(score_dir.glob(f"{dataset_name}_s*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No score shard files found for {dataset_name} in {score_dir}")
    by_id: dict[str, dict] = {}
    for sf in shard_files:
        with sf.open() as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    by_id[rec["id"]] = rec
    return [by_id[k] for k in sorted(by_id.keys())]


def _soft_min_np(llr: np.ndarray, kappa: float = 0.5) -> float:
    if len(llr) == 0:
        return 0.0
    z = -kappa * llr
    m = float(np.max(z))
    lse = m + float(np.log(np.mean(np.exp(z - m))))
    return -lse / kappa


def compute_llr_snr_diagnostics(rows: Sequence[dict]) -> dict[str, float]:
    """Compute step-level LLR mean pre / at t* / post, std, and SNR on labeled failures."""
    pre_vals: list[float] = []
    at_vals: list[float] = []
    post_vals: list[float] = []
    all_vals: list[float] = []
    for r in rows:
        t_star = int(r["first_error_step"])
        if int(r["outcome_y"]) != 0 or t_star < 0:
            continue
        llr = np.asarray(r["logp_a"], dtype=np.float64) - np.asarray(r["logp_b"], dtype=np.float64)
        if t_star >= len(llr):
            continue
        all_vals.extend(llr.tolist())
        if t_star > 0:
            pre_vals.extend(llr[:t_star].tolist())
        at_vals.append(float(llr[t_star]))
        if t_star + 1 < len(llr):
            post_vals.extend(llr[t_star + 1 :].tolist())
    std = float(np.std(all_vals)) if all_vals else 0.0
    mean_at = float(np.mean(at_vals)) if at_vals else 0.0
    mean_pre = float(np.mean(pre_vals)) if pre_vals else 0.0
    mean_post = float(np.mean(post_vals)) if post_vals else 0.0
    return {
        "llr_mean_pre": mean_pre,
        "llr_mean_at_tstar": mean_at,
        "llr_mean_post": mean_post,
        "llr_std": std,
        "llr_snr": (-mean_at / std) if std > 1e-12 else 0.0,
        "llr_contrast_vs_pre_snr": ((mean_pre - mean_at) / std) if std > 1e-12 else 0.0,
    }


def eval_math_dataset(
    rows: Sequence[dict],
    readout_scores: dict[str, list[np.ndarray]],
    kappa: float = 0.5,
) -> dict:
    outcomes = np.array([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    raw_totals = np.array(
        [float(np.sum(np.asarray(r["logp_a"]) - np.asarray(r["logp_b"]))) for r in rows],
        dtype=np.float64,
    )
    tok_totals = np.array(
        [
            float(
                np.sum(
                    (np.asarray(r["logp_a"]) - np.asarray(r["logp_b"]))
                    / np.maximum(1.0, np.asarray(r["step_tok_lens"], dtype=np.float64))
                )
            )
            for r in rows
        ],
        dtype=np.float64,
    )
    softmin_totals = np.array(
        [_soft_min_np(np.asarray(r["logp_a"], dtype=np.float64) - np.asarray(r["logp_b"], dtype=np.float64), kappa=kappa) for r in rows],
        dtype=np.float64,
    )
    has_both = len(np.unique(outcomes)) >= 2
    traj_auroc_raw = float(roc_auc_score(outcomes, raw_totals)) if has_both else float("nan")
    traj_auroc_tok = float(roc_auc_score(outcomes, tok_totals)) if has_both else float("nan")
    traj_auroc_softmin = float(roc_auc_score(outcomes, softmin_totals)) if has_both else float("nan")

    fail_idx = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    first_err = np.array([int(rows[i]["first_error_step"]) for i in fail_idx], dtype=np.int64)
    lengths = np.array([int(rows[i]["num_steps"]) for i in fail_idx], dtype=np.int64)
    err_masks = []
    for i in fail_idx:
        T = int(rows[i]["num_steps"])
        m = np.zeros(T, dtype=np.int64)
        m[int(rows[i]["first_error_step"])] = 1
        err_masks.append(m)

    p_hat = np.array([float(rows[i].get("task_pass_rate", 0.0)) for i in fail_idx], dtype=np.float64)
    idx_p0 = [j for j, p in enumerate(p_hat) if p <= 0.0]
    idx_mix = [j for j, p in enumerate(p_hat) if 0.0 < p < 1.0]

    by_readout: dict[str, dict] = {}
    for rname in READOUT_ORDER:
        sub_scores = [readout_scores[rname][i] for i in fail_idx]
        res = eval_scores_all_and_early(sub_scores, first_err, lengths, err_masks)
        res["p_hat_0"] = (
            compute_metrics(
                [sub_scores[j] for j in idx_p0],
                first_err[idx_p0],
                lengths[idx_p0],
                [err_masks[j] for j in idx_p0],
            )
            if idx_p0
            else {"n": 0}
        )
        res["p_hat_mixed"] = (
            compute_metrics(
                [sub_scores[j] for j in idx_mix],
                first_err[idx_mix],
                lengths[idx_mix],
                [err_masks[j] for j in idx_mix],
            )
            if idx_mix
            else {"n": 0}
        )
        by_readout[rname] = res

    return {
        "n_total": len(rows),
        "n_failed_labeled": len(fail_idx),
        "n_truncated": sum(1 for r in rows if r.get("truncated")),
        "traj_outcome_auroc_raw": traj_auroc_raw,
        "traj_outcome_auroc_tok": traj_auroc_tok,
        "traj_outcome_auroc_softmin": traj_auroc_softmin,
        "llr_snr": compute_llr_snr_diagnostics(rows),
        "readouts": by_readout,
    }


def evaluate_arm(arm: str, out_dir: Path, kappa: float = 0.5) -> dict:
    score_dir = out_dir / "scores" / arm
    val_rows = merge_shards(score_dir, "actprm_val")
    actprm_test_rows = merge_shards(score_dir, "actprm_test")
    prm800k_test_rows = merge_shards(score_dir, "prm800k_test")
    pb_rows = merge_shards(score_dir, "processbench_test")

    cal = fit_val_calibrator(
        [np.asarray(r["logp_a"], dtype=np.float64) for r in val_rows],
        [np.asarray(r["logp_b"], dtype=np.float64) for r in val_rows],
        [np.asarray(r["step_tok_lens"], dtype=np.int64) for r in val_rows],
        [int(r["outcome_y"]) for r in val_rows],
    )

    def _compute_dataset_readouts(rows: Sequence[dict]) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {k: [] for k in READOUT_ORDER}
        for r in rows:
            rd = compute_all_readouts(
                np.asarray(r["logp_a"], dtype=np.float64),
                np.asarray(r["logp_b"], dtype=np.float64),
                np.asarray(r["step_tok_lens"], dtype=np.int64),
                calibrator=cal,
            )
            for k in READOUT_ORDER:
                out[k].append(rd[k])
        return out

    val_rd = _compute_dataset_readouts(val_rows)
    act_rd = _compute_dataset_readouts(actprm_test_rows)
    prm_rd = _compute_dataset_readouts(prm800k_test_rows)
    pb_rd = _compute_dataset_readouts(pb_rows)

    val_is_err = np.array([1 - int(r["outcome_y"]) for r in val_rows], dtype=np.int64)
    # Use soft-min trajectory error score for soft-min arms, and sum trajectory error score otherwise
    use_softmin_traj = arm in ("shared_gedi_min", "shared_dpo_min")
    if use_softmin_traj:
        val_traj_err = np.array(
            [-_soft_min_np(np.asarray(r["logp_a"], dtype=np.float64) - np.asarray(r["logp_b"], dtype=np.float64), kappa=kappa) for r in val_rows],
            dtype=np.float64,
        )
        pb_traj_err = np.array(
            [-_soft_min_np(np.asarray(r["logp_a"], dtype=np.float64) - np.asarray(r["logp_b"], dtype=np.float64), kappa=kappa) for r in pb_rows],
            dtype=np.float64,
        )
    else:
        val_traj_err = np.array(
            [-float(np.sum(np.asarray(r["logp_a"]) - np.asarray(r["logp_b"]))) for r in val_rows],
            dtype=np.float64,
        )
        pb_traj_err = np.array(
            [-float(np.sum(np.asarray(r["logp_a"]) - np.asarray(r["logp_b"]))) for r in pb_rows],
            dtype=np.float64,
        )
    thresh_traj = calibrate_error_threshold(val_traj_err, val_is_err)

    pb_results: dict[str, dict] = {}
    for rname in READOUT_ORDER:
        loc = eval_processbench_localization(pb_rows, pb_rd[rname])
        val_max_step = np.array([float(np.max(s)) for s in val_rd[rname]], dtype=np.float64)
        thresh_step = calibrate_error_threshold(val_max_step, val_is_err)
        f1_traj = eval_processbench_f1(
            pb_rows,
            pb_rd[rname],
            threshold=thresh_traj,
            traj_scores=pb_traj_err,
            mode="argmax_if_above",
        )
        f1_first = eval_processbench_f1(
            pb_rows,
            pb_rd[rname],
            threshold=thresh_step,
            mode="first_above",
        )
        pb_results[rname] = {
            "localization": loc,
            "f1_argmax_traj_thresh": {"threshold": thresh_traj, **f1_traj},
            "f1_first_above_step_thresh": {"threshold": thresh_step, **f1_first},
        }

    # Load training metrics if present
    train_meta: dict = {}
    ad = out_dir / "adapters" / arm
    if (ad / "train_metrics.json").is_file():
        train_meta = json.loads((ad / "train_metrics.json").read_text())
    elif (ad / "train_metrics_style.json").is_file():
        train_meta = json.loads((ad / "train_metrics_style.json").read_text())
    else:
        for side in ("A", "B"):
            mp = ad / f"train_metrics_{side}.json"
            if mp.is_file():
                train_meta[side] = json.loads(mp.read_text())

    return {
        "arm": arm,
        "train": train_meta,
        "val_calibrator": dataclasses.asdict(cal),
        "actprm_val": eval_math_dataset(val_rows, val_rd, kappa=kappa),
        "actprm_test": eval_math_dataset(actprm_test_rows, act_rd, kappa=kappa),
        "prm800k_test": eval_math_dataset(prm800k_test_rows, prm_rd, kappa=kappa),
        "processbench_test": {
            "n_total": len(pb_rows),
            "n_err": sum(1 for r in pb_rows if int(r["first_error_step"]) >= 0),
            "n_cor": sum(1 for r in pb_rows if int(r["first_error_step"]) == -1),
            "llr_snr": compute_llr_snr_diagnostics(pb_rows),
            "readouts": pb_results,
        },
    }


def format_summary_md(results: dict[str, dict]) -> str:
    lines: list[str] = ["# C004 `gen_ab_shared_contrastive` Results", ""]
    for heading, rname in (
        ("Primary Readout (`prob_drop`: $\\hat{V}_{t-1} - \\hat{V}_t$)", "prob_drop"),
        ("Direct Step Contrast (`neg_llr`: $-(\\log p_A - \\log p_B)$)", "neg_llr"),
        ("Val-Calibrated Drop (`prob_drop_cal`)", "prob_drop_cal"),
    ):
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(
            "| Arm | Val Outcome AUROC (sum / soft-min) | ActPRM Test Step@1 (all / early) | ActPRM AUROC-1st | ActPRM $\\hat{p}{=}0$ / mixed | PRM800K OOD Step@1 (all / early) | ProcessBench OOD Step@1 (err) | PB Macro F1 (traj / step) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ALL_ARMS:
            if arm not in results:
                continue
            r = results[arm]
            av = r["actprm_val"]
            at = r["actprm_test"]["readouts"][rname]
            pt = r["prm800k_test"]["readouts"][rname]
            pb = r["processbench_test"]["readouts"][rname]
            p0 = at["p_hat_0"].get("step1", float("nan"))
            pm = at["p_hat_mixed"].get("step1", float("nan"))
            lines.append(
                f"| `{arm}` | {av['traj_outcome_auroc_raw']:.3f} / {av['traj_outcome_auroc_softmin']:.3f} "
                f"| {at['all']['step1']:.3f} / {at['early']['step1']:.3f} "
                f"| {at['all']['auroc_1st']:.3f} "
                f"| {p0:.3f} / {pm:.3f} "
                f"| {pt['all']['step1']:.3f} / {pt['early']['step1']:.3f} "
                f"| {pb['localization']['overall']['step1']:.3f} "
                f"| {pb['f1_argmax_traj_thresh']['macro_f1']['f1']:.3f} / {pb['f1_first_above_step_thresh']['macro_f1']['f1']:.3f} |"
            )
        lines.append("")

    lines.append("## Step-Level LLR Signal-to-Noise Diagnostic (pre / $t^\\star$ / post, std, SNR)")
    lines.append("")
    lines.append("| Arm | ActPRM Test | PRM800K OOD | ProcessBench OOD |")
    lines.append("|---|---|---|---|")
    for arm in ALL_ARMS:
        if arm not in results:
            continue
        r = results[arm]
        cells = []
        for ds in ("actprm_test", "prm800k_test", "processbench_test"):
            s = r[ds]["llr_snr"]
            cells.append(
                f"`{s['llr_mean_pre']:+.3f}` / **`{s['llr_mean_at_tstar']:+.3f}`** / `{s['llr_mean_post']:+.3f}` "
                f"(std `{s['llr_std']:.2f}`, SNR `{s['llr_snr']:.3f}`)"
            )
        lines.append(f"| `{arm}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")

    lines.append("## Full Readout & Single-Adapter Diagnostic Table (Step@1)")
    lines.append("")
    lines.append("| Arm | Readout | ActPRM All | ActPRM Early | ActPRM AUROC-1st | ActPRM Offset | PRM800K All | ProcessBench Err | PB Macro F1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ALL_ARMS:
        if arm not in results:
            continue
        r = results[arm]
        for rd in READOUT_ORDER:
            at = r["actprm_test"]["readouts"][rd]
            pt = r["prm800k_test"]["readouts"][rd]
            pb = r["processbench_test"]["readouts"][rd]
            lines.append(
                f"| `{arm}` | `{rd}` | {at['all']['step1']:.3f} | {at['early']['step1']:.3f} "
                f"| {at['all']['auroc_1st']:.3f} | {at['all']['offset']:+.2f} "
                f"| {pt['all']['step1']:.3f} | {pb['localization']['overall']['step1']:.3f} "
                f"| {pb['f1_argmax_traj_thresh']['macro_f1']['f1']:.3f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    kappa = float(cfg.get("params", {}).get("kappa_min", 0.5))

    results: dict[str, dict] = {}
    for arm in args.arms:
        results[arm] = evaluate_arm(arm, args.out, kappa=kappa)

    res_path = args.out / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n")

    md = format_summary_md(results)
    md_path = args.out / "summary.md"
    md_path.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
