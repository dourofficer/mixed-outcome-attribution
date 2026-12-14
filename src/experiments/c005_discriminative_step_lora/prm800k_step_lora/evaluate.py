"""Evaluate trained C005 discriminative step-validity LoRA arms on PRM800K, ProcessBench, and ActPRM.

Inputs
    --config   config.resolved.yaml
    --out      output directory containing scores/<arm>/<split>_shard*.jsonl
    --arms     list of finished arm names to evaluate

Outputs
    <out>/results.json   locked metrics for all evaluated arms
    <out>/summary.md     comparison markdown table
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.utils.outcome_core import binary_auroc, eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import (
    compute_step_value_readouts,
    load_c005_eval_datasets,
    population_nll_from_log_p_pass,
)


def _load_sharded_scores(scores_dir: Path, split_name: str, expected_ids: set[str]) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    for p in sorted(scores_dir.glob(f"{split_name}_shard*.jsonl")):
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                by_id[str(row["id"])] = row
    missing = expected_ids - set(by_id.keys())
    if missing:
        raise RuntimeError(f"{scores_dir.name}/{split_name}: missing {len(missing)}/{len(expected_ids)} traces")
    return by_id


def _step_logit_diagnostics(rows: list[dict], scored: dict[str, dict], is_pb: bool = False) -> dict[str, float]:
    """Diagnostic mean validity logits on pre-error, first-error, post-error, and passing steps."""
    pre_z, err_z, post_z, pass_z = [], [], [], []
    for r in rows:
        z = np.asarray(scored[str(r["id"])]["validity_logits"], dtype=np.float64)
        fe = int(r["first_error_step"])
        is_err = bool(r.get("has_error", False)) if is_pb else (int(r["outcome_y"]) == 0)
        if not is_err:
            pass_z.extend(z.tolist())
        elif fe >= 0:
            if fe > 0:
                pre_z.extend(z[:fe].tolist())
            if fe < len(z):
                err_z.append(float(z[fe]))
            if fe + 1 < len(z):
                post_z.extend(z[fe + 1 :].tolist())
    return {
        "mean_z_pass": float(np.mean(pass_z)) if pass_z else float("nan"),
        "mean_z_pre": float(np.mean(pre_z)) if pre_z else float("nan"),
        "mean_z_err": float(np.mean(err_z)) if err_z else float("nan"),
        "mean_z_post": float(np.mean(post_z)) if post_z else float("nan"),
        "z_gap_pre_minus_err": (float(np.mean(pre_z)) - float(np.mean(err_z))) if (pre_z and err_z) else float("nan"),
    }


def _eval_failed_split(rows: list[dict], scored: dict[str, dict]) -> dict:
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(int(r["outcome_y"]))
    task_mixed = {tid: (0 < sum(ys) < len(ys)) for tid, ys in by_task.items()}

    fail_rows = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    fe = np.array([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in fail_rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    mixed_flags = np.array([task_mixed[str(r["task_id"])] for r in fail_rows], dtype=bool)

    readouts_all: dict[str, list[np.ndarray]] = {"first_error_post": [], "neg_logit": [], "step_tok_lens": []}
    for r in fail_rows:
        sr = scored[str(r["id"])]
        ro = compute_step_value_readouts(np.asarray(sr["validity_logits"]), np.asarray(sr["step_tok_lens"]))
        for k in readouts_all:
            readouts_all[k].append(np.asarray(ro[k], dtype=np.float64))

    out: dict = {
        "n_total": len(rows),
        "n_failed_labeled": len(fail_rows),
        "diagnostics": _step_logit_diagnostics(rows, scored, is_pb=False),
    }
    for rname, sc_list in readouts_all.items():
        res = eval_scores_all_and_early(sc_list, fe, lens, ems)
        strata = {}
        for sname, mask in (("p_hat_0", ~mixed_flags), ("mixed", mixed_flags)):
            idx = np.where(mask)[0]
            if len(idx) > 0:
                strata[sname] = eval_scores_all_and_early(
                    [sc_list[i] for i in idx], fe[idx], lens[idx], [ems[i] for i in idx]
                )
        out[rname] = {"overall": res, "strata": strata}
    return out


def evaluate_arms(cfg: dict, out_dir: Path, arms: list[str], smoke: bool = False) -> dict:
    params = cfg["params"]
    datasets = load_c005_eval_datasets(cfg, smoke=smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    results: dict = {"smoke": smoke, "arms": {}}
    for arm in arms:
        scores_dir = out_dir / "scores" / arm
        scored: dict[str, dict[str, dict]] = {}
        for split_name, rows in datasets.items():
            scored[split_name] = _load_sharded_scores(scores_dir, split_name, {str(r["id"]) for r in rows})

        train_meta_path = out_dir / "checkpoints" / arm / "train_metrics.json"
        train_meta = json.loads(train_meta_path.read_text()) if train_meta_path.exists() else {}
        w_pos = float(train_meta.get("w_pos", 1.0))
        w_neg = float(train_meta.get("w_neg", 1.0))

        # 1. PRM800K val outcome diagnostics + ProcessBench threshold calibration (zero step labels!)
        val_rows = datasets["prm800k_val"]
        val_y = np.array([int(r["outcome_y"]) for r in val_rows], dtype=np.int64)
        val_is_err = 1 - val_y
        val_surv_err, val_max_err = [], []
        for r in val_rows:
            sr = scored["prm800k_val"][str(r["id"])]
            ro = compute_step_value_readouts(np.asarray(sr["validity_logits"]), np.asarray(sr["step_tok_lens"]))
            val_surv_err.append(float(ro["traj_err_surv"]))
            val_max_err.append(float(ro["traj_err_max"]))
        val_surv_arr = np.asarray(val_surv_err, dtype=np.float64)
        val_max_arr = np.asarray(val_max_err, dtype=np.float64)

        val_auroc_surv = float(binary_auroc(val_y, -val_surv_arr))
        val_auroc_max = float(binary_auroc(val_y, -val_max_arr))
        val_pop_nll = float(
            population_nll_from_log_p_pass(
                torch.tensor(-val_surv_arr, dtype=torch.float32),
                torch.tensor(val_y, dtype=torch.float32),
                w_pos=w_pos,
                w_neg=w_neg,
            )
            .mean()
            .item()
        )
        thr_surv = calibrate_error_threshold(val_surv_arr, val_is_err)
        thr_max = calibrate_error_threshold(val_max_arr, val_is_err)

        # 2. PRM800K test & ActPRM test
        prm_eval = _eval_failed_split(datasets["prm800k_test"], scored["prm800k_test"])
        act_eval = _eval_failed_split(datasets["actprm_test"], scored["actprm_test"])

        # 3. ProcessBench OOD (localization + official Macro F1)
        pb_rows = datasets["processbench_test"]
        pb_sc = scored["processbench_test"]
        pb_post, pb_negz, pb_lens, pb_surv_err, pb_max_err = [], [], [], [], []
        for r in pb_rows:
            sr = pb_sc[str(r["id"])]
            ro = compute_step_value_readouts(np.asarray(sr["validity_logits"]), np.asarray(sr["step_tok_lens"]))
            pb_post.append(np.asarray(ro["first_error_post"], dtype=np.float64))
            pb_negz.append(np.asarray(ro["neg_logit"], dtype=np.float64))
            pb_lens.append(np.asarray(ro["step_tok_lens"], dtype=np.float64))
            pb_surv_err.append(float(ro["traj_err_surv"]))
            pb_max_err.append(float(ro["traj_err_max"]))

        pb_eval = {
            "n_total": len(pb_rows),
            "diagnostics": _step_logit_diagnostics(pb_rows, pb_sc, is_pb=True),
            "localization": {
                "first_error_post": eval_processbench_localization(pb_rows, pb_post),
                "neg_logit": eval_processbench_localization(pb_rows, pb_negz),
                "step_tok_lens": eval_processbench_localization(pb_rows, pb_lens),
            },
            "f1_surv_post": eval_processbench_f1(
                pb_rows, pb_post, threshold=thr_surv, traj_scores=pb_surv_err, mode="argmax_if_above"
            ),
            "f1_max_post": eval_processbench_f1(
                pb_rows, pb_post, threshold=thr_max, traj_scores=pb_max_err, mode="argmax_if_above"
            ),
            "f1_max_negz": eval_processbench_f1(
                pb_rows, pb_negz, threshold=thr_max, traj_scores=pb_max_err, mode="argmax_if_above"
            ),
        }

        results["arms"][arm] = {
            "train_meta": {
                "best_opt_step": train_meta.get("best_opt_step"),
                "best_val_bal_nll": train_meta.get("best_val_bal_nll"),
                "elapsed_min": train_meta.get("elapsed_min"),
            },
            "prm800k_val": {
                "n_total": len(val_rows),
                "val_outcome_auroc_surv": val_auroc_surv,
                "val_outcome_auroc_max": val_auroc_max,
                "val_pop_nll": val_pop_nll,
                "thr_surv": thr_surv,
                "thr_max": thr_max,
            },
            "prm800k_test": prm_eval,
            "processbench_test": pb_eval,
            "actprm_test": act_eval,
        }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    _write_summary(results, out_dir / "summary.md")
    return results


def _write_summary(results: dict, path: Path) -> None:
    lines = [
        "# C005 Gate 1: PRM800K Direct Discriminative Step-Validity LoRA Summary",
        "",
        r"Primary locked readout: `first_error_post` ($\log q_t = \log(1-p_t) + \sum_{u<t}\log p_u$). Diagnostic readout: `neg_logit` ($-z_t$).",
        "",
        "| Arm | Val AUROC | PRM800K Step@1 (early) | PRM800K neg_logit | PRM800K AUROC-1st | PB Loc Step@1 | PB Macro F1 (surv / max) | ActPRM Step@1 (early) | PRM z_pre / z_err | PB z_pre / z_err |",
        "| --- | --------- | ---------------------- | ----------------- | ----------------- | ------------- | ------------------------ | --------------------- | ----------------- | ---------------- |",
    ]
    for arm, d in results["arms"].items():
        v_auc = d["prm800k_val"]["val_outcome_auroc_surv"]
        p_all = d["prm800k_test"]["first_error_post"]["overall"]["all"]
        p_ear = d["prm800k_test"]["first_error_post"]["overall"]["early"]
        p_nz = d["prm800k_test"]["neg_logit"]["overall"]["all"]["step1"]
        pb_loc = d["processbench_test"]["localization"]["first_error_post"]["overall"]["step1"]
        pb_f1_s = d["processbench_test"]["f1_surv_post"]["macro_f1"]["f1"]
        pb_f1_m = d["processbench_test"]["f1_max_post"]["macro_f1"]["f1"]
        a_all = d["actprm_test"]["first_error_post"]["overall"]["all"]
        a_ear = d["actprm_test"]["first_error_post"]["overall"]["early"]
        pd = d["prm800k_test"]["diagnostics"]
        pbd = d["processbench_test"]["diagnostics"]
        lines.append(
            f"| `{arm}` | {v_auc:.3f} | **{p_all['step1']:.3f}** ({p_ear['step1']:.3f}) | {p_nz:.3f} | "
            f"{p_all['auroc_1st']:.3f} | {pb_loc:.3f} | {pb_f1_s:.3f} / {pb_f1_m:.3f} | "
            f"{a_all['step1']:.3f} ({a_ear['step1']:.3f}) | "
            f"{pd['mean_z_pre']:+.2f} / {pd['mean_z_err']:+.2f} | "
            f"{pbd['mean_z_pre']:+.2f} / {pbd['mean_z_err']:+.2f} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    res = evaluate_arms(cfg, args.out, args.arms, smoke=args.smoke)
    for arm, d in res["arms"].items():
        p = d["prm800k_test"]["first_error_post"]["overall"]["all"]
        pb = d["processbench_test"]["localization"]["first_error_post"]["overall"]
        f1 = d["processbench_test"]["f1_surv_post"]["macro_f1"]["f1"]
        a = d["actprm_test"]["first_error_post"]["overall"]["all"]
        print(
            f"[{arm:18s}] val_auc={d['prm800k_val']['val_outcome_auroc_surv']:.3f} | "
            f"PRM={p['step1']:.3f} (auc={p['auroc_1st']:.3f}) | "
            f"PB_loc={pb['step1']:.3f} PB_F1={f1:.3f} | ActPRM={a['step1']:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
