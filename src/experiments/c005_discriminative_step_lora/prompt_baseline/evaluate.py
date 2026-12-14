"""Evaluate frozen Qwen3.5-9B prompting baseline across PRM800K, ProcessBench, and ActPRM.

Inputs
    --config   config.resolved.yaml
    --out      output directory containing scores/<split>_shard*.jsonl

Outputs
    <out>/results.json   full locked localization metrics + val AUROC + ProcessBench Macro F1
    <out>/summary.md     human-readable summary table
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils.outcome_core import binary_auroc, eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import load_c005_eval_datasets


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
        raise RuntimeError(f"{split_name}: missing {len(missing)}/{len(expected_ids)} scored traces")
    return by_id


def compute_neutral_traj_error_score(lp_none: float, lp_steps: np.ndarray) -> float:
    """Log-odds of error vs all-correct: logsumexp(lp_steps) - lp_none (0.0 = exact 50/50 boundary)."""
    arr = np.asarray(lp_steps, dtype=np.float64)
    if arr.size == 0:
        return -1e9
    m = float(np.max(arr))
    lse = m + float(np.log(np.sum(np.exp(arr - m))))
    return float(lse - float(lp_none))


def _eval_failed_dataset(
    rows: list[dict],
    scored: dict[str, dict],
) -> dict:
    """Evaluate first-error localization on labeled failures (overall + p_hat==0 vs mixed)."""
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(int(r["outcome_y"]))
    task_mixed = {tid: (0 < sum(ys) < len(ys)) for tid, ys in by_task.items()}

    fail_rows = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    fe = np.array([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in fail_rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    mixed_flags = np.array([task_mixed[str(r["task_id"])] for r in fail_rows], dtype=bool)

    readout_scores = {
        "direct_error_known": [np.asarray(scored[str(r["id"])]["lp_steps_error_known"], dtype=np.float64) for r in fail_rows],
        "direct_neutral": [np.asarray(scored[str(r["id"])]["lp_steps_neutral"], dtype=np.float64) for r in fail_rows],
        "step_tok_lens": [np.asarray(scored[str(r["id"])]["step_tok_lens"], dtype=np.float64) for r in fail_rows],
    }

    out: dict = {"n_total": len(rows), "n_failed_labeled": len(fail_rows)}
    for rname, sc_list in readout_scores.items():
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


def evaluate_prompt_baseline(cfg: dict, out_dir: Path, smoke: bool = False) -> dict:
    params = cfg["params"]
    datasets = load_c005_eval_datasets(cfg, smoke=smoke, smoke_eval_n=int(params["smoke_eval_traces"]))
    scores_dir = out_dir / "scores"

    scored_splits: dict[str, dict[str, dict]] = {}
    for split_name, rows in datasets.items():
        scored_splits[split_name] = _load_sharded_scores(scores_dir, split_name, {str(r["id"]) for r in rows})

    # 1. Validation outcome AUROC + label-free threshold calibration on prm800k_val
    val_rows = datasets["prm800k_val"]
    val_y_err = np.array([1 if int(r["outcome_y"]) == 0 else 0 for r in val_rows], dtype=np.int64)
    val_traj_err = np.array(
        [
            compute_neutral_traj_error_score(
                scored_splits["prm800k_val"][str(r["id"])]["lp_none"],
                scored_splits["prm800k_val"][str(r["id"])]["lp_steps_neutral"],
            )
            for r in val_rows
        ],
        dtype=np.float64,
    )
    val_outcome_auroc = float(binary_auroc(1 - val_y_err, -val_traj_err))
    val_cal_thr = calibrate_error_threshold(val_traj_err, val_y_err)

    # 2. PRM800K test & ActPRM test localization
    prm_eval = _eval_failed_dataset(datasets["prm800k_test"], scored_splits["prm800k_test"])
    act_eval = _eval_failed_dataset(datasets["actprm_test"], scored_splits["actprm_test"])

    # 3. ProcessBench localization + official Macro F1 (native threshold 0.0 AND val-calibrated)
    pb_rows = datasets["processbench_test"]
    pb_sc = scored_splits["processbench_test"]
    pb_neutral_steps = [np.asarray(pb_sc[str(r["id"])]["lp_steps_neutral"], dtype=np.float64) for r in pb_rows]
    pb_traj_err = np.array(
        [
            compute_neutral_traj_error_score(pb_sc[str(r["id"])]["lp_none"], pb_sc[str(r["id"])]["lp_steps_neutral"])
            for r in pb_rows
        ],
        dtype=np.float64,
    )
    pb_lens = [np.asarray(pb_sc[str(r["id"])]["step_tok_lens"], dtype=np.float64) for r in pb_rows]
    # Error-known scores exist on all erroneous ProcessBench traces; use neutral on correct traces (ignored by localization)
    pb_err_known_steps = [
        np.asarray(
            pb_sc[str(r["id"])]["lp_steps_error_known"]
            if pb_sc[str(r["id"])]["lp_steps_error_known"] is not None
            else pb_sc[str(r["id"])]["lp_steps_neutral"],
            dtype=np.float64,
        )
        for r in pb_rows
    ]

    pb_eval = {
        "n_total": len(pb_rows),
        "localization": {
            "direct_error_known": eval_processbench_localization(pb_rows, pb_err_known_steps),
            "direct_neutral": eval_processbench_localization(pb_rows, pb_neutral_steps),
            "step_tok_lens": eval_processbench_localization(pb_rows, pb_lens),
        },
        "f1_native_argmax": eval_processbench_f1(
            pb_rows, pb_neutral_steps, threshold=0.0, traj_scores=pb_traj_err, mode="argmax_if_above"
        ),
        "f1_val_calibrated": eval_processbench_f1(
            pb_rows, pb_neutral_steps, threshold=val_cal_thr, traj_scores=pb_traj_err, mode="argmax_if_above"
        ),
    }

    results = {
        "arm": "prompt_baseline",
        "smoke": smoke,
        "prm800k_val": {
            "n_total": len(val_rows),
            "val_outcome_auroc": val_outcome_auroc,
            "val_cal_threshold": val_cal_thr,
        },
        "prm800k_test": prm_eval,
        "processbench_test": pb_eval,
        "actprm_test": act_eval,
    }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    _write_summary(results, out_dir / "summary.md")
    return results


def _write_summary(res: dict, path: Path) -> None:
    lines = [
        "# C005 Arm 0: Frozen Qwen3.5-9B Direct Prompting Baseline",
        "",
        f"PRM800K val outcome AUROC (neutral log-odds): **{res['prm800k_val']['val_outcome_auroc']:.3f}** (val-cal threshold `{res['prm800k_val']['val_cal_threshold']:+.3f}`)",
        "",
        "| Readout | PRM800K Step@1 (early) | PRM800K AUROC-1st | PB Loc Step@1 | PB Macro F1 (native / cal) | ActPRM Step@1 (early) |",
        "| ------- | ---------------------- | ----------------- | ------------- | -------------------------- | --------------------- |",
    ]
    for rname in ("direct_error_known", "direct_neutral", "step_tok_lens"):
        p_all = res["prm800k_test"][rname]["overall"]["all"]
        p_ear = res["prm800k_test"][rname]["overall"]["early"]
        pb_loc = res["processbench_test"]["localization"][rname]["overall"]
        a_all = res["actprm_test"][rname]["overall"]["all"]
        a_ear = res["actprm_test"][rname]["overall"]["early"]
        if rname == "direct_neutral":
            f1_str = f"{res['processbench_test']['f1_native_argmax']['macro_f1']['f1']:.3f} / {res['processbench_test']['f1_val_calibrated']['macro_f1']['f1']:.3f}"
        else:
            f1_str = "—"
        lines.append(
            f"| `{rname}` | {p_all['step1']:.3f} ({p_ear['step1']:.3f}) | {p_all['auroc_1st']:.3f} | "
            f"{pb_loc['step1']:.3f} | {f1_str} | {a_all['step1']:.3f} ({a_ear['step1']:.3f}) |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    res = evaluate_prompt_baseline(cfg, args.out, smoke=args.smoke)
    print(
        f"prompt_baseline eval done: PRM800K err_known={res['prm800k_test']['direct_error_known']['overall']['all']['step1']:.3f}, "
        f"neutral={res['prm800k_test']['direct_neutral']['overall']['all']['step1']:.3f}, "
        f"PB_loc={res['processbench_test']['localization']['direct_error_known']['overall']['step1']:.3f}, "
        f"PB_F1_native={res['processbench_test']['f1_native_argmax']['macro_f1']['f1']:.3f}, "
        f"ActPRM={res['actprm_test']['direct_error_known']['overall']['all']['step1']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
