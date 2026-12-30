"""Evaluate second-backbone C005 math warm-start scores and build the 4-backbone comparison table.

Inputs
    --config        resolved YAML config
    --out           backbone output directory containing checkpoints/ and scores/
    --backbone      backbone key (`nemotron_nano8b` or `ministral3_8b`)
    --tags          checkpoint tags to evaluate (default: end best_auroc)
    --compare-root  optional experiment root where comparison_results.json and comparison_summary.md are written
    --smoke         optional smoke flag

Outputs
    <out>/results.json                    structured metrics across ActPRM clean/locked, PRM800K, and ProcessBench
    <out>/summary.md                      human-readable backbone table with Qwen3.5-9B & Granite-4.2-8B references
    <compare-root>/comparison_results.json   unified 4-backbone comparison JSON
    <compare-root>/comparison_summary.md     unified 4-backbone comparison markdown table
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
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import load_sharded_validity_scores, step_logit_diagnostics

from .train import ARM_NAME, compute_all_readouts_from_record, load_clean_gate2_eval_datasets, resolve_model_setup

QWEN35_REF_RESULTS = Path("assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/results.json")
GRANITE_REF_RESULTS = Path("assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/results.json")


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
    val_y = np.array([int(r["outcome_y"]) for r in val_rows], dtype=np.int64)
    val_pass = np.array([float(val_scored[str(r["id"])]["bag_logit"]) for r in val_rows], dtype=np.float64)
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
        pb_err_traj.append(-float(rec["bag_logit"]))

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


def write_4backbone_comparison(compare_root: Path, *, smoke: bool = False) -> dict:
    """Aggregate available 2nd-backbone results alongside Qwen3.5-9B and Granite-4.2-8B references."""
    ro_order = ("neg_logit", "prob_drop", "first_error_post")
    lines = [
        "# C010 Second-Backbone C005 Math Warm-Start Comparison (`m3_mil_softmin_lse`)",
        "",
        "All models trained identically on Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `kappa=1.0`, `seed=20261209`).",
        "",
        "| Model / Checkpoint | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    comp: dict = {"smoke": smoke, "models": {}}

    if not smoke and QWEN35_REF_RESULTS.is_file():
        q_ref = json.loads(QWEN35_REF_RESULTS.read_text(encoding="utf-8"))
        q_end = q_ref.get("arms", {}).get(ARM_NAME, {}).get("tags", {}).get("end")
        if q_end is not None:
            comp["models"]["qwen35_9b_ref"] = {"label": "Qwen3.5-9B (end@312, C005 ref)", "end": q_end}
            lines.extend(_format_matrix_rows("Qwen3.5-9B (end@312, C005 ref)", q_end, ro_order))

    for bb_key, default_label in (
        ("nemotron_nano8b", "Llama-3.1-Nemotron-Nano-8B-v1"),
        ("ministral3_8b", "Ministral-3-8B-Reasoning-2512"),
    ):
        res_p = compare_root / bb_key / "results.json"
        if not res_p.is_file():
            continue
        data = json.loads(res_p.read_text(encoding="utf-8"))
        arm_d = data.get("arms", {}).get(ARM_NAME, {})
        meta = arm_d.get("train_meta", {})
        label = str(meta.get("label") or default_label)
        tags = arm_d.get("tags", {})
        comp["models"][bb_key] = {"label": label, "train_meta": meta, "tags": tags}
        for tag in ("end", "best_auroc"):
            if tag not in tags:
                continue
            step_num = int(meta.get("total_opt_steps", 312)) if tag == "end" else int(meta.get("best_auroc_step", 0))
            lines.extend(_format_matrix_rows(f"{label} ({tag}@{step_num})", tags[tag], ro_order))

    if not smoke and GRANITE_REF_RESULTS.is_file():
        g_ref = json.loads(GRANITE_REF_RESULTS.read_text(encoding="utf-8"))
        g_arm = g_ref.get("arms", {}).get(ARM_NAME, {})
        g_end = g_arm.get("tags", {}).get("end")
        if g_end is not None:
            comp["models"]["granite42_8b_ref"] = {"label": "Granite-4.2-8B (end@312, C010 ref)", "end": g_end}
            lines.extend(_format_matrix_rows("Granite-4.2-8B (end@312, C010 ref)", g_end, ro_order))

    compare_root.mkdir(parents=True, exist_ok=True)
    (compare_root / "comparison_results.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    (compare_root / "comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--tags", nargs="+", default=["end", "best_auroc"])
    ap.add_argument("--compare-root", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    arm = str(params.get("arm", ARM_NAME))
    _, bb_label, _template_mode = resolve_model_setup(cfg, args.backbone)
    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    meta = json.loads((args.out / "checkpoints" / arm / "train_metrics.json").read_text())
    results: dict = {
        "smoke": args.smoke,
        "backbone": args.backbone,
        "label": bb_label,
        "arms": {
            arm: {
                "train_meta": {
                    k: meta[k]
                    for k in (
                        "backbone", "label", "arm", "model_path", "hidden_size", "lora_layers", "lora_params",
                        "seed", "n_train_pairs", "n_train_traces", "total_opt_steps", "best_auroc_step",
                        "best_val_auroc", "best_bce_step", "best_val_bce", "peak_vram_gb", "elapsed_min",
                    )
                    if k in meta
                },
                "tags": {},
            }
        },
    }

    lines = [
        f"# {bb_label} C005 Math Warm-Start (`m3_mil_softmin_lse`)",
        "",
        "Trained on Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `seed=20261209`), mirroring Qwen3.5-9B C005 `m3_mil_softmin_lse` 1-to-1.",
        "",
        "| Model / Checkpoint | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ro_order = ("neg_logit", "prob_drop", "first_error_post")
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
        lines.extend(_format_matrix_rows(f"{bb_label} ({tag}@{step_num})", ev, ro_order))

    if not args.smoke and QWEN35_REF_RESULTS.is_file():
        q_ref = json.loads(QWEN35_REF_RESULTS.read_text(encoding="utf-8"))
        q_end = q_ref.get("arms", {}).get(ARM_NAME, {}).get("tags", {}).get("end")
        if q_end is not None:
            results["qwen35_reference_end"] = q_end
            lines.extend(_format_matrix_rows("Qwen3.5-9B (end@312, C005 ref)", q_end, ro_order))
    if not args.smoke and GRANITE_REF_RESULTS.is_file():
        g_ref = json.loads(GRANITE_REF_RESULTS.read_text(encoding="utf-8"))
        g_end = g_ref.get("arms", {}).get(ARM_NAME, {}).get("tags", {}).get("end")
        if g_end is not None:
            results["granite42_reference_end"] = g_end
            lines.extend(_format_matrix_rows("Granite-4.2-8B (end@312, C010 ref)", g_end, ro_order))

    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)

    if args.compare_root is not None:
        write_4backbone_comparison(args.compare_root, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
