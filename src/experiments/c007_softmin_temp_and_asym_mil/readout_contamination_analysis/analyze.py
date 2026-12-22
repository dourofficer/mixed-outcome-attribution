"""Change-point readout comparison and error-aligned downstream contamination analysis (0 GPUs).

Inputs
    --config   resolved config.resolved.yaml naming read-only score directories from C005 & C007
    --out      output directory under assets/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/
    --smoke    evaluate on a small smoke subset of traces

Outputs
    <out>/results.json   full 6-readout matrix and error-aligned contamination trajectories across models & splits
    <out>/summary.md     publication-ready Markdown tables comparing readouts and downstream contamination
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.utils.mil_objectives import compute_mil_readouts, passing_trace_fp_diagnostics
from src.utils.mil_train_eval import load_clean_eval_datasets
from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)

READOUT_NAMES: tuple[str, ...] = (
    "neg_logit",
    "prob_drop",
    "logit_drop",
    "first_error_post",
    "prefix_max_prob_drop",
    "first_thresh_05",
)
REL_DELTAS: tuple[int, ...] = (-2, -1, 0, 1, 2, 3)


def compute_extended_readouts(rec: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute 6 parameter-free change-point and value readouts from a trace's step validity logits."""
    base = compute_mil_readouts(rec)
    z = np.asarray(rec["validity_logits"], dtype=np.float64)
    p = np.exp(-np.logaddexp(0.0, -z))
    t_len = int(z.shape[0])

    # prefix_max_prob_drop: max_{0 <= u < t} p_u - p_t for t >= 1, and 1 - p_0 at t = 0
    pref_max_drop = np.empty_like(p)
    if t_len > 0:
        pref_max_drop[0] = 1.0 - p[0]
        running_max = p[0]
        for t in range(1, t_len):
            pref_max_drop[t] = running_max - p[t]
            if p[t] > running_max:
                running_max = p[t]

    # first_thresh_05: argmax picks earliest step with p_t < 0.5 (or argmin p_t if none cross 0.5)
    first_thresh = np.empty_like(p)
    for t in range(t_len):
        if p[t] < 0.5:
            first_thresh[t] = 10.0 - 1e-3 * float(t)
        else:
            first_thresh[t] = -p[t]

    return {
        "neg_logit": base["neg_logit"],
        "prob_drop": base["prob_drop"],
        "logit_drop": base["logit_drop"],
        "first_error_post": base["first_error_post"],
        "prefix_max_prob_drop": pref_max_drop,
        "first_thresh_05": first_thresh,
    }


def compute_contamination_profile(
    rows: list[dict[str, Any]],
    scores_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Quantify downstream contamination: argmax offset relative to t* and error-aligned p(t*+delta), z(t*+delta)."""
    p_by_delta: dict[int, list[float]] = {d: [] for d in REL_DELTAS}
    z_by_delta: dict[int, list[float]] = {d: [] for d in REL_DELTAS}
    p_term_fail: list[float] = []
    z_term_fail: list[float] = []
    p_drop_at_err: list[float] = []
    p_drop_after_err: list[float] = []

    offset_stats: dict[str, dict[str, list[float]]] = {
        rname: {"early": [], "exact": [], "late": [], "offset": [], "is_term": []}
        for rname in ("neg_logit", "prob_drop", "first_error_post", "prefix_max_prob_drop")
    }

    n_fail = 0
    for row in rows:
        fe = int(row.get("first_error_step", -1))
        if fe < 0:
            continue
        rec = scores_by_id.get(str(row["id"]))
        if rec is None:
            continue
        z = np.asarray(rec["validity_logits"], dtype=np.float64)
        t_len = int(z.shape[0])
        if fe >= t_len or t_len == 0:
            continue
        n_fail += 1
        p = np.exp(-np.logaddexp(0.0, -z))

        for d in REL_DELTAS:
            pos = fe + d
            if 0 <= pos < t_len:
                p_by_delta[d].append(float(p[pos]))
                z_by_delta[d].append(float(z[pos]))

        p_term_fail.append(float(p[-1]))
        z_term_fail.append(float(z[-1]))
        p_prev = 1.0 if fe == 0 else float(p[fe - 1])
        p_drop_at_err.append(p_prev - float(p[fe]))
        if fe < t_len - 1:
            p_drop_after_err.append(float(p[fe]) - float(p[-1]))

        rds = compute_extended_readouts(rec)
        for rname, bucket in offset_stats.items():
            pred = int(np.argmax(rds[rname]))
            bucket["early"].append(1.0 if pred < fe else 0.0)
            bucket["exact"].append(1.0 if pred == fe else 0.0)
            bucket["late"].append(1.0 if pred > fe else 0.0)
            bucket["offset"].append(float(pred - fe))
            bucket["is_term"].append(1.0 if pred == t_len - 1 else 0.0)

    def _m(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    return {
        "n_fail": n_fail,
        "p_by_delta": {str(d): _m(p_by_delta[d]) for d in REL_DELTAS},
        "z_by_delta": {str(d): _m(z_by_delta[d]) for d in REL_DELTAS},
        "p_term_fail": _m(p_term_fail),
        "z_term_fail": _m(z_term_fail),
        "p_drop_at_err": _m(p_drop_at_err),
        "p_drop_after_err": _m(p_drop_after_err),
        "readout_offsets": {
            rname: {k: _m(v) for k, v in bucket.items()}
            for rname, bucket in offset_stats.items()
        },
    }


def _load_split_scores(score_dir: Path, split_name: str) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for p in sorted(score_dir.glob(f"{split_name}_shard*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                by_id[str(rec["id"])] = rec
    return by_id


def _bag_err_score(rec: dict[str, Any]) -> float:
    if "bag_logit" in rec and rec["bag_logit"] is not None:
        return -float(rec["bag_logit"])
    z = np.asarray(rec["validity_logits"], dtype=np.float64)
    if z.size == 0:
        return 0.0
    # Survival log-probability fallback (for Survival MIL records without bag_logit)
    return float(np.sum(np.logaddexp(0.0, -z)))


def analyze_model(
    *,
    name: str,
    group: str,
    score_dir: Path,
    eval_datasets: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    val_rows = eval_datasets["actprm_clean_val"]
    val_scores = _load_split_scores(score_dir, "actprm_clean_val")
    thr_youden = 0.0
    if val_scores:
        matched_val = [r for r in val_rows if str(r["id"]) in val_scores]
        ys_v = np.asarray([int(r["outcome_y"]) for r in matched_val], dtype=np.int64)
        if np.any(ys_v == 1) and np.any(ys_v == 0):
            err_v = np.asarray([_bag_err_score(val_scores[str(r["id"])]) for r in matched_val], dtype=np.float64)
            thr_youden = float(calibrate_youden_threshold(err_v, 1 - ys_v))

    split_out: dict[str, Any] = {}
    for sname in ("actprm_clean_test", "actprm_test", "prm800k_test", "processbench_test"):
        rows = eval_datasets[sname]
        by_id = _load_split_scores(score_dir, sname)
        matched_rows = [r for r in rows if str(r["id"]) in by_id]
        if not matched_rows:
            continue
        readouts_res: dict[str, Any] = {}
        if sname == "processbench_test":
            pb_err_traj = [_bag_err_score(by_id[str(r["id"])]) for r in matched_rows]
            for rname in READOUT_NAMES:
                sc_list = [compute_extended_readouts(by_id[str(r["id"])])[rname] for r in matched_rows]
                loc = eval_processbench_localization(matched_rows, sc_list)["overall"]
                f1 = eval_processbench_f1(
                    matched_rows,
                    sc_list,
                    threshold=thr_youden,
                    traj_scores=pb_err_traj,
                    mode="argmax_if_above",
                )["macro_f1"]
                readouts_res[rname] = {
                    "step1": float(loc["step1"]),
                    "auroc_1st": float(loc["auroc_1st"]),
                    "f1": float(f1["f1"]),
                }
        else:
            fail_rows = [r for r in matched_rows if int(r["outcome_y"]) == 0 and int(r.get("first_error_step", -1)) >= 0]
            fe = np.asarray([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
            lens = np.asarray([len(r["steps"]) for r in fail_rows], dtype=np.int64)
            ems = [np.arange(L) == f for f, L in zip(fe, lens)]
            for rname in READOUT_NAMES:
                sc_list = [compute_extended_readouts(by_id[str(r["id"])])[rname] for r in fail_rows]
                ev = eval_scores_all_and_early(sc_list, fe, lens, ems)
                readouts_res[rname] = {
                    "step1": float(ev["all"]["step1"]),
                    "auroc_1st": float(ev["all"]["auroc_1st"]),
                    "early_step1": float(ev["early"]["step1"]),
                }
        contam = compute_contamination_profile(matched_rows, by_id)
        fp = passing_trace_fp_diagnostics(matched_rows, by_id) if sname == "actprm_clean_test" else None
        split_out[sname] = {
            "n_matched": len(matched_rows),
            "readouts": readouts_res,
            "contamination": contam,
            "fp_diag": fp,
        }

    return {"name": name, "group": group, "score_dir": str(score_dir), "splits": split_out}


def _f(v: float) -> str:
    return f"{v:.3f}" if (v is not None and math.isfinite(v)) else "—"


def write_summary_md(results: dict[str, Any], out_path: Path) -> None:
    models = results["models"]
    lines: list[str] = [
        "# C007 Change-Point Readout & Downstream Contamination Analysis",
        "",
        "## 1. Parameter-Free Readout Comparison (Step@1 across ActPRM / PRM800K / ProcessBench)",
        "",
        "| Model | Group | `-z_t` (AP/PRM/PB) | `prob_drop` (AP/PRM/PB) | `prefix_max_drop` (AP/PRM/PB) | `logit_drop` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | `first_thresh_05` (AP/PRM/PB) | Best Readout (`PB`) |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |",
    ]
    for m in models:
        sp = m["splits"]
        def _trip(rname: str) -> str:
            vals = [
                _f(sp.get(s, {}).get("readouts", {}).get(rname, {}).get("step1", float("nan")))
                for s in ("actprm_test", "prm800k_test", "processbench_test")
            ]
            return "/".join(vals)
        pb_rds = sp.get("processbench_test", {}).get("readouts", {})
        best_r = max(pb_rds.items(), key=lambda kv: kv[1]["step1"])[0] if pb_rds else "—"
        lines.append(
            f"| `{m['name']}` | {m['group']} | {_trip('neg_logit')} | {_trip('prob_drop')} | "
            f"{_trip('prefix_max_prob_drop')} | {_trip('logit_drop')} | {_trip('first_error_post')} | "
            f"{_trip('first_thresh_05')} | `{best_r}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Downstream Contamination Profile (`actprm_clean_test` failing traces, aligned at $t^\\star$)",
            "",
            "| Model | `-z_t` Early/Exact/Late | `-z_t` Offset (`Term%`) | `prob_drop` Early/Exact/Late | `prob_drop` Offset | $p_{t^\\star-2}$ | $p_{t^\\star-1}$ | $p_{t^\\star}$ | $p_{t^\\star+1}$ | $p_{t^\\star+2}$ | $p_{\\text{last}}$ | $\\Delta p_{t^\\star}$ / $\\Delta p_{\\text{post}}$ |",
            "| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for m in models:
        ac = m["splits"].get("actprm_clean_test")
        if not ac:
            continue
        c = ac["contamination"]
        nz = c["readout_offsets"]["neg_logit"]
        pd = c["readout_offsets"]["prob_drop"]
        p_d = c["p_by_delta"]
        lines.append(
            f"| `{m['name']}` | {nz['early']:.2f}/{nz['exact']:.2f}/{nz['late']:.2f} | "
            f"{nz['offset']:+.2f} ({100*nz['is_term']:.0f}%) | "
            f"{pd['early']:.2f}/{pd['exact']:.2f}/{pd['late']:.2f} | {pd['offset']:+.2f} | "
            f"{_f(p_d['-2'])} | {_f(p_d['-1'])} | {_f(p_d['0'])} | {_f(p_d['1'])} | {_f(p_d['2'])} | "
            f"{_f(c['p_term_fail'])} | {_f(c['p_drop_at_err'])} / {_f(c['p_drop_after_err'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. OOD Downstream Contamination (`processbench_test` failing traces, aligned at $t^\\star$)",
            "",
            "| Model | `-z_t` Late% (Offset) | `prob_drop` Late% (Offset) | $p_{t^\\star-1}$ | $p_{t^\\star}$ | $p_{t^\\star+1}$ | $p_{\\text{last}}$ | $\\Delta p_{t^\\star}$ / $\\Delta p_{\\text{post}}$ |",
            "| --- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for m in models:
        pb = m["splits"].get("processbench_test")
        if not pb:
            continue
        c = pb["contamination"]
        nz = c["readout_offsets"]["neg_logit"]
        pd = c["readout_offsets"]["prob_drop"]
        p_d = c["p_by_delta"]
        lines.append(
            f"| `{m['name']}` | {100*nz['late']:.1f}% ({nz['offset']:+.2f}) | "
            f"{100*pd['late']:.1f}% ({pd['offset']:+.2f}) | "
            f"{_f(p_d['-1'])} | {_f(p_d['0'])} | {_f(p_d['1'])} | {_f(c['p_term_fail'])} | "
            f"{_f(c['p_drop_at_err'])} / {_f(c['p_drop_after_err'])} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    eval_datasets = load_clean_eval_datasets(
        cfg,
        smoke=args.smoke,
        smoke_eval_n=int(cfg["params"].get("smoke_eval_traces", 32)),
    )

    models_cfg = cfg["params"]["models"]
    analyzed: list[dict[str, Any]] = []
    skipped: list[str] = []
    for entry in models_cfg:
        sdir = Path(entry["score_dir"])
        if not sdir.is_dir():
            if entry.get("optional", False):
                skipped.append(entry["name"])
                continue
            raise FileNotFoundError(f"Required score_dir missing: {sdir}")
        res = analyze_model(
            name=entry["name"],
            group=entry["group"],
            score_dir=sdir,
            eval_datasets=eval_datasets,
        )
        analyzed.append(res)
        print(f"[readout_analysis] analyzed {entry['name']} ({len(res['splits'])} splits)", flush=True)

    payload = {"models": analyzed, "skipped_optional": skipped, "readouts": list(READOUT_NAMES)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_md(payload, args.out / "summary.md")
    print(f"[readout_analysis] DONE ({len(analyzed)} models analyzed, {len(skipped)} optional skipped)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
