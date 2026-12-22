"""Aggregate all completed DeltaBench baseline shards into results.json and summary.md.

Inputs
    --config    path to config.resolved.yaml
    --out       output directory containing scores/<method>/shard*.jsonl
    --methods   optional list of methods to evaluate (defaults to all present under scores/)
    --smoke     use smoke DeltaBench eval JSONL

Outputs
    results.json   structured metrics across all methods, readouts, domains, and reflection slices
    summary.md     headline comparison tables (Overall + Math + OOD Code/PCB/General)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.utils.deltabench_eval import (
    aggregate_step_logits_to_sections,
    eval_deltabench_continuous,
    eval_deltabench_discrete,
    load_jsonl,
)


PRIMARY_SECTION_READOUTS = (
    ("pool_max_prob_drop", "prob_drop"),
    ("pool_max_prob_drop_no0", "prob_drop_no0"),
    ("pool_max_logit_drop", "logit_drop"),
    ("sec_min_drop", "logit_drop"),
    ("pool_neg_min_z", "neg_logit"),
    ("pool_neg_softmin_z", "neg_logit"),
    ("sec_end_prob_drop", "prob_drop"),
    ("sec_end_neg_logit", "neg_logit"),
    ("sec_min_prob_drop", "prob_drop"),
    ("pool_max_fep", "first_error_post"),
)


def _get_setup(cfg: dict[str, Any], kind: str, target_id: str | None = None) -> dict[str, Any]:
    node = cfg["setup"][kind]
    if isinstance(node, list):
        for entry in node:
            if target_id is None or entry.get("id") == target_id:
                return entry["content"]
        raise KeyError(f"Setup {kind}/{target_id} not found")
    return node["content"] if "content" in node else node


def _load_method_rows(method_dir: Path) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for p in sorted(method_dir.glob("shard*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    by_id[str(row["id"])] = row
    return by_id


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{float(v):.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    db_cfg = _get_setup(cfg, "dataset", "deltabench_v1")
    metric_cfg = _get_setup(cfg, "metric", "deltabench_attribution_v1")
    z_thresh = float(metric_cfg.get("zscore_threshold", 1.0))

    eval_path = Path(db_cfg["eval_jsonl"])
    if args.smoke:
        smoke_eval = eval_path.parent / "smoke" / eval_path.name
        if smoke_eval.exists():
            eval_path = smoke_eval
    records = load_jsonl(eval_path)

    out_dir = Path(args.out)
    scores_root = out_dir / "scores"
    if args.methods:
        methods = list(args.methods)
    else:
        methods = sorted(p.name for p in scores_root.iterdir() if p.is_dir()) if scores_root.exists() else []

    results: dict[str, Any] = {"smoke": bool(args.smoke), "zscore_threshold": z_thresh, "methods": {}}
    md_rows: list[str] = []

    for method in methods:
        mdir = scores_root / method
        if not mdir.exists():
            continue
        by_id = _load_method_rows(mdir)
        sub_recs = [r for r in records if r["id"] in by_id]
        if not sub_recs:
            continue
        sample_kind = by_id[sub_recs[0]["id"]].get("kind")

        if sample_kind == "heuristics":
            h_names = list(by_id[sub_recs[0]["id"]]["section_scores"].keys())
            results["methods"][method] = {}
            for hn in h_names:
                sec_sc = [by_id[r["id"]]["section_scores"][hn] for r in sub_recs]
                ev = eval_deltabench_continuous(sub_recs, sec_sc, step_err_scores=None, z_thresh=z_thresh)
                results["methods"][method][hn] = ev
                ov = ev["overall"]
                ma = ev.get("math", {})
                md_rows.append(
                    f"| `{method}/{hn}` | `{ov['n_error_traces']}` | {_fmt(ov['section_macro_f1'])} | {_fmt(ov['section_at_1'])} | {_fmt(ov['section_hit_at_1'])} | {_fmt(ov['section_auroc'])} | — | {_fmt(ma.get('section_macro_f1'))} | {_fmt(ma.get('section_at_1'))} | {_fmt(ov['rel_pos_bias'])} |"
                )

        elif sample_kind == "step_logits":
            agg_per_rec = [
                aggregate_step_logits_to_sections(
                    by_id[r["id"]]["validity_logits"],
                    r["section_step_ranges"],
                    kappa=1.0,
                )
                for r in sub_recs
            ]
            for r, a in zip(sub_recs, agg_per_rec):
                z_arr = np.asarray(by_id[r["id"]]["validity_logits"], dtype=np.float64)
                pd = np.array(a["step"]["prob_drop"], dtype=np.float64, copy=True)
                if pd.size > 0:
                    pd[0] = 0.0
                ld = np.asarray(a["step"]["logit_drop"], dtype=np.float64)
                n_steps = int(pd.size)
                m = len(r["section_step_ranges"])
                p_pd0 = np.zeros(m, dtype=np.float64)
                p_ld = np.zeros(m, dtype=np.float64)
                sec_mins = np.zeros(m, dtype=np.float64)
                for j, (sr, er) in enumerate(r["section_step_ranges"]):
                    s_i = min(max(0, int(sr)), max(0, n_steps - 1))
                    e_i = min(max(s_i + 1, int(er)), n_steps)
                    p_pd0[j] = float(np.max(pd[s_i:e_i]))
                    p_ld[j] = float(np.max(ld[s_i:e_i]))
                    sec_mins[j] = float(np.min(z_arr[s_i:e_i]))
                smd = np.zeros(m, dtype=np.float64)
                if m > 1:
                    smd[1:] = sec_mins[:-1] - sec_mins[1:]
                a["step"]["prob_drop_no0"] = pd
                a["section"]["pool_max_prob_drop_no0"] = p_pd0
                a["section"]["pool_max_logit_drop"] = p_ld
                a["section"]["sec_min_drop"] = smd
            results["methods"][method] = {}
            for sec_key, step_key in PRIMARY_SECTION_READOUTS:
                sec_sc = [a["section"][sec_key] for a in agg_per_rec]
                step_sc = [a["step"][step_key] for a in agg_per_rec]
                ev = eval_deltabench_continuous(sub_recs, sec_sc, step_err_scores=step_sc, z_thresh=z_thresh)
                results["methods"][method][sec_key] = ev
                ov = ev["overall"]
                ma = ev.get("math", {})
                md_rows.append(
                    f"| `{method}` (`{sec_key}`) | `{ov['n_error_traces']}` | {_fmt(ov['section_macro_f1'])} | {_fmt(ov['section_at_1'])} | {_fmt(ov['section_hit_at_1'])} | {_fmt(ov['section_auroc'])} | {_fmt(ov.get('step_at_1'))} | {_fmt(ma.get('section_macro_f1'))} | {_fmt(ma.get('section_at_1'))} | {_fmt(ov['rel_pos_bias'])} |"
                )

        elif sample_kind == "discrete_critic":
            pred_sets = [by_id[r["id"]]["pred_error_sections"] for r in sub_recs]
            pred_firsts = [by_id[r["id"]].get("pred_first_section") for r in sub_recs]
            ev = eval_deltabench_discrete(sub_recs, pred_sets, pred_firsts)
            gen_toks = [int(by_id[r["id"]].get("n_gen_tokens", 0)) for r in sub_recs]
            closed = [bool(by_id[r["id"]].get("closed_think", False)) for r in sub_recs]
            ev["generation_stats"] = {
                "mean_gen_tokens": float(np.mean(gen_toks)) if gen_toks else 0.0,
                "closed_think_rate": float(np.mean(closed)) if closed else 0.0,
            }
            results["methods"][method] = ev
            ov = ev["overall"]
            ma = ev.get("math", {})
            md_rows.append(
                f"| `{method}` (critic) | `{ov['n_error_traces']}` | {_fmt(ov['section_macro_f1'])} | {_fmt(ov['section_at_1'])} | {_fmt(ov['section_hit_at_1'])} | — | — | {_fmt(ma.get('section_macro_f1'))} | {_fmt(ma.get('section_at_1'))} | {_fmt(ov['rel_pos_bias'])} |"
            )

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    md = [
        "# C008 DeltaBench Baselines Summary",
        "",
        "| Method (Readout) | n_err | Overall Macro-F1 | Overall Sec@1 | Overall Hit@1 | Overall Sec-AUROC | Overall Step@1 | Math Macro-F1 | Math Sec@1 | Pos Bias |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *md_rows,
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
