"""Evaluate trained `iter2_noterm_softmin` checkpoints (ckpt_best_auroc & ckpt_end) on DeltaBench v1.

Inputs
    --config   path to config.resolved.yaml
    --out      output directory containing scores/deltabench_{ckpt_best_auroc,ckpt_end}.jsonl
    --smoke    use smoke DeltaBench & val splits

Outputs
    results.json   full DeltaBench metrics across all readouts, domains & reflection slices + val outcome AUROC
    summary.md     concise Markdown report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.experiments.c008_longcot_deltabench_pilot.iter2_noterm_softmin.train_and_eval import (
    _get_setup,
    eval_deltabench_scored,
    eval_val_outcome,
)
from src.utils.deltabench_eval import load_jsonl


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{float(v):.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    db_cfg = _get_setup(cfg, "dataset", "deltabench_v1")
    metric_cfg = _get_setup(cfg, "metric", "deltabench_attribution_v1")
    z_thresh = float(metric_cfg.get("zscore_threshold", 1.0))

    db_path = Path(db_cfg["eval_jsonl"])
    if args.smoke:
        sp = db_path.parent / "smoke" / db_path.name
        if sp.exists():
            db_path = sp
    db_recs = load_jsonl(db_path)

    out_dir = Path(args.out)
    scores_dir = out_dir / "scores"
    results: dict[str, Any] = {"smoke": bool(args.smoke), "zscore_threshold": z_thresh, "checkpoints": {}}
    md_rows: list[str] = []

    for tag in ("ckpt_best_auroc", "ckpt_end"):
        db_score_p = scores_dir / f"deltabench_{tag}.jsonl"
        val_score_p = scores_dir / f"val_{tag}.jsonl"
        if not db_score_p.exists():
            continue
        scored_db = load_jsonl(db_score_p)
        by_id = {str(s["id"]): s for s in scored_db}
        sub_db = [r for r in db_recs if r["id"] in by_id]
        aligned = [by_id[r["id"]] for r in sub_db]
        db_ev = eval_deltabench_scored(sub_db, aligned, z_thresh=z_thresh)
        val_ev = eval_val_outcome(load_jsonl(val_score_p)) if val_score_p.exists() else {}
        results["checkpoints"][tag] = {"val": val_ev, "deltabench": db_ev}
        val_au_int = val_ev.get("outcome_auroc_interior")
        val_au_full = val_ev.get("outcome_auroc")
        pair_ac = val_ev.get("pair_acc_interior")
        fp_rate = val_ev.get("fp_diagnostics", {}).get("pos_step_fp_rate_micro")

        for readout_name, slices in db_ev.items():
            ov = slices["overall"]
            ma = slices.get("math", {})
            co = slices.get("code", {})
            pcb = slices.get("Physics&Chemistry&Biology", {})
            gen = slices.get("general", {})
            md_rows.append(
                f"| `{tag}` | `{readout_name}` | {_fmt(val_au_int)} ({_fmt(val_au_full)}) / {_fmt(pair_ac)} | {_fmt(fp_rate)} | {_fmt(ov['section_macro_f1'])} | {_fmt(ov['section_at_1'])} | {_fmt(ov['section_hit_at_1'])} | {_fmt(ov['section_auroc'])} | {_fmt(ov.get('step_at_1'))} | {_fmt(ma.get('section_macro_f1'))} / {_fmt(ma.get('section_at_1'))} / {_fmt(ma.get('section_auroc'))} | {_fmt(co.get('section_at_1'))} | {_fmt(pcb.get('section_at_1'))} | {_fmt(gen.get('section_at_1'))} | {_fmt(ov['rel_pos_bias'])} |"
            )

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    md = [
        "# C008 `iter2_noterm_softmin` Summary (Symmetric Terminal/Boxed-Masked Soft-Min $\\kappa=1$, 600 Steps)",
        "",
        "| Checkpoint | Readout | Val Int(Full) AUC / PairAcc | Pass FP $P(z<0\\mid y=1)$ | Overall Macro-F1 | Overall Sec@1 | Overall Hit@1 | Overall Sec-AUROC | Overall Step@1 | Math F1 / Sec@1 / AUC | Code Sec@1 | PCB Sec@1 | Gen Sec@1 | Pos Bias |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
        *md_rows,
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
