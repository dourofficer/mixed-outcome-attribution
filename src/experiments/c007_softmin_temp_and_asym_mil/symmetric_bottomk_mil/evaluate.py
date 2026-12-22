"""Evaluate scored arms of C007 Symmetric Bottom-k MIL and write results.json + summary.md.

Inputs
    --config         resolved config.resolved.yaml
    --out            output directory containing scores/<arm>/{end,best_auroc}/
    --arms           list of arm names to evaluate
    --results-name   JSON output filename
    --summary-name   Markdown output filename
    --smoke          smoke evaluation mode

Outputs
    <out>/<results-name>   full metrics JSON across 5 splits, readouts, and diagnostic slices
    <out>/<summary-name>   Markdown comparison table with C005 anchors
"""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from src.experiments.c007_softmin_temp_and_asym_mil.symmetric_bottomk_mil.arms import (
    ARMS_BY_NAME,
    C005_ANCHORS,
)
from src.utils.mil_bottomk import install_bottomk_dispatch
from src.utils.mil_train_eval import evaluate_arms_suite


def main() -> int:
    install_bottomk_dispatch()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS_BY_NAME.keys()))
    ap.add_argument("--results-name", default="results.json")
    ap.add_argument("--summary-name", default="summary.md")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    specs = [ARMS_BY_NAME[a] for a in args.arms]
    evaluate_arms_suite(
        specs,
        cfg,
        args.out,
        smoke=args.smoke,
        results_name=args.results_name,
        summary_name=args.summary_name,
        title="C007 Symmetric Bottom-k MIL Study (Bottom-k Mean & Bottom-k Soft-Min, k in {2,3,5}, Mixed)",
        c005_anchors=C005_ANCHORS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
