"""Evaluate scored arms of C007 asymmetric_y1_mil and write results.json + summary.md."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from src.experiments.c007_softmin_temp_and_asym_mil.asymmetric_y1_mil.arms import (
    ARMS_BY_NAME,
    C005_ANCHORS,
)
from src.utils.mil_train_eval import evaluate_arms_suite


def main() -> int:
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
        title="C007 Asymmetric y=1 MIL Study (Trimmed-y1 m in {1,3} + Asym Top-k/Bot-k k in {3,5} x Mixed/Disjoint)",
        c005_anchors=C005_ANCHORS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
