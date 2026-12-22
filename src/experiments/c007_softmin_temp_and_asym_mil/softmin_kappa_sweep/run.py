"""Train and score one arm of C007 softmin_kappa_sweep."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from src.experiments.c007_softmin_temp_and_asym_mil.softmin_kappa_sweep.arms import ARMS_BY_NAME
from src.utils.mil_train_eval import run_mil_arm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=tuple(ARMS_BY_NAME.keys()), required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    return run_mil_arm(ARMS_BY_NAME[args.arm], cfg, args.out, smoke=args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
