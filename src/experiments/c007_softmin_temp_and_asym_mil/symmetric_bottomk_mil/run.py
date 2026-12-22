"""Train and score one arm of C007 Symmetric Bottom-k MIL (Qwen3.5-9B LoRA, Mixed).

Inputs
    --config   resolved config.resolved.yaml
    --out      output directory under assets/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/
    --arm      arm name in ARMS_BY_NAME
    --smoke    run minimal smoke test

Outputs
    <out>/checkpoints/<arm>/{ckpt_end,ckpt_best_auroc,train_log.json}
    <out>/scores/<arm>/{end,best_auroc}/<split>_shard0.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from src.experiments.c007_softmin_temp_and_asym_mil.symmetric_bottomk_mil.arms import ARMS_BY_NAME
from src.utils.mil_bottomk import install_bottomk_dispatch
from src.utils.mil_train_eval import run_mil_arm


def main() -> int:
    install_bottomk_dispatch()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=list(ARMS_BY_NAME.keys()), required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    run_mil_arm(ARMS_BY_NAME[args.arm], cfg, args.out, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
