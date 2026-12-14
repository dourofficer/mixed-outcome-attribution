"""Rollouts per task against task breadth at a fixed trace budget, for the per-step value probe on VersaPRM.

Inputs
    --config   config.resolved.yaml; params.embeddings names the VersaPRM layer-27 embedding file
Outputs
    <out>/exp2_stepmlp_L27.json   test metrics per (tasks, rollouts) regime and per loss variant, three readouts each
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.utils.outcome_core import EmbeddingDataset, agg_seeds, build_subset_indices
from src.utils.run_config import run_plan
from src.utils.step_mlp_scorers import train_m1_stepmlp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config.resolved.yaml of this run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    embs, seeds, epochs, params = run_plan(args.config, args.smoke)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = EmbeddingDataset(embs[0], device)
    val_idx = ds.get_indices("val")
    test_idx, test_fe, test_lens, test_em = ds.get_eval_subset("test")

    configs = [
        ("n4000_k1/unweighted", "n4000_k1", False, 0.0),
        ("n1000_k4/unweighted", "n1000_k4", False, 0.0),
        ("n500_k8/unweighted", "n500_k8", False, 0.0),
        ("n1000_k1/unweighted", "n1000_k1", False, 0.0),
        ("n1000_k8/unweighted", "n1000_k8", False, 0.0),
        ("n1000_k8/calibrated", "n1000_k8", True, 0.0),
        ("n1000_k8/pair0.5", "n1000_k8", False, 0.5),
        ("n1000_k8/cal+pair0.5", "n1000_k8", True, 0.5),
    ]
    out = {}
    for label, mode, cal, pw in configs:
        md, rd, lo, vaucs = [], [], [], []
        for s in seeds:
            _, ph, grps = build_subset_indices(ds, mode, seed=100 + s)
            r = train_m1_stepmlp(ds, grps, ph, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, calibrated=cal, pair_w=pw, epochs=epochs)
            md.append(r["maxdrop"])
            rd.append(r["reldrop"])
            lo.append(r["logodds"])
            vaucs.append(r["val_outcome_auroc"])
        out[label] = {
            "val_outcome_auroc": float(np.mean(vaucs)),
            "maxdrop": agg_seeds(md),
            "reldrop": agg_seeds(rd),
            "logodds": agg_seeds(lo),
        }
        a, e = out[label]["reldrop"]["all"], out[label]["reldrop"]["early"]
        print(
            f"{label:24s} (vAUC={np.mean(vaucs):.3f}) | reldrop: All S@1={a['step1']} ±1={a['step1_pm1']} AUC1={a['auroc_1st']} Off={a['offset']} | "
            f"Early S@1={e['step1']} AUC1={e['auroc_1st']} Off={e['offset']}",
            flush=True,
        )

    out_path = args.out / "exp2_stepmlp_L27.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
