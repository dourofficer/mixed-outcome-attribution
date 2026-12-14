"""Outcome-only methods against human first-error labels on the PRM800K test split.

Inputs
    --config   config.resolved.yaml; params.embeddings names the PRM800K layer-27 embedding file, whose training
               outcomes come from automatic answer matching and whose test labels are the human first errors
Outputs
    <out>/exp3_prm800k_L27.json   test metrics of the baselines, the value-drop models, the survival models and
                                  the step-label upper bound
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.utils.outcome_core import (
    EmbeddingDataset,
    agg_seeds,
    build_subset_indices,
    run_l2_oracle,
    run_m1,
    run_m3,
    run_oat_baseline,
    run_trivial_and_position_baselines,
)
from src.utils.run_config import run_plan
from src.utils.step_mlp_scorers import train_m1_stepmlp, train_m3_variant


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
    tr_idx, p_hat, groups = build_subset_indices(ds, "n1000_k8", seed=0)  # all train_mc rows
    print(
        f"PRM800K L27: train={len(tr_idx)} (pass={int(ds.outcome_y[tr_idx].sum())}, fail={int((1-ds.outcome_y[tr_idx]).sum())}), "
        f"val={len(val_idx)}, test_human_fail={len(test_idx)} (early={int(np.sum(test_fe < test_lens - 1))})",
        flush=True,
    )

    out: dict = {
        "n_train": int(len(tr_idx)),
        "n_train_pass": int(ds.outcome_y[tr_idx].sum()),
        "n_test_all": int(len(test_idx)),
        "n_test_early": int(np.sum(test_fe < test_lens - 1)),
        "results": {},
    }

    # 1. Trivial + Position-Prior
    triv = run_trivial_and_position_baselines(ds, tr_idx, test_idx, test_fe, test_lens, test_em)
    for k, v in triv.items():
        out["results"][k] = v

    # 2. OAT-style
    oat_l2, oat_cos = [], []
    for s in seeds:
        r = run_oat_baseline(ds, tr_idx, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, epochs=epochs)
        oat_l2.append(r["OAT-L2"])
        oat_cos.append(r["OAT-Cos"])
    out["results"]["OAT-L2"] = agg_seeds(oat_l2)
    out["results"]["OAT-Cos"] = agg_seeds(oat_cos)

    # 3. L2 Oracle
    l2 = [run_l2_oracle(ds, tr_idx, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, epochs=epochs) for s in seeds]
    out["results"]["L2-Oracle"] = agg_seeds(l2)

    # 4. M1-StepMLP (unweighted + pair0.5)
    for nm, pw in [("M1-StepMLP", 0.0), ("M1-StepMLP+pair", 0.5)]:
        md, rd, lo, vaucs = [], [], [], []
        for s in seeds:
            r = train_m1_stepmlp(ds, groups, p_hat, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, calibrated=False, pair_w=pw, epochs=epochs)
            md.append(r["maxdrop"])
            rd.append(r["reldrop"])
            lo.append(r["logodds"])
            vaucs.append(r["val_outcome_auroc"])
        for rn, rl in [("maxdrop", md), ("reldrop", rd), ("logodds", lo)]:
            out["results"][f"{nm}/{rn}"] = agg_seeds(rl)
            out["results"][f"{nm}/{rn}"]["val_outcome_auroc"] = float(np.mean(vaucs))

    # 5. M1-Transformer (unweighted)
    md, dt, fd, vaucs = [], [], [], []
    for s in seeds:
        r = run_m1(ds, groups, p_hat, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, calibrated=False, epochs=epochs)
        md.append(r["maxdrop"])
        dt.append(r["detrend"])
        fd.append(r["firstdrop"])
        vaucs.append(r["val_outcome_auroc"])
    for rn, rl in [("maxdrop", md), ("firstdrop", fd)]:
        out["results"][f"M1-Transformer/{rn}"] = agg_seeds(rl)
        out["results"][f"M1-Transformer/{rn}"]["val_outcome_auroc"] = float(np.mean(vaucs))

    # 6. M3-Bidir and M3-StepMLP
    nor, srv, vaucs = [], [], []
    for s in seeds:
        r = run_m3(ds, groups, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, lam_sparse=0.05, mu_margin=0.0, epochs=epochs)
        nor.append(r["noisyor"])
        srv.append(r["survival"])
        vaucs.append(r["val_outcome_auroc"])
    out["results"]["M3-Bidir/NoisyOR"] = agg_seeds(nor)
    out["results"]["M3-Bidir/Survival"] = agg_seeds(srv)
    out["results"]["M3-Bidir/NoisyOR"]["val_outcome_auroc"] = float(np.mean(vaucs))
    out["results"]["M3-Bidir/Survival"]["val_outcome_auroc"] = float(np.mean(vaucs))

    for var in ["M3-StepMLP", "M3-StepDiffOnly"]:
        nor, srv, vaucs = [], [], []
        for s in seeds:
            r = train_m3_variant(ds, groups, val_idx, test_idx, test_fe, test_lens, test_em, var, seed=s, epochs=epochs)
            nor.append(r["noisyor"])
            srv.append(r["survival"])
            vaucs.append(r["val_outcome_auroc"])
        out["results"][f"{var}/NoisyOR"] = agg_seeds(nor)
        out["results"][f"{var}/Survival"] = agg_seeds(srv)
        out["results"][f"{var}/NoisyOR"]["val_outcome_auroc"] = float(np.mean(vaucs))
        out["results"][f"{var}/Survival"]["val_outcome_auroc"] = float(np.mean(vaucs))

    # Pretty print
    print("\n=== PRM800K HUMAN-LABELED TEST RESULTS (L27) ===")
    for k, v in out["results"].items():
        a, e = v["all"], v["early"]
        def f(d, key):
            val = d[key]
            return val if isinstance(val, str) else f"{val:.3f}      "
        va = v.get("val_outcome_auroc", float("nan"))
        va_s = f"{va:.3f}" if va == va else "  -  "
        print(f"{k:26s} | All S@1={f(a,'step1'):>13s} ±1={f(a,'step1_pm1'):>13s} AUC1={f(a,'auroc_1st'):>13s} Off={f(a,'offset'):>13s} | Early S@1={f(e,'step1'):>13s} AUC1={f(e,'auroc_1st'):>13s} | vAUC={va_s}", flush=True)

    out_path = args.out / "exp3_prm800k_L27.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
