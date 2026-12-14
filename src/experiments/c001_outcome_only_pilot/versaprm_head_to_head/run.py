"""Baselines, prefix value drop and full-trajectory survival on VersaPRM, with the first rollouts-per-task ablation.

Inputs
    --config   config.resolved.yaml; params.embeddings lists one VersaPRM embedding file per layer
Outputs
    <out>/<embedding file stem>.json   test metrics per method under "exp1" (1,000 tasks x 8 rollouts) and per
                                       (tasks, rollouts) regime under "exp2", mean and std over the seeds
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config.resolved.yaml of this run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    embs, seeds, epochs, params = run_plan(args.config, args.smoke)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for emb in embs:
        t0 = time.time()
        ds = EmbeddingDataset(emb, device)
        print(f"Loaded {emb} on {device}: {ds.n_traces} traces, layer={ds.layer}, d={ds.d_in}", flush=True)

        val_idx = ds.get_indices("val")
        test_idx, test_fe, test_lens, test_em = ds.get_eval_subset("test")
        print(
            f"Test eval failed traces: {len(test_idx)} all, "
            f"{int(np.sum(test_fe < test_lens - 1))} early (t* < T-1)",
            flush=True,
        )

        results: dict = {
            "emb": str(emb),
            "layer": ds.layer,
            "seeds": seeds,
            "test_n_all": int(len(test_idx)),
            "test_n_early": int(np.sum(test_fe < test_lens - 1)),
            "exp1": {},
            "exp2": {},
        }

        # ==================== EXP 1: Main Head-to-Head (N=1000, K=8) ====================
        tr_idx_mc, p_hat_mc, groups_mc = build_subset_indices(ds, "n1000_k8", seed=0)

        # 1a. Deterministic / shortcut baselines
        triv = run_trivial_and_position_baselines(ds, tr_idx_mc, test_idx, test_fe, test_lens, test_em)
        for k, v in triv.items():
            results["exp1"][k] = {"all": v["all"], "early": v["early"]}

        # 1b. OAT-style success-only baseline
        oat_l2_runs, oat_cos_runs = [], []
        for s in seeds:
            r = run_oat_baseline(ds, tr_idx_mc, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, epochs=epochs)
            oat_l2_runs.append(r["OAT-L2"])
            oat_cos_runs.append(r["OAT-Cos"])
        results["exp1"]["OAT-L2"] = agg_seeds(oat_l2_runs)
        results["exp1"]["OAT-Cos"] = agg_seeds(oat_cos_runs)
        print(f"[Exp1] OAT-L2    all Step@1={results['exp1']['OAT-L2']['all']['step1']} | early={results['exp1']['OAT-L2']['early']['step1']}", flush=True)

        # 1c. L2 Oracle
        l2_runs = [
            run_l2_oracle(ds, tr_idx_mc, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, epochs=epochs)
            for s in seeds
        ]
        results["exp1"]["L2-Oracle"] = agg_seeds(l2_runs)
        print(f"[Exp1] L2-Oracle all Step@1={results['exp1']['L2-Oracle']['all']['step1']} | early={results['exp1']['L2-Oracle']['early']['step1']}", flush=True)

        # 1d. M1 (Calibrated vs Unweighted)
        for name, cal in [("M1-Calibrated", True), ("M1-Unweighted", False)]:
            md, dt, fd, vaucs = [], [], [], []
            for s in seeds:
                r = run_m1(ds, groups_mc, p_hat_mc, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, calibrated=cal, epochs=epochs)
                md.append(r["maxdrop"])
                dt.append(r["detrend"])
                fd.append(r["firstdrop"])
                vaucs.append(r["val_outcome_auroc"])
            for rname, rlist in [("maxdrop", md), ("detrend", dt), ("firstdrop", fd)]:
                key = f"{name}/{rname}"
                results["exp1"][key] = agg_seeds(rlist)
                results["exp1"][key]["val_outcome_auroc"] = float(np.mean(vaucs))
            print(
                f"[Exp1] {name:13s} (valAUC={np.mean(vaucs):.3f}) maxdrop={results['exp1'][f'{name}/maxdrop']['all']['step1']} "
                f"early={results['exp1'][f'{name}/maxdrop']['early']['step1']} | firstdrop early={results['exp1'][f'{name}/firstdrop']['early']['step1']}",
                flush=True,
            )

        # 1e. M3 (Noisy-OR & Survival) across small clean (lam, mu, mixed_only) grid
        m3_configs = [
            ("M3(lam=0.00,mu=0.0)", 0.00, 0.0, False),
            ("M3(lam=0.05,mu=0.0)", 0.05, 0.0, False),
            ("M3(lam=0.05,mu=0.5)", 0.05, 0.5, False),
            ("M3(lam=0.20,mu=0.5)", 0.20, 0.5, False),
            ("M3(lam=0.05,mu=0.5,mixOnly)", 0.05, 0.5, True),
        ]
        if args.smoke:
            m3_configs = m3_configs[:2]
        for cname, lam, mu, mix_only in m3_configs:
            nor, srv, vaucs, vnlls = [], [], [], []
            for s in seeds:
                r = run_m3(
                    ds, groups_mc, val_idx, test_idx, test_fe, test_lens, test_em,
                    seed=s, lam_sparse=lam, mu_margin=mu, mixed_only=mix_only, epochs=epochs,
                )
                nor.append(r["noisyor"])
                srv.append(r["survival"])
                vaucs.append(r["val_outcome_auroc"])
                vnlls.append(r["val_nll"])
            for rname, rlist in [("NoisyOR", nor), ("Survival", srv)]:
                key = f"{cname}/{rname}"
                results["exp1"][key] = agg_seeds(rlist)
                results["exp1"][key]["val_outcome_auroc"] = float(np.mean(vaucs))
                results["exp1"][key]["val_nll"] = float(np.mean(vnlls))
            print(
                f"[Exp1] {cname:28s} (valAUC={np.mean(vaucs):.3f}, NLL={np.mean(vnlls):.3f}) "
                f"NOR={results['exp1'][f'{cname}/NoisyOR']['all']['step1']} (early {results['exp1'][f'{cname}/NoisyOR']['early']['step1']}) | "
                f"Surv={results['exp1'][f'{cname}/Survival']['all']['step1']} (early {results['exp1'][f'{cname}/Survival']['early']['step1']})",
                flush=True,
            )

        # ==================== EXP 2: Fixed-Budget Contrast vs Breadth (4,000 traces) ====================
        if not args.smoke:
            for mode in ["n4000_k1", "n1000_k4", "n500_k8", "n1000_k1"]:
                m1_md, m1_fd, m3_nor, m3_srv = [], [], [], []
                m1_aucs, m3_aucs = [], []
                for s in seeds:
                    _, ph, grps = build_subset_indices(ds, mode, seed=100 + s)
                    cal = not mode.endswith("_k1")
                    mu = 0.5 if not mode.endswith("_k1") else 0.0
                    r1 = run_m1(ds, grps, ph, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, calibrated=cal, epochs=epochs)
                    r3 = run_m3(ds, grps, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, lam_sparse=0.05, mu_margin=mu, epochs=epochs)
                    m1_md.append(r1["maxdrop"])
                    m1_fd.append(r1["firstdrop"])
                    m1_aucs.append(r1["val_outcome_auroc"])
                    m3_nor.append(r3["noisyor"])
                    m3_srv.append(r3["survival"])
                    m3_aucs.append(r3["val_outcome_auroc"])
                results["exp2"][f"{mode}/M1-maxdrop"] = agg_seeds(m1_md)
                results["exp2"][f"{mode}/M1-maxdrop"]["val_outcome_auroc"] = float(np.mean(m1_aucs))
                results["exp2"][f"{mode}/M1-firstdrop"] = agg_seeds(m1_fd)
                results["exp2"][f"{mode}/M3-NoisyOR"] = agg_seeds(m3_nor)
                results["exp2"][f"{mode}/M3-NoisyOR"]["val_outcome_auroc"] = float(np.mean(m3_aucs))
                results["exp2"][f"{mode}/M3-Survival"] = agg_seeds(m3_srv)
                results["exp2"][f"{mode}/M3-Survival"]["val_outcome_auroc"] = float(np.mean(m3_aucs))
                print(
                    f"[Exp2] {mode:10s}: M1-max={results['exp2'][f'{mode}/M1-maxdrop']['all']['step1']} "
                    f"M3-NOR={results['exp2'][f'{mode}/M3-NoisyOR']['all']['step1']} "
                    f"M3-Surv={results['exp2'][f'{mode}/M3-Survival']['all']['step1']} (early {results['exp2'][f'{mode}/M3-Survival']['early']['step1']})",
                    flush=True,
                )


        results["elapsed_s"] = round(time.time() - t0, 1)
        out_path = args.out / f"{emb.stem}.json"
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Saved results to {out_path} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
