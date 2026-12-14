"""The factorised survival and progress model, and the two scorers of C001 retrained beside it, scored on validation.

Inputs
    --config   config.resolved.yaml; params.embeddings lists the layer-27 embedding files of both datasets
Outputs
    <out>/runs/<dataset>/<setting>/seed<k>.json   one trained model: validation outcome AUROC, validation step-label
                                                  metrics per readout and, for the factorised model, the validation
                                                  outcome loss and the label-free diagnostics
    <out>/factorised_survival_val.json            per dataset and setting: mean and standard deviation over seeds

Settings
    fact_g<prefix weight>_pair-<none|terminal>   V_t = S_t * R_t with R_T = 1 (src/utils/prefix_survival.py);
                                                 at prefix weight 0 only the terminal survival likelihood is trained
    c001_value_reldrop                           per-step value probe of C001, relative-drop readout
    c001_terminal_survival                       per-step terminal survival of C001, first-error posterior readout

Nothing reads a test split: the C001 trainers are given the labelled failed validation traces as their scoring set.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.utils.outcome_core import EmbeddingDataset, build_subset_indices, eval_scores_all_and_early
from src.utils.prefix_survival import label_free_diagnostics, score_traces, train_prefix_survival
from src.utils.run_config import run_plan
from src.utils.step_mlp_scorers import train_m1_stepmlp, train_m3_variant

READOUTS = ("hazard", "posterior")
METRICS = ("step1", "step1_pm1", "auroc_1st", "offset")
REFERENCES = ("c001_value_reldrop", "c001_terminal_survival")


def setting_name(gamma: float, pair: str) -> str:
    return f"fact_g{gamma:g}_pair-{pair}"


def factorised_run(ds: EmbeddingDataset, groups: dict, gamma: float, pair: str, pair_w: float, seed: int, epochs: int) -> dict:
    val_idx = ds.get_indices("val")
    model, info = train_prefix_survival(
        ds, groups, val_idx, factorised=True, gamma=gamma, use_prior=True, pair=pair, pair_w=pair_w, seed=seed, epochs=epochs
    )
    lab_idx, fe, lens, err_masks = ds.get_eval_subset("val")
    lab_scores = score_traces(model, ds, lab_idx)
    out = dict(info)
    out["val_step_labels"] = {r: eval_scores_all_and_early(lab_scores[r], fe, lens, err_masks) for r in READOUTS}
    out["label_free"] = label_free_diagnostics(score_traces(model, ds, val_idx), ds.outcome_y[val_idx])
    return out


def reference_run(ds: EmbeddingDataset, groups: dict, p_hat: dict, name: str, seed: int, epochs: int) -> dict:
    val_idx = ds.get_indices("val")
    lab_idx, fe, lens, err_masks = ds.get_eval_subset("val")
    if name == "c001_value_reldrop":
        r = train_m1_stepmlp(ds, groups, p_hat, val_idx, lab_idx, fe, lens, err_masks, seed=seed, epochs=epochs)
        readout = "reldrop"
    elif name == "c001_terminal_survival":
        r = train_m3_variant(ds, groups, val_idx, lab_idx, fe, lens, err_masks, "M3-StepMLP", seed=seed, epochs=epochs)
        readout = "survival"
    else:
        raise ValueError(name)
    return {"val_outcome_auroc": r["val_outcome_auroc"], "val_step_labels": {readout: r[readout]}}


def summarise(run_files: list[Path]) -> dict:
    runs = [json.loads(p.read_text()) for p in run_files]
    mean_std = lambda vals: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    out = {"n_seeds": len(runs)}
    for key in ("val_outcome_loss", "val_outcome_auroc"):
        if key in runs[0]:
            out[key] = mean_std([r[key] for r in runs])
    for r_name, subset, m in itertools.product(runs[0]["val_step_labels"], ("all", "early"), METRICS):
        out[f"{r_name}/{subset}/{m}"] = mean_std([r["val_step_labels"][r_name][subset][m] for r in runs])
    for key in runs[0].get("label_free", {}):
        out[f"label_free/{key}"] = mean_std([r["label_free"][key] for r in runs])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config.resolved.yaml of this run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    embs, seeds, epochs, params = run_plan(args.config, args.smoke)
    gammas, pairs = list(params["gammas"]), list(params["pairs"])
    if args.smoke:
        gammas, pairs = [0.0, 0.1], ["none", "terminal"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    settings = [(setting_name(g, p), (g, p)) for g, p in itertools.product(gammas, pairs)] + [(r, None) for r in REFERENCES]
    n_jobs = len(embs) * len(settings) * len(seeds)
    bar = tqdm(total=n_jobs, desc="factorised_survival")
    summary: dict = {}
    for emb in embs:
        ds = EmbeddingDataset(emb, device)
        _, p_hat, groups = build_subset_indices(ds, "n1000_k8", seed=0)
        summary[emb.stem] = {}
        for name, fact in settings:
            files = []
            for seed in seeds:
                f = args.out / "runs" / emb.stem / name / f"seed{seed}.json"
                files.append(f)
                if not f.exists():
                    if fact is None:
                        res = reference_run(ds, groups, p_hat, name, seed, epochs)
                    else:
                        res = factorised_run(ds, groups, fact[0], fact[1], float(params["pair_w"]), seed, epochs)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(res, indent=1) + "\n")
                    tmp.rename(f)
                bar.update(1)
            s = summary[emb.stem][name] = summarise(files)
            step1 = {k[: -len("/step1")]: v["mean"] for k, v in s.items() if k.endswith("/step1")}
            tqdm.write(f"{emb.stem:14s} {name:28s} " + " | ".join(f"{k} {v:.3f}" for k, v in step1.items()))
    bar.close()
    (args.out / "factorised_survival_val.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"runs: {n_jobs} -> {args.out / 'factorised_survival_val.json'}", flush=True)


if __name__ == "__main__":
    main()
