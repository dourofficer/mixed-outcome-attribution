"""Prefix-supervised survival with small prefix weights and two forms of the pair loss, scored on validation.

Inputs
    --config   config.resolved.yaml; params.embeddings lists the layer-27 embedding files of both datasets
Outputs
    <out>/runs/<dataset>/<setting>/seed<k>.json   one trained model: validation outcome loss and AUROC, validation
                                                  step-label metrics of both readouts, label-free diagnostics
    <out>/ps_fixes_val.json                       per dataset and setting: mean and standard deviation over seeds

The model is the per-step MLP with a prompt prior of C001 (plain, not factorised). Nothing reads a test split.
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

READOUTS = ("hazard", "posterior")
METRICS = ("step1", "step1_pm1", "auroc_1st", "offset")


def setting_name(gamma: float, pair: str) -> str:
    return f"g{gamma:g}_pair-{pair}"


def one_run(ds: EmbeddingDataset, groups: dict, gamma: float, pair: str, pair_w: float, seed: int, epochs: int) -> dict:
    val_idx = ds.get_indices("val")
    model, info = train_prefix_survival(
        ds, groups, val_idx, factorised=False, gamma=gamma, use_prior=True, pair=pair, pair_w=pair_w, seed=seed, epochs=epochs
    )
    lab_idx, fe, lens, err_masks = ds.get_eval_subset("val")
    lab_scores = score_traces(model, ds, lab_idx)
    out = dict(info)
    out["val_step_labels"] = {r: eval_scores_all_and_early(lab_scores[r], fe, lens, err_masks) for r in READOUTS}
    out["label_free"] = label_free_diagnostics(score_traces(model, ds, val_idx), ds.outcome_y[val_idx])
    return out


def summarise(run_files: list[Path]) -> dict:
    runs = [json.loads(p.read_text()) for p in run_files]
    mean_std = lambda vals: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    out = {"n_seeds": len(runs)}
    for key in ("val_outcome_loss", "val_outcome_auroc"):
        out[key] = mean_std([r[key] for r in runs])
    for r_name, subset, m in itertools.product(READOUTS, ("all", "early"), METRICS):
        out[f"{r_name}/{subset}/{m}"] = mean_std([r["val_step_labels"][r_name][subset][m] for r in runs])
    for key in runs[0]["label_free"]:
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

    jobs = list(itertools.product(embs, gammas, pairs, seeds))
    bar = tqdm(total=len(jobs), desc="ps_fixes")
    summary: dict = {}
    for emb in embs:
        ds = EmbeddingDataset(emb, device)
        _, _, groups = build_subset_indices(ds, "n1000_k8", seed=0)
        summary[emb.stem] = {}
        for gamma, pair in itertools.product(gammas, pairs):
            name = setting_name(gamma, pair)
            files = []
            for seed in seeds:
                f = args.out / "runs" / emb.stem / name / f"seed{seed}.json"
                files.append(f)
                if not f.exists():
                    res = one_run(ds, groups, gamma, pair, float(params["pair_w"]), seed, epochs)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(res, indent=1) + "\n")
                    tmp.rename(f)
                bar.update(1)
            summary[emb.stem][name] = summarise(files)
            s = summary[emb.stem][name]
            tqdm.write(
                f"{emb.stem:14s} {name:24s} posterior all {s['posterior/all/step1']['mean']:.3f} "
                f"early {s['posterior/early/step1']['mean']:.3f} | hazard all {s['hazard/all/step1']['mean']:.3f} "
                f"early {s['hazard/early/step1']['mean']:.3f}"
            )
    bar.close()
    (args.out / "ps_fixes_val.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"runs: {len(jobs)} -> {args.out / 'ps_fixes_val.json'}", flush=True)


if __name__ == "__main__":
    main()
