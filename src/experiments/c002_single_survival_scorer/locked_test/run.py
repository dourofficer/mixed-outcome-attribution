"""One-shot locked test-split evaluation of the representation-based recipe picked by label_free_selection.

Inputs
    --config   config.resolved.yaml; names the layer-27 embedding files, the selection file written by
               label_free_selection, the locked rule/pool, and the 3 models to evaluate on the test splits
Outputs
    <out>/runs/<dataset>/<model>/seed<k>.json   one trained model scored once on the failed test traces
    <out>/locked_test.json                      10-seed test summaries for all 3 models plus the resolved
                                                per_dataset and one_setting picks of the locked label-free rule

Training and early stopping use train_mc and val outcomes only; test splits are read once for final scoring.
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
from src.utils.prefix_survival import score_traces, train_prefix_survival
from src.utils.run_config import run_plan
from src.utils.step_mlp_scorers import train_m1_stepmlp

METRICS = ("step1", "step1_pm1", "mrr", "auroc_1st", "offset")

MODEL_SPECS: dict[str, dict] = {
    "factv2_g0.2_bal": {
        "kind": "survival",
        "primary_readout": "posterior",
        "factorised": True,
        "gamma": 0.2,
        "use_prior": True,
        "anchor_prompt": True,
        "balance_outcomes": True,
        "lam_sparse": 0.05,
        "pair": "none",
    },
    "c001_terminal_survival": {
        "kind": "survival",
        "primary_readout": "posterior",
        "factorised": False,
        "gamma": 0.0,
        "use_prior": False,
        "anchor_prompt": False,
        "balance_outcomes": False,
        "lam_sparse": 0.05,
        "pair": "none",
    },
    "c001_value_reldrop": {
        "kind": "value_probe",
        "primary_readout": "reldrop",
    },
}


def resolve_locked_picks(selection_path: Path, pool: str, rule: str, dataset_names: list[str], allowed_models: set[str]) -> dict:
    """Read the frozen per_dataset and one_setting picks from label_free_selection.json and check they are known."""
    sel = json.loads(selection_path.read_text())
    block = sel["rules"][pool][rule]
    resolved: dict[str, dict[str, dict]] = {"per_dataset": {}, "one_setting": {}}
    for mode in ("per_dataset", "one_setting"):
        for ds in dataset_names:
            if ds not in block[mode]:
                raise KeyError(f"{selection_path}: dataset {ds!r} missing from rules[{pool!r}][{rule!r}][{mode!r}]")
            pick = block[mode][ds]
            setting = pick["setting"]
            if setting not in allowed_models:
                raise ValueError(f"locked pick {setting!r} ({mode}/{ds}) is not in allowed models {sorted(allowed_models)}")
            resolved[mode][ds] = {"setting": setting, "readout": pick["readout"]}
    return resolved


def one_test_run(ds: EmbeddingDataset, groups: dict, p_hat: dict, model_name: str, seed: int, epochs: int) -> dict:
    """Train on train_mc + val outcomes only, then score once on the test split."""
    spec = MODEL_SPECS[model_name]
    val_idx = ds.get_indices("val")
    test_idx, fe, lens, err_masks = ds.get_eval_subset("test")
    if spec["kind"] == "value_probe":
        r = train_m1_stepmlp(ds, groups, p_hat, val_idx, test_idx, fe, lens, err_masks, seed=seed, epochs=epochs)
        return {
            "val_outcome_auroc": float(r["val_outcome_auroc"]),
            "test_step_labels": {"reldrop": r["reldrop"]},
        }
    train_kw = {k: v for k, v in spec.items() if k not in ("kind", "primary_readout")}
    model, info = train_prefix_survival(ds, groups, val_idx, seed=seed, epochs=epochs, **train_kw)
    scores = score_traces(model, ds, test_idx)
    return {
        "val_outcome_loss": float(info["val_outcome_loss"]),
        "val_terminal_nll": float(info["val_terminal_nll"]),
        "val_outcome_auroc": float(info["val_outcome_auroc"]),
        "epoch": int(info["epoch"]),
        "test_step_labels": {r: eval_scores_all_and_early(scores[r], fe, lens, err_masks) for r in ("hazard", "posterior")},
    }


def summarise(run_files: list[Path]) -> dict:
    runs = [json.loads(p.read_text()) for p in run_files]
    mean_std = lambda vals: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    out: dict = {"n_seeds": len(runs)}
    for key in ("val_outcome_loss", "val_terminal_nll", "val_outcome_auroc"):
        if key in runs[0]:
            out[key] = mean_std([r[key] for r in runs])
    for r_name, subset, m in itertools.product(runs[0]["test_step_labels"], ("all", "early"), METRICS):
        out[f"{r_name}/{subset}/{m}"] = mean_std([r["test_step_labels"][r_name][subset][m] for r in runs])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config.resolved.yaml of this run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    embs, seeds, epochs, params = run_plan(args.config, args.smoke)
    model_names = list(params["models"])
    sel_path = Path(params["smoke_selection_file"] if args.smoke else params["selection_file"])
    pool, rule = str(params["selection_pool"]), str(params["selection_rule"])
    picks = resolve_locked_picks(sel_path, pool, rule, [e.stem for e in embs], set(model_names))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_jobs = len(embs) * len(model_names) * len(seeds)
    bar = tqdm(total=n_jobs, desc="locked_test")
    models_out: dict = {}
    for emb in embs:
        ds = EmbeddingDataset(emb, device)
        _, p_hat, groups = build_subset_indices(ds, "n1000_k8", seed=0)
        models_out[emb.stem] = {}
        for name in model_names:
            files = []
            for seed in seeds:
                f = args.out / "runs" / emb.stem / name / f"seed{seed}.json"
                files.append(f)
                if not f.exists():
                    res = one_test_run(ds, groups, p_hat, name, seed, epochs)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(res, indent=1) + "\n")
                    tmp.rename(f)
                bar.update(1)
            s = models_out[emb.stem][name] = summarise(files)
            pr = MODEL_SPECS[name]["primary_readout"]
            tqdm.write(
                f"{emb.stem:14s} {name:24s} ({pr:9s}) "
                f"all {s[f'{pr}/all/step1']['mean']:.3f}±{s[f'{pr}/all/step1']['std']:.3f} "
                f"early {s[f'{pr}/early/step1']['mean']:.3f}±{s[f'{pr}/early/step1']['std']:.3f} "
                f"AUROC {s[f'{pr}/all/auroc_1st']['mean']:.3f} offset {s[f'{pr}/all/offset']['mean']:+.2f}"
            )
    bar.close()

    locked_summary: dict = {"per_dataset": {}, "one_setting": {}}
    for mode in ("per_dataset", "one_setting"):
        for ds_name, pick in picks[mode].items():
            s = models_out[ds_name][pick["setting"]]
            r = pick["readout"]
            locked_summary[mode][ds_name] = {
                "setting": pick["setting"],
                "readout": r,
                **{f"{subset}/{m}": s[f"{r}/{subset}/{m}"] for subset, m in itertools.product(("all", "early"), METRICS)},
            }

    payload = {
        "selection": {"file": str(sel_path), "pool": pool, "rule": rule},
        "locked_picks": locked_summary,
        "models": models_out,
    }
    (args.out / "locked_test.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"runs: {n_jobs} -> {args.out / 'locked_test.json'}", flush=True)


if __name__ == "__main__":
    main()
