"""On synthetic traces with a planted first error, does each survival model put its blame on the planted step?

Inputs
    --config   config.resolved.yaml; the synthetic dataset setup with its conditions, and params.models
Outputs
    <out>/runs/<condition>/seed<k>.json    per model: test localisation metrics of both readouts against the planted
                                           step, label-free diagnostics, validation outcome AUROC; data pass rate
    <out>/synthetic_identification.json    per condition and model: mean and standard deviation over seeds

Every seed draws its own dataset. `step_labels` is the same per-step MLP trained on the planted steps: an upper bound.
`always_first` and `always_last` are the position baselines.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from tqdm import tqdm

from src.experiments.c002_single_survival_scorer.synthetic_identification.generate import generate
from src.utils.outcome_core import EmbeddingDataset, build_subset_indices, eval_scores_all_and_early, iter_task_batches, set_seed
from src.utils.prefix_survival import StepHazardMLP, label_free_diagnostics, score_traces, train_prefix_survival
from src.utils.run_config import load

METRICS = ("step1", "step1_pm1", "auroc_1st", "offset")


def train_on_step_labels(ds: EmbeddingDataset, groups: dict, seed: int, epochs: int, patience: int = 7) -> StepHazardMLP:
    """The per-step MLP trained with cross-entropy over the steps of a failed trace, target the planted step."""
    set_seed(seed)
    model = StepHazardMLP(ds.d_in, n_out=1, use_prior=False).to(ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    val_idx = ds.get_eval_subset("val")[0]

    def loss_on(idx):
        x, smask, _ = ds.make_padded_batch(idx)
        z = model(x)[1].masked_fill(~smask, float("-inf"))
        return F.cross_entropy(z, torch.as_tensor(ds.first_error_step[idx], dtype=torch.long, device=ds.device), reduction="sum")

    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for batch_i, _ in iter_task_batches(groups, max_traces_per_batch=64, rng=rng):
            idx = [i for i in batch_i if ds.outcome_y[i] == 0]
            if not idx:
                continue
            opt.zero_grad()
            (loss_on(idx) / len(idx)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = sum(float(loss_on(val_idx[a : a + 128])) for a in range(0, len(val_idx), 128)) / len(val_idx)
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def one_run(setup: dict, condition: str, seed: int, models: dict, epochs: int, out_file: Path) -> None:
    torch.set_num_threads(1)
    buf = io.BytesIO()
    np.savez(buf, **generate(setup, condition, seed))
    buf.seek(0)
    ds = EmbeddingDataset(buf, torch.device("cpu"))
    _, _, groups = build_subset_indices(ds, "n1000_k8", seed=0)
    val_idx, test_all = ds.get_indices("val"), ds.get_indices("test")
    test_idx, fe, lens, err_masks = ds.get_eval_subset("test")
    res = {"train_pass_rate": float(ds.outcome_y[ds.get_indices("train_mc")].mean()), "n_test_failed": int(len(test_idx)), "models": {}}

    for name, spec in models.items():
        model, info = train_prefix_survival(ds, groups, val_idx, pair="none", seed=seed, epochs=epochs, **spec)
        scores = score_traces(model, ds, test_idx)
        res["models"][name] = {
            "val_outcome_auroc": info["val_outcome_auroc"],
            "hazard": eval_scores_all_and_early(scores["hazard"], fe, lens, err_masks),
            "posterior": eval_scores_all_and_early(scores["posterior"], fe, lens, err_masks),
            "label_free": label_free_diagnostics(score_traces(model, ds, test_all), ds.outcome_y[test_all]),
        }
    sup = score_traces(train_on_step_labels(ds, groups, seed, epochs), ds, test_idx)["hazard"]
    res["models"]["step_labels"] = {"hazard": eval_scores_all_and_early(sup, fe, lens, err_masks)}
    for name, sign in (("always_first", -1.0), ("always_last", 1.0)):
        pos = [sign * np.arange(L, dtype=np.float64) for L in lens]
        res["models"][name] = {"hazard": eval_scores_all_and_early(pos, fe, lens, err_masks)}

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    tmp.rename(out_file)


def summarise(files: list[Path]) -> dict:
    runs = [json.loads(p.read_text()) for p in files]
    mean_std = lambda vals: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    out = {"n_seeds": len(runs), "train_pass_rate": mean_std([r["train_pass_rate"] for r in runs]), "models": {}}
    for name in runs[0]["models"]:
        m = {}
        for readout in ("hazard", "posterior"):
            if readout not in runs[0]["models"][name]:
                continue
            for subset, metric in itertools.product(("all", "early"), METRICS):
                m[f"{readout}/{subset}/{metric}"] = mean_std([r["models"][name][readout][subset][metric] for r in runs])
        for key in runs[0]["models"][name].get("label_free", {}):
            m[f"label_free/{key}"] = mean_std([r["models"][name]["label_free"][key] for r in runs])
        out["models"][name] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config.resolved.yaml of this run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    setup, params = cfg["setup"]["dataset"]["content"], cfg["params"]
    seeds, epochs = list(params["seeds"]), int(params["epochs"])
    if args.smoke:
        seeds, epochs = [0], 4
        setup = {**setup, "splits": {"train_mc": {"tasks": 40, "k": 8}, "val": {"tasks": 16, "k": 8}, "test": {"tasks": 16, "k": 8}}}

    jobs = [(c, s, args.out / "runs" / c / f"seed{s}.json") for c in setup["conditions"] for s in seeds]
    todo = [j for j in jobs if not j[2].exists()]
    Parallel(n_jobs=min(int(params["n_jobs"]), 32, max(len(todo), 1)))(
        delayed(one_run)(setup, c, s, params["models"], epochs, f) for c, s, f in tqdm(todo, desc="synthetic_identification")
    )

    summary = {c: summarise([f for cc, _, f in jobs if cc == c]) for c in setup["conditions"]}
    for c, s in summary.items():
        for name, m in s["models"].items():
            key = "posterior" if "posterior/all/step1" in m else "hazard"
            print(
                f"{c:14s} {name:11s} {key:9s} Step@1 {m[f'{key}/all/step1']['mean']:.3f} ± {m[f'{key}/all/step1']['std']:.3f}  "
                f"offset {m[f'{key}/all/offset']['mean']:+.2f}"
                + (f"  hazard Step@1 {m['hazard/all/step1']['mean']:.3f}" if key == "posterior" else ""),
                flush=True,
            )
    (args.out / "synthetic_identification.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"runs: {len(jobs)} -> {args.out / 'synthetic_identification.json'}", flush=True)


if __name__ == "__main__":
    main()
