"""Fixed factorised survival and progress model (prompt-anchored, class-balanced, sparse), scored on validation.

Inputs
    --config   config.resolved.yaml; params.embeddings lists the layer-27 embedding files of both datasets
Outputs
    <out>/runs/<dataset>/<setting>/seed<k>.json   one trained model: validation outcome loss, common population
                                                  terminal NLL, validation outcome AUROC, validation step-label
                                                  metrics and label-free diagnostics (for every setting including refs)
    <out>/factorised_v2_val.json                  per dataset and setting: mean and standard deviation over seeds

Fixes over factorised_survival:
    1. anchor_prompt=True includes t = 0 (V_0 = R_0 = sigmoid(z_0)) in the prefix average so R_0 cannot collapse.
    2. balance_outcomes (ablated false vs true) reweights binary training outcomes to 50/50 effective prior.
    3. lam_sparse=0.05 restores the hazard sparsity regulariser of C001's M3-StepMLP.
    4. val_terminal_nll logs a common population-calibrated terminal NLL across all settings.
    5. Both C001 references (value probe and terminal survival) also emit label-free diagnostics and terminal NLL.

Nothing reads a test split.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.utils.outcome_core import EmbeddingDataset, binary_auroc, build_subset_indices, eval_scores_all_and_early, iter_task_batches, set_seed
from src.utils.prefix_survival import label_free_diagnostics, score_traces, train_prefix_survival
from src.utils.run_config import run_plan

SURV_READOUTS = ("hazard", "posterior")
METRICS = ("step1", "step1_pm1", "auroc_1st", "offset")


def train_value_probe(
    ds: EmbeddingDataset,
    task_groups: dict[str, list[int]],
    val_idx: np.ndarray,
    seed: int,
    epochs: int = 35,
    patience: int = 7,
) -> tuple[nn.Module, dict]:
    """C001 per-step value probe (M1-StepMLP) returning the best model and common validation outcome metrics."""
    set_seed(seed)
    model = nn.Sequential(
        nn.Linear(ds.d_in, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, 1),
    ).to(ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    best = {"val_outcome_loss": float("inf"), "val_terminal_nll": float("inf"), "val_outcome_auroc": float("nan"), "epoch": -1}
    best_state, bad = None, 0

    for ep in range(epochs):
        model.train()
        for batch_i, _ in iter_task_batches(task_groups, max_traces_per_batch=64, rng=rng):
            x, smask, _ = ds.make_padded_batch(batch_i)
            logits = model(x).squeeze(-1)
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)
            sbce = F.binary_cross_entropy_with_logits(logits[:, 1:], y[:, None].expand_as(logits[:, 1:]), reduction="none")
            tbce = (sbce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
            v0_bce = F.binary_cross_entropy_with_logits(logits[:, 0], y, reduction="mean")
            loss = tbce.mean() + 0.25 * v0_bce
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        vsum, tsum, yt, yp = 0.0, 0.0, [], []
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                bi = val_idx[a : a + 128]
                x, smask, lens = ds.make_padded_batch(bi)
                logits = model(x).squeeze(-1)
                y = torch.as_tensor(ds.outcome_y[bi], dtype=torch.float32, device=ds.device)
                sbce = F.binary_cross_entropy_with_logits(logits[:, 1:], y[:, None].expand_as(logits[:, 1:]), reduction="none")
                tbce = (sbce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
                vsum += float(tbce.sum().item())
                term_logits = logits[torch.arange(len(bi), device=ds.device), lens]
                tsum += float(F.binary_cross_entropy_with_logits(term_logits, y, reduction="sum").item())
                yt.append(ds.outcome_y[bi])
                yp.append(torch.sigmoid(term_logits).cpu().numpy())
        vloss = vsum / max(len(val_idx), 1)
        if vloss < best["val_outcome_loss"] - 1e-5:
            best = {
                "val_outcome_loss": vloss,
                "val_terminal_nll": tsum / max(len(val_idx), 1),
                "val_outcome_auroc": binary_auroc(np.concatenate(yt), np.concatenate(yp)),
                "epoch": ep,
            }
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best


@torch.no_grad()
def score_value_probe(model: nn.Module, ds: EmbeddingDataset, idx: np.ndarray) -> dict[str, list[np.ndarray]]:
    """Per trace: step values V_1..V_T and relative drops (V_{t-1} - V_t) / max(V_{t-1}, 1e-3)."""
    out: dict[str, list[np.ndarray]] = {"reldrop": [], "value": []}
    model.eval()
    for a in range(0, len(idx), 128):
        bi = idx[a : a + 128]
        x, _, lens = ds.make_padded_batch(bi)
        V = torch.sigmoid(model(x).squeeze(-1)).cpu().numpy()
        for b, L in enumerate(lens.cpu().numpy()):
            v = V[b, : L + 1]
            out["value"].append(v[1:].astype(np.float64))
            out["reldrop"].append(((v[:-1] - v[1:]) / np.maximum(v[:-1], 1e-3)).astype(np.float64))
    return out


def build_settings(params: dict, smoke: bool) -> list[tuple[str, dict]]:
    gammas = [0.0, 0.5] if smoke else list(params["gammas"])
    balances = list(params["balance_outcomes"])
    plain_gammas = [0.5] if smoke else list(params["plain_gammas"])
    lam_sparse = float(params["lam_sparse"])
    settings: list[tuple[str, dict]] = []
    for bal in balances:
        tag = "bal" if bal else "unbal"
        for g in gammas:
            settings.append(
                (
                    f"factv2_g{g:g}_{tag}",
                    {
                        "kind": "survival",
                        "factorised": True,
                        "gamma": float(g),
                        "use_prior": True,
                        "anchor_prompt": True,
                        "balance_outcomes": bool(bal),
                        "lam_sparse": lam_sparse,
                        "pair": "none",
                    },
                )
            )
    for g in plain_gammas:
        settings.append(
            (
                f"plainv2_g{g:g}_bal",
                {
                    "kind": "survival",
                    "factorised": False,
                    "gamma": float(g),
                    "use_prior": True,
                    "anchor_prompt": True,
                    "balance_outcomes": True,
                    "lam_sparse": lam_sparse,
                    "pair": "none",
                },
            )
        )
    settings.append(
        (
            "c001_terminal_survival",
            {
                "kind": "survival",
                "factorised": False,
                "gamma": 0.0,
                "use_prior": False,
                "anchor_prompt": False,
                "balance_outcomes": False,
                "lam_sparse": 0.05,
                "pair": "none",
            },
        )
    )
    settings.append(("c001_value_reldrop", {"kind": "value_probe"}))
    return settings


def one_run(ds: EmbeddingDataset, groups: dict, spec: dict, seed: int, epochs: int) -> dict:
    val_idx = ds.get_indices("val")
    lab_idx, fe, lens, err_masks = ds.get_eval_subset("val")
    if spec["kind"] == "value_probe":
        model, info = train_value_probe(ds, groups, val_idx, seed=seed, epochs=epochs)
        lab_scores = score_value_probe(model, ds, lab_idx)
        val_scores = score_value_probe(model, ds, val_idx)
        out = dict(info)
        out["val_step_labels"] = {"reldrop": eval_scores_all_and_early(lab_scores["reldrop"], fe, lens, err_masks)}
        out["label_free"] = label_free_diagnostics(val_scores, ds.outcome_y[val_idx], readouts=("reldrop",))
        return out
    train_kw = {k: v for k, v in spec.items() if k != "kind"}
    model, info = train_prefix_survival(ds, groups, val_idx, seed=seed, epochs=epochs, **train_kw)
    lab_scores = score_traces(model, ds, lab_idx)
    val_scores = score_traces(model, ds, val_idx)
    out = dict(info)
    out["val_step_labels"] = {r: eval_scores_all_and_early(lab_scores[r], fe, lens, err_masks) for r in SURV_READOUTS}
    out["label_free"] = label_free_diagnostics(val_scores, ds.outcome_y[val_idx], readouts=SURV_READOUTS)
    return out


def summarise(run_files: list[Path]) -> dict:
    runs = [json.loads(p.read_text()) for p in run_files]
    mean_std = lambda vals: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    out = {"n_seeds": len(runs)}
    for key in ("val_outcome_loss", "val_terminal_nll", "val_outcome_auroc"):
        if key in runs[0]:
            out[key] = mean_std([r[key] for r in runs])
    for r_name, subset, m in itertools.product(runs[0]["val_step_labels"], ("all", "early"), METRICS):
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
    settings = build_settings(params, args.smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_jobs = len(embs) * len(settings) * len(seeds)
    bar = tqdm(total=n_jobs, desc="factorised_v2")
    summary: dict = {}
    for emb in embs:
        ds = EmbeddingDataset(emb, device)
        _, _, groups = build_subset_indices(ds, "n1000_k8", seed=0)
        summary[emb.stem] = {}
        for name, spec in settings:
            files = []
            for seed in seeds:
                f = args.out / "runs" / emb.stem / name / f"seed{seed}.json"
                files.append(f)
                if not f.exists():
                    res = one_run(ds, groups, spec, seed, epochs)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(res, indent=1) + "\n")
                    tmp.rename(f)
                bar.update(1)
            s = summary[emb.stem][name] = summarise(files)
            step1 = {k[: -len("/step1")]: v["mean"] for k, v in s.items() if k.endswith("/step1")}
            tqdm.write(
                f"{emb.stem:14s} {name:24s} tNLL {s['val_terminal_nll']['mean']:.3f} | "
                + " | ".join(f"{k} {v:.3f}" for k, v in step1.items())
            )
    bar.close()
    (args.out / "factorised_v2_val.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"runs: {n_jobs} -> {args.out / 'factorised_v2_val.json'}", flush=True)


if __name__ == "__main__":
    main()
