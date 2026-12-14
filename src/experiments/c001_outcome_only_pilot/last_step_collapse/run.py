"""Why the full-trajectory survival model blames the last step on VersaPRM: the same likelihood with less context.

Inputs
    --config   config.resolved.yaml; params.embeddings lists the VersaPRM embedding files (layers 27 and 18)
Outputs
    <out>/diag_m3_sink.json   per embedding file: test metrics of the causal Transformer hazard, the per-step MLP
                              hazard, the difference-only MLP hazard, and a per-step value probe with three readouts
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.outcome_core import (
    EmbeddingDataset,
    agg_seeds,
    binary_auroc,
    build_subset_indices,
    eval_scores_all_and_early,
    iter_task_batches,
    set_seed,
)
from src.utils.run_config import run_plan
from src.utils.step_mlp_scorers import train_m3_variant


def train_m1_linear_probe(
    ds: EmbeddingDataset,
    task_groups: dict[str, list[int]],
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
    seed: int,
    epochs: int = 35,
) -> dict:
    """M1-Linear / StepMLP prefix value probe: V_t = sigmoid(f(h_t)) directly on frozen causal Qwen3-8B state."""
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
    best_val, best_auc, best_state, bad = float("inf"), float("nan"), None, 0

    for _ep in range(epochs):
        model.train()
        for batch_i, _ in iter_task_batches(task_groups, max_traces_per_batch=64, rng=rng):
            x, smask, _ = ds.make_padded_batch(batch_i)
            logits = model(x).squeeze(-1)  # [B, T+1]
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)
            y_exp = y[:, None].expand_as(logits[:, 1:])
            sbce = F.binary_cross_entropy_with_logits(logits[:, 1:], y_exp, reduction="none")
            tbce = (sbce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
            v0_bce = F.binary_cross_entropy_with_logits(logits[:, 0], y, reduction="mean")
            loss = tbce.mean() + 0.25 * v0_bce
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        vsum, vn, yt, yp = 0.0, 0, [], []
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                bi = val_idx[a : a + 128]
                x, smask, lens = ds.make_padded_batch(bi)
                logits = model(x).squeeze(-1)
                y = torch.as_tensor(ds.outcome_y[bi], dtype=torch.float32, device=ds.device)
                y_exp = y[:, None].expand_as(logits[:, 1:])
                sbce = F.binary_cross_entropy_with_logits(logits[:, 1:], y_exp, reduction="none")
                tbce = (sbce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
                vsum += float(tbce.sum().item())
                vn += len(bi)
                p = torch.sigmoid(logits)
                yt.append(ds.outcome_y[bi])
                yp.append(p[torch.arange(len(bi), device=ds.device), lens].cpu().numpy())
        vloss = vsum / max(vn, 1)
        vauc = binary_auroc(np.concatenate(yt), np.concatenate(yp))
        if vloss < best_val - 1e-5:
            best_val, best_auc = vloss, vauc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 7:
                break

    model.load_state_dict(best_state)
    model.eval()
    sc_drop, sc_reldrop, sc_logodds = [], [], []
    with torch.no_grad():
        for a in range(0, len(test_idx), 128):
            bi = test_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(bi)
            Z = model(x).squeeze(-1).cpu().numpy()
            V = 1.0 / (1.0 + np.exp(-Z))
            for b, L in enumerate(lens.cpu().numpy()):
                v = V[b, : L + 1]
                z = Z[b, : L + 1]
                sc_drop.append(v[:-1] - v[1:])
                sc_reldrop.append((v[:-1] - v[1:]) / np.maximum(v[:-1], 1e-3))
                sc_logodds.append(z[:-1] - z[1:])
    return {
        "val_outcome_auroc": best_auc,
        "maxdrop": eval_scores_all_and_early(sc_drop, test_fe, test_lens, test_em),
        "reldrop": eval_scores_all_and_early(sc_reldrop, test_fe, test_lens, test_em),
        "logodds_drop": eval_scores_all_and_early(sc_logodds, test_fe, test_lens, test_em),
    }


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
    out_all = {}

    for emb in embs:
        ds = EmbeddingDataset(emb, device)
        layer_name = emb.name
        val_idx = ds.get_indices("val")
        test_idx, test_fe, test_lens, test_em = ds.get_eval_subset("test")
        _, _, groups_mc = build_subset_indices(ds, "n1000_k8", seed=0)
        res_l = {}
        print(f"\n=== Diagnostic on {layer_name} (N=1000, K=8) ===", flush=True)

        for var in ["M3-Causal", "M3-StepMLP", "M3-StepDiffOnly"]:
            nor, srv, vaucs = [], [], []
            for s in seeds:
                r = train_m3_variant(ds, groups_mc, val_idx, test_idx, test_fe, test_lens, test_em, var, seed=s, epochs=epochs)
                nor.append(r["noisyor"])
                srv.append(r["survival"])
                vaucs.append(r["val_outcome_auroc"])
            res_l[f"{var}/NoisyOR"] = agg_seeds(nor)
            res_l[f"{var}/Survival"] = agg_seeds(srv)
            res_l[f"{var}/NoisyOR"]["val_outcome_auroc"] = float(np.mean(vaucs))
            res_l[f"{var}/Survival"]["val_outcome_auroc"] = float(np.mean(vaucs))
            a1, e1 = res_l[f"{var}/NoisyOR"]["all"], res_l[f"{var}/NoisyOR"]["early"]
            a2, e2 = res_l[f"{var}/Survival"]["all"], res_l[f"{var}/Survival"]["early"]
            print(
                f"{var:16s} (vAUC={np.mean(vaucs):.3f}) | "
                f"NOR: All S@1={a1['step1']} AUC1={a1['auroc_1st']} Off={a1['offset']} / Early S@1={e1['step1']} AUC1={e1['auroc_1st']} | "
                f"Surv: All S@1={a2['step1']} AUC1={a2['auroc_1st']} Off={a2['offset']} / Early S@1={e2['step1']} AUC1={e2['auroc_1st']}",
                flush=True,
            )

        # M1-StepMLP (no cross-step transformer, pure probe on frozen causal state)
        md, rd, lo, vaucs = [], [], [], []
        for s in seeds:
            r = train_m1_linear_probe(ds, groups_mc, val_idx, test_idx, test_fe, test_lens, test_em, seed=s, epochs=epochs)
            md.append(r["maxdrop"])
            rd.append(r["reldrop"])
            lo.append(r["logodds_drop"])
            vaucs.append(r["val_outcome_auroc"])
        for nm, lst in [("maxdrop", md), ("reldrop", rd), ("logodds", lo)]:
            res_l[f"M1-StepMLP/{nm}"] = agg_seeds(lst)
            res_l[f"M1-StepMLP/{nm}"]["val_outcome_auroc"] = float(np.mean(vaucs))
            a, e = res_l[f"M1-StepMLP/{nm}"]["all"], res_l[f"M1-StepMLP/{nm}"]["early"]
            print(
                f"M1-StepMLP/{nm:7s} (vAUC={np.mean(vaucs):.3f}) | "
                f"All S@1={a['step1']} ±1={a['step1_pm1']} AUC1={a['auroc_1st']} Off={a['offset']} / "
                f"Early S@1={e['step1']} AUC1={e['auroc_1st']} Off={e['offset']}",
                flush=True,
            )
        out_all[layer_name] = res_l

    out_path = args.out / "diag_m3_sink.json"
    out_path.write_text(json.dumps(out_all, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
