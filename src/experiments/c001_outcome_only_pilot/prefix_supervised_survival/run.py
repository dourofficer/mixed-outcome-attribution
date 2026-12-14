"""Survival hazards supervised at every prefix, with and without a prompt-level prior, on both datasets.

Inputs
    --config   config.resolved.yaml; params.embeddings lists the VersaPRM and PRM800K layer-27 embedding files
Outputs
    <out>/ps_survival_both.json   per embedding file: test metrics of each (architecture, prefix weight, prior,
                                  pair loss) setting under the hazard and the survival readout

The loss is (1 - gamma) * terminal survival NLL + gamma * mean prefix survival NLL, with
S_t = p_0 * prod_{u<=t} (1 - e_u); gamma = 0 is the terminal-only survival model.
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
    StepTransformer,
    agg_seeds,
    binary_auroc,
    build_subset_indices,
    eval_scores_all_and_early,
    iter_task_batches,
    log1mexp,
    set_seed,
)
from src.utils.run_config import run_plan
from src.utils.step_mlp_scorers import StepLocalHazard


class CausalStepMLPWithPrior(nn.Module):
    """Per-step hazard MLP on [h_t, h_t - h_{t-1}] + optional prompt prior head on h_0."""

    def __init__(self, d_in: int, d_hid: int = 256, dropout: float = 0.2, use_prior: bool = True):
        super().__init__()
        self.use_prior = use_prior
        self.step_net = nn.Sequential(
            nn.Linear(2 * d_in, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, 1),
        )
        nn.init.constant_(self.step_net[-1].bias, -2.2)
        if use_prior:
            self.prior_net = nn.Sequential(
                nn.Linear(d_in, d_hid),
                nn.LayerNorm(d_hid),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_hid, 1),
            )

    def forward(self, x: torch.Tensor, step_mask: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        diff = x[:, 1:, :] - x[:, :-1, :]
        feat = torch.cat([x[:, 1:, :], diff], dim=-1)
        z_steps = self.step_net(feat).squeeze(-1)  # [B, T]
        z0 = self.prior_net(x[:, 0, :]).squeeze(-1) if self.use_prior else None
        return z0, z_steps


def prefix_survival_loss(
    z0: torch.Tensor | None,
    z_steps: torch.Tensor,
    step_mask: torch.Tensor,
    y: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (1 - gamma) * NLL_T + gamma * mean_{t=1..T} NLL_t, and terminal P(y=1|tau).

    S_t = p_0 * prod_{u=1..t} (1 - e_u), where -log(p_0) = softplus(-z0) and -log(1 - e_u) = softplus(z_u).
    """
    alpha = F.softplus(z_steps) * step_mask.float()  # [B, T]
    A_t = torch.cumsum(alpha, dim=1)                 # [B, T]
    if z0 is not None:
        a0 = F.softplus(-z0)                         # -log(sigmoid(z0)) >= 0
        A_t = A_t + a0[:, None]
    A_t = A_t.clamp(min=1e-7)

    y_exp = y[:, None].expand_as(A_t)
    log_s_t = -A_t
    log_f_t = log1mexp(A_t)
    nll_t = -(y_exp * log_s_t + (1.0 - y_exp) * log_f_t)  # [B, T]

    # Mean prefix NLL over valid steps
    pref_nll = (nll_t * step_mask.float()).sum(dim=1) / step_mask.float().sum(dim=1).clamp(min=1)

    # Terminal NLL at t = T
    lens = step_mask.long().sum(dim=1).clamp(min=1)
    idx_last = lens - 1
    b_idx = torch.arange(z_steps.shape[0], device=z_steps.device)
    term_nll = nll_t[b_idx, idx_last]
    p1_term = torch.exp(log_s_t[b_idx, idx_last])

    loss = (1.0 - gamma) * term_nll + gamma * pref_nll
    return loss, p1_term


def run_ps_survival(
    ds: EmbeddingDataset,
    task_groups: dict[str, list[int]],
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
    arch: str,
    gamma: float,
    use_prior: bool,
    seed: int,
    lam_sparse: float = 0.0,
    pair_w: float = 0.0,
    epochs: int = 35,
) -> dict:
    set_seed(seed)
    if arch == "StepMLP":
        model = CausalStepMLPWithPrior(ds.d_in, d_hid=256, dropout=0.2, use_prior=use_prior).to(ds.device)
    elif arch == "Causal":
        model = StepTransformer(ds.d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=True, out_dim=1).to(ds.device)
        nn.init.constant_(model.head.bias, -2.2)
    elif arch == "Bidir":
        model = StepTransformer(ds.d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=False, out_dim=1).to(ds.device)
        nn.init.constant_(model.head.bias, -2.2)
    else:
        raise ValueError(arch)

    def fwd(x, smask):
        if arch == "StepMLP":
            return model(x, smask)
        out = model(x, smask)[:, :, 0]  # [B, T+1]
        z0 = out[:, 0] if use_prior else None
        return z0, out[:, 1:]

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    best_val, best_auc, best_state, bad = float("inf"), float("nan"), None, 0

    for _ep in range(epochs):
        model.train()
        for batch_i, slices in iter_task_batches(task_groups, max_traces_per_batch=64, rng=rng):
            x, smask, _ = ds.make_padded_batch(batch_i)
            z0, z_steps = fwd(x, smask)
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)

            loss_vec, _ = prefix_survival_loss(z0, z_steps, smask, y, gamma=gamma)
            loss = loss_vec.mean()

            if lam_sparse > 0.0:
                e = torch.sigmoid(z_steps)
                mean_e = (e * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
                loss = loss + lam_sparse * mean_e.mean()

            if pair_w > 0.0:
                # Within-task pairwise contrast on mean cumulative log-survival (-mean_t A_t): higher for pass
                alpha = F.softplus(z_steps) * smask.float()
                A_t = torch.cumsum(alpha, dim=1)
                mean_log_s = -(A_t * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
                pl = []
                for a, b in slices:
                    if b - a < 2:
                        continue
                    gy = y[a:b]
                    gs = mean_log_s[a:b]
                    sp = gs[gy == 1.0]
                    sn = gs[gy == 0.0]
                    if len(sp) > 0 and len(sn) > 0:
                        pl.append(F.softplus(-(sp[:, None] - sn[None, :])).mean())
                if pl:
                    loss = loss + pair_w * torch.stack(pl).mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Strictly zero-step-label outcome validation
        model.eval()
        vsum, vn, yt, yp = 0.0, 0, [], []
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                bi = val_idx[a : a + 128]
                x, smask, _ = ds.make_padded_batch(bi)
                z0, z_steps = fwd(x, smask)
                y = torch.as_tensor(ds.outcome_y[bi], dtype=torch.float32, device=ds.device)
                lv, p1 = prefix_survival_loss(z0, z_steps, smask, y, gamma=gamma)
                vsum += float(lv.sum().item())
                vn += len(bi)
                yt.append(ds.outcome_y[bi])
                yp.append(p1.cpu().numpy())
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
    sc_haz, sc_surv = [], []
    with torch.no_grad():
        for a in range(0, len(test_idx), 128):
            bi = test_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(bi)
            _, z_steps = fwd(x, smask)
            e = torch.sigmoid(z_steps).cpu().numpy()
            log_e = F.logsigmoid(z_steps).cpu().numpy()
            alpha = F.softplus(z_steps).cpu().numpy()
            for b, L in enumerate(lens.cpu().numpy()):
                sc_haz.append(e[b, :L])
                cum = np.zeros(L, dtype=np.float64)
                if L > 1:
                    cum[1:] = np.cumsum(alpha[b, : L - 1])
                sc_surv.append(log_e[b, :L] - cum)

    return {
        "val_outcome_auroc": best_auc,
        "hazard": eval_scores_all_and_early(sc_haz, test_fe, test_lens, test_em),
        "survival": eval_scores_all_and_early(sc_surv, test_fe, test_lens, test_em),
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

    configs = [
        # (name, arch, gamma, use_prior, pair_w)
        ("PS-Bidir(g=1.0,noPrior)", "Bidir", 1.0, False, 0.0),
        ("PS-Bidir(g=0.5,noPrior)", "Bidir", 0.5, False, 0.0),
        ("PS-Causal(g=1.0,noPrior)", "Causal", 1.0, False, 0.0),
        ("PS-Causal(g=0.5,noPrior)", "Causal", 0.5, False, 0.0),
        ("PS-Causal(g=0.5,prior)", "Causal", 0.5, True, 0.0),
        ("PS-StepMLP(g=1.0,noPrior)", "StepMLP", 1.0, False, 0.0),
        ("PS-StepMLP(g=0.5,noPrior)", "StepMLP", 0.5, False, 0.0),
        ("PS-StepMLP(g=0.5,prior)", "StepMLP", 0.5, True, 0.0),
        ("PS-StepMLP(g=1.0,prior)", "StepMLP", 1.0, True, 0.0),
        ("PS-StepMLP(g=0.5,prior+pair)", "StepMLP", 0.5, True, 0.5),
    ]

    all_out = {}
    for emb in embs:
        ds = EmbeddingDataset(emb, device)
        ds_name = emb.name
        val_idx = ds.get_indices("val")
        test_idx, test_fe, test_lens, test_em = ds.get_eval_subset("test")
        _, _, groups = build_subset_indices(ds, "n1000_k8", seed=0)

        print(f"\n==================== {ds_name} ====================", flush=True)
        ds_res = {}
        for cname, arch, gamma, use_prior, pw in configs:
            hz_runs, sv_runs, vaucs = [], [], []
            for s in seeds:
                r = run_ps_survival(
                    ds, groups, val_idx, test_idx, test_fe, test_lens, test_em,
                    arch=arch, gamma=gamma, use_prior=use_prior, seed=s, pair_w=pw, epochs=epochs,
                )
                hz_runs.append(r["hazard"])
                sv_runs.append(r["survival"])
                vaucs.append(r["val_outcome_auroc"])
            ds_res[f"{cname}/Hazard"] = agg_seeds(hz_runs)
            ds_res[f"{cname}/Survival"] = agg_seeds(sv_runs)
            ds_res[f"{cname}/Hazard"]["val_outcome_auroc"] = float(np.mean(vaucs))
            ds_res[f"{cname}/Survival"]["val_outcome_auroc"] = float(np.mean(vaucs))

            ah, eh = ds_res[f"{cname}/Hazard"]["all"], ds_res[f"{cname}/Hazard"]["early"]
            as_, es_ = ds_res[f"{cname}/Survival"]["all"], ds_res[f"{cname}/Survival"]["early"]
            print(
                f"{cname:29s} (vAUC={np.mean(vaucs):.3f}) | "
                f"Haz: All={ah['step1']} Early={eh['step1']} AUC={ah['auroc_1st']} Off={ah['offset']} | "
                f"Surv: All={as_['step1']} Early={es_['step1']} AUC={as_['auroc_1st']} Off={as_['offset']}",
                flush=True,
            )
        all_out[ds_name] = ds_res

    out_path = args.out / "ps_survival_both.json"
    out_path.write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
