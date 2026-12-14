"""Per-step scorers without cross-step attention, shared by several experiments.

Inputs
    an EmbeddingDataset and the task groups of a training regime (src/utils/outcome_core.py)

Outputs
    StepLocalHazard      per-step MLP hazard on [h_t, h_t - h_{t-1}] or on the difference alone
    train_m3_variant     survival / Noisy-OR training of a causal Transformer or a per-step MLP hazard
    train_m1_stepmlp     prefix value probe on each causal state h_t, read out as value drops
"""

from __future__ import annotations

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
    survival_outcome_nll,
)


class StepLocalHazard(nn.Module):
    """Per-step MLP hazard with NO cross-step attention (prevents bidirectional sink to step T)."""

    def __init__(self, d_in: int, diff_only: bool = False, d_hid: int = 256, dropout: float = 0.2):
        super().__init__()
        self.diff_only = diff_only
        in_dim = d_in if diff_only else 2 * d_in
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, 1),
        )
        nn.init.constant_(self.net[-1].bias, -2.2)

    def forward(self, x: torch.Tensor, step_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T+1, d] where x[:, 0] = prompt, x[:, 1:] = steps
        diff = x[:, 1:, :] - x[:, :-1, :]
        feat = diff if self.diff_only else torch.cat([x[:, 1:, :], diff], dim=-1)
        return self.net(feat).squeeze(-1)  # [B, T]


def train_m3_variant(
    ds: EmbeddingDataset,
    task_groups: dict[str, list[int]],
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
    variant: str,
    seed: int,
    lam_sparse: float = 0.05,
    epochs: int = 35,
) -> dict:
    set_seed(seed)
    if variant == "M3-Causal":
        model = StepTransformer(ds.d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=True, out_dim=1).to(ds.device)
        nn.init.constant_(model.head.bias, -2.2)
    elif variant == "M3-StepMLP":
        model = StepLocalHazard(ds.d_in, diff_only=False).to(ds.device)
    elif variant == "M3-StepDiffOnly":
        model = StepLocalHazard(ds.d_in, diff_only=True).to(ds.device)
    else:
        raise ValueError(variant)

    def get_z(x, smask):
        if variant == "M3-Causal":
            return model(x, smask)[:, 1:, 0]
        return model(x, smask)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    best_val, best_auc, best_state, bad = float("inf"), float("nan"), None, 0

    for _ep in range(epochs):
        model.train()
        for batch_i, _ in iter_task_batches(task_groups, max_traces_per_batch=64, rng=rng):
            x, smask, _ = ds.make_padded_batch(batch_i)
            z = get_z(x, smask)
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)
            nll, _ = survival_outcome_nll(z, smask, y)
            e = torch.sigmoid(z)
            mean_e = (e * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
            loss = nll.mean() + lam_sparse * mean_e.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vsum, vn, yt, yp = 0.0, 0, [], []
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                bi = val_idx[a : a + 128]
                x, smask, _ = ds.make_padded_batch(bi)
                z = get_z(x, smask)
                y = torch.as_tensor(ds.outcome_y[bi], dtype=torch.float32, device=ds.device)
                nll, p1 = survival_outcome_nll(z, smask, y)
                vsum += float(nll.sum().item())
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
    sc_nor, sc_srv = [], []
    with torch.no_grad():
        for a in range(0, len(test_idx), 128):
            bi = test_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(bi)
            z = get_z(x, smask)
            e = torch.sigmoid(z).cpu().numpy()
            log_e = F.logsigmoid(z).cpu().numpy()
            neg_log_1me = F.softplus(z).cpu().numpy()
            for b, L in enumerate(lens.cpu().numpy()):
                sc_nor.append(e[b, :L])
                cum = np.zeros(L, dtype=np.float64)
                if L > 1:
                    cum[1:] = np.cumsum(neg_log_1me[b, : L - 1])
                sc_srv.append(log_e[b, :L] - cum)
    return {
        "val_outcome_auroc": best_auc,
        "noisyor": eval_scores_all_and_early(sc_nor, test_fe, test_lens, test_em),
        "survival": eval_scores_all_and_early(sc_srv, test_fe, test_lens, test_em),
    }


def train_m1_stepmlp(
    ds: EmbeddingDataset,
    task_groups: dict[str, list[int]],
    p_hat: dict[int, float],
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
    seed: int,
    calibrated: bool = False,
    pair_w: float = 0.0,
    epochs: int = 35,
) -> dict:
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
        for batch_i, slices in iter_task_batches(task_groups, max_traces_per_batch=64, rng=rng):
            x, smask, lens = ds.make_padded_batch(batch_i)
            logits = model(x).squeeze(-1)  # [B, T+1]
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)
            ph = torch.as_tensor([p_hat[i] for i in batch_i], dtype=torch.float32, device=ds.device)
            y_exp = y[:, None].expand_as(logits[:, 1:])
            sbce = F.binary_cross_entropy_with_logits(logits[:, 1:], y_exp, reduction="none")
            tbce = (sbce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)

            if calibrated:
                var_w = 4.0 * ph * (1.0 - ph)
                v0_bce = F.binary_cross_entropy_with_logits(logits[:, 0], ph, reduction="mean")
                if (var_w > 0).any():
                    loss = (tbce * var_w).sum() / var_w.sum().clamp(min=1e-6) + 0.5 * v0_bce
                else:
                    loss = tbce.mean() + 0.5 * v0_bce
            else:
                v0_bce = F.binary_cross_entropy_with_logits(logits[:, 0], y, reduction="mean")
                loss = tbce.mean() + 0.25 * v0_bce

            if pair_w > 0.0:
                # Within-task pairwise preference on mean prefix logit: mean_t z_t(tau+) > mean_t z_t(tau-)
                mean_z = (logits[:, 1:] * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
                pl = []
                for a, b in slices:
                    if b - a < 2:
                        continue
                    gy = y[a:b]
                    gz = mean_z[a:b]
                    zp = gz[gy == 1.0]
                    zn = gz[gy == 0.0]
                    if len(zp) > 0 and len(zn) > 0:
                        pl.append(F.softplus(-(zp[:, None] - zn[None, :])).mean())
                if pl:
                    loss = loss + pair_w * torch.stack(pl).mean()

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
        "logodds": eval_scores_all_and_early(sc_logodds, test_fe, test_lens, test_em),
    }
