"""Shared core of outcome-only step attribution on cached step embeddings.

Inputs
    an embedding file written by the step_embeddings experiment: per trace a prompt embedding and one
    embedding per step, with the split, task id, pass/fail outcome and (for evaluation only) the first error step

Outputs
    compute_metrics / eval_scores_all_and_early   Step@1, Step@1 within one step, MRR, per-trace AUROC and the
                                                  signed offset, on all failed traces and on those with t* < T
    EmbeddingDataset, build_subset_indices        the cache on a device, and the (tasks, rollouts) training regimes
    StepTransformer, survival_outcome_nll         the Transformer scorer and the Noisy-OR / survival likelihood
    run_*                                         one training run of a baseline or method, returning test metrics

Training and early stopping of the outcome-only methods use trajectory outcomes only. Only the position prior and
the step-label upper bound read step labels of the training split.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== Metrics ====================

def compute_metrics(
    scores_list: list[np.ndarray],
    first_err: np.ndarray,
    lengths: np.ndarray,
    err_masks: list[np.ndarray],
) -> dict[str, float]:
    step1, step1_pm1, mrrs, auroc_first, auroc_all, offsets = [], [], [], [], [], []
    for s, fe, T, em in zip(scores_list, first_err, lengths, err_masks):
        s = np.asarray(s, dtype=np.float64)
        pred = int(np.argmax(s))
        step1.append(float(pred == fe))
        step1_pm1.append(float(abs(pred - fe) <= 1))
        offsets.append(float(pred - fe))
        # Tie-aware 1-indexed rank (descending)
        higher = int(np.sum(s > s[fe]))
        equal = int(np.sum(s == s[fe]))
        rank = higher + 0.5 * (equal + 1)
        mrrs.append(1.0 / rank)
        if T > 1:
            # Exact AUROC for single positive fe against T-1 negatives
            auroc_first.append((T - rank) / (T - 1))
        # All-error AUROC (only when both pos and neg steps exist)
        pos = em == 1
        neg = em == 0
        if pos.any() and neg.any():
            ps = s[pos][:, None]
            ns = s[neg][None, :]
            auc = float(np.mean((ps > ns) + 0.5 * (ps == ns)))
            auroc_all.append(auc)
    return {
        "n": len(scores_list),
        "step1": float(np.mean(step1)) if step1 else float("nan"),
        "step1_pm1": float(np.mean(step1_pm1)) if step1_pm1 else float("nan"),
        "mrr": float(np.mean(mrrs)) if mrrs else float("nan"),
        "auroc_1st": float(np.mean(auroc_first)) if auroc_first else float("nan"),
        "auroc_all": float(np.mean(auroc_all)) if auroc_all else float("nan"),
        "offset": float(np.mean(offsets)) if offsets else float("nan"),
    }


def eval_scores_all_and_early(
    scores_list: list[np.ndarray],
    first_err: np.ndarray,
    lengths: np.ndarray,
    err_masks: list[np.ndarray],
) -> dict[str, dict[str, float]]:
    m_all = compute_metrics(scores_list, first_err, lengths, err_masks)
    early_idx = [i for i, (fe, T) in enumerate(zip(first_err, lengths)) if fe < T - 1]
    m_early = compute_metrics(
        [scores_list[i] for i in early_idx],
        first_err[early_idx],
        lengths[early_idx],
        [err_masks[i] for i in early_idx],
    )
    return {"all": m_all, "early": m_early}


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # O(N log N) via rank
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # handle ties
    vals, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        rank_sum = np.bincount(inv, weights=ranks)
        avg_rank = rank_sum / counts
        ranks = avg_rank[inv]
    n_pos = len(pos)
    n_neg = len(neg)
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# ==================== Data Container ====================

class EmbeddingDataset:
    def __init__(self, npz_path: Path, device: torch.device):
        z = np.load(npz_path, allow_pickle=False)
        self.device = device
        self.layer = int(z["layer"])
        self.ids = z["ids"]
        self.task_id = z["task_id"]
        self.split = z["split"]
        self.rollout_idx = z["rollout_idx"]
        self.lengths = z["lengths"]
        self.offsets = z["offsets"]
        self.outcome_y = z["outcome_y"]
        self.first_error_step = z["first_error_step"]
        self.step_is_error = z["step_is_error"]
        self.step_char_lens = z["step_char_lens"]

        # Standardize using train_mc only (no leakage from val/test)
        p_raw = z["prompt_emb"].astype(np.float32)
        s_raw = z["step_emb"].astype(np.float32)
        train_mask = self.split == "train_mc"
        step_train_idx = np.concatenate(
            [np.arange(self.offsets[i], self.offsets[i + 1]) for i in np.where(train_mask)[0]]
        )
        mean = s_raw[step_train_idx].mean(axis=0, keepdims=True)
        std = np.maximum(s_raw[step_train_idx].std(axis=0, keepdims=True), 1e-3)
        p_norm = (p_raw - mean) / std
        s_norm = (s_raw - mean) / std

        self.d_in = p_norm.shape[1]
        self.prompt_emb = torch.from_numpy(p_norm).to(device=device, dtype=torch.float16)
        self.step_emb = torch.from_numpy(s_norm).to(device=device, dtype=torch.float16)
        self.n_traces = len(self.lengths)

    def get_indices(self, split_name: str) -> np.ndarray:
        return np.where(self.split == split_name)[0]

    def get_eval_subset(self, split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        idx = np.where((self.split == split_name) & (self.outcome_y == 0) & (self.first_error_step >= 0))[0]
        fe = self.first_error_step[idx]
        lens = self.lengths[idx]
        err_masks = [self.step_is_error[self.offsets[i] : self.offsets[i + 1]] for i in idx]
        return idx, fe, lens, err_masks

    def make_padded_batch(self, indices: list[int] | np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return x [B, max_T+1, d] float32, step_mask [B, max_T] bool, lengths [B] int64."""
        B = len(indices)
        lens = self.lengths[indices]
        max_T = int(lens.max())
        x = torch.zeros((B, max_T + 1, self.d_in), dtype=torch.float32, device=self.device)
        step_mask = torch.zeros((B, max_T), dtype=torch.bool, device=self.device)
        idx_t = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        x[:, 0, :] = self.prompt_emb[idx_t].float()
        for b, i in enumerate(indices):
            off0 = int(self.offsets[i])
            L = int(self.lengths[i])
            x[b, 1 : 1 + L, :] = self.step_emb[off0 : off0 + L].float()
            step_mask[b, :L] = True
        return x, step_mask, torch.as_tensor(lens, dtype=torch.long, device=self.device)


def build_subset_indices(
    ds: EmbeddingDataset,
    mode: str,
    seed: int = 0,
) -> tuple[np.ndarray, dict[int, float], dict[str, list[int]]]:
    """Return (train_indices, per_trace_p_hat, task_to_indices) for a given budget/K regime."""
    rng = np.random.default_rng(seed)
    mc_idx = ds.get_indices("train_mc")
    mc_by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i in mc_idx:
        mc_by_task[str(ds.task_id[i])].append(int(i))
    mc_tasks = sorted(mc_by_task.keys())

    if mode == "n1000_k8":
        chosen = list(mc_idx)
    elif mode == "n500_k8":
        tids = list(rng.choice(mc_tasks, size=min(500, len(mc_tasks)), replace=False))
        chosen = [i for t in tids for i in mc_by_task[t]]
    elif mode == "n1000_k4":
        chosen = []
        for t in mc_tasks:
            pool = list(mc_by_task[t])
            rng.shuffle(pool)
            chosen.extend(pool[:4])
    elif mode == "n4000_k1":
        chosen = []
        for t in mc_tasks:
            pool = list(mc_by_task[t])
            chosen.append(int(rng.choice(pool)))
        extra_idx = ds.get_indices("train_k1_extra")
        chosen.extend([int(i) for i in extra_idx])
    elif mode == "n1000_k1":
        chosen = [int(rng.choice(mc_by_task[t])) for t in mc_tasks]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    chosen_arr = np.array(sorted(chosen), dtype=np.int64)
    task_groups: dict[str, list[int]] = collections.defaultdict(list)
    for i in chosen_arr:
        task_groups[str(ds.task_id[i])].append(int(i))

    p_hat: dict[int, float] = {}
    for t, idxs in task_groups.items():
        rate = float(np.mean(ds.outcome_y[idxs]))
        for i in idxs:
            p_hat[i] = rate
    return chosen_arr, p_hat, task_groups


# ==================== Shared Model ====================

class StepTransformer(nn.Module):
    """Shared lightweight Transformer over [prompt, step_1, ..., step_T].

    No explicit step-index positional embeddings (only a 2-state prompt/step type embedding)
    to prevent trivial positional shortcuts while letting attention compare step contents.
    """

    def __init__(
        self,
        d_in: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        causal: bool = False,
        out_dim: int = 1,
    ):
        super().__init__()
        self.causal = causal
        self.d_model = d_model
        self.proj = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.type_emb = nn.Embedding(2, d_model)  # 0 = prompt, 1 = step
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def encode(self, x: torch.Tensor, step_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (proj_x [B, T+1, d], hidden [B, T+1, d])."""
        B, S, _ = x.shape
        proj_x = self.proj(x)
        type_ids = torch.ones((B, S), dtype=torch.long, device=x.device)
        type_ids[:, 0] = 0
        h = proj_x + self.type_emb(type_ids)

        pad_mask = torch.zeros((B, S), dtype=torch.bool, device=x.device)
        pad_mask[:, 1:] = ~step_mask  # True = padded/ignored

        attn_mask = None
        if self.causal:
            attn_mask = torch.triu(torch.ones((S, S), dtype=torch.bool, device=x.device), diagonal=1)

        out = self.encoder(h, mask=attn_mask, src_key_padding_mask=pad_mask)
        return proj_x, self.norm(out)

    def forward(self, x: torch.Tensor, step_mask: torch.Tensor) -> torch.Tensor:
        _, h = self.encode(x, step_mask)
        return self.head(h)


# ==================== Stable Survival / Noisy-OR Loss ====================

def log1mexp(a: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(1 - exp(-a)) for a > 0."""
    a = a.clamp(min=1e-7)
    log2 = math.log(2.0)
    return torch.where(a < log2, torch.log((-torch.expm1(-a)).clamp(min=1e-12)), torch.log1p(-torch.exp(-a)))


def survival_outcome_nll(step_logits: torch.Tensor, step_mask: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-trace survival/Noisy-OR NLL and P(y=1|tau).

    step_logits: [B, T] (raw hazard logits z_t; e_t = sigmoid(z_t))
    step_mask:   [B, T] bool
    y:           [B] float in {0, 1}
    """
    alpha = F.softplus(step_logits) * step_mask.float()  # -log(1 - e_t)
    A = alpha.sum(dim=1).clamp(min=1e-7)                 # -log P(y=1|tau)
    log_p1 = -A
    log_p0 = log1mexp(A)
    nll = -(y * log_p1 + (1.0 - y) * log_p0)
    p1 = torch.exp(log_p1)
    return nll, p1


# ==================== Task-Grouped Batch Sampler ====================

def iter_task_batches(
    task_groups: dict[str, list[int]],
    max_traces_per_batch: int,
    rng: np.random.Generator,
):
    """Yield (indices, task_slices) where every task's rollouts stay together in the same batch."""
    tids = list(task_groups.keys())
    rng.shuffle(tids)
    cur_idx: list[int] = []
    cur_slices: list[tuple[int, int]] = []
    for t in tids:
        g = task_groups[t]
        if cur_idx and len(cur_idx) + len(g) > max_traces_per_batch:
            yield cur_idx, cur_slices
            cur_idx = []
            cur_slices = []
        a = len(cur_idx)
        cur_idx.extend(g)
        cur_slices.append((a, len(cur_idx)))
    if cur_idx:
        yield cur_idx, cur_slices


# ==================== Method Runners ====================

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_trivial_and_position_baselines(
    ds: EmbeddingDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
) -> dict[str, dict]:
    out = {}

    # 1. Exact random expectation (average over 200 seeds for clean numbers)
    rng = np.random.default_rng(0)
    rand_m = {"all": [], "early": []}
    for _ in range(50):
        sc = [rng.random(int(L)) for L in test_lens]
        res = eval_scores_all_and_early(sc, test_fe, test_lens, test_em)
        rand_m["all"].append(res["all"])
        rand_m["early"].append(res["early"])
    out["Random"] = {
        k: {mk: float(np.mean([x[mk] for x in rand_m[k]])) for mk in rand_m[k][0]}
        for k in ("all", "early")
    }

    # 2. Always-first & Always-last
    sc_first = [-np.arange(int(L), dtype=np.float64) for L in test_lens]
    sc_last = [np.arange(int(L), dtype=np.float64) for L in test_lens]
    out["Always-First"] = eval_scores_all_and_early(sc_first, test_fe, test_lens, test_em)
    out["Always-Last"] = eval_scores_all_and_early(sc_last, test_fe, test_lens, test_em)

    # 3. Step char length heuristic
    sc_len = [ds.step_char_lens[ds.offsets[i] : ds.offsets[i + 1]].astype(np.float64) for i in test_idx]
    out["Step-Length"] = eval_scores_all_and_early(sc_len, test_fe, test_lens, test_em)

    # 4. Empirical Position-Only Prior P(t* | relative bin, is_last) trained on train failed traces
    n_bins = 10
    bin_counts = np.ones(n_bins, dtype=np.float64)  # Laplace smoothing
    last_hits, last_tot = 1.0, 2.0
    for i in train_idx:
        if ds.outcome_y[i] == 0 and ds.first_error_step[i] >= 0:
            fe = int(ds.first_error_step[i])
            T = int(ds.lengths[i])
            last_tot += 1.0
            if fe == T - 1:
                last_hits += 1.0
            else:
                b = min(n_bins - 1, int(fe / max(1, T - 1) * n_bins))
                bin_counts[b] += 1.0
    p_last = last_hits / last_tot
    p_bins = (1.0 - p_last) * (bin_counts / bin_counts.sum())
    sc_pos = []
    for L in test_lens:
        L = int(L)
        s = np.zeros(L, dtype=np.float64)
        for t in range(L - 1):
            b = min(n_bins - 1, int(t / max(1, L - 1) * n_bins))
            s[t] = p_bins[b] / max(1, L - 1) * n_bins
        s[L - 1] = p_last
        sc_pos.append(s)
    out["Position-Prior"] = eval_scores_all_and_early(sc_pos, test_fe, test_lens, test_em)
    return out


def run_oat_baseline(
    ds: EmbeddingDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
    seed: int,
    epochs: int = 35,
) -> dict[str, dict]:
    """OAT-style success-only one-class next-step predictor on frozen step embeddings."""
    set_seed(seed)
    tr_pass = train_idx[ds.outcome_y[train_idx] == 1]
    va_pass = val_idx[ds.outcome_y[val_idx] == 1]

    model = StepTransformer(ds.d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=True, out_dim=256).to(ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    best_val = float("inf")
    best_state = None
    patience = 7
    bad = 0

    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_pass)
        for a in range(0, len(perm), 64):
            batch_i = perm[a : a + 64]
            x, smask, _ = ds.make_padded_batch(batch_i)
            proj_x, h = model.encode(x, smask)
            pred_next = model.head(h[:, :-1, :])         # predict step 1..T from 0..T-1
            target = proj_x[:, 1:, :].detach()
            mse = ((pred_next - target) ** 2).mean(dim=-1)
            cos = 1.0 - F.cosine_similarity(pred_next, target, dim=-1)
            loss = ((mse + cos) * smask.float()).sum() / smask.float().sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        val_loss_sum, val_steps = 0.0, 0.0
        with torch.no_grad():
            for a in range(0, len(va_pass), 128):
                batch_i = va_pass[a : a + 128]
                x, smask, _ = ds.make_padded_batch(batch_i)
                proj_x, h = model.encode(x, smask)
                pred_next = model.head(h[:, :-1, :])
                target = proj_x[:, 1:, :]
                mse = ((pred_next - target) ** 2).mean(dim=-1)
                cos = 1.0 - F.cosine_similarity(pred_next, target, dim=-1)
                val_loss_sum += float(((mse + cos) * smask.float()).sum().item())
                val_steps += float(smask.float().sum().item())
        val_loss = val_loss_sum / max(val_steps, 1.0)
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    sc_l2, sc_cos = [], []
    with torch.no_grad():
        for a in range(0, len(test_idx), 128):
            batch_i = test_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(batch_i)
            proj_x, h = model.encode(x, smask)
            pred_next = model.head(h[:, :-1, :])
            target = proj_x[:, 1:, :]
            l2 = torch.norm(pred_next - target, dim=-1).cpu().numpy()
            cos = (1.0 - F.cosine_similarity(pred_next, target, dim=-1)).cpu().numpy()
            for b, L in enumerate(lens.cpu().numpy()):
                sc_l2.append(l2[b, :L])
                sc_cos.append(cos[b, :L])
    return {
        "OAT-L2": eval_scores_all_and_early(sc_l2, test_fe, test_lens, test_em),
        "OAT-Cos": eval_scores_all_and_early(sc_cos, test_fe, test_lens, test_em),
    }


def run_l2_oracle(
    ds: EmbeddingDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
    seed: int,
    epochs: int = 35,
) -> dict:
    """L2 Oracle: same bidirectional StepTransformer trained directly on ground-truth first_error_step."""
    set_seed(seed)
    tr_fail = train_idx[(ds.outcome_y[train_idx] == 0) & (ds.first_error_step[train_idx] >= 0)]
    va_fail = val_idx[(ds.outcome_y[val_idx] == 0) & (ds.first_error_step[val_idx] >= 0)]

    model = StepTransformer(ds.d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=False, out_dim=1).to(ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    best_val = float("inf")
    best_state = None
    patience = 7
    bad = 0

    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_fail)
        for a in range(0, len(perm), 64):
            batch_i = perm[a : a + 64]
            x, smask, _ = ds.make_padded_batch(batch_i)
            logits = model(x, smask)[:, 1:, 0].masked_fill(~smask, -1e9)
            targets = torch.as_tensor(ds.first_error_step[batch_i], dtype=torch.long, device=ds.device)
            loss = F.cross_entropy(logits, targets)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vloss, vn = 0.0, 0
        with torch.no_grad():
            for a in range(0, len(va_fail), 128):
                batch_i = va_fail[a : a + 128]
                x, smask, _ = ds.make_padded_batch(batch_i)
                logits = model(x, smask)[:, 1:, 0].masked_fill(~smask, -1e9)
                targets = torch.as_tensor(ds.first_error_step[batch_i], dtype=torch.long, device=ds.device)
                vloss += float(F.cross_entropy(logits, targets, reduction="sum").item())
                vn += len(batch_i)
        vloss /= max(vn, 1)
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    sc = []
    with torch.no_grad():
        for a in range(0, len(test_idx), 128):
            batch_i = test_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(batch_i)
            logits = model(x, smask)[:, 1:, 0].cpu().numpy()
            for b, L in enumerate(lens.cpu().numpy()):
                sc.append(logits[b, :L])
    return eval_scores_all_and_early(sc, test_fe, test_lens, test_em)


def run_m1(
    ds: EmbeddingDataset,
    task_groups: dict[str, list[int]],
    p_hat: dict[int, float],
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
    seed: int,
    calibrated: bool = True,
    epochs: int = 35,
) -> dict:
    """M1: Causal Prefix Value Model with optional task-pass-rate calibration & variance weighting."""
    set_seed(seed)
    model = StepTransformer(ds.d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=True, out_dim=1).to(ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    best_val = float("inf")
    best_state = None
    best_val_auc = float("nan")
    patience = 7
    bad = 0

    for _ep in range(epochs):
        model.train()
        for batch_i, _slices in iter_task_batches(task_groups, max_traces_per_batch=64, rng=rng):
            x, smask, _ = ds.make_padded_batch(batch_i)
            logits = model(x, smask)[:, :, 0]  # [B, T+1]
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)
            ph = torch.as_tensor([p_hat[i] for i in batch_i], dtype=torch.float32, device=ds.device)

            # Prefix loss on t = 1..T
            y_exp = y[:, None].expand_as(logits[:, 1:])
            step_bce = F.binary_cross_entropy_with_logits(logits[:, 1:], y_exp, reduction="none")
            trace_bce = (step_bce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)

            if calibrated:
                # Weight step predictions by task variance 4*p*(1-p) + small floor so all tasks anchor V0
                var_w = 4.0 * ph * (1.0 - ph)
                v0_bce = F.binary_cross_entropy_with_logits(logits[:, 0], ph, reduction="mean")
                if (var_w > 0).any():
                    loss = (trace_bce * var_w).sum() / var_w.sum().clamp(min=1e-6) + 0.5 * v0_bce
                else:
                    loss = trace_bce.mean() + 0.5 * v0_bce
            else:
                v0_bce = F.binary_cross_entropy_with_logits(logits[:, 0], y, reduction="mean")
                loss = trace_bce.mean() + 0.25 * v0_bce

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Outcome-only validation loss (ZERO step labels used)
        model.eval()
        vloss_sum, vn = 0.0, 0
        vy_true, vy_pred = [], []
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                bi = val_idx[a : a + 128]
                x, smask, lens = ds.make_padded_batch(bi)
                logits = model(x, smask)[:, :, 0]
                y = torch.as_tensor(ds.outcome_y[bi], dtype=torch.float32, device=ds.device)
                y_exp = y[:, None].expand_as(logits[:, 1:])
                sbce = F.binary_cross_entropy_with_logits(logits[:, 1:], y_exp, reduction="none")
                tbce = (sbce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
                vloss_sum += float(tbce.sum().item())
                vn += len(bi)
                probs = torch.sigmoid(logits)
                last_p = probs[torch.arange(len(bi), device=ds.device), lens].cpu().numpy()
                vy_true.append(ds.outcome_y[bi])
                vy_pred.append(last_p)
        vloss = vloss_sum / max(vn, 1)
        vauc = binary_auroc(np.concatenate(vy_true), np.concatenate(vy_pred))
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_val_auc = vauc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Estimate outcome-free length-conditioned mean drop on failed val traces (no step labels!)
    val_fail_idx = val_idx[ds.outcome_y[val_idx] == 0]
    n_bins = 10
    bin_sum = np.zeros(n_bins, dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.float64)
    last_sum, last_cnt = 0.0, 0.0
    with torch.no_grad():
        for a in range(0, len(val_fail_idx), 128):
            bi = val_fail_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(bi)
            V = torch.sigmoid(model(x, smask)[:, :, 0]).cpu().numpy()
            for b, L in enumerate(lens.cpu().numpy()):
                drops = V[b, :L] - V[b, 1 : L + 1]
                for t in range(L - 1):
                    bn = min(n_bins - 1, int(t / max(1, L - 1) * n_bins))
                    bin_sum[bn] += drops[t]
                    bin_cnt[bn] += 1.0
                last_sum += drops[L - 1]
                last_cnt += 1.0
    bin_mean = bin_sum / np.maximum(bin_cnt, 1.0)
    last_mean = last_sum / max(last_cnt, 1.0)

    # Evaluate test failed traces
    sc_maxdrop, sc_detrend, sc_firstdrop = [], [], []
    with torch.no_grad():
        for a in range(0, len(test_idx), 128):
            bi = test_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(bi)
            V = torch.sigmoid(model(x, smask)[:, :, 0]).cpu().numpy()
            for b, L in enumerate(lens.cpu().numpy()):
                v = V[b, : L + 1]
                drops = v[:-1] - v[1:]  # length L: V_{t-1} - V_t
                sc_maxdrop.append(drops)
                # Length-detrended drop
                base = np.zeros(L, dtype=np.float64)
                for t in range(L - 1):
                    bn = min(n_bins - 1, int(t / max(1, L - 1) * n_bins))
                    base[t] = bin_mean[bn]
                base[L - 1] = last_mean
                sc_detrend.append(drops - base)
                # Survival-weighted earliest drop: pos_drop_t * prod_{u<t}(1 - pos_drop_u)
                pd = np.clip(drops, 0.0, 0.999)
                surv = np.ones(L, dtype=np.float64)
                for t in range(1, L):
                    surv[t] = surv[t - 1] * (1.0 - pd[t - 1])
                sc_firstdrop.append(pd * surv)

    return {
        "val_nll": best_val,
        "val_outcome_auroc": best_val_auc,
        "maxdrop": eval_scores_all_and_early(sc_maxdrop, test_fe, test_lens, test_em),
        "detrend": eval_scores_all_and_early(sc_detrend, test_fe, test_lens, test_em),
        "firstdrop": eval_scores_all_and_early(sc_firstdrop, test_fe, test_lens, test_em),
    }


def run_m3(
    ds: EmbeddingDataset,
    task_groups: dict[str, list[int]],
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_fe: np.ndarray,
    test_lens: np.ndarray,
    test_em: list[np.ndarray],
    seed: int,
    lam_sparse: float = 0.05,
    mu_margin: float = 0.5,
    margin: float = 0.2,
    mixed_only: bool = False,
    epochs: int = 35,
) -> dict:
    """M3: Full-Trajectory Bidirectional MIL / Discrete-Time Survival Localization."""
    set_seed(seed)
    if mixed_only:
        filtered = {
            t: idxs for t, idxs in task_groups.items()
            if 0 < int(np.sum(ds.outcome_y[idxs])) < len(idxs)
        }
        train_groups = filtered if filtered else task_groups
    else:
        train_groups = task_groups

    model = StepTransformer(ds.d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=False, out_dim=1).to(ds.device)
    # Initialize bias negative so initial per-step hazard e_t ~ 0.1 (avoids initial survival saturation!)
    nn.init.constant_(model.head.bias, -2.2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    best_val = float("inf")
    best_state = None
    best_val_auc = float("nan")
    patience = 7
    bad = 0

    for _ep in range(epochs):
        model.train()
        for batch_i, slices in iter_task_batches(train_groups, max_traces_per_batch=64, rng=rng):
            x, smask, _ = ds.make_padded_batch(batch_i)
            z = model(x, smask)[:, 1:, 0]  # [B, T]
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)

            nll, _ = survival_outcome_nll(z, smask, y)
            loss = nll.mean()

            e = torch.sigmoid(z)
            if lam_sparse > 0.0:
                mean_e = (e * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
                loss = loss + lam_sparse * mean_e.mean()

            if mu_margin > 0.0:
                max_e = e.masked_fill(~smask, -1.0).max(dim=1).values
                pair_losses = []
                for a, b in slices:
                    if b - a < 2:
                        continue
                    gy = y[a:b]
                    gm = max_e[a:b]
                    pos_m = gm[gy == 1.0]
                    neg_m = gm[gy == 0.0]
                    if len(pos_m) > 0 and len(neg_m) > 0:
                        diff = margin + pos_m[:, None] - neg_m[None, :]
                        pair_losses.append(F.relu(diff).mean())
                if pair_losses:
                    loss = loss + mu_margin * torch.stack(pair_losses).mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Outcome-only validation NLL (ZERO step labels used)
        model.eval()
        vloss_sum, vn = 0.0, 0
        vy_true, vy_pred = [], []
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                bi = val_idx[a : a + 128]
                x, smask, _ = ds.make_padded_batch(bi)
                z = model(x, smask)[:, 1:, 0]
                y = torch.as_tensor(ds.outcome_y[bi], dtype=torch.float32, device=ds.device)
                nll, p1 = survival_outcome_nll(z, smask, y)
                vloss_sum += float(nll.sum().item())
                vn += len(bi)
                vy_true.append(ds.outcome_y[bi])
                vy_pred.append(p1.cpu().numpy())
        vloss = vloss_sum / max(vn, 1)
        vauc = binary_auroc(np.concatenate(vy_true), np.concatenate(vy_pred))
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_val_auc = vauc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    sc_noisyor, sc_surv = [], []
    with torch.no_grad():
        for a in range(0, len(test_idx), 128):
            bi = test_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(bi)
            z = model(x, smask)[:, 1:, 0]
            e = torch.sigmoid(z).cpu().numpy()
            log_e = F.logsigmoid(z).cpu().numpy()
            neg_log_1me = F.softplus(z).cpu().numpy()  # -log(1 - e_t)
            for b, L in enumerate(lens.cpu().numpy()):
                sc_noisyor.append(e[b, :L])
                cum_surv = np.zeros(L, dtype=np.float64)
                if L > 1:
                    cum_surv[1:] = np.cumsum(neg_log_1me[b, : L - 1])
                sc_surv.append(log_e[b, :L] - cum_surv)

    return {
        "val_nll": best_val,
        "val_outcome_auroc": best_val_auc,
        "noisyor": eval_scores_all_and_early(sc_noisyor, test_fe, test_lens, test_em),
        "survival": eval_scores_all_and_early(sc_surv, test_fe, test_lens, test_em),
    }


def agg_seeds(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, str]]:
    out = {}
    for subset in ("all", "early"):
        out[subset] = {}
        for k in ("step1", "step1_pm1", "mrr", "auroc_1st", "auroc_all", "offset"):
            vals = [r[subset][k] for r in runs]
            out[subset][k] = f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"
            out[subset][f"{k}_mean"] = float(np.mean(vals))
            out[subset][f"{k}_std"] = float(np.std(vals))
    return out
