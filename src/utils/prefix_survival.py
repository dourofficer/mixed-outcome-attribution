"""Per-step survival scorers supervised at every prefix: the plain model and the factorised one.

Inputs
    an EmbeddingDataset (prompt state h_0 and step states h_1..h_T per trace) and pass/fail outcomes y

Outputs
    StepHazardMLP               per-step MLP on [h_t, h_t - h_{t-1}] and a prompt head on h_0
    prefix_outcome_nll(...)     per-trace loss (1 - gamma) * terminal NLL + gamma * mean prefix NLL, and log V_t
    pair_statistic(...)         the per-trace quantity the within-task pair loss contrasts
    train_prefix_survival(...)  trains one model on outcomes alone, early-stopped on the validation outcome loss
    score_traces(...)           per-trace hazard, first-error posterior and prefix value V_t
    label_free_diagnostics(...) quantities of a scored split that need outcomes only, no step label

Two models of the pass probability given a prefix, V_t, with hazards e_u = sigmoid(z_u) and a_u = -log(1 - e_u):
    plain        V_t = p_0 * S_t,  S_t = exp(-sum_{u<=t} a_u),  p_0 = sigmoid(z_0)  (p_0 = 1 without the prompt head)
    factorised   V_t = S_t * R_t,  R_t = sigmoid(z_0 + sum_{u<=t} softplus(g_u)) for t < T,  R_T = 1
The factorised terminal term is the terminal survival likelihood: V_T = S_T.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.outcome_core import EmbeddingDataset, binary_auroc, iter_task_batches, log1mexp, set_seed

PAIR_MODES = ("none", "mean_prefix", "terminal")


class StepHazardMLP(nn.Module):
    """Step head on [h_t, h_t - h_{t-1}] with n_out outputs (hazard logit; progress logit if n_out = 2), prompt head on h_0."""

    def __init__(self, d_in: int, n_out: int = 1, use_prior: bool = True, d_hid: int = 256, dropout: float = 0.2):
        super().__init__()
        self.n_out = n_out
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
            nn.Linear(d_hid, n_out),
        )
        nn.init.constant_(self.step_net[-1].bias, -2.2)  # hazards and progress increments start small
        if use_prior:
            self.prior_net = nn.Sequential(
                nn.Linear(d_in, d_hid),
                nn.LayerNorm(d_hid),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_hid, 1),
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        """x [B, T+1, d] with the prompt state first. Returns z_0 [B] or None, z [B, T], g [B, T] or None."""
        feat = torch.cat([x[:, 1:, :], x[:, 1:, :] - x[:, :-1, :]], dim=-1)
        out = self.step_net(feat)
        z0 = self.prior_net(x[:, 0, :]).squeeze(-1) if self.use_prior else None
        return z0, out[..., 0], (out[..., 1] if self.n_out == 2 else None)


def log_prefix_value(
    z0: torch.Tensor | None, z: torch.Tensor, g: torch.Tensor | None, step_mask: torch.Tensor
) -> torch.Tensor:
    """log V_t [B, T] for the plain model (g is None) or the factorised one. Padded positions repeat the last value."""
    m = step_mask.to(z.dtype)
    cum_a = torch.cumsum(F.softplus(z) * m, dim=1)
    if g is None:
        return -(cum_a + F.softplus(-z0)[:, None]) if z0 is not None else -cum_a
    cum_g = torch.cumsum(F.softplus(g) * m, dim=1)
    log_r = F.logsigmoid(z0[:, None] + cum_g)
    lens = step_mask.long().sum(dim=1)
    before_last = torch.arange(z.shape[1], device=z.device)[None, :] < (lens[:, None] - 1)
    return -cum_a + log_r * before_last.to(z.dtype)  # R_T = 1


def outcome_class_weights(y: np.ndarray | torch.Tensor) -> tuple[float, float]:
    """Inverse-frequency weights (w_pos, w_neg) normalised so E[w_y] = 1 on binary outcomes y.

    Returns (1.0, 1.0) if y has only one class.
    """
    arr = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    p = float(np.mean(arr))
    if p <= 0.0 or p >= 1.0:
        return 1.0, 1.0
    return 0.5 / p, 0.5 / (1.0 - p)


def population_terminal_nll(log_v_term: torch.Tensor, y: torch.Tensor, w_pos: float = 1.0, w_neg: float = 1.0) -> torch.Tensor:
    """Unweighted terminal NLL on the population prior after undoing any (w_pos, w_neg) class-balance shift.

    When trained with weights (w_pos, w_neg), the Bayes-optimal balanced probability V_bal satisfies
    logit(V_pop) = logit(V_bal) - log(w_pos / w_neg). Shifting back gives a common terminal NLL across settings.
    """
    neg = (-log_v_term).clamp(min=1e-7)
    log_1m = log1mexp(neg)
    logit_bal = log_v_term - log_1m
    shift = float(np.log(w_pos / w_neg)) if (w_pos > 0.0 and w_neg > 0.0) else 0.0
    return F.binary_cross_entropy_with_logits(logit_bal - shift, y, reduction="none")


def prefix_outcome_nll(
    z0: torch.Tensor | None,
    z: torch.Tensor,
    g: torch.Tensor | None,
    step_mask: torch.Tensor,
    y: torch.Tensor,
    gamma: float,
    *,
    anchor_prompt: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-trace (1 - gamma) * NLL at t = T + gamma * mean prefix NLL; and log V_t [B, T].

    With anchor_prompt=True (requires z0), the prefix mean includes t = 0 with V_0 = sigmoid(z0)
    so R_0 is anchored to the prompt outcome probability instead of collapsing toward zero.
    """
    if anchor_prompt and z0 is None:
        raise ValueError("anchor_prompt=True requires the prompt head z0")
    m = step_mask.to(z.dtype)
    log_v = log_prefix_value(z0, z, g, step_mask)
    neg = (-log_v).clamp(min=1e-7)
    yy = y[:, None]
    nll_t = yy * neg - (1.0 - yy) * log1mexp(neg)
    lens = step_mask.long().sum(dim=1).clamp(min=1)
    rows = torch.arange(z.shape[0], device=z.device)
    term = nll_t[rows, lens - 1]
    if anchor_prompt:
        nll_0 = F.binary_cross_entropy_with_logits(z0, y, reduction="none")
        pref = (nll_0 + (nll_t * m).sum(dim=1)) / (lens + 1)
    else:
        pref = (nll_t * m).sum(dim=1) / lens
    return (1.0 - gamma) * term + gamma * pref, log_v


def pair_statistic(z: torch.Tensor, step_mask: torch.Tensor, mode: str) -> torch.Tensor:
    """Per-trace log-survival that the pair loss ranks, pass above fail, inside a task.

    terminal      log S_T = -sum_u a_u: every step has weight 1
    mean_prefix   mean_t log S_t = -sum_u a_u (T - u + 1) / T: the first step has T times the weight of the last (C001)
    """
    m = step_mask.to(z.dtype)
    alpha = F.softplus(z) * m
    if mode == "terminal":
        return -alpha.sum(dim=1)
    if mode == "mean_prefix":
        return -(torch.cumsum(alpha, dim=1) * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
    raise ValueError(mode)


def pair_loss(stat: torch.Tensor, y: torch.Tensor, slices: list[tuple[int, int]]) -> torch.Tensor | None:
    """Mean over mixed tasks of the mean logistic loss on (pass, fail) pairs of one task. None if no task is mixed."""
    per_task = []
    for a, b in slices:
        sp, sn = stat[a:b][y[a:b] == 1.0], stat[a:b][y[a:b] == 0.0]
        if len(sp) > 0 and len(sn) > 0:
            per_task.append(F.softplus(-(sp[:, None] - sn[None, :])).mean())
    return torch.stack(per_task).mean() if per_task else None


def train_prefix_survival(
    ds: EmbeddingDataset,
    task_groups: dict[str, list[int]],
    val_idx: np.ndarray,
    *,
    factorised: bool,
    gamma: float,
    use_prior: bool,
    pair: str,
    seed: int,
    pair_w: float = 0.5,
    epochs: int = 35,
    patience: int = 7,
    anchor_prompt: bool = False,
    balance_outcomes: bool = False,
    lam_sparse: float = 0.0,
) -> tuple[StepHazardMLP, dict]:
    """Train on outcomes alone. Returns the model at its best validation outcome loss and that loss, AUROC, common terminal NLL and epoch."""
    if pair not in PAIR_MODES:
        raise ValueError(pair)
    if factorised and not use_prior:
        raise ValueError("the factorised model needs the prompt head: it is the start of R_t")
    if anchor_prompt and not use_prior:
        raise ValueError("anchor_prompt=True needs the prompt head")
    set_seed(seed)
    model = StepHazardMLP(ds.d_in, n_out=2 if factorised else 1, use_prior=use_prior).to(ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    train_idx = [i for idxs in task_groups.values() for i in idxs]
    w_pos, w_neg = outcome_class_weights(ds.outcome_y[train_idx]) if balance_outcomes else (1.0, 1.0)

    best = {
        "val_outcome_loss": float("inf"),
        "val_terminal_nll": float("inf"),
        "val_outcome_auroc": float("nan"),
        "epoch": -1,
    }
    best_state, bad = None, 0

    for ep in range(epochs):
        model.train()
        for batch_i, slices in iter_task_batches(task_groups, max_traces_per_batch=64, rng=rng):
            x, smask, _ = ds.make_padded_batch(batch_i)
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)
            z0, z, g = model(x)
            nll = prefix_outcome_nll(z0, z, g, smask, y, gamma, anchor_prompt=anchor_prompt)[0]
            if balance_outcomes:
                w = torch.where(y == 1.0, w_pos, w_neg)
                loss = (nll * w).mean()
            else:
                loss = nll.mean()
            if lam_sparse > 0.0:
                m = smask.to(z.dtype)
                mean_e = (torch.sigmoid(z) * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
                loss = loss + lam_sparse * mean_e.mean()
            if pair != "none":
                pl = pair_loss(pair_statistic(z, smask, pair), y, slices)
                if pl is not None:
                    loss = loss + pair_w * pl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vsum, tsum, yt, yp = 0.0, 0.0, [], []
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                bi = val_idx[a : a + 128]
                x, smask, lens = ds.make_padded_batch(bi)
                y = torch.as_tensor(ds.outcome_y[bi], dtype=torch.float32, device=ds.device)
                lv, log_v = prefix_outcome_nll(*model(x), smask, y, gamma, anchor_prompt=anchor_prompt)
                if balance_outcomes:
                    lv = lv * torch.where(y == 1.0, w_pos, w_neg)
                vsum += float(lv.sum())
                log_v_term = log_v[torch.arange(len(bi), device=ds.device), lens - 1]
                tsum += float(population_terminal_nll(log_v_term, y, w_pos, w_neg).sum())
                yt.append(ds.outcome_y[bi])
                yp.append(log_v_term.cpu().numpy())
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
def score_traces(model: StepHazardMLP, ds: EmbeddingDataset, idx: np.ndarray) -> dict[str, list[np.ndarray]]:
    """Per trace, arrays of its length: hazard e_t, first-error posterior log e_t - sum_{u<t} a_u, prefix value V_t."""
    out: dict[str, list[np.ndarray]] = {"hazard": [], "posterior": [], "value": []}
    model.eval()
    for a in range(0, len(idx), 128):
        bi = idx[a : a + 128]
        x, smask, lens = ds.make_padded_batch(bi)
        z0, z, g = model(x)
        alpha = F.softplus(z) * smask.to(z.dtype)
        cum_before = torch.cumsum(alpha, dim=1) - alpha
        post = (F.logsigmoid(z) - cum_before).double().cpu().numpy()
        haz = torch.sigmoid(z).double().cpu().numpy()
        val = torch.exp(log_prefix_value(z0, z, g, smask)).double().cpu().numpy()
        for b, L in enumerate(lens.cpu().numpy()):
            out["hazard"].append(haz[b, :L])
            out["posterior"].append(post[b, :L])
            out["value"].append(val[b, :L])
    return out


def label_free_diagnostics(
    scores: dict[str, list[np.ndarray]],
    y: np.ndarray,
    readouts: tuple[str, ...] = ("hazard", "posterior"),
) -> dict[str, float]:
    """Quantities of a scored split that use outcomes only.

    terminal_auroc      AUROC of V_T against the outcome
    mean_prefix_auroc   AUROC of V_t against the outcome at each step t, averaged with the number of traces that reach t
    uniform_first       share of blame a uniform guess puts on any one step of a failed trace: mean of 1 / T
    <readout>_first, _last, _relpos   on failed traces: share of traces blamed at step 1, at step T, and mean of t_hat / T
    """
    y = np.asarray(y)
    values = scores["value"]
    lengths = np.array([len(v) for v in values])
    out = {"terminal_auroc": binary_auroc(y, np.array([v[-1] for v in values]))}
    num, den = 0.0, 0
    for t in range(int(lengths.max())):
        reach = lengths > t
        auc = binary_auroc(y[reach], np.array([values[i][t] for i in np.where(reach)[0]]))
        if not np.isnan(auc):
            num += auc * int(reach.sum())
            den += int(reach.sum())
    out["mean_prefix_auroc"] = num / den if den else float("nan")
    failed = np.where(y == 0)[0]
    out["uniform_first"] = float(np.mean(1.0 / lengths[failed]))
    for readout in readouts:
        hat = np.array([int(np.argmax(scores[readout][i])) for i in failed])
        out[f"{readout}_first"] = float(np.mean(hat == 0))
        out[f"{readout}_last"] = float(np.mean(hat == lengths[failed] - 1))
        out[f"{readout}_relpos"] = float(np.mean((hat + 1) / lengths[failed]))
    return out
