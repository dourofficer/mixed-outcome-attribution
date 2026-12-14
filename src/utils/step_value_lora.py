"""Shared core for direct discriminative step-validity LoRA attribution (C005).

Inputs
    records       normalized rollout dicts (id, task_id, split, prompt, steps, outcome_y, ...)
    model         HuggingFace CausalLM or backbone exposing .model (e.g., Qwen3_5ForCausalLM)
    tokenizer     fast HuggingFace tokenizer supporting return_offsets_mapping=True

Outputs
    StepValueHead                      LayerNorm + Linear scalar step-validity head (float32)
    extract_trace_step_hidden          backbone-only (no lm_head) end-of-step & prompt hidden states
    survival_nll_from_validity_logits  numerically stable noisy-OR survival BCE from validity logits z_t
    population_nll_from_validity       population-prior terminal NLL undoing class-balance shift
    first_error_log_posterior          exact discrete-time first-error log-posterior log q_t
    compute_sibling_match_weights      online stop-grad windowed prompt-subtracted sibling match m_t^-
    pairwise_softmin_loss              PURE zero-length-bias soft-min margin loss (+ divergence steering)
    two_phase_pair_step_grads          exact gradient-equivalent 2-phase backprop helper for pairs
    save_step_value_ckpt / load_step_value_ckpt   compact LoRA + StepValueHead checkpoint I/O
    init_distributed / broadcast_params_cpu / sync_gradients   packed-CPU gloo multi-GPU helpers
    build_prm800k_train_and_pairs / load_c005_eval_datasets    deterministic PRM800K & OOD data loaders
    compute_step_value_readouts        locked first-error posterior + diagnostic readouts
"""

from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from src.utils.gen_ab_lora import (
    EncodedTrace,
    LoRALinear,
    format_and_encode_trace,
    get_adapter_state_dict,
    inject_lora,
    load_lora_adapter,
    set_active_adapter,
)
from src.utils.outcome_core import binary_auroc, eval_scores_all_and_early, log1mexp
from src.utils.prefix_survival import outcome_class_weights
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)


# ==================== Step-Validity Head & Backbone Extraction ====================


class StepValueHead(nn.Module):
    """Scalar step-validity head mapping end-of-step hidden state h_{t,end} -> validity logit z_t.

    Higher z_t means higher step validity probability p_t = sigmoid(z_t) and lower error hazard
    e_t = 1 - p_t = sigmoid(-z_t). Initialized with positive bias (+2.2 -> p_t ~ 0.90) so initial
    trajectory survival prod_{t=1}^T p_t does not underflow on long reasoning chains.
    """

    def __init__(self, hidden_size: int, init_bias: float = 2.2) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.norm = nn.LayerNorm(self.hidden_size, dtype=torch.float32)
        self.proj = nn.Linear(self.hidden_size, 1, dtype=torch.float32)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.proj.bias, float(init_bias))

    def forward(self, step_hidden: torch.Tensor) -> torch.Tensor:
        """Map [..., H] hidden states to [...] float32 validity logits."""
        h = self.norm(step_hidden.float())
        return self.proj(h).squeeze(-1)


def get_backbone(model: nn.Module) -> nn.Module:
    """Return text decoder backbone without invoking lm_head."""
    if hasattr(model, "model"):
        return model.model
    return model


def extract_trace_step_hidden(
    model: nn.Module,
    encoded: EncodedTrace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    """Run backbone ONLY (no lm_head) and extract prompt-end and per-step end hidden states.

    Returns:
        prompt_hidden  [H] tensor at the final prompt token (index prompt_len - 1)
        step_hidden    [T, H] tensor at the final token of each step span
        step_valid     length-T bool list indicating non-empty spans inside max_seq_len
    """
    ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    backbone = get_backbone(model)
    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    h0_seq = hidden[0]  # [L, H]
    seq_len = int(h0_seq.shape[0])

    prompt_pos = min(max(0, encoded.prompt_len - 1), seq_len - 1)
    prompt_hidden = h0_seq[prompt_pos]

    step_indices: list[int] = []
    step_valid: list[bool] = []
    last_valid_pos = prompt_pos
    for s, e in encoded.step_spans:
        if e > s:
            pos = min(e - 1, seq_len - 1)
            step_indices.append(pos)
            step_valid.append(True)
            last_valid_pos = pos
        else:
            # Truncated step outside max_seq_len: reuse last valid token, masked out of training loss
            step_indices.append(last_valid_pos)
            step_valid.append(False)

    idx_t = torch.tensor(step_indices, dtype=torch.long, device=device)
    step_hidden = h0_seq.index_select(0, idx_t)  # [T, H]
    return prompt_hidden, step_hidden, step_valid


def pack_encoded_batches(
    encs: Sequence[EncodedTrace],
    *,
    max_tokens: int = 8192,
    max_bs: int = 16,
) -> list[list[int]]:
    """Sort trace indices by token length and pack into bounded padded micro-batches."""
    order = sorted(range(len(encs)), key=lambda i: len(encs[i].input_ids))
    batches: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        seq_len = len(encs[idx].input_ids)
        cand_bs = len(cur) + 1
        if cur and (cand_bs > max_bs or cand_bs * seq_len > max_tokens):
            batches.append(cur)
            cur = [idx]
        else:
            cur.append(idx)
    if cur:
        batches.append(cur)
    return batches


def extract_batch_step_hidden(
    model: nn.Module,
    encs: Sequence[EncodedTrace],
    device: torch.device,
    *,
    pad_token_id: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor, list[bool]]]:
    """Run backbone ONLY on a right-padded batch and return (prompt_hidden, step_hidden, step_valid) per trace."""
    if not encs:
        return []
    if len(encs) == 1:
        return [extract_trace_step_hidden(model, encs[0], device)]

    max_len = max(len(e.input_ids) for e in encs)
    bs = len(encs)
    ids = torch.full((bs, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for i, e in enumerate(encs):
        seq_len = len(e.input_ids)
        ids[i, :seq_len] = torch.tensor(e.input_ids, dtype=torch.long, device=device)
        attn[i, :seq_len] = 1

    backbone = get_backbone(model)
    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    results: list[tuple[torch.Tensor, torch.Tensor, list[bool]]] = []
    for i, e in enumerate(encs):
        seq_len = len(e.input_ids)
        h0_seq = hidden[i, :seq_len]
        prompt_pos = min(max(0, e.prompt_len - 1), seq_len - 1)
        prompt_hidden = h0_seq[prompt_pos]

        step_indices: list[int] = []
        step_valid: list[bool] = []
        last_valid_pos = prompt_pos
        for s, end in e.step_spans:
            if end > s:
                pos = min(end - 1, seq_len - 1)
                step_indices.append(pos)
                step_valid.append(True)
                last_valid_pos = pos
            else:
                step_indices.append(last_valid_pos)
                step_valid.append(False)

        idx_t = torch.tensor(step_indices, dtype=torch.long, device=device)
        results.append((prompt_hidden, h0_seq.index_select(0, idx_t), step_valid))
    return results


# ==================== Survival, Soft-Min & Divergence-Aligned Losses ====================


def survival_nll_from_validity_logits(
    z: torch.Tensor,
    y: float | int | torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact numerically stable noisy-OR survival NLL for one trace from validity logits z [T].

    With step validity p_t = sigmoid(z_t):
        log P(Y=1 | tau) = sum_t log sigmoid(z_t) = -sum_t softplus(-z_t) = -A
        log P(Y=0 | tau) = log(1 - exp(-A)) = log1mexp(A)

    Returns:
        nll        scalar float32 loss
        log_p_pass scalar float32 log P(Y=1 | tau) = -A
    """
    z_f = z.float()
    if valid_mask is not None:
        m = valid_mask.to(dtype=torch.float32, device=z_f.device)
        if float(m.sum().item()) == 0.0:
            zero = z_f.sum() * 0.0
            return zero, zero
        neg_log_p = F.softplus(-z_f) * m
    else:
        if z_f.numel() == 0:
            zero = z_f.sum() * 0.0
            return zero, zero
        neg_log_p = F.softplus(-z_f)

    a_val = neg_log_p.sum().clamp(min=1e-7)
    log_p1 = -a_val
    log_p0 = log1mexp(a_val)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=z_f.device)
    nll = -(y_t * log_p1 + (1.0 - y_t) * log_p0)
    return nll, log_p1


def prefix_valid_step_bce(
    z: torch.Tensor,
    first_error_step: int,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Exact prefix-valid step-level binary cross-entropy for matched-architecture PRM supervision.

    Target semantics (standard PRM800K / ProcessBench):
      - If first_error_step < 0 (error-free trace): y_t = 1 for all valid steps t.
      - If first_error_step == t* >= 0: y_t = 1 for t < t*, y_{t*} = 0, and t > t* masked out.

    Mathematically equals -log q_{t*}(z) on erroneous traces and -log P(Y=1|tau) on error-free traces.
    Returns (sum_nll_scalar, n_supervised_steps).
    """
    z_f = z.float()
    t_len = int(z_f.numel())
    if t_len == 0:
        return z_f.sum() * 0.0, 0
    if valid_mask is not None:
        vm = valid_mask.to(dtype=torch.bool, device=z_f.device)
    else:
        vm = torch.ones(t_len, dtype=torch.bool, device=z_f.device)

    fe = int(first_error_step)
    if fe < 0:
        n_sup = int(vm.sum().item())
        if n_sup == 0:
            return z_f.sum() * 0.0, 0
        loss = (F.softplus(-z_f) * vm.float()).sum()
        return loss, n_sup

    # Erroneous trace: supervise steps 0..min(fe, t_len-1); mask > fe
    if fe >= t_len:
        # Truncated past fe (never happens at max_seq_len=4096): supervise valid prefix as valid
        n_sup = int(vm.sum().item())
        if n_sup == 0:
            return z_f.sum() * 0.0, 0
        return (F.softplus(-z_f) * vm.float()).sum(), n_sup

    idx = torch.arange(t_len, device=z_f.device)
    pre_mask = vm & (idx < fe)
    err_mask = vm & (idx == fe)
    n_sup = int((pre_mask | err_mask).sum().item())
    if n_sup == 0:
        return z_f.sum() * 0.0, 0
    loss = (F.softplus(-z_f) * pre_mask.float()).sum() + (F.softplus(z_f) * err_mask.float()).sum()
    return loss, n_sup


def population_nll_from_log_p_pass(
    log_p_pass: torch.Tensor,
    y: torch.Tensor,
    w_pos: float = 1.0,
    w_neg: float = 1.0,
) -> torch.Tensor:
    """Population-prior terminal NLL after undoing class-balance shift log(w_pos / w_neg)."""
    neg = (-log_p_pass.float()).clamp(min=1e-7)
    log_1m = log1mexp(neg)
    logit_bal = log_p_pass.float() - log_1m
    shift = float(math.log(w_pos / w_neg)) if (w_pos > 0.0 and w_neg > 0.0) else 0.0
    return F.binary_cross_entropy_with_logits(logit_bal - shift, y.float(), reduction="none")


def first_error_log_posterior(z: torch.Tensor) -> torch.Tensor:
    """Exact discrete-time first-error log-posterior log q_t = log(1 - p_t) + sum_{u < t} log p_u.

    Given validity logits z [T] (p_t = sigmoid(z_t)):
        log(1 - p_t) = logsigmoid(-z_t)
        log(p_u)     = logsigmoid(z_u)
    """
    z_f = z.float()
    if z_f.numel() == 0:
        return z_f
    log_p = F.logsigmoid(z_f)
    log_1mp = F.logsigmoid(-z_f)
    cum_before = torch.cumsum(log_p, dim=0) - log_p
    return log_1mp + cum_before


def soft_min_validity(
    z: torch.Tensor,
    kappa: float = 1.0,
    valid_mask: torch.Tensor | None = None,
    step_offset: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-length-bias PURE smooth minimum of step validity logits z [T].

        S_min(z) = -(logsumexp(-kappa * (z + offset)) - log(T_eff)) / kappa

    When all steps have equal validity z_t == c (and offset == 0), S_min(z) == c regardless of T.
    """
    if kappa <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    z_eff = z.float() if step_offset is None else (z.float() + step_offset.float())
    if valid_mask is not None:
        z_eff = z_eff[valid_mask]
    n_steps = int(z_eff.numel())
    if n_steps == 0:
        return z.float().sum() * 0.0
    return -(torch.logsumexp(-float(kappa) * z_eff, dim=0) - math.log(float(n_steps))) / float(kappa)


@torch.no_grad()
def compute_sibling_match_weights(
    prompt_pos: torch.Tensor,
    steps_pos: torch.Tensor,
    prompt_neg: torch.Tensor,
    steps_neg: torch.Tensor,
    tau_lo: float = 0.75,
    tau_hi: float = 0.95,
    window: int = 1,
    valid_pos: torch.Tensor | None = None,
    valid_neg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute stop-grad windowed prompt-subtracted sibling match confidence m_t^- in [0, 1].

    Uses prompt-subtracted step vectors e_t = normalize(h_t - h_0) so shared problem text does
    not inflate cosine similarity, and compares each failed step t only against passing steps
    u in [t - window, t + window] (clamped to valid range).

    Returns:
        match_weights  [T_neg] float32 in [0, 1] (0 for non-matching or truncated steps)
        raw_sims       [T_neg] float32 windowed max cosine similarities in [-1, 1]
    """
    t_neg = int(steps_neg.shape[0])
    t_pos = int(steps_pos.shape[0])
    device = steps_neg.device
    if t_neg == 0 or t_pos == 0:
        empty = torch.zeros(t_neg, dtype=torch.float32, device=device)
        return empty, empty

    e_pos = F.normalize((steps_pos - prompt_pos.unsqueeze(0)).float(), dim=-1, eps=1e-8)
    e_neg = F.normalize((steps_neg - prompt_neg.unsqueeze(0)).float(), dim=-1, eps=1e-8)

    if valid_pos is not None and bool(valid_pos.any()):
        e_pos = e_pos[valid_pos]
        t_pos = int(e_pos.shape[0])

    sim_mat = e_neg @ e_pos.transpose(0, 1)  # [T_neg, T_pos]
    raw_sims = torch.empty(t_neg, dtype=torch.float32, device=device)
    for t in range(t_neg):
        lo = max(0, t - int(window))
        hi = min(t_pos, t + int(window) + 1)
        if lo >= t_pos:
            raw_sims[t] = sim_mat[t, t_pos - 1]
        else:
            raw_sims[t] = sim_mat[t, lo:hi].max()

    denom = max(1e-6, float(tau_hi) - float(tau_lo))
    match_w = ((raw_sims - float(tau_lo)) / denom).clamp(0.0, 1.0)
    if valid_neg is not None:
        match_w = match_w * valid_neg.to(dtype=torch.float32, device=device)
    return match_w, raw_sims


def pairwise_softmin_loss(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    *,
    kappa: float = 1.0,
    beta: float = 1.0,
    valid_pos: torch.Tensor | None = None,
    valid_neg: torch.Tensor | None = None,
    match_weights_neg: torch.Tensor | None = None,
    gamma_div: float = 0.0,
    match_anchor_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Within-task PURE soft-min pairwise loss with optional cross-rollout divergence alignment.

    When match_weights_neg is provided (Arm 3: divergence_aligned):
      1. Shifts matched steps in z_neg up by +gamma_div * m_t^- inside S_min(tau^-) so negative
         pairwise gradients concentrate on diverged (unmatched) steps rather than matched prefix steps.
      2. Adds a soft positive validity anchor on matched steps:
            L_match = sum_t m_t^- * softplus(-z_t^-) / (sum_t m_t^- + eps)
         which vanishes smoothly to 0 whenever tau^- and tau^+ take disjoint solution paths.
    """
    s_pos = soft_min_validity(z_pos, kappa=kappa, valid_mask=valid_pos)
    step_offset = None
    if match_weights_neg is not None and gamma_div > 0.0:
        step_offset = float(gamma_div) * match_weights_neg.detach().float()
    s_neg = soft_min_validity(z_neg, kappa=kappa, valid_mask=valid_neg, step_offset=step_offset)

    margin = s_pos - s_neg
    pair_l = F.softplus(-float(beta) * margin)

    anchor_l = z_neg.float().sum() * 0.0
    match_sum_val = 0.0
    if match_weights_neg is not None and match_anchor_weight > 0.0:
        mw = match_weights_neg.detach().float()
        if valid_neg is not None:
            mw = mw * valid_neg.to(dtype=torch.float32, device=mw.device)
        m_sum = mw.sum()
        match_sum_val = float(m_sum.item())
        if match_sum_val > 1e-6:
            anchor_l = (mw * F.softplus(-z_neg.float())).sum() / (m_sum + 1e-6)

    total = pair_l + float(match_anchor_weight) * anchor_l
    stats = {
        "pair_loss": float(pair_l.detach().item()),
        "anchor_loss": float(anchor_l.detach().item()),
        "margin": float(margin.detach().item()),
        "s_pos": float(s_pos.detach().item()),
        "s_neg": float(s_neg.detach().item()),
        "pair_acc": float(margin.detach().item() > 0.0),
        "match_sum": match_sum_val,
    }
    return total, stats


def compute_pair_step_grads(
    z_pos_detached: torch.Tensor,
    z_neg_detached: torch.Tensor,
    *,
    kappa: float = 1.0,
    beta: float = 1.0,
    valid_pos: torch.Tensor | None = None,
    valid_neg: torch.Tensor | None = None,
    match_weights_neg: torch.Tensor | None = None,
    gamma_div: float = 0.0,
    match_anchor_weight: float = 0.0,
    loss_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute exact d(loss_scale * L_pair)/dz_pos and d(loss_scale * L_pair)/dz_neg for 2-phase backprop."""
    zp = z_pos_detached.detach().float().requires_grad_(True)
    zn = z_neg_detached.detach().float().requires_grad_(True)
    total, stats = pairwise_softmin_loss(
        zp,
        zn,
        kappa=kappa,
        beta=beta,
        valid_pos=valid_pos,
        valid_neg=valid_neg,
        match_weights_neg=match_weights_neg,
        gamma_div=gamma_div,
        match_anchor_weight=match_anchor_weight,
    )
    scaled = total * float(loss_scale)
    g_pos, g_neg = torch.autograd.grad(scaled, (zp, zn))
    return g_pos.detach(), g_neg.detach(), stats


# ==================== Checkpoint I/O (LoRA + StepValueHead) ====================


def save_step_value_ckpt(
    model: nn.Module,
    head: StepValueHead,
    adapter_name: str,
    path: Path,
    metadata: dict | None = None,
) -> None:
    """Save LoRA adapter weights + StepValueHead state dict in one compact checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    payload = {
        "adapter_name": adapter_name,
        "state_dict": get_adapter_state_dict(model, adapter_name),
        "head_state_dict": head_state,
        "head_hidden_size": head.hidden_size,
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_step_value_ckpt(
    model: nn.Module,
    head: StepValueHead,
    adapter_name: str,
    path: Path,
) -> dict:
    """Load saved LoRA adapter weights + StepValueHead weights into model and head."""
    meta = load_lora_adapter(model, adapter_name, path)
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    head.load_state_dict(payload["head_state_dict"])
    return meta


# ==================== Packed-CPU Gloo Multi-GPU Helpers ====================


def init_distributed() -> tuple[int, int, int, torch.device]:
    """Initialize torch.distributed using gloo over loopback (immune to NCCL P2P hangs)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        dist.init_process_group(backend="gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def broadcast_params_cpu(params: list[torch.nn.Parameter], world_size: int) -> None:
    """Broadcast initial trainable parameters from rank 0 via one packed CPU buffer."""
    if world_size <= 1 or not params:
        return
    flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in params], dim=0)
    dist.broadcast(flat, src=0)
    offset = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype))
        offset += n


def sync_gradients_cpu(params: list[torch.nn.Parameter], world_size: int) -> None:
    """Average gradients across ranks synchronously via one packed CPU gloo all_reduce."""
    if world_size <= 1:
        return
    # Always include every parameter in fixed order (zero-filling None grads) so every rank packs identically
    chunks = [
        (p.grad.detach().float().cpu().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), dtype=torch.float32))
        for p in params
    ]
    flat = torch.cat(chunks, dim=0)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(float(world_size))
    offset = 0
    for p in params:
        n = p.numel()
        g_slice = flat[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype)
        if p.grad is None:
            p.grad = g_slice.clone()
        else:
            p.grad.copy_(g_slice)
        offset += n


# ==================== Deterministic Data Splits & Readouts ====================


def build_prm800k_train_and_pairs(
    train_rows: Sequence[dict],
) -> tuple[list[dict], list[tuple[dict, dict]], tuple[float, float]]:
    """Build deterministic PRM800K train list, within-task mixed (pos, neg) pairs, and class weights."""
    rows = sorted(train_rows, key=lambda r: str(r["id"]))
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(r)

    pairs: list[tuple[dict, dict]] = []
    for tid in sorted(by_task.keys()):
        trs = sorted(by_task[tid], key=lambda x: str(x["id"]))
        pos_t = [r for r in trs if int(r["outcome_y"]) == 1]
        neg_t = [r for r in trs if int(r["outcome_y"]) == 0]
        if pos_t and neg_t:
            for p in pos_t:
                for n in neg_t:
                    pairs.append((p, n))

    y_arr = np.array([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    w_pos, w_neg = outcome_class_weights(y_arr)
    return rows, pairs, (float(w_pos), float(w_neg))


def build_combined_train_and_pairs(
    named_splits: Sequence[tuple[str, Sequence[dict]]],
) -> tuple[list[dict], list[tuple[dict, dict]], tuple[float, float]]:
    """Combine one or more datasets with dataset-scoped task IDs to avoid task_id collisions."""
    combined_rows: list[dict] = []
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for ds_name, src_rows in named_splits:
        for r in sorted(src_rows, key=lambda x: str(x["id"])):
            rec = dict(r)
            rec["source_dataset"] = ds_name
            rec["scoped_id"] = f"{ds_name}::{r['id']}"
            rec["scoped_task_id"] = f"{ds_name}::{r['task_id']}"
            combined_rows.append(rec)
            by_task[rec["scoped_task_id"]].append(rec)

    pairs: list[tuple[dict, dict]] = []
    for tid in sorted(by_task.keys()):
        trs = sorted(by_task[tid], key=lambda x: str(x["scoped_id"]))
        pos_t = [r for r in trs if int(r["outcome_y"]) == 1]
        neg_t = [r for r in trs if int(r["outcome_y"]) == 0]
        if pos_t and neg_t:
            for p in pos_t:
                for n in neg_t:
                    pairs.append((p, n))

    y_arr = np.array([int(r["outcome_y"]) for r in combined_rows], dtype=np.int64)
    w_pos, w_neg = outcome_class_weights(y_arr)
    return combined_rows, pairs, (float(w_pos), float(w_neg))


def load_c005_eval_datasets(
    cfg: dict,
    smoke: bool,
    smoke_eval_n: int = 16,
    include_actprm_val: bool = False,
) -> dict[str, list[dict]]:
    """Load the locked C005 evaluation splits (PRM800K val/test + ProcessBench + ActPRM test [+ optional ActPRM val])."""

    def _read(path: Path) -> list[dict]:
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    prm_rows = _read(Path(by_id["prm800k_auto_outcome_1500x8_v1"]["splits_file"]))
    pb_rows = _read(Path(by_id["processbench_v1"]["splits_file"]))
    act_rows = _read(Path(by_id["actprm_auto_outcome_k2_v1"]["splits_file"]))

    datasets = {
        "prm800k_val": [r for r in prm_rows if r["split"] == "val"],
        "prm800k_test": [r for r in prm_rows if r["split"] == "test"],
        "processbench_test": pb_rows,
        "actprm_test": [r for r in act_rows if r["split"] == "test"],
    }
    if include_actprm_val:
        datasets["actprm_val"] = [r for r in act_rows if r["split"] == "val"]
    if smoke:
        for name, rows in list(datasets.items()):
            if name == "processbench_test":
                chosen = []
                for sub in ("gsm8k", "math", "olympiadbench", "omnimath"):
                    s_err = [r for r in rows if r["subset"] == sub and r["has_error"]][:2]
                    s_cor = [r for r in rows if r["subset"] == sub and not r["has_error"]][:2]
                    chosen.extend(s_err + s_cor)
                datasets[name] = chosen
            else:
                pos = [r for r in rows if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
                neg = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0][
                    : smoke_eval_n // 2
                ]
                datasets[name] = pos + neg
    return datasets


def compute_step_value_readouts(
    validity_logits: np.ndarray,
    step_tok_lens: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Compute locked primary readout (first_error_post) and diagnostic readouts from validity logits z_t."""
    z = np.asarray(validity_logits, dtype=np.float64)
    lens = np.asarray(step_tok_lens, dtype=np.float64)
    # Stable logsigmoid(x) = -logaddexp(0, -x)
    log_p = -np.logaddexp(0.0, -z)
    log_1mp = -np.logaddexp(0.0, z)
    cum_before = np.cumsum(log_p) - log_p
    log_post = log_1mp + cum_before
    # Trajectory error scores (higher = more likely erroneous)
    traj_err_surv = float(np.sum(-log_p))  # -log P(Y=1 | tau) >= 0
    traj_err_max = float(np.max(-z)) if len(z) > 0 else 0.0
    return {
        "first_error_post": log_post,  # primary locked readout
        "neg_logit": -z,               # diagnostic: direct per-step error score (monotonic with hazard 1 - p_t)
        "step_tok_lens": lens,         # zero-model length control
        "traj_err_surv": traj_err_surv,
        "traj_err_max": traj_err_max,
    }


def step_logit_diagnostics(rows: Sequence[dict], scored: dict[str, dict], is_pb: bool = False) -> dict[str, float]:
    """Diagnostic mean validity logits on passing, pre-error, first-error, and post-error steps."""
    pre_z, err_z, post_z, pass_z = [], [], [], []
    for r in rows:
        z = np.asarray(scored[str(r["id"])]["validity_logits"], dtype=np.float64)
        fe = int(r["first_error_step"])
        is_err = bool(r.get("has_error", False)) if is_pb else (int(r["outcome_y"]) == 0)
        if not is_err:
            pass_z.extend(z.tolist())
        elif fe >= 0:
            if fe > 0:
                pre_z.extend(z[:fe].tolist())
            if fe < len(z):
                err_z.append(float(z[fe]))
            if fe + 1 < len(z):
                post_z.extend(z[fe + 1 :].tolist())
    return {
        "mean_z_pass": float(np.mean(pass_z)) if pass_z else float("nan"),
        "mean_z_pre": float(np.mean(pre_z)) if pre_z else float("nan"),
        "mean_z_err": float(np.mean(err_z)) if err_z else float("nan"),
        "mean_z_post": float(np.mean(post_z)) if post_z else float("nan"),
        "z_gap_pre_minus_err": (float(np.mean(pre_z)) - float(np.mean(err_z))) if (pre_z and err_z) else float("nan"),
    }


def eval_failed_split_scores(rows: Sequence[dict], scored: dict[str, dict]) -> dict:
    """Evaluate locked localization metrics (all/early + p_hat=0 vs mixed) on a failed split."""
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(int(r["outcome_y"]))
    task_mixed = {tid: (0 < sum(ys) < len(ys)) for tid, ys in by_task.items()}

    fail_rows = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    fe = np.array([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in fail_rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    mixed_flags = np.array([task_mixed[str(r["task_id"])] for r in fail_rows], dtype=bool)

    readouts_all: dict[str, list[np.ndarray]] = {"first_error_post": [], "neg_logit": [], "step_tok_lens": []}
    for r in fail_rows:
        sr = scored[str(r["id"])]
        ro = compute_step_value_readouts(np.asarray(sr["validity_logits"]), np.asarray(sr["step_tok_lens"]))
        for k in readouts_all:
            readouts_all[k].append(np.asarray(ro[k], dtype=np.float64))

    out: dict = {
        "n_total": len(rows),
        "n_failed_labeled": len(fail_rows),
        "diagnostics": step_logit_diagnostics(rows, scored, is_pb=False),
    }
    for rname, sc_list in readouts_all.items():
        res = eval_scores_all_and_early(sc_list, fe, lens, ems)
        strata = {}
        for sname, mask in (("p_hat_0", ~mixed_flags), ("mixed", mixed_flags)):
            idx = np.where(mask)[0]
            if len(idx) > 0:
                strata[sname] = eval_scores_all_and_early(
                    [sc_list[i] for i in idx], fe[idx], lens[idx], [ems[i] for i in idx]
                )
        out[rname] = {"overall": res, "strata": strata}
    return out


def evaluate_validity_scores(
    datasets: dict[str, list[dict]],
    scored_by_split: dict[str, dict[str, dict]],
    *,
    cal_split: str = "prm800k_val",
    w_pos: float = 1.0,
    w_neg: float = 1.0,
) -> dict:
    """Standardized C005 evaluation across external val calibration, PRM800K, ProcessBench, and ActPRM.

    Calibrates ProcessBench thresholds strictly on `cal_split` binary outcomes (zero step labels,
    zero ProcessBench tuning), reporting both Youden-J (primary, skew-invariant) and raw-F1.
    """
    val_rows = datasets[cal_split]
    val_y = np.array([int(r["outcome_y"]) for r in val_rows], dtype=np.int64)
    val_is_err = 1 - val_y
    val_surv_err, val_max_err = [], []
    for r in val_rows:
        sr = scored_by_split[cal_split][str(r["id"])]
        ro = compute_step_value_readouts(np.asarray(sr["validity_logits"]), np.asarray(sr["step_tok_lens"]))
        val_surv_err.append(float(ro["traj_err_surv"]))
        val_max_err.append(float(ro["traj_err_max"]))
    val_surv_arr = np.asarray(val_surv_err, dtype=np.float64)
    val_max_arr = np.asarray(val_max_err, dtype=np.float64)

    val_auroc_surv = float(binary_auroc(val_y, -val_surv_arr))
    val_auroc_max = float(binary_auroc(val_y, -val_max_arr))
    val_pop_nll = float(
        population_nll_from_log_p_pass(
            torch.tensor(-val_surv_arr, dtype=torch.float32),
            torch.tensor(val_y, dtype=torch.float32),
            w_pos=w_pos,
            w_neg=w_neg,
        )
        .mean()
        .item()
    )
    thr_surv_youden = calibrate_youden_threshold(val_surv_arr, val_is_err)
    thr_max_youden = calibrate_youden_threshold(val_max_arr, val_is_err)
    thr_surv_rawf1 = calibrate_error_threshold(val_surv_arr, val_is_err)
    thr_max_rawf1 = calibrate_error_threshold(val_max_arr, val_is_err)

    pb_rows = datasets["processbench_test"]
    pb_sc = scored_by_split["processbench_test"]
    pb_post, pb_negz, pb_lens, pb_surv_err, pb_max_err = [], [], [], [], []
    for r in pb_rows:
        sr = pb_sc[str(r["id"])]
        ro = compute_step_value_readouts(np.asarray(sr["validity_logits"]), np.asarray(sr["step_tok_lens"]))
        pb_post.append(np.asarray(ro["first_error_post"], dtype=np.float64))
        pb_negz.append(np.asarray(ro["neg_logit"], dtype=np.float64))
        pb_lens.append(np.asarray(ro["step_tok_lens"], dtype=np.float64))
        pb_surv_err.append(float(ro["traj_err_surv"]))
        pb_max_err.append(float(ro["traj_err_max"]))

    pb_eval = {
        "n_total": len(pb_rows),
        "diagnostics": step_logit_diagnostics(pb_rows, pb_sc, is_pb=True),
        "localization": {
            "first_error_post": eval_processbench_localization(pb_rows, pb_post),
            "neg_logit": eval_processbench_localization(pb_rows, pb_negz),
            "step_tok_lens": eval_processbench_localization(pb_rows, pb_lens),
        },
        "f1_surv_youden": eval_processbench_f1(
            pb_rows, pb_post, threshold=thr_surv_youden, traj_scores=pb_surv_err, mode="argmax_if_above"
        ),
        "f1_max_youden": eval_processbench_f1(
            pb_rows, pb_post, threshold=thr_max_youden, traj_scores=pb_max_err, mode="argmax_if_above"
        ),
        "f1_surv_rawf1": eval_processbench_f1(
            pb_rows, pb_post, threshold=thr_surv_rawf1, traj_scores=pb_surv_err, mode="argmax_if_above"
        ),
        "f1_max_rawf1": eval_processbench_f1(
            pb_rows, pb_post, threshold=thr_max_rawf1, traj_scores=pb_max_err, mode="argmax_if_above"
        ),
    }

    return {
        "cal_split": cal_split,
        "val": {
            "n_total": len(val_rows),
            "val_outcome_auroc_surv": val_auroc_surv,
            "val_outcome_auroc_max": val_auroc_max,
            "val_pop_nll": val_pop_nll,
            "thr_surv_youden": thr_surv_youden,
            "thr_max_youden": thr_max_youden,
            "thr_surv_rawf1": thr_surv_rawf1,
            "thr_max_rawf1": thr_max_rawf1,
        },
        "prm800k_test": eval_failed_split_scores(datasets["prm800k_test"], scored_by_split["prm800k_test"]),
        "processbench_test": pb_eval,
        "actprm_test": eval_failed_split_scores(datasets["actprm_test"], scored_by_split["actprm_test"]),
    }


def load_sharded_validity_scores(
    scores_dir: Path,
    split_name: str,
    expected_ids: set[str],
) -> dict[str, dict]:
    """Load sharded JSONL validity scores and verify exact expected ID coverage."""
    by_id: dict[str, dict] = {}
    for p in sorted(scores_dir.glob(f"{split_name}_shard*.jsonl")):
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                by_id[str(row["id"])] = row
    missing = expected_ids - set(by_id.keys())
    if missing:
        raise RuntimeError(f"{scores_dir}/{split_name}: missing {len(missing)}/{len(expected_ids)} traces")
    return by_id


@torch.no_grad()
def score_step_value_ckpt_shard(
    *,
    model: nn.Module,
    head: StepValueHead,
    tok,
    ckpt_path: Path,
    datasets: dict[str, list[dict]],
    out_scores_dir: Path,
    shard_idx: int,
    num_shards: int,
    max_seq_len: int,
    device: torch.device,
    adapter_name: str = "step",
    max_eval_tokens: int = 8192,
    max_eval_bs: int = 16,
) -> None:
    """Score one GPU shard of every dataset split with a saved StepValueHead + LoRA checkpoint (resumable)."""
    load_step_value_ckpt(model, head, adapter_name, ckpt_path)
    set_active_adapter(model, adapter_name, trainable=False)
    model.eval()
    head.eval()
    out_scores_dir.mkdir(parents=True, exist_ok=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    for split_name, rows in datasets.items():
        shard_rows = [r for i, r in enumerate(rows) if (i % num_shards) == shard_idx]
        out_path = out_scores_dir / f"{split_name}_shard{shard_idx}.jsonl"
        done: set[str] = set()
        if out_path.exists():
            with out_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        done.add(str(json.loads(line)["id"]))
                    except json.JSONDecodeError:
                        continue
        todo = [r for r in shard_rows if str(r["id"]) not in done]
        if not todo:
            continue
        encs = [
            format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False)
            for r in todo
        ]
        batches = pack_encoded_batches(encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs)
        with out_path.open("a", encoding="utf-8") as fout:
            for b_idx in batches:
                b_res = extract_batch_step_hidden(
                    model, [encs[i] for i in b_idx], device, pad_token_id=int(pad_id)
                )
                for idx_in_todo, (_, s_hid, s_valid) in zip(b_idx, b_res):
                    r = todo[idx_in_todo]
                    enc = encs[idx_in_todo]
                    z = head(s_hid).detach().cpu().numpy().tolist()
                    rec_out = {
                        "id": str(r["id"]),
                        "validity_logits": [float(v) for v in z],
                        "step_valid": list(s_valid),
                        "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
                    }
                    fout.write(json.dumps(rec_out) + "\n")
            fout.flush()
