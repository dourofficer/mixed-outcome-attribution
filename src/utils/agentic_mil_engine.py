"""Shared C009 agentic MIL training, step-pooling, symmetric aggregator/ABMIL, and fair evaluation engine.

Inputs
    arm_cfg         AgenticArmConfig naming curation_path, pooling_mode, objective, kappa, topk,
                    pairwise_bt_weight, warm_start_ckpt, optimization hyperparams, and seed
    val_rows        canonical held-out Mixed validation records (val_mixed.jsonl)
    eval_splits     dict of aligned OOD eval records (who_and_when_hc, traceelephant_m1_gaia,
                    traceelephant_m1_ab, mp_bench_m1_gaia)

Outputs
    TokenAttentionPool          lightweight gated token-level attention pooling inside each step span
    GatedABMILHead              Ilse et al. (2018) gated attention-based MIL head yielding both bag logit,
                                additive step validity logits z_t, and step attention weights a_t
    pool_trace_step_hidden      extracts per-step hidden states under 7 pooling modes (last_token, mean_all,
                                action_only_mean, action_only_last, action_status_mean,
                                action_plus_step_last, learned_token_attn)
    compute_agentic_readouts_v2 parameter-free local onset & global readouts (prob_drop, first_error_post,
                                first_thresh_05, logit_drop, neg_logit, plus ABMIL attention readouts)
    run_single_gpu_agentic_arm  complete 1-GPU training + held-out val checkpoint selection + OOD eval +
                                per-agent / anti-drift diagnostics with decoupled LoRA/head grad clipping
"""

from __future__ import annotations

import collections
import dataclasses
from dataclasses import dataclass
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.agentic_m3 import (
    build_balanced_paired_batches,
    eval_topk_hit,
)
from src.utils.agentic_v2 import AgenticEncodedTrace, format_and_encode_agentic_v2
from src.utils.gen_ab_lora import (
    LoRALinear,
    get_adapter_state_dict,
    inject_lora,
    load_lora_adapter,
    set_active_adapter,
)
from src.utils.mil_bottomk import sym_botk_mean_pool, sym_botk_softmin_pool
from src.utils.mil_objectives import softmin_lse_pool
from src.utils.mil_train_eval import patch_triton_hopper_workaround
from src.utils.outcome_core import binary_auroc
from src.utils.step_value_lora import StepValueHead, get_backbone


VALID_POOLING_MODES = (
    "last_token",
    "mean_all",
    "action_only_mean",
    "action_only_last",
    "action_status_mean",
    "action_plus_step_last",
    "learned_token_attn",
)

VALID_OBJECTIVES = (
    "mean",
    "softmin",
    "sym_botk_softmin",
    "sym_botk_mean",
    "sym_botk_frac_mean",
    "abmil_gated",
)

STANDARD_READOUTS = (
    "prob_drop",
    "prob_drop_med0",
    "first_error_post",
    "first_thresh_05",
    "logit_drop",
    "neg_logit",
)


@dataclass(frozen=True)
class AgenticArmConfig:
    name: str
    train_file: str
    pooling_mode: str = "last_token"
    objective: str = "softmin"
    kappa: float = 1.0
    topk: int = 3
    topk_frac: float = 0.0
    pairwise_bt_weight: float = 0.0
    prefix_horizon_bt: bool = False
    prefix_horizon_trim_last: bool = False
    mask_last_step_in_train_pool: bool = False
    logit_l2_weight: float = 0.0
    pass_var_weight: float = 0.0
    warm_start_ckpt: str | None = None
    drop_leading_user_step: bool = True
    drop_final_answer_turn: bool = False
    use_canonical_agents: bool = True
    strip_terminate: bool = True
    num_epochs: int = 2
    batch_size: int = 16
    lr_lora: float = 2e-5
    lr_head: float = 1e-4
    weight_decay: float = 0.05
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    max_seq_len: int = 16384
    eval_max_seq_len: int = 32768
    obs_max_tokens: int = 512
    reason_max_tokens: int = 1024
    head_ratio: float = 0.6
    eval_every_steps: int = 0  # 0 -> evaluate at half-epoch and every full epoch
    adaptive_grad_ckpt: bool = True  # zero-math-change selective layer GC on >=70GB GPUs (H100)
    skip_ep0_ood_eval: bool = False  # skip redundant OOD re-scoring of shared warm-start ckpt_ep0
    seed: int = 20261218


class TokenAttentionPool(nn.Module):
    """Lightweight gated token-level attention pool over hidden states within each step span.

    Initialized near zero projection so softmax starts at uniform mean pooling over step tokens.
    """

    def __init__(self, hidden_size: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(hidden_size), dtype=torch.float32)
        self.v_proj = nn.Linear(int(hidden_size), int(attn_dim), dtype=torch.float32)
        self.u_proj = nn.Linear(int(hidden_size), int(attn_dim), dtype=torch.float32)
        self.w_proj = nn.Linear(int(attn_dim), 1, bias=False, dtype=torch.float32)
        nn.init.normal_(self.v_proj.weight, std=0.02)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.normal_(self.u_proj.weight, std=0.02)
        nn.init.zeros_(self.u_proj.bias)
        nn.init.zeros_(self.w_proj.weight)

    def pool_span(self, h_span: torch.Tensor) -> torch.Tensor:
        """Pool [L_s, H] -> [H] float32 via gated attention."""
        hf = h_span.float()
        if hf.shape[0] == 1:
            return hf[0]
        hn = self.norm(hf)
        gate = torch.tanh(self.v_proj(hn)) * torch.sigmoid(self.u_proj(hn))
        scores = self.w_proj(gate).squeeze(-1)  # [L_s]
        weights = torch.softmax(scores, dim=0)
        return torch.sum(weights.unsqueeze(-1) * hf, dim=0)


class GatedABMILHead(nn.Module):
    """Ilse et al. (2018) Gated Attention-Based MIL over step embeddings.

    By linearity of the bag classifier `S = w^T (sum_t a_t h_norm_t) + b = sum_t a_t (w^T h_norm_t + b)`,
    this head produces:
      - `bag_logit`: scalar bag pass logit trained with binary outcome BCE
      - `step_logits`: additive per-step validity logits `z_t = w^T h_norm_t + b`
      - `attn_weights`: normalized step attention weights `a_t` summing to 1 over valid steps
    """

    def __init__(self, hidden_size: int, attn_dim: int = 256, init_bias: float = 0.0) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.norm = nn.LayerNorm(self.hidden_size, dtype=torch.float32)
        self.v_proj = nn.Linear(self.hidden_size, int(attn_dim), dtype=torch.float32)
        self.u_proj = nn.Linear(self.hidden_size, int(attn_dim), dtype=torch.float32)
        self.w_attn = nn.Linear(int(attn_dim), 1, bias=False, dtype=torch.float32)
        self.proj = nn.Linear(self.hidden_size, 1, dtype=torch.float32)
        nn.init.normal_(self.v_proj.weight, std=0.02)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.normal_(self.u_proj.weight, std=0.02)
        nn.init.zeros_(self.u_proj.bias)
        nn.init.zeros_(self.w_attn.weight)
        nn.init.normal_(self.proj.weight, std=0.01)
        nn.init.constant_(self.proj.bias, float(init_bias))

    def forward_bag(
        self, step_hidden: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (bag_logit, step_logits [T], attn_weights [T])."""
        hn = self.norm(step_hidden.float())  # [T, H]
        step_logits = self.proj(hn).squeeze(-1)  # [T]
        gate = torch.tanh(self.v_proj(hn)) * torch.sigmoid(self.u_proj(hn))
        raw_a = self.w_attn(gate).squeeze(-1)  # [T]
        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.bool, device=hn.device)
            if bool(vm.any().item()):
                raw_a = raw_a.masked_fill(~vm, -1e9)
        attn = torch.softmax(raw_a, dim=0)
        bag_h = torch.sum(attn.unsqueeze(-1) * hn, dim=0)
        bag_logit = self.proj(bag_h).squeeze(-1)
        return bag_logit, step_logits, attn


def pool_hidden_from_sequence(
    h_seq: torch.Tensor,
    encoded: AgenticEncodedTrace,
    pooling_mode: str,
    token_pooler: TokenAttentionPool | None = None,
) -> tuple[torch.Tensor, list[bool]]:
    """Extract [T, H] step embeddings from sequence hidden states [L, H] under the requested pooling mode."""
    if pooling_mode not in VALID_POOLING_MODES:
        raise ValueError(f"Unknown pooling_mode={pooling_mode!r}; expected one of {VALID_POOLING_MODES}")

    seq_len = int(h_seq.shape[0])
    prompt_pos = min(max(0, encoded.prompt_len - 1), seq_len - 1)
    last_valid_h = h_seq[prompt_pos]

    step_vecs: list[torch.Tensor] = []
    step_valid: list[bool] = []

    for (s, e), (a_s, a_e), (st_s, st_e) in zip(
        encoded.step_spans, encoded.action_spans, encoded.action_status_spans
    ):
        s_c = min(max(0, s), seq_len)
        e_c = min(max(0, e), seq_len)
        if e_c <= s_c:
            step_vecs.append(last_valid_h)
            step_valid.append(False)
            continue

        as_c = min(max(s_c, a_s), e_c - 1)
        ae_c = min(max(as_c + 1, a_e), e_c)
        ss_c = min(max(s_c, st_s), e_c - 1)
        se_c = min(max(ss_c + 1, st_e), e_c)

        if pooling_mode == "last_token":
            vec = h_seq[e_c - 1]
        elif pooling_mode == "mean_all":
            vec = h_seq[s_c:e_c].float().mean(dim=0)
        elif pooling_mode == "action_only_mean":
            vec = h_seq[as_c:ae_c].float().mean(dim=0)
        elif pooling_mode == "action_only_last":
            vec = h_seq[ae_c - 1]
        elif pooling_mode == "action_status_mean":
            vec = h_seq[ss_c:se_c].float().mean(dim=0)
        elif pooling_mode == "action_plus_step_last":
            vec = 0.5 * (h_seq[as_c:ae_c].float().mean(dim=0) + h_seq[e_c - 1].float())
        elif pooling_mode == "learned_token_attn":
            if token_pooler is None:
                raise ValueError("learned_token_attn requires token_pooler module")
            vec = token_pooler.pool_span(h_seq[s_c:e_c])
        else:
            raise ValueError(f"Unhandled pooling_mode={pooling_mode!r}")

        step_vecs.append(vec)
        step_valid.append(True)
        last_valid_h = vec

    return torch.stack(step_vecs, dim=0), step_valid


def extract_trace_step_hidden_v2(
    model: nn.Module,
    encoded: AgenticEncodedTrace,
    device: torch.device,
    *,
    pooling_mode: str = "last_token",
    token_pooler: TokenAttentionPool | None = None,
) -> tuple[torch.Tensor, list[bool]]:
    """Run causal LM backbone (no lm_head) and pool step representations."""
    ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    backbone = get_backbone(model)
    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return pool_hidden_from_sequence(hidden[0], encoded, pooling_mode, token_pooler=token_pooler)


def _mask_last_valid(valid_mask: torch.Tensor) -> torch.Tensor:
    """Return a copy of valid_mask with its final True slot cleared (training-only terminal-pool masking)."""
    idx = torch.nonzero(valid_mask, as_tuple=False).flatten()
    if int(idx.numel()) <= 1:
        return valid_mask
    out = valid_mask.clone()
    out[int(idx[-1].item())] = False
    return out


def _first_h_valid_mask(mask: torch.Tensor, horizon: int) -> torch.Tensor:
    """Keep only the first `horizon` True entries in a 1D boolean mask (for symmetric prefix-horizon BT)."""
    if horizon <= 0:
        return mask
    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if idx.numel() <= horizon:
        return mask
    out = torch.zeros_like(mask)
    out[idx[:horizon]] = True
    return out


def pool_step_logits(
    z: torch.Tensor,
    *,
    objective: str,
    kappa: float = 1.0,
    topk: int = 3,
    topk_frac: float = 0.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pool step validity logits z_t into a scalar bag logit using a strictly symmetric MIL aggregator."""
    if objective == "mean":
        if valid_mask is not None:
            m = valid_mask.to(dtype=z.dtype)
            denom = m.sum().clamp_min(1.0)
            return (z * m).sum() / denom
        return z.mean()
    if objective == "softmin":
        return softmin_lse_pool(z, kappa=kappa, valid_mask=valid_mask)
    if objective == "sym_botk_softmin":
        return sym_botk_softmin_pool(z, k=topk, kappa=kappa, valid_mask=valid_mask)
    if objective == "sym_botk_mean":
        return sym_botk_mean_pool(z, k=topk, valid_mask=valid_mask)
    if objective == "sym_botk_frac_mean":
        n_valid = int(valid_mask.sum().item()) if valid_mask is not None else int(z.shape[0])
        frac = float(topk_frac) if float(topk_frac) > 0.0 else 0.20
        k_eff = min(max(1, n_valid), max(int(topk), int(round(n_valid * frac))))
        return sym_botk_mean_pool(z, k=k_eff, valid_mask=valid_mask)
    raise ValueError(f"Unhandled objective={objective!r}")


def forward_mil_bag(
    head: nn.Module,
    step_hidden: torch.Tensor,
    *,
    objective: str,
    kappa: float = 1.0,
    topk: int = 3,
    topk_frac: float = 0.0,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Compute label-free symmetric bag pass logit, step validity logits z_t, and optional ABMIL attn."""
    if objective not in VALID_OBJECTIVES:
        raise ValueError(f"Unknown objective={objective!r}; expected one of {VALID_OBJECTIVES}")
    if objective == "abmil_gated":
        if not isinstance(head, GatedABMILHead):
            raise TypeError("abmil_gated requires GatedABMILHead")
        bag_logit, step_logits, attn = head.forward_bag(step_hidden, valid_mask=valid_mask)
        return {"bag_logit": bag_logit, "step_logits": step_logits, "attn_weights": attn}

    z = head(step_hidden)
    bag_logit = pool_step_logits(
        z, objective=objective, kappa=kappa, topk=topk, topk_frac=topk_frac, valid_mask=valid_mask
    )
    return {"bag_logit": bag_logit, "step_logits": z, "attn_weights": None}


def compute_agentic_readouts_v2(
    validity_logits: Sequence[float] | np.ndarray,
    scoreable_mask: Sequence[bool] | np.ndarray | None = None,
    *,
    attn_weights: Sequence[float] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute parameter-free local onset + global readouts strictly over scoreable steps.

    Readouts:
      - prob_drop:        p_{t-1} - p_t  (p_0 = 1.0)
      - first_error_post: log(1 - p_t) + sum_{s < t} log(p_s)
      - first_thresh_05:  local onset bonus for first crossing below p_t < 0.5 (smooth tie-break by -z_t)
      - logit_drop:       z_{t-1} - z_t  (z_0 = max(0, z_1) baseline)
      - neg_logit:        -z_t
      - abmil_attn / abmil_attn_err (only when attn_weights provided)
    """
    z = np.asarray(validity_logits, dtype=np.float64)
    n = len(z)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return {k: empty for k in STANDARD_READOUTS}

    if scoreable_mask is None:
        mask = np.ones(n, dtype=bool)
    else:
        mask = np.asarray(scoreable_mask, dtype=bool)
        if len(mask) != n or not np.any(mask):
            mask = np.ones(n, dtype=bool)

    z_s = z[mask]
    log_p = -np.logaddexp(0.0, -z_s)
    log_1mp = -np.logaddexp(0.0, z_s)
    p = np.exp(log_p)
    p_prev = np.concatenate(([1.0], p[:-1]))
    pd_s = p_prev - p
    p_prev_med0 = np.concatenate(([float(np.median(p))], p[:-1]))
    pd_med0_s = p_prev_med0 - p

    cum_before = np.cumsum(log_p) - log_p
    fep_s = log_1mp + cum_before

    # Logit drop: drop relative to previous step (step 0 compared against neutral 0.0)
    z_prev = np.concatenate(([0.0], z_s[:-1]))
    ld_s = z_prev - z_s

    # First-threshold-0.5 onset: strictly ranks the FIRST step with z_t < 0 highest,
    # followed by other crossings in chronological order, then -z_t fallback if all z_t >= 0.
    neg_s = -z_s
    t_len = len(z_s)
    ft05_s = neg_s.copy()
    below = np.flatnonzero(z_s < 0.0)
    if len(below) > 0:
        for rank_idx, pos in enumerate(below):
            ft05_s[pos] = 1000.0 - float(rank_idx) + 1e-3 * float(neg_s[pos])

    raw_map: dict[str, np.ndarray] = {
        "prob_drop": pd_s,
        "prob_drop_med0": pd_med0_s,
        "first_error_post": fep_s,
        "first_thresh_05": ft05_s,
        "logit_drop": ld_s,
        "neg_logit": neg_s,
    }
    if attn_weights is not None:
        a = np.asarray(attn_weights, dtype=np.float64)
        if len(a) == n:
            a_s = a[mask]
            raw_map["abmil_attn"] = a_s
            raw_map["abmil_attn_err"] = a_s * (1.0 - p)

    out: dict[str, np.ndarray] = {}
    for name, vals in raw_map.items():
        full = np.full(n, -np.inf, dtype=np.float64)
        full[mask] = vals
        out[name] = full
    return out


def scatter_encoded_scores_to_full_trace(
    encoded_vals: Sequence[float],
    orig_step_indices: Sequence[int],
    n_orig_steps: int,
    *,
    fill_value: float = 0.0,
) -> list[float]:
    """Map scores from encoded steps (e.g., after dropping leading user step 0) back to raw step indices."""
    full = [float(fill_value)] * int(n_orig_steps)
    for val, orig_idx in zip(encoded_vals, orig_step_indices):
        if 0 <= int(orig_idx) < int(n_orig_steps):
            full[int(orig_idx)] = float(val)
    return full


def _set_adaptive_grad_ckpt(layers: Sequence[nn.Module] | None, active_tokens: int, *, enabled: bool) -> None:
    """Zero-math-change adaptive layer gradient checkpointing sized conservatively (<58GB / 80GB H100)."""
    if not layers:
        return
    if not enabled or active_tokens > 8600:
        for lyr in layers:
            lyr.gradient_checkpointing = True
    elif active_tokens > 6800:
        for idx, lyr in enumerate(layers):
            lyr.gradient_checkpointing = (idx % 3 != 0)
    elif active_tokens > 4200:
        for idx, lyr in enumerate(layers):
            lyr.gradient_checkpointing = (idx % 2 == 0)
    else:
        for lyr in layers:
            lyr.gradient_checkpointing = False


def _get_hidden_size(model: nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError("Cannot determine hidden_size from model config")


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


def _lora_b_mean_norm(model: nn.Module, adapter_name: str) -> float:
    norms = [
        float(m.lora_B[adapter_name].weight.detach().float().norm().item())
        for m in model.modules()
        if isinstance(m, LoRALinear) and adapter_name in m.lora_B
    ]
    return float(np.mean(norms)) if norms else 0.0


def _step_reg_loss(
    step_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    is_pass: bool,
    logit_l2_weight: float = 0.0,
    pass_var_weight: float = 0.0,
) -> torch.Tensor:
    """Outcome-only step-logit calibration regularizers:
    - logit_l2_weight: prevents interior logit inflation (+3..+5) that saturates sigmoid in prob_drop.
    - pass_var_weight: applied strictly to y=1 passing traces to flatten cross-role handoff sawtooths.
    """
    reg = step_logits.new_zeros(())
    if float(logit_l2_weight) <= 0.0 and (not is_pass or float(pass_var_weight) <= 0.0):
        return reg
    valid_z = step_logits[valid_mask] if bool(valid_mask.any().item()) else step_logits
    if valid_z.numel() == 0:
        return reg
    if float(logit_l2_weight) > 0.0:
        reg = reg + float(logit_l2_weight) * (valid_z.float() ** 2).mean()
    if is_pass and float(pass_var_weight) > 0.0 and valid_z.numel() >= 2:
        reg = reg + float(pass_var_weight) * valid_z.float().var(unbiased=False)
    return reg


def clip_decoupled_grads(
    lora_params: Sequence[nn.Parameter],
    head_params: Sequence[nn.Parameter],
    max_grad_norm: float,
) -> tuple[float, float]:
    """Clip LoRA and head/pooler parameter groups independently so head norm never starves LoRA."""
    gn_lora = float(torch.nn.utils.clip_grad_norm_(list(lora_params), float(max_grad_norm)).item()) if lora_params else 0.0
    gn_head = float(torch.nn.utils.clip_grad_norm_(list(head_params), float(max_grad_norm)).item()) if head_params else 0.0
    return gn_lora, gn_head


def save_c009_ckpt(
    model: nn.Module,
    head: nn.Module,
    token_pooler: TokenAttentionPool | None,
    adapter_name: str,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "adapter_name": adapter_name,
        "state_dict": get_adapter_state_dict(model, adapter_name),
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "token_pooler_state_dict": (
            {k: v.detach().cpu().clone() for k, v in token_pooler.state_dict().items()}
            if token_pooler is not None
            else None
        ),
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_c009_ckpt(
    model: nn.Module,
    head: nn.Module,
    token_pooler: TokenAttentionPool | None,
    adapter_name: str,
    path: Path,
    *,
    strict_head: bool = True,
) -> dict[str, Any]:
    meta = load_lora_adapter(model, adapter_name, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if strict_head:
        head.load_state_dict(ckpt["head_state_dict"])
    else:
        # Warm-starting GatedABMILHead from C005 StepValueHead transfers norm + proj cleanly.
        head.load_state_dict(ckpt["head_state_dict"], strict=False)
    if token_pooler is not None and ckpt.get("token_pooler_state_dict") is not None:
        token_pooler.load_state_dict(ckpt["token_pooler_state_dict"])
    return meta


@torch.no_grad()
def score_encoded_split(
    model: nn.Module,
    head: nn.Module,
    token_pooler: TokenAttentionPool | None,
    rows: Sequence[dict[str, Any]],
    encoded_list: Sequence[AgenticEncodedTrace],
    device: torch.device,
    *,
    pooling_mode: str,
    objective: str,
    kappa: float,
    topk: int,
    topk_frac: float = 0.0,
    desc: str = "Scoring",
) -> list[dict[str, Any]]:
    """Score every trajectory in a split and return per-trace dicts with full-length z_t and bag_logit."""
    model.eval()
    head.eval()
    if token_pooler is not None:
        token_pooler.eval()

    scored: list[dict[str, Any]] = []
    for r, enc in tqdm(zip(rows, encoded_list), total=len(rows), desc=desc, leave=False):
        step_h, step_valid = extract_trace_step_hidden_v2(
            model, enc, device, pooling_mode=pooling_mode, token_pooler=token_pooler
        )
        valid_t = torch.tensor(
            [bool(v and sc) for v, sc in zip(step_valid, enc.scoreable_mask)],
            dtype=torch.bool,
            device=device,
        )
        out = forward_mil_bag(
            head, step_h, objective=objective, kappa=kappa, topk=topk, topk_frac=topk_frac, valid_mask=valid_t
        )
        z_enc = out["step_logits"].detach().float().cpu().tolist()
        bag_logit = float(out["bag_logit"].detach().float().item())
        z_full = scatter_encoded_scores_to_full_trace(z_enc, enc.orig_step_indices, int(r["n_steps"]), fill_value=0.0)

        attn_full: list[float] | None = None
        if out["attn_weights"] is not None:
            a_enc = out["attn_weights"].detach().float().cpu().tolist()
            attn_full = scatter_encoded_scores_to_full_trace(
                a_enc, enc.orig_step_indices, int(r["n_steps"]), fill_value=0.0
            )

        # When drop_final_answer_turn=True, mask the dropped final turn out of val_mixed scoreable_mask too
        # so val_mixed metrics and checkpoint selection strictly measure interior execution localization.
        kept_orig = set(enc.orig_step_indices)
        eff_mask = [bool(m and (i in kept_orig)) for i, m in enumerate(r["scoreable_mask"])]
        rec: dict[str, Any] = {
            "id": r["id"],
            "task_id": r["task_id"],
            "source": r["source"],
            "outcome_y": int(r["outcome_y"]),
            "bag_logit": bag_logit,
            "step_logits": z_full,
            "scoreable_mask": eff_mask,
            "truncated": bool(enc.truncated),
            "n_tokens": len(enc.input_ids),
        }
        if attn_full is not None:
            rec["attn_weights"] = attn_full
        if "target_steps" in r:
            rec["target_steps"] = list(r["target_steps"])
        if "target_steps_maj2" in r:
            rec["target_steps_maj2"] = list(r["target_steps_maj2"])
        if "target_steps_union" in r:
            rec["target_steps_union"] = list(r["target_steps_union"])
        if "mistake_agent" in r:
            rec["mistake_agent"] = r["mistake_agent"]
        scored.append(rec)
    return scored


def evaluate_val_mixed(scored_val: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute fair label-free validation & anti-drift diagnostics on held-out val_mixed."""
    y_true = [int(r["outcome_y"]) for r in scored_val]
    bag_logits = [float(r["bag_logit"]) for r in scored_val]
    auroc = float(binary_auroc(np.asarray(y_true, dtype=np.int64), np.asarray(bag_logits, dtype=np.float64)))

    # Binary cross-entropy on bag logits
    bce_vals: list[float] = []
    for y, s in zip(y_true, bag_logits):
        # numerically stable BCE with logits
        bce_vals.append(max(s, 0.0) - s * y + math.log1p(math.exp(-abs(s))))
    val_bce = float(np.mean(bce_vals)) if bce_vals else float("nan")

    # Same-task mixed-pair accuracy: P(S(pass) > S(fail))
    by_t: dict[str, tuple[list[float], list[float]]] = collections.defaultdict(lambda: ([], []))
    for r in scored_val:
        if int(r["outcome_y"]) == 1:
            by_t[r["task_id"]][0].append(float(r["bag_logit"]))
        else:
            by_t[r["task_id"]][1].append(float(r["bag_logit"]))
    pair_hits: list[float] = []
    pair_gaps: list[float] = []
    for ps, fs in by_t.values():
        for sp in ps:
            for sf in fs:
                pair_hits.append(1.0 if sp > sf else (0.5 if sp == sf else 0.0))
                pair_gaps.append(sp - sf)
    pair_acc = float(np.mean(pair_hits)) if pair_hits else float("nan")
    pair_gap = float(np.mean(pair_gaps)) if pair_gaps else float("nan")

    # Anti-collapse & anti-drift diagnostics
    pos_fp_steps: list[float] = []
    pos_min_zs: list[float] = []
    int_minus_last: list[float] = []
    fail_min_relpos: list[float] = []
    for r in scored_val:
        z_s = [float(z) for z, m in zip(r["step_logits"], r["scoreable_mask"]) if m]
        if not z_s:
            continue
        if int(r["outcome_y"]) == 1:
            pos_fp_steps.extend(1.0 if z < 0.0 else 0.0 for z in z_s)
            pos_min_zs.append(min(z_s))
        else:
            min_idx = int(np.argmin(z_s))
            if len(z_s) > 1:
                fail_min_relpos.append(min_idx / float(len(z_s) - 1))
        if len(z_s) >= 3:
            int_minus_last.append(float(np.mean(z_s[:-1]) - z_s[-1]))

    composite = 0.5 * auroc + 0.5 * (pair_acc if math.isfinite(pair_acc) else auroc)
    return {
        "n_val": float(len(scored_val)),
        "val_auroc": round(auroc, 5),
        "val_pair_acc": round(pair_acc, 5) if math.isfinite(pair_acc) else float("nan"),
        "val_composite": round(composite, 5),
        "val_bce": round(val_bce, 5),
        "val_pair_gap": round(pair_gap, 4) if math.isfinite(pair_gap) else float("nan"),
        "pos_fp": round(float(np.mean(pos_fp_steps)), 4) if pos_fp_steps else float("nan"),
        "pos_min_z_med": round(float(np.median(pos_min_zs)), 4) if pos_min_zs else float("nan"),
        "interior_minus_last_z": round(float(np.mean(int_minus_last)), 4) if int_minus_last else float("nan"),
        "fail_min_relpos_mean": round(float(np.mean(fail_min_relpos)), 4) if fail_min_relpos else float("nan"),
    }


def evaluate_ood_benchmarks(
    scored_by_split: dict[str, list[dict[str, Any]]],
    raw_by_split: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Evaluate all 4 OOD benchmarks + pooled TE-M1 across all readouts and per-agent slices."""
    splits_to_eval: dict[str, tuple[list[dict[str, Any]], str]] = {
        "who_and_when_hc": (scored_by_split["who_and_when_hc"], "target_steps"),
        "traceelephant_m1_gaia": (scored_by_split["traceelephant_m1_gaia"], "target_steps"),
        "traceelephant_m1_ab": (scored_by_split["traceelephant_m1_ab"], "target_steps"),
        "traceelephant_m1_pooled": (
            scored_by_split["traceelephant_m1_gaia"] + scored_by_split["traceelephant_m1_ab"],
            "target_steps",
        ),
        "mp_bench_maj2": (scored_by_split["mp_bench_m1_gaia"], "target_steps_maj2"),
        "mp_bench_union": (scored_by_split["mp_bench_m1_gaia"], "target_steps_union"),
    }

    # Build optional lookup of step agents for per-mistake-agent Top-1 slicing
    step_agent_map: dict[str, list[str]] = {}
    if raw_by_split is not None:
        for rows in raw_by_split.values():
            for r in rows:
                step_agent_map[r["id"]] = [
                    "Orchestrator" if str(st.get("canonical_agent", st["agent"])).startswith("Orchestrator") else str(st.get("canonical_agent", st["agent"]))
                    for st in r["steps"]
                ]

    out: dict[str, Any] = {}
    for split_key, (rows, tkey) in splits_to_eval.items():
        if not rows:
            continue
        first_ro = compute_agentic_readouts_v2(
            rows[0]["step_logits"], rows[0]["scoreable_mask"], attn_weights=rows[0].get("attn_weights")
        )
        readout_names = list(first_ro.keys())
        ro_map: dict[str, list[np.ndarray]] = {rn: [] for rn in readout_names}
        targets_list: list[list[int]] = []
        masks_list: list[list[bool]] = []
        for r in rows:
            ro = compute_agentic_readouts_v2(
                r["step_logits"], r["scoreable_mask"], attn_weights=r.get("attn_weights")
            )
            for rn in readout_names:
                ro_map[rn].append(ro[rn])
            targets_list.append(list(r.get(tkey) or []))
            masks_list.append(list(r["scoreable_mask"]))

        split_res: dict[str, Any] = {}
        for rn in readout_names:
            metrics = eval_topk_hit(ro_map[rn], targets_list, masks_list, ks=(1, 3, 5))
            # Also track |offset| <= 1 proximity accuracy (informative for WW-HC's 3-step-per-round schema)
            if split_key in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "traceelephant_m1_pooled"):
                within1_hits: list[float] = []
                for sc, tgts, msk in zip(ro_map[rn], targets_list, masks_list):
                    if not tgts:
                        continue
                    cands = np.flatnonzero(np.asarray(msk, dtype=bool))
                    if len(cands) == 0:
                        continue
                    pred1 = int(cands[int(np.argsort(-sc[cands], kind="mergesort")[0])])
                    within1_hits.append(1.0 if any(abs(pred1 - int(t)) <= 1 for t in tgts) else 0.0)
                metrics["within1_top1"] = round(float(np.mean(within1_hits)), 4) if within1_hits else float("nan")
            # Per-mistake-agent Top-1 breakdown for single-step benchmarks
            if split_key in ("who_and_when_hc", "traceelephant_m1_pooled") and step_agent_map:
                by_ag: dict[str, list[float]] = collections.defaultdict(list)
                for r, sc, tgts, msk in zip(rows, ro_map[rn], targets_list, masks_list):
                    if not tgts:
                        continue
                    t0 = int(tgts[0])
                    ags = step_agent_map.get(r["id"])
                    if not ags or not (0 <= t0 < len(ags)):
                        continue
                    cands = np.flatnonzero(np.asarray(msk, dtype=bool))
                    if len(cands) == 0:
                        continue
                    pred1 = int(cands[int(np.argsort(-sc[cands], kind="mergesort")[0])])
                    by_ag[ags[t0]].append(1.0 if pred1 in set(tgts) else 0.0)
                metrics["by_mistake_agent_top1"] = {
                    ag: {"n": len(v), "top1": round(float(np.mean(v)), 4)}
                    for ag, v in sorted(by_ag.items(), key=lambda kv: -len(kv[1]))
                }
            split_res[rn] = metrics
        out[split_key] = split_res
    return out


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_balanced_smoke_rows(rows: Sequence[dict[str, Any]], n_traces: int) -> list[dict[str, Any]]:
    """Select an exact 50/50 pass/fail smoke subset preferring same-task mixed pairs."""
    half = max(1, int(n_traces) // 2)
    by_t: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = collections.defaultdict(lambda: ([], []))
    for r in rows:
        if int(r["outcome_y"]) == 1:
            by_t[r["task_id"]][0].append(r)
        else:
            by_t[r["task_id"]][1].append(r)
    pos, neg, rem_p, rem_n = [], [], [], []
    for tid in sorted(by_t):
        ps, ns = by_t[tid]
        m = min(len(ps), len(ns))
        for j in range(m):
            if len(pos) < half:
                pos.append(ps[j])
                neg.append(ns[j])
            else:
                rem_p.append(ps[j])
                rem_n.append(ns[j])
        rem_p.extend(ps[m:])
        rem_n.extend(ns[m:])
    for r in rem_p:
        if len(pos) < half:
            pos.append(r)
    for r in rem_n:
        if len(neg) < half:
            neg.append(r)
    return pos + neg


def run_single_gpu_agentic_arm(
    arm: AgenticArmConfig,
    *,
    model_cfg: dict[str, Any],
    val_file: Path,
    eval_dir: Path,
    out_dir: Path,
    smoke: bool = False,
    smoke_train_traces: int = 8,
    smoke_val_traces: int = 8,
    smoke_eval_per_split: int = 4,
    smoke_max_seq_len: int = 4096,
) -> dict[str, Any]:
    """Train and evaluate one complete C009 arm on a single H100 GPU with zero backbone reload."""
    arm_dir = out_dir / arm.name
    arm_dir.mkdir(parents=True, exist_ok=True)
    done_marker = arm_dir / ".done"
    summary_json = arm_dir / "arm_results.json"
    if done_marker.exists() and summary_json.exists():
        print(f"[{arm.name}] Already complete ({done_marker}), loading cached results.", flush=True)
        return json.loads(summary_json.read_text(encoding="utf-8"))

    patch_triton_hopper_workaround()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(arm.seed)
    np.random.seed(arm.seed)
    torch.manual_seed(arm.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arm.seed)

    # 1. Load train, canonical val_mixed, and 4 OOD eval splits
    train_rows = _load_jsonl(Path(arm.train_file))
    val_rows = _load_jsonl(val_file)
    eval_raw: dict[str, list[dict[str, Any]]] = {
        sname: _load_jsonl(eval_dir / f"{sname}.jsonl")
        for sname in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia")
    }
    if smoke:
        train_rows = select_balanced_smoke_rows(train_rows, smoke_train_traces)
        val_rows = select_balanced_smoke_rows(val_rows, smoke_val_traces)
        eval_raw = {k: v[:smoke_eval_per_split] for k, v in eval_raw.items()}

    # 2. Tokenize once upfront with exact aligned step/action spans
    model_path = str(model_cfg["model_path"])
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    tr_max_len = int(smoke_max_seq_len if smoke else arm.max_seq_len)
    ev_max_len = int(smoke_max_seq_len if smoke else arm.eval_max_seq_len)

    def _encode_rows(rows_in: Sequence[dict[str, Any]], max_len: int, *, drop_final: bool) -> list[AgenticEncodedTrace]:
        return [
            format_and_encode_agentic_v2(
                r["prompt"],
                r["steps"],
                tok,
                max_seq_len=max_len,
                obs_max_tokens=arm.obs_max_tokens,
                reason_max_tokens=arm.reason_max_tokens,
                head_ratio=arm.head_ratio,
                drop_leading_user_step=arm.drop_leading_user_step,
                drop_final_answer_turn=drop_final,
                use_canonical_agents=arm.use_canonical_agents,
                strip_terminate=arm.strip_terminate,
                append_eos=False,
            )
            for r in rows_in
        ]

    t0 = time.time()
    train_enc = _encode_rows(train_rows, tr_max_len, drop_final=arm.drop_final_answer_turn)
    val_enc = _encode_rows(val_rows, ev_max_len, drop_final=arm.drop_final_answer_turn)
    # NEVER drop any turn from OOD eval benchmarks!
    eval_enc = {k: _encode_rows(v, ev_max_len, drop_final=False) for k, v in eval_raw.items()}
    tr_lens = [len(e.input_ids) for e in train_enc]
    print(
        f"[{arm.name}] Encoded train={len(train_rows)} (med={int(np.median(tr_lens))} p95={int(np.percentile(tr_lens, 95))} max={max(tr_lens)} toks), "
        f"val={len(val_rows)}, ood={sum(len(v) for v in eval_raw.values())} in {time.time()-t0:.1f}s",
        flush=True,
    )

    # 3. Load Qwen3.5-9B bf16 backbone (lm_head dropped), inject LoRA, instantiate head & optional token pooler
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    if hasattr(model, "lm_head"):
        model.lm_head = nn.Identity()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone_layers = getattr(get_backbone(model), "layers", None)
    use_adaptive_gc = bool(arm.adaptive_grad_ckpt) and torch.cuda.is_available() and (
        torch.cuda.get_device_properties(device).total_memory >= 70 * (1024**3)
    )

    lora_cfg = model_cfg["lora"]
    adapter_name = "c009_agentic_mil"
    inject_lora(
        model,
        target_modules=list(lora_cfg["target_modules"]),
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
        adapter_names=[adapter_name],
    )
    set_active_adapter(model, adapter_name, trainable=True)
    model.to(device)

    hidden_size = _get_hidden_size(model)
    if arm.objective == "abmil_gated":
        head: nn.Module = GatedABMILHead(hidden_size, attn_dim=256, init_bias=0.0).to(device)
    else:
        head = StepValueHead(hidden_size, init_bias=0.0).to(device)

    token_pooler: TokenAttentionPool | None = (
        TokenAttentionPool(hidden_size, attn_dim=128).to(device)
        if arm.pooling_mode == "learned_token_attn"
        else None
    )

    if arm.warm_start_ckpt:
        ws_path = Path(arm.warm_start_ckpt)
        if not ws_path.exists():
            raise FileNotFoundError(f"Warm-start checkpoint not found: {ws_path}")
        load_c009_ckpt(
            model,
            head,
            token_pooler,
            adapter_name,
            ws_path,
            strict_head=(arm.objective != "abmil_gated"),
        )
        # Re-assert trainable=True after warm-start load (C008 lesson!).
        set_active_adapter(model, adapter_name, trainable=True)
        print(
            f"[{arm.name}] Warm-started from {ws_path.name} (lora_b_norm={_lora_b_mean_norm(model, adapter_name):.4f})",
            flush=True,
        )

    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(head.parameters()) + (list(token_pooler.parameters()) if token_pooler is not None else [])
    if not lora_params:
        raise RuntimeError("No trainable LoRA parameters found! Check set_active_adapter(..., trainable=True).")

    # 4. Build epoch batches upfront so total_steps and cosine schedule are exact
    n_epochs = 1 if smoke else int(arm.num_epochs)
    eff_bs = min(int(arm.batch_size), max(2, (len(train_rows) // 2) * 2)) if smoke else int(arm.batch_size)
    if eff_bs % 2 != 0:
        eff_bs = max(2, eff_bs - 1)
    epoch_batches = [
        build_balanced_paired_batches(train_rows, batch_size=eff_bs, seed=arm.seed, epoch=ep)
        for ep in range(n_epochs)
    ]
    total_steps = sum(len(b) for b in epoch_batches)
    warmup_steps = max(1, int(round(total_steps * float(arm.warmup_ratio))))
    eval_every = int(arm.eval_every_steps)
    if eval_every <= 0:
        steps_per_ep = max(1, len(epoch_batches[0]))
        eval_every = max(1, steps_per_ep // 2)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": float(arm.lr_lora), "weight_decay": float(arm.weight_decay)},
            {"params": head_params, "lr": float(arm.lr_head), "weight_decay": float(arm.weight_decay)},
        ],
        fused=torch.cuda.is_available(),
    )

    ckpt_dir = arm_dir / "checkpoints"
    score_dir = arm_dir / "scores"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)

    # 5. Evaluate ep0 (init / zero-shot warm-start anchor) on val_mixed (+ OOD if warm-started)
    eval_history: list[dict[str, Any]] = []
    train_log: list[dict[str, Any]] = []
    cached_val_by_tag: dict[str, tuple[list[dict[str, Any]], dict[str, float]]] = {}
    ep_end_step_by_tag: dict[str, int] = {}

    val_ep0_scored = score_encoded_split(
        model, head, token_pooler, val_rows, val_enc, device,
        pooling_mode=arm.pooling_mode, objective=arm.objective, kappa=arm.kappa, topk=arm.topk, topk_frac=arm.topk_frac,
        desc=f"[{arm.name}] val ep0",
    )
    val_ep0_metrics = evaluate_val_mixed(val_ep0_scored)
    best_val_score = float(val_ep0_metrics["val_composite"])
    best_val_step = 0
    cached_val_by_tag["ckpt_ep0"] = (val_ep0_scored, val_ep0_metrics)
    cached_val_by_tag["ckpt_best_val"] = (val_ep0_scored, val_ep0_metrics)
    save_c009_ckpt(model, head, token_pooler, adapter_name, ckpt_dir / "ckpt_ep0.pt", metadata={"step": 0, "val": val_ep0_metrics})
    save_c009_ckpt(model, head, token_pooler, adapter_name, ckpt_dir / "ckpt_best_val.pt", metadata={"step": 0, "val": val_ep0_metrics})
    eval_history.append({"step": 0, "epoch": 0.0, "val": val_ep0_metrics})
    print(
        f"[{arm.name}] ep0 val: auroc={val_ep0_metrics['val_auroc']:.4f} pair_acc={val_ep0_metrics['val_pair_acc']:.4f} "
        f"comp={best_val_score:.4f} pos_fp={val_ep0_metrics['pos_fp']:.3f} fail_relpos={val_ep0_metrics['fail_min_relpos_mean']:.3f}",
        flush=True,
    )

    # 6. Training loop with decoupled LoRA/head gradient clipping and optional same-task pairwise BT loss
    global_step = 0
    t_train_start = time.time()
    peak_vram_gb = 0.0

    for ep_idx, batches in enumerate(epoch_batches):
        model.train()
        head.train()
        if token_pooler is not None:
            token_pooler.train()

        pbar = tqdm(batches, desc=f"[{arm.name}] ep{ep_idx+1}/{n_epochs}", leave=True)
        for batch in pbar:
            lr_mult = _cosine_lr_mult(global_step, total_steps, warmup_steps)
            optimizer.param_groups[0]["lr"] = float(arm.lr_lora) * lr_mult
            optimizer.param_groups[1]["lr"] = float(arm.lr_head) * lr_mult
            optimizer.zero_grad(set_to_none=True)

            half = len(batch) // 2
            inv_n = 1.0 / float(len(batch))
            batch_bce_sum = 0.0
            batch_pair_sum = 0.0
            n_same_task_pairs = 0
            n_correct = 0

            # Process each (pass, fail) pair together so optional pairwise BT loss gets exact gradients
            # while keeping micro-batch size 1 trace in GPU memory at a time!
            for j in range(half):
                p_idx = batch[j]
                n_idx = batch[half + j]
                r_p, enc_p = train_rows[p_idx], train_enc[p_idx]
                r_n, enc_n = train_rows[n_idx], train_enc[n_idx]
                same_task = (r_p["task_id"] == r_n["task_id"]) and (float(arm.pairwise_bt_weight) > 0.0)

                if same_task:
                    # Run both siblings so bag_p - bag_n is differentiable end-to-end
                    _set_adaptive_grad_ckpt(
                        backbone_layers,
                        len(enc_p.input_ids) + len(enc_n.input_ids),
                        enabled=use_adaptive_gc,
                    )
                    hp, vp = extract_trace_step_hidden_v2(
                        model, enc_p, device, pooling_mode=arm.pooling_mode, token_pooler=token_pooler
                    )
                    mp = torch.tensor([bool(v and sc) for v, sc in zip(vp, enc_p.scoreable_mask)], dtype=torch.bool, device=device)
                    if arm.mask_last_step_in_train_pool:
                        mp = _mask_last_valid(mp)
                    out_p = forward_mil_bag(
                        head, hp, objective=arm.objective, kappa=arm.kappa, topk=arm.topk, topk_frac=arm.topk_frac, valid_mask=mp
                    )

                    hn, vn = extract_trace_step_hidden_v2(
                        model, enc_n, device, pooling_mode=arm.pooling_mode, token_pooler=token_pooler
                    )
                    mn = torch.tensor([bool(v and sc) for v, sc in zip(vn, enc_n.scoreable_mask)], dtype=torch.bool, device=device)
                    if arm.mask_last_step_in_train_pool:
                        mn = _mask_last_valid(mn)
                    out_n = forward_mil_bag(
                        head, hn, objective=arm.objective, kappa=arm.kappa, topk=arm.topk, topk_frac=arm.topk_frac, valid_mask=mn
                    )

                    bce_p = F.binary_cross_entropy_with_logits(out_p["bag_logit"], torch.ones((), device=device))
                    bce_n = F.binary_cross_entropy_with_logits(out_n["bag_logit"], torch.zeros((), device=device))
                    if arm.prefix_horizon_bt and arm.objective != "abmil_gated":
                        horizon = min(int(mp.sum().item()), int(mn.sum().item()))
                        if arm.prefix_horizon_trim_last and not arm.mask_last_step_in_train_pool and horizon > 1:
                            horizon -= 1
                        bag_p_bt = pool_step_logits(
                            out_p["step_logits"],
                            objective=arm.objective,
                            kappa=arm.kappa,
                            topk=arm.topk,
                            topk_frac=arm.topk_frac,
                            valid_mask=_first_h_valid_mask(mp, horizon),
                        )
                        bag_n_bt = pool_step_logits(
                            out_n["step_logits"],
                            objective=arm.objective,
                            kappa=arm.kappa,
                            topk=arm.topk,
                            topk_frac=arm.topk_frac,
                            valid_mask=_first_h_valid_mask(mn, horizon),
                        )
                        pair_loss = F.binary_cross_entropy_with_logits(bag_p_bt - bag_n_bt, torch.ones((), device=device))
                    else:
                        pair_loss = F.binary_cross_entropy_with_logits(
                            out_p["bag_logit"] - out_n["bag_logit"], torch.ones((), device=device)
                        )
                    reg_p = _step_reg_loss(
                        out_p["step_logits"],
                        mp,
                        is_pass=True,
                        logit_l2_weight=arm.logit_l2_weight,
                        pass_var_weight=arm.pass_var_weight,
                    )
                    reg_n = _step_reg_loss(
                        out_n["step_logits"],
                        mn,
                        is_pass=False,
                        logit_l2_weight=arm.logit_l2_weight,
                        pass_var_weight=arm.pass_var_weight,
                    )
                    tot_pair = (bce_p + bce_n + reg_p + reg_n) * inv_n + (float(arm.pairwise_bt_weight) / float(half)) * pair_loss
                    tot_pair.backward()

                    batch_bce_sum += float(bce_p.item()) + float(bce_n.item())
                    batch_pair_sum += float(pair_loss.item())
                    n_same_task_pairs += 1
                    n_correct += int(float(out_p["bag_logit"].item()) > 0.0) + int(float(out_n["bag_logit"].item()) <= 0.0)
                else:
                    for idx_i, y_val in ((p_idx, 1.0), (n_idx, 0.0)):
                        enc_i = train_enc[idx_i]
                        _set_adaptive_grad_ckpt(
                            backbone_layers,
                            len(enc_i.input_ids),
                            enabled=use_adaptive_gc,
                        )
                        hi, vi = extract_trace_step_hidden_v2(
                            model, enc_i, device, pooling_mode=arm.pooling_mode, token_pooler=token_pooler
                        )
                        mi = torch.tensor([bool(v and sc) for v, sc in zip(vi, enc_i.scoreable_mask)], dtype=torch.bool, device=device)
                        if arm.mask_last_step_in_train_pool:
                            mi = _mask_last_valid(mi)
                        out_i = forward_mil_bag(
                            head, hi, objective=arm.objective, kappa=arm.kappa, topk=arm.topk, topk_frac=arm.topk_frac, valid_mask=mi
                        )
                        bce_i = F.binary_cross_entropy_with_logits(
                            out_i["bag_logit"], torch.tensor(y_val, dtype=torch.float32, device=device)
                        )
                        reg_i = _step_reg_loss(
                            out_i["step_logits"],
                            mi,
                            is_pass=(y_val > 0.5),
                            logit_l2_weight=arm.logit_l2_weight,
                            pass_var_weight=arm.pass_var_weight,
                        )
                        ((bce_i + reg_i) * inv_n).backward()
                        batch_bce_sum += float(bce_i.item())
                        pred_pos = float(out_i["bag_logit"].item()) > 0.0
                        n_correct += int(pred_pos == (y_val > 0.5))

            gn_lora, gn_head = clip_decoupled_grads(lora_params, head_params, float(arm.max_grad_norm))
            optimizer.step()
            global_step += 1

            if torch.cuda.is_available():
                peak_vram_gb = max(peak_vram_gb, float(torch.cuda.max_memory_allocated(device) / (1024**3)))

            step_bce = batch_bce_sum * inv_n
            step_acc = n_correct / float(len(batch))
            step_rec = {
                "step": global_step,
                "epoch": round(ep_idx + (global_step - sum(len(b) for b in epoch_batches[:ep_idx])) / max(1, len(batches)), 4),
                "bce": round(step_bce, 5),
                "pair_bt": round(batch_pair_sum / max(1, n_same_task_pairs), 5) if n_same_task_pairs else 0.0,
                "acc05": round(step_acc, 4),
                "gn_lora": round(gn_lora, 4),
                "gn_head": round(gn_head, 4),
                "lora_b_norm": round(_lora_b_mean_norm(model, adapter_name), 5),
                "peak_vram_gb": round(peak_vram_gb, 2),
            }
            train_log.append(step_rec)
            pbar.set_postfix(bce=f"{step_bce:.3f}", acc=f"{step_acc:.2f}", gL=f"{gn_lora:.2f}", gH=f"{gn_head:.2f}")

            is_ep_end = global_step == sum(len(b) for b in epoch_batches[: ep_idx + 1])
            if (global_step % eval_every == 0) or is_ep_end:
                v_scored = score_encoded_split(
                    model, head, token_pooler, val_rows, val_enc, device,
                    pooling_mode=arm.pooling_mode, objective=arm.objective, kappa=arm.kappa, topk=arm.topk, topk_frac=arm.topk_frac,
                    desc=f"[{arm.name}] val s{global_step}",
                )
                v_met = evaluate_val_mixed(v_scored)
                eval_history.append({"step": global_step, "epoch": step_rec["epoch"], "val": v_met})
                if float(v_met["val_composite"]) > best_val_score:
                    best_val_score = float(v_met["val_composite"])
                    best_val_step = global_step
                    cached_val_by_tag["ckpt_best_val"] = (v_scored, v_met)
                    save_c009_ckpt(
                        model, head, token_pooler, adapter_name, ckpt_dir / "ckpt_best_val.pt",
                        metadata={"step": global_step, "epoch": step_rec["epoch"], "val": v_met},
                    )
                if is_ep_end:
                    ep_tag_now = f"ckpt_ep{ep_idx+1}"
                    cached_val_by_tag[ep_tag_now] = (v_scored, v_met)
                    ep_end_step_by_tag[ep_tag_now] = global_step
                    save_c009_ckpt(
                        model, head, token_pooler, adapter_name, ckpt_dir / f"{ep_tag_now}.pt",
                        metadata={"step": global_step, "epoch": ep_idx + 1, "val": v_met},
                    )
                print(
                    f"[{arm.name}] step={global_step}/{total_steps} val: auroc={v_met['val_auroc']:.4f} "
                    f"pair_acc={v_met['val_pair_acc']:.4f} comp={v_met['val_composite']:.4f} (best={best_val_score:.4f}@{best_val_step}) "
                    f"pos_fp={v_met['pos_fp']:.3f} int-last={v_met['interior_minus_last_z']:+.2f} fail_relpos={v_met['fail_min_relpos_mean']:.3f}",
                    flush=True,
                )
                model.train()
                head.train()
                if token_pooler is not None:
                    token_pooler.train()

    save_c009_ckpt(
        model, head, token_pooler, adapter_name, ckpt_dir / "ckpt_end.pt",
        metadata={"step": global_step, "epoch": n_epochs, "val": eval_history[-1]["val"]},
    )
    _write_jsonl(ckpt_dir / "train_steps.jsonl", train_log)
    _write_jsonl(ckpt_dir / "eval_history.jsonl", eval_history)

    # 7. Final in-process scoring of ckpt_best_val, every saved ckpt_ep{1..n_epochs}, ckpt_end, (and ckpt_ep0 unless skipped)
    # Zero-math-change speedups: reuse cached val_mixed scores from training & deduplicate OOD scoring when ckpt_best_val == ckpt_epK.
    tags_to_score: list[str] = []
    if arm.warm_start_ckpt and not arm.skip_ep0_ood_eval:
        tags_to_score.append("ckpt_ep0")
    tags_to_score.append("ckpt_best_val")
    last_ep_tag = f"ckpt_ep{n_epochs}"
    for ep_i in range(1, n_epochs + 1):
        ep_tag = f"ckpt_ep{ep_i}"
        if (ckpt_dir / f"{ep_tag}.pt").exists():
            tags_to_score.append(ep_tag)
    if last_ep_tag not in tags_to_score:
        tags_to_score.append("ckpt_end")

    step_for_tag: dict[str, int] = {"ckpt_ep0": 0, "ckpt_best_val": best_val_step, **ep_end_step_by_tag}
    if "ckpt_end" not in step_for_tag:
        step_for_tag["ckpt_end"] = global_step

    tag_results: dict[str, Any] = {}
    scored_by_step: dict[int, tuple[list[dict[str, Any]], dict[str, float], dict[str, list[dict[str, Any]]], dict[str, Any]]] = {}
    last_ep_cached: tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]] | None = None
    for tag in tags_to_score:
        t_step = step_for_tag.get(tag, -1)
        if t_step in scored_by_step:
            v_sc, v_met, ood_sc, ood_met = scored_by_step[t_step]
            _write_jsonl(score_dir / f"{tag}_val_mixed.jsonl", v_sc)
            for sname, sc in ood_sc.items():
                _write_jsonl(score_dir / f"{tag}_{sname}.jsonl", sc)
            tag_results[tag] = {"val_mixed": v_met, "ood": ood_met}
            if tag == last_ep_tag:
                last_ep_cached = (v_sc, ood_sc)
            continue

        ckpt_path = ckpt_dir / f"{tag}.pt"
        load_c009_ckpt(model, head, token_pooler, adapter_name, ckpt_path, strict_head=True)
        model.to(device)
        head.to(device)
        if token_pooler is not None:
            token_pooler.to(device)

        if tag in cached_val_by_tag:
            v_sc, v_met = cached_val_by_tag[tag]
        else:
            v_sc = score_encoded_split(
                model, head, token_pooler, val_rows, val_enc, device,
                pooling_mode=arm.pooling_mode, objective=arm.objective, kappa=arm.kappa, topk=arm.topk, topk_frac=arm.topk_frac,
                desc=f"[{arm.name}] {tag} val",
            )
            v_met = evaluate_val_mixed(v_sc)
        _write_jsonl(score_dir / f"{tag}_val_mixed.jsonl", v_sc)

        ood_sc: dict[str, list[dict[str, Any]]] = {}
        for sname in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia"):
            sc = score_encoded_split(
                model, head, token_pooler, eval_raw[sname], eval_enc[sname], device,
                pooling_mode=arm.pooling_mode, objective=arm.objective, kappa=arm.kappa, topk=arm.topk, topk_frac=arm.topk_frac,
                desc=f"[{arm.name}] {tag} {sname}",
            )
            _write_jsonl(score_dir / f"{tag}_{sname}.jsonl", sc)
            ood_sc[sname] = sc

        ood_met = evaluate_ood_benchmarks(ood_sc, raw_by_split=eval_raw)
        tag_results[tag] = {"val_mixed": v_met, "ood": ood_met}
        if t_step >= 0:
            scored_by_step[t_step] = (v_sc, v_met, ood_sc, ood_met)
        if tag == last_ep_tag:
            last_ep_cached = (v_sc, ood_sc)

    if "ckpt_end" not in tag_results and last_ep_tag in tag_results and last_ep_cached is not None:
        v_sc_end, ood_sc_end = last_ep_cached
        _write_jsonl(score_dir / "ckpt_end_val_mixed.jsonl", v_sc_end)
        for sname, sc in ood_sc_end.items():
            _write_jsonl(score_dir / f"ckpt_end_{sname}.jsonl", sc)
        tag_results["ckpt_end"] = tag_results[last_ep_tag]

    result = {
        "arm": dataclasses.asdict(arm),
        "smoke": bool(smoke),
        "n_train_traces": len(train_rows),
        "total_opt_steps": total_steps,
        "best_val_step": best_val_step,
        "best_val_composite": best_val_score,
        "train_wall_s": round(time.time() - t_train_start, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "lora_b_norm_end": round(_lora_b_mean_norm(model, adapter_name), 5),
        "eval_history": eval_history,
        "checkpoints": tag_results,
    }
    summary_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    done_marker.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
    return result
