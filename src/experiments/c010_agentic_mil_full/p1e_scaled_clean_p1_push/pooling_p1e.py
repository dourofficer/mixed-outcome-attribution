"""Anti-shortcut pure single-trace MIL pooling losses and step runner for C010 Pillar 1E.

Inputs
    head            StepValueHead mapping [T, H] -> step validity logits z_t
    step_hidden     [T, H] per-step hidden states extracted from causal LLM backbone
    valid_bools     Length-T scoreable/valid step mask
    y_val           Binary trajectory outcome (1.0 pass / 0.0 fail)
    obj_cfg         P1EObjectiveConfig selecting `dual_notail_sm05`, `dual_notail_sm10`,
                    `dual_notail_botk3`, or `dual_notail_botk3_sm10`

Outputs
    compute_tail_trim_steps     Adaptive closing-synthesis tail trim m(T) leaving >= 75% interior steps
    softmin_lse_1d              Length-invariant Soft-Min pooling on 1D float32 step logits
    botk_mean_1d                Adaptive Bottom-k mean pooling (k_eff = min(k, T)) on 1D float32 step logits
    pool_p1e_bag_from_logits    Returns (bag_logit, int_logit, full_logit) for P1E dual-window pooling
    pool_p1e_np                 Exact NumPy mirror of pool_p1e_bag_from_logits(...)[0]
    compute_p1e_trace_loss      Per-trace dual-window BCE loss with zero premature GPU-CPU syncs
    run_p1e_train_step          Varlen-packed gradient-accumulated training step (1-GPU & multi-GPU DDP)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from src.utils.agentic_mil_engine import TokenAttentionPool, clip_decoupled_grads
from src.utils.agentic_v2 import AgenticEncodedTrace
from src.utils.fast_mil_engine import (
    _model_supports_varlen_pack,
    _step_reg_loss_nosync,
    apply_layer_grad_ckpt,
    compute_adaptive_gc_fraction,
    extract_step_and_prompt_padded,
    extract_step_and_prompt_varlen,
    pack_indices_by_token_budget,
    shard_indices_lpt,
    sync_ddp_grads,
)
from src.utils.step_value_lora import get_backbone


VALID_P1E_OBJECTIVES = (
    "dual_notail_sm05",
    "dual_notail_sm10",
    "dual_notail_botk3",
    "dual_notail_botk3_sm10",
    "full_sm05",
    "full_sm10",
    "full_botk3",
    "full_cvar20_sm10",
)


@dataclass(frozen=True)
class P1EObjectiveConfig:
    """Configuration for Pillar 1E anti-shortcut and full-trace pure single-trace MIL pooling objectives."""

    objective: str = "dual_notail_sm05"
    kappa: float = 0.5
    botk_k: int = 3
    botk_blend: float = 0.50
    cvar_frac: float = 0.20
    cvar_min_k: int = 2
    cvar_max_k: int = 5
    interior_weight: float = 0.65
    max_tail_trim: int = 3
    max_tail_frac: float = 0.25
    logit_l2_weight: float = 0.0
    pass_var_weight: float = 0.0
    pooling_mode: str = "last_token"


def compute_cvar_k(n_valid: int, cvar_frac: float = 0.20, min_k: int = 2, max_k: int = 5) -> int:
    """Adaptive bottom-fraction step count k(T) = min(T, clamp(round(cvar_frac * T), min_k, max_k))."""
    n = int(n_valid)
    if n <= 0:
        return 1
    raw_k = int(round(float(cvar_frac) * n))
    clamped = max(int(min_k), min(int(max_k), raw_k))
    return max(1, min(n, clamped))


def compute_tail_trim_steps(n_valid: int, max_trim: int = 3, max_frac: float = 0.25) -> int:
    """Compute adaptive closing-block trim m(T): T<=3->0, T=4..7->1, T=8..11->2, T>=12->3 (leaving >=75% interior)."""
    n = int(n_valid)
    if n <= 3 or int(max_trim) <= 0 or float(max_frac) <= 0.0:
        return 0
    return min(int(max_trim), max(1, int(math.floor(float(max_frac) * n))))


def softmin_lse_1d(z: torch.Tensor, kappa: float = 0.5) -> torch.Tensor:
    """Length-invariant Soft-Min on a 1D tensor of step logits."""
    zf = z.float()
    if zf.numel() == 0:
        return zf.new_zeros(())
    k = float(kappa)
    if k <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    return -(torch.logsumexp(-k * zf, dim=0) - math.log(float(zf.numel()))) / k


def botk_mean_1d(z: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Bottom-k mean pooling with adaptive k_eff = min(k, len(z))."""
    zf = z.float()
    n = int(zf.numel())
    if n == 0:
        return zf.new_zeros(())
    k_eff = max(1, min(n, int(k)))
    return (-torch.topk(-zf, k=k_eff).values).mean()


def _effective_kappa(obj_cfg: P1EObjectiveConfig) -> float:
    if obj_cfg.objective in ("dual_notail_sm05", "full_sm05"):
        return 0.5
    if obj_cfg.objective in ("dual_notail_sm10", "dual_notail_botk3_sm10", "full_sm10", "full_cvar20_sm10"):
        return 1.0
    return float(obj_cfg.kappa)


def pool_p1e_bag_from_logits(
    valid_z: torch.Tensor,
    obj_cfg: P1EObjectiveConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (bag_logit, int_logit, full_logit) for P1E dual-window or full-trace pooling on 1D valid step logits."""
    if obj_cfg.objective not in VALID_P1E_OBJECTIVES:
        raise ValueError(f"Unknown P1E objective={obj_cfg.objective!r}; expected one of {VALID_P1E_OBJECTIVES}")
    zf = valid_z.float()
    n = int(zf.numel())
    if n == 0:
        zero = zf.new_zeros(())
        return zero, zero, zero

    eff_k = _effective_kappa(obj_cfg)
    if obj_cfg.objective.startswith("full_"):
        if obj_cfg.objective in ("full_sm05", "full_sm10"):
            full_logit = softmin_lse_1d(zf, kappa=eff_k)
        elif obj_cfg.objective == "full_botk3":
            full_logit = botk_mean_1d(zf, k=obj_cfg.botk_k)
        elif obj_cfg.objective == "full_cvar20_sm10":
            k_eff = compute_cvar_k(n, obj_cfg.cvar_frac, obj_cfg.cvar_min_k, obj_cfg.cvar_max_k)
            b = float(obj_cfg.botk_blend)
            full_logit = b * botk_mean_1d(zf, k=k_eff) + (1.0 - b) * softmin_lse_1d(zf, kappa=eff_k)
        else:
            raise ValueError(f"Unhandled full_ objective: {obj_cfg.objective!r}")
        return full_logit, full_logit, full_logit

    m = compute_tail_trim_steps(n, max_trim=obj_cfg.max_tail_trim, max_frac=obj_cfg.max_tail_frac)
    z_int = zf[:-m] if m > 0 else zf

    if obj_cfg.objective in ("dual_notail_sm05", "dual_notail_sm10"):
        full_logit = softmin_lse_1d(zf, kappa=eff_k)
        int_logit = softmin_lse_1d(z_int, kappa=eff_k)
    elif obj_cfg.objective == "dual_notail_botk3":
        full_logit = botk_mean_1d(zf, k=obj_cfg.botk_k)
        int_logit = botk_mean_1d(z_int, k=obj_cfg.botk_k)
    else:
        full_logit = softmin_lse_1d(zf, kappa=eff_k)
        int_bk = botk_mean_1d(z_int, k=obj_cfg.botk_k)
        int_sm = softmin_lse_1d(z_int, kappa=eff_k)
        b = float(obj_cfg.botk_blend)
        int_logit = b * int_bk + (1.0 - b) * int_sm

    w = float(obj_cfg.interior_weight)
    bag_logit = w * int_logit + (1.0 - w) * full_logit
    return bag_logit, int_logit, full_logit


def _softmin_np(vals: np.ndarray, kappa: float) -> float:
    if vals.size == 0:
        return 0.0
    k = float(kappa)
    x = -k * vals
    m = float(np.max(x))
    lse = m + math.log(float(np.sum(np.exp(x - m))))
    return -(lse - math.log(float(vals.size))) / k


def _botk_mean_np(vals: np.ndarray, k: int) -> float:
    n = int(vals.size)
    if n == 0:
        return 0.0
    k_eff = max(1, min(n, int(k)))
    return float(np.mean(np.sort(vals)[:k_eff]))


def pool_p1e_np(vals: Sequence[float], obj_cfg: P1EObjectiveConfig) -> float:
    """Exact NumPy mirror of pool_p1e_bag_from_logits(...)[0] for CPU validation evaluation."""
    if obj_cfg.objective not in VALID_P1E_OBJECTIVES:
        raise ValueError(f"Unknown P1E objective={obj_cfg.objective!r}; expected one of {VALID_P1E_OBJECTIVES}")
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return 0.0

    eff_k = _effective_kappa(obj_cfg)
    if obj_cfg.objective.startswith("full_"):
        if obj_cfg.objective in ("full_sm05", "full_sm10"):
            return float(_softmin_np(arr, kappa=eff_k))
        if obj_cfg.objective == "full_botk3":
            return float(_botk_mean_np(arr, k=obj_cfg.botk_k))
        if obj_cfg.objective == "full_cvar20_sm10":
            k_eff = compute_cvar_k(n, obj_cfg.cvar_frac, obj_cfg.cvar_min_k, obj_cfg.cvar_max_k)
            b = float(obj_cfg.botk_blend)
            return float(b * _botk_mean_np(arr, k=k_eff) + (1.0 - b) * _softmin_np(arr, kappa=eff_k))
        raise ValueError(f"Unhandled full_ objective: {obj_cfg.objective!r}")

    m = compute_tail_trim_steps(n, max_trim=obj_cfg.max_tail_trim, max_frac=obj_cfg.max_tail_frac)
    z_int = arr[:-m] if m > 0 else arr

    if obj_cfg.objective in ("dual_notail_sm05", "dual_notail_sm10"):
        full_logit = _softmin_np(arr, kappa=eff_k)
        int_logit = _softmin_np(z_int, kappa=eff_k)
    elif obj_cfg.objective == "dual_notail_botk3":
        full_logit = _botk_mean_np(arr, k=obj_cfg.botk_k)
        int_logit = _botk_mean_np(z_int, k=obj_cfg.botk_k)
    else:
        full_logit = _softmin_np(arr, kappa=eff_k)
        int_bk = _botk_mean_np(z_int, k=obj_cfg.botk_k)
        int_sm = _softmin_np(z_int, kappa=eff_k)
        b = float(obj_cfg.botk_blend)
        int_logit = b * int_bk + (1.0 - b) * int_sm

    w = float(obj_cfg.interior_weight)
    return float(w * int_logit + (1.0 - w) * full_logit)


def compute_p1e_trace_loss(
    head: nn.Module,
    step_hidden: torch.Tensor,
    valid_bools: Sequence[bool],
    y_val: float,
    obj_cfg: P1EObjectiveConfig,
) -> dict[str, torch.Tensor]:
    """Compute Pillar 1E dual-window or full-trace BCE loss without intermediate GPU-CPU syncs."""
    if obj_cfg.objective not in VALID_P1E_OBJECTIVES:
        raise ValueError(f"Unknown P1E objective={obj_cfg.objective!r}; expected one of {VALID_P1E_OBJECTIVES}")

    device = step_hidden.device
    has_valid = any(valid_bools)
    valid_mask = torch.tensor(valid_bools, dtype=torch.bool, device=device)
    y_t = torch.tensor(float(y_val), dtype=torch.float32, device=device)

    step_logits = head(step_hidden).reshape(-1)
    valid_z = step_logits[valid_mask] if has_valid else step_logits
    bag_logit, int_logit, full_logit = pool_p1e_bag_from_logits(valid_z, obj_cfg)

    if obj_cfg.objective.startswith("full_"):
        full_bce = F.binary_cross_entropy_with_logits(full_logit, y_t)
        int_bce = full_bce
        dual_bce = full_bce
    else:
        int_bce = F.binary_cross_entropy_with_logits(int_logit, y_t)
        full_bce = F.binary_cross_entropy_with_logits(full_logit, y_t)
        w = float(obj_cfg.interior_weight)
        dual_bce = w * int_bce + (1.0 - w) * full_bce

    reg = _step_reg_loss_nosync(
        step_logits,
        valid_mask,
        has_valid=has_valid,
        is_pass=(float(y_val) > 0.5),
        logit_l2_weight=obj_cfg.logit_l2_weight,
        pass_var_weight=obj_cfg.pass_var_weight,
    )
    total = dual_bce + reg

    return {
        "loss": total,
        "bag_bce": dual_bce.detach(),
        "int_bce": int_bce.detach(),
        "full_bce": full_bce.detach(),
        "reg": reg.detach(),
        "bag_logit": bag_logit.detach(),
        "step_logits": step_logits.detach(),
    }


def run_p1e_train_step(
    model: nn.Module,
    head: nn.Module,
    batch_rows: Sequence[dict[str, Any]],
    batch_encoded: Sequence[AgenticEncodedTrace],
    optimizer: torch.optim.Optimizer,
    lora_params: Sequence[nn.Parameter],
    head_params: Sequence[nn.Parameter],
    device: torch.device,
    *,
    obj_cfg: P1EObjectiveConfig,
    max_grad_norm: float = 1.0,
    pack_token_budget: int = 10240,
    pack_mode: str = "varlen",
    pad_token_id: int = 0,
    adaptive_gc: bool = True,
    fixed_gc_fraction: float = 1.0,
    gb_per_layer_per_ktok: float = 0.255,
    token_pooler: TokenAttentionPool | None = None,
    rank: int = 0,
    world_size: int = 1,
    ddp_backend: str = "gloo",
) -> dict[str, float]:
    """Execute one exact global-batch P1E optimizer step with varlen packing, adaptive GC, and optional DDP."""
    global_bs = len(batch_rows)
    if global_bs == 0:
        raise ValueError("Empty training batch")

    optimizer.zero_grad(set_to_none=True)
    backbone = get_backbone(model)
    layers = getattr(backbone, "layers", None)
    n_layers = len(layers) if layers is not None else 0
    total_vram_gb = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 80.0
    )

    all_lens = [len(e.input_ids) for e in batch_encoded]
    local_indices = shard_indices_lpt(all_lens, world_size, rank)
    local_lens = [all_lens[i] for i in local_indices]
    effective_mode = pack_mode if (pack_mode == "varlen" and _model_supports_varlen_pack(model)) else "padded"
    local_packs = pack_indices_by_token_budget(local_lens, pack_token_budget, mode=effective_mode)

    inv_global = 1.0 / float(global_bs)
    bce_sum = torch.zeros((), dtype=torch.float32, device=device)
    int_bce_sum = torch.zeros((), dtype=torch.float32, device=device)
    full_bce_sum = torch.zeros((), dtype=torch.float32, device=device)
    correct_sum = torch.zeros((), dtype=torch.float32, device=device)

    for pack_local_pos in local_packs:
        pack_global_idx = [local_indices[p] for p in pack_local_pos]
        g_encs = [batch_encoded[i] for i in pack_global_idx]
        g_rows = [batch_rows[i] for i in pack_global_idx]
        pack_toks = (
            sum(len(e.input_ids) for e in g_encs)
            if effective_mode == "varlen"
            else (len(g_encs) * max(len(e.input_ids) for e in g_encs))
        )

        if layers is not None:
            gc_f = (
                compute_adaptive_gc_fraction(
                    pack_toks,
                    n_layers,
                    total_vram_gb=total_vram_gb,
                    gb_per_layer_per_ktok=gb_per_layer_per_ktok,
                )
                if adaptive_gc
                else float(fixed_gc_fraction)
            )
            apply_layer_grad_ckpt(layers, gc_f)

        if effective_mode == "varlen":
            outs = extract_step_and_prompt_varlen(
                model,
                g_encs,
                device,
                pad_token_id=pad_token_id,
                pooling_mode=obj_cfg.pooling_mode,
                token_pooler=token_pooler,
            )
        else:
            outs = extract_step_and_prompt_padded(
                model,
                g_encs,
                device,
                pad_token_id=pad_token_id,
                pooling_mode=obj_cfg.pooling_mode,
                token_pooler=token_pooler,
            )

        loss_pack = torch.zeros((), dtype=torch.float32, device=device)
        for (sh, _ph, sv), enc_i, r_i in zip(outs, g_encs, g_rows):
            y_val = float(int(r_i["outcome_y"]))
            valid_bools = [bool(v and sc) for v, sc in zip(sv, enc_i.scoreable_mask)]
            res_i = compute_p1e_trace_loss(head, sh, valid_bools, y_val, obj_cfg)
            loss_pack = loss_pack + res_i["loss"] * inv_global
            bce_sum = bce_sum + res_i["bag_bce"]
            int_bce_sum = int_bce_sum + res_i["int_bce"]
            full_bce_sum = full_bce_sum + res_i["full_bce"]
            is_pos = y_val > 0.5
            correct_sum = correct_sum + ((res_i["bag_logit"] > 0.0) if is_pos else (res_i["bag_logit"] <= 0.0)).float()

        loss_pack.backward()

    all_trainable = list(lora_params) + list(head_params)
    if int(world_size) > 1:
        sync_ddp_grads(all_trainable, world_size, backend=ddp_backend, average=False)
        metrics_vec = torch.stack([bce_sum, int_bce_sum, full_bce_sum, correct_sum])
        if ddp_backend != "nccl":
            metrics_vec = metrics_vec.cpu()
        dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM)
        bce_val = float(metrics_vec[0].item()) * inv_global
        int_bce_val = float(metrics_vec[1].item()) * inv_global
        full_bce_val = float(metrics_vec[2].item()) * inv_global
        acc_val = float(metrics_vec[3].item()) * inv_global
    else:
        metrics_cpu = torch.stack([bce_sum, int_bce_sum, full_bce_sum, correct_sum]).cpu().tolist()
        bce_val = float(metrics_cpu[0]) * inv_global
        int_bce_val = float(metrics_cpu[1]) * inv_global
        full_bce_val = float(metrics_cpu[2]) * inv_global
        acc_val = float(metrics_cpu[3]) * inv_global

    gn_lora, gn_head = clip_decoupled_grads(lora_params, head_params, max_grad_norm)
    optimizer.step()

    return {
        "bce": bce_val,
        "int_bce": int_bce_val,
        "full_bce": full_bce_val,
        "acc05": acc_val,
        "gn_lora": gn_lora,
        "gn_head": gn_head,
        "n_local_packs": float(len(local_packs)),
    }
