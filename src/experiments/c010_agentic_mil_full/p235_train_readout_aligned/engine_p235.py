"""Core loss, zero-compromise co-packed single-pass / GradCache step, and evaluator for C010 `p235_train_readout_aligned`.

Inputs
    model           Qwen3.5-9B bf16 backbone with FastLoRALinear (lm_head dropped)
    head            Strictly causal StepValueHead (exact C005 warm-start)
    batch_rows      Mini-batch of 16 paired pass/fail trajectory dicts (source, task_id, outcome_y, steps)
    batch_encoded   Aligned AgenticEncodedTrace list
    spec            P235ArmSpec (kappa, logit_cap, prefix_fail_trim, lambda_prefix, lambda_drop, lambda_pref_drop)

Outputs
    P235ArmSpec                          Immutable arm configuration
    softmin_lse_1d / softmin_lse_np      Length-invariant Soft-Min MIL pooling (torch + NumPy mirror)
    cap_logits_1d / cap_logits_np        Smooth tanh logit saturation c * tanh(z / c)
    soft_prob_drop_score_1d              Smooth probability-drop score D_hat in (0, 1) aligned with prob_drop readout
    compute_extra_readouts_np            Change-point & running-min onset readouts (runmin_p1, sse2_z, sse2_p, sse2_z0)
    extract_same_task_pairs              Disjoint 1-to-1 same-(source, task_id) (pass, fail) sibling pairs
    plan_pair_copacked_groups            Co-packs intact pairs <= pair_singlepass_budget + rare oversized GradCache pairs
    compute_p235_batch_loss_from_hidden  Exact full-batch loss reference (for tests & verification)
    run_p235_train_step                  Zero-compromise single-pass co-packed backprop (+ rare 2-trace GradCache)
    score_split_p235                     Batched varlen/padded causal evaluator
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.utils.agentic_mil_engine import clip_decoupled_grads, scatter_encoded_scores_to_full_trace
from src.utils.agentic_v2 import AgenticEncodedTrace
from src.utils.fast_mil_engine import (
    _model_supports_varlen_pack,
    apply_layer_grad_ckpt,
    compute_adaptive_gc_fraction,
    extract_step_and_prompt_padded,
    extract_step_and_prompt_varlen,
    pack_indices_by_token_budget,
)
from src.utils.step_value_lora import StepValueHead, get_backbone


@dataclass(frozen=True)
class P235ArmSpec:
    """Unified single-stage Train-Readout Aligned MIL specification."""

    kappa: float = 1.0
    logit_cap: float = 3.0
    prefix_fail_trim: int = 1
    lambda_prefix: float = 0.75
    lambda_drop: float = 0.0
    lambda_pref_drop: float = 0.0
    drop_beta: float = 10.0
    pref_drop_scale: float = 4.0
    pooling_mode: str = "last_token"


def softmin_lse_1d(z: torch.Tensor, kappa: float = 1.0) -> torch.Tensor:
    """Length-invariant Soft-Min pooling S_sm(z) = -(logsumexp(-kappa * z) - log(L)) / kappa."""
    zf = z.float()
    if zf.numel() == 0:
        return zf.new_zeros(())
    k = float(kappa)
    if k <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    return -(torch.logsumexp(-k * zf, dim=0) - math.log(float(zf.numel()))) / k


def softmin_lse_np(vals: Sequence[float], kappa: float = 1.0) -> float:
    """Exact float64 NumPy mirror of softmin_lse_1d."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    k = float(kappa)
    if k <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    x = -k * arr
    m = float(np.max(x))
    lse = m + math.log(float(np.sum(np.exp(x - m))))
    return -(lse - math.log(float(arr.size))) / k


def cap_logits_1d(z: torch.Tensor, logit_cap: float) -> torch.Tensor:
    """Smoothly saturate logits inside MIL pooling: c * tanh(z / c) when c > 0."""
    zf = z.float()
    c = float(logit_cap)
    if c <= 0.0:
        return zf
    return c * torch.tanh(zf / c)


def cap_logits_np(vals: Sequence[float], logit_cap: float) -> np.ndarray:
    """Exact float64 NumPy mirror of cap_logits_1d."""
    arr = np.asarray(vals, dtype=np.float64)
    c = float(logit_cap)
    if c <= 0.0:
        return arr
    return c * np.tanh(arr / c)


def soft_prob_drop_score_1d(z: torch.Tensor, *, beta: float = 10.0) -> torch.Tensor:
    """Smooth max local probability drop D_hat in (0, 1), directly aligned with prob_drop readout."""
    zf = z.float()
    if zf.numel() == 0:
        return zf.new_full((), 1e-4)
    p = torch.sigmoid(zf)
    p_prev = torch.cat([p.new_ones(1), p[:-1]], dim=0)
    d = (p_prev - p).clamp(min=0.0)
    w = torch.softmax(float(beta) * d, dim=0)
    return (w * d).sum().clamp(min=1e-4, max=1.0 - 1e-4)


def compute_extra_readouts_np(z_steps: Sequence[float], *, z_prompt: float | None = None) -> dict[str, np.ndarray]:
    """Compute onset-aware & 2-segment change-point readouts on local scoreable step logits [0..T-1]."""
    z = np.asarray(z_steps, dtype=np.float64)
    t_len = len(z)
    if t_len == 0:
        return {}
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    z0_val = float(z_prompt) if z_prompt is not None else float(max(0.0, z[0]))

    # 1. Running-min probability drop: min_{s<t} p_s - min_{s<=t} p_s (immune to upward sawtooth bounces).
    rp = np.minimum.accumulate(p)
    runmin_p1 = np.concatenate([[1.0], rp[:-1]]) - rp

    # 2. 2-segment least-squares change-point (high pre, low post) on z, p, and z0-anchored z.
    out: dict[str, np.ndarray] = {"runmin_p1": runmin_p1}
    for name, arr, anch in (("sse2_z", z, None), ("sse2_p", p, None), ("sse2_z0", z, z0_val)):
        sc = np.full(t_len, -1e12, dtype=np.float64)
        for t in range(t_len):
            pre = arr[:t] if anch is None else np.concatenate([[anch], arr[:t]])
            post = arr[t:]
            if len(pre) == 0:
                continue
            mp = float(np.mean(pre))
            mq = float(np.mean(post))
            if mp > mq:
                sc[t] = -(float(np.sum((pre - mp) ** 2)) + float(np.sum((post - mq) ** 2)))
            else:
                sc[t] = -1e9 + (mp - mq)
        out[name] = sc
    return out


def compute_trace_losses_p235(
    z_v: torch.Tensor,
    y_val: float,
    spec: P235ArmSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total_trace_loss, mil_bce, drop_bce, bag_logit) for one trace's valid step logits."""
    z_pool = cap_logits_1d(z_v, spec.logit_cap)
    bag_logit = softmin_lse_1d(z_pool, kappa=spec.kappa)
    y_t = z_v.new_tensor(float(y_val), dtype=torch.float32)
    mil_bce = F.binary_cross_entropy_with_logits(bag_logit, y_t)
    if float(spec.lambda_drop) > 0.0:
        d_hat = soft_prob_drop_score_1d(z_v, beta=spec.drop_beta)
        drop_bce = -(y_t * torch.log(1.0 - d_hat) + (1.0 - y_t) * torch.log(d_hat))
    else:
        drop_bce = mil_bce.new_zeros(())
    tot = mil_bce + float(spec.lambda_drop) * drop_bce
    return tot, mil_bce, drop_bce, bag_logit


def compute_pair_prefix_losses_p235(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    spec: P235ArmSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Return (total_pair_loss, pref_mil_bt, pref_drop_bt, margin_mil, h_int) on interior shared prefix [:h_int]."""
    m_pos = int(z_pos.numel())
    m_neg = int(z_neg.numel())
    h_int = max(1, min(m_pos, m_neg - int(spec.prefix_fail_trim)))
    zp_h = z_pos[:h_int]
    zn_h = z_neg[:h_int]

    margin_mil = softmin_lse_1d(cap_logits_1d(zp_h, spec.logit_cap), kappa=spec.kappa) - softmin_lse_1d(
        cap_logits_1d(zn_h, spec.logit_cap), kappa=spec.kappa
    )
    pref_mil_bt = F.softplus(-margin_mil)

    if float(spec.lambda_pref_drop) > 0.0:
        dp_h = soft_prob_drop_score_1d(zp_h, beta=spec.drop_beta)
        dn_h = soft_prob_drop_score_1d(zn_h, beta=spec.drop_beta)
        pref_drop_bt = F.softplus(-float(spec.pref_drop_scale) * (dn_h - dp_h))
    else:
        pref_drop_bt = pref_mil_bt.new_zeros(())

    tot = float(spec.lambda_prefix) * pref_mil_bt + float(spec.lambda_pref_drop) * pref_drop_bt
    return tot, pref_mil_bt, pref_drop_bt, margin_mil, h_int


def extract_same_task_pairs(batch_rows: Sequence[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return disjoint 1-to-1 same-(source, task_id) (pass_idx, fail_idx) pairs within a mini-batch."""
    by_key: dict[tuple[str, str], tuple[list[int], list[int]]] = collections.defaultdict(lambda: ([], []))
    order: list[tuple[str, str]] = []
    for idx, r in enumerate(batch_rows):
        key = (str(r.get("source") or ""), str(r.get("task_id") or ""))
        if key not in by_key:
            order.append(key)
        slot = 0 if int(r["outcome_y"]) == 1 else 1
        by_key[key][slot].append(idx)

    pairs: list[tuple[int, int]] = []
    for key in order:
        ps, ns = by_key[key]
        for p_idx, n_idx in zip(ps, ns):
            pairs.append((p_idx, n_idx))
    return pairs


def _pack_token_cost(lengths: Sequence[int], indices: Sequence[int], mode: str) -> int:
    if not indices:
        return 0
    if mode == "varlen":
        return sum(int(lengths[i]) for i in indices)
    return len(indices) * max(int(lengths[i]) for i in indices)


def plan_pair_copacked_groups(
    lengths: Sequence[int],
    pairs: Sequence[tuple[int, int]],
    *,
    pack_token_budget: int,
    pair_singlepass_budget: int,
    mode: str = "varlen",
    max_batch_size: int = 32,
) -> tuple[list[tuple[list[int], list[tuple[int, int]]]], list[tuple[int, int]]]:
    """Partition a mini-batch into single-pass co-packed groups plus rare oversized 2-trace GradCache pairs."""
    n_total = len(lengths)
    paired_set: set[int] = set()
    units: list[tuple[int, list[int], list[tuple[int, int]]]] = []
    oversized_pairs: list[tuple[int, int]] = []

    for p_idx, n_idx in pairs:
        paired_set.add(p_idx)
        paired_set.add(n_idx)
        cost = _pack_token_cost(lengths, (p_idx, n_idx), mode)
        if cost <= int(pair_singlepass_budget):
            units.append((cost, [p_idx, n_idx], [(p_idx, n_idx)]))
        else:
            oversized_pairs.append((p_idx, n_idx))

    for i in range(n_total):
        if i not in paired_set:
            units.append((int(lengths[i]), [i], []))

    units.sort(key=lambda u: (u[0], u[1][0]))

    singlepass_packs: list[tuple[list[int], list[tuple[int, int]]]] = []
    cur_indices: list[int] = []
    cur_pairs: list[tuple[int, int]] = []
    for _u_cost, u_idx, u_pairs in units:
        cand_indices = cur_indices + u_idx
        cand_cost = _pack_token_cost(lengths, cand_indices, mode)
        if cur_indices and (len(cand_indices) > int(max_batch_size) or cand_cost > int(pack_token_budget)):
            singlepass_packs.append((cur_indices, cur_pairs))
            cur_indices = list(u_idx)
            cur_pairs = list(u_pairs)
        else:
            cur_indices = cand_indices
            cur_pairs.extend(u_pairs)
    if cur_indices:
        singlepass_packs.append((cur_indices, cur_pairs))

    return singlepass_packs, oversized_pairs


def _score_valid_causal(head: StepValueHead, sh: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
    z_all = head(sh)
    if bool(vm.any().item()):
        return z_all[vm]
    return z_all


def compute_p235_batch_loss_from_hidden(
    head: StepValueHead,
    step_hidden_list: Sequence[torch.Tensor],
    valid_bools_list: Sequence[Sequence[bool]],
    batch_rows: Sequence[dict[str, Any]],
    spec: P235ArmSpec,
) -> dict[str, Any]:
    """Reference exact full-batch loss computation from per-trace step hidden states."""
    n_batch = len(batch_rows)
    if n_batch == 0:
        raise ValueError("Empty batch")
    device = step_hidden_list[0].device

    trace_losses: list[torch.Tensor] = []
    mil_vals: list[float] = []
    drop_vals: list[float] = []
    z_valid_list: list[torch.Tensor] = []
    correct = 0.0

    for sh, vb, row in zip(step_hidden_list, valid_bools_list, batch_rows):
        vm = torch.tensor(list(vb), dtype=torch.bool, device=device)
        z_v = _score_valid_causal(head, sh, vm)
        z_valid_list.append(z_v)
        y_val = float(int(row["outcome_y"]))
        tot_i, mil_i, drop_i, bag_l = compute_trace_losses_p235(z_v, y_val, spec)
        trace_losses.append(tot_i)
        mil_vals.append(float(mil_i.detach().item()))
        drop_vals.append(float(drop_i.detach().item()))
        b_val = float(bag_l.detach().item())
        correct += 1.0 if ((y_val > 0.5 and b_val > 0.0) or (y_val <= 0.5 and b_val <= 0.0)) else 0.0

    total_loss = torch.stack(trace_losses).mean()
    pref_mil_val = 0.0
    pref_drop_val = 0.0
    pair_acc = float("nan")
    mean_h = float("nan")
    n_pairs = 0

    has_pair_term = (float(spec.lambda_prefix) > 0.0) or (float(spec.lambda_pref_drop) > 0.0)
    if has_pair_term:
        pairs = extract_same_task_pairs(batch_rows)
        n_pairs = len(pairs)
        if pairs:
            pair_losses: list[torch.Tensor] = []
            pm_vals: list[float] = []
            pd_vals: list[float] = []
            hits = 0.0
            hs: list[int] = []
            for p_idx, n_idx in pairs:
                ptot, pmil, pdrop, margin, h_int = compute_pair_prefix_losses_p235(
                    z_valid_list[p_idx], z_valid_list[n_idx], spec
                )
                pair_losses.append(ptot)
                pm_vals.append(float(pmil.detach().item()))
                pd_vals.append(float(pdrop.detach().item()))
                hs.append(h_int)
                mv = float(margin.detach().item())
                hits += 1.0 if mv > 0.0 else (0.5 if mv == 0.0 else 0.0)
            total_loss = total_loss + torch.stack(pair_losses).mean()
            pref_mil_val = float(np.mean(pm_vals))
            pref_drop_val = float(np.mean(pd_vals))
            pair_acc = hits / float(n_pairs)
            mean_h = float(np.mean(hs))

    return {
        "loss": total_loss,
        "mil_bce": float(np.mean(mil_vals)),
        "drop_bce": float(np.mean(drop_vals)),
        "prefix_bt": pref_mil_val,
        "prefix_drop_bt": pref_drop_val,
        "acc05": correct / float(n_batch),
        "pair_acc": pair_acc,
        "n_pairs": n_pairs,
        "mean_h": mean_h,
    }


def _snapshot_rng(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return cpu_state, cuda_state


def _restore_rng(state: tuple[torch.Tensor, torch.Tensor | None], device: torch.device) -> None:
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if device.type == "cuda" and cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device=device)


def _extract_pack(
    model: nn.Module,
    g_encs: Sequence[AgenticEncodedTrace],
    device: torch.device,
    *,
    effective_mode: str,
    pad_token_id: int,
    pooling_mode: str,
) -> list[tuple[torch.Tensor, torch.Tensor, list[bool]]]:
    if effective_mode == "varlen":
        return extract_step_and_prompt_varlen(
            model, g_encs, device, pad_token_id=pad_token_id, pooling_mode=pooling_mode
        )
    return extract_step_and_prompt_padded(
        model, g_encs, device, pad_token_id=pad_token_id, pooling_mode=pooling_mode
    )


def _set_gc_for_pack(
    layers: Sequence[nn.Module] | None,
    pack_toks: int,
    *,
    n_layers: int,
    total_vram_gb: float,
    adaptive_gc: bool,
    fixed_gc_fraction: float,
    gb_per_layer_per_ktok: float,
) -> None:
    if layers is None:
        return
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


def run_p235_train_step(
    model: nn.Module,
    head: StepValueHead,
    batch_rows: Sequence[dict[str, Any]],
    batch_encoded: Sequence[AgenticEncodedTrace],
    optimizer: torch.optim.Optimizer,
    lora_params: Sequence[nn.Parameter],
    head_params: Sequence[nn.Parameter],
    device: torch.device,
    *,
    spec: P235ArmSpec,
    max_grad_norm: float = 1.0,
    pack_token_budget: int = 10240,
    pair_singlepass_budget: int = 20480,
    pack_mode: str = "varlen",
    pad_token_id: int = 0,
    adaptive_gc: bool = True,
    fixed_gc_fraction: float = 1.0,
    gb_per_layer_per_ktok: float = 0.255,
) -> dict[str, float]:
    """Execute one exact global-batch optimizer step via pair-co-packed single-pass + rare oversized 2-trace GradCache."""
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
    effective_mode = pack_mode if (pack_mode == "varlen" and _model_supports_varlen_pack(model)) else "padded"
    has_pair_term = (float(spec.lambda_prefix) > 0.0) or (float(spec.lambda_pref_drop) > 0.0)
    pairs = extract_same_task_pairs(batch_rows) if has_pair_term else []
    inv_global = 1.0 / float(global_bs)
    n_pairs = len(pairs)
    inv_pairs = (1.0 / float(n_pairs)) if n_pairs > 0 else 0.0

    singlepass_packs, oversized_pairs = plan_pair_copacked_groups(
        all_lens,
        pairs,
        pack_token_budget=pack_token_budget,
        pair_singlepass_budget=pair_singlepass_budget,
        mode=effective_mode,
    )

    mil_sum = torch.zeros((), dtype=torch.float32, device=device)
    drop_sum = torch.zeros((), dtype=torch.float32, device=device)
    pref_mil_sum = torch.zeros((), dtype=torch.float32, device=device)
    pref_drop_sum = torch.zeros((), dtype=torch.float32, device=device)
    correct_sum = torch.zeros((), dtype=torch.float32, device=device)
    pair_hit_sum = torch.zeros((), dtype=torch.float32, device=device)
    h_vals: list[int] = []

    # 1. Single-pass co-packed packs (pairs + singletons).
    for pack_indices, pack_pairs in singlepass_packs:
        g_encs = [batch_encoded[i] for i in pack_indices]
        pack_toks = _pack_token_cost(all_lens, pack_indices, effective_mode)
        _set_gc_for_pack(
            layers,
            pack_toks,
            n_layers=n_layers,
            total_vram_gb=total_vram_gb,
            adaptive_gc=adaptive_gc,
            fixed_gc_fraction=fixed_gc_fraction,
            gb_per_layer_per_ktok=gb_per_layer_per_ktok,
        )

        outs = _extract_pack(
            model, g_encs, device, effective_mode=effective_mode, pad_token_id=pad_token_id, pooling_mode=spec.pooling_mode
        )

        z_map: dict[int, torch.Tensor] = {}
        loss_pack = torch.zeros((), dtype=torch.float32, device=device)
        for gi, (sh, _ph, sv), enc_i in zip(pack_indices, outs, g_encs):
            y_val = float(int(batch_rows[gi]["outcome_y"]))
            vm = torch.tensor([bool(v and sc) for v, sc in zip(sv, enc_i.scoreable_mask)], dtype=torch.bool, device=device)
            z_v = _score_valid_causal(head, sh, vm)
            z_map[gi] = z_v
            tot_i, mil_i, drop_i, bag_l = compute_trace_losses_p235(z_v, y_val, spec)
            loss_pack = loss_pack + tot_i * inv_global
            mil_sum = mil_sum + mil_i.detach()
            drop_sum = drop_sum + drop_i.detach()
            is_pos = y_val > 0.5
            correct_sum = correct_sum + ((bag_l.detach() > 0.0) if is_pos else (bag_l.detach() <= 0.0)).float()

        for p_idx, n_idx in pack_pairs:
            ptot, pmil, pdrop, margin, h_int = compute_pair_prefix_losses_p235(z_map[p_idx], z_map[n_idx], spec)
            loss_pack = loss_pack + ptot * inv_pairs
            pref_mil_sum = pref_mil_sum + pmil.detach()
            pref_drop_sum = pref_drop_sum + pdrop.detach()
            m_det = margin.detach()
            pair_hit_sum = pair_hit_sum + (m_det > 0.0).float() + 0.5 * (m_det == 0.0).float()
            h_vals.append(h_int)

        loss_pack.backward()

    # 2. Rare oversized pairs (> pair_singlepass_budget): exact 2-trace RNG-restoring GradCache.
    for p_idx, n_idx in oversized_pairs:
        pair_ids = (p_idx, n_idx)
        saved_rngs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        sh_detached: list[torch.Tensor] = []
        vm_pair: list[torch.Tensor] = []

        with torch.no_grad():
            for gi in pair_ids:
                saved_rngs.append(_snapshot_rng(device))
                enc_i = batch_encoded[gi]
                outs = _extract_pack(
                    model, [enc_i], device, effective_mode=effective_mode, pad_token_id=pad_token_id, pooling_mode=spec.pooling_mode
                )
                sh, _ph, sv = outs[0]
                vm = torch.tensor([bool(v and sc) for v, sc in zip(sv, enc_i.scoreable_mask)], dtype=torch.bool, device=device)
                sh_detached.append(sh.detach().float())
                vm_pair.append(vm)
        end_rng = _snapshot_rng(device)

        h_leaves = [t.detach().requires_grad_(True) for t in sh_detached]
        with torch.enable_grad():
            loss_ov = torch.zeros((), dtype=torch.float32, device=device)
            z_pair: list[torch.Tensor] = []
            for slot, gi in enumerate(pair_ids):
                y_val = float(int(batch_rows[gi]["outcome_y"]))
                z_v = _score_valid_causal(head, h_leaves[slot], vm_pair[slot])
                z_pair.append(z_v)
                tot_i, mil_i, drop_i, bag_l = compute_trace_losses_p235(z_v, y_val, spec)
                loss_ov = loss_ov + tot_i * inv_global
                mil_sum = mil_sum + mil_i.detach()
                drop_sum = drop_sum + drop_i.detach()
                is_pos = y_val > 0.5
                correct_sum = correct_sum + ((bag_l.detach() > 0.0) if is_pos else (bag_l.detach() <= 0.0)).float()

            ptot, pmil, pdrop, margin, h_int = compute_pair_prefix_losses_p235(z_pair[0], z_pair[1], spec)
            loss_ov = loss_ov + ptot * inv_pairs
            pref_mil_sum = pref_mil_sum + pmil.detach()
            pref_drop_sum = pref_drop_sum + pdrop.detach()
            m_det = margin.detach()
            pair_hit_sum = pair_hit_sum + (m_det > 0.0).float() + 0.5 * (m_det == 0.0).float()
            h_vals.append(h_int)
            loss_ov.backward()

        h_grads = [(hl.grad.detach() if hl.grad is not None else torch.zeros_like(hl)) for hl in h_leaves]
        del h_leaves, sh_detached

        for gi, rng_s, h_g in zip(pair_ids, saved_rngs, h_grads):
            _restore_rng(rng_s, device)
            enc_i = batch_encoded[gi]
            _set_gc_for_pack(
                layers,
                len(enc_i.input_ids),
                n_layers=n_layers,
                total_vram_gb=total_vram_gb,
                adaptive_gc=adaptive_gc,
                fixed_gc_fraction=fixed_gc_fraction,
                gb_per_layer_per_ktok=gb_per_layer_per_ktok,
            )
            outs = _extract_pack(
                model, [enc_i], device, effective_mode=effective_mode, pad_token_id=pad_token_id, pooling_mode=spec.pooling_mode
            )
            sh, _ph, _sv = outs[0]
            sh.float().backward(h_g)
        _restore_rng(end_rng, device)

    gn_lora, gn_head = clip_decoupled_grads(lora_params, head_params, max_grad_norm)
    optimizer.step()

    mil_val = float(mil_sum.cpu().item()) * inv_global
    drop_val = float(drop_sum.cpu().item()) * inv_global
    pm_val = (float(pref_mil_sum.cpu().item()) * inv_pairs) if n_pairs > 0 else 0.0
    pd_val = (float(pref_drop_sum.cpu().item()) * inv_pairs) if n_pairs > 0 else 0.0
    acc_val = float(correct_sum.cpu().item()) * inv_global
    p_acc = (float(pair_hit_sum.cpu().item()) * inv_pairs) if n_pairs > 0 else float("nan")
    tot_loss = (
        mil_val
        + float(spec.lambda_drop) * drop_val
        + float(spec.lambda_prefix) * pm_val
        + float(spec.lambda_pref_drop) * pd_val
    )
    return {
        "loss": tot_loss,
        "mil_bce": mil_val,
        "drop_bce": drop_val,
        "prefix_bt": pm_val,
        "prefix_drop_bt": pd_val,
        "acc05": acc_val,
        "pair_acc": p_acc,
        "n_pairs": float(n_pairs),
        "n_gradcache_pairs": float(len(oversized_pairs)),
        "mean_h": float(np.mean(h_vals)) if h_vals else float("nan"),
        "gn_lora": gn_lora,
        "gn_head": gn_head,
        "n_local_packs": float(len(singlepass_packs) + len(oversized_pairs)),
    }


@torch.no_grad()
def score_split_p235(
    model: nn.Module,
    head: StepValueHead,
    rows: Sequence[dict[str, Any]],
    encoded_list: Sequence[AgenticEncodedTrace],
    device: torch.device,
    *,
    spec: P235ArmSpec,
    desc: str = "eval",
    eval_token_budget: int = 32768,
    pack_mode: str = "varlen",
    pad_token_id: int = 0,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Score a split with causal StepValueHead, returning per-step logits z, prompt z0, and capped bag_logit."""
    model.eval()
    head.eval()
    backbone = get_backbone(model)
    layers = getattr(backbone, "layers", None)
    if layers is not None:
        apply_layer_grad_ckpt(layers, 0.0)

    n = len(rows)
    if n == 0:
        return []
    effective_mode = pack_mode if (pack_mode == "varlen" and _model_supports_varlen_pack(model)) else "padded"
    lengths = [len(e.input_ids) for e in encoded_list]
    packs = pack_indices_by_token_budget(lengths, eval_token_budget, mode=effective_mode)

    scored_map: dict[int, dict[str, Any]] = {}
    pbar = tqdm(packs, desc=desc, leave=False, disable=not show_progress)
    for pack_pos in pbar:
        g_encs = [encoded_list[i] for i in pack_pos]
        outs = _extract_pack(
            model, g_encs, device, effective_mode=effective_mode, pad_token_id=pad_token_id, pooling_mode=spec.pooling_mode
        )
        for gi, (sh, ph, sv), enc_i in zip(pack_pos, outs, g_encs):
            r = rows[gi]
            z_all = head(sh).detach().cpu().tolist()
            z0_val = float(head(ph).detach().cpu().item())
            z_full = scatter_encoded_scores_to_full_trace(z_all, enc_i.orig_step_indices, len(r["steps"]))
            valid_mask_full = [
                str(st.get("agent") or "").strip().lower() not in ("user", "human")
                for st in r["steps"]
            ]
            z_sc = [float(z) for z, m in zip(z_full, valid_mask_full) if m]
            bag_l = softmin_lse_np(cap_logits_np(z_sc, spec.logit_cap), kappa=spec.kappa)
            scored_map[gi] = {
                "id": str(r["id"]),
                "task_id": str(r.get("task_id", r["id"])),
                "source": str(r.get("source", "")),
                "outcome_y": int(r.get("outcome_y", 0)),
                "step_logits": [round(float(x), 5) for x in z_full],
                "scoreable_mask": valid_mask_full,
                "z0": round(z0_val, 5),
                "bag_logit": round(bag_l, 5),
                "gt_orig": r.get("gt_orig"),
            }
    return [scored_map[i] for i in range(n)]
