"""Core loss, zero-compromise co-packed single-pass / GradCache step, and batched evaluator for C010 `p234_method_design`.

Inputs
    model           Qwen3.5-9B bf16 backbone with FastLoRALinear (lm_head dropped)
    head            BilinearLookaheadStepHead (lookahead_window in {0, 2}, rank=64)
    batch_rows      Mini-batch of 16 paired pass/fail trajectory dicts (source, task_id, outcome_y, steps)
    batch_encoded   Aligned AgenticEncodedTrace list
    spec            P234ArmSpec (kappa=1.0, lookahead_window in {0, 2}, lambda_prefix in {0.0, 0.25})

Outputs
    P234ArmSpec                          Immutable specification of an arm in the 2x2x2 factorial
    softmin_lse_1d / softmin_lse_np      Length-invariant Soft-Min MIL pooling (torch + exact NumPy mirror)
    extract_same_task_pairs              Disjoint 1-to-1 same-(source, task_id) (pass, fail) sibling pairs in a batch
    plan_pair_copacked_groups            Partitions a batch into co-packable single-pass units + rare oversized GradCache pairs
    compute_p234_batch_loss_from_hidden  Exact L_MIL + lambda_prefix * L_prefix (horizon-isolated at H=min(M+, M-))
    run_p234_train_step                  Zero-compromise single-pass co-packed backprop (+ rare 2-trace GradCache fallback)
    score_split_p234                     Batched varlen/padded evaluator explicitly forwarding valid_mask + causal z0
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.experiments.c010_agentic_mil_full.p234_method_design.heads_p234 import BilinearLookaheadStepHead
from src.utils.agentic_mil_engine import clip_decoupled_grads, scatter_encoded_scores_to_full_trace
from src.utils.agentic_v2 import AgenticEncodedTrace
from src.utils.fast_mil_engine import (
    _model_supports_varlen_pack,
    apply_layer_grad_ckpt,
    compute_adaptive_gc_fraction,
    extract_step_and_prompt_padded,
    extract_step_and_prompt_varlen,
    pack_indices_by_token_budget,
    shard_indices_lpt,
    sync_ddp_grads,
)
from src.utils.step_value_lora import get_backbone


@dataclass(frozen=True)
class P234ArmSpec:
    """Locked Pillar 1 Soft-Min (kappa=1.0) + Pillar 2 Centered Lookahead + Pillar 5 Shared-Prefix Sibling Contrast spec."""

    kappa: float = 1.0
    lookahead_window: int = 0
    lookahead_rank: int = 64
    lookahead_center: bool = True
    lookahead_cap: float = 2.0
    lambda_prefix: float = 0.0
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
    """Partition a mini-batch into single-pass co-packed groups plus rare oversized pairs needing 2-trace GradCache.

    Zero-compromise guarantee:
      - Every index in `range(len(lengths))` appears in EXACTLY ONE group (either a single-pass pack or one oversized pair).
      - Every sibling pair `(p, n)` with `cost(p, n) <= pair_singlepass_budget` stays 100% intact inside a single
        forward+backward pack (ZERO second forward pass, ZERO RNG recompute!).
      - Multiple small pairs and unpaired singletons are greedily packed together up to `pack_token_budget`
        so GPU tensor-core occupancy matches `lambda=0`.
      - Only rare oversized pairs (`cost(p, n) > pair_singlepass_budget`) fall back to 2-trace RNG-restoring GradCache.
    """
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

    # Sort ascending by token cost so short units pack tightly into `pack_token_budget`.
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


def compute_p234_batch_loss_from_hidden(
    head: BilinearLookaheadStepHead,
    step_hidden_list: Sequence[torch.Tensor],
    valid_bools_list: Sequence[Sequence[bool]],
    batch_rows: Sequence[dict[str, Any]],
    spec: P234ArmSpec,
) -> dict[str, Any]:
    """Compute exact L_MIL + lambda_prefix * L_prefix from per-trace step hidden states.

    Horizon isolation guarantee:
      For each same-task pair (i+, i-) with valid step counts (M+, M-), H = max(1, min(M+, M-)).
      Both siblings are sliced to their first H valid steps BEFORE applying lookahead, so no step
      beyond H can leak into `z^-_{1:H}` or `z^+_{1:H}`, and both prefixes share identical boundary geometry.
    """
    n_batch = len(batch_rows)
    if n_batch == 0:
        raise ValueError("Empty batch")
    if len(step_hidden_list) != n_batch or len(valid_bools_list) != n_batch:
        raise ValueError("step_hidden_list, valid_bools_list, and batch_rows must have identical length")

    device = step_hidden_list[0].device
    mil_losses: list[torch.Tensor] = []
    valid_masks: list[torch.Tensor] = []
    valid_counts: list[int] = []
    correct_count = 0.0

    for sh, vb, row in zip(step_hidden_list, valid_bools_list, batch_rows):
        vm = torch.tensor(list(vb), dtype=torch.bool, device=device)
        has_valid = bool(vm.any().item())
        m_valid = int(vm.sum().item()) if has_valid else int(sh.shape[0])
        valid_masks.append(vm)
        valid_counts.append(max(1, m_valid))

        z_v = head.forward_valid_steps(sh, valid_mask=vm)
        bag_logit = softmin_lse_1d(z_v, kappa=spec.kappa)
        y_val = float(int(row["outcome_y"]))
        y_t = torch.tensor(y_val, dtype=torch.float32, device=device)
        mil_losses.append(F.binary_cross_entropy_with_logits(bag_logit, y_t))

        b_val = float(bag_logit.detach().item())
        correct_count += 1.0 if ((y_val > 0.5 and b_val > 0.0) or (y_val <= 0.5 and b_val <= 0.0)) else 0.0

    mil_loss = torch.stack(mil_losses).mean()
    prefix_loss = mil_loss.new_zeros(())
    pair_acc = float("nan")
    n_pairs = 0
    mean_h = float("nan")

    if float(spec.lambda_prefix) > 0.0:
        pairs = extract_same_task_pairs(batch_rows)
        n_pairs = len(pairs)
        if pairs:
            pref_losses: list[torch.Tensor] = []
            pair_hits = 0.0
            h_vals: list[int] = []
            one_t = torch.ones((), dtype=torch.float32, device=device)
            for p_idx, n_idx in pairs:
                h_shared = max(1, min(valid_counts[p_idx], valid_counts[n_idx]))
                h_vals.append(h_shared)
                z_pos_h = head.forward_valid_steps(
                    step_hidden_list[p_idx],
                    valid_mask=valid_masks[p_idx],
                    horizon=h_shared,
                )
                z_neg_h = head.forward_valid_steps(
                    step_hidden_list[n_idx],
                    valid_mask=valid_masks[n_idx],
                    horizon=h_shared,
                )
                margin = softmin_lse_1d(z_pos_h, kappa=spec.kappa) - softmin_lse_1d(z_neg_h, kappa=spec.kappa)
                pref_losses.append(F.binary_cross_entropy_with_logits(margin, one_t))
                m_val = float(margin.detach().item())
                pair_hits += 1.0 if m_val > 0.0 else (0.5 if m_val == 0.0 else 0.0)
            prefix_loss = torch.stack(pref_losses).mean()
            pair_acc = pair_hits / float(n_pairs)
            mean_h = float(np.mean(h_vals))

    total_loss = mil_loss + float(spec.lambda_prefix) * prefix_loss
    return {
        "loss": total_loss,
        "mil_bce": float(mil_loss.detach().item()),
        "prefix_bt": float(prefix_loss.detach().item()),
        "acc05": correct_count / float(n_batch),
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
            model,
            g_encs,
            device,
            pad_token_id=pad_token_id,
            pooling_mode=pooling_mode,
        )
    return extract_step_and_prompt_padded(
        model,
        g_encs,
        device,
        pad_token_id=pad_token_id,
        pooling_mode=pooling_mode,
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


def run_p234_train_step(
    model: nn.Module,
    head: BilinearLookaheadStepHead,
    batch_rows: Sequence[dict[str, Any]],
    batch_encoded: Sequence[AgenticEncodedTrace],
    optimizer: torch.optim.Optimizer,
    lora_params: Sequence[nn.Parameter],
    head_params: Sequence[nn.Parameter],
    device: torch.device,
    *,
    spec: P234ArmSpec,
    max_grad_norm: float = 1.0,
    pack_token_budget: int = 10240,
    pair_singlepass_budget: int = 20480,
    pack_mode: str = "varlen",
    pad_token_id: int = 0,
    adaptive_gc: bool = True,
    fixed_gc_fraction: float = 1.0,
    gb_per_layer_per_ktok: float = 0.255,
    rank: int = 0,
    world_size: int = 1,
    ddp_backend: str = "gloo",
) -> dict[str, float]:
    """Execute one exact global-batch optimizer step for `p234_method_design`.

    - When `spec.lambda_prefix == 0.0` (or `n_pairs == 0`): single-pass varlen micro-packed forward+backward.
    - When `spec.lambda_prefix > 0.0` and `n_pairs > 0`:
        1. Co-packs every same-task sibling pair `(p, n)` with `cost(p, n) <= pair_singlepass_budget` intact inside
           a single-pass forward+backward pack alongside unpaired singletons (ZERO second forward pass!).
        2. Only rare oversized pairs (`cost(p, n) > pair_singlepass_budget`) run exact 2-trace RNG-restoring
           2-phase `GradCache` (1 trace at a time in VRAM), keeping peak VRAM <= ~62 GB on 80 GB H100.
      Gradients are mathematically identical to unchunked full-batch `.backward()` on every parameter.
    """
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
    pairs = extract_same_task_pairs(batch_rows) if float(spec.lambda_prefix) > 0.0 else []
    inv_global = 1.0 / float(global_bs)

    # ---- Fast path: pure MIL (lambda_prefix == 0 or no same-task pairs in batch) ----
    if float(spec.lambda_prefix) <= 0.0 or not pairs:
        local_indices = shard_indices_lpt(all_lens, world_size, rank)
        local_lens = [all_lens[i] for i in local_indices]
        local_packs = pack_indices_by_token_budget(local_lens, pack_token_budget, mode=effective_mode)

        bce_sum = torch.zeros((), dtype=torch.float32, device=device)
        correct_sum = torch.zeros((), dtype=torch.float32, device=device)

        for pack_local_pos in local_packs:
            pack_global_idx = [local_indices[p] for p in pack_local_pos]
            g_encs = [batch_encoded[i] for i in pack_global_idx]
            g_rows = [batch_rows[i] for i in pack_global_idx]
            pack_toks = _pack_token_cost(all_lens, pack_global_idx, effective_mode)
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
                model,
                g_encs,
                device,
                effective_mode=effective_mode,
                pad_token_id=pad_token_id,
                pooling_mode=spec.pooling_mode,
            )

            loss_pack = torch.zeros((), dtype=torch.float32, device=device)
            for (sh, _ph, sv), enc_i, r_i in zip(outs, g_encs, g_rows):
                y_val = float(int(r_i["outcome_y"]))
                vm = torch.tensor(
                    [bool(v and sc) for v, sc in zip(sv, enc_i.scoreable_mask)],
                    dtype=torch.bool,
                    device=device,
                )
                z_v = head.forward_valid_steps(sh, valid_mask=vm)
                bag_logit = softmin_lse_1d(z_v, kappa=spec.kappa)
                y_t = torch.tensor(y_val, dtype=torch.float32, device=device)
                bce_i = F.binary_cross_entropy_with_logits(bag_logit, y_t)
                loss_pack = loss_pack + bce_i * inv_global
                bce_sum = bce_sum + bce_i.detach()
                is_pos = y_val > 0.5
                correct_sum = correct_sum + ((bag_logit.detach() > 0.0) if is_pos else (bag_logit.detach() <= 0.0)).float()

            loss_pack.backward()

        all_trainable = list(lora_params) + list(head_params)
        if int(world_size) > 1:
            sync_ddp_grads(all_trainable, world_size, backend=ddp_backend, average=False)
            metrics_vec = torch.stack([bce_sum, correct_sum])
            if ddp_backend != "nccl":
                metrics_vec = metrics_vec.cpu()
            dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM)
            bce_val = float(metrics_vec[0].item()) * inv_global
            acc_val = float(metrics_vec[1].item()) * inv_global
        else:
            metrics_cpu = torch.stack([bce_sum, correct_sum]).cpu().tolist()
            bce_val = float(metrics_cpu[0]) * inv_global
            acc_val = float(metrics_cpu[1]) * inv_global

        gn_lora, gn_head = clip_decoupled_grads(lora_params, head_params, max_grad_norm)
        optimizer.step()
        return {
            "loss": bce_val,
            "mil_bce": bce_val,
            "prefix_bt": 0.0,
            "acc05": acc_val,
            "pair_acc": float("nan"),
            "n_pairs": 0.0,
            "n_gradcache_pairs": 0.0,
            "mean_h": float("nan"),
            "gn_lora": gn_lora,
            "gn_head": gn_head,
            "n_local_packs": float(len(local_packs)),
        }

    # ---- Optimized Zero-Compromise Pair-Co-Packed + Rare Oversized 2-Trace GradCache ----
    if int(world_size) > 1:
        raise NotImplementedError(
            "p234_method_design with lambda_prefix > 0 runs 1 GPU per arm (NPROC=1); multi-GPU DDP is not enabled."
        )

    n_pairs = len(pairs)
    inv_pairs = 1.0 / float(n_pairs)
    lam_over_pairs = float(spec.lambda_prefix) * inv_pairs
    one_t = torch.ones((), dtype=torch.float32, device=device)

    singlepass_packs, oversized_pairs = plan_pair_copacked_groups(
        all_lens,
        pairs,
        pack_token_budget=pack_token_budget,
        pair_singlepass_budget=pair_singlepass_budget,
        mode=effective_mode,
    )

    bce_sum = torch.zeros((), dtype=torch.float32, device=device)
    pref_sum = torch.zeros((), dtype=torch.float32, device=device)
    correct_sum = torch.zeros((), dtype=torch.float32, device=device)
    pair_hit_sum = torch.zeros((), dtype=torch.float32, device=device)
    h_vals: list[int] = []

    # 1. Single-pass packs: co-packed sibling pairs + unpaired singletons (ONE forward + ONE backward!).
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
            model,
            g_encs,
            device,
            effective_mode=effective_mode,
            pad_token_id=pad_token_id,
            pooling_mode=spec.pooling_mode,
        )

        sh_map: dict[int, torch.Tensor] = {}
        vm_map: dict[int, torch.Tensor] = {}
        vc_map: dict[int, int] = {}
        loss_pack = torch.zeros((), dtype=torch.float32, device=device)

        for gi, (sh, _ph, sv), enc_i in zip(pack_indices, outs, g_encs):
            row_i = batch_rows[gi]
            y_val = float(int(row_i["outcome_y"]))
            valid_bools = [bool(v and sc) for v, sc in zip(sv, enc_i.scoreable_mask)]
            vm = torch.tensor(valid_bools, dtype=torch.bool, device=device)
            has_valid = any(valid_bools)
            m_valid = max(1, sum(valid_bools) if has_valid else int(sh.shape[0]))
            sh_map[gi] = sh
            vm_map[gi] = vm
            vc_map[gi] = m_valid

            z_v = head.forward_valid_steps(sh, valid_mask=vm)
            bag_logit = softmin_lse_1d(z_v, kappa=spec.kappa)
            y_t = torch.tensor(y_val, dtype=torch.float32, device=device)
            bce_i = F.binary_cross_entropy_with_logits(bag_logit, y_t)
            loss_pack = loss_pack + bce_i * inv_global
            bce_sum = bce_sum + bce_i.detach()
            is_pos = y_val > 0.5
            correct_sum = correct_sum + ((bag_logit.detach() > 0.0) if is_pos else (bag_logit.detach() <= 0.0)).float()

        for p_idx, n_idx in pack_pairs:
            h_shared = max(1, min(vc_map[p_idx], vc_map[n_idx]))
            h_vals.append(h_shared)
            z_pos_h = head.forward_valid_steps(sh_map[p_idx], valid_mask=vm_map[p_idx], horizon=h_shared)
            z_neg_h = head.forward_valid_steps(sh_map[n_idx], valid_mask=vm_map[n_idx], horizon=h_shared)
            margin = softmin_lse_1d(z_pos_h, kappa=spec.kappa) - softmin_lse_1d(z_neg_h, kappa=spec.kappa)
            p_loss = F.binary_cross_entropy_with_logits(margin, one_t)
            loss_pack = loss_pack + p_loss * lam_over_pairs
            pref_sum = pref_sum + p_loss.detach()
            m_det = margin.detach()
            pair_hit_sum = pair_hit_sum + (m_det > 0.0).float() + 0.5 * (m_det == 0.0).float()

        loss_pack.backward()

    # 2. Rare oversized pairs (> pair_singlepass_budget): exact 2-trace RNG-restoring GradCache (1 trace at a time).
    for p_idx, n_idx in oversized_pairs:
        pair_ids = (p_idx, n_idx)
        saved_rngs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        sh_detached: list[torch.Tensor] = []
        vm_pair: list[torch.Tensor] = []
        vc_pair: list[int] = []

        with torch.no_grad():
            for gi in pair_ids:
                saved_rngs.append(_snapshot_rng(device))
                enc_i = batch_encoded[gi]
                outs = _extract_pack(
                    model,
                    [enc_i],
                    device,
                    effective_mode=effective_mode,
                    pad_token_id=pad_token_id,
                    pooling_mode=spec.pooling_mode,
                )
                sh, _ph, sv = outs[0]
                valid_bools = [bool(v and sc) for v, sc in zip(sv, enc_i.scoreable_mask)]
                vm = torch.tensor(valid_bools, dtype=torch.bool, device=device)
                has_valid = any(valid_bools)
                m_valid = max(1, sum(valid_bools) if has_valid else int(sh.shape[0]))
                sh_detached.append(sh.detach().float())
                vm_pair.append(vm)
                vc_pair.append(m_valid)
        end_rng = _snapshot_rng(device)

        h_leaves = [t.detach().requires_grad_(True) for t in sh_detached]
        with torch.enable_grad():
            loss_ov = torch.zeros((), dtype=torch.float32, device=device)
            for slot, gi in enumerate(pair_ids):
                y_val = float(int(batch_rows[gi]["outcome_y"]))
                z_v = head.forward_valid_steps(h_leaves[slot], valid_mask=vm_pair[slot])
                bag_logit = softmin_lse_1d(z_v, kappa=spec.kappa)
                y_t = torch.tensor(y_val, dtype=torch.float32, device=device)
                bce_i = F.binary_cross_entropy_with_logits(bag_logit, y_t)
                loss_ov = loss_ov + bce_i * inv_global
                bce_sum = bce_sum + bce_i.detach()
                is_pos = y_val > 0.5
                correct_sum = correct_sum + ((bag_logit.detach() > 0.0) if is_pos else (bag_logit.detach() <= 0.0)).float()

            h_shared = max(1, min(vc_pair[0], vc_pair[1]))
            h_vals.append(h_shared)
            z_pos_h = head.forward_valid_steps(h_leaves[0], valid_mask=vm_pair[0], horizon=h_shared)
            z_neg_h = head.forward_valid_steps(h_leaves[1], valid_mask=vm_pair[1], horizon=h_shared)
            margin = softmin_lse_1d(z_pos_h, kappa=spec.kappa) - softmin_lse_1d(z_neg_h, kappa=spec.kappa)
            p_loss = F.binary_cross_entropy_with_logits(margin, one_t)
            loss_ov = loss_ov + p_loss * lam_over_pairs
            pref_sum = pref_sum + p_loss.detach()
            m_det = margin.detach()
            pair_hit_sum = pair_hit_sum + (m_det > 0.0).float() + 0.5 * (m_det == 0.0).float()
            loss_ov.backward()

        h_grads = [
            (hl.grad.detach() if hl.grad is not None else torch.zeros_like(hl))
            for hl in h_leaves
        ]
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
                model,
                [enc_i],
                device,
                effective_mode=effective_mode,
                pad_token_id=pad_token_id,
                pooling_mode=spec.pooling_mode,
            )
            surrogate = (outs[0][0].float() * h_g).sum()
            surrogate.backward()

        _restore_rng(end_rng, device)

    metrics_cpu = torch.stack([bce_sum, pref_sum, correct_sum, pair_hit_sum]).cpu().tolist()
    mil_val = float(metrics_cpu[0]) * inv_global
    pref_val = float(metrics_cpu[1]) * inv_pairs
    acc_val = float(metrics_cpu[2]) * inv_global
    pair_acc_val = float(metrics_cpu[3]) * inv_pairs

    gn_lora, gn_head = clip_decoupled_grads(lora_params, head_params, max_grad_norm)
    optimizer.step()

    return {
        "loss": mil_val + float(spec.lambda_prefix) * pref_val,
        "mil_bce": mil_val,
        "prefix_bt": pref_val,
        "acc05": acc_val,
        "pair_acc": pair_acc_val,
        "n_pairs": float(n_pairs),
        "n_gradcache_pairs": float(len(oversized_pairs)),
        "mean_h": float(np.mean(h_vals)) if h_vals else float("nan"),
        "gn_lora": gn_lora,
        "gn_head": gn_head,
        "n_local_packs": float(len(singlepass_packs) + 2 * len(oversized_pairs)),
    }


@torch.inference_mode()
def score_split_p234(
    model: nn.Module,
    head: BilinearLookaheadStepHead,
    rows: Sequence[dict[str, Any]],
    encoded_list: Sequence[AgenticEncodedTrace],
    device: torch.device,
    *,
    spec: P234ArmSpec,
    eval_token_budget: int = 32768,
    pack_mode: str = "varlen",
    pad_token_id: int = 0,
    rank: int = 0,
    world_size: int = 1,
    desc: str = "Scoring",
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Batched length-sorted evaluator explicitly forwarding `valid_mask` to `BilinearLookaheadStepHead`."""
    if len(rows) != len(encoded_list):
        raise ValueError(f"rows ({len(rows)}) and encoded_list ({len(encoded_list)}) length mismatch")
    if not rows:
        return []

    model.eval()
    head.eval()

    all_lens = [len(e.input_ids) for e in encoded_list]
    local_indices = shard_indices_lpt(all_lens, world_size, rank)
    local_lens = [all_lens[i] for i in local_indices]
    effective_mode = pack_mode if (pack_mode == "varlen" and _model_supports_varlen_pack(model)) else "padded"
    local_packs = pack_indices_by_token_budget(local_lens, eval_token_budget, mode=effective_mode)

    local_scored: list[tuple[int, dict[str, Any]]] = []
    iterator = tqdm(local_packs, desc=desc, leave=False) if (show_progress and int(rank) == 0) else local_packs

    for pack_local_pos in iterator:
        pack_global_idx = [local_indices[p] for p in pack_local_pos]
        g_encs = [encoded_list[i] for i in pack_global_idx]
        outs = _extract_pack(
            model,
            g_encs,
            device,
            effective_mode=effective_mode,
            pad_token_id=pad_token_id,
            pooling_mode=spec.pooling_mode,
        )

        for gi, (step_h, prompt_h, step_valid), enc in zip(pack_global_idx, outs, g_encs):
            r = rows[gi]
            valid_t = torch.tensor(
                [bool(v and sc) for v, sc in zip(step_valid, enc.scoreable_mask)],
                dtype=torch.bool,
                device=device,
            )
            z_all = head.forward_all_steps(step_h, valid_mask=valid_t)
            z_v = z_all[valid_t] if bool(valid_t.any().item()) else z_all
            bag_logit = float(softmin_lse_1d(z_v, kappa=spec.kappa).detach().float().item())
            z0 = float(head.forward_prompt(prompt_h).detach().float().squeeze().item())
            z_enc = z_all.detach().float().cpu().tolist()

            n_steps = len(r["steps"])
            z_full = scatter_encoded_scores_to_full_trace(z_enc, enc.orig_step_indices, n_steps, fill_value=0.0)
            kept_orig = set(enc.orig_step_indices)
            eff_mask = [
                bool((i in kept_orig) and (str(st.get("agent") or "").strip().lower() not in ("user", "human")))
                for i, st in enumerate(r["steps"])
            ]
            rec: dict[str, Any] = {
                "id": str(r["id"]),
                "task_id": str(r.get("task_id") or r["id"]),
                "source": str(r.get("source") or r.get("split") or "unknown"),
                "outcome_y": int(r.get("outcome_y", 0)),
                "bag_logit": bag_logit,
                "z0": z0,
                "step_logits": z_full,
                "scoreable_mask": eff_mask,
                "truncated": bool(enc.truncated),
                "n_tokens": len(enc.input_ids),
            }
            if "gt_orig" in r:
                rec["gt_orig"] = int(r["gt_orig"])
            local_scored.append((gi, rec))

    if int(world_size) > 1 and dist.is_initialized():
        gathered: list[list[tuple[int, dict[str, Any]]]] = [None] * int(world_size)  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_scored)
        merged: list[tuple[int, dict[str, Any]]] = []
        for part in gathered:
            merged.extend(part)
    else:
        merged = local_scored

    merged.sort(key=lambda pair: pair[0])
    return [rec for _, rec in merged]
