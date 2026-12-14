"""Shared core for M3 Length-Invariant Soft-Min MIL on multi-agent trajectories (C006).

Inputs
    record        normalized agentic trajectory dict (id, task_id, source, prompt, steps,
                  outcome_y, scoreable_mask, target_steps, ...)
    tokenizer     fast HuggingFace tokenizer (e.g., Qwen3.5-9B)
    model / head  Qwen3_5ForCausalLM (backbone only, lm_head dropped) + StepValueHead

Outputs
    format_and_encode_agentic_trace  role-aware head+tail per-step token truncation with dynamic
                                     proportional shrinking so zero steps are ever dropped
    aggregate_softmin_lse            M3 length-invariant smooth-min bag pass logit
    compute_agentic_readouts         prob_drop, first_error_post, neg_logit over scoreable turns
    eval_topk_hit                    Top-1 / Top-3 / Top-5 exact & any-hit accuracy + random chance
    save_agentic_m3_ckpt / load_agentic_m3_ckpt  compact LoRA + StepValueHead checkpoint I/O
"""

from __future__ import annotations

import collections
import math
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.gen_ab_lora import EncodedTrace, get_adapter_state_dict, load_lora_adapter


DEFAULT_OBS_AGENTS = frozenset({"websurfer", "computerterminal", "filesurfer", "user", "human"})


def _truncate_ids_head_tail(
    token_ids: list[int],
    max_tokens: int,
    head_ratio: float,
    ellipsis_ids: list[int],
) -> tuple[list[int], bool]:
    """Truncate a token sequence keeping head and tail portions around an ellipsis marker."""
    if len(token_ids) <= max_tokens:
        return token_ids, False
    if max_tokens <= len(ellipsis_ids) + 2:
        return token_ids[:max_tokens], True
    budget = max_tokens - len(ellipsis_ids)
    n_head = max(1, int(round(budget * head_ratio)))
    n_tail = max(1, budget - n_head)
    if n_head + n_tail > budget:
        n_head = budget - n_tail
    return token_ids[:n_head] + ellipsis_ids + token_ids[-n_tail:], True


def _is_obs_agent(agent: str, obs_agents: frozenset[str]) -> bool:
    low = str(agent or "").strip().lower()
    if low in obs_agents:
        return True
    for key in ("websurfer", "computerterminal", "filesurfer"):
        if key in low:
            return True
    return False


def format_and_encode_agentic_trace(
    prompt: str,
    steps: Sequence[dict[str, Any]],
    tokenizer,
    *,
    max_seq_len: int = 16384,
    obs_max_tokens: int = 512,
    reason_max_tokens: int = 1024,
    head_ratio: float = 0.6,
    obs_agents: Sequence[str] | None = None,
    dynamic_shrink_to_fit: bool = True,
    max_prompt_tokens: int = 1024,
    append_eos: bool = True,
) -> EncodedTrace:
    """Tokenize an agentic trajectory with exact per-step spans and zero dropped steps.

    Each step is encoded as `\\n\\n[Step {idx} | {agent}]\\n{content}` (with step content
    head+tail truncated to its role cap). If the total sequence still exceeds `max_seq_len`
    and `dynamic_shrink_to_fit` is True, per-step token budgets are shrunk proportionally so
    every step remains inside `max_seq_len` with a non-empty span.
    """
    if len(steps) == 0:
        raise ValueError("Agentic trace must contain at least one step")

    obs_set = frozenset(a.lower() for a in obs_agents) if obs_agents is not None else DEFAULT_OBS_AGENTS
    ellipsis_ids: list[int] = list(tokenizer.encode("\n... [truncated] ...\n", add_special_tokens=False))
    sep_ids: list[int] = list(tokenizer.encode("\n\n", add_special_tokens=False))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_reserve = 1 if (append_eos and eos_id is not None) else 0

    prompt_text = f"Task:\n{str(prompt or '').strip()}\n\nTrajectory:"
    prompt_ids: list[int] = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    prompt_cap = min(max_prompt_tokens, max(64, max_seq_len // 8))
    prompt_ids, prompt_trunc = _truncate_ids_head_tail(prompt_ids, prompt_cap, head_ratio, ellipsis_ids)
    if len(prompt_ids) == 0:
        prompt_ids = list(tokenizer.encode("Task:", add_special_tokens=False)) or [0]

    # Tokenize headers and step contents independently so caps never cut headers or step boundaries.
    header_ids_list: list[list[int]] = []
    content_ids_list: list[list[int]] = []
    role_caps: list[int] = []
    for pos_idx, st in enumerate(steps):
        step_idx = st.get("index", pos_idx)
        agent = str(st.get("agent") or st.get("role") or "Agent").strip()
        content = str(st.get("content") or "").strip()
        hdr_prefix = "\n\n" if pos_idx > 0 else "\n"
        hdr_ids = list(tokenizer.encode(f"{hdr_prefix}[Step {step_idx} | {agent}]\n", add_special_tokens=False))
        c_ids = list(tokenizer.encode(content, add_special_tokens=False))
        cap = int(obs_max_tokens) if _is_obs_agent(agent, obs_set) else int(reason_max_tokens)
        header_ids_list.append(hdr_ids)
        content_ids_list.append(c_ids)
        role_caps.append(cap)

    any_truncated = bool(prompt_trunc)
    capped_contents: list[list[int]] = []
    for c_ids, cap in zip(content_ids_list, role_caps):
        c_new, was_tr = _truncate_ids_head_tail(c_ids, cap, head_ratio, ellipsis_ids)
        capped_contents.append(c_new)
        any_truncated = any_truncated or was_tr

    # Check total length; proportionally shrink long step contents if still over max_seq_len.
    header_total = sum(len(h) for h in header_ids_list)
    content_total = sum(len(c) for c in capped_contents)
    avail_for_content = max_seq_len - eos_reserve - len(prompt_ids) - header_total

    if dynamic_shrink_to_fit and content_total > avail_for_content:
        any_truncated = True
        if avail_for_content <= len(steps) * 4:
            # Extreme fallback: very long step count; keep minimal content per step
            min_c = max(1, avail_for_content // max(1, len(steps)))
            capped_contents = [c[:min_c] for c in capped_contents]
        else:
            # Binary search a uniform scale factor s in (0, 1] applied to capped lengths so total <= avail
            lo, hi = 0.0, 1.0
            lens_c = [len(c) for c in capped_contents]
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                tot = sum(min(ln, max(8, int(ln * mid))) for ln in lens_c)
                if tot <= avail_for_content:
                    lo = mid
                else:
                    hi = mid
            new_contents: list[list[int]] = []
            for c_ids in capped_contents:
                target = min(len(c_ids), max(8, int(len(c_ids) * lo)))
                c_new, _ = _truncate_ids_head_tail(c_ids, target, head_ratio, ellipsis_ids)
                new_contents.append(c_new)
            capped_contents = new_contents

    input_ids: list[int] = list(prompt_ids)
    prompt_len = len(prompt_ids)
    step_spans: list[tuple[int, int]] = []

    for hdr_ids, c_ids in zip(header_ids_list, capped_contents):
        start = len(input_ids)
        input_ids.extend(hdr_ids)
        input_ids.extend(c_ids)
        end = len(input_ids)
        step_spans.append((start, end))

    # Hard safety cap in case headers alone ever exceeded max_seq_len
    if len(input_ids) + eos_reserve > max_seq_len:
        any_truncated = True
        limit = max_seq_len - eos_reserve
        input_ids = input_ids[:limit]
        clipped_spans: list[tuple[int, int]] = []
        for s, e in step_spans:
            if s >= limit:
                clipped_spans.append((limit, limit))
            else:
                clipped_spans.append((s, min(e, limit)))
        step_spans = clipped_spans

    if append_eos and eos_id is not None:
        input_ids.append(int(eos_id))

    labels = [-100] * prompt_len + list(input_ids[prompt_len:])
    return EncodedTrace(
        input_ids=input_ids,
        labels=labels,
        prompt_len=prompt_len,
        step_spans=step_spans,
        truncated=any_truncated,
    )


def aggregate_softmin_lse(
    z: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    kappa: float = 1.0,
) -> torch.Tensor:
    """M3 length-invariant smooth-min MIL bag pass logit: -(1/k)*(logsumexp(-k*z) - log T)."""
    z_f = z.float()
    if z_f.numel() == 0:
        return z_f.sum() * 0.0
    if valid_mask is not None:
        vm = valid_mask.to(dtype=torch.bool, device=z_f.device)
        z_v = z_f[vm] if bool(vm.any().item()) else z_f
    else:
        z_v = z_f
    k = float(kappa)
    return -(torch.logsumexp(-k * z_v, dim=0) - math.log(float(z_v.numel()))) / k


def m3_bce_loss(
    head: nn.Module,
    step_hidden: torch.Tensor,
    y: float | int,
    *,
    valid_mask: torch.Tensor | None = None,
    kappa: float = 1.0,
    sample_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Run StepValueHead + M3 soft-min pooling + (weighted) binary outcome BCE."""
    z = head(step_hidden)
    bag_logit = aggregate_softmin_lse(z, valid_mask=valid_mask, kappa=kappa)
    y_t = torch.as_tensor(float(y), dtype=torch.float32, device=step_hidden.device)
    raw_bce = F.binary_cross_entropy_with_logits(bag_logit, y_t)
    loss = raw_bce * float(sample_weight)
    return {
        "loss": loss,
        "raw_bce": raw_bce,
        "bag_logit": bag_logit,
        "step_logits": z,
    }


def compute_agentic_readouts(
    validity_logits: Sequence[float] | np.ndarray,
    scoreable_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute prob_drop, first_error_post, and neg_logit strictly over scoreable agent turns.

    Non-scoreable turns (e.g. step 0 user/human prompt turns that received no MIL training
    gradient) are excluded from the sequential recurrence and assigned -inf so they never
    corrupt p_prev or enter top-k rankings.
    """
    z = np.asarray(validity_logits, dtype=np.float64)
    n = len(z)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return {"prob_drop": empty, "first_error_post": empty, "neg_logit": empty}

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
    cum_before = np.cumsum(log_p) - log_p
    fep_s = log_1mp + cum_before
    neg_s = -z_s

    out: dict[str, np.ndarray] = {}
    for name, vals in (("prob_drop", pd_s), ("first_error_post", fep_s), ("neg_logit", neg_s)):
        full = np.full(n, -np.inf, dtype=np.float64)
        full[mask] = vals
        out[name] = full
    return out


def analytic_random_hit_at_k(n_candidates: int, n_targets: int, k: int) -> float:
    """Exact probability that a uniform random top-k selection hits at least one target."""
    if n_candidates <= 0 or n_targets <= 0:
        return 0.0
    if k >= n_candidates or n_targets >= n_candidates:
        return 1.0
    # 1 - prod_{i=0}^{k-1} (N - M - i) / (N - i)
    miss = 1.0
    for i in range(k):
        rem_non_target = n_candidates - n_targets - i
        if rem_non_target <= 0:
            return 1.0
        miss *= float(rem_non_target) / float(n_candidates - i)
    return 1.0 - miss


def eval_topk_hit(
    scores_list: Sequence[np.ndarray],
    target_sets_list: Sequence[Sequence[int]],
    scoreable_masks_list: Sequence[Sequence[bool]] | None = None,
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """Compute Top-1 / Top-3 / Top-5 hit accuracy and exact uniform random baseline.

    For single-step benchmarks (|target_set| == 1), Hit@k equals exact Top-k accuracy.
    For multi-step benchmarks (MP-Bench), Hit@k == 1 iff any of the top-k ranked steps
    belongs to target_set. Ties are broken by earlier step index (stable argsort).
    """
    n_eval = 0
    hits: dict[int, list[float]] = {int(k): [] for k in ks}
    rand_hits: dict[int, list[float]] = {int(k): [] for k in ks}
    offsets_top1: list[float] = []
    rel_pos_top1: list[float] = []

    for i, (sc, targets) in enumerate(zip(scores_list, target_sets_list)):
        tset = {int(t) for t in targets if 0 <= int(t) < len(sc)}
        if not tset:
            continue
        n_eval += 1
        sc_arr = np.asarray(sc, dtype=np.float64).copy()
        if scoreable_masks_list is not None:
            mask = np.asarray(scoreable_masks_list[i], dtype=bool)
            cand_indices = np.flatnonzero(mask)
            if len(cand_indices) == 0:
                cand_indices = np.arange(len(sc_arr))
        else:
            cand_indices = np.flatnonzero(np.isfinite(sc_arr))
            if len(cand_indices) == 0:
                cand_indices = np.arange(len(sc_arr))

        cand_scores = sc_arr[cand_indices]
        # Stable descending sort: ties broken by earlier index
        order_local = np.argsort(-cand_scores, kind="mergesort")
        ranked = [int(cand_indices[j]) for j in order_local]

        n_cands = len(cand_indices)
        n_t_in_cands = len(tset.intersection(int(c) for c in cand_indices))
        for k in ks:
            k_int = int(k)
            top_k = set(ranked[:k_int])
            hits[k_int].append(1.0 if bool(top_k.intersection(tset)) else 0.0)
            rand_hits[k_int].append(analytic_random_hit_at_k(n_cands, n_t_in_cands, k_int))

        pred1 = ranked[0]
        earliest_t = min(tset)
        offsets_top1.append(float(pred1 - earliest_t))
        if n_cands > 1:
            pos_in_cands = int(np.where(cand_indices == pred1)[0][0])
            rel_pos_top1.append(float(pos_in_cands) / float(n_cands - 1))

    res: dict[str, Any] = {
        "n": n_eval,
        "top_k": {f"top{k}": float(np.mean(hits[int(k)])) if n_eval else float("nan") for k in ks},
        "random_top_k": {f"top{k}": float(np.mean(rand_hits[int(k)])) if n_eval else float("nan") for k in ks},
        "mean_offset_top1": float(np.mean(offsets_top1)) if offsets_top1 else float("nan"),
        "mean_rel_pos_top1": float(np.mean(rel_pos_top1)) if rel_pos_top1 else float("nan"),
    }
    return res


def save_agentic_m3_ckpt(
    model: nn.Module,
    head: nn.Module,
    adapter_name: str,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save compact LoRA adapter + StepValueHead checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": "m3_mil_softmin_lse",
        "adapter_name": adapter_name,
        "state_dict": get_adapter_state_dict(model, adapter_name),
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_agentic_m3_ckpt(
    model: nn.Module,
    head: nn.Module,
    adapter_name: str,
    path: Path,
) -> dict[str, Any]:
    """Load LoRA adapter + StepValueHead checkpoint."""
    meta = load_lora_adapter(model, adapter_name, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    head.load_state_dict(ckpt["head_state_dict"])
    return meta


def _fill_cyclic_pool(
    base_items: list[int],
    all_items: list[int],
    target_len: int,
    rng: random.Random,
) -> list[int]:
    """Start with base_items and append full shuffled cycles of all_items until target_len."""
    pool = list(base_items)
    rng.shuffle(pool)
    while len(pool) < target_len:
        cycle = list(all_items)
        rng.shuffle(cycle)
        need = target_len - len(pool)
        pool.extend(cycle[:need])
    return pool[:target_len]


def build_balanced_paired_batches(
    rows: Sequence[dict[str, Any]],
    batch_size: int,
    seed: int,
    epoch: int,
) -> list[list[int]]:
    """Build exact 50/50 pass/fail, mixed-sibling-paired, domain-stratified batches.

    Each returned batch has exact length `batch_size` formatted as `[p_0..p_{H-1}, n_0..n_{H-1}]`
    where `H = batch_size // 2`, so every strided GPU slice (`batch[rank::world_size]`) receives
    equal passing and failing traces for any power-of-2 `world_size <= H`.
    """
    if batch_size < 2 or batch_size % 2 != 0:
        raise ValueError(f"batch_size must be a positive even integer, got {batch_size}")
    half = batch_size // 2
    rng = random.Random(int(seed) + 1009 * int(epoch))

    all_pos = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 1]
    all_neg = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 0]
    if not all_pos or not all_neg:
        raise ValueError(
            f"Balanced batching requires both pass and fail traces (got pos={len(all_pos)}, neg={len(all_neg)})"
        )

    # 1. Extract all 1-to-1 mixed-task (pass, fail) sibling pairs first.
    by_task: dict[str, tuple[list[int], list[int], str]] = {}
    for idx, r in enumerate(rows):
        tid = str(r["task_id"])
        src = str(r.get("source", "unknown"))
        if tid not in by_task:
            by_task[tid] = ([], [], src)
        if int(r["outcome_y"]) == 1:
            by_task[tid][0].append(idx)
        else:
            by_task[tid][1].append(idx)

    mixed_pairs: list[tuple[int, int, str]] = []
    rem_pos: list[int] = []
    rem_neg: list[int] = []
    for tid in sorted(by_task.keys()):
        p_list, n_list, src = by_task[tid]
        rng.shuffle(p_list)
        rng.shuffle(n_list)
        m = min(len(p_list), len(n_list))
        for j in range(m):
            mixed_pairs.append((p_list[j], n_list[j], src))
        rem_pos.extend(p_list[m:])
        rem_neg.extend(n_list[m:])

    # 2. Match remaining traces (with uniform cyclic oversampling of the minority class)
    #    preferring same-source pairs to prevent domain-vs-outcome shortcutting.
    n_pairs = math.ceil(max(len(all_pos), len(all_neg)) / half) * half
    n_extra = max(0, n_pairs - len(mixed_pairs))
    pos_pool = _fill_cyclic_pool(rem_pos, all_pos, n_extra, rng)
    neg_pool = _fill_cyclic_pool(rem_neg, all_neg, n_extra, rng)

    pos_by_src: dict[str, list[int]] = collections.defaultdict(list)
    neg_by_src: dict[str, list[int]] = collections.defaultdict(list)
    for idx in pos_pool:
        pos_by_src[str(rows[idx].get("source", "unknown"))].append(idx)
    for idx in neg_pool:
        neg_by_src[str(rows[idx].get("source", "unknown"))].append(idx)

    other_pairs: list[tuple[int, int, str]] = []
    leftover_p: list[int] = []
    leftover_n: list[int] = []
    for src in sorted(set(pos_by_src.keys()) | set(neg_by_src.keys())):
        pb = pos_by_src.get(src, [])
        nb = neg_by_src.get(src, [])
        rng.shuffle(pb)
        rng.shuffle(nb)
        m = min(len(pb), len(nb))
        for j in range(m):
            other_pairs.append((pb[j], nb[j], src))
        leftover_p.extend(pb[m:])
        leftover_n.extend(nb[m:])

    rng.shuffle(leftover_p)
    rng.shuffle(leftover_n)
    for p_idx, n_idx in zip(leftover_p, leftover_n):
        other_pairs.append((p_idx, n_idx, str(rows[p_idx].get("source", "unknown"))))

    # 3. Domain-stratified interleaving via jittered quantile keys so every batch gets
    #    proportional domain mix without repeating the exact same order across epochs.
    all_pairs = mixed_pairs + other_pairs
    by_src_pairs: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for p_idx, n_idx, src in all_pairs:
        by_src_pairs[src].append((p_idx, n_idx))

    keyed: list[tuple[float, tuple[int, int]]] = []
    for src in sorted(by_src_pairs.keys()):
        plist = by_src_pairs[src]
        rng.shuffle(plist)
        denom = float(len(plist))
        for j, pair in enumerate(plist):
            keyed.append(((float(j) + rng.uniform(0.0, 0.999)) / denom, pair))
    keyed.sort(key=lambda x: x[0])
    ordered_pairs = [pair for _, pair in keyed]

    # 4. Chunk into batches of `half` pairs and resolve rare intra-batch duplicate indices.
    n_batches = len(ordered_pairs) // half
    chunks: list[list[tuple[int, int]]] = [
        ordered_pairs[b * half : (b + 1) * half] for b in range(n_batches)
    ]
    if n_batches > 1 and len(all_pos) >= half and len(all_neg) >= half:
        for b in range(n_batches):
            for slot in range(half):
                p_cur, n_cur = chunks[b][slot]
                p_dups = sum(1 for pp, _ in chunks[b] if pp == p_cur) > 1
                n_dups = sum(1 for _, nn in chunks[b] if nn == n_cur) > 1
                if not (p_dups or n_dups):
                    continue
                for offset in range(1, n_batches):
                    ob = (b + offset) % n_batches
                    other_ps = {pp for pp, _ in chunks[ob]}
                    other_ns = {nn for _, nn in chunks[ob]}
                    if p_cur in other_ps or n_cur in other_ns:
                        continue
                    cur_ps = {pp for j, (pp, _) in enumerate(chunks[b]) if j != slot}
                    cur_ns = {nn for j, (_, nn) in enumerate(chunks[b]) if j != slot}
                    swapped = False
                    for oslot, (op, on) in enumerate(chunks[ob]):
                        if op not in cur_ps and on not in cur_ns:
                            chunks[b][slot], chunks[ob][oslot] = chunks[ob][oslot], chunks[b][slot]
                            swapped = True
                            break
                    if swapped:
                        break

    return [[p for p, _ in ch] + [n for _, n in ch] for ch in chunks]
