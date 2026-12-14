"""Core chunked log-probability and Implicit PRM readout primitives (Yuan et al., 2024).

Implements exact response token log-likelihood sums and per-step conditional log-likelihoods without
materializing [B, L, V] vocab logits in VRAM, using gradient-checkpointed lm_head chunks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.utils.gen_ab_lora import EncodedTrace, _get_backbone_and_lm_head

IMPLICIT_PRM_ARMS = (
    "i1_implicit_prm_ce",
    "i2_implicit_prm_dpo",
)


def _trace_sol_bounds(enc: EncodedTrace) -> tuple[int, int]:
    """Return half-open [sol_start, sol_end) token index range covering all non-empty step spans."""
    sol_start = min((s for s, e in enc.step_spans if e > s), default=0)
    sol_end = max((e for s, e in enc.step_spans if e > s), default=0)
    return sol_start, sol_end


def chunked_logp_sum(
    lm_head: nn.Module,
    pred_hidden: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Exact differentiable sum_{i} log p(target_ids[i] | pred_hidden[i]) via chunked lm_head.

    Mathematically identical to sum_i log_softmax(lm_head(pred_hidden))[i, target_ids[i]],
    computed via -F.cross_entropy(..., reduction='sum') in bounded token chunks.
    """
    n_tok = int(target_ids.numel())
    if n_tok == 0:
        return pred_hidden.sum() * 0.0

    def _chunk_logp(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c)
        return -F.cross_entropy(logits_c.float(), t_c, reduction="sum")

    total = pred_hidden.new_zeros((), dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and pred_hidden.requires_grad
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        h_c = pred_hidden[start:end]
        t_c = target_ids[start:end]
        if use_ckpt:
            total = total + checkpoint(_chunk_logp, h_c, t_c, use_reentrant=False)
        else:
            total = total + _chunk_logp(h_c, t_c)
    return total


def extract_batch_logp_sums(
    model: nn.Module,
    encs: Sequence[EncodedTrace],
    device: torch.device,
    *,
    pad_token_id: int = 0,
    chunk_size: int = 256,
) -> list[torch.Tensor]:
    """Run backbone once on a right-padded batch and return exact response log-prob sum per trace."""
    if not encs:
        return []
    max_len = max(len(e.input_ids) for e in encs)
    bs = len(encs)
    ids = torch.full((bs, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for i, e in enumerate(encs):
        seq_len = len(e.input_ids)
        ids[i, :seq_len] = torch.tensor(e.input_ids, dtype=torch.long, device=device)
        attn[i, :seq_len] = 1

    backbone, lm_head = _get_backbone_and_lm_head(model)
    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    sums: list[torch.Tensor] = []
    for i, e in enumerate(encs):
        sol_start, sol_end = _trace_sol_bounds(e)
        if sol_end <= sol_start:
            sums.append(hidden[i, 0].sum() * 0.0)
            continue
        if sol_start < 1:
            raise ValueError(f"First solution token must be at index >= 1, got {sol_start}")
        pred_h = hidden[i, sol_start - 1 : sol_end - 1]
        tgt = ids[i, sol_start:sol_end]
        sums.append(chunked_logp_sum(lm_head, pred_h, tgt, chunk_size=chunk_size))
    return sums


@torch.no_grad()
def score_batch_step_logprobs(
    model: nn.Module,
    encs: Sequence[EncodedTrace],
    device: torch.device,
    *,
    pad_token_id: int = 0,
    chunk_size: int = 512,
) -> list[tuple[list[float], list[int]]]:
    """Run backbone once on a right-padded batch and compute exact per-step log-probs & token counts."""
    if not encs:
        return []
    max_len = max(len(e.input_ids) for e in encs)
    bs = len(encs)
    ids = torch.full((bs, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for i, e in enumerate(encs):
        seq_len = len(e.input_ids)
        ids[i, :seq_len] = torch.tensor(e.input_ids, dtype=torch.long, device=device)
        attn[i, :seq_len] = 1

    backbone, lm_head = _get_backbone_and_lm_head(model)
    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    results: list[tuple[list[float], list[int]]] = []
    for i, e in enumerate(encs):
        spans = e.step_spans
        step_logps = [0.0] * len(spans)
        step_lens = [int(max(0, end - s)) for s, end in spans]
        sol_start, sol_end = _trace_sol_bounds(e)
        if sol_end <= sol_start:
            results.append((step_logps, step_lens))
            continue
        if sol_start < 1:
            raise ValueError(f"First solution token must be at index >= 1, got {sol_start}")

        pred_h = hidden[i, sol_start - 1 : sol_end - 1]
        tgt = ids[i, sol_start:sol_end]
        n_sol = int(tgt.numel())
        tok_logps = torch.empty(n_sol, dtype=torch.float32, device=device)
        for start in range(0, n_sol, chunk_size):
            end = min(start + chunk_size, n_sol)
            logits_c = lm_head(pred_h[start:end])
            tok_logps[start:end] = -F.cross_entropy(logits_c.float(), tgt[start:end], reduction="none")
        tok_np = tok_logps.cpu().numpy().astype(np.float64)
        for t_idx, (s, end) in enumerate(spans):
            if end > s:
                step_logps[t_idx] = float(tok_np[s - sol_start : end - sol_start].sum())
        results.append((step_logps, step_lens))
    return results


def load_ref_cache(cache_dir: Path, expected_ids: set[str] | None = None) -> dict[str, dict]:
    """Load sharded reference log-probability cache JSONL files."""
    by_id: dict[str, dict] = {}
    for p in sorted(cache_dir.glob("ref_shard*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                by_id[str(rec["id"])] = rec
    if expected_ids is not None:
        missing = expected_ids - set(by_id.keys())
        if missing:
            raise RuntimeError(f"Ref cache {cache_dir}: missing {len(missing)}/{len(expected_ids)} traces")
    return by_id


def compute_implicit_prm_readouts(
    pol_step_logps: np.ndarray | Sequence[float],
    ref_step_logps: np.ndarray | Sequence[float],
    step_tok_lens: np.ndarray | Sequence[int],
    beta: float,
) -> dict[str, np.ndarray | float]:
    """Compute Yuan et al. (2024) Implicit PRM step error readouts (higher = more likely earliest error).

    With per-step implicit reward increment delta_r_t = beta * (log pi_theta(s_t) - log pi_ref(s_t))
    and prefix implicit reward r_t = sum_{u<=t} delta_r_u:
      - neg_step_reward      : -delta_r_t  (raw step reward drop; standard Implicit PRM step score)
      - neg_step_reward_norm : -delta_r_t / max(1, |s_t|)  (token-length-normalized step reward drop)
      - neg_prefix_reward    : -r_t  (negative cumulative prefix reward)
      - first_error_post     : ordered first-error log-posterior treating delta_r_t as validity logit
    """
    pol = np.asarray(pol_step_logps, dtype=np.float64)
    ref = np.asarray(ref_step_logps, dtype=np.float64)
    lens = np.asarray(step_tok_lens, dtype=np.float64)
    delta_r = float(beta) * (pol - ref)
    prefix_r = np.cumsum(delta_r)
    traj_reward = float(np.sum(delta_r))

    # Ordered first-error posterior on delta_r for completeness
    log_p = -np.logaddexp(0.0, -delta_r)
    log_1mp = -np.logaddexp(0.0, delta_r)
    cum_before = np.cumsum(log_p) - log_p
    first_error_post = log_1mp + cum_before

    return {
        "delta_r": delta_r,
        "prefix_r": prefix_r,
        "traj_reward": traj_reward,
        "neg_step_reward": -delta_r,
        "neg_step_reward_norm": -delta_r / np.maximum(1.0, lens),
        "neg_prefix_reward": -prefix_r,
        "first_error_post": first_error_post,
    }
