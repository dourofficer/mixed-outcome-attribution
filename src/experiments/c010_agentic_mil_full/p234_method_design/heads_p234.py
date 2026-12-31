"""Step-validity head with optional bounded 2-step gated bilinear lookahead for C010 `p234_method_design`.

Inputs
    step_hidden     [T, H] end-of-step hidden states from the causal LLM backbone
    prompt_hidden   [1, H] or [H] end-of-prompt hidden state (always scored strictly causally)
    valid_mask      optional length-T bool mask selecting ordered scoreable agent steps
    horizon         optional integer H truncating valid steps to [:H] BEFORE applying lookahead

Outputs
    BilinearLookaheadStepHead      float32 LayerNorm + causal linear head + optional zero-init W-step bilinear lookahead
    load_warm_start_into_p234_head transfers C005 StepValueHead (norm + proj) and verifies zero-init lookahead weights
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.agentic_mil_engine import load_c009_ckpt


class BilinearLookaheadStepHead(nn.Module):
    """Causal step-validity head (`lookahead_window=0`) or bounded gated bilinear lookahead (`lookahead_window=W`).

    Attribute names `norm` and `proj` intentionally match `StepValueHead` so C005/C009 checkpoints transfer
    directly via `load_c009_ckpt(..., strict_head=(lookahead_window == 0))`.

    Over ordered valid scoreable steps `1..M` (with `hbar_t = LayerNorm(h_t)`):
        raw_{k,t} = g(hbar_t)^T W_k hbar_{t+k},   t <= M - k
        delta_{k,t} = cap * tanh(raw_{k,t} / cap)            (if lookahead_cap > 0)
        delta_{k,t} <- delta_{k,t} - mean_{j<=M-k}(delta_{k,j})  (if lookahead_center)
        z_t = w^T hbar_t + b + sum_{k in {1..W}, t+k <= M} delta_{k,t}
    where `g(hbar_t) = tanh(W_q hbar_t) / sqrt(rank)` and `W_1..W_W` are zero-initialized so `ep0.0` is
    bit-for-bit identical to the strictly causal C005 warm-start checkpoint. Zero-centering each offset `k`
    over `{1..M-k}` matches the `0.0` padded tail identically, blocking the Soft-Min tail-staircase shortcut.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        lookahead_window: int = 0,
        rank: int = 64,
        init_bias: float = 0.0,
        lookahead_center: bool = True,
        lookahead_cap: float = 2.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.lookahead_window = int(lookahead_window)
        self.rank = int(rank)
        self.lookahead_center = bool(lookahead_center)
        self.lookahead_cap = float(lookahead_cap)
        if self.lookahead_window < 0:
            raise ValueError(f"lookahead_window must be >= 0, got {lookahead_window}")
        if self.lookahead_window > 0 and self.rank <= 0:
            raise ValueError(f"rank must be > 0 when lookahead_window > 0, got {rank}")
        if self.lookahead_cap < 0.0:
            raise ValueError(f"lookahead_cap must be >= 0, got {lookahead_cap}")

        self.norm = nn.LayerNorm(self.hidden_size, dtype=torch.float32)
        self.proj = nn.Linear(self.hidden_size, 1, dtype=torch.float32)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.proj.bias, float(init_bias))

        if self.lookahead_window > 0:
            self.inv_sqrt_rank = 1.0 / math.sqrt(float(self.rank))
            self.w_q = nn.Linear(self.hidden_size, self.rank, bias=False, dtype=torch.float32)
            nn.init.normal_(self.w_q.weight, mean=0.0, std=1.0 / math.sqrt(float(self.hidden_size)))
            self.w_fut = nn.ModuleList(
                [
                    nn.Linear(self.hidden_size, self.rank, bias=False, dtype=torch.float32)
                    for _ in range(self.lookahead_window)
                ]
            )
            for mod in self.w_fut:
                nn.init.zeros_(mod.weight)
        else:
            self.inv_sqrt_rank = 0.0
            self.w_q = None
            self.w_fut = nn.ModuleList()

    def forward_prompt(self, prompt_hidden: torch.Tensor) -> torch.Tensor:
        """Strictly causal prompt anchor logit z_0 (never applies lookahead)."""
        hbar = self.norm(prompt_hidden.float())
        return self.proj(hbar).squeeze(-1)

    def forward_valid_seq(self, valid_hidden: torch.Tensor) -> torch.Tensor:
        """Score an ordered sequence [M, H] of valid scoreable step hidden states -> [M] float32 logits."""
        if valid_hidden.ndim != 2:
            raise ValueError(f"Expected 2D [M, H] valid_hidden, got shape={tuple(valid_hidden.shape)}")
        hbar = self.norm(valid_hidden.float())
        z = self.proj(hbar).squeeze(-1)
        m_steps = int(hbar.shape[0])
        if self.lookahead_window <= 0 or m_steps <= 1:
            return z

        assert self.w_q is not None
        g = torch.tanh(self.w_q(hbar)) * self.inv_sqrt_rank  # [M, r]
        max_k = min(self.lookahead_window, m_steps - 1)
        for k in range(1, max_k + 1):
            fut_proj = self.w_fut[k - 1](hbar[k:])  # [M - k, r]
            delta_k = (g[:-k] * fut_proj).sum(dim=-1)  # [M - k]
            if self.lookahead_cap > 0.0:
                delta_k = self.lookahead_cap * torch.tanh(delta_k / self.lookahead_cap)
            if self.lookahead_center:
                delta_k = delta_k - delta_k.mean()
            z = z + F.pad(delta_k, (0, k))
        return z

    def forward_valid_steps(
        self,
        step_hidden: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        horizon: int | None = None,
    ) -> torch.Tensor:
        """Extract ordered valid steps, optionally slice [:horizon] BEFORE lookahead, and return [M_eff] logits."""
        if step_hidden.ndim != 2:
            raise ValueError(f"Expected 2D [T, H] step_hidden, got shape={tuple(step_hidden.shape)}")
        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.bool, device=step_hidden.device)
            h_v = step_hidden[vm] if bool(vm.any().item()) else step_hidden
        else:
            h_v = step_hidden
        if horizon is not None:
            h_eff = max(1, min(int(horizon), int(h_v.shape[0])))
            h_v = h_v[:h_eff]
        return self.forward_valid_seq(h_v)

    def forward_all_steps(
        self,
        step_hidden: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return full [T] logits where valid steps receive lookahead strictly over valid_mask positions."""
        if step_hidden.ndim != 2:
            raise ValueError(f"Expected 2D [T, H] step_hidden, got shape={tuple(step_hidden.shape)}")
        if valid_mask is None:
            return self.forward_valid_seq(step_hidden)
        vm = valid_mask.to(dtype=torch.bool, device=step_hidden.device)
        if bool(vm.all().item()):
            return self.forward_valid_seq(step_hidden)
        if not bool(vm.any().item()):
            return self.proj(self.norm(step_hidden.float())).squeeze(-1)

        base_causal = self.proj(self.norm(step_hidden.float())).squeeze(-1)
        z_valid = self.forward_valid_seq(step_hidden[vm])
        out = base_causal.clone()
        out[vm] = z_valid
        return out

    def forward(
        self,
        step_hidden: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Default forward maps [T, H] -> [T] (or [1, H] -> [1] for 1-row prompt calls)."""
        return self.forward_all_steps(step_hidden, valid_mask=valid_mask)

    @torch.no_grad()
    def lookahead_weight_stats(self) -> dict[str, float]:
        """Return RMS weight norms of lookahead projections for monitoring movement off zero-init."""
        stats: dict[str, float] = {
            "proj_w_rms": float(self.proj.weight.detach().float().pow(2).mean().sqrt().item()),
            "proj_b": float(self.proj.bias.detach().float().item()),
        }
        if self.lookahead_window > 0 and self.w_q is not None:
            stats["w_q_rms"] = float(self.w_q.weight.detach().float().pow(2).mean().sqrt().item())
            for idx, mod in enumerate(self.w_fut, start=1):
                stats[f"w_fut_{idx}_rms"] = float(mod.weight.detach().float().pow(2).mean().sqrt().item())
        return stats


def load_warm_start_into_p234_head(
    model: nn.Module,
    head: BilinearLookaheadStepHead,
    adapter_name: str,
    ckpt_path: Path,
) -> dict[str, Any]:
    """Load C005 LoRA + StepValueHead weights into `model` and `head`, verifying exact causal transfer & zero-init W_k."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {ckpt_path}")

    ckpt_ref = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ref_head = ckpt_ref["head_state_dict"]
    meta = load_c009_ckpt(
        model,
        head,
        None,
        adapter_name,
        ckpt_path,
        strict_head=(head.lookahead_window == 0),
    )

    # Explicitly assert causal LayerNorm + Linear weights transferred verbatim.
    cur_sd = head.state_dict()
    for key in ("norm.weight", "norm.bias", "proj.weight", "proj.bias"):
        if key not in ref_head:
            raise KeyError(f"Warm-start checkpoint {ckpt_path} missing expected head key {key!r}")
        if not torch.equal(cur_sd[key].detach().cpu().float(), ref_head[key].detach().cpu().float()):
            raise RuntimeError(f"Warm-start transfer mismatch on head key {key!r}")

    if head.lookahead_window > 0:
        for idx, mod in enumerate(head.w_fut, start=1):
            if int(torch.count_nonzero(mod.weight).item()) != 0:
                raise RuntimeError(f"Expected w_fut[{idx}] to be strictly zero-initialized after warm-start load")

    return meta
