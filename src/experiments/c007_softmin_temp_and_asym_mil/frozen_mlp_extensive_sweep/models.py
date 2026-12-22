"""Configurable single-layer step MLPs and vectorized GPU MIL/oracle losses.

Inputs
    Flat step features [N_steps, D] from one frozen Qwen3.5-9B layer and padded
    trace masks [B, T_max] for variable-length step sequences.

Outputs
    Per-step validity logits [N_steps] and exact vectorized Soft-Min MIL /
    prefix-valid step BCE losses matching src.utils reference implementations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


def _make_norm(name: str, dim: int) -> nn.Module:
    key = name.lower()
    if key == "layernorm":
        return nn.LayerNorm(dim)
    if key == "batchnorm":
        return nn.BatchNorm1d(dim)
    if key == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm: {name}")


class _PreLNResBlock(nn.Module):
    """Pre-LayerNorm residual MLP block: x + Drop(Linear(Act(Linear(Norm(x)))))."""

    def __init__(self, dim: int, norm: str, act: str, dropout: float) -> None:
        super().__init__()
        self.norm = _make_norm(norm, dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = _make_activation(act)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop1(self.act(self.fc1(h)))
        h = self.drop2(self.fc2(h))
        return x + h


class _SwiGLUBlock(nn.Module):
    """Pre-LN residual SwiGLU FFN block matching modern LLM feed-forward layers."""

    def __init__(self, dim: int, norm: str, dropout: float, mult: int = 2) -> None:
        super().__init__()
        inner = dim * mult
        self.norm = _make_norm(norm, dim)
        self.w_gate_up = nn.Linear(dim, 2 * inner)
        self.drop1 = nn.Dropout(dropout)
        self.w_down = nn.Linear(inner, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        h = self.drop1(F.silu(gate) * up)
        h = self.drop2(self.w_down(h))
        return x + h


class ConfigurableStepMLP(nn.Module):
    """Strictly per-step MLP over frozen single-layer step features.

    Supports three architectural families:
      - ``vanilla``: ``depth`` repeated ``Linear -> Norm -> Act -> Dropout`` blocks -> ``Linear(d_hid, 1)``
      - ``resmlp``: input projection ``Linear(in_dim, d_hid) -> Act -> Dropout`` + ``depth`` Pre-LN residual blocks -> ``Norm -> Linear(d_hid, 1)``
      - ``swiglu``: input projection ``Linear(in_dim, d_hid) -> Dropout`` + ``depth`` Pre-LN SwiGLU blocks -> ``Norm -> Linear(d_hid, 1)``
    """

    def __init__(
        self,
        in_dim: int,
        arch: str = "vanilla",
        depth: int = 2,
        d_hid: int = 256,
        norm: str = "layernorm",
        act: str = "gelu",
        dropout: float = 0.2,
        input_dropout: float = 0.0,
        init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.in_drop = nn.Dropout(input_dropout) if input_dropout > 0.0 else nn.Identity()
        arch_l = arch.lower()
        if arch_l == "vanilla":
            layers: list[nn.Module] = []
            cur_dim = in_dim
            for _ in range(depth):
                layers.append(nn.Linear(cur_dim, d_hid))
                layers.append(_make_norm(norm, d_hid))
                layers.append(_make_activation(act))
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                cur_dim = d_hid
            out_lin = nn.Linear(cur_dim, 1)
            nn.init.constant_(out_lin.bias, float(init_bias))
            layers.append(out_lin)
            self.net = nn.Sequential(*layers)
        elif arch_l == "resmlp":
            blocks: list[nn.Module] = [
                nn.Linear(in_dim, d_hid),
                _make_activation(act),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            ]
            for _ in range(depth):
                blocks.append(_PreLNResBlock(d_hid, norm=norm, act=act, dropout=dropout))
            blocks.append(_make_norm(norm, d_hid))
            out_lin = nn.Linear(d_hid, 1)
            nn.init.constant_(out_lin.bias, float(init_bias))
            blocks.append(out_lin)
            self.net = nn.Sequential(*blocks)
        elif arch_l == "swiglu":
            blocks = [
                nn.Linear(in_dim, d_hid),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            ]
            for _ in range(depth):
                blocks.append(_SwiGLUBlock(d_hid, norm=norm, dropout=dropout, mult=2))
            blocks.append(_make_norm(norm, d_hid))
            out_lin = nn.Linear(d_hid, 1)
            nn.init.constant_(out_lin.bias, float(init_bias))
            blocks.append(out_lin)
            self.net = nn.Sequential(*blocks)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.in_drop(x)).squeeze(-1)


def batched_softmin_lse_pool(
    z_pad: torch.Tensor,
    valid_pad: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Exact batched length-invariant Soft-Min LSE pooling matching src.utils.mil_objectives.softmin_lse_pool.

    Args:
        z_pad:     [B, T_max] float step validity logits.
        valid_pad: [B, T_max] bool mask of valid steps (True where present and valid).
        kappa:     Soft-Min temperature (> 0).

    Returns:
        bag_logits: [B] float32 pooled bag logits.
    """
    if kappa <= 0.0:
        raise ValueError(f"kappa must be > 0, got {kappa}")
    zf = z_pad.float()
    vm = valid_pad.to(dtype=torch.bool, device=zf.device)
    has_any = vm.any(dim=1)
    # Fallback to column 0 if a degenerate row had 0 valid steps (matches softmin_lse_pool fallback)
    eff_vm = vm.clone()
    if not bool(has_any.all().item()):
        eff_vm[~has_any, 0] = True
    scaled = (-float(kappa) * zf).masked_fill(~eff_vm, float("-inf"))
    n_valid = eff_vm.sum(dim=1).clamp(min=1).to(dtype=torch.float32)
    bag = -(torch.logsumexp(scaled, dim=1) - torch.log(n_valid)) / float(kappa)
    return bag


def batched_prefix_valid_step_bce(
    z_pad: torch.Tensor,
    sup_mask_pad: torch.Tensor,
    step_y_pad: torch.Tensor,
) -> torch.Tensor:
    """Exact batched per-trace-averaged prefix-valid step BCE matching src.utils.step_value_lora.prefix_valid_step_bce.

    Args:
        z_pad:        [B, T_max] float step validity logits.
        sup_mask_pad: [B, T_max] bool mask of supervised steps (t <= t* on fail, all valid on pass).
        step_y_pad:   [B, T_max] float targets (1.0 before t* / on pass, 0.0 at t*).

    Returns:
        per_trace_loss: [B] float32 mean step BCE per trace (0.0 if n_sup == 0).
    """
    zf = z_pad.float()
    sm = sup_mask_pad.to(dtype=torch.bool, device=zf.device)
    sy = step_y_pad.to(dtype=torch.float32, device=zf.device)
    elem = F.binary_cross_entropy_with_logits(zf, sy, reduction="none") * sm.float()
    n_sup = sm.sum(dim=1).clamp(min=1).to(dtype=torch.float32)
    return elem.sum(dim=1) / n_sup
