"""Heads, MIL bag aggregators, checkpoint I/O, and multi-readout helpers for MIL pooling baselines.

Arms (all trained strictly with binary outcome BCE on the exact same 5k-task / 10k-trace Block A mixed ActPRM):
  - m1_mil_mean        : S(tau) = mean_t z_t
  - m2_mil_hardmin     : S(tau) = min_t z_t  (equivalent to max-hazard MIL on error logit -z_t)
  - m3_mil_softmin_lse : S(tau) = -(1/kappa) * (logsumexp(-kappa * z_t) - log T)  (length-invariant smooth-min)
  - m4_mil_abmil       : Ilse et al. (ICML 2018) gated attention MIL on step hidden states h_t
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.gen_ab_lora import get_adapter_state_dict, load_lora_adapter
from src.utils.step_value_lora import StepValueHead

MIL_ARMS = (
    "m1_mil_mean",
    "m2_mil_hardmin",
    "m3_mil_softmin_lse",
    "m4_mil_abmil",
)


class GatedAttentionMILHead(nn.Module):
    """Ilse et al. (ICML 2018) Gated Attention MIL head over end-of-step hidden states.

    Given normalized step representations h_t = LayerNorm(step_hidden_t) in R^H:
        a_logits_t = w_a^T (tanh(V h_t) * sigmoid(U h_t))
        a_t        = softmax_t(a_logits_t)  (masked to valid steps)
        h_bag      = sum_t a_t h_t
        S(tau)     = w_c^T h_bag + b

    Because the bag classifier is linear in h_bag, the per-step instance logit
        z_t^inst = w_c^T h_t + b
    satisfies S(tau) = sum_t a_t z_t^inst exactly, and the signed negative-class attention
    contribution is -a_t * (w_c^T h_t).
    """

    def __init__(self, hidden_size: int, attn_dim: int = 128, init_bias: float = 0.0) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.attn_dim = int(attn_dim)
        self.norm = nn.LayerNorm(self.hidden_size, dtype=torch.float32)
        self.attn_v = nn.Linear(self.hidden_size, self.attn_dim, dtype=torch.float32)
        self.attn_u = nn.Linear(self.hidden_size, self.attn_dim, dtype=torch.float32)
        self.attn_w = nn.Linear(self.attn_dim, 1, bias=False, dtype=torch.float32)
        self.classifier = nn.Linear(self.hidden_size, 1, dtype=torch.float32)
        nn.init.normal_(self.classifier.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.classifier.bias, float(init_bias))

    def forward(
        self,
        step_hidden: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on one trace's step hidden states [T, H]."""
        h = self.norm(step_hidden.float())  # [T, H]
        t_len = int(h.shape[0])
        if t_len == 0:
            zero = h.sum() * 0.0
            empty = torch.empty(0, dtype=torch.float32, device=h.device)
            return {
                "bag_logit": zero,
                "attn_weights": empty,
                "attn_logits": empty,
                "inst_logits": empty,
                "signed_attn": empty,
            }

        gated = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))  # [T, D]
        attn_logits = self.attn_w(gated).squeeze(-1)  # [T]
        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.bool, device=h.device)
            if not bool(vm.any().item()):
                vm = torch.ones(t_len, dtype=torch.bool, device=h.device)
            masked_logits = attn_logits.masked_fill(~vm, -1e9)
        else:
            masked_logits = attn_logits

        attn_weights = torch.softmax(masked_logits, dim=0)  # [T]
        h_bag = torch.sum(attn_weights.unsqueeze(-1) * h, dim=0)  # [H]
        bag_logit = self.classifier(h_bag).squeeze(-1)  # scalar

        # Per-step linear classifier score and signed failure attribution -a_t * (w_c^T h_t)
        raw_dot = F.linear(h, self.classifier.weight, bias=None).squeeze(-1)  # [T]
        inst_logits = raw_dot + self.classifier.bias.squeeze(-1)  # [T]
        signed_attn = -attn_weights * raw_dot  # [T]
        return {
            "bag_logit": bag_logit,
            "attn_weights": attn_weights,
            "attn_logits": attn_logits,
            "inst_logits": inst_logits,
            "signed_attn": signed_attn,
        }


def build_mil_head(
    arm: str,
    hidden_size: int,
    *,
    init_bias: float = 0.0,
    abmil_attn_dim: int = 128,
) -> nn.Module:
    """Instantiate the appropriate head for a MIL arm."""
    if arm == "m4_mil_abmil":
        return GatedAttentionMILHead(hidden_size=hidden_size, attn_dim=abmil_attn_dim, init_bias=init_bias)
    if arm in ("m1_mil_mean", "m2_mil_hardmin", "m3_mil_softmin_lse"):
        return StepValueHead(hidden_size=hidden_size, init_bias=init_bias)
    raise ValueError(f"Unknown MIL arm: {arm}")


def aggregate_step_logits_mil(
    z: torch.Tensor,
    arm: str,
    *,
    valid_mask: torch.Tensor | None = None,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Aggregate scalar step validity logits z [T] into a single bag pass logit S(tau)."""
    z_f = z.float()
    if z_f.numel() == 0:
        return z_f.sum() * 0.0
    if valid_mask is not None:
        vm = valid_mask.to(dtype=torch.bool, device=z_f.device)
        z_v = z_f[vm] if bool(vm.any().item()) else z_f
    else:
        z_v = z_f

    if arm == "m1_mil_mean":
        return z_v.mean()
    if arm == "m2_mil_hardmin":
        return z_v.min()
    if arm == "m3_mil_softmin_lse":
        k = float(kappa)
        # Length-invariant smooth-min: -(1/k) * log((1/T) * sum_t exp(-k * z_t))
        return -(torch.logsumexp(-k * z_v, dim=0) - math.log(float(z_v.numel()))) / k
    raise ValueError(f"aggregate_step_logits_mil does not handle arm={arm}")


def mil_forward_and_loss(
    arm: str,
    head: nn.Module,
    step_hidden: torch.Tensor,
    y: float | int,
    *,
    valid_mask: torch.Tensor | None = None,
    kappa: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Run head forward on one trace and compute exact binary outcome BCE loss."""
    y_t = torch.as_tensor(float(y), dtype=torch.float32, device=step_hidden.device)
    if arm == "m4_mil_abmil":
        out = head(step_hidden, valid_mask=valid_mask)
        bag_logit = out["bag_logit"]
        loss = F.binary_cross_entropy_with_logits(bag_logit, y_t)
        return {
            "loss": loss,
            "bag_logit": bag_logit,
            "step_logits": out["inst_logits"],
            "attn_weights": out["attn_weights"],
            "signed_attn": out["signed_attn"],
        }

    z = head(step_hidden)
    bag_logit = aggregate_step_logits_mil(z, arm, valid_mask=valid_mask, kappa=kappa)
    loss = F.binary_cross_entropy_with_logits(bag_logit, y_t)
    return {
        "loss": loss,
        "bag_logit": bag_logit,
        "step_logits": z,
    }


def save_mil_ckpt(
    model: nn.Module,
    head: nn.Module,
    adapter_name: str,
    arm: str,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save compact LoRA adapter + MIL head state dict."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": str(arm),
        "adapter_name": adapter_name,
        "state_dict": get_adapter_state_dict(model, adapter_name),
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_mil_ckpt(
    model: nn.Module,
    head: nn.Module,
    adapter_name: str,
    path: Path,
) -> dict[str, Any]:
    """Load LoRA adapter + MIL head state dict."""
    meta = load_lora_adapter(model, adapter_name, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    head.load_state_dict(ckpt["head_state_dict"])
    return meta


def compute_all_readouts_from_record(rec: dict) -> dict[str, np.ndarray]:
    """Compute the full parameter-free test-time readout suite for a scored trace record.

    Always returns (for both MIL scalar arms, ABMIL via inst_logits, and existing survival arms):
      - neg_logit        : -z_t
      - prob_drop        : p_{t-1} - p_t with p_t = sigmoid(z_t) and p_{-1} = 1.0
      - first_error_post : log q_t = -softplus(z_t) - sum_{u<t} softplus(-z_u)

    When ABMIL fields (`attn_weights`, `signed_attn`) are present, also returns:
      - abmil_attn       : a_t  (Ilse et al. 2018 unsigned attention weight)
      - abmil_signed     : -a_t * (w_c^T h_t)  (signed attention failure contribution)
    """
    z = np.asarray(rec["validity_logits"], dtype=np.float64)
    # Stable sigmoid / log-sigmoid
    log_p = -np.logaddexp(0.0, -z)
    log_1mp = -np.logaddexp(0.0, z)
    p = np.exp(log_p)
    p_prev = np.concatenate(([1.0], p[:-1])) if len(p) > 0 else np.empty(0, dtype=np.float64)
    prob_drop = p_prev - p
    cum_before = np.cumsum(log_p) - log_p
    first_error_post = log_1mp + cum_before

    out: dict[str, np.ndarray] = {
        "neg_logit": -z,
        "prob_drop": prob_drop,
        "first_error_post": first_error_post,
    }
    if "attn_weights" in rec and rec["attn_weights"] is not None:
        out["abmil_attn"] = np.asarray(rec["attn_weights"], dtype=np.float64)
    if "signed_attn" in rec and rec["signed_attn"] is not None:
        out["abmil_signed"] = np.asarray(rec["signed_attn"], dtype=np.float64)
    return out
