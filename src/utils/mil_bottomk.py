"""Symmetric Bottom-k MIL pooling objectives (Bottom-k Mean & Bottom-k Soft-Min).

Inputs
    z           1D float tensor [T] of step validity logits (higher = more valid)
    y           binary trajectory outcome in {0, 1}
    k           number of lowest-scoring steps to pool (k_eff = min(k, T))
    kappa       soft-min inverse temperature for sym_botk_softmin (default 1.0)
    valid_mask  optional 1D bool tensor [T] masking out truncated steps

Outputs
    sym_botk_mean_pool         label-independent mean of the k_eff lowest valid step logits
    sym_botk_softmin_pool      label-independent length-invariant Soft-Min over the k_eff lowest valid step logits
    eval_bag_logit_bottomk     bag logit dispatcher supporting standard and symmetric Bottom-k objectives
    mil_objective_loss_bottomk unified BCE loss dispatcher supporting standard and symmetric Bottom-k objectives
    install_bottomk_dispatch   process-local hook binding bottom-k objectives into src.utils.mil_train_eval
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.utils import mil_objectives as _base_obj

BOTTOMK_OBJECTIVES = ("sym_botk_mean", "sym_botk_softmin")


def _select_valid_logits(z: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    z_f = z.float()
    if z_f.numel() == 0:
        return z_f
    if valid_mask is not None:
        vm = valid_mask.to(dtype=torch.bool, device=z_f.device)
        if bool(vm.any().item()):
            return z_f[vm]
    return z_f


def sym_botk_mean_pool(
    z: torch.Tensor,
    *,
    k: int = 3,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric Bottom-k Mean bag logit (identical for y=1, y=0, and test-time eval)."""
    if int(k) <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    z_v = _select_valid_logits(z, valid_mask)
    t_len = int(z_v.numel())
    if t_len == 0:
        return z.float().sum() * 0.0
    k_eff = min(int(k), t_len)
    vals, _ = torch.topk(z_v, k=k_eff, largest=False, sorted=False)
    return vals.mean()


def sym_botk_softmin_pool(
    z: torch.Tensor,
    *,
    k: int = 3,
    kappa: float = 1.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric Bottom-k Length-Invariant Soft-Min bag logit (identical for y=1, y=0, and eval)."""
    if int(k) <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    z_v = _select_valid_logits(z, valid_mask)
    t_len = int(z_v.numel())
    if t_len == 0:
        return z.float().sum() * 0.0
    k_eff = min(int(k), t_len)
    vals, _ = torch.topk(z_v, k=k_eff, largest=False, sorted=False)
    return _base_obj.softmin_lse_pool(vals, kappa=kappa, valid_mask=None)


def eval_bag_logit_bottomk(
    z: torch.Tensor,
    objective: str,
    *,
    kappa: float = 1.0,
    trim_m: int = 1,
    topk: int = 3,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Label-free bag logit supporting standard C007 objectives plus Symmetric Bottom-k."""
    if objective == "sym_botk_mean":
        return sym_botk_mean_pool(z, k=topk, valid_mask=valid_mask)
    if objective == "sym_botk_softmin":
        return sym_botk_softmin_pool(z, k=topk, kappa=kappa, valid_mask=valid_mask)
    return _base_obj.eval_bag_logit(
        z,
        objective,
        kappa=kappa,
        trim_m=trim_m,
        topk=topk,
        valid_mask=valid_mask,
    )


def mil_objective_loss_bottomk(
    z: torch.Tensor,
    y: float | int,
    objective: str,
    *,
    kappa: float = 1.0,
    trim_m: int = 1,
    topk: int = 3,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact logit-pooled binary outcome BCE for Symmetric Bottom-k or standard MIL objectives."""
    if objective in BOTTOMK_OBJECTIVES:
        bag = eval_bag_logit_bottomk(
            z,
            objective,
            kappa=kappa,
            trim_m=trim_m,
            topk=topk,
            valid_mask=valid_mask,
        )
        y_t = torch.as_tensor(float(y), dtype=torch.float32, device=z.device)
        loss = F.binary_cross_entropy_with_logits(bag, y_t)
        return {
            "loss": loss,
            "train_bag_logit": bag,
            "eval_bag_logit": bag,
        }
    return _base_obj.mil_objective_loss(
        z,
        y,
        objective,
        kappa=kappa,
        trim_m=trim_m,
        topk=topk,
        valid_mask=valid_mask,
    )


def install_bottomk_dispatch() -> None:
    """Bind symmetric Bottom-k dispatch into src.utils.mil_train_eval for this process only."""
    from src.utils import mil_train_eval

    mil_train_eval.eval_bag_logit = eval_bag_logit_bottomk
    mil_train_eval.mil_objective_loss = mil_objective_loss_bottomk
