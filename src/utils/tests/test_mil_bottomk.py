"""Property-based unit tests for Symmetric Bottom-k MIL pooling objectives."""

from __future__ import annotations

import math
import torch

from src.utils.mil_bottomk import (
    eval_bag_logit_bottomk,
    mil_objective_loss_bottomk,
    sym_botk_mean_pool,
    sym_botk_softmin_pool,
)
from src.utils.mil_objectives import softmin_lse_pool


def test_symmetry_and_no_positional_cheat() -> None:
    z = torch.tensor([-14.0, 10.0, 10.0, 10.0, 10.0, 10.0], requires_grad=True)
    for obj in ("sym_botk_mean", "sym_botk_softmin"):
        for k in (2, 3, 5):
            out_pos = mil_objective_loss_bottomk(z, y=1, objective=obj, kappa=1.0, topk=k)
            out_neg = mil_objective_loss_bottomk(z, y=0, objective=obj, kappa=1.0, topk=k)
            # Label-independence: identical bag score for y=1, y=0, and eval
            assert torch.allclose(out_pos["train_bag_logit"], out_neg["train_bag_logit"])
            assert torch.allclose(out_pos["train_bag_logit"], out_pos["eval_bag_logit"])
            # Average BCE on balanced (y=1, y=0) cannot drop below log(2) for any constant template
            avg_bce = 0.5 * (out_pos["loss"] + out_neg["loss"]).item()
            assert avg_bce >= math.log(2.0) - 1e-5


def test_limits_shift_equivariance_and_mask() -> None:
    z = torch.tensor([3.0, -2.0, 1.5, -0.5, 4.0])
    # k=1 matches hard min
    assert torch.allclose(sym_botk_mean_pool(z, k=1), z.min())
    assert torch.allclose(sym_botk_softmin_pool(z, k=1, kappa=1.0), z.min())
    # k >= T matches full Mean / full Soft-Min
    assert torch.allclose(sym_botk_mean_pool(z, k=10), z.mean())
    assert torch.allclose(sym_botk_softmin_pool(z, k=10, kappa=1.0), softmin_lse_pool(z, kappa=1.0))
    # Constant shift equivariance
    c = 2.75
    assert torch.allclose(sym_botk_mean_pool(z + c, k=3), sym_botk_mean_pool(z, k=3) + c)
    assert torch.allclose(sym_botk_softmin_pool(z + c, k=3, kappa=1.0), sym_botk_softmin_pool(z, k=3, kappa=1.0) + c)
    # Valid mask ignores extreme masked-out value
    z_m = torch.tensor([-99.0, 1.0, 2.0, 3.0, 4.0])
    mask = torch.tensor([False, True, True, True, True])
    assert torch.allclose(sym_botk_mean_pool(z_m, k=2, valid_mask=mask), torch.tensor(1.5))
    assert torch.allclose(
        eval_bag_logit_bottomk(z_m, "sym_botk_softmin", kappa=1.0, topk=2, valid_mask=mask),
        softmin_lse_pool(torch.tensor([1.0, 2.0]), kappa=1.0),
    )


def test_gradients_flow_only_to_bottom_k() -> None:
    z = torch.tensor([5.0, -3.0, 4.0, -1.0, 6.0], requires_grad=True)
    loss = mil_objective_loss_bottomk(z, y=0, objective="sym_botk_softmin", kappa=1.0, topk=2)["loss"]
    loss.backward()
    assert z.grad is not None
    # Indices 1 (-3.0) and 3 (-1.0) are the 2 lowest steps
    assert z.grad[1].abs().item() > 0.0 and z.grad[3].abs().item() > 0.0
    assert z.grad[0].abs().item() == 0.0 and z.grad[2].abs().item() == 0.0 and z.grad[4].abs().item() == 0.0
