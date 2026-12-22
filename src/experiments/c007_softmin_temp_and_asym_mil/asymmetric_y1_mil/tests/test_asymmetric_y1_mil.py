"""Tests for C007 asymmetric_y1_mil arm registry and objective wiring."""

from __future__ import annotations

import torch

from src.experiments.c007_softmin_temp_and_asym_mil.asymmetric_y1_mil.arms import ARMS, ARMS_BY_NAME
from src.utils.mil_objectives import mil_objective_loss


def test_asymmetric_arm_registry_complete() -> None:
    assert len(ARMS) == 8
    assert len(ARMS_BY_NAME) == 8
    trimmed = {(a.trim_m, a.curation) for a in ARMS if a.objective == "trimmed_y1_softmin"}
    assert trimmed == {(1, "mixed"), (1, "disjoint"), (3, "mixed"), (3, "disjoint")}
    asym = {(a.topk, a.curation) for a in ARMS if a.objective == "asym_topk_botk"}
    assert asym == {(3, "mixed"), (3, "disjoint"), (5, "mixed"), (5, "disjoint")}


def test_every_arm_produces_finite_loss_and_grad() -> None:
    for spec in ARMS:
        for y in (0, 1):
            z = torch.tensor([1.5, -0.8, 0.2, 2.1, -1.2, 0.4], dtype=torch.float32, requires_grad=True)
            out = mil_objective_loss(
                z,
                y,
                spec.objective,
                kappa=spec.kappa,
                trim_m=spec.trim_m,
                topk=spec.topk,
            )
            assert torch.isfinite(out["loss"])
            out["loss"].backward()
            assert z.grad is not None and torch.isfinite(z.grad).all()
