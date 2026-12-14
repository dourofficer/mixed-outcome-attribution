"""The prefix-supervised loss must reduce to the terminal survival likelihood and to its stated formula."""

from __future__ import annotations

import pytest
import torch

from src.experiments.c001_outcome_only_pilot.prefix_supervised_survival.run import prefix_survival_loss
from src.utils.outcome_core import survival_outcome_nll


def _batch():
    torch.manual_seed(0)
    z = torch.randn(6, 9, dtype=torch.float64)
    mask = torch.ones(6, 9, dtype=torch.bool)
    mask[1, 5:] = False
    mask[4, 1:] = False
    y = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    return z, mask, y


def test_gamma_zero_without_prior_is_the_terminal_survival_nll():
    z, mask, y = _batch()
    loss, p1 = prefix_survival_loss(None, z, mask, y, gamma=0.0)
    nll, p1_ref = survival_outcome_nll(z, mask, y)
    assert torch.allclose(loss, nll) and torch.allclose(p1, p1_ref)


@pytest.mark.parametrize("gamma", [0.5, 1.0])
def test_matches_the_slow_per_prefix_formula(gamma):
    z, mask, y = _batch()
    z0 = torch.randn(6, dtype=torch.float64)
    loss, p1 = prefix_survival_loss(z0, z, mask, y, gamma=gamma)
    e, p0 = torch.sigmoid(z), torch.sigmoid(z0)
    for b in range(z.shape[0]):
        T = int(mask[b].sum())
        s = torch.stack([p0[b] * (1 - e[b, : t + 1]).prod() for t in range(T)])  # S_t = p_0 * prod_{u<=t} (1 - e_u)
        nll_t = -(y[b] * torch.log(s) + (1 - y[b]) * torch.log(1 - s))
        assert loss[b] == pytest.approx(float((1 - gamma) * nll_t[-1] + gamma * nll_t.mean()))
        assert p1[b] == pytest.approx(float(s[-1]))
