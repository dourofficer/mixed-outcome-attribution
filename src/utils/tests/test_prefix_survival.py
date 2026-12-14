"""Properties of the prefix-supervised survival losses, the pair statistic, the readouts and the diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.utils.outcome_core import survival_outcome_nll
from src.utils.prefix_survival import (
    StepHazardMLP,
    label_free_diagnostics,
    log_prefix_value,
    outcome_class_weights,
    pair_loss,
    pair_statistic,
    population_terminal_nll,
    prefix_outcome_nll,
)


def _batch():
    torch.manual_seed(0)
    z = torch.randn(6, 9, dtype=torch.float64)
    g = torch.randn(6, 9, dtype=torch.float64)
    z0 = torch.randn(6, dtype=torch.float64)
    mask = torch.ones(6, 9, dtype=torch.bool)
    mask[1, 5:] = False
    mask[4, 1:] = False
    y = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    return z0, z, g, mask, y


def _slow_nll(z0, z, g, mask, y, gamma, factorised):
    """The loss written step by step with plain probabilities."""
    sig = lambda v: 1.0 / (1.0 + math.exp(-v))
    out = []
    for b in range(z.shape[0]):
        T = int(mask[b].sum())
        nll, s, cg = [], 1.0, 0.0
        for t in range(T):
            s *= 1.0 - sig(float(z[b, t]))
            if factorised:
                cg += math.log1p(math.exp(float(g[b, t])))
                v = s * (1.0 if t == T - 1 else sig(float(z0[b]) + cg))
            else:
                v = s * (sig(float(z0[b])) if z0 is not None else 1.0)
            nll.append(-math.log(v) if y[b] == 1 else -math.log(1.0 - v))
        out.append((1 - gamma) * nll[-1] + gamma * sum(nll) / T)
    return torch.tensor(out, dtype=torch.float64)


@pytest.mark.parametrize("factorised", [False, True])
@pytest.mark.parametrize("gamma", [0.0, 0.2, 1.0])
def test_loss_matches_the_step_by_step_formula(factorised, gamma):
    z0, z, g, mask, y = _batch()
    loss, _ = prefix_outcome_nll(z0, z, g if factorised else None, mask, y, gamma)
    assert torch.allclose(loss, _slow_nll(z0, z, g, mask, y, gamma, factorised), atol=1e-9)


def test_plain_loss_without_prior_and_prefixes_is_the_terminal_survival_likelihood():
    _, z, _, mask, y = _batch()
    loss, _ = prefix_outcome_nll(None, z, None, mask, y, gamma=0.0)
    assert torch.allclose(loss, survival_outcome_nll(z, mask, y)[0], atol=1e-9)


def test_factorised_terminal_term_ignores_progress_and_prompt_head():
    z0, z, g, mask, y = _batch()
    loss, _ = prefix_outcome_nll(z0, z, g, mask, y, gamma=0.0)
    assert torch.allclose(loss, survival_outcome_nll(z, mask, y)[0], atol=1e-9)
    other, _ = prefix_outcome_nll(z0 + 3.0, z, g - 2.0, mask, y, gamma=0.0)
    assert torch.allclose(loss, other, atol=1e-12)


def test_factorised_value_is_a_falling_factor_times_a_rising_factor():
    z0, z, g, mask, _ = _batch()
    log_v = log_prefix_value(z0, z, g, mask)
    log_s = log_prefix_value(None, z, None, mask)
    log_r = log_v - log_s
    for b in range(z.shape[0]):
        T = int(mask[b].sum())
        assert (log_s[b, 1:T] <= log_s[b, : T - 1] + 1e-12).all()
        assert (log_r[b, 1:T] >= log_r[b, : T - 1] - 1e-12).all()
        assert log_r[b, T - 1].abs() < 1e-12
        assert (log_v[b, :T] < 0).all()


@pytest.mark.parametrize("factorised", [False, True])
def test_loss_does_not_depend_on_padding(factorised):
    z0, z, g, mask, y = _batch()
    pad = torch.randn(6, 4, dtype=torch.float64)
    z_p, g_p = torch.cat([z, pad], 1), torch.cat([g, pad], 1)
    mask_p = torch.cat([mask, torch.zeros(6, 4, dtype=torch.bool)], 1)
    a, _ = prefix_outcome_nll(z0, z, g if factorised else None, mask, y, 0.3)
    b, _ = prefix_outcome_nll(z0, z_p, g_p if factorised else None, mask_p, y, 0.3)
    assert torch.allclose(a, b, atol=1e-12)


def test_pair_statistic_weights_steps_equally_at_the_terminal_and_by_position_over_prefixes():
    z = torch.zeros(1, 5, dtype=torch.float64, requires_grad=True)
    mask = torch.ones(1, 5, dtype=torch.bool)
    (grad_term,) = torch.autograd.grad(pair_statistic(z, mask, "terminal").sum(), z)
    (grad_mean,) = torch.autograd.grad(pair_statistic(z, mask, "mean_prefix").sum(), z)
    assert torch.allclose(grad_term / grad_term[0, 0], torch.ones(1, 5, dtype=torch.float64))
    assert torch.allclose(grad_mean / grad_mean[0, -1], torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]], dtype=torch.float64))


def test_pair_loss_uses_mixed_tasks_only():
    stat = torch.tensor([0.0, -1.0, -2.0, -3.0, -4.0])
    y = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0])
    assert pair_loss(stat, y, [(2, 4)]) is None
    both = pair_loss(stat, y, [(0, 2), (2, 4)])
    assert torch.allclose(both, torch.nn.functional.softplus(torch.tensor(-1.0)))


def test_first_error_posterior_and_survival_sum_to_one():
    """exp(log e_t - sum_{u<t} a_u) is P(first error at t); with P(no error) it is a distribution."""
    _, z, _, mask, _ = _batch()
    alpha = torch.nn.functional.softplus(z) * mask
    post = torch.exp(torch.nn.functional.logsigmoid(z) - (torch.cumsum(alpha, 1) - alpha)) * mask
    assert torch.allclose(post.sum(1) + torch.exp(-alpha.sum(1)), torch.ones(6, dtype=torch.float64), atol=1e-9)


def test_model_shapes_and_causality():
    torch.manual_seed(0)
    model = StepHazardMLP(d_in=8, n_out=2).eval()
    x = torch.randn(3, 7, 8)
    z0, z, g = model(x)
    assert z0.shape == (3,) and z.shape == (3, 6) and g.shape == (3, 6)
    x2 = x.clone()
    x2[:, 5:, :] += 1.0  # change steps 5 and 6 only
    _, z2, g2 = model(x2)
    assert torch.allclose(z[:, :4], z2[:, :4]) and torch.allclose(g[:, :4], g2[:, :4])
    assert StepHazardMLP(d_in=8, n_out=1, use_prior=False)(x)[0] is None


def test_label_free_diagnostics_on_a_hand_case():
    scores = {
        "value": [np.array([0.9, 0.8]), np.array([0.5, 0.2, 0.1]), np.array([0.6, 0.6, 0.3, 0.2])],
        "hazard": [np.array([0.1, 0.2]), np.array([0.9, 0.1, 0.1]), np.array([0.1, 0.1, 0.1, 0.7])],
        "posterior": [np.array([0.1, 0.2]), np.array([0.1, 0.9, 0.1]), np.array([0.1, 0.8, 0.1, 0.1])],
    }
    d = label_free_diagnostics(scores, np.array([1, 0, 0]))
    assert d["terminal_auroc"] == 1.0
    assert d["mean_prefix_auroc"] == 1.0  # steps 3 and 4 have failed traces only and are left out
    assert d["uniform_first"] == pytest.approx((1 / 3 + 1 / 4) / 2)
    assert (d["hazard_first"], d["hazard_last"]) == (0.5, 0.5)
    assert (d["posterior_first"], d["posterior_last"]) == (0.0, 0.0)
    assert d["posterior_relpos"] == pytest.approx((2 / 3 + 2 / 4) / 2)


@pytest.mark.parametrize("factorised", [False, True])
@pytest.mark.parametrize("gamma", [0.0, 0.3, 1.0])
def test_anchor_prompt_matches_step_by_step_with_t0(factorised, gamma):
    z0, z, g, mask, y = _batch()
    loss, _ = prefix_outcome_nll(z0, z, g if factorised else None, mask, y, gamma, anchor_prompt=True)
    sig = lambda v: 1.0 / (1.0 + math.exp(-v))
    want = []
    for b in range(z.shape[0]):
        T = int(mask[b].sum())
        v0 = sig(float(z0[b]))
        nll = [-math.log(v0) if y[b] == 1 else -math.log(1.0 - v0)]
        s, cg = 1.0, 0.0
        for t in range(T):
            s *= 1.0 - sig(float(z[b, t]))
            if factorised:
                cg += math.log1p(math.exp(float(g[b, t])))
                v = s * (1.0 if t == T - 1 else sig(float(z0[b]) + cg))
            else:
                v = s * v0
            nll.append(-math.log(v) if y[b] == 1 else -math.log(1.0 - v))
        want.append((1 - gamma) * nll[-1] + gamma * sum(nll) / (T + 1))
    assert torch.allclose(loss, torch.tensor(want, dtype=torch.float64), atol=1e-9)


def test_outcome_class_weights_and_population_terminal_nll_undo_prior_shift():
    y_train = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    w_pos, w_neg = outcome_class_weights(y_train)
    assert w_pos == pytest.approx(5.0) and w_neg == pytest.approx(0.5 / 0.9)
    assert np.mean(np.where(y_train == 1, w_pos, w_neg)) == pytest.approx(1.0)
    assert outcome_class_weights(np.zeros(5)) == (1.0, 1.0)

    # Suppose true population probability is q; balanced optimal probability has logit(V_bal) = logit(q) + log(w_pos/w_neg).
    q = torch.tensor([0.05, 0.2, 0.7, 0.95], dtype=torch.float64)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    logit_q = torch.log(q / (1.0 - q))
    logit_bal = logit_q + math.log(w_pos / w_neg)
    log_v_bal = torch.nn.functional.logsigmoid(logit_bal)
    got = population_terminal_nll(log_v_bal, y, w_pos, w_neg)
    want = torch.nn.functional.binary_cross_entropy(q, y, reduction="none")
    assert torch.allclose(got, want, atol=1e-9)


def test_label_free_diagnostics_custom_readout():
    scores = {
        "value": [np.array([0.8, 0.9]), np.array([0.5, 0.2, 0.1])],
        "reldrop": [np.array([0.1, 0.0]), np.array([0.1, 0.9, 0.2])],
    }
    d = label_free_diagnostics(scores, np.array([1, 0]), readouts=("reldrop",))
    assert d["reldrop_first"] == 0.0 and d["reldrop_last"] == 0.0 and d["reldrop_relpos"] == pytest.approx(2 / 3)
