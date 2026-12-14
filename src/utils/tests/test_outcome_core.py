"""Properties of the shared metric, likelihood and sampling code: a wrong one changes every number in the campaign."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from src.utils.outcome_core import (
    EmbeddingDataset,
    binary_auroc,
    build_subset_indices,
    compute_metrics,
    eval_scores_all_and_early,
    iter_task_batches,
    log1mexp,
    survival_outcome_nll,
)


def _slow_first_error_auroc(s: np.ndarray, fe: int) -> float:
    """Pairwise definition: the first error step against every other step, ties count half."""
    others = [j for j in range(len(s)) if j != fe]
    return float(np.mean([(s[fe] > s[j]) + 0.5 * (s[fe] == s[j]) for j in others]))


def test_metrics_match_slow_definitions():
    rng = np.random.default_rng(0)
    scores, fes, lens, masks = [], [], [], []
    for _ in range(200):
        T = int(rng.integers(2, 12))
        s = rng.integers(0, 4, size=T).astype(float)  # coarse values, so ties are common
        fe = int(rng.integers(0, T))
        em = np.zeros(T, dtype=np.int8)
        em[fe] = 1
        scores.append(s); fes.append(fe); lens.append(T); masks.append(em)
    m = compute_metrics(scores, np.array(fes), np.array(lens), masks)
    assert m["step1"] == pytest.approx(np.mean([int(np.argmax(s)) == fe for s, fe in zip(scores, fes)]))
    assert m["offset"] == pytest.approx(np.mean([int(np.argmax(s)) - fe for s, fe in zip(scores, fes)]))
    assert m["auroc_1st"] == pytest.approx(np.mean([_slow_first_error_auroc(s, fe) for s, fe in zip(scores, fes)]))
    # with a single labelled error step, the all-error AUROC is the first-error AUROC
    assert m["auroc_all"] == pytest.approx(m["auroc_1st"])


def test_metrics_perfect_and_constant_scores():
    fe, T = 2, 6
    em = np.eye(T, dtype=np.int8)[fe]
    perfect = compute_metrics([em.astype(float)], np.array([fe]), np.array([T]), [em])
    assert (perfect["step1"], perfect["auroc_1st"], perfect["offset"], perfect["mrr"]) == (1.0, 1.0, 0.0, 1.0)
    constant = compute_metrics([np.zeros(T)], np.array([fe]), np.array([T]), [em])
    assert constant["auroc_1st"] == pytest.approx(0.5)  # an uninformative score sits at chance


def test_early_stratum_excludes_last_step_errors():
    scores = [np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    masks = [np.array([0, 1, 0]), np.array([0, 0, 1])]
    out = eval_scores_all_and_early(scores, np.array([1, 2]), np.array([3, 3]), masks)
    assert out["all"]["n"] == 2 and out["early"]["n"] == 1


def test_binary_auroc_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=300)
    s = rng.integers(0, 10, size=300).astype(float)  # ties
    assert binary_auroc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_log1mexp_matches_direct_formula():
    a = torch.tensor([1e-4, 0.1, 0.5, 0.7, 2.0, 20.0], dtype=torch.float64)
    assert torch.allclose(log1mexp(a), torch.log(1 - torch.exp(-a)), atol=1e-10)


def test_survival_nll_is_the_noisy_or_likelihood():
    torch.manual_seed(0)
    z = torch.randn(5, 7, dtype=torch.float64)
    mask = torch.ones(5, 7, dtype=torch.bool)
    mask[0, 4:] = False
    mask[3, 2:] = False
    y = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    nll, p1 = survival_outcome_nll(z, mask, y)
    e = torch.sigmoid(z)
    p_pass = torch.where(mask, 1 - e, torch.ones_like(e)).prod(dim=1)  # padded steps must not count
    assert torch.allclose(p1, p_pass)
    assert torch.allclose(nll, -(y * torch.log(p_pass) + (1 - y) * torch.log(1 - p_pass)))


def test_task_batches_keep_rollouts_together_and_cover_everything():
    groups = {f"t{i}": list(range(i * 5, i * 5 + 1 + i % 5)) for i in range(40)}
    seen: list[int] = []
    for idx, slices in iter_task_batches(groups, 16, np.random.default_rng(0)):
        assert len(idx) <= 16
        assert sorted(tuple(idx[a:b]) for a, b in slices) == sorted(tuple(g) for g in groups.values() if g[0] in idx)
        seen.extend(idx)
    assert sorted(seen) == sorted(i for g in groups.values() for i in g)


@pytest.fixture
def tiny_cache(tmp_path):
    """30 training tasks x 8 rollouts, 20 extra single-rollout tasks, a few val and test tasks; 3 steps per trace."""
    rng = np.random.default_rng(0)
    rows = [(f"mc{t}", "train_mc", k) for t in range(30) for k in range(8)]
    rows += [(f"x{t}", "train_k1_extra", 0) for t in range(20)]
    rows += [(f"v{t}", "val", k) for t in range(4) for k in range(8)] + [(f"s{t}", "test", k) for t in range(4) for k in range(8)]
    n, T, d = len(rows), 3, 8
    lengths = np.full(n, T, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    path = tmp_path / "tiny_L1.npz"
    np.savez(
        path,
        layer=np.int32(1),
        ids=np.array([f"r{i}" for i in range(n)]),
        task_id=np.array([r[0] for r in rows]),
        split=np.array([r[1] for r in rows]),
        rollout_idx=np.array([r[2] for r in rows], dtype=np.int32),
        lengths=lengths,
        offsets=offsets,
        outcome_y=rng.integers(0, 2, size=n).astype(np.int32),
        first_error_step=rng.integers(0, T, size=n).astype(np.int32),
        step_is_error=np.zeros(n * T, dtype=np.int8),
        step_char_lens=np.ones(n * T, dtype=np.int32),
        prompt_emb=rng.normal(size=(n, d)).astype(np.float16),
        step_emb=rng.normal(size=(n * T, d)).astype(np.float16),
    )
    return EmbeddingDataset(path, torch.device("cpu"))


@pytest.mark.parametrize("mode,per_task,n_tasks", [("n1000_k8", 8, 30), ("n1000_k4", 4, 30), ("n1000_k1", 1, 30), ("n4000_k1", 1, 50)])
def test_training_regimes_draw_only_training_traces(tiny_cache, mode, per_task, n_tasks):
    ds = tiny_cache
    idx, p_hat, groups = build_subset_indices(ds, mode, seed=3)
    assert set(ds.split[idx]) <= {"train_mc", "train_k1_extra"}  # no validation or test trace in training
    assert len(groups) == n_tasks and all(len(g) == per_task for g in groups.values())
    assert len(set(idx.tolist())) == len(idx) == n_tasks * per_task
    for g in groups.values():  # the task pass rate is computed on the drawn rollouts only
        assert all(p_hat[i] == pytest.approx(float(np.mean(ds.outcome_y[g]))) for i in g)


def test_standardisation_uses_training_steps_only(tiny_cache):
    ds = tiny_cache
    train_steps = np.concatenate([np.arange(ds.offsets[i], ds.offsets[i + 1]) for i in np.where(ds.split == "train_mc")[0]])
    x = ds.step_emb[torch.as_tensor(train_steps)].float()
    assert torch.allclose(x.mean(dim=0), torch.zeros(ds.d_in), atol=2e-2)
    assert torch.allclose(x.std(dim=0, unbiased=False), torch.ones(ds.d_in), atol=2e-2)
