"""Unit tests for A0 official OAT baseline: split purity, OATModel step alignment, and CORAL."""

from __future__ import annotations

import numpy as np
import torch

from src.experiments.c005_discriminative_step_lora.a0_oat_baseline.run import (
    OATModel,
    _eval_oat_model_on_split,
    apply_coral_alignment,
    apply_pca,
    compute_normalization_stats,
    fit_pca,
    normalize_trajectories,
    train_official_oat_one_seed,
)


def _make_synth_trajs(n: int, dim: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        T = int(rng.integers(3, 8))
        hs = torch.from_numpy(rng.normal(size=(1 + T, dim)).astype(np.float32))
        out.append(
            {
                "id": f"tr_{seed}_{i}",
                "hidden_states": hs,
                "first_error_step": int(rng.integers(0, T)),
                "num_steps": T,
            }
        )
    return out


def test_official_oat_train_eval_and_coral_end_to_end() -> None:
    tr = _make_synth_trajs(12, dim=16, seed=0)
    va = _make_synth_trajs(4, dim=16, seed=1)
    te = _make_synth_trajs(6, dim=16, seed=2)

    pca = fit_pca(tr, n_components=8)
    for grp in (tr, va, te):
        apply_pca(grp, pca)
    mean, std = compute_normalization_stats(tr)
    for grp in (tr, va, te):
        normalize_trajectories(grp, mean, std)

    device = torch.device("cpu")
    model, meta = train_official_oat_one_seed(
        tr, va, latent_dim=8, lr=1e-3, weight_decay=1e-5,
        batch_size=4, max_epochs=2, patience=2, seed=42, device=device,
    )
    assert isinstance(model, OATModel)
    assert meta["best_epoch"] >= 1
    assert np.isfinite(meta["best_val_loss"])

    res_raw = _eval_oat_model_on_split(model, te, device)
    assert res_raw["n_failed"] == 6
    assert 0.0 <= res_raw["all"]["step1"] <= 1.0
    assert 0.0 <= res_raw["all"]["auroc_1st"] <= 1.0

    te_coral = [{**x, "latent_states": x["latent_states"].clone()} for x in te]
    apply_coral_alignment(te_coral, tr, eps=1e-4)
    res_coral = _eval_oat_model_on_split(model, te_coral, device)
    assert res_coral["n_failed"] == 6
    assert np.isfinite(res_coral["all"]["auroc_1st"])
