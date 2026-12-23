"""Unit tests for C009 Exp 16 OAT baseline reproduction."""

from __future__ import annotations

import numpy as np
import torch

from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.oat.run import (
    OATModel,
    batched_oat_euler_loss,
    fit_seed_pca_and_standardize,
    get_time_points,
    pool_query_and_candidate_steps,
    precompute_euler_cde_trajs,
    score_step_rankings,
)
from src.utils.agentic_v2 import AgenticEncodedTrace


def test_pool_query_and_candidate_steps_filters_non_scoreable_and_maps_omap() -> None:
    # Sequence of 8 tokens, dim 4
    h_seq = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    enc = AgenticEncodedTrace(
        input_ids=list(range(8)),
        prompt_len=2,
        step_spans=[(2, 4), (4, 6), (6, 8)],
        action_spans=[(2, 4), (4, 6), (6, 8)],
        action_status_spans=[(2, 4), (4, 6), (6, 8)],
        orig_step_indices=[0, 1, 2],
        scoreable_mask=[True, False, True],
        truncated=False,
    )
    omap = [1, 3, 5]  # e.g., filler steps dropped under L4_keep_te
    hs, aligned, raw = pool_query_and_candidate_steps(h_seq, enc, omap=omap)

    assert hs.shape == (3, 4)  # query + 2 scoreable steps
    assert aligned == [0, 2]
    assert raw == [1, 5]
    assert torch.allclose(hs[0].float(), h_seq[:2].mean(dim=0), atol=1e-2)
    assert torch.allclose(hs[1].float(), h_seq[2:4].mean(dim=0), atol=1e-2)
    assert torch.allclose(hs[2].float(), h_seq[6:8].mean(dim=0), atol=1e-2)


def test_score_step_rankings_top1_top3_top5_w1_mrr() -> None:
    raw_rows = [
        {"id": "a", "target_steps": [10]},
        {"id": "b", "target_steps": [4]},
    ]
    # Trace a: raw indices [2, 5, 10, 14]; score for 10 is highest -> rank 1
    # Trace b: raw indices [1, 2, 3, 4, 5, 6]; scores rank 3 first (within 1 of 4!), 4 is rank 4 -> top5 hit, top3 miss
    scored = [
        ([2, 5, 10, 14], np.array([0.1, 0.2, 0.9, 0.3])),
        ([1, 2, 3, 4, 5, 6], np.array([0.8, 0.7, 0.95, 0.4, 0.2, 0.1])),
    ]
    m = score_step_rankings(raw_rows, scored)
    assert m["n"] == 2
    assert abs(m["top1"] - 0.5) < 1e-9
    assert abs(m["top3"] - 0.5) < 1e-9
    assert abs(m["top5"] - 1.0) < 1e-9
    assert abs(m["w1"] - 1.0) < 1e-9  # trace a exact (dist 0), trace b pred=3 vs gt=4 (dist 1)
    assert abs(m["mrr"] - (1.0 + 0.25) / 2.0) < 1e-9


def test_fit_seed_pca_strictly_on_train_and_no_split_leakage() -> None:
    rng = np.random.default_rng(123)
    pass_recs = [
        {
            "id": f"p_{i}",
            "hidden_states": torch.from_numpy(rng.normal(size=(6, 16)).astype(np.float16)),
            "aligned_step_indices": [0, 1, 2, 3, 4],
            "raw_step_indices": [1, 2, 3, 4, 5],
        }
        for i in range(20)
    ]
    eval_recs = {
        "L0_raw": {
            "who_and_when_hc": [
                {
                    "id": "e_0",
                    "hidden_states": torch.from_numpy(rng.normal(size=(5, 16)).astype(np.float16)),
                    "aligned_step_indices": [0, 1, 2, 3],
                    "raw_step_indices": [1, 2, 3, 4],
                }
            ]
        }
    }
    tr, va, ev_raw, ev_coral, meta = fit_seed_pca_and_standardize(
        pass_recs,
        eval_recs,
        latent_dim=8,
        val_frac=0.2,
        seed=42,
        coral_eps=1e-4,
    )
    assert len(tr) == 16 and len(va) == 4
    assert set(r["id"] for r in tr).isdisjoint(set(r["id"] for r in va))
    assert meta["latent_dim"] == 8
    # Train latent states must be standardized (mean ~ 0, std ~ 1)
    all_tr = torch.cat([r["latent_states"] for r in tr], dim=0)
    assert torch.allclose(all_tr.mean(dim=0), torch.zeros(8), atol=1e-5)
    assert torch.allclose(all_tr.std(dim=0), torch.ones(8), atol=1e-4)
    assert ev_raw["L0_raw"]["who_and_when_hc"][0]["latent_states"].shape == (5, 8)
    assert ev_coral["L0_raw"]["who_and_when_hc"][0]["latent_states"].shape == (5, 8)


def test_official_oat_model_shapes_for_short_and_normal_traces() -> None:
    torch.manual_seed(0)
    model = OATModel(latent_dim=8, hidden_dim=8, depth=2, h1_bridge_hidden=8, h1_bridge_depth=2)
    for num_steps in (1, 2, 3, 8):
        z = torch.randn(1 + num_steps, 8)
        t = get_time_points(1 + num_steps)
        out = model(z, t)
        assert torch.isfinite(out["loss"])
        scores = model.anomaly_scores(z, t)
        assert scores.shape == (1 + num_steps,)
        assert float(scores[0].item()) == 0.0
        assert len(scores[1:]) == num_steps
        out["loss"].backward()
        model.zero_grad()


def test_batched_euler_matches_official_oat_forward_and_gradients() -> None:
    """Fast batched Euler-CDE must match sequential third_party/OAT forward loss AND all gradients."""
    torch.manual_seed(7)
    d = 8
    model_ref = OATModel(latent_dim=d, hidden_dim=12, depth=3, h1_bridge_hidden=12, h1_bridge_depth=3)
    model_fast = OATModel(latent_dim=d, hidden_dim=12, depth=3, h1_bridge_hidden=12, h1_bridge_depth=3)
    model_fast.load_state_dict(model_ref.state_dict())

    trajs = [{"latent_states": torch.randn(1 + m, d)} for m in (1, 2, 3, 7, 15)]

    # Reference sequential official OATModel
    ref_losses = []
    for tr in trajs:
        z = tr["latent_states"]
        t = get_time_points(int(z.shape[0]))
        ref_losses.append(model_ref(z, t)["loss"])
    ref_loss = torch.stack(ref_losses).mean()
    ref_loss.backward()

    # Fast precomputed batched Euler-CDE
    pre = precompute_euler_cde_trajs(trajs)
    fast_loss, fast_sum = batched_oat_euler_loss(model_fast, pre, torch.device("cpu"))
    fast_loss.backward()

    assert torch.allclose(fast_loss, ref_loss, atol=1e-5, rtol=1e-5), f"{fast_loss} vs {ref_loss}"
    assert abs(fast_sum - float(ref_loss.item()) * len(trajs)) < 1e-4

    for (name, p_ref), (_, p_fast) in zip(model_ref.named_parameters(), model_fast.named_parameters()):
        if p_ref.grad is None:
            assert p_fast.grad is None, f"Unexpected grad on {name}"
        else:
            assert p_fast.grad is not None, f"Missing grad on {name}"
            assert torch.allclose(p_fast.grad, p_ref.grad, atol=1e-5, rtol=1e-4), (
                f"Grad mismatch on {name}: max diff={(p_fast.grad - p_ref.grad).abs().max().item()}"
            )
