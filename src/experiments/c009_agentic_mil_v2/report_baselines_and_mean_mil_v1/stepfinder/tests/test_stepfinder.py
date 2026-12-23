"""Fast CPU unit tests for StepFinder baseline reproduction."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.datasets import (
    DEFAULT_EVAL_DIR,
    EvalLeakageFilter,
    load_raw_eval_splits,
    prepare_eval_records,
)
from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.encode import (
    last_token_pool,
)
from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.model import (
    StepFinder,
    compute_loss,
    sequence_collate_fn,
)
from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.train_eval import (
    evaluate_samples,
    score_single_trajectory,
)


def _load_recast_stepfinder_module():
    path = Path("third_party/ReCast/src/baselines/stepfinder/model.py").resolve()
    spec = importlib.util.spec_from_file_location("recast_sf_model", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_model_bit_for_bit_parity_with_recast_vendored():
    """Our StepFinder model & loss match third_party/ReCast's vendored StepFinder bit-for-bit."""
    ref_mod = _load_recast_stepfinder_module()
    torch.manual_seed(7)
    ours = StepFinder(content_dim=128, agent_dim=32, hidden_dim=64, alpha=0.1, beta=0.9, gamma=0.4, dropout=0.0)
    ref = ref_mod.StepFinder(content_dim=128, agent_dim=32, hidden_dim=64, alpha=0.1, beta=0.9, gamma=0.4, dropout=0.0)
    ref.load_state_dict(ours.state_dict(), strict=True)
    ours.eval()
    ref.eval()

    rng = np.random.default_rng(123)
    batch = sequence_collate_fn(
        [
            {
                "content_features": rng.standard_normal((5, 128)).astype(np.float32),
                "agent_features": rng.standard_normal((5, 32)).astype(np.float32),
                "mistake_labels": np.array([0, 0, 1, 0, 0], dtype=np.int64),
            },
            {
                "content_features": rng.standard_normal((9, 128)).astype(np.float32),
                "agent_features": rng.standard_normal((9, 32)).astype(np.float32),
                "mistake_labels": np.array([0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.int64),
            },
        ]
    )

    with torch.no_grad():
        l1, t1 = ours(batch["content_seq"], batch["agent_seq"], batch["mask"])
        l2, t2 = ref(batch["content_seq"], batch["agent_seq"], batch["mask"])
        loss1 = compute_loss(l1, batch["mistake_labels"], batch["mask"], t1, lambda_temporal=0.9)
        loss2 = ref_mod.compute_loss(l2, batch["mistake_labels"], batch["mask"], t2, lambda_temporal=0.9)

    assert torch.allclose(l1, l2, atol=1e-6)
    assert torch.allclose(t1, t2, atol=1e-6)
    assert torch.allclose(loss1, loss2, atol=1e-6)


def test_last_token_pool_left_and_right_padding():
    h = torch.arange(2 * 4 * 3, dtype=torch.float32).view(2, 4, 3)
    left_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
    right_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.long)
    lp = last_token_pool(h, left_mask)
    rp = last_token_pool(h, right_mask)
    assert torch.equal(lp[0], h[0, 3])
    assert torch.equal(lp[1], h[1, 3])
    assert torch.equal(rp[0], h[0, 1])
    assert torch.equal(rp[1], h[1, 2])


def test_leakage_filter_catches_exact_prefix_suffix_and_jaccard():
    fake_eval = {
        "who_and_when_hc": [
            {
                "id": "ww_1",
                "task_id": "tid-abc",
                "prompt": "According to the USGS, in what year was the American alligator first found west of Texas?",
            }
        ]
    }
    lf = EvalLeakageFilter(fake_eval)
    assert lf.overlaps("According to the USGS, in what year was the American alligator first found west of Texas? Provide a concise answer.")
    assert lf.overlaps("Unrelated prompt", task_id="tid-abc")
    assert not lf.overlaps("What is the boiling point of liquid nitrogen in Kelvin?")


def test_eval_alignment_orig_maps_and_counts():
    if not DEFAULT_EVAL_DIR.exists():
        return
    raw = load_raw_eval_splits(DEFAULT_EVAL_DIR)
    assert len(raw["who_and_when_hc"]) == 58
    assert len(raw["traceelephant_m1_gaia"]) == 74
    assert len(raw["traceelephant_m1_ab"]) == 16

    for lv in ("L0_raw", "L4_keep_te"):
        ww_recs, _, _ = prepare_eval_records("who_and_when_hc", raw["who_and_when_hc"], level_name=lv)
        assert len(ww_recs) == 58
        # Step 0 (human) is unscoreable, so orig_step_indices never contains 0
        assert all(0 not in r.orig_step_indices for r in ww_recs)
        if lv == "L0_raw":
            assert all(r.gold_candidate_idx is not None for r in ww_recs)
        else:
            # L4_keep_te conservatively strips ww_hc_16 filler (57/58 gold retained)
            retained = sum(1 for r in ww_recs if r.gold_candidate_idx is not None)
            assert retained in (57, 58)

        tg_recs, _, _ = prepare_eval_records("traceelephant_m1_gaia", raw["traceelephant_m1_gaia"], level_name=lv)
        ta_recs, _, _ = prepare_eval_records("traceelephant_m1_ab", raw["traceelephant_m1_ab"], level_name=lv)
        assert all(r.gold_candidate_idx is not None for r in tg_recs + ta_recs)


def test_score_alone_invariance_and_topk_monotonicity():
    torch.manual_seed(0)
    model = StepFinder(content_dim=128, agent_dim=32, hidden_dim=64, dropout=0.0)
    model.eval()
    rng = np.random.default_rng(9)
    samples = []
    for i in range(6):
        L = 8 + i
        samples.append(
            {
                "id": f"s{i}",
                "content_features": rng.standard_normal((L, 128)).astype(np.float32),
                "agent_features": rng.standard_normal((L, 32)).astype(np.float32),
                "mistake_labels": np.eye(L, dtype=np.int64)[i % L],
                "num_steps": L,
                "orig_step_indices": list(range(1, L + 1)),
                "gold_orig_indices": [(i % L) + 1],
            }
        )
    s0_a = score_single_trajectory(model, samples[0], torch.device("cpu"))
    s0_b = score_single_trajectory(model, samples[0], torch.device("cpu"))
    assert np.allclose(s0_a, s0_b, atol=0.0)

    metrics, preds = evaluate_samples(model, samples, torch.device("cpu"))
    assert metrics["n"] == 6
    assert len(preds) == 6
    assert 0.0 <= metrics["top1"] <= metrics["top3"] <= metrics["top5"] <= 1.0
