"""CPU unit tests for SOAP baseline reproduction (input builder, SVD, rescoring, metrics)."""

from __future__ import annotations

import numpy as np
import torch

from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.soap.extract import (
    StepInputBuilder,
    serialize_turn,
)
from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.soap.sweep import (
    EPS,
    EvalSplitData,
    EvalTraj,
    apply_backprop_batch,
    backprop_operator,
    band_bounds,
    build_dependency_matrix_for_traj,
    compute_all_band_base_scores,
    evaluate_score_matrix,
    fit_svd,
    member_positions,
    rescore_backprop_1d,
    score_base,
)


class _DummyTokenizer:
    name_or_path = "dummy"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
        return f"<U>{msgs[0]['content']}</U><A><think>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_step_input_builder_truncation_and_spans():
    tok = _DummyTokenizer()
    steps = [
        {"agent": "human", "canonical_agent": "user", "content": "Solve X"},
        {"agent": "MagenticOneOrchestrator", "canonical_agent": "Orchestrator", "content": "Plan A"},
        {"agent": "WebSurfer", "canonical_agent": "WebSurfer", "content": "Click B"},
    ]
    b_raw = StepInputBuilder(steps, tok, use_canonical_agent=False)
    b_can = StepInputBuilder(steps, tok, use_canonical_agent=True)
    assert serialize_turn(steps, 1, use_canonical_agent=False).startswith("[MagenticOneOrchestrator] - Step 1:")
    assert serialize_turn(steps, 1, use_canonical_agent=True).startswith("[Orchestrator] - Step 1:")

    enc = b_raw.build(2, max_tokens=1000)
    assert not enc["hard_truncated"]
    assert set(enc["step_tokens"].keys()) == {0, 1, 2}
    # Step 2 tokens sit strictly after ctx_len
    assert enc["step_tokens"][2][0] == enc["ctx_len"]
    assert enc["step_tokens"][2][-1] == enc["input_ids"].shape[1] - 1

    # Sliding window drops oldest step 0 when tight
    tight_budget = enc["input_ids"].shape[1] - 5
    enc_tight = b_raw.build(2, max_tokens=tight_budget)
    assert 0 not in enc_tight["step_tokens"]
    assert 1 in enc_tight["step_tokens"] and 2 in enc_tight["step_tokens"]

    # Hard truncation when even step itself exceeds max_tokens
    enc_hard = b_can.build(2, max_tokens=10)
    assert enc_hard["hard_truncated"]
    assert enc_hard["input_ids"].shape[1] == 10
    assert list(enc_hard["step_tokens"].keys()) == [2]


def test_vectorized_band_scores_match_naive():
    torch.manual_seed(42)
    R_tr = torch.randn(80, 32).half()
    R_ev = torch.randn(25, 32).half()
    V = fit_svd(R_tr, n_components=8)
    bands = band_bounds(8)
    batch = compute_all_band_base_scores(R_ev, V, bands)
    assert batch.shape == (len(bands), 25)
    for bi, (cb, ce) in enumerate(bands):
        ref = score_base(R_ev, V, cb, ce)
        # SGEMM (full V) vs SGEMV (single-col V) can differ by 1 ULP on near-zero projections
        assert torch.allclose(batch[bi], ref, rtol=1e-4, atol=1e-5)
        assert torch.equal(torch.argsort(-batch[bi], stable=True), torch.argsort(-ref, stable=True))


def test_dependency_matrix_topw_before_dropping_unscored_and_backprop_parity():
    # Step 0 is unscored human turn; kept scoreable steps are [1, 2, 3]
    kept_steps = [1, 2, 3]
    # 8 full-attn layers; step 2 attends to ctx [0, 1] with weights [0.8, 0.2]
    # step 3 attends to ctx [0, 1, 2] with weights [0.1, 0.3, 0.6]
    raw_s2 = torch.tensor([[0.8, 0.2]] * 8, dtype=torch.float32)
    raw_s3 = torch.tensor([[0.1, 0.3, 0.6]] * 8, dtype=torch.float32)
    attn = {
        2: (raw_s2, torch.tensor([0, 1], dtype=torch.long)),
        3: (raw_s3, torch.tensor([0, 1, 2], dtype=torch.long)),
    }

    # With w=1: step 2's top-1 is step 0 (unscored) -> dropped -> row 1 is all zeros!
    W_w1 = build_dependency_matrix_for_traj(kept_steps, attn, 0, 2, w=1)
    assert torch.allclose(W_w1[1], torch.zeros(3))
    # step 3's top-1 is step 2 (local idx 1) -> weight 1.0
    assert torch.allclose(W_w1[2], torch.tensor([0.0, 1.0, 0.0]))

    # With w=2: step 2 keeps [0, 1], drops 0, renormalizes surviving [1] -> weight 1.0 at local 0
    W_w2 = build_dependency_matrix_for_traj(kept_steps, attn, 0, 2, w=2)
    assert torch.allclose(W_w2[1], torch.tensor([1.0, 0.0, 0.0]))
    # step 3 keeps [2, 1] with masses [0.6, 0.3] -> normalized [2/3, 1/3]
    assert torch.allclose(W_w2[2], torch.tensor([1.0 / 3.0, 2.0 / 3.0, 0.0]), atol=1e-6)

    # Linear operator parity vs rescore_backprop_1d
    base = torch.tensor([2.0, 5.0, 10.0], dtype=torch.float32)
    for gamma in (0.0, 0.4, 1.0):
        ref = rescore_backprop_1d(base, W_w2, gamma)
        M = backprop_operator(W_w2).numpy()
        split = EvalSplitData(
            name="toy",
            trajs=[EvalTraj("t0", "toy", kept_steps, kept_steps, ["orchestrator"] * 3, {1}, "orchestrator", attn)],
            traj_ranges=[(0, 3)],
            R_by_pos={},
        )
        B = apply_backprop_batch(base.numpy()[None, :], split, [M])
        got = base.numpy() + gamma * B[0]
        assert np.allclose(got, ref.numpy(), rtol=1e-6, atol=1e-6)
        if gamma == 0.0:
            assert torch.allclose(ref, base)


def test_evaluate_score_matrix_omap_stripped_gt_and_tiebreak():
    # Traj 0: orig_steps [1, 3, 4], GT is 3; tied scores [5.0, 5.0, 1.0] -> earliest (orig 1) wins T1, orig 3 is rank 2 (hits T3/T5)
    # Traj 1: orig_steps [1, 2], GT is 5 (stripped!) -> miss on T1/T3/T5/W1/MRR
    t0 = EvalTraj("t0", "ww", [1, 2, 3], [1, 3, 4], ["websurfer", "orchestrator", "coder"], {3}, "orchestrator", {})
    t1 = EvalTraj("t1", "ww", [1, 2], [1, 2], ["websurfer", "coder"], {5}, "websurfer", {})
    sp = EvalSplitData("ww", [t0, t1], [(0, 3), (3, 5)], {})
    scores = np.array([
        [5.0, 5.0, 1.0, 9.0, 1.0],  # cfg 0: t0 pred=1 (tie -> earliest, miss T1, hit T3/T5, dist=2 miss W1, mrr=0.5); t1 miss
        [1.0, 9.0, 2.0, 9.0, 1.0],  # cfg 1: t0 pred=3 (hit T1/T3/T5/W1/Ag1, mrr=1.0); t1 pred=1 (agent hit!)
    ], dtype=np.float32)
    m = evaluate_score_matrix(scores, sp)
    assert m["n"] == 2
    assert np.allclose(m["top1"], [0.0, 0.5])
    assert np.allclose(m["top3"], [0.5, 0.5])
    assert np.allclose(m["top5"], [0.5, 0.5])
    assert np.allclose(m["w1"], [0.0, 0.5])
    assert np.allclose(m["mrr"], [0.25, 0.5])
    assert np.allclose(m["agent1"], [0.5, 1.0])


def test_member_positions_qwen35():
    pos = ["embed", "act/3", "act/7", "act/11", "act/15", "act/19", "act/23", "act/27", "act/31", "act/31_normed"]
    assert member_positions(pos) == ["act/11", "act/15", "act/19", "act/23"]
