"""CPU property tests for C010 `p234_method_design` (zero-init, horizon isolation, exact co-packed/GradCache equiv, V2.5).

Inputs
    Synthetic float32 hidden sequences, a tiny causal dummy LLM with LoRALinear (dropout=0.2),
    `prepared_4k_v25/` outputs, and `scripts/experiments/c010_agentic_mil_full/p234_method_design/config.yaml`.

Outputs
    Pytest assertions verifying every mathematical and StandardizeV2.5 invariant before any GPU run.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from src.experiments.c010_agentic_mil_full.p234_method_design.engine_p234 import (
    P234ArmSpec,
    compute_p234_batch_loss_from_hidden,
    extract_same_task_pairs,
    plan_pair_copacked_groups,
    run_p234_train_step,
    score_split_p234,
    softmin_lse_1d,
    softmin_lse_np,
)
from src.experiments.c010_agentic_mil_full.p234_method_design.heads_p234 import (
    BilinearLookaheadStepHead,
    load_warm_start_into_p234_head,
)
from src.experiments.c010_agentic_mil_full.p234_method_design.prepare_v25_captain import (
    is_select_next_speaker_step,
    strip_select_next_speaker_record,
)
from src.utils.agentic_mil_engine import save_c009_ckpt
from src.utils.agentic_v2 import AgenticEncodedTrace
from src.utils.config import resolve
from src.utils.fast_mil_engine import extract_step_and_prompt_padded
from src.utils.gen_ab_lora import inject_lora, set_active_adapter
from src.utils.standardize_v2 import evaluate_predictions_v2
from src.utils.step_value_lora import StepValueHead


REPO = Path(__file__).resolve().parents[5]


class _TinyCausalBackbone(nn.Module):
    """Minimal causal backbone exposing `.model` + `q_proj` Linear so LoRA + dropout work identically on CPU."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        x = self.embed(input_ids)  # [B, L, H]
        csum = torch.cumsum(x, dim=1)
        denom = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        h = torch.tanh(self.q_proj(csum / denom))
        out = self.o_proj(h) + x
        return SimpleNamespace(last_hidden_state=out)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, _attn_implementation="sdpa")
        self.model = _TinyCausalBackbone(vocab_size=vocab_size, hidden_size=hidden_size)


def _make_encoded_trace(seed: int, step_lens: list[int], scoreable_mask: list[bool]) -> AgenticEncodedTrace:
    rng = np.random.default_rng(seed)
    prompt_len = 3
    ids = rng.integers(1, 60, size=prompt_len).tolist()
    spans: list[tuple[int, int]] = []
    cur = prompt_len
    for sl in step_lens:
        step_ids = rng.integers(1, 60, size=sl).tolist()
        ids.extend(step_ids)
        spans.append((cur, cur + sl))
        cur += sl
    return AgenticEncodedTrace(
        input_ids=ids,
        prompt_len=prompt_len,
        step_spans=spans,
        action_spans=list(spans),
        action_status_spans=list(spans),
        orig_step_indices=list(range(len(step_lens))),
        scoreable_mask=list(scoreable_mask),
        truncated=False,
    )


def test_zero_init_equivalence_and_warm_start_transfer(tmp_path: Path) -> None:
    torch.manual_seed(0)
    H = 32
    base_head = StepValueHead(H, init_bias=1.35)
    causal_head = BilinearLookaheadStepHead(H, lookahead_window=0, init_bias=0.0)
    look_head = BilinearLookaheadStepHead(H, lookahead_window=2, rank=8, init_bias=0.0)

    lm = _TinyCausalLM(hidden_size=H)
    inject_lora(lm, target_modules=["q_proj", "o_proj"], r=4, alpha=8.0, dropout=0.0, adapter_names=["a"])
    set_active_adapter(lm, "a", trainable=True)
    ckpt_p = tmp_path / "c005_ref.pt"
    save_c009_ckpt(lm, base_head, None, "a", ckpt_p)

    load_warm_start_into_p234_head(lm, causal_head, "a", ckpt_p)
    load_warm_start_into_p234_head(lm, look_head, "a", ckpt_p)

    h = torch.randn(9, H)
    hp = torch.randn(1, H)
    vm = torch.tensor([False, True, True, True, False, True, True, True, True])

    z_base = base_head(h)
    z_causal = causal_head.forward_all_steps(h, valid_mask=vm)
    z_look = look_head.forward_all_steps(h, valid_mask=vm)

    assert torch.allclose(z_causal, z_base, atol=0.0, rtol=0.0)
    assert torch.allclose(z_look, z_base, atol=0.0, rtol=0.0)
    assert torch.allclose(look_head.forward_prompt(hp), base_head(hp), atol=0.0, rtol=0.0)


def test_strict_horizon_and_prompt_and_mask_isolation() -> None:
    torch.manual_seed(7)
    H = 24
    # Uncentered head: pointwise z_t is strictly isolated from s > t + 2.
    head_raw = BilinearLookaheadStepHead(H, lookahead_window=2, rank=8, lookahead_center=False, lookahead_cap=2.0)
    head = BilinearLookaheadStepHead(H, lookahead_window=2, rank=8, lookahead_center=True, lookahead_cap=2.0)
    with torch.no_grad():
        for mod_r, mod_c in zip(head_raw.w_fut, head.w_fut):
            nn.init.normal_(mod_r.weight, std=0.2)
            mod_c.weight.copy_(mod_r.weight)
        head.w_q.weight.copy_(head_raw.w_q.weight)
        head.proj.weight.copy_(head_raw.proj.weight)
        head.proj.bias.copy_(head_raw.proj.bias)

    # 1. Perturbing step s > t + 2 with non-constant noise:
    #    - uncentered: 0.0 pointwise difference on z[:3]
    #    - centered: 0.0 difference on all interior pairwise differences z_t - z_s for t,s < 3 (cancels scalar mean)
    h = torch.randn(10, H)
    h_pert = h.clone()
    h_pert[5:] = h_pert[5:] + 3.5 * torch.randn_like(h_pert[5:])
    z_ra = head_raw.forward_valid_seq(h)
    z_rb = head_raw.forward_valid_seq(h_pert)
    assert torch.allclose(z_ra[:3], z_rb[:3], atol=0.0, rtol=0.0)
    assert not torch.allclose(z_ra[3:5], z_rb[3:5], atol=1e-4)

    z_ca = head.forward_valid_seq(h)
    z_cb = head.forward_valid_seq(h_pert)
    assert torch.allclose(z_ca[:3] - z_ca[0], z_cb[:3] - z_cb[0], atol=1e-6, rtol=0.0)
    assert not torch.allclose(z_ca[3:5] - z_ca[0], z_cb[3:5] - z_cb[0], atol=1e-4)

    # 2. Prefix horizon=H isolation: perturbing steps >= H must give 0.0 difference on z_{1:H} (even with centering).
    h_after_h = h.clone()
    h_after_h[6:] = h_after_h[6:] + 4.2 * torch.randn_like(h_after_h[6:])
    z_pref_a = head.forward_valid_steps(h, horizon=6)
    z_pref_b = head.forward_valid_steps(h_after_h, horizon=6)
    assert z_pref_a.shape == (6,)
    assert torch.allclose(z_pref_a, z_pref_b, atol=0.0, rtol=0.0)

    # 3. Non-scoreable (valid_mask=False) steps must NOT shift lookahead offsets or leak into valid logits.
    vm = torch.tensor([False, True, True, False, True, True, True, False, True, True])
    h_noise_invalid = h.clone()
    h_noise_invalid[~vm] = h_noise_invalid[~vm] + 9.9 * torch.randn_like(h_noise_invalid[~vm])
    z_all_1 = head.forward_all_steps(h, valid_mask=vm)
    z_all_2 = head.forward_all_steps(h_noise_invalid, valid_mask=vm)
    z_compact = head.forward_valid_seq(h[vm])
    assert torch.allclose(z_all_1[vm], z_all_2[vm], atol=0.0, rtol=0.0)
    assert torch.allclose(z_all_1[vm], z_compact, atol=0.0, rtol=0.0)

    # 4. Prompt anchor z_0 is strictly causal and never touches lookahead weights.
    hp = torch.randn(1, H)
    z0_before = head.forward_prompt(hp).clone()
    with torch.no_grad():
        for mod in head.w_fut:
            mod.weight.mul_(10.0)
    z0_after = head.forward_prompt(hp)
    assert torch.allclose(z0_before, z0_after, atol=0.0, rtol=0.0)


def test_centered_bounded_lookahead_blocks_tail_staircase_shortcut() -> None:
    """Verify trace-centered bounded lookahead has exact 0 mean shift and zero cliff under constant-mean bilinear attack."""
    torch.manual_seed(19)
    H = 32
    cap = 2.0
    head = BilinearLookaheadStepHead(H, lookahead_window=2, rank=8, lookahead_center=True, lookahead_cap=cap)
    # Adversarial attack: identical positive direction across all steps so uncentered raw delta_k is huge and positive.
    with torch.no_grad():
        head.w_q.weight.fill_(0.5)
        for mod in head.w_fut:
            mod.weight.fill_(5.0)

    # Nearly constant positive-aligned hidden states + small per-step jitter.
    base = torch.arange(H, dtype=torch.float32) - H / 2.0
    h = base.unsqueeze(0).repeat(12, 1) + 0.01 * torch.randn(12, H)
    z_causal = head.proj(head.norm(h)).squeeze(-1)
    z_look = head.forward_valid_seq(h)
    diff = z_look - z_causal

    # Exact zero sum of lookahead corrections across the whole trace, and zero boundary cliff at tail.
    assert abs(float(diff.sum().item())) < 1e-5
    assert abs(float(diff[-1].item())) == 0.0
    assert float(diff.abs().max().item()) < 0.05  # constant positive raw delta (+100) collapses cleanly to ~0

    # Random hidden states with huge W_fut weights: bounded strictly by 2*cap per offset and exact zero total sum.
    with torch.no_grad():
        for mod in head.w_fut:
            nn.init.normal_(mod.weight, std=10.0)
    h_rand = torch.randn(15, H)
    diff_rand = head.forward_valid_seq(h_rand) - head.proj(head.norm(h_rand)).squeeze(-1)
    assert abs(float(diff_rand.sum().item())) < 1e-5
    assert float(diff_rand.abs().max().item()) <= 2.0 * cap * 2 + 1e-5

    # Short trace edge case (M=2, M=3): finite, no NaN, zero sum.
    for m_short in (1, 2, 3):
        d_s = head.forward_valid_seq(h_rand[:m_short]) - head.proj(head.norm(h_rand[:m_short])).squeeze(-1)
        assert torch.isfinite(d_s).all()
        assert abs(float(d_s.sum().item())) < 1e-5


def test_softmin_torch_numpy_mirror_and_same_task_pairing() -> None:
    vals = [-2.3, 0.5, 1.8, -0.7, 3.1]
    t_val = float(softmin_lse_1d(torch.tensor(vals, dtype=torch.float32), kappa=1.0).item())
    n_val = softmin_lse_np(vals, kappa=1.0)
    assert abs(t_val - n_val) < 1e-6

    rows = [
        {"source": "s1", "task_id": "t1", "outcome_y": 1},
        {"source": "s1", "task_id": "t2", "outcome_y": 1},
        {"source": "s2", "task_id": "t1", "outcome_y": 1},
        {"source": "s1", "task_id": "t1", "outcome_y": 0},
        {"source": "s1", "task_id": "t3", "outcome_y": 0},
        {"source": "s2", "task_id": "t1", "outcome_y": 0},
    ]
    pairs = extract_same_task_pairs(rows)
    assert pairs == [(0, 3), (2, 5)]


def test_hybrid_copacked_and_gradcache_exact_gradient_equivalence() -> None:
    """Verify hybrid single-pass co-packed pairs + singletons + rare oversized 2-trace GradCache matches unchunked backprop."""
    torch.manual_seed(1234)
    H = 16
    lm_ref = _TinyCausalLM(vocab_size=64, hidden_size=H)
    inject_lora(lm_ref, target_modules=["q_proj", "o_proj"], r=4, alpha=8.0, dropout=0.2, adapter_names=["m"])
    set_active_adapter(lm_ref, "m", trainable=True)
    with torch.no_grad():
        for name, p in lm_ref.named_parameters():
            if "lora_B" in name:
                nn.init.normal_(p, std=0.1)

    head_ref = BilinearLookaheadStepHead(H, lookahead_window=2, rank=6)
    with torch.no_grad():
        for mod in head_ref.w_fut:
            nn.init.normal_(mod.weight, std=0.1)

    lm_opt = copy.deepcopy(lm_ref)
    head_opt = copy.deepcopy(head_ref)

    # 6-trace batch exercising ALL 3 paths simultaneously:
    #   - Pair 1 (idx 0, 3): short co-packable pair (len 15 + 15 -> padded cost 30 <= pair_singlepass_budget=45)
    #   - Pair 2 (idx 1, 4): oversized GradCache pair (len 32 + 39 -> padded cost 78 > pair_singlepass_budget=45)
    #   - Singletons (idx 2, 5): unpaired traces (different task_ids)
    batch_rows = [
        {"id": "p0", "source": "cap", "task_id": "T_short", "outcome_y": 1, "steps": [{}] * 4},
        {"id": "p1", "source": "cap", "task_id": "T_long", "outcome_y": 1, "steps": [{}] * 6},
        {"id": "p2", "source": "cap", "task_id": "T_unp_p", "outcome_y": 1, "steps": [{}] * 3},
        {"id": "n0", "source": "cap", "task_id": "T_short", "outcome_y": 0, "steps": [{}] * 4},
        {"id": "n1", "source": "cap", "task_id": "T_long", "outcome_y": 0, "steps": [{}] * 7},
        {"id": "n2", "source": "cap", "task_id": "T_unp_n", "outcome_y": 0, "steps": [{}] * 3},
    ]
    batch_encs = [
        _make_encoded_trace(10, [3, 3, 3, 3], [False, True, True, True]),
        _make_encoded_trace(11, [5, 5, 5, 5, 5, 4], [True, True, True, True, True, True]),
        _make_encoded_trace(12, [3, 3, 3], [True, True, True]),
        _make_encoded_trace(13, [3, 3, 3, 3], [True, True, True, True]),
        _make_encoded_trace(14, [5, 5, 5, 6, 5, 5, 5], [True, True, False, True, True, True, True]),
        _make_encoded_trace(15, [4, 4, 4], [True, True, True]),
    ]
    spec = P234ArmSpec(kappa=1.0, lookahead_window=2, lookahead_rank=6, lambda_prefix=0.25)

    all_lens = [len(e.input_ids) for e in batch_encs]
    pairs = extract_same_task_pairs(batch_rows)
    sp_packs, ov_pairs = plan_pair_copacked_groups(
        all_lens,
        pairs,
        pack_token_budget=40,
        pair_singlepass_budget=45,
        mode="padded",
    )
    assert len(sp_packs) >= 1 and len(ov_pairs) == 1
    assert ov_pairs == [(1, 4)]

    # 1. Reference unchunked full-batch forward + backward following the EXACT same pack execution order & seed.
    device = torch.device("cpu")
    lm_ref.train()
    head_ref.train()
    torch.manual_seed(999)
    sh_ref: list[torch.Tensor | None] = [None] * len(batch_rows)
    vb_ref: list[list[bool] | None] = [None] * len(batch_rows)
    for pack_indices, _pack_pairs in sp_packs:
        g_encs = [batch_encs[i] for i in pack_indices]
        outs = extract_step_and_prompt_padded(lm_ref, g_encs, device, pad_token_id=0, pooling_mode="last_token")
        for gi, (sh, _ph, sv), enc_i in zip(pack_indices, outs, g_encs):
            sh_ref[gi] = sh.float()
            vb_ref[gi] = [bool(v and sc) for v, sc in zip(sv, enc_i.scoreable_mask)]
    for p_idx, n_idx in ov_pairs:
        for gi in (p_idx, n_idx):
            outs = extract_step_and_prompt_padded(lm_ref, [batch_encs[gi]], device, pad_token_id=0, pooling_mode="last_token")
            sh, _ph, sv = outs[0]
            sh_ref[gi] = sh.float()
            vb_ref[gi] = [bool(v and sc) for v, sc in zip(sv, batch_encs[gi].scoreable_mask)]

    ref_out = compute_p234_batch_loss_from_hidden(
        head_ref,
        [x for x in sh_ref if x is not None],
        [v for v in vb_ref if v is not None],
        batch_rows,
        spec,
    )
    ref_out["loss"].backward()

    # 2. Optimized run_p234_train_step with lr=0 so weights stay intact and raw unclipped grads match bit-for-bit.
    lm_opt.train()
    head_opt.train()
    lora_opt = [p for p in lm_opt.parameters() if p.requires_grad]
    head_opt_params = list(head_opt.parameters())
    opt = torch.optim.SGD(lora_opt + head_opt_params, lr=0.0)

    torch.manual_seed(999)
    stats = run_p234_train_step(
        lm_opt,
        head_opt,
        batch_rows,
        batch_encs,
        opt,
        lora_opt,
        head_opt_params,
        device,
        spec=spec,
        max_grad_norm=1e9,
        pack_token_budget=40,
        pair_singlepass_budget=45,
        pack_mode="padded",
        pad_token_id=0,
        adaptive_gc=False,
    )

    assert stats["n_pairs"] == 2.0
    assert stats["n_gradcache_pairs"] == 1.0
    assert abs(stats["loss"] - float(ref_out["loss"].item())) < 1e-6
    assert abs(stats["prefix_bt"] - float(ref_out["prefix_bt"])) < 1e-6

    for (n1, p1), (n2, p2) in zip(lm_ref.named_parameters(), lm_opt.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), (
                f"LoRA grad mismatch on {n1}: max_diff={(p1.grad - p2.grad).abs().max().item()}"
            )
    for (n1, p1), (n2, p2) in zip(head_ref.named_parameters(), head_opt.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on head.{n1}"
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), (
            f"Head grad mismatch on {n1}: max_diff={(p1.grad - p2.grad).abs().max().item()}"
        )


def test_score_split_p234_forwards_valid_mask_and_causal_z0() -> None:
    torch.manual_seed(42)
    H = 16
    lm = _TinyCausalLM(vocab_size=64, hidden_size=H)
    head = BilinearLookaheadStepHead(H, lookahead_window=2, rank=6)
    with torch.no_grad():
        for mod in head.w_fut:
            nn.init.normal_(mod.weight, std=0.2)

    rows = [
        {
            "id": "r0",
            "task_id": "T0",
            "source": "m1",
            "outcome_y": 0,
            "steps": [{"agent": "user"}, {"agent": "Orchestrator"}, {"agent": "WebSurfer"}, {"agent": "Orchestrator"}],
        }
    ]
    encs = [_make_encoded_trace(5, [3, 4, 4, 3], [False, True, True, True])]
    spec = P234ArmSpec(kappa=1.0, lookahead_window=2, lookahead_rank=6, lambda_prefix=0.0)
    scored = score_split_p234(lm, head, rows, encs, torch.device("cpu"), spec=spec, show_progress=False)
    assert len(scored) == 1
    assert len(scored[0]["step_logits"]) == 4
    assert scored[0]["scoreable_mask"] == [False, True, True, True]
    assert np.isfinite(scored[0]["z0"])
    assert np.isfinite(scored[0]["bag_logit"])


def test_standardize_v25_omits_only_select_next_speaker_and_preserves_fair_denom() -> None:
    rec_omitted_gt = {
        "id": "x0",
        "gt_orig": 1,
        "raw_num_steps": 4,
        "orig_step_map": [0, 1, 2, 3],
        "steps": [
            {"index": 0, "agent": "Orchestrator", "content": "Team assembly JSON"},
            {"index": 1, "agent": "Orchestrator", "content": "Select next speaker: Web_Expert"},
            {"index": 2, "agent": "Web_Expert", "content": "Searched web."},
            {"index": 3, "agent": "Orchestrator", "content": "Final synthesis answer."},
        ],
    }
    rec_kept_gt = {
        "id": "x1",
        "gt_orig": 2,
        "raw_num_steps": 4,
        "orig_step_map": [0, 1, 2, 3],
        "steps": list(rec_omitted_gt["steps"]),
    }
    f0, st0 = strip_select_next_speaker_record(rec_omitted_gt)
    f1, st1 = strip_select_next_speaker_record(rec_kept_gt)
    assert len(f0["steps"]) == 3 and f0["orig_step_map"] == [0, 2, 3]
    assert st0["gt_omitted"] == 1 and st1["gt_preserved"] == 1
    assert all(not is_select_next_speaker_step(s) for s in f0["steps"])

    # Fairness check: evaluate_predictions_v2 MUST score x0 as a miss in denominator n=2 (top1 = 0.5, NOT 1.0!).
    ev = evaluate_predictions_v2(
        [f0, f1],
        z_by_id={"x0": [3.0, -5.0, -5.0], "x1": [3.0, -5.0, -5.0]},
        z0_by_id={"x0": 3.0, "x1": 3.0},
    )
    assert ev["n"] == 2
    assert ev["readouts"]["logit_drop"]["top1"] == 0.5


def test_config_resolution_and_v25_artifacts_clean() -> None:
    cfg_path = REPO / "scripts/experiments/c010_agentic_mil_full/p234_method_design/config.yaml"
    resolved = resolve(cfg_path)
    arms = resolved["params"]["arms"]
    expected_arms = {
        "m1_v24_causal_sm10",
        "m1_v24_lookw2_sm10",
        "m1_v24_causal_sm10_pref25",
        "m1_v24_lookw2_sm10_pref25",
        "cap_v24_causal_sm10",
        "cap_v24_lookw2_sm10",
        "cap_v24_causal_sm10_pref25",
        "cap_v24_lookw2_sm10_pref25",
    }
    assert set(arms.keys()) == expected_arms
    assert resolved["params"]["train_seed"] == 20261228
    assert resolved["params"]["pair_singlepass_budget"] == 20480

    prep_root = REPO / str(resolved["params"]["prepared_dir"])
    for rel in (
        "m1/clean_hybrid_75_25_fixed_dual.jsonl",
        "m1/val_clean_ww_hc_view.jsonl",
        "m1/val_clean_te_m1_view_v22.jsonl",
        "captain/clean_hybrid_75_25_fixed_dual.jsonl",
        "captain/val_clean_ww_ag_view.jsonl",
        "captain/val_clean_te_cap_view.jsonl",
        "eval_ww_hc_v22.jsonl",
        "eval_te_m1_v22.jsonl",
        "eval_te_m1_ledger_only_diag.jsonl",
        "eval_ww_ag_merged.jsonl",
        "eval_ww_ag_merged_raw_term.jsonl",
        "eval_te_cap_v25.jsonl",
    ):
        assert (prep_root / rel).is_file(), f"Missing StandardizeV2.5 artifact: {prep_root / rel}"

    # Verify 0 Select-next-speaker steps remain in eval_te_cap_v25.jsonl and exact n=85 / 81 GT preserved / 4 omitted.
    te_rows = [json.loads(l) for l in (prep_root / "eval_te_cap_v25.jsonl").open("r", encoding="utf-8") if l.strip()]
    assert len(te_rows) == 85
    assert sum(1 for r in te_rows for s in r["steps"] if is_select_next_speaker_step(s)) == 0
    assert sum(1 for r in te_rows if int(r["gt_orig"]) in set(r["orig_step_map"])) == 81
