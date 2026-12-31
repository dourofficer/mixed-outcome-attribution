"""CPU property tests for C010 `p235_train_readout_aligned`.

Inputs
    Synthetic step sequences, a tiny causal dummy LLM with LoRA (dropout=0.2), and `config.yaml`.

Outputs
    Pytest assertions verifying logit saturation, Drop-MIL monotonicity, H_int prefix isolation,
    exact hybrid co-packed/GradCache gradient equivalence (atol=1e-5), terminal-shortcut resistance,
    and config/V2.5 artifact integrity.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from src.experiments.c010_agentic_mil_full.p235_train_readout_aligned.engine_p235 import (
    P235ArmSpec,
    cap_logits_1d,
    cap_logits_np,
    compute_extra_readouts_np,
    compute_p235_batch_loss_from_hidden,
    compute_pair_prefix_losses_p235,
    extract_same_task_pairs,
    plan_pair_copacked_groups,
    run_p235_train_step,
    score_split_p235,
    soft_prob_drop_score_1d,
    softmin_lse_1d,
    softmin_lse_np,
)
from src.utils.agentic_v2 import AgenticEncodedTrace
from src.utils.config import resolve
from src.utils.fast_mil_engine import extract_step_and_prompt_padded
from src.utils.gen_ab_lora import inject_lora, set_active_adapter
from src.utils.step_value_lora import StepValueHead

REPO = Path(__file__).resolve().parents[5]


class _TinyCausalBackbone(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        x = self.embed(input_ids)
        csum = torch.cumsum(x, dim=1)
        denom = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        h = torch.tanh(self.q_proj(csum / denom))
        return SimpleNamespace(last_hidden_state=self.o_proj(h) + x)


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
        ids.extend(rng.integers(1, 60, size=sl).tolist())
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


def test_cap_logits_and_softmin_mirrors() -> None:
    vals = [-8.0, -3.0, -0.5, 0.0, 0.5, 3.0, 8.0]
    zt = torch.tensor(vals, dtype=torch.float32, requires_grad=True)
    zc = cap_logits_1d(zt, 3.0)
    zc_np = cap_logits_np(vals, 3.0)
    assert np.allclose(zc.detach().numpy(), zc_np, atol=1e-6)
    assert float(zc.abs().max().item()) <= 3.0
    # Gradient at -8.0 must be heavily attenuated compared to gradient at 0.0 (kills -6 terminal sink).
    zc.sum().backward()
    assert float(zt.grad[0].item()) < 0.05 * float(zt.grad[3].item())
    # Exact Soft-Min Torch vs NumPy mirror.
    assert abs(float(softmin_lse_1d(zc.detach(), 1.0).item()) - softmin_lse_np(zc_np, 1.0)) < 1e-6


def test_drop_score_monotonicity_and_interior_prefix_isolation() -> None:
    # Sharp onset drop must score strictly higher than smeared ramp, which scores higher than clean pass.
    z_clean = torch.tensor([2.5, 2.4, 2.6, 2.3, 2.5])
    z_smear = torch.tensor([2.0, 1.0, 0.0, -1.0, -2.0])
    z_sharp = torch.tensor([2.5, 2.5, -2.5, -2.5, -2.5])
    d_clean = float(soft_prob_drop_score_1d(z_clean, beta=10.0).item())
    d_smear = float(soft_prob_drop_score_1d(z_smear, beta=10.0).item())
    d_sharp = float(soft_prob_drop_score_1d(z_sharp, beta=10.0).item())
    assert 0.0 < d_clean < d_smear < d_sharp < 1.0
    assert d_sharp > 0.70 and d_clean < 0.15

    # Interior prefix isolation: when M+ = 6 and M- = 5 with prefix_fail_trim=1, H_int = 4!
    # Perturbing z_neg[4] (the failing trace's final step!) MUST give 0.0 difference on pair loss!
    spec = P235ArmSpec(kappa=1.0, logit_cap=3.0, prefix_fail_trim=1, lambda_prefix=0.75, lambda_drop=0.5, lambda_pref_drop=0.5)
    zp = torch.tensor([1.2, 1.0, 1.1, 0.9, 1.3, 1.0])
    zn_a = torch.tensor([1.1, 0.8, -1.2, -1.4, -6.0])
    zn_b = torch.tensor([1.1, 0.8, -1.2, -1.4, +6.0])
    la, pm_a, pd_a, m_a, h_a = compute_pair_prefix_losses_p235(zp, zn_a, spec)
    lb, pm_b, pd_b, m_b, h_b = compute_pair_prefix_losses_p235(zp, zn_b, spec)
    assert h_a == 4 and h_b == 4
    assert torch.allclose(la, lb, atol=0.0, rtol=0.0)
    assert torch.allclose(pm_a, pm_b, atol=0.0, rtol=0.0)
    assert torch.allclose(pd_a, pd_b, atol=0.0, rtol=0.0)
    assert torch.allclose(m_a, m_b, atol=0.0, rtol=0.0)


def test_extra_readouts_pinpoint_exact_step_change_and_ignore_bounce() -> None:
    # Step function with an upward sawtooth bounce after onset at t=2 and a late crash at t=5.
    z = [2.0, 1.8, -1.2, 0.9, -1.0, -4.0]
    ex = compute_extra_readouts_np(z, z_prompt=2.0)
    assert int(np.argmax(ex["runmin_p1"])) == 2
    assert int(np.argmax(ex["sse2_p"])) == 2


def test_hybrid_copacked_and_gradcache_exact_gradient_equivalence() -> None:
    """Verify co-packed single-pass + oversized 2-trace GradCache matches full-batch backprop bit-for-bit (1e-5)."""
    torch.manual_seed(2026)
    H = 16
    lm_ref = _TinyCausalLM(vocab_size=64, hidden_size=H)
    inject_lora(lm_ref, target_modules=["q_proj", "o_proj"], r=4, alpha=8.0, dropout=0.2, adapter_names=["m"])
    set_active_adapter(lm_ref, "m", trainable=True)
    with torch.no_grad():
        for name, p in lm_ref.named_parameters():
            if "lora_B" in name:
                nn.init.normal_(p, std=0.1)

    head_ref = StepValueHead(H, init_bias=0.1)
    lm_opt = copy.deepcopy(lm_ref)
    head_opt = copy.deepcopy(head_ref)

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
    spec = P235ArmSpec(
        kappa=1.0, logit_cap=3.0, prefix_fail_trim=1,
        lambda_prefix=0.75, lambda_drop=0.50, lambda_pref_drop=0.50,
    )

    all_lens = [len(e.input_ids) for e in batch_encs]
    pairs = extract_same_task_pairs(batch_rows)
    sp_packs, ov_pairs = plan_pair_copacked_groups(all_lens, pairs, pack_token_budget=40, pair_singlepass_budget=45, mode="padded")
    assert len(sp_packs) >= 1 and ov_pairs == [(1, 4)]

    device = torch.device("cpu")
    lm_ref.train()
    head_ref.train()
    torch.manual_seed(777)
    sh_ref: list[torch.Tensor | None] = [None] * len(batch_rows)
    vb_ref: list[list[bool] | None] = [None] * len(batch_rows)
    for pack_indices, _ in sp_packs:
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

    ref_out = compute_p235_batch_loss_from_hidden(
        head_ref, [x for x in sh_ref if x is not None], [v for v in vb_ref if v is not None], batch_rows, spec
    )
    ref_out["loss"].backward()

    lm_opt.train()
    head_opt.train()
    lora_opt = [p for p in lm_opt.parameters() if p.requires_grad]
    head_opt_params = list(head_opt.parameters())
    opt = torch.optim.SGD(lora_opt + head_opt_params, lr=0.0)
    torch.manual_seed(777)
    stats = run_p235_train_step(
        lm_opt, head_opt, batch_rows, batch_encs, opt, lora_opt, head_opt_params, device,
        spec=spec, max_grad_norm=1e9, pack_token_budget=40, pair_singlepass_budget=45, pack_mode="padded", adaptive_gc=False,
    )
    assert stats["n_pairs"] == 2.0 and stats["n_gradcache_pairs"] == 1.0
    assert abs(stats["loss"] - float(ref_out["loss"].item())) < 1e-5
    for (n1, p1), (n2, p2) in zip(lm_ref.named_parameters(), lm_opt.named_parameters()):
        if p1.requires_grad:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"LoRA mismatch on {n1}"
    for (n1, p1), (n2, p2) in zip(head_ref.named_parameters(), head_opt.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Head mismatch on {n1}"


def test_score_split_p235_and_config_resolution() -> None:
    lm = _TinyCausalLM(vocab_size=64, hidden_size=16)
    head = StepValueHead(16)
    rows = [{"id": "r0", "task_id": "T0", "source": "cap", "outcome_y": 0, "steps": [{"agent": "user"}, {"agent": "Expert"}, {"agent": "Expert"}]}]
    encs = [_make_encoded_trace(3, [3, 4, 4], [False, True, True])]
    sc = score_split_p235(lm, head, rows, encs, torch.device("cpu"), spec=P235ArmSpec(), show_progress=False)
    assert len(sc) == 1 and len(sc[0]["step_logits"]) == 3 and np.isfinite(sc[0]["z0"])

    cfg_path = REPO / "scripts/experiments/c010_agentic_mil_full/p235_train_readout_aligned/config.yaml"
    resolved = resolve(cfg_path)
    assert set(resolved["params"]["arms"].keys()) == {
        "cap_intpref_cap_sm10",
        "cap_drop_intpref_cap_sm10",
        "m1_intpref_cap_sm10",
        "m1_drop_intpref_cap_sm10",
    }
    prep_root = REPO / str(resolved["params"]["prepared_dir"])
    assert (prep_root / "eval_te_cap_v25.jsonl").is_file()
    assert (prep_root / "eval_te_m1_v22.jsonl").is_file()
