"""Unit tests for gen_ab_shared_contrastive core math, 2-phase exact gradients, and evaluation."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from src.experiments.c004_lora_outcome_attribution.gen_ab_shared_contrastive.evaluate import (
    evaluate_arm,
    format_summary_md,
)
from src.experiments.c004_lora_outcome_attribution.gen_ab_shared_contrastive.train_stage2_contrastive import (
    accumulate_pair_gradients_two_phase,
)
from src.utils.gen_ab_lora import (
    EncodedTrace,
    aggregate_step_scores,
    build_actprm_stage1_and_pairs,
    build_val_mixed_pairs,
    compute_masked_lm_loss,
    compute_trace_step_logprobs_and_nll,
    inject_lora,
    pairwise_contrastive_loss,
    save_lora_adapter,
    load_lora_adapter,
    score_trace_step_logprobs,
    set_active_adapter,
)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.up_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        x = self.emb(input_ids)
        h = torch.tanh(self.q_proj(x)) + self.up_proj(x)
        return SimpleNamespace(last_hidden_state=h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab=vocab, hidden=hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def _make_encoded(tokens: list[int], prompt_len: int, step_lens: list[int], append_eos: bool = True) -> EncodedTrace:
    spans = []
    pos = prompt_len
    for sl in step_lens:
        spans.append((pos, pos + sl))
        pos += sl
    ids = list(tokens)
    labels = [-100 if i < prompt_len else tid for i, tid in enumerate(ids)]
    if append_eos:
        ids.append(1)
        labels.append(1)
    return EncodedTrace(input_ids=ids, labels=labels, prompt_len=prompt_len, step_spans=spans, truncated=False)


def test_stage1_and_pairs_disjoint_and_balanced() -> None:
    rows = []
    # 10 all-pass tasks, 12 all-fail tasks, 6 mixed tasks (K=2)
    idx = 0
    for t in range(10):
        for k in range(2):
            rows.append({"id": f"r{idx}", "task_id": f"p{t}", "outcome_y": 1})
            idx += 1
    for t in range(12):
        for k in range(2):
            rows.append({"id": f"r{idx}", "task_id": f"f{t}", "outcome_y": 0})
            idx += 1
    for t in range(6):
        rows.append({"id": f"r{idx}", "task_id": f"m{t}", "outcome_y": 1})
        idx += 1
        rows.append({"id": f"r{idx}", "task_id": f"m{t}", "outcome_y": 0})
        idx += 1

    s1, pairs = build_actprm_stage1_and_pairs(rows, n_stage1_pass_tasks=4, n_stage1_fail_tasks=4, seed=42)
    assert len(s1) == 16  # 4*2 + 4*2
    assert sum(r["outcome_y"] == 1 for r in s1) == 8
    assert sum(r["outcome_y"] == 0 for r in s1) == 8
    assert len(pairs) == 6
    s1_tids = {r["task_id"] for r in s1}
    s2_tids = {p["task_id"] for p, _ in pairs}
    assert s1_tids.isdisjoint(s2_tids)
    for p, n in pairs:
        assert p["task_id"] == n["task_id"]
        assert p["outcome_y"] == 1 and n["outcome_y"] == 0

    vp = build_val_mixed_pairs(rows, max_pairs=4, seed=42)
    assert len(vp) == 4


def test_soft_min_properties() -> None:
    # Zero length bias at ell == 0
    for T in (1, 3, 10, 25):
        v = aggregate_step_scores(torch.zeros(T), mode="soft_min", kappa=0.5)
        assert abs(float(v.item())) < 1e-6

    # Constant preservation
    c = -1.73
    v = aggregate_step_scores(torch.full((7,), c), mode="soft_min", kappa=0.5)
    assert abs(float(v.item()) - c) < 1e-5

    # Gradient concentrates on the worst (most negative) step
    ell = torch.tensor([0.2, 0.1, -3.0, 0.0], requires_grad=True)
    sm = aggregate_step_scores(ell, mode="soft_min", kappa=0.5)
    assert float(ell.min()) <= float(sm) <= float(ell.mean())
    sm.backward()
    assert ell.grad is not None
    assert int(torch.argmax(ell.grad).item()) == 2
    assert abs(float(ell.grad.sum().item()) - 1.0) < 1e-5


def test_compute_trace_step_logprobs_and_nll_matches_reference() -> None:
    torch.manual_seed(0)
    model = _TinyCausalLM()
    enc = _make_encoded(list(range(2, 16)), prompt_len=4, step_lens=[3, 4, 3], append_eos=True)
    dev = torch.device("cpu")

    ids = torch.tensor([enc.input_ids], dtype=torch.long)
    labels = torch.tensor([enc.labels], dtype=torch.long)
    ref_nll, ref_n = compute_masked_lm_loss(model, ids, labels, chunk_size=3)
    ref_steps, _ = score_trace_step_logprobs(model, enc, device=dev, chunk_size=3)

    step_lp, mean_nll, n_valid = compute_trace_step_logprobs_and_nll(model, enc, device=dev, chunk_size=3)
    assert n_valid == ref_n
    assert torch.allclose(mean_nll, ref_nll, atol=1e-5)
    assert np.allclose(step_lp.detach().numpy(), ref_steps, atol=1e-5)


def test_two_phase_gradient_matches_joint_backprop() -> None:
    torch.manual_seed(7)
    base_model = _TinyCausalLM(vocab=32, hidden=16)
    inject_lora(base_model, target_modules=("q_proj", "up_proj"), r=4, alpha=8.0, dropout=0.0, adapter_names=("A", "B"))
    # Give A and B distinct nonzero weights so gradients are non-trivial
    for p in base_model.parameters():
        if p.requires_grad:
            with torch.no_grad():
                p.uniform_(-0.2, 0.2)

    enc_pos = _make_encoded([2, 3, 4, 5, 6, 7, 8, 9, 10, 11], prompt_len=3, step_lens=[2, 3, 2], append_eos=True)
    enc_neg = _make_encoded([2, 3, 4, 5, 6, 15, 16, 17, 18, 19, 20], prompt_len=3, step_lens=[2, 4, 2], append_eos=True)
    dev = torch.device("cpu")

    ref_pos = torch.tensor([-2.1, -3.4, -1.9], dtype=torch.float32)
    ref_neg = torch.tensor([-2.0, -4.1, -2.2], dtype=torch.float32)

    for arm in ("shared_gedi_sum", "shared_gedi_min", "shared_dpo_min"):
        is_gedi = arm.startswith("shared_gedi")
        pool_mode = "sum" if arm == "shared_gedi_sum" else "soft_min"
        beta = 0.05 if arm == "shared_gedi_sum" else 0.25
        kappa = 0.5
        gedi_lambda = 0.5
        dpo_nll_weight = 0.1
        grad_scale = 0.5

        # 1. Naive joint-graph reference gradients (keep both A and B requires_grad=True during backward)
        m_joint = copy.deepcopy(base_model)
        set_active_adapter(m_joint, "A", trainable=True)
        a_pos, nll_pos, _ = compute_trace_step_logprobs_and_nll(m_joint, enc_pos, device=dev, chunk_size=3)
        a_neg, _, _ = compute_trace_step_logprobs_and_nll(m_joint, enc_neg, device=dev, chunk_size=3)
        if is_gedi:
            set_active_adapter(m_joint, "B", trainable=True)
            b_pos, _, _ = compute_trace_step_logprobs_and_nll(m_joint, enc_pos, device=dev, chunk_size=3)
            b_neg, nll_neg, _ = compute_trace_step_logprobs_and_nll(m_joint, enc_neg, device=dev, chunk_size=3)
            # Re-enable requires_grad on both A and B before joint backward
            for name, p in m_joint.named_parameters():
                if ".lora_A." in name or ".lora_B." in name:
                    p.requires_grad = True
            c_loss, _, _, _ = pairwise_contrastive_loss(a_pos, b_pos, a_neg, b_neg, mode=pool_mode, beta=beta, kappa=kappa)
            loss_joint = grad_scale * (gedi_lambda * c_loss + (1.0 - gedi_lambda) * 0.5 * (nll_pos + nll_neg))
        else:
            c_loss, _, _, _ = pairwise_contrastive_loss(
                a_pos, ref_pos, a_neg, ref_neg, mode=pool_mode, beta=beta, kappa=kappa
            )
            loss_joint = grad_scale * (c_loss + dpo_nll_weight * nll_pos)
        loss_joint.backward()
        joint_grads = {
            name: p.grad.detach().clone()
            for name, p in m_joint.named_parameters()
            if p.grad is not None
        }

        # 2. Exact 2-phase single-trace gradients
        m_two = copy.deepcopy(base_model)
        accumulate_pair_gradients_two_phase(
            model=m_two,
            enc_pos=enc_pos,
            enc_neg=enc_neg,
            arm=arm,
            device=dev,
            chunk_size=3,
            beta=beta,
            kappa=kappa,
            gedi_lambda=gedi_lambda,
            dpo_nll_weight=dpo_nll_weight,
            grad_scale=grad_scale,
            ref_pos_logps=ref_pos if not is_gedi else None,
            ref_neg_logps=ref_neg if not is_gedi else None,
        )
        two_grads = {
            name: p.grad.detach().clone()
            for name, p in m_two.named_parameters()
            if p.grad is not None
        }

        assert set(joint_grads.keys()) == set(two_grads.keys()), f"Grad key mismatch for {arm}"
        for name in joint_grads:
            assert torch.allclose(two_grads[name], joint_grads[name], atol=1e-5, rtol=1e-4), (
                f"Gradient mismatch for {arm} on {name}: max_diff={(two_grads[name] - joint_grads[name]).abs().max()}"
            )


def test_shared_init_zero_margin_and_contrastive_step(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = _TinyCausalLM(vocab=32, hidden=16)
    inject_lora(model, target_modules=("q_proj", "up_proj"), r=4, alpha=8.0, dropout=0.0, adapter_names=("style", "A", "B"))
    for p in set_active_adapter(model, "style", trainable=True):
        with torch.no_grad():
            p.uniform_(-0.1, 0.1)
    ckpt = tmp_path / "style.pt"
    save_lora_adapter(model, "style", ckpt)
    load_lora_adapter(model, "A", ckpt)
    load_lora_adapter(model, "B", ckpt)

    # Identical prefix step 0, diverging step 1 (error step in neg)
    enc_pos = _make_encoded([2, 3, 4, 5, 6, 7, 8, 9, 10], prompt_len=3, step_lens=[3, 3], append_eos=True)
    enc_neg = _make_encoded([2, 3, 4, 5, 6, 7, 20, 21, 22], prompt_len=3, step_lens=[3, 3], append_eos=True)
    dev = torch.device("cpu")

    opt_params = set_active_adapter(model, "A", trainable=True) + set_active_adapter(model, "B", trainable=True)
    opt = torch.optim.AdamW(opt_params, lr=5e-2)

    # Step 0 must give exact 0 margin and log(2) contrastive loss
    opt.zero_grad(set_to_none=True)
    st0 = accumulate_pair_gradients_two_phase(
        model, enc_pos, enc_neg, arm="shared_gedi_min", device=dev, chunk_size=4, beta=0.5, kappa=0.5, gedi_lambda=0.8
    )
    assert abs(st0["raw_margin"]) < 1e-5
    assert abs(st0["contrast_loss"] - math.log(2.0)) < 1e-5
    opt.step()

    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        st = accumulate_pair_gradients_two_phase(
            model, enc_pos, enc_neg, arm="shared_gedi_min", device=dev, chunk_size=4, beta=0.5, kappa=0.5, gedi_lambda=0.8
        )
        opt.step()
    assert st["raw_margin"] > 0.2
    assert st["contrast_loss"] < math.log(2.0)


def test_evaluate_synthetic_shards(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    subsets = ("gsm8k", "math", "olympiadbench", "omnimath")
    for arm in ("pi_style", "shared_gen_ab", "shared_gedi_min", "shared_dpo_min"):
        sdir = tmp_path / "scores" / arm
        sdir.mkdir(parents=True, exist_ok=True)
        for ds_name in ("actprm_val", "actprm_test", "prm800k_test", "processbench_test"):
            rows = []
            for i in range(24):
                is_pass = (i // len(subsets)) % 2 == 0
                T = 5
                t_star = -1 if is_pass else (i % 4)
                base_lp = rng.normal(-2.0, 0.2, size=T)
                if arm == "pi_style":
                    lp_a = base_lp
                    lp_b = base_lp
                else:
                    lp_a = base_lp.copy()
                    lp_b = base_lp.copy()
                    if t_star >= 0:
                        lp_a[t_star] -= 2.5
                rows.append(
                    {
                        "id": f"{ds_name}_{i:03d}",
                        "task_id": f"t_{i // 2}",
                        "subset": subsets[i % len(subsets)],
                        "outcome_y": 1 if is_pass else 0,
                        "task_pass_rate": 0.5 if i % 3 == 0 else 0.0,
                        "has_error": not is_pass,
                        "first_error_step": t_star,
                        "num_steps": T,
                        "truncated": False,
                        "logp_a": [float(x) for x in lp_a],
                        "logp_b": [float(x) for x in lp_b],
                        "step_tok_lens": [20] * T,
                    }
                )
            (sdir / f"{ds_name}_s0.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    results = {}
    for arm in ("pi_style", "shared_gen_ab", "shared_gedi_min", "shared_dpo_min"):
        results[arm] = evaluate_arm(arm, tmp_path, kappa=0.5)
    assert results["shared_gedi_min"]["actprm_test"]["readouts"]["neg_llr"]["all"]["step1"] > 0.9
    assert results["shared_gedi_min"]["actprm_test"]["llr_snr"]["llr_mean_at_tstar"] < -1.0
    md = format_summary_md(results)
    assert "shared_gedi_min" in md and "pi_style" in md and "Step-Level LLR" in md
