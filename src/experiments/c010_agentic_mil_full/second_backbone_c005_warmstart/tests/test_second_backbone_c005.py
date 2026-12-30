"""Fast CPU unit tests for second_backbone_c005_warmstart."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.experiments.c010_agentic_mil_full.second_backbone_c005_warmstart.train import (
    ARM_NAME,
    aggregate_step_logits_softmin_lse,
    build_clean_mixed_pairs,
    compute_all_readouts_from_record,
    format_and_encode_trace_templated,
    load_fast_tokenizer,
    m3_softmin_forward_and_loss,
    resolve_model_setup,
    resolve_pad_token_id,
    save_mil_ckpt,
)
from src.utils.agentic_mil_engine import load_c009_ckpt
from src.utils.config import check as check_configs, resolve as resolve_config
from src.utils.gen_ab_lora import inject_lora, set_active_adapter
from src.utils.step_value_lora import StepValueHead


class _TinyDecoderBlock(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        mlp = self.down_proj(torch.nn.functional.silu(self.gate_proj(attn)) * self.up_proj(attn))
        return x + mlp


class _TinyDecoder(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.model = nn.Sequential(_TinyDecoderBlock(hidden_size), _TinyDecoderBlock(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def _numpy_softmin_lse(z: np.ndarray, kappa: float = 1.0) -> float:
    a = -kappa * z
    m = float(np.max(a))
    lse = m + float(np.log(np.sum(np.exp(a - m))))
    return -(lse - float(np.log(len(z)))) / kappa


def test_softmin_lse_parity_and_invariants() -> None:
    rng = np.random.default_rng(2026)
    for kappa in (0.5, 1.0, 2.0):
        z_np = rng.normal(loc=0.1, scale=1.8, size=8).astype(np.float64)
        z_t = torch.tensor(z_np, dtype=torch.float32, requires_grad=True)
        out_t = aggregate_step_logits_softmin_lse(z_t, kappa=kappa)
        assert np.isclose(float(out_t.item()), _numpy_softmin_lse(z_np, kappa=kappa), atol=1e-5)
        out_t.backward()
        assert z_t.grad is not None and np.isclose(float(z_t.grad.sum().item()), 1.0, atol=1e-6)
    # Length invariance
    assert np.isclose(float(aggregate_step_logits_softmin_lse(torch.full((2,), 1.25)).item()), 1.25, atol=1e-5)
    assert np.isclose(float(aggregate_step_logits_softmin_lse(torch.full((20,), 1.25)).item()), 1.25, atol=1e-5)


def test_build_clean_mixed_pairs_and_readouts() -> None:
    pairs = build_clean_mixed_pairs(
        [
            {"id": "t2_f", "task_id": "t2", "outcome_y": 0},
            {"id": "t1_p", "task_id": "t1", "outcome_y": 1},
            {"id": "t2_p", "task_id": "t2", "outcome_y": 1},
            {"id": "t1_f", "task_id": "t1", "outcome_y": 0},
        ]
    )
    assert [p["task_id"] for p, _ in pairs] == ["t1", "t2"]
    ro = compute_all_readouts_from_record({"validity_logits": [3.0, 2.6, -3.2, -3.8]})
    assert int(np.argmax(ro["prob_drop"])) == 2
    assert int(np.argmax(ro["first_error_post"])) == 2


def test_multi_backbone_config_resolution_and_check() -> None:
    repo = Path(__file__).resolve().parents[5]
    cfg_path = repo / "scripts/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/config.yaml"
    resolved = resolve_config(cfg_path)
    ms_nem, lbl_nem, tm_nem = resolve_model_setup(resolved, "nemotron_nano8b")
    ms_min, lbl_min, tm_min = resolve_model_setup(resolved, "ministral3_8b")
    assert lbl_nem == "Llama-3.1-Nemotron-Nano-8B-v1"
    assert lbl_min == "Ministral-3-8B-Reasoning-2512"
    assert tm_nem == "chat_think_off"
    assert tm_min == "chat_inst_direct"
    assert ms_nem["max_seq_len"] == 4096 and ms_min["max_seq_len"] == 4096
    assert "Llama-3.1-Nemotron-Nano-8B-v1" in ms_nem["model_path"]
    assert "Ministral-3-8B-Reasoning-2512-text" in ms_min["model_path"]

    for fname in ("llama31_nemotron_nano_8b_lora_longctx_v1.yaml", "ministral3_8b_reasoning_lora_longctx_v1.yaml"):
        assert (repo / "setup/model" / fname).is_file()

    issues = [m for m in check_configs(repo) if "c010_agentic_mil_full" in m]
    assert issues == [], f"Unexpected C010 setup check issues: {issues}"


def test_ckpt_roundtrip_with_load_c009_ckpt(tmp_path: Path) -> None:
    torch.manual_seed(11)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    m1 = _TinyDecoder(16)
    inject_lora(m1, target_modules=targets, r=4, alpha=8.0, dropout=0.0, adapter_names=("step",))
    set_active_adapter(m1, "step", trainable=True)
    h1 = StepValueHead(16, init_bias=0.0)
    opt = torch.optim.AdamW([p for p in m1.parameters() if p.requires_grad] + list(h1.parameters()), lr=1e-2)
    x = torch.randn(5, 16)
    m3_softmin_forward_and_loss(h1, m1(x), y=0.0, kappa=1.0)["loss"].backward()
    opt.step()

    ckpt = tmp_path / "ckpt_end.pt"
    save_mil_ckpt(m1, h1, "step", ARM_NAME, ckpt, metadata={"opt_step": 312})

    torch.manual_seed(11)
    m2 = _TinyDecoder(16)
    inject_lora(m2, target_modules=targets, r=4, alpha=8.0, dropout=0.0, adapter_names=("c010_p1e_mil",))
    h2 = StepValueHead(16, init_bias=2.0)
    meta = load_c009_ckpt(m2, h2, None, "c010_p1e_mil", ckpt, strict_head=True)
    assert meta["opt_step"] == 312
    set_active_adapter(m2, "c010_p1e_mil", trainable=False)
    with torch.no_grad():
        assert torch.allclose(h1(m1(x)), h2(m2(x)), atol=1e-6)


def test_real_tokenizers_official_template_bos_pad_and_spans() -> None:
    nem_dir = Path("/export/home3/thanhdo/hub/nvidia/Llama-3.1-Nemotron-Nano-8B-v1")
    min_dir = Path("/export/home3/thanhdo/hub/mistralai/Ministral-3-8B-Reasoning-2512-text")
    if not (nem_dir.is_dir() and min_dir.is_dir()):
        pytest.skip("Local model tokenizers not present")

    prompt = "What is 12 * 13?"
    steps = ["Break 13 into 10 + 3.", "12 * 10 = 120 and 12 * 3 = 36.", "120 + 36 = 156."]

    # 1. Nemotron-Nano-8B: BOS=128000, no double BOS, official finetune right pad 128004
    t_nem = load_fast_tokenizer(str(nem_dir))
    assert resolve_pad_token_id(t_nem, str(nem_dir)) == 128004
    enc_nem = format_and_encode_trace_templated(prompt, steps, t_nem, template_mode="chat_think_off", max_seq_len=512)
    assert enc_nem.input_ids[0] == 128000
    assert enc_nem.input_ids[1] != 128000
    assert 128006 in enc_nem.input_ids[: enc_nem.prompt_len]  # <|start_header_id|>
    assert 128009 in enc_nem.input_ids[: enc_nem.prompt_len]  # <|eot_id|>
    for st_text, (s, e) in zip(steps, enc_nem.step_spans):
        assert e > s
        assert st_text.strip() in t_nem.decode(enc_nem.input_ids[s:e])

    # 2. Ministral-3-8B-Reasoning-2512-text: BOS=1, no double BOS, official <pad>=11, [INST]=3, [/INST]=4
    t_min = load_fast_tokenizer(str(min_dir))
    assert resolve_pad_token_id(t_min, str(min_dir)) == 11
    enc_min = format_and_encode_trace_templated(prompt, steps, t_min, template_mode="chat_inst_direct", max_seq_len=512)
    assert enc_min.input_ids[0] == 1
    assert enc_min.input_ids[1] != 1
    assert 17 in enc_min.input_ids[: enc_min.prompt_len]  # [SYSTEM_PROMPT]
    assert 3 in enc_min.input_ids[: enc_min.prompt_len] and 4 in enc_min.input_ids[: enc_min.prompt_len]
    for st_text, (s, e) in zip(steps, enc_min.step_spans):
        assert e > s
        assert st_text.strip() in t_min.decode(enc_min.input_ids[s:e])
