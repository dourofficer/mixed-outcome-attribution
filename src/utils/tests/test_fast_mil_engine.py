"""CPU unit tests for src.utils.fast_mil_engine (invariants, parity, packing, LPT sharding, Pillar 1B losses)."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.agentic_mil_engine import (
    _step_reg_loss,
    forward_mil_bag,
    load_c009_ckpt,
    pool_hidden_from_sequence,
    save_c009_ckpt,
)
from src.utils.agentic_v2 import AgenticEncodedTrace
from src.utils.fast_mil_engine import (
    FastLoRALinear,
    MILObjectiveConfig,
    apply_layer_grad_ckpt,
    build_varlen_pack_tensors,
    compute_adaptive_gc_fraction,
    compute_mil_trace_loss,
    extract_step_and_prompt_padded,
    pack_indices_by_token_budget,
    pool_last_token_and_prompt,
    run_fast_train_step,
    score_split_batched,
    shard_indices_lpt,
    upgrade_lora_to_fast,
)
from src.utils.gen_ab_lora import LoRALinear, get_adapter_state_dict, inject_lora, set_active_adapter
from src.utils.step_value_lora import StepValueHead


class _TinyCausalLayer(nn.Module):
    """Minimal causal self-attention + MLP layer supporting attention_mask for CPU parity testing."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.down_proj = nn.Linear(hidden * 2, hidden, bias=False)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.gradient_checkpointing = False

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        L = x.shape[1]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1)  # [B, 1, L]
            scores = scores.masked_fill(pad_mask, -1e9)
        attn_w = torch.softmax(scores, dim=-1)
        x = x + self.o_proj(torch.matmul(attn_w, v))
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyCausalLayer(hidden) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.embed_tokens(input_ids)
        for lyr in self.layers:
            h = lyr(h, attention_mask=attention_mask)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, _attn_implementation="sdpa", use_cache=False)
        self.model = _TinyBackbone(vocab, hidden, n_layers)
        self.lm_head = nn.Identity()


def _make_fake_trace(seed: int, n_steps: int, step_len: int, outcome_y: int) -> tuple[dict, AgenticEncodedTrace]:
    g = torch.Generator().manual_seed(seed)
    prompt_len = 5
    ids = torch.randint(1, 100, (prompt_len + n_steps * step_len,), generator=g).tolist()
    spans = [(prompt_len + i * step_len, prompt_len + (i + 1) * step_len) for i in range(n_steps)]
    enc = AgenticEncodedTrace(
        input_ids=ids,
        prompt_len=prompt_len,
        step_spans=spans,
        action_spans=spans,
        action_status_spans=spans,
        orig_step_indices=list(range(n_steps)),
        scoreable_mask=[True] * n_steps,
        truncated=False,
    )
    row = {
        "id": f"tr_{seed}",
        "task_id": f"task_{seed % 3}",
        "source": "unit_test",
        "outcome_y": int(outcome_y),
        "steps": [{"agent": "Agent", "content": f"step {i}"} for i in range(n_steps)],
        "gt_orig": 1 if outcome_y == 0 else -1,
    }
    return row, enc


def test_fast_lora_parity_and_ckpt_compat(tmp_path) -> None:
    torch.manual_seed(7)
    base_ref = nn.Linear(32, 48, bias=False, dtype=torch.bfloat16)
    lora_ref = LoRALinear(copy.deepcopy(base_ref), r=4, alpha=8.0, dropout=0.0, adapter_names=["a1"])
    with torch.no_grad():
        nn.init.normal_(lora_ref.lora_B["a1"].weight, std=0.05)

    # Clone into a tiny module tree to test upgrade_lora_to_fast & checkpoint I/O
    wrapper = nn.Sequential(copy.deepcopy(lora_ref))
    n_up = upgrade_lora_to_fast(wrapper)
    assert n_up == 1
    fast_mod = wrapper[0]
    assert isinstance(fast_mod, FastLoRALinear)
    assert isinstance(fast_mod, LoRALinear)

    # Forward & backward numerical parity in bf16
    x_ref = torch.randn(2, 11, 32, dtype=torch.bfloat16, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)
    y_ref = lora_ref(x_ref)
    y_fast = fast_mod(x_fast)
    assert torch.allclose(y_ref.float(), y_fast.float(), atol=2e-2, rtol=2e-2)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_fast.backward(grad_out)
    for p_r, p_f in zip(
        [lora_ref.lora_A["a1"].weight, lora_ref.lora_B["a1"].weight],
        [fast_mod.lora_A["a1"].weight, fast_mod.lora_B["a1"].weight],
    ):
        assert p_f.dtype == torch.float32
        cos = F.cosine_similarity(p_r.grad.reshape(1, -1), p_f.grad.reshape(1, -1)).item()
        assert cos > 0.9995

    # Active adapter None -> matches base layer exactly
    set_active_adapter(wrapper, None, trainable=False)
    assert torch.equal(fast_mod(x_fast.detach()), fast_mod.base_layer(x_fast.detach()))

    # Checkpoint roundtrip via save_c009_ckpt / load_c009_ckpt
    set_active_adapter(wrapper, "a1", trainable=True)
    head = StepValueHead(32, init_bias=0.0)
    ckpt_path = tmp_path / "fast_lora.pt"
    save_c009_ckpt(wrapper, head, None, "a1", ckpt_path)
    sd_before = get_adapter_state_dict(wrapper, "a1")
    with torch.no_grad():
        fast_mod.lora_B["a1"].weight.zero_()
    load_c009_ckpt(wrapper, head, None, "a1", ckpt_path)
    sd_after = get_adapter_state_dict(wrapper, "a1")
    for k in sd_before:
        assert torch.equal(sd_before[k], sd_after[k])


@pytest.mark.parametrize("mode", ["varlen", "padded"])
def test_pack_indices_by_token_budget_invariants(mode: str) -> None:
    lengths = [3200, 14000, 1800, 5100, 16384, 2400, 7200, 3900, 11000, 2900, 19000]
    budget = 10240
    groups = pack_indices_by_token_budget(lengths, budget, mode=mode, max_batch_size=4)

    flat = [idx for g in groups for idx in g]
    assert sorted(flat) == list(range(len(lengths)))

    for g in groups:
        assert 1 <= len(g) <= 4
        if len(g) > 1:
            if mode == "varlen":
                assert sum(lengths[i] for i in g) <= budget
            else:
                assert len(g) * max(lengths[i] for i in g) <= budget


@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_shard_indices_lpt_partition_and_balance(world_size: int) -> None:
    lengths = [14026, 12776, 10646, 9025, 6613, 6393, 6092, 6057, 5289, 5276, 4758, 4674, 4098, 3851, 3848, 3293]
    shards = [shard_indices_lpt(lengths, world_size, r) for r in range(world_size)]
    flat = [idx for s in shards for idx in s]
    assert sorted(flat) == list(range(len(lengths)))

    loads = [sum(lengths[i] for i in s) for s in shards]
    if world_size > 1:
        # LPT max-load overhead vs theoretical mean must be < 10% and strictly beat naive contiguous split
        ideal = sum(lengths) / float(world_size)
        assert max(loads) / ideal < 1.10
        naive_loads = [sum(lengths[r::world_size]) for r in range(world_size)]
        contiguous_loads = [
            sum(lengths[r * (len(lengths) // world_size) : (r + 1) * (len(lengths) // world_size)])
            for r in range(world_size)
        ]
        assert max(loads) <= max(contiguous_loads)
        assert max(loads) <= max(naive_loads) + 500


def test_adaptive_gc_monotonicity_and_spread() -> None:
    f_small = compute_adaptive_gc_fraction(4000, 32, total_vram_gb=80.0)
    f_med = compute_adaptive_gc_fraction(10000, 32, total_vram_gb=80.0)
    f_big = compute_adaptive_gc_fraction(16384, 32, total_vram_gb=80.0)
    assert 0.0 <= f_small <= f_med <= f_big <= 1.0
    assert f_small == 0.0
    assert f_big < 1.0  # 80 GB GPU still keeps some layers uncheckpointed at 16k

    f_40g = compute_adaptive_gc_fraction(10000, 32, total_vram_gb=40.0)
    assert f_40g >= f_med

    layers = [SimpleNamespace(gradient_checkpointing=False) for _ in range(32)]
    assert apply_layer_grad_ckpt(layers, 0.0) == 0
    assert all(not l.gradient_checkpointing for l in layers)
    assert apply_layer_grad_ckpt(layers, 0.5) == 16
    assert sum(1 for l in layers if l.gradient_checkpointing) == 16
    assert apply_layer_grad_ckpt(layers, 1.0) == 32
    assert all(l.gradient_checkpointing for l in layers)


def test_varlen_pack_tensors_and_pooling_parity() -> None:
    _, e1 = _make_fake_trace(1, n_steps=4, step_len=3, outcome_y=1)
    _, e2 = _make_fake_trace(2, n_steps=6, step_len=4, outcome_y=0)
    # Add an empty truncated span at the end of e2
    e2.step_spans.append((len(e2.input_ids), len(e2.input_ids)))
    e2.scoreable_mask.append(False)

    ids, pos_ids, cu_t, seq_idx, cu, max_len = build_varlen_pack_tensors([e1, e2], torch.device("cpu"))
    L1, L2 = len(e1.input_ids), len(e2.input_ids)
    assert ids.shape == (1, L1 + L2)
    assert cu == [0, L1, L1 + L2]
    assert cu_t.tolist() == cu
    assert max_len == max(L1, L2)
    assert pos_ids[0, :L1].tolist() == list(range(L1))
    assert pos_ids[0, L1:].tolist() == list(range(L2))
    assert seq_idx[0, :L1].tolist() == [0] * L1
    assert seq_idx[0, L1:].tolist() == [1] * L2

    # Pool parity vs agentic_mil_engine.pool_hidden_from_sequence
    h_seq = torch.randn(L2, 16)
    sh_fast, ph_fast, sv_fast = pool_last_token_and_prompt(h_seq, e2)
    sh_ref, sv_ref = pool_hidden_from_sequence(h_seq, e2, "last_token", token_pooler=None)
    assert sv_fast == sv_ref
    assert torch.equal(sh_fast, sh_ref)
    assert torch.equal(ph_fast, h_seq[e2.prompt_len - 1 : e2.prompt_len])


@pytest.mark.parametrize("objective", ["sym_botk_mean", "sym_botk_softmin", "softmin", "mean"])
def test_compute_mil_trace_loss_matches_reference(objective: str) -> None:
    torch.manual_seed(11)
    head = StepValueHead(16, init_bias=0.1)
    sh = torch.randn(7, 16, requires_grad=True)
    ph = torch.randn(1, 16, requires_grad=True)
    valid_bools = [True, True, False, True, True, True, True]

    for y_val in (0.0, 1.0):
        obj_cfg = MILObjectiveConfig(
            objective=objective,
            kappa=1.5,
            topk=3,
            logit_l2_weight=1e-3,
            pass_var_weight=0.05,
        )
        out_fast = compute_mil_trace_loss(head, sh, ph, valid_bools, y_val, obj_cfg)

        vm = torch.tensor(valid_bools, dtype=torch.bool)
        ref_bag = forward_mil_bag(head, sh, objective=objective, kappa=1.5, topk=3, valid_mask=vm)
        ref_bce = F.binary_cross_entropy_with_logits(ref_bag["bag_logit"], torch.tensor(y_val))
        ref_reg = _step_reg_loss(
            ref_bag["step_logits"], vm, is_pass=(y_val > 0.5), logit_l2_weight=1e-3, pass_var_weight=0.05
        )
        ref_total = ref_bce + ref_reg
        assert torch.allclose(out_fast["loss"], ref_total, atol=1e-6)
        assert torch.allclose(out_fast["bag_bce"], ref_bce, atol=1e-6)


def test_pillar1b_prefix_value_bce_and_hybrid_with_z0() -> None:
    torch.manual_seed(23)
    head = StepValueHead(16, init_bias=0.0)
    sh = torch.randn(5, 16, requires_grad=True)
    ph = torch.randn(1, 16, requires_grad=True)
    valid_bools = [True, True, True, False, True]

    # Pure per-prefix value BCE + z0 anchor
    cfg_prefix = MILObjectiveConfig(
        objective="prefix_value_bce",
        z0_bce_weight=0.25,
        logit_l2_weight=0.0,
        pass_var_weight=0.0,
    )
    res_p = compute_mil_trace_loss(head, sh, ph, valid_bools, 0.0, cfg_prefix)
    z = head(sh)
    z0 = head(ph).squeeze()
    vm = torch.tensor(valid_bools, dtype=torch.bool)
    expected_p = F.binary_cross_entropy_with_logits(z[vm], torch.zeros(4)).mean() + 0.25 * F.binary_cross_entropy_with_logits(z0, torch.tensor(0.0))
    assert torch.allclose(res_p["loss"], expected_p, atol=1e-6)

    # Verify gradients flow into both step_hidden AND prompt_hidden
    res_p["loss"].backward()
    assert sh.grad is not None and sh.grad[vm].abs().sum() > 0
    assert sh.grad[~vm].abs().sum() == 0  # invalid step receives zero grad
    assert ph.grad is not None and ph.grad.abs().sum() > 0

    # Hybrid: 0.7 * sym_botk_mean + 0.3 * prefix_bce + 0.1 * z0
    sh2 = sh.detach().clone().requires_grad_(True)
    ph2 = ph.detach().clone().requires_grad_(True)
    cfg_hyb = MILObjectiveConfig(
        objective="sym_botk_mean",
        topk=2,
        bag_bce_weight=0.7,
        prefix_bce_weight=0.3,
        z0_bce_weight=0.1,
        logit_l2_weight=0.0,
        pass_var_weight=0.0,
    )
    res_h = compute_mil_trace_loss(head, sh2, ph2, valid_bools, 1.0, cfg_hyb)
    expected_h = 0.7 * res_h["bag_bce"] + 0.3 * res_h["prefix_bce"] + 0.1 * res_h["z0_bce"]
    assert torch.allclose(res_h["loss"].detach(), expected_h, atol=1e-6)


def test_end_to_end_padded_train_and_eval_parity_cpu() -> None:
    torch.manual_seed(42)
    model_ref = _TinyCausalLM(vocab=128, hidden=32, n_layers=2)
    inject_lora(
        model_ref,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        r=4,
        alpha=8.0,
        dropout=0.0,
        adapter_names=["a1"],
    )
    set_active_adapter(model_ref, "a1", trainable=True)
    with torch.no_grad():
        for m in model_ref.modules():
            if isinstance(m, LoRALinear):
                nn.init.normal_(m.lora_B["a1"].weight, std=0.02)
    head_ref = StepValueHead(32, init_bias=0.0)

    model_fast = copy.deepcopy(model_ref)
    upgrade_lora_to_fast(model_fast)
    head_fast = copy.deepcopy(head_ref)

    data = [
        _make_fake_trace(10, n_steps=3, step_len=4, outcome_y=1),
        _make_fake_trace(11, n_steps=5, step_len=5, outcome_y=0),
        _make_fake_trace(12, n_steps=4, step_len=3, outcome_y=1),
        _make_fake_trace(13, n_steps=6, step_len=4, outcome_y=0),
    ]
    rows = [r for r, _ in data]
    encs = [e for _, e in data]

    # 1. Zero-leakage check on right-padded batch
    enc_alt = copy.deepcopy(encs[1])
    enc_alt.input_ids = [99] * len(enc_alt.input_ids)
    out_solo = extract_step_and_prompt_padded(model_fast, [encs[0]], torch.device("cpu"))[0]
    out_pair1 = extract_step_and_prompt_padded(model_fast, [encs[0], encs[1]], torch.device("cpu"))[0]
    out_pair2 = extract_step_and_prompt_padded(model_fast, [encs[0], enc_alt], torch.device("cpu"))[0]
    assert torch.allclose(out_solo[0], out_pair1[0], atol=1e-5)
    assert torch.allclose(out_pair1[0], out_pair2[0], atol=1e-6)

    # 2. Eval parity (score_split_batched vs B=1 sequential)
    scored_batched = score_split_batched(
        model_fast,
        head_fast,
        rows,
        encs,
        torch.device("cpu"),
        objective="sym_botk_mean",
        topk=2,
        eval_token_budget=64,
        pack_mode="padded",
        show_progress=False,
    )
    scored_b1 = score_split_batched(
        model_ref,
        head_ref,
        rows,
        encs,
        torch.device("cpu"),
        objective="sym_botk_mean",
        topk=2,
        eval_token_budget=1,
        pack_mode="padded",
        show_progress=False,
    )
    assert [r["id"] for r in scored_batched] == [r["id"] for r in rows]
    for rb, r1 in zip(scored_batched, scored_b1):
        assert abs(rb["bag_logit"] - r1["bag_logit"]) < 1e-5
        assert abs(rb["z0"] - r1["z0"]) < 1e-5
        assert torch.allclose(torch.tensor(rb["step_logits"]), torch.tensor(r1["step_logits"]), atol=1e-5)

    # 3. Full train step gradient & parameter-update parity
    obj_cfg = MILObjectiveConfig(objective="sym_botk_mean", topk=2, logit_l2_weight=1e-4, pass_var_weight=0.02)
    lp_ref = [p for p in model_ref.parameters() if p.requires_grad]
    hp_ref = list(head_ref.parameters())
    opt_ref = torch.optim.AdamW([{"params": lp_ref, "lr": 1e-3}, {"params": hp_ref, "lr": 1e-3}])

    lp_fast = [p for p in model_fast.parameters() if p.requires_grad]
    hp_fast = list(head_fast.parameters())
    opt_fast = torch.optim.AdamW([{"params": lp_fast, "lr": 1e-3}, {"params": hp_fast, "lr": 1e-3}])

    res_ref = run_fast_train_step(
        model_ref, head_ref, rows, encs, opt_ref, lp_ref, hp_ref, torch.device("cpu"),
        obj_cfg=obj_cfg, pack_token_budget=1, pack_mode="padded", adaptive_gc=False,
    )
    res_fast = run_fast_train_step(
        model_fast, head_fast, rows, encs, opt_fast, lp_fast, hp_fast, torch.device("cpu"),
        obj_cfg=obj_cfg, pack_token_budget=80, pack_mode="padded", adaptive_gc=False,
    )
    assert abs(res_ref["bce"] - res_fast["bce"]) < 1e-5
    assert res_ref["acc05"] == res_fast["acc05"]
    for p1, p2 in zip(lp_ref + hp_ref, lp_fast + hp_fast):
        assert torch.allclose(p1.data, p2.data, atol=1e-5)
