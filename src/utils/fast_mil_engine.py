"""High-throughput zero-math-compromise MIL training and evaluation engine for Qwen3.5-9B & hybrid LLMs.

Inputs
    model           HuggingFace CausalLM (e.g., Qwen3_5ForCausalLM) loaded with flash_attention_2 (or sdpa)
    head            StepValueHead (or GatedABMILHead) mapping [T, H] -> step validity logits z_t
    encoded_list    Sequence of AgenticEncodedTrace records (from src.utils.agentic_v2)
    rows            Aligned trajectory metadata dicts (id, task_id, outcome_y, steps, ...)

Outputs
    FastLoRALinear                 LoRALinear subclass keeping fp32 master weights with bf16 compute (zero fp32 act copies)
    upgrade_lora_to_fast           In-place conversion of injected LoRALinear modules to FastLoRALinear
    compile_model_hotspots         Shared-shape torch.compile(dynamic=True) for RMSNorm, RMSNormGated, MLP & FastLoRALinear
    load_fast_backbone_and_lora    One-call optimized backbone loader (FA2 + Hopper Triton patch + FastLoRA + optional compile)
    pack_indices_by_token_budget   Length-sorted greedy varlen (sum_L <= budget) or padded (B*max_L <= budget) micro-batcher
    shard_indices_lpt              Longest-Processing-Time token-balanced sharding across DDP ranks (zero straggler waste)
    compute_adaptive_gc_fraction   Physics-calibrated per-pack gradient checkpointing fraction targeting safe <= 66 GB VRAM
    extract_step_and_prompt_varlen Zero-padding varlen packed forward (cu_seq_lens_q + position_ids + seq_idx)
    extract_step_and_prompt_padded Right-padded B>1 forward fallback (zero leakage for causal + GatedDeltaNet models)
    compute_mil_trace_loss         Unified Pillar 1A/1B loss (Bottom-k Mean/Soft-Min, Soft-Min, Mean, Per-Prefix BCE, Hybrid + z0)
    run_fast_train_step            Exact global-batch gradient-accumulated training step (single-GPU & multi-GPU DDP)
    score_split_batched            Fast length-sorted varlen/padded evaluation with optional multi-GPU LPT sharding
    init_fast_ddp / broadcast_trainable_params / sync_ddp_grads / cleanup_fast_ddp   Clean NCCL/Gloo DDP helpers
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from src.utils.agentic_mil_engine import (
    TokenAttentionPool,
    _get_hidden_size,
    clip_decoupled_grads,
    forward_mil_bag,
    pool_hidden_from_sequence,
    scatter_encoded_scores_to_full_trace,
)
from src.utils.agentic_v2 import AgenticEncodedTrace
from src.utils.gen_ab_lora import LoRALinear, inject_lora, set_active_adapter
from src.utils.mil_train_eval import patch_triton_hopper_workaround
from src.utils.step_value_lora import StepValueHead, get_backbone


VALID_FAST_OBJECTIVES = (
    "mean",
    "softmin",
    "sym_botk_softmin",
    "sym_botk_mean",
    "sym_botk_frac_mean",
    "prefix_value_bce",
    "abmil_gated",
)


# ==================== Fast BF16-Compute LoRA (FP32 Master Weights) ====================


def _fast_lora_functional(
    x: torch.Tensor,
    w_base: torch.Tensor,
    b_base: torch.Tensor | None,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    scaling: float,
    p_drop: float,
    training: bool,
) -> torch.Tensor:
    """Compute base(x) + B(A(dropout(x)) * scaling) in x.dtype without fp32 activation copies.

    Scaling is folded into the tiny [r, in_features] weight cast `w_a.to(x.dtype) * scaling` rather than
    multiplying the [B, L, out_features] activation; this saves an elementwise pass over activations AND
    avoids PyTorch 2.6 Inductor's quantization pattern-matcher bug on `F.linear(...) * float` in inference_mode.
    """
    out = F.linear(x, w_base, b_base)
    x_d = F.dropout(x, p=p_drop, training=training) if (p_drop > 0.0 and training) else x
    h = F.linear(x_d, w_a.to(x.dtype) * scaling)
    delta = F.linear(h, w_b.to(x.dtype))
    return out + delta


_COMPILED_LORA_FN_CACHE: dict[tuple[int, int, bool, bool], Callable[..., torch.Tensor]] = {}


def _get_compiled_lora_fn(in_features: int, out_features: int, has_bias: bool, has_dropout: bool) -> Callable[..., torch.Tensor]:
    key = (int(in_features), int(out_features), bool(has_bias), bool(has_dropout))
    fn = _COMPILED_LORA_FN_CACHE.get(key)
    if fn is None:
        # Build a distinct closure per (in, out, bias, dropout) bucket so Inductor compiles once per unique
        # weight geometry (only ~6 shapes for Qwen3.5-9B) with zero Dynamo cache thrashing.
        def _shape_specialized(
            x: torch.Tensor,
            w_base: torch.Tensor,
            b_base: torch.Tensor | None,
            w_a: torch.Tensor,
            w_b: torch.Tensor,
            scaling: float,
            p_drop: float,
            training: bool,
        ) -> torch.Tensor:
            return _fast_lora_functional(x, w_base, b_base, w_a, w_b, scaling, p_drop, training)

        fn = torch.compile(_shape_specialized, dynamic=True)
        _COMPILED_LORA_FN_CACHE[key] = fn
    return fn


class FastLoRALinear(LoRALinear):
    """Subclass of LoRALinear keeping exact float32 master weights while running matmuls in x.dtype (bf16).

    100% attribute- and checkpoint-compatible with `LoRALinear` (`set_active_adapter`, `get_adapter_state_dict`,
    `load_lora_adapter`, `save_c009_ckpt`, `load_c009_ckpt` all recognize it via `isinstance(m, LoRALinear)`).
    """

    def __init__(self, orig: LoRALinear, *, use_compiled_fn: bool = False) -> None:
        nn.Module.__init__(self)
        self.base_layer = orig.base_layer
        self.r = int(orig.r)
        self.alpha = float(orig.alpha)
        self.scaling = float(orig.scaling)
        self.dropout = orig.dropout
        self.dropout_p = float(orig.dropout.p) if isinstance(orig.dropout, nn.Dropout) else 0.0
        self.lora_A = orig.lora_A
        self.lora_B = orig.lora_B
        self.active_adapter = orig.active_adapter
        self.use_compiled_fn = bool(use_compiled_fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.active_adapter is None:
            return self.base_layer(x)
        a = self.lora_A[self.active_adapter]
        b = self.lora_B[self.active_adapter]
        w_base = self.base_layer.weight
        b_base = self.base_layer.bias
        if self.use_compiled_fn and x.is_cuda:
            fn = _get_compiled_lora_fn(
                self.base_layer.in_features,
                self.base_layer.out_features,
                b_base is not None,
                self.dropout_p > 0.0,
            )
            return fn(x, w_base, b_base, a.weight, b.weight, self.scaling, self.dropout_p, self.training)
        return _fast_lora_functional(x, w_base, b_base, a.weight, b.weight, self.scaling, self.dropout_p, self.training)


def upgrade_lora_to_fast(model: nn.Module, *, use_compiled_fn: bool = False) -> int:
    """Replace all `LoRALinear` modules in-place with `FastLoRALinear` sharing the exact same weights."""
    to_replace: list[tuple[nn.Module, str, LoRALinear]] = []
    for full_name, module in model.named_modules():
        if isinstance(module, LoRALinear) and not isinstance(module, FastLoRALinear):
            parent_name = ".".join(full_name.split(".")[:-1])
            leaf = full_name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            to_replace.append((parent, leaf, module))
    for parent, leaf, mod in to_replace:
        setattr(parent, leaf, FastLoRALinear(mod, use_compiled_fn=use_compiled_fn))
    return len(to_replace)


def compile_model_hotspots(
    model: nn.Module,
    *,
    compile_mlp_and_norms: bool = True,
    compile_non_mlp_lora: bool = True,
) -> dict[str, int]:
    """Compile pure-PyTorch elementwise & MLP hotspots with `dynamic=True` (never breaks custom Triton/FA2 kernels).

    - Compiles `RMSNorm`, `RMSNormGated`, and `MLP` submodules in-place via `.compile(dynamic=True)`
      (preserves exact `named_modules()` keys for checkpoint compatibility and cuts activation memory by ~15 GB).
    - Enables shared shape-bucketed compiled kernel on non-MLP `FastLoRALinear` layers (only ~6 compiled graphs
      instead of 152 per-instance graphs, keeping total compile warmup under ~35s).
    """
    torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
    backbone = get_backbone(model)
    n_norm_mlp = 0
    n_lora = 0

    target_types: list[type[nn.Module]] = []
    for cls_name in ("Qwen3_5RMSNorm", "Qwen3_5RMSNormGated", "Qwen3_5MLP"):
        try:
            import transformers.models.qwen3_5.modeling_qwen3_5 as q35_mod

            cls = getattr(q35_mod, cls_name, None)
            if cls is not None:
                target_types.append(cls)
        except Exception:
            pass

    for name, mod in backbone.named_modules():
        if compile_mlp_and_norms and (
            (target_types and isinstance(mod, tuple(target_types)))
            or type(mod).__name__.endswith(("RMSNorm", "RMSNormGated", "MLP"))
        ):
            # Inside compiled MLP, let Inductor trace FastLoRALinear inline without nested compile calls
            for sub in mod.modules():
                if isinstance(sub, FastLoRALinear):
                    sub.use_compiled_fn = False
            mod.compile(dynamic=True)
            n_norm_mlp += 1
        elif compile_non_mlp_lora and isinstance(mod, FastLoRALinear) and ".mlp." not in name:
            mod.use_compiled_fn = True
            n_lora += 1

    return {"compiled_norm_mlp": n_norm_mlp, "compiled_lora": n_lora}


def _supports_flash_attn_2() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import flash_attn  # noqa: F401

        major, _ = torch.cuda.get_device_capability(0)
        return major >= 8  # Ampere (A100) / Hopper (H100) / newer
    except Exception:
        return False


def load_fast_backbone_and_lora(
    model_path: str,
    *,
    lora_target_modules: Sequence[str],
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.05,
    adapter_name: str = "default",
    device: torch.device | None = None,
    prefer_flash_attn_2: bool = True,
    use_fast_lora: bool = True,
    compile_hotspots: bool = True,
    init_head_bias: float = 0.0,
) -> tuple[nn.Module, StepValueHead, dict[str, Any]]:
    """Load bf16 backbone without lm_head, attach FastLoRALinear + StepValueHead, and optionally compile hotspots."""
    patch_triton_hopper_workaround()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    attn_impl = "flash_attention_2" if (prefer_flash_attn_2 and _supports_flash_attn_2()) else "sdpa"
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if dev.type == "cuda":
        load_kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if hasattr(model, "lm_head"):
        model.lm_head = nn.Identity()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    inject_lora(
        model,
        target_modules=list(lora_target_modules),
        r=int(lora_r),
        alpha=float(lora_alpha),
        dropout=float(lora_dropout),
        adapter_names=[adapter_name],
    )
    set_active_adapter(model, adapter_name, trainable=True)
    if use_fast_lora:
        upgrade_lora_to_fast(model, use_compiled_fn=False)
    model.to(dev)

    hidden_size = _get_hidden_size(model)
    head = StepValueHead(hidden_size, init_bias=float(init_head_bias)).to(dev)

    comp_stats = {"compiled_norm_mlp": 0, "compiled_lora": 0}
    if compile_hotspots and dev.type == "cuda":
        comp_stats = compile_model_hotspots(model, compile_mlp_and_norms=True, compile_non_mlp_lora=use_fast_lora)

    info = {
        "attn_implementation": getattr(model.config, "_attn_implementation", attn_impl),
        "use_fast_lora": bool(use_fast_lora),
        "compile_hotspots": bool(compile_hotspots and dev.type == "cuda"),
        **comp_stats,
    }
    return model, head, info


# ==================== Length-Bucketed Packing, LPT Sharding & Adaptive GC ====================


def pack_indices_by_token_budget(
    lengths: Sequence[int],
    max_tokens: int,
    *,
    mode: str = "varlen",
    max_batch_size: int = 32,
) -> list[list[int]]:
    """Sort trace indices by token length and pack into bounded micro-batches.

    Args:
        lengths:        Per-item token lengths (length N).
        max_tokens:     Token budget per micro-batch.
                        - mode="varlen": sum(L_i for i in group) <= max_tokens (zero padding).
                        - mode="padded": len(group) * max(L_i for i in group) <= max_tokens.
        mode:           "varlen" or "padded".
        max_batch_size: Hard upper cap on items per micro-batch.

    Returns:
        List of index groups forming an exact partition of `range(len(lengths))`.
    """
    if mode not in ("varlen", "padded"):
        raise ValueError(f"Unknown packing mode={mode!r}; expected 'varlen' or 'padded'")
    if int(max_tokens) <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if int(max_batch_size) <= 0:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")

    order = sorted(range(len(lengths)), key=lambda i: (int(lengths[i]), i))
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_sum = 0
    for idx in order:
        seq_len = int(lengths[idx])
        cand_bs = len(cur) + 1
        cand_toks = (cur_sum + seq_len) if mode == "varlen" else (cand_bs * seq_len)
        if cur and (cand_bs > int(max_batch_size) or cand_toks > int(max_tokens)):
            groups.append(cur)
            cur = [idx]
            cur_sum = seq_len
        else:
            cur.append(idx)
            cur_sum += seq_len
    if cur:
        groups.append(cur)
    return groups


def shard_indices_lpt(
    lengths: Sequence[int],
    world_size: int,
    rank: int,
) -> list[int]:
    """Longest-Processing-Time (LPT) greedy token-balanced sharding across `world_size` DDP ranks.

    Assigns each index (longest first, deterministic tie-break by index) to the rank with the smallest
    accumulated token count. Guarantees an exact partition of `range(len(lengths))` across all ranks
    with near-perfect token balance (minimizing DDP all_reduce straggler idle time).
    """
    ws = int(world_size)
    rk = int(rank)
    if ws <= 0:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rk < ws):
        raise ValueError(f"rank={rk} out of range for world_size={ws}")
    if ws == 1:
        return list(range(len(lengths)))

    order = sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i))
    rank_loads = [0] * ws
    rank_bins: list[list[int]] = [[] for _ in range(ws)]
    for idx in order:
        # Choose rank with minimum load (ties broken by lowest rank id)
        target = min(range(ws), key=lambda r: (rank_loads[r], len(rank_bins[r]), r))
        rank_bins[target].append(idx)
        rank_loads[target] += int(lengths[idx])
    return rank_bins[rk]


def compute_adaptive_gc_fraction(
    n_tokens: int,
    n_layers: int,
    *,
    total_vram_gb: float = 80.0,
    base_overhead_gb: float = 34.0,
    gb_per_layer_per_ktok: float = 0.255,
) -> float:
    """Physics-calibrated minimum gradient-checkpointing fraction keeping peak VRAM <= ~66 GB on 80 GB GPUs.

    Calibrated empirically on Qwen3.5-9B bf16 + compiled FastLoRALinear (dropout=0.05) across 1k..16k tokens:
      - <= 5,500 toks -> 0% GC (zero recompute!)
      -  8,000 toks   -> ~31% GC (peak ~58 GB)
      - 12,000 toks   -> ~53% GC (peak ~59 GB)
      - 16,384 toks   -> ~69% GC (peak ~59.5 GB)
    Scales automatically to smaller/larger GPUs via `total_vram_gb`.
    """
    if int(n_layers) <= 0:
        return 1.0
    # Above 16,384 tokens on <=85 GB GPUs, single-layer backward workspace approaches ~40+ GB,
    # so force 100% layer gradient checkpointing to guarantee zero OOM at 24k context.
    if int(n_tokens) > 16384 and float(total_vram_gb) <= 85.0:
        return 1.0
    act_budget_gb = max(0.0, float(total_vram_gb) - float(base_overhead_gb))
    if act_budget_gb <= 1.0:
        return 1.0
    toks_k = max(0.5, float(n_tokens) / 1000.0)
    max_unckpt = int(math.floor(act_budget_gb / (float(gb_per_layer_per_ktok) * toks_k)))
    n_ckpt = max(0, min(int(n_layers), int(n_layers) - max_unckpt))
    return float(n_ckpt) / float(n_layers)


def apply_layer_grad_ckpt(layers: Sequence[nn.Module] | None, gc_fraction: float) -> int:
    """Spread `round(gc_fraction * len(layers))` checkpointed layers evenly across the backbone."""
    if not layers:
        return 0
    n = len(layers)
    n_on = max(0, min(n, int(round(n * float(gc_fraction)))))
    for i, lyr in enumerate(layers):
        if n_on <= 0:
            lyr.gradient_checkpointing = False
        elif n_on >= n:
            lyr.gradient_checkpointing = True
        else:
            lyr.gradient_checkpointing = ((i * n_on) // n != ((i - 1) * n_on) // n) if i > 0 else True
    return n_on


# ==================== Vectorized Pooling & Zero-Padding Varlen / Padded Forward ====================


def pool_last_token_and_prompt(
    h_seq: torch.Tensor,
    encoded: AgenticEncodedTrace,
) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    """Extract ([T, H] step_hidden, [1, H] prompt_hidden, step_valid) via a single index_select.

    Mathematically identical to `pool_hidden_from_sequence(h_seq, encoded, 'last_token')` + prompt slice.
    """
    seq_len = int(h_seq.shape[0])
    prompt_pos = min(max(0, int(encoded.prompt_len) - 1), seq_len - 1)
    indices: list[int] = []
    step_valid: list[bool] = []
    last_valid_pos = prompt_pos
    for s, e in encoded.step_spans:
        s_c = min(max(0, int(s)), seq_len)
        e_c = min(max(0, int(e)), seq_len)
        if e_c <= s_c:
            indices.append(last_valid_pos)
            step_valid.append(False)
        else:
            pos = e_c - 1
            indices.append(pos)
            step_valid.append(True)
            last_valid_pos = pos
    idx_t = torch.tensor(indices, dtype=torch.long, device=h_seq.device)
    step_h = h_seq.index_select(0, idx_t)
    prompt_h = h_seq[prompt_pos : prompt_pos + 1]
    return step_h, prompt_h, step_valid


def _pool_sequence_generic(
    h_seq: torch.Tensor,
    encoded: AgenticEncodedTrace,
    pooling_mode: str = "last_token",
    token_pooler: TokenAttentionPool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    if pooling_mode == "last_token" and token_pooler is None:
        return pool_last_token_and_prompt(h_seq, encoded)
    step_h, step_valid = pool_hidden_from_sequence(h_seq, encoded, pooling_mode, token_pooler=token_pooler)
    p_pos = min(max(0, int(encoded.prompt_len) - 1), int(h_seq.shape[0]) - 1)
    prompt_h = h_seq[p_pos : p_pos + 1]
    return step_h, prompt_h, step_valid


def build_varlen_pack_tensors(
    encoded_batch: Sequence[AgenticEncodedTrace],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], int]:
    """Pack multiple variable-length sequences into [1, total_L] with cu_seqlens, position_ids, and seq_idx."""
    flat_ids: list[int] = []
    flat_pos: list[int] = []
    flat_seq_idx: list[int] = []
    cu: list[int] = [0]
    max_len = 0
    for s_i, enc in enumerate(encoded_batch):
        seq_len = len(enc.input_ids)
        max_len = max(max_len, seq_len)
        flat_ids.extend(enc.input_ids)
        flat_pos.extend(range(seq_len))
        flat_seq_idx.extend([s_i] * seq_len)
        cu.append(cu[-1] + seq_len)

    ids = torch.tensor([flat_ids], dtype=torch.long, device=device)
    position_ids = torch.tensor([flat_pos], dtype=torch.long, device=device)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    seq_idx = torch.tensor([flat_seq_idx], dtype=torch.int32, device=device)
    return ids, position_ids, cu_seqlens, seq_idx, cu, max_len


def _model_supports_varlen_pack(model: nn.Module) -> bool:
    attn_impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
    return attn_impl == "flash_attention_2"


def extract_step_and_prompt_padded(
    model: nn.Module,
    encoded_batch: Sequence[AgenticEncodedTrace],
    device: torch.device,
    *,
    pad_token_id: int = 0,
    pooling_mode: str = "last_token",
    token_pooler: TokenAttentionPool | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, list[bool]]]:
    """Run causal backbone on a right-padded batch (zero leakage for causal attention + GatedDeltaNet)."""
    if not encoded_batch:
        return []
    backbone = get_backbone(model)
    if len(encoded_batch) == 1:
        enc = encoded_batch[0]
        ids = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
        attn = torch.ones_like(ids)
        out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
        h_seq = out.last_hidden_state[0] if hasattr(out, "last_hidden_state") else out[0][0]
        return [_pool_sequence_generic(h_seq, enc, pooling_mode, token_pooler)]

    bs = len(encoded_batch)
    max_len = max(len(e.input_ids) for e in encoded_batch)
    ids = torch.full((bs, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for i, enc in enumerate(encoded_batch):
        seq_len = len(enc.input_ids)
        ids[i, :seq_len] = torch.tensor(enc.input_ids, dtype=torch.long, device=device)
        attn[i, :seq_len] = 1

    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return [
        _pool_sequence_generic(hidden[i, : len(enc.input_ids)], enc, pooling_mode, token_pooler)
        for i, enc in enumerate(encoded_batch)
    ]


def extract_step_and_prompt_varlen(
    model: nn.Module,
    encoded_batch: Sequence[AgenticEncodedTrace],
    device: torch.device,
    *,
    pad_token_id: int = 0,
    pooling_mode: str = "last_token",
    token_pooler: TokenAttentionPool | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, list[bool]]]:
    """Run zero-padding varlen packed forward using cu_seq_lens_q + position_ids + seq_idx.

    Automatically falls back to single-trace forward when `len(encoded_batch) == 1`, or right-padded
    forward when the model does not use `flash_attention_2` (e.g., CPU tests or SDPA fallback).
    """
    if not encoded_batch:
        return []
    if len(encoded_batch) == 1 or not _model_supports_varlen_pack(model):
        return extract_step_and_prompt_padded(
            model,
            encoded_batch,
            device,
            pad_token_id=pad_token_id,
            pooling_mode=pooling_mode,
            token_pooler=token_pooler,
        )

    ids, position_ids, cu_seqlens, seq_idx, cu, max_len = build_varlen_pack_tensors(encoded_batch, device)
    backbone = get_backbone(model)
    out = backbone(
        input_ids=ids,
        attention_mask=None,
        position_ids=position_ids,
        use_cache=False,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=max_len,
        max_length_k=max_len,
        seq_idx=seq_idx,
    )
    hidden = out.last_hidden_state[0] if hasattr(out, "last_hidden_state") else out[0][0]
    return [
        _pool_sequence_generic(hidden[cu[i] : cu[i + 1]], enc, pooling_mode, token_pooler)
        for i, enc in enumerate(encoded_batch)
    ]


# ==================== Pillar 1A & 1B Unified MIL Loss (Zero Premature GPU Syncs) ====================


@dataclass(frozen=True)
class MILObjectiveConfig:
    """Composable configuration covering Pillar 1A & Pillar 1B objectives (Bottom-k, Soft-Min, Prefix Value BCE, Hybrid)."""

    objective: str = "sym_botk_mean"
    kappa: float = 1.0
    topk: int = 3
    topk_frac: float = 0.0
    bag_bce_weight: float = 1.0
    prefix_bce_weight: float = 0.0
    z0_bce_weight: float = 0.0
    logit_l2_weight: float = 0.0001
    pass_var_weight: float = 0.02
    pooling_mode: str = "last_token"


def _step_reg_loss_nosync(
    step_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    has_valid: bool,
    is_pass: bool,
    logit_l2_weight: float = 0.0,
    pass_var_weight: float = 0.0,
) -> torch.Tensor:
    """Identical math to `_step_reg_loss` without per-trace `.item()` CUDA-CPU synchronization."""
    reg = step_logits.new_zeros(())
    if float(logit_l2_weight) <= 0.0 and (not is_pass or float(pass_var_weight) <= 0.0):
        return reg
    valid_z = step_logits[valid_mask] if has_valid else step_logits
    if valid_z.numel() == 0:
        return reg
    if float(logit_l2_weight) > 0.0:
        reg = reg + float(logit_l2_weight) * (valid_z.float() ** 2).mean()
    if is_pass and float(pass_var_weight) > 0.0 and valid_z.numel() >= 2:
        reg = reg + float(pass_var_weight) * valid_z.float().var(unbiased=False)
    return reg


def compute_mil_trace_loss(
    head: nn.Module,
    step_hidden: torch.Tensor,
    prompt_hidden: torch.Tensor | None,
    valid_bools: Sequence[bool],
    y_val: float,
    obj_cfg: MILObjectiveConfig,
) -> dict[str, torch.Tensor]:
    """Compute Pillar 1A/1B per-trace loss without triggering intermediate GPU-CPU syncs.

    Supports:
      - Pure bag MIL: `sym_botk_mean`, `sym_botk_softmin`, `sym_botk_frac_mean`, `softmin`, `mean`, `abmil_gated`
      - Per-Prefix Value BCE (`objective='prefix_value_bce'`): mean BCE(z_t, y) over all valid steps
        (plus optional `z0_bce_weight * BCE(z_0, y)` on prompt anchor `prompt_hidden`)
      - Hybrid (`bag_bce_weight * L_bag + prefix_bce_weight * L_prefix + z0_bce_weight * L_z0`)
      - Step calibration regularizers (`logit_l2_weight`, `pass_var_weight`)
    """
    if obj_cfg.objective not in VALID_FAST_OBJECTIVES:
        raise ValueError(f"Unknown objective={obj_cfg.objective!r}; expected one of {VALID_FAST_OBJECTIVES}")

    device = step_hidden.device
    has_valid = any(valid_bools)
    valid_mask = torch.tensor(valid_bools, dtype=torch.bool, device=device)
    y_t = torch.tensor(float(y_val), dtype=torch.float32, device=device)

    if obj_cfg.objective == "prefix_value_bce":
        step_logits = head(step_hidden)
        valid_z = step_logits[valid_mask] if has_valid else step_logits
        bag_logit = valid_z.float().mean() if valid_z.numel() > 0 else step_logits.new_zeros(())
        prefix_bce = (
            F.binary_cross_entropy_with_logits(valid_z.float(), torch.full_like(valid_z.float(), float(y_val))).mean()
            if valid_z.numel() > 0
            else step_logits.new_zeros(())
        )
        bag_bce = F.binary_cross_entropy_with_logits(bag_logit, y_t)
        total = prefix_bce
    else:
        bag_out = forward_mil_bag(
            head,
            step_hidden,
            objective=obj_cfg.objective,
            kappa=obj_cfg.kappa,
            topk=obj_cfg.topk,
            topk_frac=obj_cfg.topk_frac,
            valid_mask=valid_mask,
        )
        step_logits = bag_out["step_logits"]
        bag_logit = bag_out["bag_logit"]
        bag_bce = F.binary_cross_entropy_with_logits(bag_logit, y_t)
        total = float(obj_cfg.bag_bce_weight) * bag_bce

        prefix_bce = step_logits.new_zeros(())
        if float(obj_cfg.prefix_bce_weight) > 0.0:
            valid_z = step_logits[valid_mask] if has_valid else step_logits
            if valid_z.numel() > 0:
                prefix_bce = F.binary_cross_entropy_with_logits(
                    valid_z.float(), torch.full_like(valid_z.float(), float(y_val))
                ).mean()
                total = total + float(obj_cfg.prefix_bce_weight) * prefix_bce

    z0_bce = step_logits.new_zeros(())
    if float(obj_cfg.z0_bce_weight) > 0.0 and prompt_hidden is not None:
        z0 = head(prompt_hidden).float().squeeze()
        z0_bce = F.binary_cross_entropy_with_logits(z0, y_t)
        total = total + float(obj_cfg.z0_bce_weight) * z0_bce

    reg = _step_reg_loss_nosync(
        step_logits,
        valid_mask,
        has_valid=has_valid,
        is_pass=(float(y_val) > 0.5),
        logit_l2_weight=obj_cfg.logit_l2_weight,
        pass_var_weight=obj_cfg.pass_var_weight,
    )
    total = total + reg

    return {
        "loss": total,
        "bag_bce": bag_bce.detach(),
        "prefix_bce": prefix_bce.detach(),
        "z0_bce": z0_bce.detach(),
        "reg": reg.detach(),
        "bag_logit": bag_logit.detach(),
        "step_logits": step_logits.detach(),
    }


# ==================== Clean Multi-GPU DDP Helpers (NCCL + Gloo) ====================


def init_fast_ddp(backend: str = "gloo") -> tuple[int, int, int, torch.device, str]:
    """Initialize torch.distributed for single-node multi-GPU torchrun (defaults to 'gloo' over lo to avoid NCCL P2P hangs)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    used_backend = str(backend)
    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
            used_backend = "gloo"
        if used_backend == "gloo":
            os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        if not dist.is_initialized():
            dist.init_process_group(backend=used_backend)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device, used_backend


def cleanup_fast_ddp(world_size: int) -> None:
    if int(world_size) > 1 and dist.is_initialized():
        dist.destroy_process_group()


def broadcast_trainable_params(
    params: Sequence[nn.Parameter],
    world_size: int,
    backend: str = "gloo",
) -> None:
    """Broadcast all trainable parameters (LoRA + head) from rank 0 in a single packed buffer."""
    if int(world_size) <= 1 or not params:
        return
    use_gpu = (backend == "nccl") and params[0].is_cuda
    if use_gpu:
        dev = params[0].device
        flat = torch.cat([p.detach().float().reshape(-1) for p in params], dim=0).to(dev)
        dist.broadcast(flat, src=0)
    else:
        flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in params], dim=0)
        dist.broadcast(flat, src=0)
    offset = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype))
        offset += n


def sync_ddp_grads(
    params: Sequence[nn.Parameter],
    world_size: int,
    backend: str = "gloo",
    *,
    average: bool = False,
) -> None:
    """Synchronize gradients across ranks in one flat packed all_reduce (SUM by default for exact 1/global_bs scaling)."""
    if int(world_size) <= 1 or not params:
        return
    use_gpu = (backend == "nccl") and params[0].is_cuda
    if use_gpu:
        dev = params[0].device
        chunks = [
            (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), dtype=torch.float32, device=dev))
            for p in params
        ]
        flat = torch.cat(chunks, dim=0)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    else:
        chunks = [
            (p.grad.detach().float().cpu().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), dtype=torch.float32))
            for p in params
        ]
        flat = torch.cat(chunks, dim=0)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)

    if average:
        flat.div_(float(world_size))

    offset = 0
    for p in params:
        n = p.numel()
        g_slice = flat[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype)
        if p.grad is None:
            p.grad = g_slice.clone()
        else:
            p.grad.copy_(g_slice)
        offset += n


# ==================== Optimized Single- & Multi-GPU Training Step ====================


def run_fast_train_step(
    model: nn.Module,
    head: nn.Module,
    batch_rows: Sequence[dict[str, Any]],
    batch_encoded: Sequence[AgenticEncodedTrace],
    optimizer: torch.optim.Optimizer,
    lora_params: Sequence[nn.Parameter],
    head_params: Sequence[nn.Parameter],
    device: torch.device,
    *,
    obj_cfg: MILObjectiveConfig,
    max_grad_norm: float = 5.0,
    pack_token_budget: int = 10240,
    pack_mode: str = "varlen",
    pad_token_id: int = 0,
    adaptive_gc: bool = True,
    fixed_gc_fraction: float = 1.0,
    gb_per_layer_per_ktok: float = 0.255,
    token_pooler: TokenAttentionPool | None = None,
    rank: int = 0,
    world_size: int = 1,
    ddp_backend: str = "gloo",
) -> dict[str, float]:
    """Execute one exact global-batch optimizer step with varlen packing, physics-calibrated GC, and optional DDP.

    Mathematical equivalence guarantee:
      - Every trace in `batch_rows` receives exact weight `1 / len(batch_rows)` regardless of `world_size` or packing.
      - Across `world_size > 1` ranks, traces are LPT-sharded by token length, accumulated with weight `1 / global_bs`,
        and summed via `sync_ddp_grads(..., average=False)` so the resulting gradient is identical to 1-GPU global_bs.
    """
    global_bs = len(batch_rows)
    if global_bs == 0:
        raise ValueError("Empty training batch")

    optimizer.zero_grad(set_to_none=True)
    backbone = get_backbone(model)
    layers = getattr(backbone, "layers", None)
    n_layers = len(layers) if layers is not None else 0
    total_vram_gb = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 80.0
    )

    all_lens = [len(e.input_ids) for e in batch_encoded]
    local_indices = shard_indices_lpt(all_lens, world_size, rank)
    local_lens = [all_lens[i] for i in local_indices]
    effective_mode = pack_mode if (pack_mode == "varlen" and _model_supports_varlen_pack(model)) else "padded"
    local_packs = pack_indices_by_token_budget(local_lens, pack_token_budget, mode=effective_mode)

    inv_global = 1.0 / float(global_bs)
    bce_sum = torch.zeros((), dtype=torch.float32, device=device)
    prefix_sum = torch.zeros((), dtype=torch.float32, device=device)
    correct_sum = torch.zeros((), dtype=torch.float32, device=device)

    for pack_local_pos in local_packs:
        pack_global_idx = [local_indices[p] for p in pack_local_pos]
        g_encs = [batch_encoded[i] for i in pack_global_idx]
        g_rows = [batch_rows[i] for i in pack_global_idx]
        pack_toks = (
            sum(len(e.input_ids) for e in g_encs)
            if effective_mode == "varlen"
            else (len(g_encs) * max(len(e.input_ids) for e in g_encs))
        )

        if layers is not None:
            gc_f = (
                compute_adaptive_gc_fraction(
                    pack_toks,
                    n_layers,
                    total_vram_gb=total_vram_gb,
                    gb_per_layer_per_ktok=gb_per_layer_per_ktok,
                )
                if adaptive_gc
                else float(fixed_gc_fraction)
            )
            apply_layer_grad_ckpt(layers, gc_f)

        if effective_mode == "varlen":
            outs = extract_step_and_prompt_varlen(
                model,
                g_encs,
                device,
                pad_token_id=pad_token_id,
                pooling_mode=obj_cfg.pooling_mode,
                token_pooler=token_pooler,
            )
        else:
            outs = extract_step_and_prompt_padded(
                model,
                g_encs,
                device,
                pad_token_id=pad_token_id,
                pooling_mode=obj_cfg.pooling_mode,
                token_pooler=token_pooler,
            )

        loss_pack = torch.zeros((), dtype=torch.float32, device=device)
        for (sh, ph, sv), enc_i, r_i in zip(outs, g_encs, g_rows):
            y_val = float(int(r_i["outcome_y"]))
            valid_bools = [bool(v and sc) for v, sc in zip(sv, enc_i.scoreable_mask)]
            res_i = compute_mil_trace_loss(head, sh, ph, valid_bools, y_val, obj_cfg)
            loss_pack = loss_pack + res_i["loss"] * inv_global
            bce_sum = bce_sum + res_i["bag_bce"]
            prefix_sum = prefix_sum + res_i["prefix_bce"]
            is_pos = y_val > 0.5
            correct_sum = correct_sum + ((res_i["bag_logit"] > 0.0) if is_pos else (res_i["bag_logit"] <= 0.0)).float()

        loss_pack.backward()

    all_trainable = list(lora_params) + list(head_params)
    if int(world_size) > 1:
        sync_ddp_grads(all_trainable, world_size, backend=ddp_backend, average=False)
        metrics_vec = torch.stack([bce_sum, prefix_sum, correct_sum])
        if ddp_backend != "nccl":
            metrics_vec = metrics_vec.cpu()
        dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM)
        bce_val = float(metrics_vec[0].item()) * inv_global
        prefix_val = float(metrics_vec[1].item()) * inv_global
        acc_val = float(metrics_vec[2].item()) * inv_global
    else:
        # Single end-of-step GPU->CPU sync instead of 16+ per-trace .item() syncs
        metrics_cpu = torch.stack([bce_sum, prefix_sum, correct_sum]).cpu().tolist()
        bce_val = float(metrics_cpu[0]) * inv_global
        prefix_val = float(metrics_cpu[1]) * inv_global
        acc_val = float(metrics_cpu[2]) * inv_global

    gn_lora, gn_head = clip_decoupled_grads(lora_params, head_params, max_grad_norm)
    optimizer.step()

    return {
        "bce": bce_val,
        "prefix_bce": prefix_val,
        "acc05": acc_val,
        "gn_lora": gn_lora,
        "gn_head": gn_head,
        "n_local_packs": float(len(local_packs)),
    }


# ==================== Fast Batched / DDP Evaluation ====================


@torch.inference_mode()
def score_split_batched(
    model: nn.Module,
    head: nn.Module,
    rows: Sequence[dict[str, Any]],
    encoded_list: Sequence[AgenticEncodedTrace],
    device: torch.device,
    *,
    objective: str = "sym_botk_mean",
    kappa: float = 1.0,
    topk: int = 3,
    topk_frac: float = 0.0,
    pooling_mode: str = "last_token",
    token_pooler: TokenAttentionPool | None = None,
    eval_token_budget: int = 32768,
    pack_mode: str = "varlen",
    pad_token_id: int = 0,
    rank: int = 0,
    world_size: int = 1,
    desc: str = "Scoring",
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Fast length-sorted batched evaluation with optional multi-GPU LPT sharding and exact order restoration.

    Output schema matches `train_p1.py`'s `score_split_with_z0` 1-to-1:
        id, task_id, source, outcome_y, bag_logit, z0, step_logits, scoreable_mask, truncated, n_tokens [, gt_orig].
    """
    if len(rows) != len(encoded_list):
        raise ValueError(f"rows ({len(rows)}) and encoded_list ({len(encoded_list)}) length mismatch")
    if not rows:
        return []

    model.eval()
    head.eval()
    if token_pooler is not None:
        token_pooler.eval()

    all_lens = [len(e.input_ids) for e in encoded_list]
    local_indices = shard_indices_lpt(all_lens, world_size, rank)
    local_lens = [all_lens[i] for i in local_indices]
    effective_mode = pack_mode if (pack_mode == "varlen" and _model_supports_varlen_pack(model)) else "padded"
    local_packs = pack_indices_by_token_budget(local_lens, eval_token_budget, mode=effective_mode)

    local_scored: list[tuple[int, dict[str, Any]]] = []
    iterator = tqdm(local_packs, desc=desc, leave=False) if (show_progress and int(rank) == 0) else local_packs

    for pack_local_pos in iterator:
        pack_global_idx = [local_indices[p] for p in pack_local_pos]
        g_encs = [encoded_list[i] for i in pack_global_idx]
        if effective_mode == "varlen":
            outs = extract_step_and_prompt_varlen(
                model,
                g_encs,
                device,
                pad_token_id=pad_token_id,
                pooling_mode=pooling_mode,
                token_pooler=token_pooler,
            )
        else:
            outs = extract_step_and_prompt_padded(
                model,
                g_encs,
                device,
                pad_token_id=pad_token_id,
                pooling_mode=pooling_mode,
                token_pooler=token_pooler,
            )

        for gi, (step_h, prompt_h, step_valid), enc in zip(pack_global_idx, outs, g_encs):
            r = rows[gi]
            valid_t = torch.tensor(
                [bool(v and sc) for v, sc in zip(step_valid, enc.scoreable_mask)],
                dtype=torch.bool,
                device=device,
            )
            if objective == "prefix_value_bce":
                z_t = head(step_h)
                z_v = z_t[valid_t] if bool(valid_t.any().item()) else z_t
                bag_t = z_v.float().mean() if z_v.numel() > 0 else z_t.new_zeros(())
                z_enc = z_t.detach().float().cpu().tolist()
                bag_logit = float(bag_t.detach().float().item())
            else:
                out = forward_mil_bag(
                    head,
                    step_h,
                    objective=objective,
                    kappa=kappa,
                    topk=topk,
                    topk_frac=topk_frac,
                    valid_mask=valid_t,
                )
                z_enc = out["step_logits"].detach().float().cpu().tolist()
                bag_logit = float(out["bag_logit"].detach().float().item())
            z0 = float(head(prompt_h).detach().float().squeeze().item())

            n_steps = len(r["steps"])
            z_full = scatter_encoded_scores_to_full_trace(z_enc, enc.orig_step_indices, n_steps, fill_value=0.0)
            kept_orig = set(enc.orig_step_indices)
            eff_mask = [
                bool((i in kept_orig) and (str(st.get("agent") or "").strip().lower() not in ("user", "human")))
                for i, st in enumerate(r["steps"])
            ]
            rec: dict[str, Any] = {
                "id": str(r["id"]),
                "task_id": str(r.get("task_id") or r["id"]),
                "source": str(r.get("source") or r.get("split") or "unknown"),
                "outcome_y": int(r.get("outcome_y", 0)),
                "bag_logit": bag_logit,
                "z0": z0,
                "step_logits": z_full,
                "scoreable_mask": eff_mask,
                "truncated": bool(enc.truncated),
                "n_tokens": len(enc.input_ids),
            }
            if "gt_orig" in r:
                rec["gt_orig"] = int(r["gt_orig"])
            local_scored.append((gi, rec))

    if int(world_size) > 1 and dist.is_initialized():
        gathered: list[list[tuple[int, dict[str, Any]]]] = [None] * int(world_size)  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_scored)
        merged: list[tuple[int, dict[str, Any]]] = []
        for part in gathered:
            merged.extend(part)
    else:
        merged = local_scored

    merged.sort(key=lambda pair: pair[0])
    return [rec for _, rec in merged]
