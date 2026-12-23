"""Single-pass Qwen3.5-9B representation and streaming SDPA attention extractor for SOAP.

Faithfully matches `../soap/soap/data.py` and `../soap/soap/extract.py`:
  - Per-step chat-template input with `enable_thinking=False` and `max_tokens=8192`
  - Mean-pooled step hidden states (fp32 mean -> fp16) across `embed`, all 8 full-attention
    blocks (`act/3, 7, 11, 15, 19, 23, 27, 31`), and `act/31_normed`
  - Streaming SDPA head-averaged attention mass over all 8 full-attention blocks (eval only)

Inputs
    --config        resolved config YAML (`config.resolved.yaml`)
    --out           output artifact root (`assets/.../soap` or `.../smoke`)
    --stage         'eval', 'train', or 'all'
    --smoke         extract small subset (4 traces per eval split, 12 failed train traces)

Outputs
    <out>/eval_cache/<level>/<split>/{reps,attn}/<idx:04d>.safetensors
    <out>/train_cache/shard_<s:03d>.safetensors
    <out>/.extract_<stage>.done
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import save_file
from torch import Tensor, nn
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from src.utils.magentic_align import transform_split_m1_v04
from src.utils.mil_train_eval import patch_triton_hopper_workaround

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
THINK_CLOSE_BLOCK = "\n" + THINK_CLOSE + "\n\n"
_SEP = "\n\n"
_SENTINEL = "\ue000"

EVAL_SPLITS = ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab")
EVAL_LEVELS = (
    ("L0_raw", "L0_raw", False),
    ("L4_keep_te", "L4_m1_v04", False),
)


class _StopForward(Exception):
    """Stop forward pass right after the deepest hooked module (skipping lm_head)."""


# ── StepInputBuilder (exact parity with ../soap/soap/data.py) ───────────────
def serialize_turn(steps: list[dict[str, Any]], idx: int, *, use_canonical_agent: bool = False) -> str:
    turn = steps[idx]
    if use_canonical_agent:
        role = str(turn.get("canonical_agent") or turn.get("agent") or f"turn_{idx}")
    else:
        role = str(turn.get("agent") or f"turn_{idx}")
    content = str(turn.get("content") or "").strip()
    return f"[{role}] - Step {idx}: {content}"


def _ensure_empty_think(head_text: str) -> str:
    if THINK_OPEN in head_text and THINK_CLOSE not in head_text:
        return head_text + THINK_CLOSE_BLOCK
    return head_text


def build_chat_scaffold(tokenizer, template_kwargs: dict[str, Any] | None = None) -> tuple[str, str]:
    tk = template_kwargs or {}
    tmpl = tokenizer.apply_chat_template(
        [{"role": "user", "content": _SENTINEL}],
        tokenize=False,
        add_generation_prompt=True,
        **tk,
    )
    tmpl = _ensure_empty_think(tmpl)
    parts = tmpl.split(_SENTINEL)
    if len(parts) != 2:
        raise RuntimeError(
            f"Sentinel did not round-trip through chat template (got {len(parts)} parts) "
            f"for {getattr(tokenizer, 'name_or_path', '<tokenizer>')!r}"
        )
    return parts[0], parts[1]


def _encode_plain(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


class StepInputBuilder:
    """Pre-tokenizes scaffold and turns once per trajectory for fast exact assembly."""

    def __init__(
        self,
        steps: list[dict[str, Any]],
        tokenizer,
        *,
        open_ids: list[int] | None = None,
        close_ids: list[int] | None = None,
        sep_ids: list[int] | None = None,
        template_kwargs: dict[str, Any] | None = None,
        use_canonical_agent: bool = False,
    ):
        if open_ids is None or close_ids is None or sep_ids is None:
            opening_text, closing_text = build_chat_scaffold(tokenizer, template_kwargs)
            open_ids = _encode_plain(tokenizer, opening_text)
            close_ids = _encode_plain(tokenizer, closing_text)
            sep_ids = _encode_plain(tokenizer, _SEP)
        self.open_ids = open_ids
        self.close_ids = close_ids
        self.sep_ids = sep_ids
        self.turn_ids = [
            _encode_plain(tokenizer, serialize_turn(steps, i, use_canonical_agent=use_canonical_agent))
            for i in range(len(steps))
        ]

    def _assemble(self, indices: list[int]) -> tuple[list[int], dict[int, list[int]]]:
        head = list(self.open_ids)
        spans: dict[int, list[int]] = {}
        for k, i in enumerate(indices):
            if k > 0:
                head += self.sep_ids
            chunk = self.turn_ids[i]
            spans[i] = list(range(len(head), len(head) + len(chunk)))
            head += chunk
        head += self.close_ids
        return head, spans

    def build(self, step_idx: int, max_tokens: int | None = 8192) -> dict[str, Any]:
        content_ids = self.turn_ids[step_idx]
        ctx_indices = list(range(step_idx))
        head_ids, step_tokens = self._assemble(ctx_indices)

        if max_tokens is not None:
            while len(head_ids) + len(content_ids) > max_tokens and ctx_indices:
                ctx_indices = ctx_indices[1:]
                head_ids, step_tokens = self._assemble(ctx_indices)
            if len(head_ids) + len(content_ids) > max_tokens:
                ids = (head_ids + content_ids)[-max_tokens:]
                ctx_len = max(0, len(ids) - len(content_ids))
                return {
                    "input_ids": torch.tensor(ids, dtype=torch.long).unsqueeze(0),
                    "ctx_len": ctx_len,
                    "step_tokens": {step_idx: list(range(ctx_len, len(ids)))},
                    "hard_truncated": True,
                }

        ctx_len = len(head_ids)
        ids = head_ids + content_ids
        step_tokens[step_idx] = list(range(ctx_len, len(ids)))
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long).unsqueeze(0),
            "ctx_len": ctx_len,
            "step_tokens": step_tokens,
            "hard_truncated": False,
        }


# ── Model helpers & streaming SDPA attention (exact parity with ../soap) ────
def find_decoder(model) -> nn.Module:
    inner = getattr(model, "model", None)
    for m in (
        inner,
        getattr(inner, "language_model", None),
        getattr(inner, "text_model", None),
        getattr(model, "language_model", None),
    ):
        if m is not None and hasattr(m, "layers"):
            return m
    raise RuntimeError("Could not locate decoder block list on model.")


def get_qwen35_attn_blocks(cfg) -> list[int]:
    tc = getattr(cfg, "text_config", cfg)
    layer_types = getattr(tc, "layer_types", None)
    if layer_types is None:
        return list(range(tc.num_hidden_layers))
    return [i for i, t in enumerate(layer_types) if t == "full_attention"]


def get_num_layers(cfg) -> int:
    if hasattr(cfg, "num_hidden_layers"):
        return int(cfg.num_hidden_layers)
    tc = getattr(cfg, "text_config", None)
    if tc is not None and hasattr(tc, "num_hidden_layers"):
        return int(tc.num_hidden_layers)
    raise AttributeError("Config has no num_hidden_layers.")


def force_sdpa(model) -> None:
    cfgs = {id(model.config): model.config}
    tc = getattr(model.config, "text_config", None)
    if tc is not None:
        cfgs[id(tc)] = tc
    for cfg in cfgs.values():
        cfg._attn_implementation = "sdpa"


def pool_mean(h: Tensor, ctx_len: int) -> Tensor:
    assert h.shape[0] > ctx_len
    return h[ctx_len:].float().mean(dim=0).half().cpu()


def build_key_mask(
    ctx_step_ids: list[int],
    step_tokens: dict[int, list[int]],
    seq_len: int,
    device: torch.device,
) -> Tensor:
    mask = torch.zeros(len(ctx_step_ids), seq_len, device=device, dtype=torch.float32)
    for j, step_id in enumerate(ctx_step_ids):
        idx = torch.tensor(step_tokens[step_id], device=device, dtype=torch.long)
        mask[j].index_fill_(0, idx, 1.0)
    return mask


def _repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    if n_rep == 1:
        return x
    b, n_kv, s, d = x.shape
    return x[:, :, None].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)


class _StreamState:
    armed: bool = False
    target_layers: set[int] = set()
    query_idx: Tensor | None = None
    key_mask: Tensor | None = None
    out_mean_head: dict[int, Tensor] = {}


_STREAM = _StreamState()


@torch.no_grad()
def _reduce_attention(module, query: Tensor, key: Tensor, scaling, q_chunk: int = 512) -> None:
    n_q, n_kv = query.shape[1], key.shape[1]
    if n_q != n_kv:
        key = _repeat_kv(key, n_q // n_kv)
    dev = query.device
    qi = _STREAM.query_idx.to(dev, non_blocking=True)
    km = _STREAM.key_mask.to(dev, non_blocking=True)
    k_full = key[0]
    k_t = k_full.transpose(-1, -2)
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    key_pos = torch.arange(k_full.shape[1], device=dev)
    n_queries = qi.shape[0]
    a_sum = torch.zeros(n_q, k_full.shape[1], device=dev, dtype=torch.float32)
    for start in range(0, n_queries, q_chunk):
        qi_c = qi[start : start + q_chunk]
        q_c = query[0].index_select(1, qi_c)
        scores = torch.matmul(q_c, k_t) * scale
        not_causal = key_pos[None, :] > qi_c[:, None]
        scores = scores.masked_fill(not_causal[None], float("-inf"))
        a_sum += torch.softmax(scores.float(), dim=-1).sum(dim=1)
    a_t = a_sum / float(n_queries)
    per_head = (a_t @ km.T).float().cpu()
    _STREAM.out_mean_head[module.layer_idx] = per_head.mean(dim=0).contiguous()


def _streaming_sdpa(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    out = sdpa_attention_forward(
        module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw
    )
    if _STREAM.armed and module.layer_idx in _STREAM.target_layers:
        _reduce_attention(module, query, key, scaling)
    return out


@contextmanager
def _override_sdpa():
    orig = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _streaming_sdpa
    try:
        yield
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = orig


def extract_step_single_pass(
    model,
    decoder: nn.Module,
    final_norm: nn.Module,
    input_ids: Tensor,
    ctx_len: int,
    rep_positions: list[str],
    target_attn_layers: list[int],
    step_tokens: dict[int, list[int]],
    step_idx: int,
    n_layers: int,
) -> tuple[dict[str, Tensor], Tensor | None, Tensor | None]:
    """Run one forward pass capturing all requested rep positions and attention layers."""
    device = input_ids.device
    normed_sh = f"act/{n_layers - 1}_normed"
    last_layer_sh = f"act/{n_layers - 1}"
    captured: dict[str, Tensor] = {}
    handles = []

    def _capture_hook(shorthand: str):
        def _hook(_mod, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[shorthand] = pool_mean(h[0], ctx_len)
        return _hook

    needs_final_norm = False
    normed_input_holder: list[Tensor] = []
    act_indices: list[int] = []

    for sh in rep_positions:
        if sh == "embed":
            handles.append(decoder.embed_tokens.register_forward_hook(_capture_hook(sh)))
        elif sh == last_layer_sh:
            needs_final_norm = True
            handles.append(final_norm.register_forward_hook(_capture_hook(sh)))
        elif sh == normed_sh:
            needs_final_norm = True
            def _stash_normed(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                normed_input_holder.append(h)
            handles.append(final_norm.register_forward_hook(_stash_normed))
        elif sh.startswith("act/"):
            idx = int(sh[4:])
            act_indices.append(idx)
            handles.append(decoder.layers[idx].register_forward_hook(_capture_hook(sh)))
        else:
            raise ValueError(f"Unknown position shorthand: {sh!r}")

    ctx_step_ids = sorted(m for m in step_tokens if m != step_idx)
    capture_attn = bool(target_attn_layers) and any(m >= 0 for m in ctx_step_ids)

    def _stop_hook(_mod, _inp, _out):
        raise _StopForward()

    all_block_indices = act_indices + (list(target_attn_layers) if capture_attn else [])
    if needs_final_norm:
        handles.append(final_norm.register_forward_hook(_stop_hook))
    elif all_block_indices:
        handles.append(decoder.layers[max(all_block_indices)].register_forward_hook(_stop_hook))
    else:
        handles.append(decoder.embed_tokens.register_forward_hook(_stop_hook))

    if capture_attn:
        _STREAM.out_mean_head = {}
        _STREAM.target_layers = set(target_attn_layers)
        _STREAM.query_idx = torch.tensor(step_tokens[step_idx], device=device, dtype=torch.long)
        _STREAM.key_mask = build_key_mask(ctx_step_ids, step_tokens, input_ids.shape[1], device)
        _STREAM.armed = True

    try:
        with torch.no_grad():
            if capture_attn:
                with _override_sdpa():
                    try:
                        model(input_ids, attention_mask=None, use_cache=False)
                    except _StopForward:
                        pass
            else:
                try:
                    model(input_ids, attention_mask=None, use_cache=False)
                except _StopForward:
                    pass
    finally:
        _STREAM.armed = False
        for h in handles:
            h.remove()

    if normed_sh in rep_positions:
        assert normed_input_holder, f"Failed to capture final_norm output at step {step_idx}"
        with torch.no_grad():
            hn = final_norm(normed_input_holder[0])
        captured[normed_sh] = pool_mean(hn[0], ctx_len)

    missing = set(rep_positions) - set(captured)
    if missing:
        raise RuntimeError(f"Failed to capture {missing} at step {step_idx}")

    raw_attn = None
    ctx_tensor = None
    if capture_attn:
        omh = _STREAM.out_mean_head
        if set(omh.keys()) != set(target_attn_layers):
            raise RuntimeError(
                f"Expected attn layers {sorted(target_attn_layers)}, got {sorted(omh.keys())}"
            )
        raw_attn = torch.stack([omh[i] for i in sorted(target_attn_layers)], dim=0).contiguous()
        ctx_tensor = torch.tensor(ctx_step_ids, dtype=torch.long)

    return captured, raw_attn, ctx_tensor


def _atomic_save_safetensors(path: Path, tensors: dict[str, Tensor], metadata: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.safetensors")
    save_file(tensors, tmp, metadata=metadata)
    tmp.replace(path)


def load_qwen35(model_path: str, *, disable_fla: bool = False):
    if disable_fla:
        sys.modules["fla"] = None  # type: ignore[assignment]
    else:
        patch_triton_hopper_workaround()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
    )
    model.eval()
    force_sdpa(model)
    decoder = find_decoder(model)
    final_norm = decoder.norm
    n_layers = get_num_layers(model.config)
    attn_blocks = get_qwen35_attn_blocks(model.config)
    rep_positions = ["embed"] + [f"act/{i}" for i in attn_blocks] + [f"act/{n_layers - 1}_normed"]
    return model, tokenizer, decoder, final_norm, n_layers, attn_blocks, rep_positions


def run_eval_extraction(
    *,
    eval_dir: Path,
    out_dir: Path,
    model,
    tokenizer,
    decoder: nn.Module,
    final_norm: nn.Module,
    n_layers: int,
    attn_blocks: list[int],
    rep_positions: list[str],
    open_ids: list[int],
    close_ids: list[int],
    sep_ids: list[int],
    max_tokens: int,
    smoke: bool,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    stats: dict[str, Any] = {}
    t0 = time.perf_counter()
    n_total_steps = 0

    for lv_name, lv_arg, fix_te in EVAL_LEVELS:
        for sp in EVAL_SPLITS:
            raw_rows = [
                json.loads(line)
                for line in (eval_dir / f"{sp}.jsonl").open(encoding="utf-8")
                if line.strip()
            ]
            if smoke:
                raw_rows = raw_rows[:4]
            t_rows, omaps = transform_split_m1_v04(sp, raw_rows, level=lv_arg, fix_te_role=fix_te)

            reps_dir = out_dir / "eval_cache" / lv_name / sp / "reps"
            attn_dir = out_dir / "eval_cache" / lv_name / sp / "attn"
            reps_dir.mkdir(parents=True, exist_ok=True)
            attn_dir.mkdir(parents=True, exist_ok=True)

            # Save split manifest (raw ids, target_steps, mistake_agent, omaps) for sweep
            manifest_path = out_dir / "eval_cache" / lv_name / sp / "manifest.json"
            manifest = []
            for idx, (rr, tr, omap) in enumerate(zip(raw_rows, t_rows, omaps)):
                manifest.append({
                    "idx": idx,
                    "id": rr["id"],
                    "target_steps": rr.get("target_steps") or [],
                    "mistake_agent": rr.get("mistake_agent") or "",
                    "scoreable_mask": tr["scoreable_mask"],
                    "agents": [str(st.get("agent") or "") for st in tr["steps"]],
                    "omap": omap,
                })
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            todo = [
                (idx, tr)
                for idx, tr in enumerate(t_rows)
                if not ((reps_dir / f"{idx:04d}.safetensors").exists() and (attn_dir / f"{idx:04d}.safetensors").exists())
            ]
            print(f"[soap-extract] eval {lv_name}/{sp}: {len(todo)}/{len(t_rows)} trajectories to extract", flush=True)

            sp_steps = 0
            for k_done, (idx, tr) in enumerate(tqdm(todo, desc=f"eval {lv_name}/{sp}"), 1):
                builder = StepInputBuilder(
                    tr["steps"],
                    tokenizer,
                    open_ids=open_ids,
                    close_ids=close_ids,
                    sep_ids=sep_ids,
                    use_canonical_agent=False,
                )
                scoreable = [i for i, m in enumerate(tr["scoreable_mask"]) if m]
                rep_flat: dict[str, Tensor] = {}
                attn_flat: dict[str, Tensor] = {}
                kept_steps: list[int] = []

                for step_idx in scoreable:
                    enc = builder.build(step_idx, max_tokens=max_tokens)
                    input_ids = enc["input_ids"].to(device)
                    if input_ids.shape[1] <= enc["ctx_len"]:
                        continue
                    captured, raw_attn, ctx_tensor = extract_step_single_pass(
                        model=model,
                        decoder=decoder,
                        final_norm=final_norm,
                        input_ids=input_ids,
                        ctx_len=enc["ctx_len"],
                        rep_positions=rep_positions,
                        target_attn_layers=attn_blocks,
                        step_tokens=enc["step_tokens"],
                        step_idx=step_idx,
                        n_layers=n_layers,
                    )
                    kept_steps.append(step_idx)
                    for sh, vec in captured.items():
                        rep_flat[f"{step_idx}.mean.{sh}"] = vec.contiguous()
                    if raw_attn is not None and ctx_tensor is not None:
                        attn_flat[f"{step_idx}.raw_attn"] = raw_attn
                        attn_flat[f"{step_idx}.ctx_indices"] = ctx_tensor
                    sp_steps += 1
                    n_total_steps += 1

                assert rep_flat, f"No reps extracted for {lv_name}/{sp} idx={idx}"
                meta = {
                    "id": str(tr["id"]),
                    "n_kept_steps": str(len(kept_steps)),
                    "kept_steps": json.dumps(kept_steps),
                }
                _atomic_save_safetensors(reps_dir / f"{idx:04d}.safetensors", rep_flat, meta)
                # Always write attn file (even if single-step traj has no predecessor, store dummy marker)
                if not attn_flat:
                    attn_flat["_empty"] = torch.zeros(1, dtype=torch.float32)
                _atomic_save_safetensors(attn_dir / f"{idx:04d}.safetensors", attn_flat, meta)

                if k_done % 20 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            stats[f"{lv_name}/{sp}"] = {"n_trajs": len(t_rows), "extracted_trajs": len(todo), "extracted_steps": sp_steps}

    elapsed = time.perf_counter() - t0
    stats["elapsed_s"] = round(elapsed, 2)
    stats["total_extracted_steps"] = n_total_steps
    print(f"[soap-extract] eval done: {n_total_steps} steps in {elapsed:.1f}s", flush=True)
    return stats


def run_train_extraction(
    *,
    train_jsonl: Path,
    out_dir: Path,
    model,
    tokenizer,
    decoder: nn.Module,
    final_norm: nn.Module,
    n_layers: int,
    rep_positions: list[str],
    open_ids: list[int],
    close_ids: list[int],
    sep_ids: list[int],
    max_tokens: int,
    shard_size: int,
    use_canonical_agent: bool,
    smoke: bool,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    failed_rows: list[dict[str, Any]] = []
    with train_jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r.get("outcome_y", -1)) == 0:
                failed_rows.append(r)

    if smoke:
        failed_rows = failed_rows[:12]
        shard_size = 6

    n_total = len(failed_rows)
    n_shards = (n_total + shard_size - 1) // shard_size
    cache_dir = out_dir / "train_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    meta_info = {
        "train_jsonl": str(train_jsonl),
        "n_failed_trajs": n_total,
        "shard_size": shard_size,
        "n_shards": n_shards,
        "use_canonical_agent": use_canonical_agent,
        "rep_positions": rep_positions,
        "max_tokens": max_tokens,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(meta_info, indent=2), encoding="utf-8")

    t0 = time.perf_counter()
    extracted_steps = 0
    extracted_shards = 0

    for s_idx in range(n_shards):
        shard_path = cache_dir / f"shard_{s_idx:03d}.safetensors"
        if shard_path.exists():
            continue
        sub = failed_rows[s_idx * shard_size : (s_idx + 1) * shard_size]
        buckets: dict[str, list[Tensor]] = {pos: [] for pos in rep_positions}
        shard_steps = 0
        s_t0 = time.perf_counter()

        for k_traj, r in enumerate(tqdm(sub, desc=f"train shard {s_idx:03d}/{n_shards:03d}"), 1):
            builder = StepInputBuilder(
                r["steps"],
                tokenizer,
                open_ids=open_ids,
                close_ids=close_ids,
                sep_ids=sep_ids,
                use_canonical_agent=use_canonical_agent,
            )
            scoreable = [i for i, m in enumerate(r["scoreable_mask"]) if m]
            for step_idx in scoreable:
                enc = builder.build(step_idx, max_tokens=max_tokens)
                input_ids = enc["input_ids"].to(device)
                if input_ids.shape[1] <= enc["ctx_len"]:
                    continue
                captured, _, _ = extract_step_single_pass(
                    model=model,
                    decoder=decoder,
                    final_norm=final_norm,
                    input_ids=input_ids,
                    ctx_len=enc["ctx_len"],
                    rep_positions=rep_positions,
                    target_attn_layers=[],
                    step_tokens=enc["step_tokens"],
                    step_idx=step_idx,
                    n_layers=n_layers,
                )
                for pos in rep_positions:
                    buckets[pos].append(captured[pos])
                shard_steps += 1
                extracted_steps += 1
            if k_traj % 25 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        tensors = {pos: torch.stack(buckets[pos], dim=0).contiguous() for pos in rep_positions}
        _atomic_save_safetensors(
            shard_path,
            tensors,
            metadata={
                "shard_idx": str(s_idx),
                "n_trajs": str(len(sub)),
                "n_steps": str(shard_steps),
            },
        )
        extracted_shards += 1
        s_el = time.perf_counter() - s_t0
        ms_step = (s_el / max(1, shard_steps)) * 1000.0
        print(
            f"[soap-extract] train shard {s_idx:03d}/{n_shards:03d}: "
            f"{len(sub)} trajs, {shard_steps} steps in {s_el:.1f}s ({ms_step:.1f} ms/step)",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    print(
        f"[soap-extract] train done: {extracted_shards} new shards ({n_shards} total), "
        f"{extracted_steps} steps in {elapsed:.1f}s",
        flush=True,
    )
    return {
        "n_failed_trajs": n_total,
        "n_shards": n_shards,
        "extracted_shards": extracted_shards,
        "extracted_steps": extracted_steps,
        "elapsed_s": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=("eval", "train", "all"), default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--disable-fla", action="store_true", help="Fallback to PyTorch DeltaNet for parity test")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_path = str(cfg["setup"]["model"]["content"]["model_path"])
    params = cfg["params"]
    max_tokens = int(params.get("max_tokens", 8192))
    shard_size = int(params.get("train_shard_size", 100))
    use_canonical_train = bool(params.get("train_use_canonical_agent", True))
    train_jsonl = Path(params["train_jsonl"])
    eval_dir = Path(params["eval_dir"])

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[soap-extract] loading {model_path} (stage={args.stage}, smoke={args.smoke})", flush=True)
    model, tokenizer, decoder, final_norm, n_layers, attn_blocks, rep_positions = load_qwen35(
        model_path, disable_fla=args.disable_fla
    )
    print(f"[soap-extract] n_layers={n_layers}, attn_blocks={attn_blocks}, rep_positions={rep_positions}", flush=True)

    opening_text, closing_text = build_chat_scaffold(tokenizer, {"enable_thinking": False})
    open_ids = _encode_plain(tokenizer, opening_text)
    close_ids = _encode_plain(tokenizer, closing_text)
    sep_ids = _encode_plain(tokenizer, _SEP)

    summary: dict[str, Any] = {
        "model_path": model_path,
        "n_layers": n_layers,
        "attn_blocks": attn_blocks,
        "rep_positions": rep_positions,
        "max_tokens": max_tokens,
        "smoke": args.smoke,
    }

    if args.stage in ("eval", "all"):
        summary["eval"] = run_eval_extraction(
            eval_dir=eval_dir,
            out_dir=args.out,
            model=model,
            tokenizer=tokenizer,
            decoder=decoder,
            final_norm=final_norm,
            n_layers=n_layers,
            attn_blocks=attn_blocks,
            rep_positions=rep_positions,
            open_ids=open_ids,
            close_ids=close_ids,
            sep_ids=sep_ids,
            max_tokens=max_tokens,
            smoke=args.smoke,
        )
        (args.out / ".extract_eval.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"), encoding="utf-8")

    if args.stage in ("train", "all"):
        summary["train"] = run_train_extraction(
            train_jsonl=train_jsonl,
            out_dir=args.out,
            model=model,
            tokenizer=tokenizer,
            decoder=decoder,
            final_norm=final_norm,
            n_layers=n_layers,
            rep_positions=rep_positions,
            open_ids=open_ids,
            close_ids=close_ids,
            sep_ids=sep_ids,
            max_tokens=max_tokens,
            shard_size=shard_size,
            use_canonical_agent=use_canonical_train,
            smoke=args.smoke,
        )
        (args.out / ".extract_train.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"), encoding="utf-8")

    (args.out / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
