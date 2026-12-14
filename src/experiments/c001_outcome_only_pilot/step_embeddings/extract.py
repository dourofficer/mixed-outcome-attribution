"""Extract frozen causal prompt + step embeddings with Qwen3-8B using length-sorted dynamic batching.

For each trace, formats:
    Problem:\n{prompt}\n\nStep 1:\n{step_1}\n\n...Step T:\n{step_T}\n\n
and mean-pools hidden states at specified layers (default 0.50 and 0.75 depth -> layers 18, 27 for Qwen3-8B):
  - prompt_emb [d]: mean over {prompt} tokens (strictly before Step 1; gives M1 a genuine V_0)
  - step_emb [T, d]: mean over each {step_k} tokens (strictly causal: step t depends only on prompt + steps 1..t)

Supports:
  - --smoke N: process only N traces and run a batched-vs-unbatched parity check.
  - one merged <out>/<prefix>L{idx}.npz per layer, written at the end (no partial resume; script.sh skips a file that exists).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


PROMPT_FMT = "Problem:\n{prompt}\n\n"
STEP_FMT = "Step {k}:\n{step}\n\n"


def format_trace(prompt: str, steps: list[str]) -> tuple[str, tuple[int, int], list[tuple[int, int]]]:
    p_head = "Problem:\n"
    p_tail = "\n\n"
    p_span = (len(p_head), len(p_head) + len(prompt))
    parts = [p_head + prompt + p_tail]
    pos = len(parts[0])
    step_spans: list[tuple[int, int]] = []
    for k, step in enumerate(steps, start=1):
        head = f"Step {k}:\n"
        tail = "\n\n"
        step_spans.append((pos + len(head), pos + len(head) + len(step)))
        block = head + step + tail
        parts.append(block)
        pos += len(block)
    return "".join(parts), p_span, step_spans


def assign_span_ids(offsets: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    """Assign each token to span index 0..M-1 (span 0 = prompt, spans 1..T = steps), or -1."""
    starts = np.asarray(offsets)[:, 0]
    widths = np.asarray(offsets)[:, 1] - starts
    span_lo = np.array([a for a, _ in spans])
    span_hi = np.array([b for _, b in spans])
    idx = np.searchsorted(span_lo, starts, side="right") - 1
    ok = (idx >= 0) & (starts < span_hi[np.clip(idx, 0, None)]) & (widths > 0)
    return np.where(ok, idx, -1).astype(np.int32)


def pool_spans(hidden: torch.Tensor, span_ids: torch.Tensor, n_spans: int) -> torch.Tensor:
    """Mean of hidden [seq_len, d] per span_id in 0..n_spans-1."""
    mask = span_ids >= 0
    ids = span_ids[mask]
    counts = torch.bincount(ids, minlength=n_spans)
    if (counts == 0).any():
        missing = (counts == 0).nonzero().flatten().tolist()
        raise ValueError(f"Spans without tokens: {missing}")
    out = torch.zeros(n_spans, hidden.shape[1], dtype=torch.float32, device=hidden.device)
    out.index_add_(0, ids, hidden[mask].float())
    return out / counts[:, None]


@torch.no_grad()
def embed_batch(
    model,
    batch_items: list[dict],
    pad_token_id: int,
    layers: list[int],
    captured: dict[int, torch.Tensor],
) -> tuple[dict[int, list[np.ndarray]], dict[int, list[np.ndarray]]]:
    """Run one padded forward pass; return prompt_embs and step_embs per layer as float16 arrays."""
    bsz = len(batch_items)
    max_len = max(item["n_tok"] for item in batch_items)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for b, item in enumerate(batch_items):
        L = item["n_tok"]
        input_ids[b, :L] = torch.from_numpy(item["input_ids"])
        attn_mask[b, :L] = 1

    input_ids = input_ids.to(model.device, non_blocking=True)
    attn_mask = attn_mask.to(model.device, non_blocking=True)
    position_ids = torch.arange(max_len, dtype=torch.long, device=model.device).unsqueeze(0).expand(bsz, -1)

    captured.clear()
    out = model(input_ids=input_ids, attention_mask=attn_mask, position_ids=position_ids, use_cache=False)
    n_layers = model.config.num_hidden_layers

    prompt_out: dict[int, list[np.ndarray]] = {idx: [] for idx in layers}
    step_out: dict[int, list[np.ndarray]] = {idx: [] for idx in layers}
    for idx in layers:
        hid_batch = out.last_hidden_state if idx == n_layers else captured[idx]
        for b, item in enumerate(batch_items):
            L = item["n_tok"]
            span_ids = torch.from_numpy(item["span_ids"]).to(model.device)
            pooled = pool_spans(hid_batch[b, :L], span_ids, item["n_steps"] + 1).cpu().numpy().astype(np.float16)
            if not np.isfinite(pooled).all():
                raise ValueError(f"{item['id']}: non-finite values at layer {idx}")
            prompt_out[idx].append(pooled[0])
            step_out[idx].append(pooled[1:])
    return prompt_out, step_out


def build_batches(items: list[dict], max_tokens: int, max_batch: int) -> list[list[dict]]:
    """Length-sorted dynamic batching to minimize padding waste."""
    order = sorted(range(len(items)), key=lambda i: items[i]["n_tok"])
    batches: list[list[dict]] = []
    cur: list[dict] = []
    cur_max = 0
    for idx in order:
        it = items[idx]
        new_max = max(cur_max, it["n_tok"])
        if cur and (len(cur) >= max_batch or new_max * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur = [it]
            cur_max = it["n_tok"]
        else:
            cur.append(it)
            cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layer-fracs", type=float, nargs="+", default=[0.5, 0.75])
    ap.add_argument("--max-tokens-batch", type=int, default=8192)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--prefix", type=str, default="versaprm_")
    ap.add_argument("--smoke", type=int, default=0, help="If >0, run on first N rows + batch parity test")
    args = ap.parse_args()

    t0 = time.time()
    rows = []
    with args.splits.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if args.smoke > 0:
        # Stratified smoke slice covering train_mc, val, and test so downstream smoke test works end-to-end
        by_sp: dict[str, list[dict]] = {}
        for r in rows:
            by_sp.setdefault(r["split"], []).append(r)
        picked = []
        for sp, cap in [("train_mc", max(16, args.smoke // 2)), ("val", max(8, args.smoke // 4)), ("test", max(8, args.smoke // 4))]:
            picked.extend(by_sp.get(sp, [])[:cap])
        rows = picked
    print(f"Loaded {len(rows)} rows from {args.splits}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Pre-tokenize on CPU (fast, deterministic)
    items: list[dict] = []
    dropped_long = 0
    for orig_idx, r in enumerate(rows):
        text, p_span, s_spans = format_trace(r["prompt"], r["steps"])
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        n_tok = len(enc["input_ids"])
        if n_tok > args.max_seq_len:
            dropped_long += 1
            continue
        spans = [p_span] + s_spans
        span_ids = assign_span_ids(np.asarray(enc["offset_mapping"], dtype=np.int32), spans)
        # Quick check every span has >=1 token
        counts = np.bincount(span_ids[span_ids >= 0], minlength=len(spans))
        if (counts == 0).any():
            raise ValueError(f"Row {r['id']} has empty token span: {np.where(counts == 0)[0].tolist()}")
        items.append(
            {
                "orig_idx": orig_idx,
                "id": r["id"],
                "n_tok": n_tok,
                "n_steps": len(r["steps"]),
                "input_ids": np.asarray(enc["input_ids"], dtype=np.int64),
                "span_ids": span_ids,
            }
        )
    print(
        f"Tokenized {len(items)} rows in {time.time()-t0:.1f}s (dropped_long={dropped_long}, "
        f"median_tok={int(np.median([x['n_tok'] for x in items]))}, max_tok={max(x['n_tok'] for x in items)})",
        flush=True,
    )

    # Load model
    attn_impl = "flash_attention_2"
    try:
        model = AutoModel.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
        )
    except Exception as exc:
        print(f"flash_attention_2 failed ({exc}); falling back to sdpa", flush=True)
        attn_impl = "sdpa"
        model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation=attn_impl)

    model = model.to("cuda:0").eval()
    n_layers = model.config.num_hidden_layers
    layers = [max(1, round(f * n_layers)) for f in args.layer_fracs]
    print(f"Loaded {args.model} ({attn_impl}, n_layers={n_layers}, extract={layers})", flush=True)

    captured: dict[int, torch.Tensor] = {}
    for idx in layers:
        if idx != n_layers:
            model.layers[idx - 1].register_forward_hook(
                lambda _m, _i, out, idx=idx: captured.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
            )

    # Parity test: batched vs unbatched on 4 items of differing lengths (only needed when max_batch > 1)
    if args.max_batch > 1 and len(items) >= 4:
        sample = sorted(items[: min(16, len(items))], key=lambda x: x["n_tok"])
        test_batch = [sample[0], sample[len(sample) // 3], sample[2 * len(sample) // 3], sample[-1]]
        bp, bs = embed_batch(model, test_batch, pad_id, layers, captured)
        max_abs, max_rel, min_cos = 0.0, 0.0, 1.0
        for b, it in enumerate(test_batch):
            sp, ss = embed_batch(model, [it], pad_id, layers, captured)
            for idx in layers:
                for a_arr, b_arr in [(bp[idx][b], sp[idx][0]), (bs[idx][b], ss[idx][0])]:
                    a = a_arr.astype(np.float32).reshape(-1, a_arr.shape[-1])
                    c = b_arr.astype(np.float32).reshape(-1, b_arr.shape[-1])
                    diff = np.abs(a - c)
                    max_abs = max(max_abs, float(diff.max()))
                    rel = float(np.linalg.norm(a - c) / max(np.linalg.norm(c), 1e-6))
                    max_rel = max(max_rel, rel)
                    cos = np.sum(a * c, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(c, axis=-1) + 1e-8)
                    min_cos = min(min_cos, float(cos.min()))
        print(
            f"Batch-vs-single parity: max_abs={max_abs:.4f}, max_rel_l2={max_rel:.6f}, min_cos={min_cos:.6f}",
            flush=True,
        )
        assert min_cos > 0.9995 and max_rel < 0.05, (
            f"Batching parity failed! min_cos={min_cos}, max_rel={max_rel}, max_abs={max_abs}"
        )

    # Run all batches
    batches = build_batches(items, args.max_tokens_batch, args.max_batch)
    n_kept = len(items)
    d = model.config.hidden_size
    prompt_buf = {idx: [None] * n_kept for idx in layers}
    step_buf = {idx: [None] * n_kept for idx in layers}
    item_pos_by_orig = {it["orig_idx"]: pos for pos, it in enumerate(items)}

    t_emb = time.time()
    pbar = tqdm(total=n_kept, desc="extract", unit="trace")
    for batch in batches:
        bp, bs = embed_batch(model, batch, pad_id, layers, captured)
        for b, it in enumerate(batch):
            pos = item_pos_by_orig[it["orig_idx"]]
            for idx in layers:
                prompt_buf[idx][pos] = bp[idx][b]
                step_buf[idx][pos] = bs[idx][b]
        pbar.update(len(batch))
    pbar.close()
    dt = time.time() - t_emb
    tot_toks = sum(it["n_tok"] for it in items)
    print(f"Extracted {n_kept} traces ({tot_toks:,} tokens) in {dt:.1f}s ({tot_toks/max(dt,1e-6):.0f} tok/s)", flush=True)

    # Save merged npz per layer
    args.out.mkdir(parents=True, exist_ok=True)
    kept_rows = [rows[it["orig_idx"]] for it in items]
    lengths = np.array([r["num_steps"] for r in kept_rows], dtype=np.int32)
    offsets = np.zeros(len(kept_rows) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])

    common_meta = {
        "ids": np.array([r["id"] for r in kept_rows]),
        "task_id": np.array([r["task_id"] for r in kept_rows]),
        "split": np.array([r["split"] for r in kept_rows]),
        "rollout_idx": np.array([r["rollout_idx"] for r in kept_rows], dtype=np.int32),
        "lengths": lengths,
        "offsets": offsets,
        "outcome_y": np.array([r["outcome_y"] for r in kept_rows], dtype=np.int32),
        "task_pass_rate": np.array([r["task_pass_rate"] for r in kept_rows], dtype=np.float32),
        "has_error": np.array([int(r["has_error"]) for r in kept_rows], dtype=np.int32),
        "first_error_step": np.array([r["first_error_step"] for r in kept_rows], dtype=np.int32),
        "step_char_lens": np.concatenate([np.array(r["step_char_lens"], dtype=np.int32) for r in kept_rows]),
        "n_tokens": np.array([it["n_tok"] for it in items], dtype=np.int32),
    }

    # Also store binary per-step error mask (for all-step AUROC evaluation)
    err_mask = np.zeros(int(offsets[-1]), dtype=np.int8)
    for i, r in enumerate(kept_rows):
        off = int(offsets[i])
        for e in r["error_steps"]:
            if 0 <= e < r["num_steps"]:
                err_mask[off + e] = 1
    common_meta["step_is_error"] = err_mask

    prefix = "smoke_" if args.smoke > 0 else args.prefix
    for idx in layers:
        p_arr = np.stack(prompt_buf[idx], axis=0)  # [N, d] float16
        s_arr = np.concatenate(step_buf[idx], axis=0)  # [sum(T), d] float16
        out_path = args.out / f"{prefix}L{idx}.npz"
        tmp_path = args.out / f".{prefix}L{idx}.tmp.npz"
        np.savez(tmp_path, prompt_emb=p_arr, step_emb=s_arr, layer=np.int32(idx), **common_meta)
        os.replace(tmp_path, out_path)
        print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
