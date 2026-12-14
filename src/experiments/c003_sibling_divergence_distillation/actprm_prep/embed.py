"""Extract frozen causal Qwen3-8B Layer-27 step embeddings for ActPRM, with multi-GPU sharding & merge.

Matches the exact formatting, tokenization, span pooling, and .npz schema of c001_outcome_only_pilot/step_embeddings.

Inputs
    --config   config.resolved.yaml
    --stage    shard (GPU, --shard-idx / --num-shards) or merge (CPU)
Outputs
    <out>/actprm_L27.npz   exact EmbeddingDataset schema (layer=27, float16 prompt_emb & step_emb)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.utils.run_config import load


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
    starts = np.asarray(offsets)[:, 0]
    widths = np.asarray(offsets)[:, 1] - starts
    span_lo = np.array([a for a, _ in spans])
    span_hi = np.array([b for _, b in spans])
    idx = np.searchsorted(span_lo, starts, side="right") - 1
    ok = (idx >= 0) & (starts < span_hi[np.clip(idx, 0, None)]) & (widths > 0)
    return np.where(ok, idx, -1).astype(np.int32)


def pool_spans(hidden: torch.Tensor, span_ids: torch.Tensor, n_spans: int) -> torch.Tensor:
    mask = span_ids >= 0
    ids = span_ids[mask]
    counts = torch.bincount(ids, minlength=n_spans)
    if (counts == 0).any():
        missing = (counts == 0).nonzero().flatten().tolist()
        raise ValueError(f"Spans without tokens: {missing}")
    out = torch.zeros(n_spans, hidden.shape[1], dtype=torch.float32, device=hidden.device)
    out.index_add_(0, ids, hidden[mask].float())
    return out / counts[:, None]


def build_batches(items: list[dict], max_tokens: int, max_batch: int) -> list[list[dict]]:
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


@torch.no_grad()
def embed_batch(model, batch_items: list[dict], pad_token_id: int, layer_idx: int, captured: dict[int, torch.Tensor]):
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
    hid_batch = out.last_hidden_state if layer_idx == model.config.num_hidden_layers else captured[layer_idx]

    p_out, s_out = [], []
    for b, item in enumerate(batch_items):
        L = item["n_tok"]
        span_ids = torch.from_numpy(item["span_ids"]).to(model.device)
        pooled = pool_spans(hid_batch[b, :L], span_ids, item["n_steps"] + 1).cpu().numpy().astype(np.float16)
        if not np.isfinite(pooled).all():
            raise ValueError(f"{item['id']}: non-finite values")
        p_out.append(pooled[0])
        s_out.append(pooled[1:])
    return p_out, s_out


def stage_shard(cfg: dict, out: Path, shard_idx: int, num_shards: int, smoke: bool) -> None:
    ms = cfg["setup"]["model"]["content"]
    params = cfg["params"]
    splits_path = out / "actprm_splits.jsonl"
    shard_out = out / "shards" / f"L27_s{shard_idx}.npz"
    if shard_out.exists():
        print(f"shard {shard_idx}: already exists, skipping", flush=True)
        return
    shard_out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with splits_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % num_shards == shard_idx:
                rows.append((i, json.loads(line)))
    if smoke:
        rows = rows[:16]

    tok = AutoTokenizer.from_pretrained(ms["path"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    max_seq_len = int(params["max_seq_len"])

    items = []
    dropped = 0
    for orig_idx, r in rows:
        text, p_span, s_spans = format_trace(r["prompt"], r["steps"])
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = np.asarray(enc["input_ids"], dtype=np.int64)
        if len(ids) > max_seq_len:
            dropped += 1
            continue
        span_ids = assign_span_ids(np.asarray(enc["offset_mapping"], dtype=np.int32), [p_span] + s_spans)
        # Ensure every span has >= 1 token
        counts = np.bincount(span_ids[span_ids >= 0], minlength=len(s_spans) + 1)
        if (counts == 0).any():
            dropped += 1
            continue
        items.append(
            {
                "orig_idx": orig_idx,
                "id": r["id"],
                "n_tok": len(ids),
                "n_steps": len(s_spans),
                "input_ids": ids,
                "span_ids": span_ids,
            }
        )
    print(f"shard {shard_idx}: kept={len(items)}, dropped={dropped}", flush=True)

    try:
        model = AutoModel.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation=ms["attn_implementation"])
    except Exception as exc:
        print(f"attn fallback to sdpa ({exc})", flush=True)
        model = AutoModel.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda:0").eval()

    n_layers = model.config.num_hidden_layers
    layer_idx = int(round(n_layers * float(params["layer_frac"])))
    captured: dict[int, torch.Tensor] = {}
    if layer_idx < n_layers:
        def _hook(_mod, _inp, out_t):
            captured[layer_idx] = out_t[0] if isinstance(out_t, tuple) else out_t
        model.layers[layer_idx - 1].register_forward_hook(_hook)

    # Smoke batched vs unbatched parity check (only when max_batch > 1, matching C001 extract.py)
    if smoke and int(params["max_batch"]) > 1 and len(items) >= 4:
        p_b, s_b = embed_batch(model, items[:4], pad_id, layer_idx, captured)
        max_abs, max_rel, min_cos = 0.0, 0.0, 1.0
        for j in range(4):
            p_1, s_1 = embed_batch(model, [items[j]], pad_id, layer_idx, captured)
            for a_arr, b_arr in [(p_b[j], p_1[0]), (s_b[j], s_1[0])]:
                a = a_arr.astype(np.float32).reshape(-1, a_arr.shape[-1])
                c = b_arr.astype(np.float32).reshape(-1, b_arr.shape[-1])
                max_abs = max(max_abs, float(np.abs(a - c).max()))
                max_rel = max(max_rel, float(np.linalg.norm(a - c) / max(np.linalg.norm(c), 1e-6)))
                cos = np.sum(a * c, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(c, axis=-1) + 1e-8)
                min_cos = min(min_cos, float(cos.min()))
        print(f"shard {shard_idx}: parity max_abs={max_abs:.4f}, max_rel={max_rel:.6f}, min_cos={min_cos:.6f}", flush=True)
        if not (min_cos > 0.9995 and max_rel < 0.05):
            raise RuntimeError(f"batch parity failed: min_cos={min_cos}, max_rel={max_rel}, max_abs={max_abs}")

    batches = build_batches(items, int(params["max_tokens_batch"]), int(params["max_batch"]))
    p_by_orig: dict[int, np.ndarray] = {}
    s_by_orig: dict[int, np.ndarray] = {}
    t0 = time.time()
    for batch in tqdm(batches, desc=f"embed_s{shard_idx}"):
        p_out, s_out = embed_batch(model, batch, pad_id, layer_idx, captured)
        for it, pe, se in zip(batch, p_out, s_out):
            p_by_orig[it["orig_idx"]] = pe
            s_by_orig[it["orig_idx"]] = se

    orig_order = sorted(p_by_orig.keys())
    prompt_arr = np.stack([p_by_orig[k] for k in orig_order], axis=0)
    step_list = [s_by_orig[k] for k in orig_order]
    lens = np.array([len(s) for s in step_list], dtype=np.int32)
    offsets = np.zeros(len(lens) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    step_arr = np.concatenate(step_list, axis=0)

    np.savez(
        shard_out,
        layer=np.int32(layer_idx),
        orig_idx=np.array(orig_order, dtype=np.int64),
        prompt_emb=prompt_arr,
        step_emb=step_arr,
        offsets=offsets,
    )
    print(f"shard {shard_idx}: saved {len(orig_order)} traces in {time.time()-t0:.1f}s -> {shard_out}", flush=True)


def stage_merge(cfg: dict, out: Path, smoke: bool) -> None:
    splits_path = out / "actprm_splits.jsonl"
    all_rows = [json.loads(l) for l in splits_path.open(encoding="utf-8") if l.strip()]

    p_map: dict[int, np.ndarray] = {}
    s_map: dict[int, np.ndarray] = {}
    layer_idx = None
    for sp in sorted((out / "shards").glob("L27_s*.npz")):
        z = np.load(sp, allow_pickle=False)
        layer_idx = int(z["layer"])
        oidx = z["orig_idx"]
        pe = z["prompt_emb"]
        se = z["step_emb"]
        off = z["offsets"]
        for k, oi in enumerate(oidx):
            p_map[int(oi)] = pe[k]
            s_map[int(oi)] = se[off[k] : off[k + 1]]

    kept_orig = sorted(p_map.keys())
    if not kept_orig:
        raise RuntimeError("No embedded traces found to merge")

    ids, task_ids, splits, rollout_idx = [], [], [], []
    lengths, outcome_y, first_err = [], [], []
    step_is_err_list, step_char_lens_list = [], []
    prompt_embs, step_embs = [], []

    for oi in kept_orig:
        r = all_rows[oi]
        L = int(r["num_steps"])
        se = s_map[oi]
        if len(se) != L:
            raise ValueError(f"{r['id']}: emb len {len(se)} != {L}")
        ids.append(r["id"])
        task_ids.append(r["task_id"])
        splits.append(r["split"])
        rollout_idx.append(int(r["rollout_idx"]))
        lengths.append(L)
        outcome_y.append(int(r["outcome_y"]))
        fe = int(r["first_error_step"])
        first_err.append(fe)
        em = np.zeros(L, dtype=np.int8)
        for es in r.get("error_steps") or []:
            if 0 <= int(es) < L:
                em[int(es)] = 1
        if fe >= 0:
            em[fe] = 1
        step_is_err_list.append(em)
        step_char_lens_list.append(np.array(r["step_char_lens"], dtype=np.int32))
        prompt_embs.append(p_map[oi])
        step_embs.append(se)

    lengths_arr = np.array(lengths, dtype=np.int32)
    offsets = np.zeros(len(lengths_arr) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths_arr)

    out_npz = out / f"actprm_L{layer_idx}.npz"
    np.savez(
        out_npz,
        layer=np.int32(layer_idx),
        ids=np.array(ids),
        task_id=np.array(task_ids),
        split=np.array(splits),
        rollout_idx=np.array(rollout_idx, dtype=np.int32),
        lengths=lengths_arr,
        offsets=offsets,
        outcome_y=np.array(outcome_y, dtype=np.int8),
        first_error_step=np.array(first_err, dtype=np.int32),
        step_is_error=np.concatenate(step_is_err_list, axis=0),
        step_char_lens=np.concatenate(step_char_lens_list, axis=0),
        prompt_emb=np.stack(prompt_embs, axis=0),
        step_emb=np.concatenate(step_embs, axis=0),
    )
    print(f"merged {len(kept_orig)}/{len(all_rows)} traces -> {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["shard", "merge"], required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    if args.stage == "shard":
        stage_shard(cfg, args.out, args.shard_idx, args.num_shards, args.smoke)
    else:
        stage_merge(cfg, args.out, args.smoke)


if __name__ == "__main__":
    main()
