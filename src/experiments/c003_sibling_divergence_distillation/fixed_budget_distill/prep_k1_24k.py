"""Prepare strictly task-disjoint extra 12,000 ActPRM K=1 tasks and extract frozen Layer-27 embeddings.

Inputs
    --config    config.resolved.yaml naming actprm_k1_budget_24k_v1 and qwen3_8b_frozen_v1
    --stage     splits (CPU) | embed (GPU sharded) | merge_embed (CPU)
Outputs
    <out>/actprm_k1_extra_fails.jsonl     failed traces from 12,000 extra disjoint K=1 tasks
    <out>/actprm_k1_extra_summary.json    sampling and automatic-outcome summary
    <out>/actprm_k1_extra_L27.npz         frozen Qwen3-8B Layer-27 embeddings (unbatched max_batch=1)
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import sympy as sp
import torch
from tqdm import tqdm

from src.utils.run_config import load


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def norm_latex(s: str | None) -> str:
    if not s:
        return ""
    s = str(s).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("+\\infty", "\\infty")
    for cmd in ("\\text", "\\mathrm", "\\textbf", "\\mbox"):
        s = re.sub(re.escape(cmd) + r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\^\{([0-9a-zA-Z])\}", r"^\1", s)
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace(" ", "")
    s = re.sub(r"degrees?$", "", s, flags=re.IGNORECASE)
    s = s.rstrip(".")
    m = re.fullmatch(r"\\boxed\{(.+)\}", s)
    if m:
        s = m.group(1)
    return s


def try_numeric(s: str) -> sp.Expr | None:
    s = norm_latex(s)
    if not s:
        return None
    frac_pat = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    prev = None
    cur = s
    for _ in range(4):
        if cur == prev:
            break
        prev = cur
        cur = frac_pat.sub(r"((\1)/(\2))", cur)
    if re.fullmatch(r"[0-9+\-*/().]+", cur):
        try:
            return sp.simplify(sp.sympify(cur))
        except Exception:
            return None
    return None


def answers_match(pa: str | None, ga: str | None) -> bool:
    a, b = norm_latex(pa), norm_latex(ga)
    if not a or not b:
        return False
    if a == b:
        return True
    ea, eb = try_numeric(a), try_numeric(b)
    if ea is not None and eb is not None:
        try:
            return bool(sp.simplify(ea - eb) == 0)
        except Exception:
            return False
    return False


def _find_setup(cfg: dict, kind: str, setup_id: str) -> dict:
    entries = cfg["setup"][kind]
    if isinstance(entries, dict):
        entries = [entries]
    for e in entries:
        if e["id"] == setup_id:
            return e["content"]
    raise ValueError(f"setup {kind}/{setup_id} not found")


def stage_splits(cfg: dict, out: Path, smoke: bool) -> None:
    ds = _find_setup(cfg, "dataset", "actprm_k1_budget_24k_v1")
    src = Path(ds["source"])
    excl_path = Path(ds["exclude_splits_file"])
    flt = ds["filter"]
    min_s, max_s, max_c, exact_k = int(flt["min_steps"]), int(flt["max_steps"]), int(flt["max_chars"]), int(flt["exact_k"])
    seed = int(ds["seed"])
    n_extra = 40 if smoke else int(ds["extra_train_tasks"])

    excluded_tids: set[str] = set()
    with excl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                excluded_tids.add(str(json.loads(line)["task_id"]))

    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    seen = kept = 0
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            seen += 1
            r = json.loads(line)
            tid = str(r["task_id"])
            if tid in excluded_tids:
                continue
            steps = r.get("steps") or []
            if not (min_s <= len(steps) <= max_s):
                continue
            prompt = r.get("prompt") or ""
            if not prompt.strip() or any(not (s and s.strip()) for s in steps):
                continue
            if len(prompt) + sum(len(s) for s in steps) > max_c:
                continue
            gold = (r.get("metadata") or {}).get("gold_answer")
            if gold is None or not str(gold).strip():
                continue
            kept += 1
            by_task[tid].append(r)

    eligible = sorted(tid for tid, rows in by_task.items() if len(rows) == exact_k)
    if len(eligible) < n_extra:
        raise RuntimeError(f"Only {len(eligible)} extra disjoint tasks available, need {n_extra}")

    rng = random.Random(seed)
    rng.shuffle(eligible)
    chosen = sorted(eligible[:n_extra])
    assert not (set(chosen) & excluded_tids), "task overlap detected!"

    out.mkdir(parents=True, exist_ok=True)
    out_jsonl = out / "actprm_k1_extra_fails.jsonl"
    n_pass = n_fail = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for tid in chosen:
            rows = sorted(by_task[tid], key=lambda x: x["id"])
            pick = rows[rng.randrange(len(rows))]
            steps = pick["steps"]
            pred = extract_boxed(steps[-1]) or (extract_boxed(steps[-2]) if len(steps) >= 2 else None)
            gold = str(pick["metadata"]["gold_answer"])
            y = 1 if answers_match(pred, gold) else 0
            if y == 1:
                n_pass += 1
                continue
            n_fail += 1
            rec = {
                "id": pick["id"],
                "task_id": tid,
                "split": "train_k1_extra",
                "prompt": pick["prompt"],
                "steps": steps,
                "outcome_y": 0,
                "first_error_step": -1,
                "step_is_error": [0] * len(steps),
            }
            f.write(json.dumps(rec) + "\n")

    summary = {
        "excluded_tasks": len(excluded_tids),
        "seen_traces": seen,
        "kept_extra_traces": kept,
        "eligible_extra_tasks": len(eligible),
        "sampled_extra_tasks": len(chosen),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "fail_rate": n_fail / max(n_pass + n_fail, 1),
    }
    (out / "actprm_k1_extra_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Prepared {len(chosen)} extra K=1 tasks: pass={n_pass}, fail={n_fail} ({summary['fail_rate']:.3f})", flush=True)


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
        raise ValueError("Spans without tokens")
    out = torch.zeros(n_spans, hidden.shape[1], dtype=torch.float32, device=hidden.device)
    out.index_add_(0, ids, hidden[mask].float())
    return out / counts[:, None]


def stage_embed(cfg: dict, out: Path, shard_idx: int, num_shards: int, smoke: bool) -> None:
    from transformers import AutoModel, AutoTokenizer

    ms = _find_setup(cfg, "model", "qwen3_8b_frozen_v1")
    params = cfg["params"]
    splits_path = out / "actprm_k1_extra_fails.jsonl"
    shard_out = out / "embed_shards" / f"L27_s{shard_idx}.npz"
    if shard_out.exists():
        print(f"embed shard {shard_idx}: already exists, skipping", flush=True)
        return
    shard_out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with splits_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % num_shards == shard_idx:
                rows.append((i, json.loads(line)))
    if smoke:
        rows = rows[: int(params["smoke_traces"])]

    tok = AutoTokenizer.from_pretrained(ms["path"])
    max_seq_len = int(params["max_seq_len"])
    layer_idx = int(params["layer_idx"])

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
        counts = np.bincount(span_ids[span_ids >= 0], minlength=len(s_spans) + 1)
        if (counts == 0).any():
            dropped += 1
            continue
        items.append(
            {
                "orig_idx": orig_idx,
                "id": r["id"],
                "task_id": r["task_id"],
                "split": r["split"],
                "n_tok": len(ids),
                "n_steps": len(s_spans),
                "input_ids": ids,
                "span_ids": span_ids,
            }
        )

    try:
        model = AutoModel.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation=ms["attn_implementation"])
    except Exception as exc:
        print(f"attn fallback to sdpa ({exc})", flush=True)
        model = AutoModel.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda:0").eval()

    captured: dict[int, torch.Tensor] = {}
    hook = None
    if layer_idx < model.config.num_hidden_layers:
        def _hook(_mod, _inp, output):
            captured[layer_idx] = output[0] if isinstance(output, tuple) else output
        hook = model.layers[layer_idx - 1].register_forward_hook(_hook)

    n = len(items)
    d = model.config.hidden_size
    prompt_emb = np.zeros((n, d), dtype=np.float16)
    lengths = np.array([it["n_steps"] for it in items], dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    step_emb = np.zeros((int(offsets[-1]), d), dtype=np.float16)

    t0 = time.time()
    with torch.no_grad():
        for i, it in enumerate(tqdm(items, desc=f"k1_embed_s{shard_idx}")):
            ids_t = torch.from_numpy(it["input_ids"]).unsqueeze(0).to(model.device)
            captured.clear()
            out_m = model(input_ids=ids_t, use_cache=False)
            hid = out_m.last_hidden_state if layer_idx == model.config.num_hidden_layers else captured[layer_idx]
            span_ids = torch.from_numpy(it["span_ids"]).to(model.device)
            pooled = pool_spans(hid[0], span_ids, it["n_steps"] + 1).cpu().numpy().astype(np.float16)
            if not np.isfinite(pooled).all():
                raise ValueError(f"{it['id']}: non-finite embeddings")
            prompt_emb[i] = pooled[0]
            step_emb[offsets[i] : offsets[i + 1]] = pooled[1:]

    if hook is not None:
        hook.remove()

    np.savez(
        shard_out,
        orig_idx=np.array([it["orig_idx"] for it in items], dtype=np.int64),
        ids=np.array([it["id"] for it in items]),
        task_id=np.array([it["task_id"] for it in items]),
        split=np.array([it["split"] for it in items]),
        outcome_y=np.zeros(n, dtype=np.int64),
        first_error_step=np.full(n, -1, dtype=np.int64),
        lengths=lengths,
        offsets=offsets,
        prompt_emb=prompt_emb,
        step_emb=step_emb,
        step_is_error=np.zeros(int(offsets[-1]), dtype=np.int8),
    )
    print(f"embed shard {shard_idx}: embedded={n} dropped={dropped} elapsed={time.time()-t0:.1f}s", flush=True)


def stage_merge_embed(out: Path) -> None:
    shards = sorted((out / "embed_shards").glob("L27_s*.npz"))
    if not shards:
        raise RuntimeError("No embed shards found")
    recs = []
    for sp_path in shards:
        z = np.load(sp_path, allow_pickle=False)
        for i in range(len(z["ids"])):
            a, b = int(z["offsets"][i]), int(z["offsets"][i + 1])
            recs.append(
                (
                    int(z["orig_idx"][i]),
                    str(z["ids"][i]),
                    str(z["task_id"][i]),
                    str(z["split"][i]),
                    int(z["lengths"][i]),
                    z["prompt_emb"][i].copy(),
                    z["step_emb"][a:b].copy(),
                )
            )
    recs.sort(key=lambda x: x[0])
    n = len(recs)
    lengths = np.array([r[4] for r in recs], dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    prompt_emb = np.stack([r[5] for r in recs], axis=0)
    step_emb = np.concatenate([r[6] for r in recs], axis=0)

    out_npz = out / "actprm_k1_extra_L27.npz"
    np.savez(
        out_npz,
        ids=np.array([r[1] for r in recs]),
        task_id=np.array([r[2] for r in recs]),
        split=np.array([r[3] for r in recs]),
        outcome_y=np.zeros(n, dtype=np.int64),
        first_error_step=np.full(n, -1, dtype=np.int64),
        lengths=lengths,
        offsets=offsets,
        prompt_emb=prompt_emb,
        step_emb=step_emb,
        step_is_error=np.zeros(int(offsets[-1]), dtype=np.int8),
    )
    print(f"Merged {out_npz}: {n} traces, {int(offsets[-1])} steps", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["splits", "embed", "merge_embed"], required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    if args.stage == "splits":
        stage_splits(cfg, args.out, args.smoke)
    elif args.stage == "embed":
        stage_embed(cfg, args.out, args.shard_idx, args.num_shards, args.smoke)
    else:
        stage_merge_embed(args.out)


if __name__ == "__main__":
    main()
