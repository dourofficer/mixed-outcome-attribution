"""Pre-cache Stage-1 pi_style per-step log-probs on mixed train/val pairs and all 4 eval splits.

Doing this once after Stage 1 serves three purposes at zero redundant compute:
1. Provides frozen reference step log-probs for Stage-2 Arm 4 (shared_dpo_min) during training.
2. Provides logp_b (= logp_style) during Stage-2 Arm 4 evaluation (halving its scoring cost).
3. Provides a 0-step pi_style single-adapter sanity baseline on all 4 evaluation benchmarks.

Outputs
    <out>/cache/pi_style_pairs_s<shard>.jsonl           per-trace step_logps for train+val mixed pairs
    <out>/scores/pi_style/<dataset>_s<shard>.jsonl      per-trace step logp_a=logp_b=logp_style on eval sets
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import (
    build_actprm_stage1_and_pairs,
    build_val_mixed_pairs,
    format_and_encode_trace,
    inject_lora,
    load_c004_eval_datasets,
    load_lora_adapter,
    score_trace_step_logprobs,
    set_active_adapter,
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    model_setup = cfg["setup"]["model"]["content"]
    params = cfg["params"]
    seed = int(params["seed"])
    max_seq_len = int(model_setup["max_seq_len"])
    lora_cfg = model_setup["lora"]
    lm_chunk = int(params.get("lm_head_chunk_size", 512))

    cache_dir = args.out / "cache"
    score_dir = args.out / "scores" / "pi_style"
    cache_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)
    done_marker = cache_dir / f".cache_style_s{args.shard_idx}_of_{args.num_shards}.done"
    if done_marker.exists():
        print(f"[cache_style s{args.shard_idx}/{args.num_shards}] already done, skipping")
        return 0

    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    actprm_rows = load_jsonl(Path(by_id["actprm_auto_outcome_k2_v1"]["splits_file"]))
    train_rows = [r for r in actprm_rows if r["split"] == "train_mc"]
    val_rows = [r for r in actprm_rows if r["split"] == "val"]

    _, mixed_pairs = build_actprm_stage1_and_pairs(
        train_rows,
        n_stage1_pass_tasks=int(params.get("stage1_pass_tasks", 2500)),
        n_stage1_fail_tasks=int(params.get("stage1_fail_tasks", 2500)),
        seed=seed,
    )
    val_pairs = build_val_mixed_pairs(
        val_rows,
        max_pairs=int(params.get("contrastive_val_pairs", 128)),
        seed=seed,
    )
    if args.smoke:
        mixed_pairs = mixed_pairs[: int(params.get("smoke_stage2_pairs", 8))]
        val_pairs = val_pairs[: int(params.get("smoke_val_pairs", 4))]

    # Collect unique traces from train + val mixed pairs (deterministic order by id)
    pair_trace_by_id: dict[str, dict] = {}
    for p, n in mixed_pairs + val_pairs:
        pair_trace_by_id[str(p["id"])] = p
        pair_trace_by_id[str(n["id"])] = n
    pair_traces = [pair_trace_by_id[k] for k in sorted(pair_trace_by_id.keys())]

    eval_datasets = load_c004_eval_datasets(
        cfg,
        smoke=args.smoke,
        smoke_eval_n=int(params.get("smoke_eval_traces", 16)),
        actprm_val_max=int(params.get("actprm_val_score_max", 2000)),
        seed=int(params.get("eval_seed", 20261208)),
    )

    # Resume support: inspect already-cached ids per output file
    pair_cache_path = cache_dir / f"pi_style_pairs_s{args.shard_idx}.jsonl"
    done_pair_ids: set[str] = set()
    if pair_cache_path.is_file():
        with pair_cache_path.open() as f:
            for line in f:
                if line.strip():
                    done_pair_ids.add(json.loads(line)["id"])
    pair_shard = [r for i, r in enumerate(pair_traces) if i % args.num_shards == args.shard_idx and r["id"] not in done_pair_ids]

    eval_pending: dict[str, tuple[Path, list[dict]]] = {}
    for ds_name, rows in eval_datasets.items():
        shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]
        shard_path = score_dir / f"{ds_name}_s{args.shard_idx}.jsonl"
        done_ids: set[str] = set()
        if shard_path.is_file():
            with shard_path.open() as f:
                for line in f:
                    if line.strip():
                        done_ids.add(json.loads(line)["id"])
        eval_pending[ds_name] = (shard_path, [r for r in shard_rows if r["id"] not in done_ids])

    total_rem = len(pair_shard) + sum(len(rem) for _, rem in eval_pending.values())
    if total_rem == 0:
        done_marker.touch()
        print(f"[cache_style s{args.shard_idx}/{args.num_shards}] all traces cached")
        return 0

    t0 = time.time()
    model_path = model_setup["model_path"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if model_setup["dtype"] == "bfloat16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    print(f"[cache_style s{args.shard_idx}/{args.num_shards}] loading {model_path} for {total_rem} traces...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map={"": device},
    )
    model.config.use_cache = False
    inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=0.0,
        adapter_names=("style",),
    )
    load_lora_adapter(model, "style", args.out / "adapters" / "pi_style" / "adapter_style_best.pt")
    set_active_adapter(model, "style", trainable=False)
    model.eval()

    # 1. Cache train+val mixed pairs with append_eos=True (exact match to Stage-2 contrastive training)
    if pair_shard:
        with pair_cache_path.open("a") as fout:
            for r in tqdm(pair_shard, desc=f"cache_style pairs s{args.shard_idx}"):
                enc = format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True)
                logp, tok_lens = score_trace_step_logprobs(model, enc, device=device, chunk_size=lm_chunk)
                rec = {
                    "id": r["id"],
                    "task_id": r["task_id"],
                    "outcome_y": int(r["outcome_y"]),
                    "num_steps": int(r["num_steps"]),
                    "truncated": bool(enc.truncated),
                    "logp_style": [round(float(x), 6) for x in logp],
                    "step_tok_lens": [int(x) for x in tok_lens],
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()

    # 2. Score all 4 eval datasets with append_eos=False (exact match to score.py & pilot)
    for ds_name, (shard_path, rem_rows) in eval_pending.items():
        if not rem_rows:
            continue
        with shard_path.open("a") as fout:
            for r in tqdm(rem_rows, desc=f"cache_style {ds_name} s{args.shard_idx}"):
                enc = format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=False)
                logp, tok_lens = score_trace_step_logprobs(model, enc, device=device, chunk_size=lm_chunk)
                vals = [round(float(x), 6) for x in logp]
                rec = {
                    "id": r["id"],
                    "task_id": r["task_id"],
                    "subset": r.get("subset", "math"),
                    "outcome_y": int(r["outcome_y"]),
                    "task_pass_rate": float(r.get("task_pass_rate", 0.0)),
                    "has_error": bool(r["has_error"]),
                    "first_error_step": int(r["first_error_step"]),
                    "num_steps": int(r["num_steps"]),
                    "truncated": bool(enc.truncated),
                    "logp_a": vals,
                    "logp_b": vals,
                    "step_tok_lens": [int(x) for x in tok_lens],
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()

    done_marker.touch()
    print(f"[cache_style s{args.shard_idx}/{args.num_shards}] finished {total_rem} traces in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
