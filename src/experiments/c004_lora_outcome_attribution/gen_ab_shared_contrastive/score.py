"""Score all 4 frozen evaluation splits for Stage-2 arms of gen_ab_shared_contrastive.

For two-LoRA arms (shared_gen_ab, shared_gedi_sum, shared_gedi_min), runs dual-adapter
forward passes (A & B). For single-LoRA arm (shared_dpo_min), runs only adapter A and
reuses pre-cached Stage-1 pi_style eval log-probs as logp_b (halving scoring compute).

Outputs
    <out>/scores/<arm>/<dataset>_s<shard>.jsonl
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
    format_and_encode_trace,
    inject_lora,
    load_c004_eval_datasets,
    load_lora_adapter,
    score_trace_step_logprobs,
    set_active_adapter,
)

STAGE2_ARMS = ("shared_gen_ab", "shared_gedi_sum", "shared_gedi_min", "shared_dpo_min")


def load_style_eval_logps(style_score_dir: Path, ds_name: str) -> dict[str, list[float]]:
    """Load pre-cached pi_style step log-probs across all shards for one eval dataset."""
    shard_files = sorted(style_score_dir.glob(f"{ds_name}_s*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"Missing pi_style eval shards for {ds_name} in {style_score_dir}")
    out: dict[str, list[float]] = {}
    for sf in shard_files:
        with sf.open() as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[str(rec["id"])] = rec["logp_a"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=list(STAGE2_ARMS), required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    model_setup = cfg["setup"]["model"]["content"]
    params = cfg["params"]
    max_seq_len = int(model_setup["max_seq_len"])
    lora_cfg = model_setup["lora"]
    lm_chunk = int(params.get("lm_head_chunk_size", 512))
    smoke_eval_n = int(params.get("smoke_eval_traces", 16))
    is_single_lora = args.arm == "shared_dpo_min"

    score_dir = args.out / "scores" / args.arm
    score_dir.mkdir(parents=True, exist_ok=True)
    done_marker = score_dir / f".score_s{args.shard_idx}_of_{args.num_shards}.done"
    if done_marker.exists():
        print(f"[score {args.arm} s{args.shard_idx}/{args.num_shards}] already done, skipping")
        return 0

    datasets = load_c004_eval_datasets(
        cfg,
        smoke=args.smoke,
        smoke_eval_n=smoke_eval_n,
        actprm_val_max=int(params.get("actprm_val_score_max", 2000)),
        seed=int(params.get("eval_seed", 20261208)),
    )

    pending: dict[str, tuple[Path, list[dict]]] = {}
    for ds_name, rows in datasets.items():
        shard_rows = [r for idx, r in enumerate(rows) if idx % args.num_shards == args.shard_idx]
        shard_path = score_dir / f"{ds_name}_s{args.shard_idx}.jsonl"
        done_ids: set[str] = set()
        if shard_path.is_file():
            with shard_path.open() as f:
                for line in f:
                    if line.strip():
                        done_ids.add(json.loads(line)["id"])
        pending[ds_name] = (shard_path, [r for r in shard_rows if r["id"] not in done_ids])

    total_rem = sum(len(rem) for _, rem in pending.values())
    if total_rem == 0:
        done_marker.touch()
        print(f"[score {args.arm} s{args.shard_idx}/{args.num_shards}] all traces cached on disk")
        return 0

    style_eval_cache: dict[str, dict[str, list[float]]] = {}
    if is_single_lora:
        style_dir = args.out / "scores" / "pi_style"
        for ds_name in pending:
            style_eval_cache[ds_name] = load_style_eval_logps(style_dir, ds_name)

    t0 = time.time()
    model_path = model_setup["model_path"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if model_setup["dtype"] == "bfloat16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    print(f"[score {args.arm} s{args.shard_idx}/{args.num_shards}] loading {model_path} for {total_rem} traces...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map={"": device},
    )
    model.config.use_cache = False
    adapter_names = ("A",) if is_single_lora else ("A", "B")
    inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=0.0,
        adapter_names=adapter_names,
    )
    adapter_dir = args.out / "adapters" / args.arm
    load_lora_adapter(model, "A", adapter_dir / "adapter_A_best.pt")
    if not is_single_lora:
        load_lora_adapter(model, "B", adapter_dir / "adapter_B_best.pt")
    model.eval()

    for ds_name, (shard_path, rem_rows) in pending.items():
        if not rem_rows:
            continue
        pbar = tqdm(rem_rows, desc=f"score {args.arm} {ds_name} s{args.shard_idx}")
        with shard_path.open("a") as fout:
            for r in pbar:
                enc = format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=False)
                set_active_adapter(model, "A", trainable=False)
                logp_a, tok_lens = score_trace_step_logprobs(model, enc, device=device, chunk_size=lm_chunk)
                if is_single_lora:
                    logp_b_list = style_eval_cache[ds_name][str(r["id"])]
                else:
                    set_active_adapter(model, "B", trainable=False)
                    logp_b, _ = score_trace_step_logprobs(model, enc, device=device, chunk_size=lm_chunk)
                    logp_b_list = [round(float(x), 6) for x in logp_b]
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
                    "logp_a": [round(float(x), 6) for x in logp_a],
                    "logp_b": logp_b_list,
                    "step_tok_lens": [int(x) for x in tok_lens],
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()

    done_marker.touch()
    print(f"[score {args.arm} s{args.shard_idx}/{args.num_shards}] scored {total_rem} traces in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
