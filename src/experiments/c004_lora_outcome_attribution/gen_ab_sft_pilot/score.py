"""Score validation, in-domain test, and OOD test traces with dual-adapter (LoRA-A / LoRA-B) Qwen3.5-9B.

Inputs
    config.resolved.yaml                        resolved setup and params
    <out>/adapters/<arm>/adapter_{A,B}_best.pt  trained LoRA-A and LoRA-B checkpoints
    --arm                                       arm name
    --shard-idx, --num-shards                   data-parallel GPU shard indices

Outputs
    <out>/scores/<arm>/<dataset>_s<shard>.jsonl per-trace cached step logp_a, logp_b, step_tok_lens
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
    load_lora_adapter,
    score_trace_step_logprobs,
    set_active_adapter,
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_eval_datasets(
    cfg: dict,
    smoke: bool,
    smoke_eval_n: int,
    actprm_val_max: int = 0,
    seed: int = 20261208,
) -> dict[str, list[dict]]:
    """Load the 4 evaluation splits (actprm_val, actprm_test, prm800k_test, processbench_test)."""
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    actprm_rows = load_jsonl(Path(by_id["actprm_auto_outcome_k2_v1"]["splits_file"]))
    prm800k_rows = load_jsonl(Path(by_id["prm800k_auto_outcome_1500x8_v1"]["splits_file"]))
    pb_rows = load_jsonl(Path(by_id["processbench_v1"]["splits_file"]))

    val_rows = [r for r in actprm_rows if r["split"] == "val"]
    if not smoke and actprm_val_max > 0 and len(val_rows) > actprm_val_max:
        import numpy as np

        rng = np.random.default_rng(seed + 99)
        pos_v = [r for r in val_rows if int(r["outcome_y"]) == 1]
        neg_v = [r for r in val_rows if int(r["outcome_y"]) == 0]
        n_pos = min(len(pos_v), actprm_val_max // 2)
        n_neg = min(len(neg_v), actprm_val_max - n_pos)
        pos_sel = [pos_v[int(i)] for i in sorted(rng.choice(len(pos_v), size=n_pos, replace=False))]
        neg_sel = [neg_v[int(i)] for i in sorted(rng.choice(len(neg_v), size=n_neg, replace=False))]
        val_rows = pos_sel + neg_sel

    datasets = {
        "actprm_val": val_rows,
        "actprm_test": [r for r in actprm_rows if r["split"] == "test"],
        "prm800k_test": [r for r in prm800k_rows if r["split"] == "test"],
        "processbench_test": pb_rows,
    }
    if smoke:
        # Ensure smoke eval contains both pass/fail and multiple ProcessBench subsets
        for name, rows in list(datasets.items()):
            if name == "processbench_test":
                chosen = []
                for sub in ("gsm8k", "math", "olympiadbench", "omnimath"):
                    s_err = [r for r in rows if r["subset"] == sub and r["has_error"]][:2]
                    s_cor = [r for r in rows if r["subset"] == sub and not r["has_error"]][:2]
                    chosen.extend(s_err + s_cor)
                datasets[name] = chosen
            else:
                pos = [r for r in rows if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
                neg = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0][
                    : smoke_eval_n // 2
                ]
                datasets[name] = pos + neg
    return datasets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=["mixed_within_task", "pooled_matched", "pooled_full"], required=True)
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

    score_dir = args.out / "scores" / args.arm
    score_dir.mkdir(parents=True, exist_ok=True)
    done_marker = score_dir / f".score_s{args.shard_idx}_of_{args.num_shards}.done"
    if done_marker.exists():
        print(f"[score {args.arm} s{args.shard_idx}/{args.num_shards}] already done, skipping")
        return 0

    datasets = load_eval_datasets(
        cfg,
        smoke=args.smoke,
        smoke_eval_n=smoke_eval_n,
        actprm_val_max=int(params.get("actprm_val_score_max", 0)),
        seed=int(params.get("seed", 20261208)),
    )

    # Check if all shards already complete on disk before loading model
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
        rem = [r for r in shard_rows if r["id"] not in done_ids]
        pending[ds_name] = (shard_path, rem)

    total_rem = sum(len(rem) for _, rem in pending.values())
    if total_rem == 0:
        done_marker.touch()
        print(f"[score {args.arm} s{args.shard_idx}/{args.num_shards}] all traces cached on disk")
        return 0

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
    inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=0.0,
        adapter_names=("A", "B"),
    )
    adapter_dir = args.out / "adapters" / args.arm
    load_lora_adapter(model, "A", adapter_dir / "adapter_A_best.pt")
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
                set_active_adapter(model, "B", trainable=False)
                logp_b, _ = score_trace_step_logprobs(model, enc, device=device, chunk_size=lm_chunk)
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
                    "logp_b": [round(float(x), 6) for x in logp_b],
                    "step_tok_lens": [int(x) for x in tok_lens],
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()

    done_marker.touch()
    print(f"[score {args.arm} s{args.shard_idx}/{args.num_shards}] scored {total_rem} traces in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
