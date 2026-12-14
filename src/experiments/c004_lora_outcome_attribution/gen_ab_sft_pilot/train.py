"""Train one LoRA adapter (A for wins or B for losses) for a C004 gen_ab_sft_pilot arm.

Inputs
    config.resolved.yaml   resolved setup (actprm dataset + qwen35_9b_lora_v1 model) and params
    --arm                  one of mixed_within_task, pooled_matched, pooled_full
    --side                 A (outcome_y == 1) or B (outcome_y == 0)

Outputs
    <out>/adapters/<arm>/adapter_<side>_best.pt      best val-NLL LoRA adapter checkpoint
    <out>/adapters/<arm>/adapter_<side>_last.pt      final LoRA adapter checkpoint
    <out>/adapters/<arm>/train_metrics_<side>.json   training & val-NLL history and timing
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import (
    EncodedTrace,
    build_actprm_arm_splits,
    compute_masked_lm_loss,
    format_and_encode_trace,
    inject_lora,
    save_lora_adapter,
    set_active_adapter,
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_val_nll(
    model: torch.nn.Module,
    val_encoded: list[EncodedTrace],
    device: torch.device,
    chunk_size: int = 512,
) -> float:
    """Compute token-weighted validation NLL over solution tokens (zero step labels)."""
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for enc in val_encoded:
        ids = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
        labels = torch.tensor([enc.labels], dtype=torch.long, device=device)
        attn = torch.ones_like(ids)
        loss, n_valid = compute_masked_lm_loss(model, ids, labels, attn, chunk_size=chunk_size)
        if n_valid > 0:
            total_nll += float(loss.item()) * n_valid
            total_toks += n_valid
    model.train()
    return total_nll / float(max(1, total_toks))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=["mixed_within_task", "pooled_matched", "pooled_full"], required=True)
    parser.add_argument("--side", choices=["A", "B"], required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ds_list = cfg["setup"]["dataset"]
    actprm_setup = next(d["content"] for d in ds_list if d["id"] == "actprm_auto_outcome_k2_v1")
    model_setup = cfg["setup"]["model"]["content"]
    params = cfg["params"]

    seed = int(params["seed"])
    side_seed = seed + (101 if args.side == "A" else 202)
    random.seed(side_seed)
    np.random.seed(side_seed)
    torch.manual_seed(side_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(side_seed)

    adapter_dir = args.out / "adapters" / args.arm
    adapter_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = adapter_dir / f"adapter_{args.side}_best.pt"
    last_ckpt = adapter_dir / f"adapter_{args.side}_last.pt"
    metrics_path = adapter_dir / f"train_metrics_{args.side}.json"
    done_marker = adapter_dir / f".train_{args.side}.done"

    if done_marker.exists() and best_ckpt.is_file() and metrics_path.is_file():
        print(f"[{args.arm}/{args.side}] already done -> {best_ckpt}, skipping")
        return 0

    t0 = time.time()
    all_rows = load_jsonl(Path(actprm_setup["splits_file"]))
    train_rows = [r for r in all_rows if r["split"] == "train_mc"]
    val_rows = [r for r in all_rows if r["split"] == "val"]

    arms = build_actprm_arm_splits(train_rows, seed=seed)
    pos_rows, neg_rows = arms[args.arm]
    my_train_rows = pos_rows if args.side == "A" else neg_rows
    target_y = 1 if args.side == "A" else 0
    my_val_rows = [r for r in val_rows if int(r["outcome_y"]) == target_y]

    # Deterministic fixed validation subset for fast NLL checkpointing
    val_eval_n = int(params.get("val_nll_max_samples", 512))
    rng_val = np.random.default_rng(seed + 7)
    if len(my_val_rows) > val_eval_n:
        sel = sorted(rng_val.choice(len(my_val_rows), size=val_eval_n, replace=False).tolist())
        my_val_rows = [my_val_rows[i] for i in sel]

    if args.smoke:
        smoke_train = int(params.get("smoke_train_traces", 16))
        smoke_val = int(params.get("smoke_val_traces", 8))
        my_train_rows = my_train_rows[:smoke_train]
        my_val_rows = my_val_rows[:smoke_val]

    model_path = model_setup["model_path"]
    max_seq_len = int(model_setup["max_seq_len"])
    lora_cfg = model_setup["lora"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

    print(f"[{args.arm}/{args.side}] tokenizing {len(my_train_rows)} train + {len(my_val_rows)} val traces...")
    train_encoded = [
        format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True)
        for r in my_train_rows
    ]
    val_encoded = [
        format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True)
        for r in my_val_rows
    ]
    n_trunc = sum(1 for e in train_encoded if e.truncated)
    mean_len = float(np.mean([len(e.input_ids) for e in train_encoded]))
    print(f"[{args.arm}/{args.side}] tokenized: mean_len={mean_len:.1f}, truncated={n_trunc}/{len(train_encoded)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if model_setup["dtype"] == "bfloat16" else torch.float16
    print(f"[{args.arm}/{args.side}] loading {model_path} ({dtype}) on {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map={"": device},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    replaced, n_trainable = inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
        adapter_names=(args.side,),
    )
    trainable_params = set_active_adapter(model, args.side, trainable=True)
    print(f"[{args.arm}/{args.side}] injected LoRA into {len(replaced)} linear layers ({n_trainable:,} trainable params)")

    grad_accum = int(params["grad_accum_steps"]) if not args.smoke else int(params.get("smoke_grad_accum", 4))
    lr = float(params["lr"])
    weight_decay = float(params["weight_decay"])
    max_grad_norm = float(params["max_grad_norm"])
    lm_chunk = int(params.get("lm_head_chunk_size", 512))

    if args.smoke:
        total_opt_steps = int(params.get("smoke_opt_steps", 4))
        eval_every = max(1, total_opt_steps // 2)
    elif args.arm == "pooled_full":
        total_opt_steps = int(params["pooled_full_opt_steps"])
        eval_every = int(params["pooled_full_eval_every"])
    else:
        epochs = int(params["matched_epochs"])
        total_opt_steps = max(1, math.ceil(len(train_encoded) * epochs / grad_accum))
        eval_every = int(params["matched_eval_every"])

    warmup_steps = max(1, int(round(total_opt_steps * float(params.get("warmup_ratio", 0.05)))))
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    # Step-0 base validation NLL (adapter B=0 -> exact base model)
    val_nll_0 = evaluate_val_nll(model, val_encoded, device=device, chunk_size=lm_chunk)
    print(f"[{args.arm}/{args.side}] step 0 (base) val_nll={val_nll_0:.4f}")
    best_val_nll = val_nll_0
    best_step = 0
    history: list[dict] = [{"step": 0, "val_nll": val_nll_0, "train_loss": None, "lr": 0.0, "elapsed_s": time.time() - t0}]

    meta_common = {
        "arm": args.arm,
        "side": args.side,
        "n_train": len(train_encoded),
        "n_val_nll": len(val_encoded),
        "total_opt_steps": total_opt_steps,
        "grad_accum": grad_accum,
        "lora": lora_cfg,
    }
    save_lora_adapter(model, args.side, best_ckpt, metadata={**meta_common, "step": 0, "val_nll": val_nll_0})

    # Infinite shuffled index stream over train_encoded
    rng_order = np.random.default_rng(side_seed)
    order: list[int] = []
    ptr = 0

    def _next_trace() -> EncodedTrace:
        nonlocal order, ptr
        if ptr >= len(order):
            order = rng_order.permutation(len(train_encoded)).tolist()
            ptr = 0
        item = train_encoded[order[ptr]]
        ptr += 1
        return item

    model.train()
    pbar = tqdm(range(1, total_opt_steps + 1), desc=f"train {args.arm}/{args.side}")
    for opt_step in pbar:
        mult = _cosine_lr_multiplier(opt_step - 1, total_opt_steps, warmup_steps)
        cur_lr = lr * mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            enc = _next_trace()
            ids = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
            labels = torch.tensor([enc.labels], dtype=torch.long, device=device)
            attn = torch.ones_like(ids)
            loss, _ = compute_masked_lm_loss(model, ids, labels, attn, chunk_size=lm_chunk)
            (loss / float(grad_accum)).backward()
            accum_loss += float(loss.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        optimizer.step()
        pbar.set_postfix(loss=f"{accum_loss:.4f}", lr=f"{cur_lr:.2e}", best=f"{best_val_nll:.4f}@{best_step}")

        if opt_step % eval_every == 0 or opt_step == total_opt_steps:
            val_nll = evaluate_val_nll(model, val_encoded, device=device, chunk_size=lm_chunk)
            elapsed = time.time() - t0
            print(f"[{args.arm}/{args.side}] step {opt_step}/{total_opt_steps}: train_loss={accum_loss:.4f}, val_nll={val_nll:.4f} (best={best_val_nll:.4f}@{best_step}, {elapsed:.1f}s)")
            history.append(
                {
                    "step": opt_step,
                    "val_nll": val_nll,
                    "train_loss": accum_loss,
                    "lr": cur_lr,
                    "elapsed_s": elapsed,
                }
            )
            if val_nll < best_val_nll:
                best_val_nll = val_nll
                best_step = opt_step
                save_lora_adapter(
                    model,
                    args.side,
                    best_ckpt,
                    metadata={**meta_common, "step": opt_step, "val_nll": val_nll},
                )

    save_lora_adapter(
        model,
        args.side,
        last_ckpt,
        metadata={**meta_common, "step": total_opt_steps, "val_nll": history[-1]["val_nll"]},
    )

    summary = {
        **meta_common,
        "best_step": best_step,
        "best_val_nll": best_val_nll,
        "base_val_nll": val_nll_0,
        "final_val_nll": history[-1]["val_nll"],
        "n_lora_layers": len(replaced),
        "n_trainable_params": n_trainable,
        "elapsed_s": time.time() - t0,
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    done_marker.touch()
    print(f"[{args.arm}/{args.side}] finished in {summary['elapsed_s']:.1f}s -> best val_nll={best_val_nll:.4f} @ step {best_step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
