"""Stage 2 Arm 1 (shared_gen_ab): pure generative SFT branching from Stage-1 pi_style.

Initializes LoRA-A (wins) and LoRA-B (losses) from identical pi_style_best.pt weights
so ell_t == 0 at step 0, then fine-tunes each side on the 1,647 I_mix traces.

Inputs
    config.resolved.yaml
    <out>/adapters/pi_style/adapter_style_best.pt
    --side A | B

Outputs
    <out>/adapters/shared_gen_ab/adapter_<side>_best.pt
    <out>/adapters/shared_gen_ab/adapter_<side>_last.pt
    <out>/adapters/shared_gen_ab/train_metrics_<side>.json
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
    build_actprm_stage1_and_pairs,
    compute_masked_lm_loss,
    format_and_encode_trace,
    inject_lora,
    load_lora_adapter,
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
    parser.add_argument("--side", choices=["A", "B"], required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ds_list = cfg["setup"]["dataset"]
    actprm_setup = next(d["content"] for d in ds_list if d["id"] == "actprm_auto_outcome_k2_v1")
    model_setup = cfg["setup"]["model"]["content"]
    params = cfg["params"]

    seed = int(params["seed"])
    # Identical pair order seed so A and B see paired tasks in matched order!
    side_seed = seed + 303
    random.seed(side_seed)
    np.random.seed(side_seed)
    torch.manual_seed(side_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(side_seed)

    arm = "shared_gen_ab"
    adapter_dir = args.out / "adapters" / arm
    adapter_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = adapter_dir / f"adapter_{args.side}_best.pt"
    last_ckpt = adapter_dir / f"adapter_{args.side}_last.pt"
    metrics_path = adapter_dir / f"train_metrics_{args.side}.json"
    done_marker = adapter_dir / f".train_{args.side}.done"

    if done_marker.exists() and best_ckpt.is_file() and metrics_path.is_file():
        print(f"[{arm}/{args.side}] already done -> {best_ckpt}, skipping")
        return 0

    style_ckpt = args.out / "adapters" / "pi_style" / "adapter_style_best.pt"
    if not style_ckpt.is_file():
        raise FileNotFoundError(f"Missing Stage-1 checkpoint: {style_ckpt}")

    t0 = time.time()
    all_rows = load_jsonl(Path(actprm_setup["splits_file"]))
    train_rows = [r for r in all_rows if r["split"] == "train_mc"]
    val_rows = [r for r in all_rows if r["split"] == "val"]

    _, mixed_pairs = build_actprm_stage1_and_pairs(
        train_rows,
        n_stage1_pass_tasks=int(params.get("stage1_pass_tasks", 2500)),
        n_stage1_fail_tasks=int(params.get("stage1_fail_tasks", 2500)),
        seed=seed,
    )
    my_train_rows = [p if args.side == "A" else n for p, n in mixed_pairs]
    target_y = 1 if args.side == "A" else 0
    my_val_rows = [r for r in val_rows if int(r["outcome_y"]) == target_y]

    val_eval_n = int(params.get("val_nll_max_samples", 256))
    rng_val = np.random.default_rng(seed + 7)
    if len(my_val_rows) > val_eval_n:
        sel = sorted(rng_val.choice(len(my_val_rows), size=val_eval_n, replace=False).tolist())
        my_val_rows = [my_val_rows[i] for i in sel]

    if args.smoke:
        my_train_rows = my_train_rows[: int(params.get("smoke_stage2_pairs", 8))]
        my_val_rows = my_val_rows[: int(params.get("smoke_val_traces", 8))]

    model_path = model_setup["model_path"]
    max_seq_len = int(model_setup["max_seq_len"])
    lora_cfg = model_setup["lora"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

    train_encoded = [
        format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True)
        for r in my_train_rows
    ]
    val_encoded = [
        format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True)
        for r in my_val_rows
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if model_setup["dtype"] == "bfloat16" else torch.float16
    print(f"[{arm}/{args.side}] loading {model_path} and initializing from {style_ckpt}...")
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
    load_lora_adapter(model, args.side, style_ckpt)
    trainable_params = set_active_adapter(model, args.side, trainable=True)

    grad_accum = int(params["stage2_sft_grad_accum"]) if not args.smoke else int(params.get("smoke_grad_accum", 4))
    lr = float(params["stage2_sft_lr"])
    weight_decay = float(params["weight_decay"])
    max_grad_norm = float(params["max_grad_norm"])
    lm_chunk = int(params.get("lm_head_chunk_size", 512))

    if args.smoke:
        total_opt_steps = int(params.get("smoke_opt_steps", 4))
        eval_every = max(1, total_opt_steps // 2)
    else:
        epochs = int(params.get("stage2_sft_epochs", 2))
        total_opt_steps = max(1, math.ceil(len(train_encoded) * epochs / grad_accum))
        eval_every = int(params.get("stage2_sft_eval_every", 25))

    warmup_steps = max(1, int(round(total_opt_steps * float(params.get("warmup_ratio", 0.05)))))
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    val_nll_0 = evaluate_val_nll(model, val_encoded, device=device, chunk_size=lm_chunk)
    print(f"[{arm}/{args.side}] step 0 (pi_style init) val_nll={val_nll_0:.4f}")
    best_val_nll = float("inf")
    best_step = -1
    history: list[dict] = [{"step": 0, "val_nll": val_nll_0, "train_loss": None, "lr": 0.0, "elapsed_s": time.time() - t0}]

    meta_common = {
        "arm": arm,
        "side": args.side,
        "init_ckpt": str(style_ckpt),
        "n_train": len(train_encoded),
        "n_val_nll": len(val_encoded),
        "total_opt_steps": total_opt_steps,
        "grad_accum": grad_accum,
        "lr": lr,
        "lora": lora_cfg,
    }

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
    pbar = tqdm(range(1, total_opt_steps + 1), desc=f"train {arm}/{args.side}")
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
            print(
                f"[{arm}/{args.side}] step {opt_step}/{total_opt_steps}: "
                f"train_loss={accum_loss:.4f}, val_nll={val_nll:.4f} (best={best_val_nll:.4f}@{best_step}, {elapsed:.1f}s)"
            )
            history.append(
                {
                    "step": opt_step,
                    "val_nll": val_nll,
                    "train_loss": accum_loss,
                    "lr": cur_lr,
                    "elapsed_s": elapsed,
                }
            )
            # Select strictly among trained checkpoints (step >= 1) to prevent trivial pi_style copy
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
        "init_val_nll": val_nll_0,
        "final_val_nll": history[-1]["val_nll"],
        "n_lora_layers": len(replaced),
        "n_trainable_params": n_trainable,
        "elapsed_s": time.time() - t0,
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    done_marker.touch()
    print(f"[{arm}/{args.side}] finished in {summary['elapsed_s']:.1f}s -> best val_nll={best_val_nll:.4f} @ step {best_step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
