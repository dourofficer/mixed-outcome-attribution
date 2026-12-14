"""Stage 1: train shared-style LoRA adapter (pi_style) on balanced non-mixed ActPRM traces.

Supports single-GPU execution and multi-GPU synchronous training via torchrun (exact
all-reduce averaging of LoRA adapter gradients at every optimizer step).

Inputs
    config.resolved.yaml   resolved setup (actprm + qwen35_9b_lora_v1) and params

Outputs
    <out>/adapters/pi_style/adapter_style_best.pt    best val-NLL shared-style checkpoint
    <out>/adapters/pi_style/adapter_style_last.pt    final shared-style checkpoint
    <out>/adapters/pi_style/train_metrics_style.json training & val-NLL history
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import (
    EncodedTrace,
    build_actprm_stage1_and_pairs,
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


def init_distributed() -> tuple[int, int, int, torch.device]:
    """Initialize torch.distributed (gloo over loopback) if launched under torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        dist.init_process_group(backend="gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def broadcast_params_cpu(params: list[torch.nn.Parameter], world_size: int) -> None:
    """Broadcast initial LoRA parameters from rank 0 via a single packed CPU buffer."""
    if world_size <= 1 or not params:
        return
    flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in params], dim=0)
    dist.broadcast(flat, src=0)
    offset = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype))
        offset += n


def sync_gradients(params: list[torch.nn.Parameter], world_size: int) -> None:
    """Average LoRA gradients synchronously via one packed CPU gloo all_reduce."""
    if world_size <= 1:
        return
    grads = [p for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in grads], dim=0)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(float(world_size))
    offset = 0
    for p in grads:
        n = p.numel()
        p.grad.copy_(flat[offset : offset + n].view_as(p.grad).to(device=p.grad.device, dtype=p.grad.dtype))
        offset += n


@torch.no_grad()
def evaluate_val_nll_distributed(
    model: torch.nn.Module,
    val_encoded: list[EncodedTrace],
    device: torch.device,
    rank: int,
    world_size: int,
    chunk_size: int = 512,
) -> float:
    """Compute exact token-weighted validation NLL sharded across ranks."""
    model.eval()
    local_nll = 0.0
    local_toks = 0.0
    for idx in range(rank, len(val_encoded), world_size):
        enc = val_encoded[idx]
        ids = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
        labels = torch.tensor([enc.labels], dtype=torch.long, device=device)
        attn = torch.ones_like(ids)
        loss, n_valid = compute_masked_lm_loss(model, ids, labels, attn, chunk_size=chunk_size)
        if n_valid > 0:
            local_nll += float(loss.item()) * n_valid
            local_toks += float(n_valid)
    model.train()

    if world_size > 1:
        stats = torch.tensor([local_nll, local_toks], dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        local_nll = float(stats[0].item())
        local_toks = float(stats[1].item())
    return local_nll / max(1.0, local_toks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    rank, world_size, _, device = init_distributed()
    is_main = rank == 0

    try:
        cfg = yaml.safe_load(args.config.read_text())
        ds_list = cfg["setup"]["dataset"]
        actprm_setup = next(d["content"] for d in ds_list if d["id"] == "actprm_auto_outcome_k2_v1")
        model_setup = cfg["setup"]["model"]["content"]
        params = cfg["params"]

        seed = int(params["seed"])
        # Identical init seed on all ranks so LoRA weights start bitwise identical!
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        adapter_dir = args.out / "adapters" / "pi_style"
        if is_main:
            adapter_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        best_ckpt = adapter_dir / "adapter_style_best.pt"
        last_ckpt = adapter_dir / "adapter_style_last.pt"
        metrics_path = adapter_dir / "train_metrics_style.json"
        done_marker = adapter_dir / ".train_style.done"

        if done_marker.exists() and best_ckpt.is_file() and metrics_path.is_file():
            if is_main:
                print(f"[stage1/pi_style] already done -> {best_ckpt}, skipping")
            return 0

        t0 = time.time()
        all_rows = load_jsonl(Path(actprm_setup["splits_file"]))
        train_rows = [r for r in all_rows if r["split"] == "train_mc"]
        val_rows = [r for r in all_rows if r["split"] == "val"]

        stage1_rows, mixed_pairs = build_actprm_stage1_and_pairs(
            train_rows,
            n_stage1_pass_tasks=int(params.get("stage1_pass_tasks", 2500)),
            n_stage1_fail_tasks=int(params.get("stage1_fail_tasks", 2500)),
            seed=seed,
        )

        # Balanced validation subset for NLL checkpointing (128 pass + 128 fail)
        val_eval_n = int(params.get("val_nll_max_samples", 256))
        rng_val = np.random.default_rng(seed + 7)
        val_pos = [r for r in val_rows if int(r["outcome_y"]) == 1]
        val_neg = [r for r in val_rows if int(r["outcome_y"]) == 0]
        n_vp = min(len(val_pos), val_eval_n // 2)
        n_vn = min(len(val_neg), val_eval_n - n_vp)
        my_val_rows = [val_pos[int(i)] for i in sorted(rng_val.choice(len(val_pos), size=n_vp, replace=False))] + [
            val_neg[int(i)] for i in sorted(rng_val.choice(len(val_neg), size=n_vn, replace=False))
        ]

        if args.smoke:
            smoke_n = int(params.get("smoke_stage1_traces", 16))
            stage1_rows = stage1_rows[: smoke_n // 2] + stage1_rows[-(smoke_n - smoke_n // 2) :]
            my_val_rows = my_val_rows[: int(params.get("smoke_val_traces", 8))]

        model_path = model_setup["model_path"]
        max_seq_len = int(model_setup["max_seq_len"])
        lora_cfg = model_setup["lora"]
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

        if is_main:
            n_pos_s1 = sum(1 for r in stage1_rows if int(r["outcome_y"]) == 1)
            n_neg_s1 = len(stage1_rows) - n_pos_s1
            print(
                f"[stage1/pi_style] world_size={world_size}, train={len(stage1_rows)} "
                f"(pass={n_pos_s1}, fail={n_neg_s1}, disjoint from {len(mixed_pairs)} mixed pairs), "
                f"val={len(my_val_rows)}"
            )

        train_encoded = [
            format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True)
            for r in stage1_rows
        ]
        val_encoded = [
            format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True)
            for r in my_val_rows
        ]

        dtype = torch.bfloat16 if model_setup["dtype"] == "bfloat16" else torch.float16
        if is_main:
            print(f"[stage1/pi_style] loading {model_path} ({dtype}) on {world_size} GPU(s)...")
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
            adapter_names=("style",),
        )
        trainable_params = set_active_adapter(model, "style", trainable=True)
        # Ensure exact parameter broadcast from rank 0
        broadcast_params_cpu(trainable_params, world_size)

        global_grad_accum = int(params["stage1_grad_accum"]) if not args.smoke else int(params.get("smoke_grad_accum", 4))
        if global_grad_accum % world_size != 0:
            raise ValueError(f"stage1_grad_accum={global_grad_accum} must be divisible by world_size={world_size}")
        local_grad_accum = global_grad_accum // world_size

        lr = float(params["stage1_lr"])
        weight_decay = float(params["weight_decay"])
        max_grad_norm = float(params["max_grad_norm"])
        lm_chunk = int(params.get("lm_head_chunk_size", 512))

        if args.smoke:
            total_opt_steps = int(params.get("smoke_opt_steps", 4))
            eval_every = max(1, total_opt_steps // 2)
        else:
            epochs = int(params.get("stage1_epochs", 1))
            total_opt_steps = max(1, math.ceil(len(train_encoded) * epochs / global_grad_accum))
            eval_every = int(params.get("stage1_eval_every", 52))

        warmup_steps = max(1, int(round(total_opt_steps * float(params.get("warmup_ratio", 0.05)))))
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        val_nll_0 = evaluate_val_nll_distributed(
            model, val_encoded, device=device, rank=rank, world_size=world_size, chunk_size=lm_chunk
        )
        best_val_nll = val_nll_0
        best_step = 0
        history: list[dict] = [{"step": 0, "val_nll": val_nll_0, "train_loss": None, "lr": 0.0, "elapsed_s": time.time() - t0}]

        meta_common = {
            "stage": "stage1_pi_style",
            "n_train": len(train_encoded),
            "n_val_nll": len(val_encoded),
            "total_opt_steps": total_opt_steps,
            "global_grad_accum": global_grad_accum,
            "world_size": world_size,
            "lr": lr,
            "lora": lora_cfg,
        }
        if is_main:
            print(f"[stage1/pi_style] step 0 (base) val_nll={val_nll_0:.4f}")
            save_lora_adapter(model, "style", best_ckpt, metadata={**meta_common, "step": 0, "val_nll": val_nll_0})

        # Deterministic shared permutation across ranks; rank r consumes indices [r, r+W, ...]
        rng_order = np.random.default_rng(seed + 1001)
        global_order: list[int] = []
        global_ptr = 0

        def _next_batch_for_rank() -> list[EncodedTrace]:
            nonlocal global_order, global_ptr
            batch_indices: list[int] = []
            while len(batch_indices) < global_grad_accum:
                if global_ptr >= len(global_order):
                    global_order = rng_order.permutation(len(train_encoded)).tolist()
                    global_ptr = 0
                batch_indices.append(global_order[global_ptr])
                global_ptr += 1
            return [train_encoded[batch_indices[i]] for i in range(rank, global_grad_accum, world_size)]

        model.train()
        iterator = range(1, total_opt_steps + 1)
        if is_main:
            iterator = tqdm(iterator, desc="stage1 pi_style")
        for opt_step in iterator:
            mult = _cosine_lr_multiplier(opt_step - 1, total_opt_steps, warmup_steps)
            cur_lr = lr * mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            local_traces = _next_batch_for_rank()
            local_loss_sum = 0.0
            for enc in local_traces:
                ids = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
                labels = torch.tensor([enc.labels], dtype=torch.long, device=device)
                attn = torch.ones_like(ids)
                loss, _ = compute_masked_lm_loss(model, ids, labels, attn, chunk_size=lm_chunk)
                (loss / float(local_grad_accum)).backward()
                local_loss_sum += float(loss.item()) / float(local_grad_accum)

            sync_gradients(trainable_params, world_size)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()

            if world_size > 1:
                lt = torch.tensor([local_loss_sum], dtype=torch.float64)
                dist.all_reduce(lt, op=dist.ReduceOp.SUM)
                step_loss = float(lt.item()) / float(world_size)
            else:
                step_loss = local_loss_sum

            if is_main and hasattr(iterator, "set_postfix"):
                iterator.set_postfix(loss=f"{step_loss:.4f}", lr=f"{cur_lr:.2e}", best=f"{best_val_nll:.4f}@{best_step}")

            if opt_step % eval_every == 0 or opt_step == total_opt_steps:
                val_nll = evaluate_val_nll_distributed(
                    model, val_encoded, device=device, rank=rank, world_size=world_size, chunk_size=lm_chunk
                )
                elapsed = time.time() - t0
                if is_main:
                    print(
                        f"[stage1/pi_style] step {opt_step}/{total_opt_steps}: "
                        f"train_loss={step_loss:.4f}, val_nll={val_nll:.4f} "
                        f"(best={best_val_nll:.4f}@{best_step}, {elapsed:.1f}s)"
                    )
                    history.append(
                        {
                            "step": opt_step,
                            "val_nll": val_nll,
                            "train_loss": step_loss,
                            "lr": cur_lr,
                            "elapsed_s": elapsed,
                        }
                    )
                    if val_nll < best_val_nll:
                        best_val_nll = val_nll
                        best_step = opt_step
                        save_lora_adapter(
                            model,
                            "style",
                            best_ckpt,
                            metadata={**meta_common, "step": opt_step, "val_nll": val_nll},
                        )

        if is_main:
            save_lora_adapter(
                model,
                "style",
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
            print(f"[stage1/pi_style] finished in {summary['elapsed_s']:.1f}s -> best val_nll={best_val_nll:.4f} @ step {best_step}")

        if world_size > 1:
            dist.barrier()
        return 0
    finally:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    raise SystemExit(main())
