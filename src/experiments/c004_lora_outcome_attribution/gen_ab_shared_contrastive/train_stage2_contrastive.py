"""Stage 2 Arms 2-4: within-task contrastive LoRA training from Stage-1 pi_style.

Supports three arms on the 1,647 ActPRM I_mix pairs using exact 2-phase single-trace
gradient accumulation (LoRA dropout=0.0, bitwise-equivalent to joint-graph backprop at
single-trace peak VRAM):
    shared_gedi_sum   Two-LoRA GeDi (A & B from pi_style): NLL + sum-pooled Bradley-Terry
    shared_gedi_min   Two-LoRA GeDi (A & B from pi_style): NLL + PURE soft-min Bradley-Terry
    shared_dpo_min    Single-LoRA Implicit PRM / DPO (A from pi_style, frozen ref = pi_style):
                      PURE soft-min DPO + gentle RPO NLL anchor on tau^+ (supports 2-GPU sync)

Checkpoint selection uses strictly held-out ActPRM val mixed-pair contrastive loss
(binary outcome_y only, zero step labels).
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
    build_val_mixed_pairs,
    compute_trace_step_logprobs_and_nll,
    format_and_encode_trace,
    inject_lora,
    load_lora_adapter,
    pairwise_contrastive_loss,
    save_lora_adapter,
    set_active_adapter,
)

CONTRASTIVE_ARMS = ("shared_gedi_sum", "shared_gedi_min", "shared_dpo_min")


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_cached_style_logps(cache_dir: Path) -> dict[str, torch.Tensor]:
    """Load pre-cached Stage-1 pi_style step log-probs for train/val mixed pairs."""
    files = sorted(cache_dir.glob("pi_style_pairs_s*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No pi_style_pairs_s*.jsonl files found in {cache_dir}")
    out: dict[str, torch.Tensor] = {}
    for fp in files:
        with fp.open() as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[str(rec["id"])] = torch.tensor(rec["logp_style"], dtype=torch.float32)
    return out


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def init_distributed() -> tuple[int, int, int, torch.device]:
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


def accumulate_pair_gradients_two_phase(
    model: torch.nn.Module,
    enc_pos: EncodedTrace,
    enc_neg: EncodedTrace,
    arm: str,
    device: torch.device,
    chunk_size: int = 512,
    beta: float = 0.05,
    kappa: float = 0.5,
    gedi_lambda: float = 0.5,
    dpo_nll_weight: float = 0.1,
    grad_scale: float = 1.0,
    ref_pos_logps: torch.Tensor | None = None,
    ref_neg_logps: torch.Tensor | None = None,
) -> dict[str, float]:
    """Exact 2-phase single-trace gradient accumulation for one within-task pair (tau^+, tau^-).

    Phase A (no_grad): compute step log-prob vectors a^+, b^+, a^-, b^-.
    Phase B (tiny 1D autograd): differentiate pairwise_contrastive_loss w.r.t. step vectors.
    Phase C (independent single-trace fwd+bwd): backprop linear step weights + NLL anchor.
    Requires LoRA dropout=0.0 so Phase A and Phase C forward passes are identical.
    """
    is_gedi = arm in ("shared_gedi_sum", "shared_gedi_min")
    pool_mode = "sum" if arm == "shared_gedi_sum" else "soft_min"

    # Phase A: detached step log-probs
    with torch.no_grad():
        set_active_adapter(model, "A", trainable=False)
        a_pos, _, _ = compute_trace_step_logprobs_and_nll(model, enc_pos, device=device, chunk_size=chunk_size)
        a_neg, _, _ = compute_trace_step_logprobs_and_nll(model, enc_neg, device=device, chunk_size=chunk_size)
        if is_gedi:
            set_active_adapter(model, "B", trainable=False)
            b_pos, _, _ = compute_trace_step_logprobs_and_nll(model, enc_pos, device=device, chunk_size=chunk_size)
            b_neg, _, _ = compute_trace_step_logprobs_and_nll(model, enc_neg, device=device, chunk_size=chunk_size)
        else:
            if ref_pos_logps is None or ref_neg_logps is None:
                raise ValueError("shared_dpo_min requires pre-cached ref_pos_logps and ref_neg_logps")
            b_pos = ref_pos_logps.to(device=device, dtype=torch.float32)
            b_neg = ref_neg_logps.to(device=device, dtype=torch.float32)

    # Phase B: exact partial derivatives w.r.t. step log-prob vectors
    a_pos_v = a_pos.detach().clone().requires_grad_(True)
    a_neg_v = a_neg.detach().clone().requires_grad_(True)
    if is_gedi:
        b_pos_v = b_pos.detach().clone().requires_grad_(True)
        b_neg_v = b_neg.detach().clone().requires_grad_(True)
    else:
        b_pos_v = b_pos.detach()
        b_neg_v = b_neg.detach()

    c_loss, raw_margin, d_pos, d_neg = pairwise_contrastive_loss(
        a_pos_v,
        b_pos_v,
        a_neg_v,
        b_neg_v,
        mode=pool_mode,
        beta=beta,
        kappa=kappa,
    )
    c_weight = float(gedi_lambda) if is_gedi else 1.0
    (float(grad_scale) * c_weight * c_loss).backward()

    g_a_pos = a_pos_v.grad.detach()
    g_a_neg = a_neg_v.grad.detach()
    g_b_pos = b_pos_v.grad.detach() if is_gedi else None
    g_b_neg = b_neg_v.grad.detach() if is_gedi else None

    # Phase C: single-trace fwd+bwd passes (only one computation graph in VRAM at a time)
    set_active_adapter(model, "A", trainable=True)
    step_lp, mean_nll_pos, _ = compute_trace_step_logprobs_and_nll(model, enc_pos, device=device, chunk_size=chunk_size)
    nll_w_pos = (1.0 - float(gedi_lambda)) * 0.5 if is_gedi else float(dpo_nll_weight)
    obj_a_pos = (step_lp * g_a_pos).sum() + (float(grad_scale) * nll_w_pos) * mean_nll_pos
    obj_a_pos.backward()
    nll_pos_val = float(mean_nll_pos.item())

    step_lp, _, _ = compute_trace_step_logprobs_and_nll(model, enc_neg, device=device, chunk_size=chunk_size)
    obj_a_neg = (step_lp * g_a_neg).sum()
    obj_a_neg.backward()

    nll_neg_val = 0.0
    if is_gedi:
        assert g_b_pos is not None and g_b_neg is not None
        set_active_adapter(model, "B", trainable=True)
        step_lp, _, _ = compute_trace_step_logprobs_and_nll(model, enc_pos, device=device, chunk_size=chunk_size)
        obj_b_pos = (step_lp * g_b_pos).sum()
        obj_b_pos.backward()

        step_lp, mean_nll_neg, _ = compute_trace_step_logprobs_and_nll(model, enc_neg, device=device, chunk_size=chunk_size)
        nll_w_neg = (1.0 - float(gedi_lambda)) * 0.5
        obj_b_neg = (step_lp * g_b_neg).sum() + (float(grad_scale) * nll_w_neg) * mean_nll_neg
        obj_b_neg.backward()
        nll_neg_val = float(mean_nll_neg.item())

    total_loss = (
        c_weight * float(c_loss.item())
        + ((1.0 - float(gedi_lambda)) * 0.5 * (nll_pos_val + nll_neg_val) if is_gedi else float(dpo_nll_weight) * nll_pos_val)
    )
    return {
        "total_loss": total_loss,
        "contrast_loss": float(c_loss.item()),
        "raw_margin": float(raw_margin.item()),
        "delta_pos": float(d_pos.item()),
        "delta_neg": float(d_neg.item()),
        "nll_pos": nll_pos_val,
        "nll_neg": nll_neg_val,
    }


@torch.no_grad()
def evaluate_val_pairs_distributed(
    model: torch.nn.Module,
    val_pairs_enc: list[tuple[EncodedTrace, EncodedTrace, str, str]],
    arm: str,
    device: torch.device,
    rank: int,
    world_size: int,
    chunk_size: int = 512,
    beta: float = 0.05,
    kappa: float = 0.5,
    ref_cache: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Evaluate contrastive loss, pairwise accuracy, and raw margin on held-out val mixed pairs."""
    model.eval()
    is_gedi = arm in ("shared_gedi_sum", "shared_gedi_min")
    pool_mode = "sum" if arm == "shared_gedi_sum" else "soft_min"

    sum_loss = 0.0
    sum_acc = 0.0
    sum_margin = 0.0
    sum_nll_pos = 0.0
    sum_nll_neg = 0.0
    count = 0.0

    for idx in range(rank, len(val_pairs_enc), world_size):
        enc_p, enc_n, id_p, id_n = val_pairs_enc[idx]
        set_active_adapter(model, "A", trainable=False)
        a_pos, nll_p, _ = compute_trace_step_logprobs_and_nll(model, enc_p, device=device, chunk_size=chunk_size)
        a_neg, _, _ = compute_trace_step_logprobs_and_nll(model, enc_n, device=device, chunk_size=chunk_size)
        if is_gedi:
            set_active_adapter(model, "B", trainable=False)
            b_pos, _, _ = compute_trace_step_logprobs_and_nll(model, enc_p, device=device, chunk_size=chunk_size)
            b_neg, nll_n, _ = compute_trace_step_logprobs_and_nll(model, enc_n, device=device, chunk_size=chunk_size)
            sum_nll_neg += float(nll_n.item())
        else:
            assert ref_cache is not None
            b_pos = ref_cache[id_p].to(device=device, dtype=torch.float32)
            b_neg = ref_cache[id_n].to(device=device, dtype=torch.float32)

        c_loss, raw_margin, _, _ = pairwise_contrastive_loss(
            a_pos, b_pos, a_neg, b_neg, mode=pool_mode, beta=beta, kappa=kappa
        )
        sum_loss += float(c_loss.item())
        sum_margin += float(raw_margin.item())
        sum_acc += 1.0 if float(raw_margin.item()) > 0.0 else (0.5 if float(raw_margin.item()) == 0.0 else 0.0)
        sum_nll_pos += float(nll_p.item())
        count += 1.0

    model.train()
    if world_size > 1:
        vec = torch.tensor([sum_loss, sum_acc, sum_margin, sum_nll_pos, sum_nll_neg, count], dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        sum_loss, sum_acc, sum_margin, sum_nll_pos, sum_nll_neg, count = [float(x) for x in vec.tolist()]

    denom = max(1.0, count)
    return {
        "val_contrast_loss": sum_loss / denom,
        "val_pair_acc": sum_acc / denom,
        "val_raw_margin": sum_margin / denom,
        "val_nll_pos": sum_nll_pos / denom,
        "val_nll_neg": sum_nll_neg / denom if is_gedi else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=list(CONTRASTIVE_ARMS), required=True)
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
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        is_gedi = args.arm in ("shared_gedi_sum", "shared_gedi_min")
        adapter_dir = args.out / "adapters" / args.arm
        if is_main:
            adapter_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        best_a = adapter_dir / "adapter_A_best.pt"
        best_b = adapter_dir / "adapter_B_best.pt"
        last_a = adapter_dir / "adapter_A_last.pt"
        last_b = adapter_dir / "adapter_B_last.pt"
        metrics_path = adapter_dir / "train_metrics.json"
        done_marker = adapter_dir / ".train.done"

        if done_marker.exists() and best_a.is_file() and (not is_gedi or best_b.is_file()) and metrics_path.is_file():
            if is_main:
                print(f"[{args.arm}] already done -> {adapter_dir}, skipping")
            return 0

        style_ckpt = args.out / "adapters" / "pi_style" / "adapter_style_best.pt"
        if not style_ckpt.is_file():
            raise FileNotFoundError(f"Missing Stage-1 checkpoint: {style_ckpt}")

        ref_cache: dict[str, torch.Tensor] | None = None
        if not is_gedi:
            ref_cache = load_cached_style_logps(args.out / "cache")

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
        val_pairs = build_val_mixed_pairs(
            val_rows,
            max_pairs=int(params.get("contrastive_val_pairs", 128)),
            seed=seed,
        )

        if args.smoke:
            mixed_pairs = mixed_pairs[: int(params.get("smoke_stage2_pairs", 8))]
            val_pairs = val_pairs[: int(params.get("smoke_val_pairs", 4))]

        model_path = model_setup["model_path"]
        max_seq_len = int(model_setup["max_seq_len"])
        lora_cfg = model_setup["lora"]
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

        if is_main:
            print(f"[{args.arm}] world_size={world_size}, train_pairs={len(mixed_pairs)}, val_pairs={len(val_pairs)}")

        train_pairs_enc: list[tuple[EncodedTrace, EncodedTrace, str, str]] = [
            (
                format_and_encode_trace(p["prompt"], p["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True),
                format_and_encode_trace(n["prompt"], n["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True),
                str(p["id"]),
                str(n["id"]),
            )
            for p, n in mixed_pairs
        ]
        val_pairs_enc: list[tuple[EncodedTrace, EncodedTrace, str, str]] = [
            (
                format_and_encode_trace(p["prompt"], p["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True),
                format_and_encode_trace(n["prompt"], n["steps"], tokenizer, max_seq_len=max_seq_len, append_eos=True),
                str(p["id"]),
                str(n["id"]),
            )
            for p, n in val_pairs
        ]

        if ref_cache is not None:
            for _, _, id_p, id_n in train_pairs_enc + val_pairs_enc:
                if id_p not in ref_cache or id_n not in ref_cache:
                    raise KeyError(f"Missing cached pi_style log-probs for pair ({id_p}, {id_n})")

        dtype = torch.bfloat16 if model_setup["dtype"] == "bfloat16" else torch.float16
        if is_main:
            print(f"[{args.arm}] loading {model_path} ({dtype}) and initializing from {style_ckpt}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map={"": device},
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        adapter_names = ("A", "B") if is_gedi else ("A",)
        # dropout=0.0 ensures exact equivalence between Phase A (no_grad) and Phase C (grad)
        replaced, _ = inject_lora(
            model,
            target_modules=lora_cfg["target_modules"],
            r=int(lora_cfg["r"]),
            alpha=float(lora_cfg["alpha"]),
            dropout=0.0,
            adapter_names=adapter_names,
        )
        load_lora_adapter(model, "A", style_ckpt)
        if is_gedi:
            load_lora_adapter(model, "B", style_ckpt)

        opt_params: list[torch.nn.Parameter] = []
        for name in adapter_names:
            opt_params.extend(set_active_adapter(model, name, trainable=True))
        broadcast_params_cpu(opt_params, world_size)
        n_trainable = sum(p.numel() for p in opt_params)

        global_pair_accum = (
            int(params["contrastive_pair_grad_accum"]) if not args.smoke else int(params.get("smoke_pair_grad_accum", 2))
        )
        if global_pair_accum % world_size != 0:
            raise ValueError(f"contrastive_pair_grad_accum={global_pair_accum} must be divisible by world_size={world_size}")
        local_pair_accum = global_pair_accum // world_size

        lr = float(params["contrastive_lr"])
        weight_decay = float(params["weight_decay"])
        max_grad_norm = float(params["max_grad_norm"])
        lm_chunk = int(params.get("lm_head_chunk_size", 512))
        gedi_lambda = float(params.get("gedi_lambda", 0.5))
        dpo_nll_weight = float(params.get("dpo_nll_weight", 0.1))
        beta = float(params["beta_sum"]) if args.arm == "shared_gedi_sum" else float(params["beta_min"])
        kappa = float(params.get("kappa_min", 0.5))

        if args.smoke:
            total_opt_steps = int(params.get("smoke_opt_steps", 4))
            eval_every = max(1, total_opt_steps // 2)
        else:
            epochs = int(params.get("contrastive_epochs", 2))
            total_opt_steps = max(1, math.ceil(len(train_pairs_enc) * epochs / global_pair_accum))
            eval_every = int(params.get("contrastive_eval_every", 40))

        warmup_steps = max(1, int(round(total_opt_steps * float(params.get("warmup_ratio", 0.05)))))
        optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)

        val_0 = evaluate_val_pairs_distributed(
            model,
            val_pairs_enc,
            arm=args.arm,
            device=device,
            rank=rank,
            world_size=world_size,
            chunk_size=lm_chunk,
            beta=beta,
            kappa=kappa,
            ref_cache=ref_cache,
        )
        best_val_loss = float("inf")
        best_step = -1
        history: list[dict] = [{"step": 0, **val_0, "train_loss": None, "lr": 0.0, "elapsed_s": time.time() - t0}]

        meta_common = {
            "arm": args.arm,
            "init_ckpt": str(style_ckpt),
            "n_train_pairs": len(train_pairs_enc),
            "n_val_pairs": len(val_pairs_enc),
            "total_opt_steps": total_opt_steps,
            "global_pair_accum": global_pair_accum,
            "world_size": world_size,
            "lr": lr,
            "beta": beta,
            "kappa": kappa,
            "gedi_lambda": gedi_lambda if is_gedi else None,
            "dpo_nll_weight": dpo_nll_weight if not is_gedi else None,
            "lora": {**lora_cfg, "dropout": 0.0},
        }
        if is_main:
            print(
                f"[{args.arm}] step 0 (pi_style init): val_contrast_loss={val_0['val_contrast_loss']:.4f}, "
                f"val_pair_acc={val_0['val_pair_acc']:.3f}, val_margin={val_0['val_raw_margin']:+.4f}"
            )

        rng_order = np.random.default_rng(seed + 505)
        global_order: list[int] = []
        global_ptr = 0

        def _next_pair_batch_for_rank() -> list[tuple[EncodedTrace, EncodedTrace, str, str]]:
            nonlocal global_order, global_ptr
            batch_indices: list[int] = []
            while len(batch_indices) < global_pair_accum:
                if global_ptr >= len(global_order):
                    global_order = rng_order.permutation(len(train_pairs_enc)).tolist()
                    global_ptr = 0
                batch_indices.append(global_order[global_ptr])
                global_ptr += 1
            return [train_pairs_enc[batch_indices[i]] for i in range(rank, global_pair_accum, world_size)]

        model.train()
        iterator = range(1, total_opt_steps + 1)
        if is_main:
            iterator = tqdm(iterator, desc=f"train {args.arm}")
        for opt_step in iterator:
            mult = _cosine_lr_multiplier(opt_step - 1, total_opt_steps, warmup_steps)
            cur_lr = lr * mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            local_pairs = _next_pair_batch_for_rank()
            sum_tot = 0.0
            sum_con = 0.0
            sum_mar = 0.0
            for enc_p, enc_n, id_p, id_n in local_pairs:
                st = accumulate_pair_gradients_two_phase(
                    model=model,
                    enc_pos=enc_p,
                    enc_neg=enc_n,
                    arm=args.arm,
                    device=device,
                    chunk_size=lm_chunk,
                    beta=beta,
                    kappa=kappa,
                    gedi_lambda=gedi_lambda,
                    dpo_nll_weight=dpo_nll_weight,
                    grad_scale=1.0 / float(local_pair_accum),
                    ref_pos_logps=ref_cache[id_p] if ref_cache is not None else None,
                    ref_neg_logps=ref_cache[id_n] if ref_cache is not None else None,
                )
                sum_tot += st["total_loss"] / float(local_pair_accum)
                sum_con += st["contrast_loss"] / float(local_pair_accum)
                sum_mar += st["raw_margin"] / float(local_pair_accum)

            sync_gradients(opt_params, world_size)
            torch.nn.utils.clip_grad_norm_(opt_params, max_grad_norm)
            optimizer.step()

            if world_size > 1:
                vec = torch.tensor([sum_tot, sum_con, sum_mar], dtype=torch.float64)
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)
                step_tot, step_con, step_mar = [float(x) / float(world_size) for x in vec.tolist()]
            else:
                step_tot, step_con, step_mar = sum_tot, sum_con, sum_mar

            if is_main and hasattr(iterator, "set_postfix"):
                iterator.set_postfix(
                    tot=f"{step_tot:.4f}",
                    con=f"{step_con:.4f}",
                    mar=f"{step_mar:+.2f}",
                    best=f"{best_val_loss:.4f}@{best_step}",
                )

            if opt_step % eval_every == 0 or opt_step == total_opt_steps:
                vm = evaluate_val_pairs_distributed(
                    model,
                    val_pairs_enc,
                    arm=args.arm,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    chunk_size=lm_chunk,
                    beta=beta,
                    kappa=kappa,
                    ref_cache=ref_cache,
                )
                elapsed = time.time() - t0
                if is_main:
                    print(
                        f"[{args.arm}] step {opt_step}/{total_opt_steps}: "
                        f"train_tot={step_tot:.4f}, train_con={step_con:.4f}, train_mar={step_mar:+.3f} | "
                        f"val_con={vm['val_contrast_loss']:.4f}, val_acc={vm['val_pair_acc']:.3f}, "
                        f"val_mar={vm['val_raw_margin']:+.3f} (best={best_val_loss:.4f}@{best_step}, {elapsed:.1f}s)"
                    )
                    history.append(
                        {
                            "step": opt_step,
                            **vm,
                            "train_loss": step_tot,
                            "train_contrast_loss": step_con,
                            "train_raw_margin": step_mar,
                            "lr": cur_lr,
                            "elapsed_s": elapsed,
                        }
                    )
                    if vm["val_contrast_loss"] < best_val_loss:
                        best_val_loss = vm["val_contrast_loss"]
                        best_step = opt_step
                        save_lora_adapter(
                            model, "A", best_a, metadata={**meta_common, "side": "A", "step": opt_step, **vm}
                        )
                        if is_gedi:
                            save_lora_adapter(
                                model, "B", best_b, metadata={**meta_common, "side": "B", "step": opt_step, **vm}
                            )

        if is_main:
            final_vm = history[-1]
            save_lora_adapter(model, "A", last_a, metadata={**meta_common, "side": "A", "step": total_opt_steps})
            if is_gedi:
                save_lora_adapter(model, "B", last_b, metadata={**meta_common, "side": "B", "step": total_opt_steps})
            summary = {
                **meta_common,
                "best_step": best_step,
                "best_val_contrast_loss": best_val_loss,
                "init_val_contrast_loss": val_0["val_contrast_loss"],
                "final_val_contrast_loss": final_vm["val_contrast_loss"],
                "n_lora_layers": len(replaced),
                "n_trainable_params": n_trainable,
                "elapsed_s": time.time() - t0,
                "history": history,
            }
            metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
            done_marker.touch()
            print(
                f"[{args.arm}] finished in {summary['elapsed_s']:.1f}s -> "
                f"best val_contrast_loss={best_val_loss:.4f} @ step {best_step}"
            )

        if world_size > 1:
            dist.barrier()
        return 0
    finally:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    raise SystemExit(main())
