"""Train M3 Length-Invariant Soft-Min MIL LoRA on curated agentic trajectories for 2 epochs (C006).

Inputs
    config          resolved YAML config referencing agentic_trajectories_v1_2_optA_v1 and
                    qwen35_9b_lora_longctx_v1
    out             output directory for checkpoints and train_metrics.json

Outputs
    checkpoints/ckpt_ep1.pt     LoRA + StepValueHead checkpoint after epoch 1
    checkpoints/ckpt_ep2.pt     LoRA + StepValueHead checkpoint after epoch 2
    checkpoints/train_metrics.json  per-step & per-epoch training loss, outcome accuracy, and timing
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.agentic_m3 import (
    format_and_encode_agentic_trace,
    m3_bce_loss,
    save_agentic_m3_ckpt,
)
from src.utils.gen_ab_lora import EncodedTrace, inject_lora, set_active_adapter
from src.utils.step_value_lora import (
    StepValueHead,
    broadcast_params_cpu,
    cleanup_distributed,
    extract_trace_step_hidden,
    init_distributed,
    sync_gradients_cpu,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _get_hidden_size(model: torch.nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError("Cannot determine hidden_size from model config")


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


def _reduce_sum_vec(local_vec: list[float], world_size: int) -> list[float]:
    t = torch.tensor(local_vec, dtype=torch.float64)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def build_task_grouped_epoch_order(rows: list[dict[str, Any]], seed: int, epoch: int) -> list[int]:
    """Shuffle tasks deterministically while keeping sibling rollouts of each task adjacent."""
    rng = random.Random(int(seed) + 1009 * int(epoch))
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_task[str(r["task_id"])].append(idx)
    tids = sorted(by_task.keys())
    rng.shuffle(tids)
    order: list[int] = []
    for tid in tids:
        idxs = list(by_task[tid])
        rng.shuffle(idxs)
        order.extend(idxs)
    return order


def compute_class_weights(rows: list[dict[str, Any]]) -> tuple[float, float]:
    """Return (w_pos, w_neg) giving equal total BCE weight to passing and failing traces."""
    n = len(rows)
    n_pos = sum(int(r["outcome_y"]) == 1 for r in rows)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 1.0, 1.0
    return float(n) / (2.0 * float(n_pos)), float(n) / (2.0 * float(n_neg))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    rank, world_size, _, device = init_distributed()
    is_main = rank == 0
    try:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        params = cfg["params"]
        ms = cfg["setup"]["model"]["content"]
        by_ds = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
        train_ds_cfg = by_ds["agentic_trajectories_v1_2_optA_v1"]

        ckpt_dir = args.out / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        num_epochs = int(params["smoke_epochs"] if args.smoke else params["num_epochs"])
        expected_ckpts = [ckpt_dir / f"ckpt_ep{ep}.pt" for ep in range(1, num_epochs + 1)]
        if (ckpt_dir / "train_metrics.json").exists() and all(p.exists() for p in expected_ckpts):
            if is_main:
                print("[m3_agentic_lora] All checkpoints already exist, skipping training.", flush=True)
            return 0

        seed = int(params["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        train_path = Path(params["smoke_train_file"] if args.smoke else train_ds_cfg["output_file"])
        train_rows = _load_jsonl(train_path)
        if args.smoke:
            train_rows = train_rows[: int(params["smoke_train_traces"])]

        trunc_cfg = ms["step_truncation"]
        max_seq_len = int(params["smoke_max_seq_len"] if args.smoke else ms["max_seq_len"])
        tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)

        t_enc = time.time()
        encoded_list: list[EncodedTrace] = []
        for r in train_rows:
            enc = format_and_encode_agentic_trace(
                r["prompt"],
                r["steps"],
                tok,
                max_seq_len=max_seq_len,
                obs_max_tokens=int(trunc_cfg["obs_max_tokens"]),
                reason_max_tokens=int(trunc_cfg["reason_max_tokens"]),
                head_ratio=float(trunc_cfg["head_ratio"]),
                obs_agents=trunc_cfg["obs_agents"],
                dynamic_shrink_to_fit=bool(trunc_cfg["dynamic_shrink_to_fit"]),
                append_eos=False,
            )
            encoded_list.append(enc)
        seq_lens = [len(e.input_ids) for e in encoded_list]
        if is_main:
            print(
                f"[m3_agentic_lora] Encoded {len(train_rows)} train traces in {time.time()-t_enc:.1f}s | "
                f"toks med={int(np.median(seq_lens))} p95={int(np.percentile(seq_lens, 95))} max={max(seq_lens)}",
                flush=True,
            )

        load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
        if device.type == "cuda":
            try:
                import flash_attn  # noqa: F401
                load_kwargs["attn_implementation"] = "flash_attention_2"
            except ImportError:
                pass
        model = AutoModelForCausalLM.from_pretrained(ms["model_path"], **load_kwargs)
        hidden_size = _get_hidden_size(model)
        if hasattr(model, "lm_head"):
            del model.lm_head
        if hasattr(model.model, "gradient_checkpointing_enable"):
            model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        lora_cfg = ms["lora"]
        inject_lora(
            model,
            target_modules=lora_cfg["target_modules"],
            r=int(lora_cfg["r"]),
            alpha=float(lora_cfg["alpha"]),
            dropout=float(lora_cfg["dropout"]),
            adapter_names=("step",),
        )
        set_active_adapter(model, "step", trainable=True)
        model.to(device)

        head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"])).to(device)

        lora_params = [p for p in model.parameters() if p.requires_grad]
        head_params = list(head.parameters())
        all_params = lora_params + head_params
        broadcast_params_cpu(all_params, world_size)

        eff_bs = int(params["smoke_batch_size"] if args.smoke else params["batch_size"])
        steps_per_epoch = max(1, math.ceil(len(train_rows) / eff_bs))
        total_opt_steps = steps_per_epoch * num_epochs
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        log_every = 1 if args.smoke else int(params.get("log_every_steps", 10))
        kappa = float(params["softmin_kappa"])
        w_pos, w_neg = compute_class_weights(train_rows)

        base_lr_lora = float(params["lr_lora"])
        base_lr_head = float(params["lr_head"])
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": base_lr_lora, "weight_decay": float(params["weight_decay"])},
                {"params": head_params, "lr": base_lr_head, "weight_decay": float(params["weight_decay"])},
            ]
        )

        if is_main:
            print(
                f"[m3_agentic_lora] Starting {num_epochs} epochs ({steps_per_epoch} steps/ep, {total_opt_steps} total) | "
                f"world_size={world_size} eff_bs={eff_bs} kappa={kappa} w_pos={w_pos:.3f} w_neg={w_neg:.3f} "
                f"max_seq_len={max_seq_len}",
                flush=True,
            )

        t0 = time.time()
        global_step = 0
        history: list[dict[str, Any]] = []
        epoch_summaries: list[dict[str, Any]] = []

        for epoch in range(1, num_epochs + 1):
            model.train()
            head.train()
            order = build_task_grouped_epoch_order(train_rows, seed=seed, epoch=epoch)

            ep_loss_sum = 0.0
            ep_raw_bce_sum = 0.0
            ep_acc_sum = 0.0
            ep_count = 0.0
            ep_t0 = time.time()

            for b_start in range(0, len(order), eff_bs):
                batch_idxs = order[b_start : b_start + eff_bs]
                local_idxs = batch_idxs[rank::world_size]
                global_batch_n = float(len(batch_idxs))

                lr_mult = _cosine_lr_mult(global_step, total_opt_steps, warmup_steps)
                opt.param_groups[0]["lr"] = base_lr_lora * lr_mult
                opt.param_groups[1]["lr"] = base_lr_head * lr_mult
                opt.zero_grad(set_to_none=True)

                loc_loss = 0.0
                loc_raw_bce = 0.0
                loc_acc = 0.0
                loc_n = 0.0
                loc_z_pos = 0.0
                loc_n_pos = 0.0
                loc_z_neg = 0.0
                loc_n_neg = 0.0

                for idx in local_idxs:
                    rec = train_rows[idx]
                    enc = encoded_list[idx]
                    y = int(rec["outcome_y"])
                    sw = w_pos if y == 1 else w_neg

                    _, step_hidden, step_valid = extract_trace_step_hidden(model, enc, device)
                    sc_mask = rec["scoreable_mask"]
                    # Pool strictly over steps that are both scoreable agent turns and non-empty spans
                    valid_bool = [bool(sv and sm) for sv, sm in zip(step_valid, sc_mask)]
                    vmask = torch.tensor(valid_bool, dtype=torch.bool, device=device)
                    if not bool(vmask.any().item()):
                        vmask = torch.tensor(step_valid, dtype=torch.bool, device=device)

                    out = m3_bce_loss(
                        head,
                        step_hidden,
                        y,
                        valid_mask=vmask,
                        kappa=kappa,
                        sample_weight=sw,
                    )
                    # Normalize by global batch size; sync_gradients_cpu averages across ranks,
                    # so multiply by world_size so rank-average == exact global mean.
                    scaled = out["loss"] * (float(world_size) / global_batch_n)
                    scaled.backward()
                    if len(enc.input_ids) > 10000 and device.type == "cuda":
                        torch.cuda.empty_cache()

                    b_logit = float(out["bag_logit"].detach().cpu().item())
                    loc_loss += float(out["loss"].detach().cpu().item())
                    loc_raw_bce += float(out["raw_bce"].detach().cpu().item())
                    loc_acc += 1.0 if ((b_logit >= 0.0) == (y == 1)) else 0.0
                    loc_n += 1.0
                    if y == 1:
                        loc_z_pos += b_logit
                        loc_n_pos += 1.0
                    else:
                        loc_z_neg += b_logit
                        loc_n_neg += 1.0

                sync_gradients_cpu(all_params, world_size)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, float(params["max_grad_norm"])).item())
                opt.step()
                global_step += 1

                tot = _reduce_sum_vec(
                    [loc_loss, loc_raw_bce, loc_acc, loc_n, loc_z_pos, loc_n_pos, loc_z_neg, loc_n_neg],
                    world_size,
                )
                g_loss, g_bce, g_acc, g_n, g_zp, g_np, g_zn, g_nn = tot
                ep_loss_sum += g_loss
                ep_raw_bce_sum += g_bce
                ep_acc_sum += g_acc
                ep_count += g_n

                if is_main and (global_step % log_every == 0 or global_step == total_opt_steps or global_step == 1):
                    elapsed_m = (time.time() - t0) / 60.0
                    mean_l = g_loss / max(1.0, g_n)
                    mean_bce = g_bce / max(1.0, g_n)
                    mean_acc = g_acc / max(1.0, g_n)
                    zp = g_zp / max(1.0, g_np)
                    zn = g_zn / max(1.0, g_nn)
                    row_log = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": round(mean_l, 4),
                        "raw_bce": round(mean_bce, 4),
                        "acc05": round(mean_acc, 4),
                        "bag_z_pos": round(zp, 3),
                        "bag_z_neg": round(zn, 3),
                        "grad_norm": round(grad_norm, 3),
                        "lr_lora": float(opt.param_groups[0]["lr"]),
                        "elapsed_min": round(elapsed_m, 2),
                    }
                    history.append(row_log)
                    print(
                        f"[ep{epoch} step {global_step:3d}/{total_opt_steps}] "
                        f"loss={mean_l:.4f} bce={mean_bce:.4f} acc={mean_acc:.3f} "
                        f"z+={zp:+.2f} z-={zn:+.2f} gnorm={grad_norm:.2f} ({elapsed_m:.1f}m)",
                        flush=True,
                    )

            ep_sec = time.time() - ep_t0
            ep_stat = {
                "epoch": epoch,
                "global_step": global_step,
                "mean_loss": round(ep_loss_sum / max(1.0, ep_count), 4),
                "mean_raw_bce": round(ep_raw_bce_sum / max(1.0, ep_count), 4),
                "mean_acc05": round(ep_acc_sum / max(1.0, ep_count), 4),
                "n_traces": int(ep_count),
                "epoch_min": round(ep_sec / 60.0, 2),
            }
            epoch_summaries.append(ep_stat)

            if is_main:
                ckpt_path = ckpt_dir / f"ckpt_ep{epoch}.pt"
                save_agentic_m3_ckpt(
                    model,
                    head,
                    adapter_name="step",
                    path=ckpt_path,
                    metadata={
                        "epoch": epoch,
                        "global_step": global_step,
                        "kappa": kappa,
                        "max_seq_len": max_seq_len,
                        **ep_stat,
                    },
                )
                print(
                    f"[m3_agentic_lora] Saved {ckpt_path} | "
                    f"ep{epoch} loss={ep_stat['mean_loss']:.4f} bce={ep_stat['mean_raw_bce']:.4f} "
                    f"acc={ep_stat['mean_acc05']:.3f} ({ep_stat['epoch_min']:.1f}m)",
                    flush=True,
                )
            if world_size > 1 and dist.is_initialized():
                dist.barrier()

        if is_main:
            metrics_out = {
                "smoke": bool(args.smoke),
                "num_epochs": num_epochs,
                "total_opt_steps": total_opt_steps,
                "n_train_traces": len(train_rows),
                "class_weights": {"w_pos": w_pos, "w_neg": w_neg},
                "total_min": round((time.time() - t0) / 60.0, 2),
                "epochs": epoch_summaries,
                "history": history,
            }
            (ckpt_dir / "train_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
        return 0
    finally:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    raise SystemExit(main())
