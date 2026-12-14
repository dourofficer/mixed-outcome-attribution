"""Train warm-started M3 Soft-Min MIL LoRA with exact 50/50 paired domain-stratified batches (C006 v2).

Inputs
    config          resolved YAML config referencing agentic_trajectories_v1_2_optA_v1,
                    qwen35_9b_lora_longctx_v1, and warm_start_ckpt (C005 math M3)
    out             output directory for checkpoints and train_metrics.json

Outputs
    checkpoints/ckpt_ep0.pt         warm-start C005 math M3 checkpoint (zero-shot baseline)
    checkpoints/ckpt_ep1.pt         LoRA + StepValueHead checkpoint after epoch 1
    checkpoints/ckpt_ep2.pt         LoRA + StepValueHead checkpoint after epoch 2
    checkpoints/train_metrics.json  per-step rolling & instantaneous loss, acc, logit profile, timing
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
    build_balanced_paired_batches,
    format_and_encode_agentic_trace,
    load_agentic_m3_ckpt,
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


def select_balanced_smoke_rows(rows: list[dict[str, Any]], n_traces: int) -> list[dict[str, Any]]:
    """Select an exact 50/50 pass/fail smoke subset, preferring mixed-task pairs first."""
    half = max(1, int(n_traces) // 2)
    by_task: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for r in rows:
        tid = str(r["task_id"])
        if tid not in by_task:
            by_task[tid] = ([], [])
        if int(r["outcome_y"]) == 1:
            by_task[tid][0].append(r)
        else:
            by_task[tid][1].append(r)

    chosen_pos: list[dict[str, Any]] = []
    chosen_neg: list[dict[str, Any]] = []
    rem_pos: list[dict[str, Any]] = []
    rem_neg: list[dict[str, Any]] = []
    for tid in sorted(by_task.keys()):
        ps, ns = by_task[tid]
        m = min(len(ps), len(ns))
        for j in range(m):
            if len(chosen_pos) < half:
                chosen_pos.append(ps[j])
                chosen_neg.append(ns[j])
            else:
                rem_pos.append(ps[j])
                rem_neg.append(ns[j])
        rem_pos.extend(ps[m:])
        rem_neg.extend(ns[m:])

    for r in rem_pos:
        if len(chosen_pos) < half:
            chosen_pos.append(r)
    for r in rem_neg:
        if len(chosen_neg) < half:
            chosen_neg.append(r)
    return chosen_pos + chosen_neg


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
        expected_ckpts = [ckpt_dir / f"ckpt_ep{ep}.pt" for ep in range(0, num_epochs + 1)]
        if (ckpt_dir / "train_metrics.json").exists() and all(p.exists() for p in expected_ckpts):
            if is_main:
                print("[m3_v2] All checkpoints (ep0..epN) already exist, skipping training.", flush=True)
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
            train_rows = select_balanced_smoke_rows(train_rows, int(params["smoke_train_traces"]))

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
        n_pos = sum(int(r["outcome_y"]) == 1 for r in train_rows)
        n_neg = len(train_rows) - n_pos
        if is_main:
            print(
                f"[m3_v2] Encoded {len(train_rows)} train traces ({n_pos} pass / {n_neg} fail) in {time.time()-t_enc:.1f}s | "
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

        warm_start_str = params.get("warm_start_ckpt")
        warm_meta: dict[str, Any] = {}
        if warm_start_str:
            warm_path = Path(warm_start_str)
            if not warm_path.exists():
                raise FileNotFoundError(f"Warm-start checkpoint not found: {warm_path}")
            warm_meta = load_agentic_m3_ckpt(model, head, adapter_name="step", path=warm_path)
            model.to(device)
            head.to(device)
            if is_main:
                print(
                    f"[m3_v2] Warm-started LoRA + StepValueHead from {warm_path} (meta={warm_meta})",
                    flush=True,
                )

        lora_params = [p for p in model.parameters() if p.requires_grad]
        head_params = list(head.parameters())
        all_params = lora_params + head_params
        broadcast_params_cpu(all_params, world_size)

        if is_main:
            ep0_path = ckpt_dir / "ckpt_ep0.pt"
            if not ep0_path.exists():
                save_agentic_m3_ckpt(
                    model,
                    head,
                    adapter_name="step",
                    path=ep0_path,
                    metadata={
                        "epoch": 0,
                        "global_step": 0,
                        "warm_start_ckpt": str(warm_start_str or ""),
                        "warm_start_meta": warm_meta,
                    },
                )
                print(f"[m3_v2] Saved zero-shot baseline {ep0_path}", flush=True)
        if world_size > 1 and dist.is_initialized():
            dist.barrier()

        eff_bs = int(params["smoke_batch_size"] if args.smoke else params["batch_size"])
        epoch_batches_plan = [
            build_balanced_paired_batches(train_rows, batch_size=eff_bs, seed=seed, epoch=ep)
            for ep in range(1, num_epochs + 1)
        ]
        steps_per_epoch = len(epoch_batches_plan[0])
        total_opt_steps = sum(len(b) for b in epoch_batches_plan)
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        log_every = 1 if args.smoke else int(params.get("log_every_steps", 10))
        kappa = float(params["softmin_kappa"])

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
                f"[m3_v2] Starting {num_epochs} epochs ({steps_per_epoch} exact 50/50 steps/ep, {total_opt_steps} total) | "
                f"world_size={world_size} eff_bs={eff_bs} kappa={kappa} lr_lora={base_lr_lora:.1e} lr_head={base_lr_head:.1e} "
                f"wd={float(params['weight_decay'])} warmup={warmup_steps} max_seq_len={max_seq_len}",
                flush=True,
            )

        t0 = time.time()
        global_step = 0
        history: list[dict[str, Any]] = []
        epoch_summaries: list[dict[str, Any]] = []
        roll_win: collections.deque[tuple[float, float, float, float]] = collections.deque(maxlen=10)

        for epoch in range(1, num_epochs + 1):
            model.train()
            head.train()
            batches = epoch_batches_plan[epoch - 1]

            ep_loss_sum = 0.0
            ep_raw_bce_sum = 0.0
            ep_acc_sum = 0.0
            ep_count = 0.0
            ep_zf_sum = 0.0
            ep_zm_sum = 0.0
            ep_zl_sum = 0.0
            ep_zprof_n = 0.0
            ep_t0 = time.time()

            for batch_idxs in batches:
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
                loc_zf = 0.0
                loc_zm = 0.0
                loc_zl = 0.0
                loc_zpn = 0.0

                for idx in local_idxs:
                    rec = train_rows[idx]
                    enc = encoded_list[idx]
                    y = int(rec["outcome_y"])

                    _, step_hidden, step_valid = extract_trace_step_hidden(model, enc, device)
                    sc_mask = rec["scoreable_mask"]
                    valid_bool = [bool(sv and sm) for sv, sm in zip(step_valid, sc_mask)]
                    vmask = torch.tensor(valid_bool, dtype=torch.bool, device=device)
                    if not bool(vmask.any().item()):
                        vmask = torch.tensor(step_valid, dtype=torch.bool, device=device)

                    # Exact 50/50 batching => uniform sample_weight=1.0
                    out = m3_bce_loss(
                        head,
                        step_hidden,
                        y,
                        valid_mask=vmask,
                        kappa=kappa,
                        sample_weight=1.0,
                    )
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

                    z_valid = out["step_logits"].detach().float()[vmask].cpu().numpy()
                    if len(z_valid) >= 3:
                        loc_zf += float(z_valid[0])
                        loc_zm += float(np.mean(z_valid[1:-1]))
                        loc_zl += float(z_valid[-1])
                        loc_zpn += 1.0

                sync_gradients_cpu(all_params, world_size)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, float(params["max_grad_norm"])).item())
                opt.step()
                global_step += 1

                tot = _reduce_sum_vec(
                    [
                        loc_loss, loc_raw_bce, loc_acc, loc_n,
                        loc_z_pos, loc_n_pos, loc_z_neg, loc_n_neg,
                        loc_zf, loc_zm, loc_zl, loc_zpn,
                    ],
                    world_size,
                )
                g_loss, g_bce, g_acc, g_n, g_zp, g_np, g_zn, g_nn, g_zf, g_zm, g_zl, g_zpn = tot
                ep_loss_sum += g_loss
                ep_raw_bce_sum += g_bce
                ep_acc_sum += g_acc
                ep_count += g_n
                ep_zf_sum += g_zf
                ep_zm_sum += g_zm
                ep_zl_sum += g_zl
                ep_zprof_n += g_zpn

                mean_l = g_loss / max(1.0, g_n)
                mean_bce = g_bce / max(1.0, g_n)
                mean_acc = g_acc / max(1.0, g_n)
                zp = g_zp / max(1.0, g_np)
                zn = g_zn / max(1.0, g_nn)
                roll_win.append((mean_bce, mean_acc, zp, zn))

                if is_main and (global_step % log_every == 0 or global_step == total_opt_steps or global_step == 1):
                    elapsed_m = (time.time() - t0) / 60.0
                    rbce = float(np.mean([x[0] for x in roll_win]))
                    racc = float(np.mean([x[1] for x in roll_win]))
                    rzp = float(np.mean([x[2] for x in roll_win]))
                    rzn = float(np.mean([x[3] for x in roll_win]))
                    zf = g_zf / max(1.0, g_zpn)
                    zm = g_zm / max(1.0, g_zpn)
                    zl = g_zl / max(1.0, g_zpn)
                    row_log = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": round(mean_l, 4),
                        "raw_bce": round(mean_bce, 4),
                        "acc05": round(mean_acc, 4),
                        "bag_z_pos": round(zp, 3),
                        "bag_z_neg": round(zn, 3),
                        "roll10_bce": round(rbce, 4),
                        "roll10_acc05": round(racc, 4),
                        "roll10_z_pos": round(rzp, 3),
                        "roll10_z_neg": round(rzn, 3),
                        "z_first": round(zf, 3),
                        "z_mid": round(zm, 3),
                        "z_last": round(zl, 3),
                        "grad_norm": round(grad_norm, 3),
                        "lr_lora": float(opt.param_groups[0]["lr"]),
                        "elapsed_min": round(elapsed_m, 2),
                    }
                    history.append(row_log)
                    print(
                        f"[ep{epoch} step {global_step:3d}/{total_opt_steps}] "
                        f"bce={mean_bce:.4f} (r10={rbce:.4f}) acc={mean_acc:.3f} (r10={racc:.3f}) "
                        f"z+={zp:+.2f} z-={zn:+.2f} (r10 {rzp:+.2f}/{rzn:+.2f}) "
                        f"z_fml={zf:+.2f}/{zm:+.2f}/{zl:+.2f} gnorm={grad_norm:.2f} ({elapsed_m:.1f}m)",
                        flush=True,
                    )

            ep_sec = time.time() - ep_t0
            peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            ep_stat = {
                "epoch": epoch,
                "global_step": global_step,
                "mean_loss": round(ep_loss_sum / max(1.0, ep_count), 4),
                "mean_raw_bce": round(ep_raw_bce_sum / max(1.0, ep_count), 4),
                "mean_acc05": round(ep_acc_sum / max(1.0, ep_count), 4),
                "mean_z_first": round(ep_zf_sum / max(1.0, ep_zprof_n), 3),
                "mean_z_mid": round(ep_zm_sum / max(1.0, ep_zprof_n), 3),
                "mean_z_last": round(ep_zl_sum / max(1.0, ep_zprof_n), 3),
                "n_traces": int(ep_count),
                "peak_vram_gb": round(peak_gb, 2),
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
                        "warm_start_ckpt": str(warm_start_str or ""),
                        **ep_stat,
                    },
                )
                print(
                    f"[m3_v2] Saved {ckpt_path} | ep{epoch} bce={ep_stat['mean_raw_bce']:.4f} "
                    f"acc={ep_stat['mean_acc05']:.3f} z_fml={ep_stat['mean_z_first']:+.2f}/"
                    f"{ep_stat['mean_z_mid']:+.2f}/{ep_stat['mean_z_last']:+.2f} "
                    f"peak_vram={peak_gb:.1f}GB ({ep_stat['epoch_min']:.1f}m)",
                    flush=True,
                )
            if world_size > 1 and dist.is_initialized():
                dist.barrier()

        if is_main:
            metrics_out = {
                "smoke": bool(args.smoke),
                "warm_start_ckpt": str(warm_start_str or ""),
                "warm_start_meta": warm_meta,
                "num_epochs": num_epochs,
                "steps_per_epoch": steps_per_epoch,
                "total_opt_steps": total_opt_steps,
                "n_train_traces_unique": len(train_rows),
                "n_pass_unique": n_pos,
                "n_fail_unique": n_neg,
                "balanced_batch_size": eff_bs,
                "class_weights": {"w_pos": 1.0, "w_neg": 1.0},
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
