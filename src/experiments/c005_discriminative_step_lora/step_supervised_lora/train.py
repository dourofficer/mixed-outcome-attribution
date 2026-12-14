"""Train matched-architecture step-level supervised LoRA + StepValueHead reference on PRM800K.

Inputs
    --config   config.resolved.yaml
    --out      output directory
    --smoke    run minimal steps on small subset

Outputs
    <out>/checkpoints/ckpt_best.pt
    <out>/checkpoints/ckpt_last.pt
    <out>/checkpoints/train_metrics.json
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
import torch.distributed as dist
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import EncodedTrace, format_and_encode_trace, inject_lora, set_active_adapter
from src.utils.outcome_core import binary_auroc
from src.utils.step_value_lora import (
    StepValueHead,
    broadcast_params_cpu,
    cleanup_distributed,
    extract_trace_step_hidden,
    init_distributed,
    prefix_valid_step_bce,
    save_step_value_ckpt,
    survival_nll_from_validity_logits,
    sync_gradients_cpu,
)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _get_hidden_size(model: torch.nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size") and cfg.hidden_size is not None:
        return int(cfg.hidden_size)
    return int(cfg.text_config.hidden_size)


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_val_step_distributed(
    model: torch.nn.Module,
    head: StepValueHead,
    val_items: list[tuple[EncodedTrace, int, int]],
    device: torch.device,
    rank: int,
    world_size: int,
) -> dict[str, float]:
    """Evaluate prefix-valid step NLL + outcome AUROC on prm800k_val across ranks."""
    model.eval()
    head.eval()
    local_rows: list[tuple[float, float, int]] = []
    for idx in range(rank, len(val_items), world_size):
        enc, y, fe = val_items[idx]
        _, s_hid, s_valid = extract_trace_step_hidden(model, enc, device)
        z = head(s_hid)
        vm = torch.tensor(s_valid, dtype=torch.bool, device=device)
        step_nll, n_sup = prefix_valid_step_bce(z, fe, valid_mask=vm)
        _, log_p1 = survival_nll_from_validity_logits(z, float(y), valid_mask=vm)
        if n_sup > 0:
            local_rows.append((float(step_nll.item()), float(log_p1.item()), int(y)))
    model.train()
    head.train()

    if world_size > 1:
        gathered: list[list[tuple[float, float, int]]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_rows)
        all_rows = [r for part in gathered for r in part]
    else:
        all_rows = local_rows

    nlls = np.array([r[0] for r in all_rows], dtype=np.float64)
    lp1s = np.array([r[1] for r in all_rows], dtype=np.float64)
    ys = np.array([r[2] for r in all_rows], dtype=np.int64)
    auroc = float(binary_auroc(ys, lp1s)) if (ys.sum() > 0 and ys.sum() < len(ys)) else float("nan")
    return {"val_step_nll": float(nlls.mean()), "val_outcome_auroc": auroc}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    rank, world_size, _, device = init_distributed()
    is_main = rank == 0
    try:
        cfg = yaml.safe_load(args.config.read_text())
        params = cfg["params"]
        ms = cfg["setup"]["model"]["content"]
        by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
        max_seq_len = int(ms["max_seq_len"])

        ckpt_dir = args.out / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if (ckpt_dir / "train_metrics.json").exists() and (ckpt_dir / "ckpt_best.pt").exists():
            if is_main:
                print("[step_supervised_lora] already trained, skipping", flush=True)
            return 0

        seed = int(params["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        prm_rows = _load_jsonl(Path(by_id["prm800k_auto_outcome_1500x8_v1"]["splits_file"]))
        train_rows = sorted([r for r in prm_rows if r["split"] == "train_mc"], key=lambda r: str(r["id"]))
        val_rows = sorted([r for r in prm_rows if r["split"] == "val"], key=lambda r: str(r["id"]))
        if args.smoke:
            n_tr = int(params["smoke_train_traces"])
            n_va = int(params["smoke_val_traces"])
            tr_pos = [r for r in train_rows if int(r["first_error_step"]) < 0][: n_tr // 2]
            tr_neg = [r for r in train_rows if int(r["first_error_step"]) >= 0][: n_tr // 2]
            va_pos = [r for r in val_rows if int(r["first_error_step"]) < 0][: n_va // 2]
            va_neg = [r for r in val_rows if int(r["first_error_step"]) >= 0][: n_va // 2]
            train_rows = tr_pos + tr_neg
            val_rows = va_pos + va_neg

        tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
        train_items = [
            (
                format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False),
                int(r["outcome_y"]),
                int(r["first_error_step"]),
            )
            for r in train_rows
        ]
        val_items = [
            (
                format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False),
                int(r["outcome_y"]),
                int(r["first_error_step"]),
            )
            for r in val_rows
        ]

        model = AutoModelForCausalLM.from_pretrained(ms["model_path"], dtype=torch.bfloat16)
        hidden_size = _get_hidden_size(model)
        if hasattr(model, "lm_head"):
            del model.lm_head
        if hasattr(model.model, "gradient_checkpointing_enable"):
            model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        lora_cfg = ms["lora"]
        replaced, n_lora = inject_lora(
            model,
            target_modules=lora_cfg["target_modules"],
            r=int(lora_cfg["r"]),
            alpha=float(lora_cfg["alpha"]),
            dropout=float(lora_cfg["dropout"]),
            adapter_names=("step",),
        )
        model.to(device)
        lora_params = set_active_adapter(model, "step", trainable=True)
        head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"])).to(device)
        head_params = list(head.parameters())
        all_params = lora_params + head_params
        broadcast_params_cpu(all_params, world_size)

        if is_main:
            print(
                f"[step_supervised_lora] train={len(train_items)} val={len(val_items)} | "
                f"LoRA={n_lora/1e6:.2f}M ({len(replaced)} layers) + head={sum(p.numel() for p in head_params)}",
                flush=True,
            )

        epochs = 1 if args.smoke else int(params["epochs"])
        grad_accum = int(params["smoke_grad_accum_traces"]) if args.smoke else int(params["grad_accum_traces"])
        steps_per_epoch = max(1, len(train_items) // grad_accum)
        total_opt_steps = int(params["smoke_opt_steps"]) if args.smoke else (steps_per_epoch * epochs)
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        eval_every = 1 if args.smoke else int(params["eval_every"])
        base_lr_lora = float(params["lr_lora"])
        base_lr_head = float(params["lr_head"])

        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": base_lr_lora, "weight_decay": float(params["weight_decay"])},
                {"params": head_params, "lr": base_lr_head, "weight_decay": float(params["weight_decay"])},
            ]
        )

        val0 = evaluate_val_step_distributed(model, head, val_items, device, rank, world_size)
        best_val = val0["val_step_nll"]
        best_step = 0
        history: list[dict] = [{"opt_step": 0, **val0, "elapsed_min": 0.0}]
        if is_main:
            print(f"[step_supervised_lora] init val_step_nll={best_val:.4f} val_auroc={val0['val_outcome_auroc']:.3f}", flush=True)
            save_step_value_ckpt(model, head, "step", ckpt_dir / "ckpt_best.pt", metadata={"opt_step": 0, **val0})

        rng = random.Random(seed)
        tr_order: list[int] = []
        tr_ptr = 0

        def _next_batch() -> list[tuple[EncodedTrace, int, int]]:
            nonlocal tr_order, tr_ptr
            out = []
            while len(out) < grad_accum:
                if tr_ptr >= len(tr_order):
                    tr_order = list(range(len(train_items)))
                    rng.shuffle(tr_order)
                    tr_ptr = 0
                take = min(grad_accum - len(out), len(tr_order) - tr_ptr)
                out.extend(train_items[i] for i in tr_order[tr_ptr : tr_ptr + take])
                tr_ptr += take
            return out

        t0 = time.time()
        model.train()
        head.train()
        pbar = tqdm(range(1, total_opt_steps + 1), desc="step_sup", disable=not is_main)
        for opt_step in pbar:
            lr_mult = _cosine_lr_mult(opt_step - 1, total_opt_steps, warmup_steps)
            opt.param_groups[0]["lr"] = base_lr_lora * lr_mult
            opt.param_groups[1]["lr"] = base_lr_head * lr_mult
            opt.zero_grad(set_to_none=True)

            batch = _next_batch()
            local_batch = [item for idx, item in enumerate(batch) if (idx % world_size) == rank]
            scale = float(world_size) / float(len(batch))
            loss_sum = 0.0
            for enc, _, fe in local_batch:
                _, s_hid, s_valid = extract_trace_step_hidden(model, enc, device)
                z = head(s_hid)
                vm = torch.tensor(s_valid, dtype=torch.bool, device=device)
                nll, n_sup = prefix_valid_step_bce(z, fe, valid_mask=vm)
                if n_sup > 0:
                    (nll * scale).backward()
                    loss_sum += float(nll.detach().item())

            sync_gradients_cpu(all_params, world_size)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, float(params["max_grad_norm"])).item())
            opt.step()

            if opt_step % eval_every == 0 or opt_step == total_opt_steps:
                vm = evaluate_val_step_distributed(model, head, val_items, device, rank, world_size)
                elapsed = (time.time() - t0) / 60.0
                row = {
                    "opt_step": opt_step,
                    "train_step_nll": loss_sum / max(1, len(local_batch)),
                    "grad_norm": grad_norm,
                    "lr_lora": opt.param_groups[0]["lr"],
                    "elapsed_min": elapsed,
                    **vm,
                }
                history.append(row)
                if is_main:
                    improved = vm["val_step_nll"] < best_val
                    if improved:
                        best_val = vm["val_step_nll"]
                        best_step = opt_step
                        save_step_value_ckpt(
                            model, head, "step", ckpt_dir / "ckpt_best.pt", metadata={"opt_step": opt_step, **vm}
                        )
                    print(
                        f"[step_supervised_lora] step {opt_step}/{total_opt_steps} ({elapsed:.1f}m) | "
                        f"tr_nll={row['train_step_nll']:.3f} | val_step_nll={vm['val_step_nll']:.4f} "
                        f"val_auroc={vm['val_outcome_auroc']:.3f}{' *BEST*' if improved else ''}",
                        flush=True,
                    )

        if is_main:
            save_step_value_ckpt(model, head, "step", ckpt_dir / "ckpt_last.pt", metadata={"opt_step": total_opt_steps})
            meta = {
                "arm": "step_supervised_lora",
                "smoke": args.smoke,
                "best_opt_step": best_step,
                "best_val_step_nll": best_val,
                "total_opt_steps": total_opt_steps,
                "elapsed_min": (time.time() - t0) / 60.0,
                "history": history,
            }
            (ckpt_dir / "train_metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
        return 0
    finally:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    raise SystemExit(main())
