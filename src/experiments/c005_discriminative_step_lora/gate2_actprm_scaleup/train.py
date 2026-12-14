"""Train one Gate-2 scale-up arm on ActPRM or Combined PRM800K+ActPRM binary outcomes.

Arms:
    actprm_pooled_survival
    actprm_divergence_aligned
    combined_pooled_survival
    combined_divergence_aligned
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
    build_combined_train_and_pairs,
    cleanup_distributed,
    compute_pair_step_grads,
    compute_sibling_match_weights,
    extract_trace_step_hidden,
    init_distributed,
    population_nll_from_log_p_pass,
    save_step_value_ckpt,
    survival_nll_from_validity_logits,
    sync_gradients_cpu,
)

GATE2_ARMS = (
    "actprm_pooled_survival",
    "actprm_divergence_aligned",
    "combined_pooled_survival",
    "combined_divergence_aligned",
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


def _stratified_val_cap(rows: list[dict], max_n: int, seed: int) -> list[dict]:
    if max_n <= 0 or len(rows) <= max_n:
        return rows
    rng = random.Random(seed)
    pos = [r for r in rows if int(r["outcome_y"]) == 1]
    neg = [r for r in rows if int(r["outcome_y"]) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos = min(len(pos), max_n // 2)
    n_neg = min(len(neg), max_n - n_pos)
    return pos[:n_pos] + neg[:n_neg]


@torch.no_grad()
def evaluate_val_outcomes_distributed(
    model: torch.nn.Module,
    head: StepValueHead,
    val_items: list[tuple[EncodedTrace, int]],
    w_pos: float,
    w_neg: float,
    device: torch.device,
    rank: int,
    world_size: int,
) -> dict[str, float]:
    model.eval()
    head.eval()
    local_rows: list[tuple[float, float, float, int]] = []
    for idx in range(rank, len(val_items), world_size):
        enc, y = val_items[idx]
        _, s_hid, s_valid = extract_trace_step_hidden(model, enc, device)
        z = head(s_hid)
        vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
        nll, log_p1 = survival_nll_from_validity_logits(z, float(y), valid_mask=vmask)
        w = w_pos if y == 1 else w_neg
        local_rows.append((float(nll.item() * w), float(nll.item()), float(log_p1.item()), int(y)))
    model.train()
    head.train()

    if world_size > 1:
        gathered: list[list[tuple[float, float, float, int]]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_rows)
        all_rows = [row for part in gathered for row in part]
    else:
        all_rows = local_rows

    bal_nlls = np.array([r[0] for r in all_rows], dtype=np.float64)
    raw_nlls = np.array([r[1] for r in all_rows], dtype=np.float64)
    lp1s = np.array([r[2] for r in all_rows], dtype=np.float64)
    ys = np.array([r[3] for r in all_rows], dtype=np.int64)
    pop_nll = float(
        population_nll_from_log_p_pass(
            torch.tensor(lp1s, dtype=torch.float32),
            torch.tensor(ys, dtype=torch.float32),
            w_pos=w_pos,
            w_neg=w_neg,
        )
        .mean()
        .item()
    )
    auroc = float(binary_auroc(ys, lp1s)) if (ys.sum() > 0 and ys.sum() < len(ys)) else float("nan")
    return {
        "val_bal_nll": float(bal_nlls.mean()),
        "val_raw_nll": float(raw_nlls.mean()),
        "val_pop_nll": pop_nll,
        "val_outcome_auroc": auroc,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=GATE2_ARMS, required=True)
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

        ckpt_dir = args.out / "checkpoints" / args.arm
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if (ckpt_dir / "train_metrics.json").exists() and (ckpt_dir / "ckpt_best.pt").exists():
            if is_main:
                print(f"[{args.arm}] already trained, skipping", flush=True)
            return 0

        seed = int(params["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        is_combined = args.arm.startswith("combined_")
        use_div = args.arm.endswith("_divergence_aligned")

        prm_all = _load_jsonl(Path(by_id["prm800k_auto_outcome_1500x8_v1"]["splits_file"]))
        act_all = _load_jsonl(Path(by_id["actprm_auto_outcome_k2_v1"]["splits_file"]))

        prm_tr = [r for r in prm_all if r["split"] == "train_mc"]
        prm_va = [r for r in prm_all if r["split"] == "val"]
        act_tr = [r for r in act_all if r["split"] == "train_mc"]
        act_va = [r for r in act_all if r["split"] == "val"]

        if is_combined:
            train_rows, train_pairs, (w_pos, w_neg) = build_combined_train_and_pairs(
                [("prm800k", prm_tr), ("actprm", act_tr)]
            )
            val_cap = int(params["val_monitor_cap"])
            val_rows_raw = _stratified_val_cap(prm_va, val_cap // 2, seed) + _stratified_val_cap(
                act_va, val_cap // 2, seed + 1
            )
            for idx, r in enumerate(val_rows_raw):
                r = dict(r)
                r["scoped_id"] = f"val::{idx}::{r['id']}"
                val_rows_raw[idx] = r
        else:
            train_rows, train_pairs, (w_pos, w_neg) = build_combined_train_and_pairs([("actprm", act_tr)])
            val_rows_raw = _stratified_val_cap(act_va, int(params["val_monitor_cap"]), seed)
            for idx, r in enumerate(val_rows_raw):
                r = dict(r)
                r["scoped_id"] = f"val::{idx}::{r['id']}"
                val_rows_raw[idx] = r

        if args.smoke:
            n_tr = int(params["smoke_train_traces"])
            n_va = int(params["smoke_val_traces"])
            pos_tr = [r for r in train_rows if int(r["outcome_y"]) == 1][: n_tr // 2]
            neg_tr = [r for r in train_rows if int(r["outcome_y"]) == 0][: n_tr // 2]
            train_rows = pos_tr + neg_tr
            train_pairs = train_pairs[: int(params["smoke_train_pairs"])]
            pos_va = [r for r in val_rows_raw if int(r["outcome_y"]) == 1][: n_va // 2]
            neg_va = [r for r in val_rows_raw if int(r["outcome_y"]) == 0][: n_va // 2]
            val_rows_raw = pos_va + neg_va

        if is_main:
            print(
                f"[{args.arm}] train={len(train_rows)} pairs={len(train_pairs)} "
                f"val_monitor={len(val_rows_raw)} w_pos={w_pos:.3f} w_neg={w_neg:.3f}",
                flush=True,
            )

        tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
        enc_by_id: dict[str, EncodedTrace] = {}
        for r in list(train_rows) + [p for p, _ in train_pairs] + [n for _, n in train_pairs] + list(val_rows_raw):
            sid = str(r["scoped_id"])
            if sid not in enc_by_id:
                enc_by_id[sid] = format_and_encode_trace(
                    r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                )
        train_items = [(enc_by_id[str(r["scoped_id"])], int(r["outcome_y"])) for r in train_rows]
        pair_items = [(enc_by_id[str(p["scoped_id"])], enc_by_id[str(n["scoped_id"])]) for p, n in train_pairs]
        val_items = [(enc_by_id[str(r["scoped_id"])], int(r["outcome_y"])) for r in val_rows_raw]

        model = AutoModelForCausalLM.from_pretrained(ms["model_path"], dtype=torch.bfloat16)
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
        model.to(device)
        lora_params = set_active_adapter(model, "step", trainable=True)
        head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"])).to(device)
        head_params = list(head.parameters())
        all_params = lora_params + head_params
        broadcast_params_cpu(all_params, world_size)

        epochs = 1
        grad_accum_traces = int(params["smoke_grad_accum_traces"]) if args.smoke else int(params["grad_accum_traces"])
        grad_accum_pairs = int(params["smoke_grad_accum_pairs"]) if args.smoke else int(params["grad_accum_pairs"])
        steps_per_epoch = max(1, len(train_items) // grad_accum_traces)
        total_opt_steps = int(params["smoke_opt_steps"]) if args.smoke else (steps_per_epoch * epochs)
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        eval_every = 1 if args.smoke else max(1, total_opt_steps // int(params["num_evals_per_epoch"]))

        lambda_pair = float(params["lambda_pair"])
        kappa = float(params["softmin_kappa"])
        beta = float(params["pair_beta"])
        tau_lo = float(params["div_tau_lo"])
        tau_hi = float(params["div_tau_hi"])
        div_window = int(params["div_window"])
        gamma_div = float(params["div_gamma"]) if use_div else 0.0
        anchor_w = float(params["div_match_anchor_weight"]) if use_div else 0.0

        base_lr_lora = float(params["lr_lora"])
        base_lr_head = float(params["lr_head"])
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": base_lr_lora, "weight_decay": float(params["weight_decay"])},
                {"params": head_params, "lr": base_lr_head, "weight_decay": float(params["weight_decay"])},
            ]
        )

        val0 = evaluate_val_outcomes_distributed(model, head, val_items, w_pos, w_neg, device, rank, world_size)
        best_val = val0["val_bal_nll"]
        best_step = 0
        history: list[dict] = [{"opt_step": 0, **val0, "elapsed_min": 0.0}]
        if is_main:
            print(
                f"[{args.arm}] total_steps={total_opt_steps} eval_every={eval_every} | "
                f"init val_bal_nll={best_val:.4f} auroc={val0['val_outcome_auroc']:.3f}",
                flush=True,
            )
            save_step_value_ckpt(model, head, "step", ckpt_dir / "ckpt_best.pt", metadata={"opt_step": 0, **val0})

        rng = random.Random(seed)
        tr_order: list[int] = []
        tr_ptr = 0
        pr_order: list[int] = []
        pr_ptr = 0

        def _next_traces() -> list[tuple[EncodedTrace, int]]:
            nonlocal tr_order, tr_ptr
            out = []
            while len(out) < grad_accum_traces:
                if tr_ptr >= len(tr_order):
                    tr_order = list(range(len(train_items)))
                    rng.shuffle(tr_order)
                    tr_ptr = 0
                take = min(grad_accum_traces - len(out), len(tr_order) - tr_ptr)
                out.extend(train_items[i] for i in tr_order[tr_ptr : tr_ptr + take])
                tr_ptr += take
            return out

        def _next_pairs() -> list[tuple[EncodedTrace, EncodedTrace]]:
            nonlocal pr_order, pr_ptr
            out = []
            while len(out) < grad_accum_pairs:
                if pr_ptr >= len(pr_order):
                    pr_order = list(range(len(pair_items)))
                    rng.shuffle(pr_order)
                    pr_ptr = 0
                take = min(grad_accum_pairs - len(out), len(pr_order) - pr_ptr)
                out.extend(pair_items[i] for i in pr_order[pr_ptr : pr_ptr + take])
                pr_ptr += take
            return out

        t0 = time.time()
        model.train()
        head.train()
        pbar = tqdm(range(1, total_opt_steps + 1), desc=args.arm, disable=not is_main)
        for opt_step in pbar:
            lr_mult = _cosine_lr_mult(opt_step - 1, total_opt_steps, warmup_steps)
            opt.param_groups[0]["lr"] = base_lr_lora * lr_mult
            opt.param_groups[1]["lr"] = base_lr_head * lr_mult
            opt.zero_grad(set_to_none=True)

            tr_batch = _next_traces()
            local_tr = [item for idx, item in enumerate(tr_batch) if (idx % world_size) == rank]
            tr_scale = float(world_size) / float(len(tr_batch))
            surv_loss_acc = 0.0
            for enc, y in local_tr:
                _, s_hid, s_valid = extract_trace_step_hidden(model, enc, device)
                z = head(s_hid)
                vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                nll, _ = survival_nll_from_validity_logits(z, float(y), valid_mask=vmask)
                w = w_pos if y == 1 else w_neg
                (nll * float(w) * tr_scale).backward()
                surv_loss_acc += float((nll * float(w)).detach().item())

            pair_loss_acc = 0.0
            if use_div and len(pair_items) > 0:
                pr_batch = _next_pairs()
                local_pr = [item for idx, item in enumerate(pr_batch) if (idx % world_size) == rank]
                pr_scale = float(world_size) * lambda_pair / float(len(pr_batch))
                for enc_pos, enc_neg in local_pr:
                    with torch.no_grad():
                        p_pos, s_pos, vp = extract_trace_step_hidden(model, enc_pos, device)
                        p_neg, s_neg, vn = extract_trace_step_hidden(model, enc_neg, device)
                        z_pos_det = head(s_pos)
                        z_neg_det = head(s_neg)
                        vp_t = torch.tensor(vp, dtype=torch.bool, device=device)
                        vn_t = torch.tensor(vn, dtype=torch.bool, device=device)
                        mw, _ = compute_sibling_match_weights(
                            p_pos, s_pos, p_neg, s_neg,
                            tau_lo=tau_lo, tau_hi=tau_hi, window=div_window,
                            valid_pos=vp_t, valid_neg=vn_t,
                        )
                    g_pos, g_neg, st = compute_pair_step_grads(
                        z_pos_det, z_neg_det,
                        kappa=kappa, beta=beta, valid_pos=vp_t, valid_neg=vn_t,
                        match_weights_neg=mw, gamma_div=gamma_div, match_anchor_weight=anchor_w,
                        loss_scale=pr_scale,
                    )
                    _, s_pos_g, _ = extract_trace_step_hidden(model, enc_pos, device)
                    (head(s_pos_g) * g_pos).sum().backward()
                    _, s_neg_g, _ = extract_trace_step_hidden(model, enc_neg, device)
                    (head(s_neg_g) * g_neg).sum().backward()
                    pair_loss_acc += st["pair_loss"]

            sync_gradients_cpu(all_params, world_size)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, float(params["max_grad_norm"])).item())
            opt.step()

            if opt_step % eval_every == 0 or opt_step == total_opt_steps:
                vm = evaluate_val_outcomes_distributed(model, head, val_items, w_pos, w_neg, device, rank, world_size)
                elapsed = (time.time() - t0) / 60.0
                row = {
                    "opt_step": opt_step,
                    "train_surv_loss": surv_loss_acc / max(1, len(local_tr)),
                    "train_pair_loss": pair_loss_acc / max(1, grad_accum_pairs // max(1, world_size)) if use_div else 0.0,
                    "grad_norm": grad_norm,
                    "lr_lora": opt.param_groups[0]["lr"],
                    "elapsed_min": elapsed,
                    **vm,
                }
                history.append(row)
                if is_main:
                    improved = vm["val_bal_nll"] < best_val
                    if improved:
                        best_val = vm["val_bal_nll"]
                        best_step = opt_step
                        save_step_value_ckpt(
                            model, head, "step", ckpt_dir / "ckpt_best.pt", metadata={"opt_step": opt_step, **vm}
                        )
                    print(
                        f"[{args.arm}] step {opt_step}/{total_opt_steps} ({elapsed:.1f}m) | "
                        f"val_bal_nll={vm['val_bal_nll']:.4f} auroc={vm['val_outcome_auroc']:.3f}"
                        f"{' *BEST*' if improved else ''}",
                        flush=True,
                    )

        if is_main:
            save_step_value_ckpt(model, head, "step", ckpt_dir / "ckpt_last.pt", metadata={"opt_step": total_opt_steps})
            meta = {
                "arm": args.arm,
                "smoke": args.smoke,
                "best_opt_step": best_step,
                "best_val_bal_nll": best_val,
                "w_pos": w_pos,
                "w_neg": w_neg,
                "n_train_traces": len(train_rows),
                "n_train_pairs": len(train_pairs),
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
