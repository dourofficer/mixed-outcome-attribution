"""Train one C005 discriminative step-validity LoRA arm on PRM800K outcomes.

Arms:
    pooled_survival      class-balanced noisy-OR survival BCE over all 8,301 PRM800K train traces
    within_task_hybrid   pooled_survival + within-task PURE soft-min pairwise margin on 2,851 I_mix pairs
    divergence_aligned   within_task_hybrid + online stop-grad sibling embedding match anchor & steering

Inputs
    --config   config.resolved.yaml
    --out      output directory
    --arm      arm name
    --smoke    run minimal steps on small subset

Outputs
    <out>/checkpoints/<arm>/ckpt_best.pt       best val balanced-survival-NLL checkpoint (LoRA + head)
    <out>/checkpoints/<arm>/ckpt_last.pt       final checkpoint
    <out>/checkpoints/<arm>/train_metrics.json training and label-free validation history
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
    build_prm800k_train_and_pairs,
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


ARMS = ("pooled_survival", "within_task_hybrid", "divergence_aligned")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _get_hidden_size(model: torch.nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size") and cfg.hidden_size is not None:
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError(f"Could not determine hidden_size from config {type(cfg).__name__}")


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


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
    """Evaluate label-free outcome NLL (balanced & population) and outcome AUROC sharded across ranks."""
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

    if not all_rows:
        return {"val_bal_nll": float("nan"), "val_raw_nll": float("nan"), "val_pop_nll": float("nan"), "val_outcome_auroc": float("nan")}

    bal_nll = float(np.mean([r[0] for r in all_rows]))
    raw_nll = float(np.mean([r[1] for r in all_rows]))
    log_p1_t = torch.tensor([r[2] for r in all_rows], dtype=torch.float32)
    y_t = torch.tensor([r[3] for r in all_rows], dtype=torch.float32)
    pop_nll = float(population_nll_from_log_p_pass(log_p1_t, y_t, w_pos=w_pos, w_neg=w_neg).mean().item())
    auroc = float(binary_auroc(y_t.numpy(), log_p1_t.numpy()))
    return {
        "val_bal_nll": bal_nll,
        "val_raw_nll": raw_nll,
        "val_pop_nll": pop_nll,
        "val_outcome_auroc": auroc,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    rank, world_size, _, device = init_distributed()
    is_main = rank == 0

    try:
        cfg = yaml.safe_load(args.config.read_text())
        by_ds = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
        prm_setup = by_ds["prm800k_auto_outcome_1500x8_v1"]
        ms = cfg["setup"]["model"]["content"]
        params = cfg["params"]

        seed = int(params["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        all_prm = _load_jsonl(Path(prm_setup["splits_file"]))
        train_rows_raw = [r for r in all_prm if r["split"] == "train_mc"]
        val_rows_raw = [r for r in all_prm if r["split"] == "val"]

        train_rows, train_pairs, (w_pos, w_neg) = build_prm800k_train_and_pairs(train_rows_raw)
        if args.smoke:
            # Keep mixed tasks so both survival and pairs are exercised cleanly in smoke
            n_sm_tr = int(params["smoke_train_traces"])
            pos_sm = [r for r in train_rows if int(r["outcome_y"]) == 1][: n_sm_tr // 2]
            neg_sm = [r for r in train_rows if int(r["outcome_y"]) == 0][: n_sm_tr // 2]
            train_rows = pos_sm + neg_sm
            train_pairs = train_pairs[: int(params["smoke_train_pairs"])]
            n_sm_val = int(params["smoke_val_traces"])
            vpos = [r for r in val_rows_raw if int(r["outcome_y"]) == 1][: n_sm_val // 2]
            vneg = [r for r in val_rows_raw if int(r["outcome_y"]) == 0][: n_sm_val // 2]
            val_rows_raw = vpos + vneg

        tok = AutoTokenizer.from_pretrained(ms["model_path"])
        max_seq_len = int(ms["max_seq_len"])

        if is_main:
            print(
                f"[{args.arm}] Encoding {len(train_rows)} train traces, {len(train_pairs)} I_mix pairs, "
                f"{len(val_rows_raw)} val traces (w_pos={w_pos:.3f}, w_neg={w_neg:.3f}, world_size={world_size})",
                flush=True,
            )

        # Deduplicate trace tokenization by id (pairs reference traces already in train_rows)
        enc_by_id: dict[str, EncodedTrace] = {}
        needed_rows = list(train_rows) + [p for p, _ in train_pairs] + [n for _, n in train_pairs] + list(val_rows_raw)
        for r in needed_rows:
            rid = str(r["id"])
            if rid not in enc_by_id:
                enc_by_id[rid] = format_and_encode_trace(
                    r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                )

        train_items = [(enc_by_id[str(r["id"])], int(r["outcome_y"])) for r in train_rows]
        pair_items = [(enc_by_id[str(p["id"])], enc_by_id[str(n["id"])]) for p, n in train_pairs]
        val_items = [(enc_by_id[str(r["id"])], int(r["outcome_y"])) for r in val_rows_raw]

        # Load backbone in bf16 and drop lm_head immediately to save ~2GB VRAM/GPU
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
                f"[{args.arm}] Backbone ready: hidden={hidden_size}, LoRA layers={len(replaced)} "
                f"({n_lora/1e6:.2f}M params), head={sum(p.numel() for p in head_params)} params",
                flush=True,
            )

        epochs = 1 if args.smoke else int(params["epochs"])
        grad_accum_traces = int(params["smoke_grad_accum_traces"]) if args.smoke else int(params["grad_accum_traces"])
        grad_accum_pairs = int(params["smoke_grad_accum_pairs"]) if args.smoke else int(params["grad_accum_pairs"])
        if grad_accum_traces % world_size != 0:
            raise ValueError(f"grad_accum_traces={grad_accum_traces} must be divisible by world_size={world_size}")
        if args.arm != "pooled_survival" and grad_accum_pairs % world_size != 0:
            raise ValueError(f"grad_accum_pairs={grad_accum_pairs} must be divisible by world_size={world_size}")

        traces_per_rank = grad_accum_traces // world_size
        pairs_per_rank = grad_accum_pairs // world_size

        steps_per_epoch = max(1, len(train_items) // grad_accum_traces)
        total_opt_steps = int(params["smoke_opt_steps"]) if args.smoke else (epochs * steps_per_epoch)
        warmup_steps = max(1, int(round(float(params["warmup_ratio"]) * total_opt_steps)))
        eval_every = 1 if args.smoke else max(1, int(params["eval_every"]))

        lr_lora = float(params["lr_lora"])
        lr_head = float(params["lr_head"])
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": lr_lora},
                {"params": head_params, "lr": lr_head},
            ],
            weight_decay=float(params["weight_decay"]),
        )

        # Pairwise & divergence hyperparameters
        use_pairs = args.arm in ("within_task_hybrid", "divergence_aligned")
        use_div = args.arm == "divergence_aligned"
        lambda_pair = float(params["lambda_pair"])
        kappa = float(params["softmin_kappa"])
        beta = float(params["pair_beta"])
        tau_lo = float(params["div_tau_lo"])
        tau_hi = float(params["div_tau_hi"])
        div_window = int(params["div_window"])
        gamma_div = float(params["div_gamma"]) if use_div else 0.0
        match_anchor_w = float(params["div_match_anchor_weight"]) if use_div else 0.0
        max_grad_norm = float(params["max_grad_norm"])

        ckpt_dir = args.out / "checkpoints" / args.arm
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "ckpt_best.pt"
        last_path = ckpt_dir / "ckpt_last.pt"

        # Step 0 baseline validation
        t0 = time.time()
        val0 = evaluate_val_outcomes_distributed(model, head, val_items, w_pos, w_neg, device, rank, world_size)
        best_val_nll = val0["val_bal_nll"]
        best_step = 0
        history: list[dict] = [{"opt_step": 0, **val0, "elapsed_min": 0.0}]
        if is_main:
            print(
                f"[{args.arm}] step 0/{total_opt_steps} | val_bal_nll={val0['val_bal_nll']:.4f} "
                f"val_pop_nll={val0['val_pop_nll']:.4f} val_auroc={val0['val_outcome_auroc']:.4f}",
                flush=True,
            )
            save_step_value_ckpt(model, head, "step", best_path, metadata={"arm": args.arm, "opt_step": 0, **val0})

        # Deterministic synchronized stream indices across ranks
        rng = np.random.default_rng(seed + ARMS.index(args.arm) * 101)
        trace_order: list[int] = []
        for _ in range(epochs + 2):
            trace_order.extend(rng.permutation(len(train_items)).tolist())
        pair_order: list[int] = []
        if use_pairs and len(pair_items) > 0:
            needed_pairs = total_opt_steps * grad_accum_pairs + len(pair_items)
            while len(pair_order) < needed_pairs:
                pair_order.extend(rng.permutation(len(pair_items)).tolist())

        trace_cursor = 0
        pair_cursor = 0
        model.train()
        head.train()
        opt.zero_grad(set_to_none=True)

        pbar = tqdm(total=total_opt_steps, desc=f"train/{args.arm}", disable=not is_main)
        all_div_sims: list[float] = []

        for opt_step in range(1, total_opt_steps + 1):
            mult = _cosine_lr_mult(opt_step - 1, total_opt_steps, warmup_steps)
            opt.param_groups[0]["lr"] = lr_lora * mult
            opt.param_groups[1]["lr"] = lr_head * mult

            # 1. Pooled class-balanced survival traces
            batch_tr = trace_order[trace_cursor : trace_cursor + grad_accum_traces]
            trace_cursor += grad_accum_traces
            my_tr = batch_tr[rank * traces_per_rank : (rank + 1) * traces_per_rank]

            surv_loss_sum = 0.0
            for ti in my_tr:
                enc, y = train_items[ti]
                _, s_hid, s_valid = extract_trace_step_hidden(model, enc, device)
                z = head(s_hid)
                vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                nll, _ = survival_nll_from_validity_logits(z, float(y), valid_mask=vmask)
                w = w_pos if y == 1 else w_neg
                scaled = (nll * float(w)) / float(traces_per_rank)
                scaled.backward()
                surv_loss_sum += float(nll.detach().item() * w)

            # 2. Within-task pairwise soft-min (+ optional divergence alignment) via exact 2-phase backprop
            pair_loss_sum = 0.0
            anchor_loss_sum = 0.0
            pair_acc_sum = 0.0
            match_frac_sum = 0.0
            if use_pairs and pairs_per_rank > 0 and len(pair_items) > 0:
                batch_pr = pair_order[pair_cursor : pair_cursor + grad_accum_pairs]
                pair_cursor += grad_accum_pairs
                my_pr = batch_pr[rank * pairs_per_rank : (rank + 1) * pairs_per_rank]

                for pi in my_pr:
                    enc_pos, enc_neg = pair_items[pi]
                    # Phase 1: no_grad forward to compute detached logits and stop-grad sibling match weights
                    with torch.no_grad():
                        p_pos, s_pos, vp = extract_trace_step_hidden(model, enc_pos, device)
                        p_neg, s_neg, vn = extract_trace_step_hidden(model, enc_neg, device)
                        vp_t = torch.tensor(vp, dtype=torch.bool, device=device)
                        vn_t = torch.tensor(vn, dtype=torch.bool, device=device)
                        z_pos_det = head(s_pos)
                        z_neg_det = head(s_neg)
                        mw_neg = None
                        if use_div:
                            mw_neg, raw_sims = compute_sibling_match_weights(
                                p_pos,
                                s_pos,
                                p_neg,
                                s_neg,
                                tau_lo=tau_lo,
                                tau_hi=tau_hi,
                                window=div_window,
                                valid_pos=vp_t,
                                valid_neg=vn_t,
                            )
                            match_frac_sum += float((mw_neg > 0.0).float().mean().item())
                            if len(all_div_sims) < 4096:
                                all_div_sims.extend(raw_sims.detach().cpu().tolist())

                    g_pos, g_neg, pstats = compute_pair_step_grads(
                        z_pos_det,
                        z_neg_det,
                        kappa=kappa,
                        beta=beta,
                        valid_pos=vp_t,
                        valid_neg=vn_t,
                        match_weights_neg=mw_neg,
                        gamma_div=gamma_div,
                        match_anchor_weight=match_anchor_w,
                        loss_scale=lambda_pair / float(pairs_per_rank),
                    )
                    pair_loss_sum += pstats["pair_loss"]
                    anchor_loss_sum += pstats["anchor_loss"]
                    pair_acc_sum += pstats["pair_acc"]

                    # Phase 2: single-trace grad forward + exact chain-rule backward
                    _, s_pos_g, _ = extract_trace_step_hidden(model, enc_pos, device)
                    (head(s_pos_g) * g_pos).sum().backward()

                    _, s_neg_g, _ = extract_trace_step_hidden(model, enc_neg, device)
                    (head(s_neg_g) * g_neg).sum().backward()

            sync_gradients_cpu(all_params, world_size)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, max_grad_norm).item())
            opt.step()
            opt.zero_grad(set_to_none=True)
            pbar.update(1)

            if opt_step % eval_every == 0 or opt_step == total_opt_steps:
                val_m = evaluate_val_outcomes_distributed(
                    model, head, val_items, w_pos, w_neg, device, rank, world_size
                )
                elapsed_min = (time.time() - t0) / 60.0
                rec = {
                    "opt_step": opt_step,
                    "train_surv_loss": surv_loss_sum / max(1, len(my_tr)),
                    "train_pair_loss": (pair_loss_sum / pairs_per_rank) if use_pairs else 0.0,
                    "train_anchor_loss": (anchor_loss_sum / pairs_per_rank) if use_div else 0.0,
                    "train_pair_acc": (pair_acc_sum / pairs_per_rank) if use_pairs else 0.0,
                    "train_match_frac": (match_frac_sum / pairs_per_rank) if use_div else 0.0,
                    "grad_norm": grad_norm,
                    "lr_lora": opt.param_groups[0]["lr"],
                    "elapsed_min": elapsed_min,
                    **val_m,
                }
                history.append(rec)
                improved = val_m["val_bal_nll"] < best_val_nll - 1e-6
                if improved:
                    best_val_nll = val_m["val_bal_nll"]
                    best_step = opt_step
                if is_main:
                    star = " *" if improved else ""
                    extra = (
                        f" pair_l={rec['train_pair_loss']:.3f} pacc={rec['train_pair_acc']:.2f}"
                        if use_pairs
                        else ""
                    )
                    if use_div:
                        extra += f" anch={rec['train_anchor_loss']:.3f} mfrac={rec['train_match_frac']:.2f}"
                    print(
                        f"[{args.arm}] step {opt_step}/{total_opt_steps} ({elapsed_min:.1f}m) | "
                        f"surv={rec['train_surv_loss']:.3f}{extra} | "
                        f"val_bal={val_m['val_bal_nll']:.4f} val_pop={val_m['val_pop_nll']:.4f} "
                        f"val_auroc={val_m['val_outcome_auroc']:.4f}{star}",
                        flush=True,
                    )
                    if improved:
                        save_step_value_ckpt(model, head, "step", best_path, metadata={"arm": args.arm, **rec})

        pbar.close()

        if is_main:
            save_step_value_ckpt(
                model, head, "step", last_path, metadata={"arm": args.arm, "opt_step": total_opt_steps}
            )
            div_summary = {}
            if all_div_sims:
                arr = np.asarray(all_div_sims, dtype=np.float64)
                div_summary = {
                    "n_steps_sampled": int(len(arr)),
                    "q25": float(np.quantile(arr, 0.25)),
                    "q50": float(np.quantile(arr, 0.50)),
                    "q75": float(np.quantile(arr, 0.75)),
                    "q90": float(np.quantile(arr, 0.90)),
                    "frac_above_tau_lo": float(np.mean(arr >= tau_lo)),
                }
                print(
                    f"[{args.arm}] sibling step_minus_prompt cosine quantiles: "
                    f"q25={div_summary['q25']:.3f} q50={div_summary['q50']:.3f} "
                    f"q75={div_summary['q75']:.3f} q90={div_summary['q90']:.3f} "
                    f"(frac >= {tau_lo}: {div_summary['frac_above_tau_lo']:.3f})",
                    flush=True,
                )
            metrics_payload = {
                "arm": args.arm,
                "smoke": args.smoke,
                "best_opt_step": best_step,
                "best_val_bal_nll": best_val_nll,
                "w_pos": w_pos,
                "w_neg": w_neg,
                "total_opt_steps": total_opt_steps,
                "elapsed_min": (time.time() - t0) / 60.0,
                "div_sim_summary": div_summary,
                "history": history,
            }
            (ckpt_dir / "train_metrics.json").write_text(json.dumps(metrics_payload, indent=2) + "\n")
            print(
                f"[{args.arm}] Training complete in {(time.time()-t0)/60.0:.2f}m "
                f"(best @ step {best_step}, val_bal_nll={best_val_nll:.4f})",
                flush=True,
            )
        if world_size > 1:
            dist.barrier()
    finally:
        cleanup_distributed(world_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
