"""Train C005 Option B Step-Supervised Oracles on 10,000 failed ActPRM traces (Block A + Block B fails).

Two arms (matched Qwen3.5-9B bf16 LoRA r=16/alpha=32 + StepValueHead(init_bias=0.0), 1 epoch = 312 steps):
  - r1_bce_nonfirst : per-step binary BCE over all valid steps t=1..T with y_{t*}=0 and y_{t!=t*}=1
                      (treating both t < t* and t > t* as non-first-error steps).
  - r1_softmax_1oft : 1-of-T softmax cross-entropy over error logits (-z_1, ..., -z_T) with target t*.

Both preserve the shared sign convention: lower z_t (higher -z_t) indicates the earliest error step t*.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.clean_actprm_ablation.train import (
    _load_jsonl,
    build_block_ab_splits,
)
from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.train import (
    DIAG_EVAL_SPLITS,
    _cosine_lr_mult,
    _get_hidden_size,
    _reduce_step_stats,
)
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.heads import (
    compute_all_readouts_from_record,
    save_mil_ckpt,
)
from src.utils.gen_ab_lora import EncodedTrace, format_and_encode_trace, inject_lora, set_active_adapter
from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.step_value_lora import (
    StepValueHead,
    broadcast_params_cpu,
    cleanup_distributed,
    extract_batch_step_hidden,
    init_distributed,
    pack_encoded_batches,
    sync_gradients_cpu,
)

ORACLE_ARMS = (
    "r1_bce_nonfirst",
    "r1_softmax_1oft",
)


def compute_option_b_loss(
    z: torch.Tensor,
    first_error_step: int,
    arm: str,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Compute Option B earliest-error loss for a single failed trace.

    Args:
        z: step logits [T] (lower z_t = higher probability of being the first error step)
        first_error_step: ground-truth 0-based index t* of earliest error
        arm: 'r1_bce_nonfirst' or 'r1_softmax_1oft'
        valid_mask: optional bool mask [T]

    Returns:
        (loss_scalar, is_valid_trace)
    """
    z_f = z.float()
    t_len = int(z_f.numel())
    if t_len == 0:
        return z_f.sum() * 0.0, False
    vm = (
        valid_mask.to(dtype=torch.bool, device=z_f.device)
        if valid_mask is not None
        else torch.ones(t_len, dtype=torch.bool, device=z_f.device)
    )
    fe = int(first_error_step)
    if fe < 0 or fe >= t_len or not bool(vm[fe].item()):
        return z_f.sum() * 0.0, False

    if arm == "r1_bce_nonfirst":
        targets = torch.ones(t_len, dtype=torch.float32, device=z_f.device)
        targets[fe] = 0.0
        z_v = z_f[vm]
        t_v = targets[vm]
        return F.binary_cross_entropy_with_logits(z_v, t_v, reduction="mean"), True

    if arm == "r1_softmax_1oft":
        err_logits = -z_f
        masked_err = err_logits.masked_fill(~vm, float("-inf"))
        target = torch.tensor([fe], dtype=torch.long, device=z_f.device)
        return F.cross_entropy(masked_err.unsqueeze(0), target), True

    raise ValueError(f"Unknown arm: {arm}")


@torch.no_grad()
def evaluate_option_b_diagnostics(
    model: torch.nn.Module,
    head: StepValueHead,
    arm: str,
    eval_datasets: dict[str, list[dict]],
    eval_enc_by_id: dict[str, EncodedTrace],
    device: torch.device,
    rank: int,
    world_size: int,
    *,
    pad_token_id: int,
    max_eval_tokens: int,
    max_eval_bs: int,
) -> dict:
    """Evaluate val_loss on actprm_clean_val fails + Step@1/AUROC across diagnostic splits."""
    t0 = time.time()
    model.eval()
    head.eval()

    # Only need failed traces for Option B validation loss and localization diagnostics
    failed_by_split: dict[str, list[dict]] = {}
    unique_ids: list[str] = []
    seen: set[str] = set()
    for sp, rows in eval_datasets.items():
        f_rows = [r for r in rows if int(r.get("first_error_step", -1)) >= 0]
        failed_by_split[sp] = f_rows
        for r in f_rows:
            rid = str(r["id"])
            if rid not in seen:
                seen.add(rid)
                unique_ids.append(rid)
    unique_ids.sort(key=lambda rid: len(eval_enc_by_id[rid].input_ids))

    local_ids = [rid for i, rid in enumerate(unique_ids) if (i % world_size) == rank]
    local_encs = [eval_enc_by_id[rid] for rid in local_ids]
    local_scores: dict[str, dict] = {}
    for b_idx in pack_encoded_batches(local_encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs):
        b_res = extract_batch_step_hidden(
            model, [local_encs[i] for i in b_idx], device, pad_token_id=pad_token_id
        )
        for idx_loc, (_, s_hid, s_valid) in zip(b_idx, b_res):
            rid = local_ids[idx_loc]
            z = head(s_hid)
            local_scores[rid] = {
                "validity_logits": [float(v) for v in z.detach().cpu().tolist()],
                "step_valid": list(s_valid),
            }

    if world_size > 1:
        gathered: list[dict[str, dict]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_scores)
        all_scores: dict[str, dict] = {}
        for part in gathered:
            all_scores.update(part)
    else:
        all_scores = local_scores

    # Compute validation loss on actprm_clean_val failed traces
    val_losses: list[float] = []
    for r in failed_by_split["actprm_clean_val"]:
        rec = all_scores[str(r["id"])]
        z_t = torch.tensor(rec["validity_logits"], dtype=torch.float32)
        vm = torch.tensor(rec["step_valid"], dtype=torch.bool)
        loss_t, ok = compute_option_b_loss(z_t, int(r["first_error_step"]), arm, valid_mask=vm)
        if ok:
            val_losses.append(float(loss_t.item()))

    metrics: dict = {
        "eval_sec": float(time.time() - t0),
        "val_loss": float(np.mean(val_losses)) if val_losses else float("nan"),
        "splits": {},
    }
    for sp, f_rows in failed_by_split.items():
        if not f_rows:
            continue
        ro_map: dict[str, list[list[float]]] = {"neg_logit": [], "prob_drop": [], "first_error_post": []}
        for r in f_rows:
            ro = compute_all_readouts_from_record(all_scores[str(r["id"])])
            for rk in ro_map:
                ro_map[rk].append(ro[rk])
        fe = np.array([int(r["first_error_step"]) for r in f_rows], dtype=np.int64)
        lens = np.array([len(r["steps"]) for r in f_rows], dtype=np.int64)
        ems = [np.arange(L) == f for f, L in zip(fe, lens)]
        sp_res: dict[str, dict] = {}
        for rk, sc_list in ro_map.items():
            ev = eval_scores_all_and_early(sc_list, fe, lens, ems)["all"]
            sp_res[rk] = {
                "step1": float(ev["step1"]),
                "auroc_1st": float(ev["auroc_1st"]),
                "offset": float(ev["offset"]),
            }
        metrics["splits"][sp] = sp_res

    model.train()
    head.train()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def _format_eval_log(arm: str, step: int, total_steps: int, elapsed_min: float, ev: dict, tag: str = "") -> str:
    vc = ev["splits"]["actprm_clean_val"]
    tc = ev["splits"]["actprm_clean_test"]
    pr = ev["splits"]["prm800k_test"]
    pb = ev["splits"]["processbench_test"]
    return (
        f"[{arm}] EVAL step {step}/{total_steps} ({elapsed_min:.1f}m, eval={ev['eval_sec']:.0f}s){tag}\n"
        f"  val_clean : loss={ev['val_loss']:.4f} negz={vc['neg_logit']['step1']:.3f}/{vc['neg_logit']['auroc_1st']:.3f} "
        f"drop={vc['prob_drop']['step1']:.3f}/{vc['prob_drop']['auroc_1st']:.3f}\n"
        f"  test_clean: negz={tc['neg_logit']['step1']:.3f}/{tc['neg_logit']['auroc_1st']:.3f} "
        f"drop={tc['prob_drop']['step1']:.3f}/{tc['prob_drop']['auroc_1st']:.3f} "
        f"post={tc['first_error_post']['step1']:.3f} (off={tc['neg_logit']['offset']:+.2f}/{tc['prob_drop']['offset']:+.2f})\n"
        f"  ood       : prm negz={pr['neg_logit']['step1']:.3f}/{pr['neg_logit']['auroc_1st']:.3f} "
        f"drop={pr['prob_drop']['step1']:.3f} | "
        f"pb negz={pb['neg_logit']['step1']:.3f}/{pb['neg_logit']['auroc_1st']:.3f} "
        f"drop={pb['prob_drop']['step1']:.3f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=ORACLE_ARMS, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    seed = int(params["seed"])

    rank, world_size, _, device = init_distributed()
    is_main = rank == 0

    try:
        ckpt_dir = args.out / "checkpoints" / args.arm
        if is_main:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        if (ckpt_dir / "train_metrics.json").exists() and (ckpt_dir / "ckpt_end.pt").exists():
            if is_main:
                print(f"[{args.arm}] already finished, skipping.", flush=True)
            return 0

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
        pad_token_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
        max_seq_len = int(ms["max_seq_len"])
        max_train_tokens = int(params.get("max_train_tokens", 6144))
        max_train_bs = int(params.get("max_train_bs", 8))
        max_eval_tokens = int(params.get("max_eval_tokens", 8192))
        max_eval_bs = int(params.get("max_eval_bs", 16))

        rows_5k = _load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
        rows_10k = _load_jsonl(Path(by_id["actprm_clean_mixed_10k_v1"]["splits_file"]))
        splits_ab = build_block_ab_splits(rows_5k, rows_10k)
        train_fail_rows = splits_ab["r1_failed_traces"]
        if args.smoke:
            train_fail_rows = train_fail_rows[: int(params["smoke_train_traces"])]

        train_items: list[tuple[EncodedTrace, int]] = [
            (
                format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False),
                int(r["first_error_step"]),
            )
            for r in train_fail_rows
        ]

        all_eval_datasets = load_clean_gate2_eval_datasets(
            cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"])
        )
        eval_datasets = {k: all_eval_datasets[k] for k in DIAG_EVAL_SPLITS}
        eval_enc_by_id: dict[str, EncodedTrace] = {}
        for rows in eval_datasets.values():
            for r in rows:
                if int(r.get("first_error_step", -1)) < 0:
                    continue
                rid = str(r["id"])
                if rid not in eval_enc_by_id:
                    eval_enc_by_id[rid] = format_and_encode_trace(
                        r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                    )

        load_kwargs: dict = {"dtype": torch.bfloat16}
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
        model.to(device)
        lora_params = set_active_adapter(model, "step", trainable=True)
        head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"])).to(device)
        head_params = list(head.parameters())
        all_params = lora_params + head_params
        broadcast_params_cpu(all_params, world_size)

        batch_traces = int(params["smoke_batch_traces"]) if args.smoke else int(params["batch_traces"])
        total_opt_steps = int(params["smoke_opt_steps"]) if args.smoke else max(1, len(train_items) // batch_traces)
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        eval_every = 1 if args.smoke else max(1, total_opt_steps // int(params["num_evals_per_epoch"]))
        log_every = 1 if args.smoke else int(params.get("log_every", 10))

        base_lr_lora = float(params["lr_lora"])
        base_lr_head = float(params["lr_head"])
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": base_lr_lora, "weight_decay": float(params["weight_decay"])},
                {"params": head_params, "lr": base_lr_head, "weight_decay": float(params["weight_decay"])},
            ]
        )

        steps_log_path = ckpt_dir / "train_steps.jsonl"
        eval_log_path = ckpt_dir / "eval_history.jsonl"
        if is_main:
            steps_log_path.write_text("", encoding="utf-8")
            eval_log_path.write_text("", encoding="utf-8")
            print(
                f"[{args.arm}] traces={len(train_items)} (100% failed, Block A+B) steps={total_opt_steps} "
                f"batch_traces={batch_traces} eval_every={eval_every} init_bias={params['init_bias']}",
                flush=True,
            )

        ev0 = evaluate_option_b_diagnostics(
            model, head, args.arm, eval_datasets, eval_enc_by_id, device, rank, world_size,
            pad_token_id=pad_token_id, max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
        )
        best_val_loss = float(ev0["val_loss"])
        best_val_step = 0
        eval_history: list[dict] = [{"opt_step": 0, "elapsed_min": 0.0, **ev0}]
        if is_main:
            with eval_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(eval_history[0]) + "\n")
            print(_format_eval_log(args.arm, 0, total_opt_steps, 0.0, ev0, tag=" *INIT*"), flush=True)
            save_mil_ckpt(
                model, head, "step", args.arm, ckpt_dir / "ckpt_best_val.pt",
                metadata={"opt_step": 0, "val_loss": best_val_loss},
            )

        rng = random.Random(seed)
        order: list[int] = []
        ptr = 0

        def _next_batch(n: int) -> list[tuple[EncodedTrace, int]]:
            nonlocal order, ptr
            out = []
            while len(out) < n:
                if ptr >= len(order):
                    order = list(range(len(train_items)))
                    rng.shuffle(order)
                    ptr = 0
                take = min(n - len(out), len(order) - ptr)
                out.extend(train_items[i] for i in order[ptr : ptr + take])
                ptr += take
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

            tr_batch = _next_batch(batch_traces)
            local_tr = [item for idx, item in enumerate(tr_batch) if (idx % world_size) == rank]
            tr_scale = float(world_size) / float(len(tr_batch))
            local_encs = [enc for enc, _ in local_tr]

            loss_sum = 0.0
            n_ok = 0.0
            tr_hit = 0.0
            z_fe_sum = 0.0
            z_other_sum = 0.0
            z_other_cnt = 0.0
            z_last_sum = 0.0

            for b_idx in pack_encoded_batches(local_encs, max_tokens=max_train_tokens, max_bs=max_train_bs):
                b_res = extract_batch_step_hidden(
                    model, [local_encs[i] for i in b_idx], device, pad_token_id=pad_token_id
                )
                batch_loss = torch.zeros((), dtype=torch.float32, device=device)
                for i_tr, (_, s_hid, s_valid) in zip(b_idx, b_res):
                    fe = local_tr[i_tr][1]
                    z_t = head(s_hid)
                    vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                    l_t, ok = compute_option_b_loss(z_t, fe, args.arm, valid_mask=vmask)
                    if ok:
                        batch_loss = batch_loss + l_t * tr_scale
                        loss_sum += float(l_t.detach().item())
                        n_ok += 1.0
                        z_det = z_t.detach().float()
                        masked_z = z_det.masked_fill(~vmask, float("inf"))
                        if int(masked_z.argmin().item()) == fe:
                            tr_hit += 1.0
                        z_fe_sum += float(z_det[fe].item())
                        other_mask = vmask.clone()
                        other_mask[fe] = False
                        if other_mask.any():
                            z_other_sum += float(z_det[other_mask].sum().item())
                            z_other_cnt += float(other_mask.sum().item())
                        valid_idx = torch.where(vmask)[0]
                        z_last_sum += float(z_det[valid_idx[-1]].item())
                if batch_loss.requires_grad:
                    batch_loss.backward()

            sync_gradients_cpu(all_params, world_size)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, float(params["max_grad_norm"])).item())
            opt.step()

            g = _reduce_step_stats(
                [loss_sum, n_ok, tr_hit, z_fe_sum, z_other_sum, z_other_cnt, z_last_sum],
                world_size,
            )
            elapsed_min = (time.time() - t0) / 60.0
            n_g = max(1.0, g[1])
            step_rec = {
                "opt_step": opt_step,
                "elapsed_min": elapsed_min,
                "loss": g[0] / n_g,
                "tr_step1": g[2] / n_g,
                "z_fe": g[3] / n_g,
                "z_other": g[4] / max(1.0, g[5]),
                "z_last": g[6] / n_g,
                "grad_norm": grad_norm,
                "lr_lora": opt.param_groups[0]["lr"],
            }
            if is_main:
                with steps_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(step_rec) + "\n")
                if opt_step == 1 or opt_step % log_every == 0 or opt_step == total_opt_steps:
                    print(
                        f"[{args.arm}] step {opt_step:3d}/{total_opt_steps} ({elapsed_min:5.1f}m) | "
                        f"loss={step_rec['loss']:.4f} tr_step1={step_rec['tr_step1']:.3f} | "
                        f"z(fe/other/last)={step_rec['z_fe']:+.2f}/{step_rec['z_other']:+.2f}/{step_rec['z_last']:+.2f} | "
                        f"gn={grad_norm:.2f} lr={step_rec['lr_lora']:.1e}",
                        flush=True,
                    )

            if opt_step % eval_every == 0 or opt_step == total_opt_steps:
                ev = evaluate_option_b_diagnostics(
                    model, head, args.arm, eval_datasets, eval_enc_by_id, device, rank, world_size,
                    pad_token_id=pad_token_id, max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
                )
                elapsed_min = (time.time() - t0) / 60.0
                ev_row = {"opt_step": opt_step, "elapsed_min": elapsed_min, **ev}
                eval_history.append(ev_row)
                vloss = float(ev["val_loss"])
                improved = np.isfinite(vloss) and vloss < best_val_loss
                tag = ""
                if improved:
                    best_val_loss = vloss
                    best_val_step = opt_step
                    tag = " *BEST_VAL*"
                    if is_main:
                        save_mil_ckpt(
                            model, head, "step", args.arm, ckpt_dir / "ckpt_best_val.pt",
                            metadata={"opt_step": opt_step, "val_loss": best_val_loss},
                        )
                if is_main:
                    with eval_log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(ev_row) + "\n")
                    print(_format_eval_log(args.arm, opt_step, total_opt_steps, elapsed_min, ev, tag=tag), flush=True)

        if is_main:
            save_mil_ckpt(
                model, head, "step", args.arm, ckpt_dir / "ckpt_end.pt",
                metadata={"opt_step": total_opt_steps, "val_loss": float(eval_history[-1]["val_loss"])},
            )
            meta = {
                "arm": args.arm,
                "smoke": args.smoke,
                "total_opt_steps": total_opt_steps,
                "best_val_step": best_val_step,
                "best_val_loss": best_val_loss,
                "elapsed_min": (time.time() - t0) / 60.0,
                "history": eval_history,
            }
            (ckpt_dir / "train_metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
        return 0
    finally:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    raise SystemExit(main())
