"""C005 MIL Ablations Follow-Up:
  - m3_softmin_unnorm   : Block A mixed (5k pairs), unnormalized Soft-Min -(1/k) log(sum_t exp(-k z_t)) (no 1/T)
  - m1_mean_disjoint    : Block A pass (5k) + Block B fail (5k) disjoint, Mean MIL
  - m2_hardmin_disjoint : Block A pass (5k) + Block B fail (5k) disjoint, Hard-Min MIL
  - m4_abmil_disjoint   : Block A pass (5k) + Block B fail (5k) disjoint, Gated Attention MIL (ABMIL)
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
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.clean_actprm_ablation.train import (
    build_block_ab_splits,
)
from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.heads import (
    GatedAttentionMILHead,
    aggregate_step_logits_mil,
    save_mil_ckpt,
)
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.train import (
    DIAG_EVAL_SPLITS,
    _cosine_lr_mult,
    _format_eval_log,
    _get_hidden_size,
    _load_jsonl,
    _reduce_step_stats,
    summarize_mil_eval_diagnostics,
)
from src.utils.gen_ab_lora import EncodedTrace, format_and_encode_trace, inject_lora, set_active_adapter
from src.utils.step_value_lora import (
    StepValueHead,
    broadcast_params_cpu,
    cleanup_distributed,
    extract_batch_step_hidden,
    init_distributed,
    pack_encoded_batches,
    sync_gradients_cpu,
)

ARM_SPECS: dict[str, dict[str, str]] = {
    "m3_softmin_unnorm": {"agg": "softmin_unnorm", "curation": "mixed"},
    "m1_mean_disjoint": {"agg": "m1_mil_mean", "curation": "disjoint"},
    "m2_hardmin_disjoint": {"agg": "m2_mil_hardmin", "curation": "disjoint"},
    "m4_abmil_disjoint": {"agg": "m4_mil_abmil", "curation": "disjoint"},
}
ABLATION_ARMS = tuple(ARM_SPECS.keys())


def build_ablation_head(
    arm: str,
    hidden_size: int,
    *,
    init_bias: float = 0.0,
    abmil_attn_dim: int = 128,
) -> nn.Module:
    agg = ARM_SPECS[arm]["agg"]
    if agg == "m4_mil_abmil":
        return GatedAttentionMILHead(hidden_size=hidden_size, attn_dim=abmil_attn_dim, init_bias=init_bias)
    return StepValueHead(hidden_size=hidden_size, init_bias=init_bias)


def aggregate_ablation_logits(
    z: torch.Tensor,
    arm: str,
    *,
    valid_mask: torch.Tensor | None = None,
    kappa: float = 1.0,
) -> torch.Tensor:
    agg = ARM_SPECS[arm]["agg"]
    if agg == "softmin_unnorm":
        z_f = z.float()
        if z_f.numel() == 0:
            return z_f.sum() * 0.0
        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.bool, device=z_f.device)
            z_v = z_f[vm] if bool(vm.any().item()) else z_f
        else:
            z_v = z_f
        k = float(kappa)
        # Unnormalized smooth-min WITHOUT the (1/T) length-invariance factor: -(1/k) * log(sum_t exp(-k * z_t))
        return -torch.logsumexp(-k * z_v, dim=0) / k
    return aggregate_step_logits_mil(z, agg, valid_mask=valid_mask, kappa=kappa)


def ablation_forward_and_loss(
    arm: str,
    head: nn.Module,
    step_hidden: torch.Tensor,
    y: float | int,
    *,
    valid_mask: torch.Tensor | None = None,
    kappa: float = 1.0,
) -> dict[str, torch.Tensor]:
    agg = ARM_SPECS[arm]["agg"]
    y_t = torch.as_tensor(float(y), dtype=torch.float32, device=step_hidden.device)
    if agg == "m4_mil_abmil":
        out = head(step_hidden, valid_mask=valid_mask)
        bag_logit = out["bag_logit"]
        loss = F.binary_cross_entropy_with_logits(bag_logit, y_t)
        return {
            "loss": loss,
            "bag_logit": bag_logit,
            "step_logits": out["inst_logits"],
            "attn_weights": out["attn_weights"],
            "signed_attn": out["signed_attn"],
        }
    z = head(step_hidden)
    bag_logit = aggregate_ablation_logits(z, arm, valid_mask=valid_mask, kappa=kappa)
    loss = F.binary_cross_entropy_with_logits(bag_logit, y_t)
    return {
        "loss": loss,
        "bag_logit": bag_logit,
        "step_logits": z,
    }


@torch.no_grad()
def evaluate_ablation_distributed(
    arm: str,
    model: torch.nn.Module,
    head: torch.nn.Module,
    eval_datasets: dict[str, list[dict]],
    eval_enc_by_id: dict[str, EncodedTrace],
    kappa: float,
    device: torch.device,
    rank: int,
    world_size: int,
    *,
    pad_token_id: int = 0,
    max_eval_tokens: int = 8192,
    max_eval_bs: int = 16,
) -> dict:
    agg = ARM_SPECS[arm]["agg"]
    model.eval()
    head.eval()
    t_ev = time.time()

    unique_ids: list[str] = []
    seen: set[str] = set()
    for sname in DIAG_EVAL_SPLITS:
        for r in eval_datasets[sname]:
            rid = str(r["id"])
            if rid not in seen:
                seen.add(rid)
                unique_ids.append(rid)
    unique_ids.sort(key=lambda rid: len(eval_enc_by_id[rid].input_ids))

    local_ids = unique_ids[rank::world_size]
    local_encs = [eval_enc_by_id[rid] for rid in local_ids]
    batches = pack_encoded_batches(local_encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs)

    local_scored: list[dict] = []
    for b_idx in batches:
        b_res = extract_batch_step_hidden(
            model, [local_encs[i] for i in b_idx], device, pad_token_id=pad_token_id
        )
        for i_loc, (_, s_hid, s_valid) in zip(b_idx, b_res):
            rid = local_ids[i_loc]
            enc = local_encs[i_loc]
            vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
            if agg == "m4_mil_abmil":
                out = head(s_hid, valid_mask=vmask)
                rec = {
                    "id": rid,
                    "validity_logits": [float(v) for v in out["inst_logits"].detach().cpu().tolist()],
                    "bag_logit": float(out["bag_logit"].detach().cpu().item()),
                    "attn_weights": [float(v) for v in out["attn_weights"].detach().cpu().tolist()],
                    "signed_attn": [float(v) for v in out["signed_attn"].detach().cpu().tolist()],
                    "step_valid": list(s_valid),
                    "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
                }
            else:
                z = head(s_hid)
                bag_logit = aggregate_ablation_logits(z, arm, valid_mask=vmask, kappa=kappa)
                rec = {
                    "id": rid,
                    "validity_logits": [float(v) for v in z.detach().cpu().tolist()],
                    "bag_logit": float(bag_logit.detach().cpu().item()),
                    "step_valid": list(s_valid),
                    "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
                }
            local_scored.append(rec)

    if world_size > 1 and dist.is_initialized():
        gathered: list[list[dict]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_scored)
        all_scored = [rec for sub in gathered for rec in sub]
    else:
        all_scored = local_scored

    summary_holder: list[dict | None] = [None]
    if rank == 0:
        by_id = {rec["id"]: rec for rec in all_scored}
        scored_by_split = {
            sname: {str(r["id"]): by_id[str(r["id"])] for r in eval_datasets[sname]}
            for sname in DIAG_EVAL_SPLITS
        }
        ev = summarize_mil_eval_diagnostics(eval_datasets, scored_by_split)
        ev["eval_sec"] = round(time.time() - t_ev, 2)
        summary_holder[0] = ev

    if world_size > 1 and dist.is_initialized():
        scalars = (
            [float(summary_holder[0]["val_outcome_auroc"]), float(summary_holder[0]["val_bce"])]
            if rank == 0
            else [0.0, 0.0]
        )
        dist.broadcast_object_list(scalars, src=0)
        if rank != 0:
            return {"val_outcome_auroc": scalars[0], "val_bce": scalars[1]}
    assert summary_holder[0] is not None
    return summary_holder[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=ABLATION_ARMS, required=True)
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
        if (
            (ckpt_dir / "train_metrics.json").exists()
            and (ckpt_dir / "ckpt_end.pt").exists()
            and (ckpt_dir / "ckpt_best_auroc.pt").exists()
        ):
            if is_main:
                print(f"[{args.arm}] already trained, skipping", flush=True)
            return 0

        seed = int(params["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        rows_5k = _load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
        rows_10k = _load_jsonl(Path(by_id["actprm_clean_mixed_10k_v1"]["splits_file"]))
        splits_ab = build_block_ab_splits(rows_5k, rows_10k)

        curation = ARM_SPECS[args.arm]["curation"]
        train_pairs = splits_ab["block_a_pairs"] if curation == "mixed" else splits_ab["a1_disjoint_pairs"]
        if args.smoke:
            train_pairs = train_pairs[: int(params["smoke_train_pairs"])]

        all_eval = load_clean_gate2_eval_datasets(
            cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"])
        )
        eval_datasets = {k: all_eval[k] for k in DIAG_EVAL_SPLITS}

        tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
        pad_token_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
        max_train_tokens = int(params.get("max_train_tokens", 6144))
        max_train_bs = int(params.get("max_train_bs", 8))
        max_eval_tokens = int(params.get("max_eval_tokens", 8192))
        max_eval_bs = int(params.get("max_eval_bs", 16))

        train_enc_by_id: dict[str, EncodedTrace] = {}
        for r in [p for p, _ in train_pairs] + [n for _, n in train_pairs]:
            rid = str(r["id"])
            if rid not in train_enc_by_id:
                train_enc_by_id[rid] = format_and_encode_trace(
                    r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                )
        pair_items = [(train_enc_by_id[str(p["id"])], train_enc_by_id[str(n["id"])]) for p, n in train_pairs]

        eval_enc_by_id: dict[str, EncodedTrace] = {}
        for sname in DIAG_EVAL_SPLITS:
            for r in eval_datasets[sname]:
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
        set_active_adapter(model, "step", trainable=True)
        model.to(device)

        head = build_ablation_head(
            args.arm,
            hidden_size=hidden_size,
            init_bias=float(params["init_bias"]),
            abmil_attn_dim=int(params["abmil_attn_dim"]),
        ).to(device)

        lora_params = [p for p in model.parameters() if p.requires_grad]
        head_params = list(head.parameters())
        all_params = lora_params + head_params
        broadcast_params_cpu(all_params, world_size)

        batch_pairs = int(params["smoke_batch_pairs"] if args.smoke else params["batch_pairs"])
        total_opt_steps = int(params["smoke_opt_steps"]) if args.smoke else max(1, len(pair_items) // batch_pairs)
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        num_evals = int(params["num_evals_per_epoch"])
        eval_every = 1 if args.smoke else max(1, total_opt_steps // max(1, num_evals))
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

        steps_log_path = ckpt_dir / "train_steps.jsonl"
        eval_log_path = ckpt_dir / "eval_history.jsonl"
        if is_main:
            steps_log_path.write_text("", encoding="utf-8")
            eval_log_path.write_text("", encoding="utf-8")

        ev0 = evaluate_ablation_distributed(
            args.arm,
            model,
            head,
            eval_datasets,
            eval_enc_by_id,
            kappa,
            device,
            rank,
            world_size,
            pad_token_id=pad_token_id,
            max_eval_tokens=max_eval_tokens,
            max_eval_bs=max_eval_bs,
        )
        best_auroc = float(ev0["val_outcome_auroc"])
        best_auroc_step = 0
        best_bce = float(ev0["val_bce"])
        best_bce_step = 0
        history: list[dict] = []
        if is_main:
            rec0 = {"opt_step": 0, "epoch_frac": 0.0, "elapsed_min": 0.0, **ev0}
            history.append(rec0)
            with eval_log_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(rec0) + "\n")
            print(
                f"[{args.arm}] curation={curation} agg={ARM_SPECS[args.arm]['agg']} "
                f"pairs={len(pair_items)} ({len(pair_items)*2} traces) steps={total_opt_steps} "
                f"batch_pairs={batch_pairs} eval_every={eval_every} init_bias={params['init_bias']} kappa={kappa}",
                flush=True,
            )
            print(_format_eval_log(args.arm, 0, total_opt_steps, 0.0, ev0, " *INIT*"), flush=True)
            save_mil_ckpt(
                model,
                head,
                "step",
                args.arm,
                ckpt_dir / "ckpt_best_auroc.pt",
                metadata={"opt_step": 0, "val_outcome_auroc": best_auroc, "val_bce": best_bce},
            )

        rng = random.Random(seed)
        pr_order: list[int] = []
        pr_ptr = 0

        def _next_pairs() -> list[tuple[EncodedTrace, EncodedTrace]]:
            nonlocal pr_order, pr_ptr
            out_p = []
            while len(out_p) < batch_pairs:
                if pr_ptr >= len(pr_order):
                    pr_order = list(range(len(pair_items)))
                    rng.shuffle(pr_order)
                    pr_ptr = 0
                take = min(batch_pairs - len(out_p), len(pr_order) - pr_ptr)
                out_p.extend(pair_items[i] for i in pr_order[pr_ptr : pr_ptr + take])
                pr_ptr += take
            return out_p

        t0 = time.time()
        model.train()
        head.train()
        pbar = tqdm(range(1, total_opt_steps + 1), desc=args.arm, disable=not is_main)
        for opt_step in pbar:
            t_step = time.time()
            lr_mult = _cosine_lr_mult(opt_step - 1, total_opt_steps, warmup_steps)
            cur_lr_lora = base_lr_lora * lr_mult
            cur_lr_head = base_lr_head * lr_mult
            opt.param_groups[0]["lr"] = cur_lr_lora
            opt.param_groups[1]["lr"] = cur_lr_head
            opt.zero_grad(set_to_none=True)

            pr_batch = _next_pairs()
            local_pr = [item for idx, item in enumerate(pr_batch) if (idx % world_size) == rank]
            tr_scale = float(world_size) / float(2 * len(pr_batch))

            loss_pos_sum = 0.0
            loss_neg_sum = 0.0
            n_pos_loc = 0.0
            n_neg_loc = 0.0
            tr_acc_correct = 0.0
            tr_acc_total = 0.0
            s_pos_sum = 0.0
            s_neg_sum = 0.0
            z_neg_first_sum = 0.0
            z_neg_mid_sum = 0.0
            z_neg_last_sum = 0.0
            z_neg_prof_cnt = 0.0

            if local_pr:
                tr_encs: list[EncodedTrace] = []
                tr_ys: list[float] = []
                for enc_pos, enc_neg in local_pr:
                    tr_encs.append(enc_pos)
                    tr_ys.append(1.0)
                    tr_encs.append(enc_neg)
                    tr_ys.append(0.0)
                for b_idx in pack_encoded_batches(tr_encs, max_tokens=max_train_tokens, max_bs=max_train_bs):
                    b_res = extract_batch_step_hidden(
                        model, [tr_encs[i] for i in b_idx], device, pad_token_id=pad_token_id
                    )
                    batch_loss = torch.zeros((), dtype=torch.float32, device=device)
                    for i_tr, (_, s_hid, s_valid) in zip(b_idx, b_res):
                        y_val = tr_ys[i_tr]
                        vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                        out = ablation_forward_and_loss(
                            args.arm, head, s_hid, y_val, valid_mask=vmask, kappa=kappa
                        )
                        batch_loss = batch_loss + out["loss"] * tr_scale

                        l_val = float(out["loss"].detach().item())
                        s_val = float(out["bag_logit"].detach().item())
                        z_det = out["step_logits"].detach().float()
                        z_v = z_det[vmask] if bool(vmask.any().item()) else z_det
                        tr_acc_total += 1.0
                        if y_val > 0.5:
                            loss_pos_sum += l_val
                            n_pos_loc += 1.0
                            s_pos_sum += s_val
                            tr_acc_correct += float(s_val >= 0.0)
                        else:
                            loss_neg_sum += l_val
                            n_neg_loc += 1.0
                            s_neg_sum += s_val
                            tr_acc_correct += float(s_val < 0.0)
                            if z_v.numel() >= 3:
                                z_neg_first_sum += float(z_v[0].item())
                                z_neg_mid_sum += float(z_v[1:-1].mean().item())
                                z_neg_last_sum += float(z_v[-1].item())
                                z_neg_prof_cnt += 1.0
                    batch_loss.backward()

            sync_gradients_cpu(all_params, world_size)
            max_gn = float(params["max_grad_norm"])
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, max_gn).item())
            opt.step()

            g = _reduce_step_stats(
                [
                    loss_pos_sum,
                    loss_neg_sum,
                    n_pos_loc,
                    n_neg_loc,
                    tr_acc_correct,
                    tr_acc_total,
                    s_pos_sum,
                    s_neg_sum,
                    z_neg_first_sum,
                    z_neg_mid_sum,
                    z_neg_last_sum,
                    z_neg_prof_cnt,
                ],
                world_size,
            )

            if is_main:
                l_pos = g[0] / max(1.0, g[2])
                l_neg = g[1] / max(1.0, g[3])
                l_tot = 0.5 * (l_pos + l_neg)
                tr_acc = g[4] / max(1.0, g[5])
                s_pos_m = g[6] / max(1.0, g[2])
                s_neg_m = g[7] / max(1.0, g[3])
                zn_f = (g[8] / g[11]) if g[11] > 0 else float("nan")
                zn_m = (g[9] / g[11]) if g[11] > 0 else float("nan")
                zn_l = (g[10] / g[11]) if g[11] > 0 else float("nan")

                step_rec = {
                    "opt_step": opt_step,
                    "epoch_frac": round(opt_step / float(total_opt_steps), 4),
                    "elapsed_min": round((time.time() - t0) / 60.0, 3),
                    "step_sec": round(time.time() - t_step, 2),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0,
                    "lr_lora": cur_lr_lora,
                    "lr_head": cur_lr_head,
                    "grad_norm": round(grad_norm, 4),
                    "grad_clipped": int(grad_norm > max_gn),
                    "total_loss": round(l_tot, 5),
                    "bce_pos": round(l_pos, 5),
                    "bce_neg": round(l_neg, 5),
                    "bag_logit_pos": round(s_pos_m, 4),
                    "bag_logit_neg": round(s_neg_m, 4),
                    "z_neg_first": round(zn_f, 3) if math.isfinite(zn_f) else float("nan"),
                    "z_neg_mid": round(zn_m, 3) if math.isfinite(zn_m) else float("nan"),
                    "z_neg_last": round(zn_l, 3) if math.isfinite(zn_l) else float("nan"),
                    "train_outcome_acc": round(tr_acc, 4),
                }
                with steps_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(step_rec) + "\n")

                pbar.set_postfix(bce=f"{l_tot:.3f}", acc=f"{tr_acc:.2f}", gn=f"{grad_norm:.2f}")
                if opt_step == 1 or (opt_step % log_every == 0) or opt_step == total_opt_steps:
                    print(
                        f"[{args.arm}] step {opt_step:3d}/{total_opt_steps} ({step_rec['elapsed_min']:5.1f}m) | "
                        f"bce={l_tot:.3f} (+{l_pos:.2f}/-{l_neg:.2f}) S=({s_pos_m:+.2f}/{s_neg_m:+.2f}) "
                        f"tr_acc={tr_acc:.3f} | z_neg(f/m/l)={zn_f:+.2f}/{zn_m:+.2f}/{zn_l:+.2f} | "
                        f"gn={grad_norm:.2f} lr={cur_lr_lora:.1e}",
                        flush=True,
                    )

            if (opt_step % eval_every == 0) or (opt_step == total_opt_steps):
                ev = evaluate_ablation_distributed(
                    args.arm,
                    model,
                    head,
                    eval_datasets,
                    eval_enc_by_id,
                    kappa,
                    device,
                    rank,
                    world_size,
                    pad_token_id=pad_token_id,
                    max_eval_tokens=max_eval_tokens,
                    max_eval_bs=max_eval_bs,
                )
                elapsed_min = (time.time() - t0) / 60.0
                val_auc = float(ev["val_outcome_auroc"])
                val_bce = float(ev["val_bce"])
                improved_auroc = val_auc > best_auroc
                if improved_auroc:
                    best_auroc = val_auc
                    best_auroc_step = opt_step
                    if is_main:
                        save_mil_ckpt(
                            model,
                            head,
                            "step",
                            args.arm,
                            ckpt_dir / "ckpt_best_auroc.pt",
                            metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bce": val_bce},
                        )
                if val_bce < best_bce:
                    best_bce = val_bce
                    best_bce_step = opt_step
                if opt_step == total_opt_steps and is_main:
                    save_mil_ckpt(
                        model,
                        head,
                        "step",
                        args.arm,
                        ckpt_dir / "ckpt_end.pt",
                        metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bce": val_bce},
                    )
                if is_main:
                    rec = {
                        "opt_step": opt_step,
                        "epoch_frac": round(opt_step / float(total_opt_steps), 4),
                        "elapsed_min": round(elapsed_min, 3),
                        **ev,
                    }
                    history.append(rec)
                    with eval_log_path.open("a", encoding="utf-8") as ef:
                        ef.write(json.dumps(rec) + "\n")
                    tag = " *BEST_AUROC*" if improved_auroc else ""
                    print(_format_eval_log(args.arm, opt_step, total_opt_steps, elapsed_min, ev, tag), flush=True)
                model.train()
                head.train()

        if is_main:
            summary = {
                "arm": args.arm,
                "curation": curation,
                "agg": ARM_SPECS[args.arm]["agg"],
                "smoke": args.smoke,
                "seed": seed,
                "n_train_pairs": len(pair_items),
                "n_train_traces": len(pair_items) * 2,
                "n_val_traces": len(eval_datasets["actprm_clean_val"]),
                "total_opt_steps": total_opt_steps,
                "best_auroc_step": best_auroc_step,
                "best_val_auroc": best_auroc,
                "best_bce_step": best_bce_step,
                "best_val_bce": best_bce,
                "elapsed_min": (time.time() - t0) / 60.0,
                "train_steps_log": str(steps_log_path),
                "eval_history_log": str(eval_log_path),
                "history": history,
            }
            (ckpt_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        cleanup_distributed(world_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
