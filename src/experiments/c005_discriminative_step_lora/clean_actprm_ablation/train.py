"""C005 Clean ActPRM 5k Controlled Ablation: R1, A1, A3, A4.

Uses frozen actprm_clean_mixed_10k_v1 split into two disjoint 5,000-task mixed halves:
  - Block A: tasks in actprm_clean_mixed_5k_v1 (5k pass + 5k fail; identical to gate2_clean_actprm)
  - Block B: remaining 5k tasks in actprm_clean_mixed_10k_v1 (5k pass + 5k fail; 0 task overlap)

Arms (all 10,000 traces, 1 epoch = 312 opt steps at batch 32, identical StepValueHead, no class weights):
  - r1_step_supervised : Block A+B fails (10k failed traces), prefix-valid step BCE (ceiling)
  - a1_surv_disjoint   : Block A pass (5k) + Block B fail (5k), unweighted L_surv
  - a3_surv_pair       : Block A (5k mixed pairs), L_surv + 0.5 * L_pair (PURE only, gamma=0, no matcher)
  - a4_surv_match      : Block A (5k mixed pairs), L_surv + 0.125 * L_match (prefix anchor only, no PURE)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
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

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.train import (
    DIAG_EVAL_SPLITS,
    _cosine_lr_mult,
    _format_eval_log,
    _get_hidden_size,
    _reduce_step_stats,
    evaluate_diagnostics_distributed,
)
from src.utils.gen_ab_lora import EncodedTrace, format_and_encode_trace, inject_lora, set_active_adapter
from src.utils.step_value_lora import (
    StepValueHead,
    broadcast_params_cpu,
    cleanup_distributed,
    compute_pair_step_grads,
    compute_sibling_match_weights,
    extract_batch_step_hidden,
    init_distributed,
    pack_encoded_batches,
    prefix_valid_step_bce,
    save_step_value_ckpt,
    survival_nll_from_validity_logits,
    sync_gradients_cpu,
)

ARMS = (
    "r1_step_supervised",
    "a1_surv_disjoint",
    "a3_surv_pair",
    "a4_surv_match",
)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_block_ab_splits(rows_5k: list[dict], rows_10k: list[dict]) -> dict[str, list]:
    """Partition 10k clean mixed train_mc into Block A (5k tasks) and disjoint Block B (5k tasks).

    Returns dict with:
      - block_a_pairs : list[(pos_row, neg_row)] length 5000
      - block_b_pairs : list[(pos_row, neg_row)] length 5000
      - a1_disjoint_pairs : list[(pos_row_from_A, neg_row_from_B)] length 5000 (0 task overlap)
      - r1_failed_traces : list[neg_row] length 10000 (all fails from A + B, all fe >= 0)
    """
    t5 = {str(r["task_id"]) for r in rows_5k if r.get("split") == "train_mc"}
    tr10 = [r for r in rows_10k if r.get("split") == "train_mc"]

    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for r in tr10:
        by_task[str(r["task_id"])].append(r)

    block_a_pairs: list[tuple[dict, dict]] = []
    block_b_pairs: list[tuple[dict, dict]] = []
    for tid in sorted(by_task):
        grp = by_task[tid]
        pos = [r for r in grp if int(r["outcome_y"]) == 1]
        neg = [r for r in grp if int(r["outcome_y"]) == 0]
        if len(pos) != 1 or len(neg) != 1:
            raise ValueError(f"Expected 1 pass + 1 fail for mixed task {tid}, got pos={len(pos)} neg={len(neg)}")
        if int(neg[0]["first_error_step"]) < 0:
            raise ValueError(f"Clean failed trace missing first_error_step for task {tid}")
        if tid in t5:
            block_a_pairs.append((pos[0], neg[0]))
        else:
            block_b_pairs.append((pos[0], neg[0]))

    if len(block_a_pairs) != len(block_b_pairs):
        raise ValueError(f"Expected equal Block A/B sizes, got A={len(block_a_pairs)} B={len(block_b_pairs)}")

    a_pos = [p for p, _ in block_a_pairs]
    b_neg = [n for _, n in block_b_pairs]
    a_tids = {str(r["task_id"]) for r in a_pos}
    b_tids = {str(r["task_id"]) for r in b_neg}
    if a_tids & b_tids:
        raise ValueError(f"Block A and Block B share {len(a_tids & b_tids)} tasks!")

    a1_disjoint_pairs = list(zip(a_pos, b_neg))
    r1_failed_traces = [n for _, n in block_a_pairs] + [n for _, n in block_b_pairs]
    return {
        "block_a_pairs": block_a_pairs,
        "block_b_pairs": block_b_pairs,
        "a1_disjoint_pairs": a1_disjoint_pairs,
        "r1_failed_traces": r1_failed_traces,
    }


def compute_match_anchor_loss(
    z_neg: torch.Tensor,
    match_weights_neg: torch.Tensor,
    valid_neg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Direct stop-grad matched-prefix validity anchor loss (no PURE / no pairwise contrast).

        L_match = sum_t m_t^- * softplus(-z_t^-) / (sum_t m_t^- + 1e-6)

    Mathematically identical to the anchor term inside pairwise_softmin_loss, decoupled from L_pair.
    """
    z_f = z_neg.float()
    mw = match_weights_neg.detach().float().to(device=z_f.device)
    if valid_neg is not None:
        mw = mw * valid_neg.to(dtype=torch.float32, device=z_f.device)
    m_sum = mw.sum()
    m_sum_val = float(m_sum.item())
    if m_sum_val <= 1e-6:
        return z_f.sum() * 0.0, 0.0
    loss = (mw * F.softplus(-z_f)).sum() / (m_sum + 1e-6)
    return loss, m_sum_val


@torch.no_grad()
def _eval_val_step_nll_distributed(
    model: torch.nn.Module,
    head: StepValueHead,
    val_rows: list[dict],
    eval_enc_by_id: dict[str, EncodedTrace],
    device: torch.device,
    rank: int,
    world_size: int,
    *,
    pad_token_id: int,
    max_eval_tokens: int,
    max_eval_bs: int,
) -> float:
    """Compute mean prefix-valid step NLL over actprm_clean_val failed traces (for R1 checkpointing)."""
    model.eval()
    head.eval()
    failed_val = [r for r in val_rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    failed_val.sort(key=lambda r: len(eval_enc_by_id[str(r["id"])].input_ids))
    local_rows = [r for i, r in enumerate(failed_val) if (i % world_size) == rank]
    local_encs = [eval_enc_by_id[str(r["id"])] for r in local_rows]

    nll_sum = 0.0
    n_cnt = 0.0
    for b_idx in pack_encoded_batches(local_encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs):
        b_res = extract_batch_step_hidden(model, [local_encs[i] for i in b_idx], device, pad_token_id=pad_token_id)
        for i_loc, (_, s_hid, s_valid) in zip(b_idx, b_res):
            r = local_rows[i_loc]
            z = head(s_hid)
            vm = torch.tensor(s_valid, dtype=torch.bool, device=device)
            nll, n_sup = prefix_valid_step_bce(z, int(r["first_error_step"]), valid_mask=vm)
            if n_sup > 0:
                nll_sum += float(nll.item())
                n_cnt += 1.0
    g = _reduce_step_stats([nll_sum, n_cnt], world_size)
    return float(g[0] / max(1.0, g[1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    seed = int(params["seed"])

    rank, world_size, local_rank, device = init_distributed()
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

        smoke_n_pairs = int(params["smoke_train_pairs"])
        is_r1 = args.arm == "r1_step_supervised"
        use_pair_loss = args.arm == "a3_surv_pair"
        use_match_loss = args.arm == "a4_surv_match"

        if is_r1:
            train_fail_rows = splits_ab["r1_failed_traces"]
            if args.smoke:
                train_fail_rows = train_fail_rows[: smoke_n_pairs * 2]
            train_fail_items: list[tuple[EncodedTrace, int]] = [
                (
                    format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False),
                    int(r["first_error_step"]),
                )
                for r in train_fail_rows
            ]
            pair_items: list[tuple[EncodedTrace, EncodedTrace]] = []
            n_train_traces = len(train_fail_items)
            n_train_pairs = 0
        else:
            raw_pairs = splits_ab["a1_disjoint_pairs"] if args.arm == "a1_surv_disjoint" else splits_ab["block_a_pairs"]
            if args.smoke:
                raw_pairs = raw_pairs[:smoke_n_pairs]
            pair_items = [
                (
                    format_and_encode_trace(p["prompt"], p["steps"], tok, max_seq_len=max_seq_len, append_eos=False),
                    format_and_encode_trace(n["prompt"], n["steps"], tok, max_seq_len=max_seq_len, append_eos=False),
                )
                for p, n in raw_pairs
            ]
            train_fail_items = []
            n_train_traces = len(pair_items) * 2
            n_train_pairs = len(pair_items)

        all_eval_datasets = load_clean_gate2_eval_datasets(
            cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"])
        )
        eval_datasets = {k: all_eval_datasets[k] for k in DIAG_EVAL_SPLITS}
        eval_enc_by_id: dict[str, EncodedTrace] = {}
        for rows in eval_datasets.values():
            for r in rows:
                rid = str(r["id"])
                if rid not in eval_enc_by_id:
                    eval_enc_by_id[rid] = format_and_encode_trace(
                        r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                    )

        w_pos, w_neg = 1.0, 1.0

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

        batch_pairs = int(params["smoke_batch_pairs"]) if args.smoke else int(params["batch_pairs"])
        batch_traces = batch_pairs * 2
        total_opt_steps = int(params["smoke_opt_steps"]) if args.smoke else max(1, n_train_traces // batch_traces)
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        eval_every = 1 if args.smoke else max(1, total_opt_steps // int(params["num_evals_per_epoch"]))
        log_every = 1 if args.smoke else int(params.get("log_every", 10))

        lambda_pair = float(params["lambda_pair"]) if use_pair_loss else 0.0
        kappa = float(params["softmin_kappa"])
        beta = float(params["pair_beta"])
        lambda_match = float(params["lambda_match"]) if use_match_loss else 0.0
        tau_lo = float(params["div_tau_lo"])
        tau_hi = float(params["div_tau_hi"])
        div_window = int(params["div_window"])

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

        ev0 = evaluate_diagnostics_distributed(
            model, head, eval_datasets, eval_enc_by_id, w_pos, w_neg, device, rank, world_size,
            pad_token_id=pad_token_id, max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
        )
        val_step_nll0 = (
            _eval_val_step_nll_distributed(
                model, head, eval_datasets["actprm_clean_val"], eval_enc_by_id, device, rank, world_size,
                pad_token_id=pad_token_id, max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
            )
            if is_r1
            else float("nan")
        )
        ev0["val_step_nll"] = val_step_nll0

        best_auroc = float(ev0["val_outcome_auroc"])
        best_auroc_step = 0
        best_step_nll = float(val_step_nll0) if math.isfinite(val_step_nll0) else float("inf")
        best_step_nll_step = 0
        best_nll = float(ev0["val_bal_nll"])
        best_nll_step = 0
        history: list[dict] = []

        if is_main:
            rec0 = {"opt_step": 0, "epoch_frac": 0.0, "elapsed_min": 0.0, **ev0}
            history.append(rec0)
            with eval_log_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(rec0) + "\n")
            print(
                f"[{args.arm}] traces={n_train_traces} pairs={n_train_pairs} | steps={total_opt_steps} "
                f"batch_traces={batch_traces} eval_every={eval_every} | "
                f"lambda_pair={lambda_pair} lambda_match={lambda_match}",
                flush=True,
            )
            print(_format_eval_log(args.arm, 0, total_opt_steps, 0.0, ev0, " *INIT*"), flush=True)
            ckpt_best_name = "ckpt_best_step_nll.pt" if is_r1 else "ckpt_best_auroc.pt"
            save_step_value_ckpt(
                model, head, "step", ckpt_dir / ckpt_best_name,
                metadata={"opt_step": 0, "val_outcome_auroc": best_auroc, "val_step_nll": val_step_nll0},
            )

        rng = random.Random(seed)
        order: list[int] = []
        ptr = 0

        def _next_slice(items: list, count: int) -> list:
            nonlocal order, ptr
            out = []
            while len(out) < count:
                if ptr >= len(order):
                    order = list(range(len(items)))
                    rng.shuffle(order)
                    ptr = 0
                take = min(count - len(out), len(order) - ptr)
                out.extend(items[i] for i in order[ptr : ptr + take])
                ptr += take
            return out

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

            # Accumulators
            n_units_loc = 0.0
            surv_pos_sum = 0.0
            surv_neg_sum = 0.0
            step_bce_sum = 0.0
            pair_loss_sum = 0.0
            pair_margin_sum = 0.0
            pair_acc_sum = 0.0
            anchor_loss_sum = 0.0
            match_w_sum = 0.0
            match_steps_cnt = 0.0
            match_nonzero_pairs = 0.0
            raw_sim_sum = 0.0
            raw_sim_cnt = 0.0
            z_pos_sum = 0.0
            z_pos_cnt = 0.0
            z_pos_min_sum = 0.0
            z_neg_sum = 0.0
            z_neg_cnt = 0.0
            z_neg_min_sum = 0.0
            z_neg_first_sum = 0.0
            z_neg_mid_sum = 0.0
            z_neg_last_sum = 0.0
            z_neg_prof_cnt = 0.0
            p_pass_pos_sum = 0.0
            p_pass_neg_sum = 0.0
            tr_acc_correct = 0.0
            tr_acc_total = 0.0

            if is_r1:
                tr_batch = _next_slice(train_fail_items, batch_traces)
                local_tr = [item for idx, item in enumerate(tr_batch) if (idx % world_size) == rank]
                tr_scale = float(world_size) / float(len(tr_batch))
                n_units_loc = float(len(local_tr))
                local_encs = [enc for enc, _ in local_tr]
                for b_idx in pack_encoded_batches(local_encs, max_tokens=max_train_tokens, max_bs=max_train_bs):
                    b_res = extract_batch_step_hidden(
                        model, [local_encs[i] for i in b_idx], device, pad_token_id=pad_token_id
                    )
                    batch_loss = torch.zeros((), dtype=torch.float32, device=device)
                    for i_tr, (_, s_hid, s_valid) in zip(b_idx, b_res):
                        fe = local_tr[i_tr][1]
                        z_t = head(s_hid)
                        vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                        nll_t, n_sup = prefix_valid_step_bce(z_t, fe, valid_mask=vmask)
                        if n_sup > 0:
                            batch_loss = batch_loss + nll_t * tr_scale
                            step_bce_sum += float(nll_t.detach().item())
                        z_det = z_t.detach().float()
                        z_v = z_det[vmask] if vmask.any() else z_det
                        z_neg_sum += float(z_v.sum().item())
                        z_neg_cnt += float(z_v.numel())
                        z_neg_min_sum += float(z_v.min().item())
                        if z_v.numel() >= 3:
                            z_neg_first_sum += float(z_v[0].item())
                            z_neg_mid_sum += float(z_v[1:-1].mean().item())
                            z_neg_last_sum += float(z_v[-1].item())
                            z_neg_prof_cnt += 1.0
                    batch_loss.backward()
            else:
                pr_batch = _next_slice(pair_items, batch_pairs)
                local_pr = [item for idx, item in enumerate(pr_batch) if (idx % world_size) == rank]
                tr_scale = float(world_size) / float(2 * len(pr_batch))
                pair_scale = float(world_size) * lambda_pair / float(len(pr_batch))
                anchor_scale = float(world_size) * lambda_match / float(len(pr_batch))
                n_units_loc = float(len(local_pr))

                g_sib_by_trace: list[torch.Tensor | None] = [None] * (2 * len(local_pr))
                mw_by_pair: list[torch.Tensor | None] = [None] * len(local_pr)

                # Phase 1: only when A3 (L_pair) or A4 (L_match) needs sibling no-grad pass
                if (use_pair_loss or use_match_loss) and local_pr:
                    flat_encs = [enc for pair in local_pr for enc in pair]
                    sib_cache: list[tuple[torch.Tensor, torch.Tensor, list[bool]] | None] = [None] * len(flat_encs)
                    with torch.no_grad():
                        for b_idx in pack_encoded_batches(flat_encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs):
                            b_res = extract_batch_step_hidden(
                                model, [flat_encs[i] for i in b_idx], device, pad_token_id=pad_token_id
                            )
                            for idx_f, item in zip(b_idx, b_res):
                                sib_cache[idx_f] = item
                    for p_idx in range(len(local_pr)):
                        p_pos, s_pos, vp = sib_cache[2 * p_idx]  # type: ignore[misc]
                        p_neg, s_neg, vn = sib_cache[2 * p_idx + 1]  # type: ignore[misc]
                        vp_t = torch.tensor(vp, dtype=torch.bool, device=device)
                        vn_t = torch.tensor(vn, dtype=torch.bool, device=device)
                        if use_pair_loss:
                            with torch.no_grad():
                                z_pos_det = head(s_pos)
                                z_neg_det = head(s_neg)
                            g_pos_sib, g_neg_sib, st = compute_pair_step_grads(
                                z_pos_det, z_neg_det,
                                kappa=kappa, beta=beta, valid_pos=vp_t, valid_neg=vn_t,
                                match_weights_neg=None, gamma_div=0.0, match_anchor_weight=0.0,
                                loss_scale=pair_scale,
                            )
                            g_sib_by_trace[2 * p_idx] = g_pos_sib
                            g_sib_by_trace[2 * p_idx + 1] = g_neg_sib
                            pair_loss_sum += float(st["pair_loss"])
                            pair_margin_sum += float(st["margin"])
                            pair_acc_sum += float(st["pair_acc"])
                        if use_match_loss:
                            with torch.no_grad():
                                mw, raw_sims = compute_sibling_match_weights(
                                    p_pos, s_pos, p_neg, s_neg,
                                    tau_lo=tau_lo, tau_hi=tau_hi, window=div_window,
                                    valid_pos=vp_t, valid_neg=vn_t,
                                )
                            mw_by_pair[p_idx] = mw
                            vn_valid = vn_t if vn_t.any() else torch.ones_like(vn_t)
                            mw_valid = mw[vn_valid]
                            rs_valid = raw_sims[vn_valid]
                            m_sum_here = float(mw_valid.sum().item())
                            match_w_sum += m_sum_here
                            match_steps_cnt += float(mw_valid.numel())
                            if m_sum_here > 1e-6:
                                match_nonzero_pairs += 1.0
                            raw_sim_sum += float(rs_valid.sum().item())
                            raw_sim_cnt += float(rs_valid.numel())

                # Phase 2: micro-batched grad forward+backward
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
                            z_t = head(s_hid)
                            vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                            nll_t, lp_t = survival_nll_from_validity_logits(z_t, y_val, valid_mask=vmask)
                            t_loss = nll_t * tr_scale
                            g_sib = g_sib_by_trace[i_tr]
                            if g_sib is not None:
                                t_loss = t_loss + (z_t * g_sib).sum()
                            if use_match_loss and (i_tr % 2 == 1):
                                mw_neg = mw_by_pair[i_tr // 2]
                                if mw_neg is not None:
                                    anc_l, _ = compute_match_anchor_loss(z_t, mw_neg, valid_neg=vmask)
                                    t_loss = t_loss + anc_l * anchor_scale
                                    anchor_loss_sum += float(anc_l.detach().item())
                            batch_loss = batch_loss + t_loss

                            z_det = z_t.detach().float()
                            z_v = z_det[vmask] if vmask.any() else z_det
                            pp_val = float(torch.exp(lp_t.detach().float()).item())
                            tr_acc_total += 1.0
                            if y_val > 0.5:
                                surv_pos_sum += float(nll_t.detach().item())
                                z_pos_sum += float(z_v.sum().item())
                                z_pos_cnt += float(z_v.numel())
                                z_pos_min_sum += float(z_v.min().item())
                                p_pass_pos_sum += pp_val
                                tr_acc_correct += float(pp_val >= 0.5)
                            else:
                                surv_neg_sum += float(nll_t.detach().item())
                                z_neg_sum += float(z_v.sum().item())
                                z_neg_cnt += float(z_v.numel())
                                z_neg_min_sum += float(z_v.min().item())
                                if z_v.numel() >= 3:
                                    z_neg_first_sum += float(z_v[0].item())
                                    z_neg_mid_sum += float(z_v[1:-1].mean().item())
                                    z_neg_last_sum += float(z_v[-1].item())
                                    z_neg_prof_cnt += 1.0
                                p_pass_neg_sum += pp_val
                                tr_acc_correct += float(pp_val < 0.5)
                        batch_loss.backward()

            sync_gradients_cpu(all_params, world_size)
            max_gn = float(params["max_grad_norm"])
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, max_gn).item())
            opt.step()

            g = _reduce_step_stats(
                [
                    n_units_loc, surv_pos_sum, surv_neg_sum, step_bce_sum,
                    pair_loss_sum, pair_margin_sum, pair_acc_sum, anchor_loss_sum,
                    match_w_sum, match_steps_cnt, match_nonzero_pairs, raw_sim_sum, raw_sim_cnt,
                    z_pos_sum, z_pos_cnt, z_pos_min_sum, z_neg_sum, z_neg_cnt, z_neg_min_sum,
                    z_neg_first_sum, z_neg_mid_sum, z_neg_last_sum, z_neg_prof_cnt,
                    p_pass_pos_sum, p_pass_neg_sum, tr_acc_correct, tr_acc_total,
                ],
                world_size,
            )

            if is_main:
                n_u = max(1.0, g[0])
                surv_pos_l = g[1] / n_u
                surv_neg_l = g[2] / n_u
                surv_l = 0.0 if is_r1 else 0.5 * (surv_pos_l + surv_neg_l)
                step_bce_l = (g[3] / n_u) if is_r1 else 0.0
                pair_l = g[4] / n_u
                pair_margin = g[5] / n_u
                pair_acc = g[6] / n_u
                anc_l = g[7] / n_u
                total_l = step_bce_l if is_r1 else (surv_l + lambda_pair * pair_l + lambda_match * anc_l)
                match_frac = (g[8] / g[9]) if g[9] > 0 else 0.0
                mean_match_sum = (g[8] / n_u) if use_match_loss else 0.0
                match_nz_frac = (g[10] / n_u) if use_match_loss else 0.0
                mean_raw_sim = (g[11] / g[12]) if g[12] > 0 else 0.0
                zp_mean = (g[13] / g[14]) if g[14] > 0 else float("nan")
                zp_min = (g[15] / n_u) if not is_r1 else float("nan")
                zn_mean = (g[16] / g[17]) if g[17] > 0 else float("nan")
                zn_min = g[18] / n_u
                zn_f = (g[19] / g[22]) if g[22] > 0 else float("nan")
                zn_m = (g[20] / g[22]) if g[22] > 0 else float("nan")
                zn_l = (g[21] / g[22]) if g[22] > 0 else float("nan")
                pp_pos_m = (g[23] / n_u) if not is_r1 else float("nan")
                pp_neg_m = (g[24] / n_u) if not is_r1 else float("nan")
                tr_acc = (g[25] / g[26]) if g[26] > 0 else float("nan")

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
                    "total_loss": round(total_l, 5),
                    "surv_loss": round(surv_l, 5),
                    "step_bce_loss": round(step_bce_l, 5),
                    "surv_pos_loss": round(surv_pos_l, 5),
                    "surv_neg_loss": round(surv_neg_l, 5),
                    "pair_loss": round(pair_l, 5),
                    "pair_margin": round(pair_margin, 5),
                    "pair_acc": round(pair_acc, 4),
                    "anchor_loss": round(anc_l, 5),
                    "match_frac": round(match_frac, 4),
                    "match_nonzero_pair_frac": round(match_nz_frac, 4),
                    "mean_match_sum": round(mean_match_sum, 4),
                    "mean_raw_sim": round(mean_raw_sim, 4),
                    "z_pos_mean": round(zp_mean, 4) if math.isfinite(zp_mean) else float("nan"),
                    "z_pos_min_mean": round(zp_min, 4) if math.isfinite(zp_min) else float("nan"),
                    "z_neg_mean": round(zn_mean, 4) if math.isfinite(zn_mean) else float("nan"),
                    "z_neg_min_mean": round(zn_min, 4),
                    "z_neg_first": round(zn_f, 3) if math.isfinite(zn_f) else float("nan"),
                    "z_neg_mid": round(zn_m, 3) if math.isfinite(zn_m) else float("nan"),
                    "z_neg_last": round(zn_l, 3) if math.isfinite(zn_l) else float("nan"),
                    "p_pass_pos_mean": round(pp_pos_m, 4) if math.isfinite(pp_pos_m) else float("nan"),
                    "p_pass_neg_mean": round(pp_neg_m, 4) if math.isfinite(pp_neg_m) else float("nan"),
                    "train_outcome_acc": round(tr_acc, 4) if math.isfinite(tr_acc) else float("nan"),
                }
                with steps_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(step_rec) + "\n")

                if opt_step == 1 or (opt_step % log_every == 0) or opt_step == total_opt_steps:
                    if is_r1:
                        print(
                            f"[{args.arm}] step {opt_step:3d}/{total_opt_steps} ({step_rec['elapsed_min']:5.1f}m) | "
                            f"step_bce={step_bce_l:.3f} | z_neg(f/m/l)={zn_f:+.2f}/{zn_m:+.2f}/{zn_l:+.2f} | "
                            f"gn={grad_norm:.2f} lr={cur_lr_lora:.1e} ({step_rec['step_sec']:.1f}s)",
                            flush=True,
                        )
                    else:
                        print(
                            f"[{args.arm}] step {opt_step:3d}/{total_opt_steps} ({step_rec['elapsed_min']:5.1f}m) | "
                            f"tot={total_l:.3f} surv={surv_l:.3f} (+{surv_pos_l:.2f}/-{surv_neg_l:.2f}) "
                            f"pair={pair_l:.3f} anc={anc_l:.3f} | p_acc={pair_acc:.2f} m_frac={match_frac:.2f} "
                            f"tr_acc={tr_acc:.3f} | z_neg(f/m/l)={zn_f:+.2f}/{zn_m:+.2f}/{zn_l:+.2f} | "
                            f"gn={grad_norm:.2f} lr={cur_lr_lora:.1e} ({step_rec['step_sec']:.1f}s)",
                            flush=True,
                        )

            if (opt_step % eval_every == 0) or (opt_step == total_opt_steps):
                ev = evaluate_diagnostics_distributed(
                    model, head, eval_datasets, eval_enc_by_id, w_pos, w_neg, device, rank, world_size,
                    pad_token_id=pad_token_id, max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
                )
                val_step_nll = (
                    _eval_val_step_nll_distributed(
                        model, head, eval_datasets["actprm_clean_val"], eval_enc_by_id, device, rank, world_size,
                        pad_token_id=pad_token_id, max_eval_tokens=max_eval_tokens, max_eval_bs=max_eval_bs,
                    )
                    if is_r1
                    else float("nan")
                )
                ev["val_step_nll"] = val_step_nll
                elapsed_min = (time.time() - t0) / 60.0
                val_auc = float(ev["val_outcome_auroc"])
                val_nll = float(ev["val_bal_nll"])
                improved_best = False
                if is_r1:
                    if math.isfinite(val_step_nll) and val_step_nll < best_step_nll:
                        best_step_nll = val_step_nll
                        best_step_nll_step = opt_step
                        improved_best = True
                        if is_main:
                            save_step_value_ckpt(
                                model, head, "step", ckpt_dir / "ckpt_best_step_nll.pt",
                                metadata={"opt_step": opt_step, "val_step_nll": val_step_nll, "val_outcome_auroc": val_auc},
                            )
                else:
                    if val_auc > best_auroc:
                        best_auroc = val_auc
                        best_auroc_step = opt_step
                        improved_best = True
                        if is_main:
                            save_step_value_ckpt(
                                model, head, "step", ckpt_dir / "ckpt_best_auroc.pt",
                                metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bal_nll": val_nll},
                            )
                if val_auc > best_auroc and is_r1:
                    best_auroc = val_auc
                    best_auroc_step = opt_step
                if val_nll < best_nll:
                    best_nll = val_nll
                    best_nll_step = opt_step
                if opt_step == total_opt_steps and is_main:
                    save_step_value_ckpt(
                        model, head, "step", ckpt_dir / "ckpt_end.pt",
                        metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_step_nll": val_step_nll},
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
                    tag = (" *BEST_STEP_NLL*" if is_r1 else " *BEST_AUROC*") if improved_best else ""
                    extra = f" | val_step_nll={val_step_nll:.4f}" if is_r1 else ""
                    print(_format_eval_log(args.arm, opt_step, total_opt_steps, elapsed_min, ev, tag) + extra, flush=True)
                model.train()
                head.train()

        if is_main:
            summary = {
                "arm": args.arm,
                "smoke": args.smoke,
                "seed": seed,
                "n_train_pairs": n_train_pairs,
                "n_train_traces": n_train_traces,
                "n_val_traces": len(eval_datasets["actprm_clean_val"]),
                "w_pos": w_pos,
                "w_neg": w_neg,
                "lambda_pair": lambda_pair,
                "lambda_match": lambda_match,
                "total_opt_steps": total_opt_steps,
                "best_tag": "best_step_nll" if is_r1 else "best_auroc",
                "best_step": best_step_nll_step if is_r1 else best_auroc_step,
                "best_auroc_step": best_auroc_step,
                "best_val_auroc": best_auroc,
                "best_step_nll_step": best_step_nll_step,
                "best_val_step_nll": best_step_nll if math.isfinite(best_step_nll) else None,
                "best_nll_step": best_nll_step,
                "best_val_bal_nll": best_nll,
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
