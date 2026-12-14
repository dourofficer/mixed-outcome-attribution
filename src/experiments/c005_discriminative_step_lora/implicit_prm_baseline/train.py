"""C005 Implicit PRM Baselines (Yuan et al., 2024): I1 Cross-Entropy (CE) and I2 Pairwise DPO.

Both arms train on the exact same Block A 5k mixed ActPRM (10,000 traces, 16-pair = 32-trace batch order,
seed=20261209, 312 opt steps) using precomputed frozen base Qwen3.5-9B reference log-probs and chunked
lm_head projection (no [B, L, 248320] materialization, zero reference model VRAM overhead).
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
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.train import (
    build_clean_mixed_pairs,
)
from src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.core import (
    IMPLICIT_PRM_ARMS,
    compute_implicit_prm_readouts,
    extract_batch_logp_sums,
    load_ref_cache,
    score_batch_step_logprobs,
)
from src.utils.gen_ab_lora import (
    EncodedTrace,
    format_and_encode_trace,
    inject_lora,
    save_lora_adapter,
    set_active_adapter,
)
from src.utils.outcome_core import binary_auroc, eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import (
    broadcast_params_cpu,
    cleanup_distributed,
    init_distributed,
    pack_encoded_batches,
    sync_gradients_cpu,
)

DIAG_EVAL_SPLITS = ("actprm_clean_val", "actprm_clean_test", "prm800k_test", "processbench_test")
IMPLICIT_READOUT_KEYS = ("neg_step_reward", "neg_step_reward_norm", "neg_prefix_reward", "first_error_post")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


def _safe_float(v: float) -> float:
    return float(v) if math.isfinite(float(v)) else float("nan")


def _reduce_step_stats(local_vec: list[float], world_size: int) -> list[float]:
    t = torch.tensor(local_vec, dtype=torch.float64)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def _outcome_metrics(rows: list[dict], scored: dict[str, dict]) -> dict[str, float]:
    ys = np.array([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    rewards = np.array([float(scored[str(r["id"])]["traj_reward"]) for r in rows], dtype=np.float64)
    bce = float(
        F.binary_cross_entropy_with_logits(
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(ys, dtype=torch.float32),
        ).item()
    )
    has_both = bool(ys.sum() > 0 and ys.sum() < len(ys))
    auroc = float(binary_auroc(ys, rewards)) if has_both else float("nan")
    acc05 = float(np.mean((rewards >= 0.0).astype(np.int64) == ys)) if len(ys) else float("nan")
    out = {
        "outcome_auroc": auroc,
        "bce": bce,
        "outcome_acc_05": acc05,
        "r_pos_mean": float(np.mean(rewards[ys == 1])) if np.any(ys == 1) else float("nan"),
        "r_neg_mean": float(np.mean(rewards[ys == 0])) if np.any(ys == 0) else float("nan"),
        "r_abs_mean": float(np.mean(np.abs(rewards))) if len(rewards) else float("nan"),
    }
    if has_both:
        is_err = 1 - ys
        err_score = -rewards
        out["thr_youden"] = float(calibrate_youden_threshold(err_score, is_err))
        out["thr_rawf1"] = float(calibrate_error_threshold(err_score, is_err))
    else:
        out["thr_youden"] = float("nan")
        out["thr_rawf1"] = float("nan")
    return out


def _eval_readouts_on_failed(rows: list[dict], scored: dict[str, dict], beta: float) -> dict[str, dict]:
    fail_rows = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    fe = np.array([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in fail_rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    if not fail_rows:
        return {}
    by_ro: dict[str, list[np.ndarray]] = {k: [] for k in IMPLICIT_READOUT_KEYS}
    for r in fail_rows:
        rec = scored[str(r["id"])]
        ro = compute_implicit_prm_readouts(
            rec["pol_step_logps"], rec["ref_step_logps"], rec["step_tok_lens"], beta
        )
        for k in IMPLICIT_READOUT_KEYS:
            by_ro[k].append(np.asarray(ro[k], dtype=np.float64))
    out: dict[str, dict] = {}
    for k, sc_list in by_ro.items():
        res = eval_scores_all_and_early(sc_list, fe, lens, ems)
        out[k] = {
            "step1": _safe_float(res["all"]["step1"]),
            "step1_early": _safe_float(res["early"]["step1"]),
            "step1_pm1": _safe_float(res["all"]["step1_pm1"]),
            "mrr": _safe_float(res["all"]["mrr"]),
            "auroc_1st": _safe_float(res["all"]["auroc_1st"]),
            "offset": _safe_float(res["all"]["offset"]),
        }
    return out


def summarize_implicit_eval(
    eval_datasets: dict[str, list[dict]],
    scored_by_split: dict[str, dict[str, dict]],
    beta: float,
) -> dict:
    out: dict = {}
    val_rows = eval_datasets["actprm_clean_val"]
    val_sc = scored_by_split["actprm_clean_val"]
    val_oc = _outcome_metrics(val_rows, val_sc)
    val_ro = _eval_readouts_on_failed(val_rows, val_sc, beta)
    out["actprm_clean_val"] = {**val_oc, "n_total": len(val_rows), "readouts": val_ro}
    out["val_outcome_auroc"] = float(val_oc["outcome_auroc"])
    out["val_bce"] = float(val_oc["bce"])

    for sname in ("actprm_clean_test", "prm800k_test"):
        rows = eval_datasets[sname]
        sc = scored_by_split[sname]
        oc = _outcome_metrics(rows, sc)
        ro = _eval_readouts_on_failed(rows, sc, beta)
        out[sname] = {
            "n_total": len(rows),
            "outcome_auroc": _safe_float(oc["outcome_auroc"]),
            "bce": _safe_float(oc["bce"]),
            "r_pos_mean": _safe_float(oc["r_pos_mean"]),
            "r_neg_mean": _safe_float(oc["r_neg_mean"]),
            "readouts": ro,
        }

    pb_rows = eval_datasets["processbench_test"]
    pb_sc = scored_by_split["processbench_test"]
    pb_by_ro: dict[str, list[np.ndarray]] = {k: [] for k in IMPLICIT_READOUT_KEYS}
    pb_err_traj: list[float] = []
    for r in pb_rows:
        rec = pb_sc[str(r["id"])]
        ro = compute_implicit_prm_readouts(
            rec["pol_step_logps"], rec["ref_step_logps"], rec["step_tok_lens"], beta
        )
        for k in IMPLICIT_READOUT_KEYS:
            pb_by_ro[k].append(np.asarray(ro[k], dtype=np.float64))
        pb_err_traj.append(-float(rec["traj_reward"]))

    pb_loc = {
        k: _safe_float(eval_processbench_localization(pb_rows, sc_list)["overall"]["step1"])
        for k, sc_list in pb_by_ro.items()
    }
    pb_f1_y = eval_processbench_f1(
        pb_rows,
        pb_by_ro["neg_step_reward"],
        threshold=float(val_oc["thr_youden"]),
        traj_scores=pb_err_traj,
        mode="argmax_if_above",
    )
    out["processbench_test"] = {
        "n_total": len(pb_rows),
        "loc_step1_by_readout": pb_loc,
        "f1_youden": _safe_float(pb_f1_y["macro_f1"]["f1"]),
    }
    return out


@torch.no_grad()
def evaluate_implicit_distributed(
    model: torch.nn.Module,
    eval_datasets: dict[str, list[dict]],
    eval_enc_by_id: dict[str, EncodedTrace],
    ref_cache: dict[str, dict],
    beta: float,
    device: torch.device,
    rank: int,
    world_size: int,
    *,
    pad_token_id: int = 0,
    max_eval_tokens: int = 8192,
    max_eval_bs: int = 16,
    eval_chunk_size: int = 512,
) -> dict:
    model.eval()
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
        b_res = score_batch_step_logprobs(
            model,
            [local_encs[i] for i in b_idx],
            device,
            pad_token_id=pad_token_id,
            chunk_size=eval_chunk_size,
        )
        for i_loc, (pol_logps, step_lens) in zip(b_idx, b_res):
            rid = local_ids[i_loc]
            ref_rec = ref_cache[rid]
            ref_logps = ref_rec["ref_step_logps"]
            traj_r = float(beta) * float(sum(pol_logps) - float(ref_rec["ref_total_logp"]))
            local_scored.append(
                {
                    "id": rid,
                    "pol_step_logps": pol_logps,
                    "ref_step_logps": ref_logps,
                    "step_tok_lens": step_lens,
                    "traj_reward": traj_r,
                }
            )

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
        ev = summarize_implicit_eval(eval_datasets, scored_by_split, beta)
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


def _format_eval_log(arm: str, opt_step: int, total_steps: int, elapsed_min: float, ev: dict, tag: str) -> str:
    v = ev["actprm_clean_val"]
    ac = ev["actprm_clean_test"]
    pr = ev["prm800k_test"]
    pb = ev["processbench_test"]
    ac_r = ac["readouts"]
    pr_r = pr["readouts"]
    pb_r = pb["loc_step1_by_readout"]
    return (
        f"[{arm}] EVAL step {opt_step}/{total_steps} ({elapsed_min:.1f}m, eval={ev['eval_sec']:.0f}s){tag}\n"
        f"  val_clean : auroc={v['outcome_auroc']:.4f} bce={v['bce']:.4f} r(+/-)={v['r_pos_mean']:+.2f}/{v['r_neg_mean']:+.2f} |r|={v['r_abs_mean']:.2f}\n"
        f"  test_clean: -dr={ac_r['neg_step_reward']['step1']:.3f} norm={ac_r['neg_step_reward_norm']['step1']:.3f} "
        f"pref={ac_r['neg_prefix_reward']['step1']:.3f} (auroc1={ac_r['neg_step_reward']['auroc_1st']:.3f}/{ac_r['neg_step_reward_norm']['auroc_1st']:.3f})\n"
        f"  ood       : prm -dr={pr_r['neg_step_reward']['step1']:.3f} norm={pr_r['neg_step_reward_norm']['step1']:.3f} pref={pr_r['neg_prefix_reward']['step1']:.3f} | "
        f"pb -dr={pb_r['neg_step_reward']:.3f} norm={pb_r['neg_step_reward_norm']:.3f} pref={pb_r['neg_prefix_reward']:.3f} f1={pb['f1_youden']:.3f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=IMPLICIT_PRM_ARMS, required=True)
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
        beta = float(params["beta"])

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

        clean_rows = _load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
        train_rows = [r for r in clean_rows if r["split"] == "train_mc"]
        train_pairs = build_clean_mixed_pairs(train_rows)
        if args.smoke:
            train_pairs = train_pairs[: int(params["smoke_train_pairs"])]

        all_eval = load_clean_gate2_eval_datasets(
            cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"])
        )
        eval_datasets = {k: all_eval[k] for k in DIAG_EVAL_SPLITS}

        # Verify ref cache covers all train + eval traces
        needed_ids: set[str] = set()
        for p, n in train_pairs:
            needed_ids.add(str(p["id"]))
            needed_ids.add(str(n["id"]))
        for rows in eval_datasets.values():
            for r in rows:
                needed_ids.add(str(r["id"]))
        ref_cache = load_ref_cache(args.out / "ref_cache", expected_ids=needed_ids)

        tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
        pad_token_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
        max_train_tokens = int(params.get("max_train_tokens", 4096))
        max_train_bs = int(params.get("max_train_bs", 6))
        max_eval_tokens = int(params.get("max_eval_tokens", 8192))
        max_eval_bs = int(params.get("max_eval_bs", 16))
        train_chunk_size = int(params.get("train_lm_chunk_size", 256))
        eval_chunk_size = int(params.get("eval_lm_chunk_size", 512))

        train_enc_by_id: dict[str, EncodedTrace] = {}
        for r in [p for p, _ in train_pairs] + [n for _, n in train_pairs]:
            rid = str(r["id"])
            if rid not in train_enc_by_id:
                train_enc_by_id[rid] = format_and_encode_trace(
                    r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                )
        pair_items = [
            (
                (str(p["id"]), train_enc_by_id[str(p["id"])], float(ref_cache[str(p["id"])]["ref_total_logp"])),
                (str(n["id"]), train_enc_by_id[str(n["id"])], float(ref_cache[str(n["id"])]["ref_total_logp"])),
            )
            for p, n in train_pairs
        ]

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
        # Keep frozen lm_head for Implicit PRM; freeze all base weights before LoRA injection
        for p in model.parameters():
            p.requires_grad_(False)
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
            adapter_names=("prm",),
        )
        set_active_adapter(model, "prm", trainable=True)
        model.to(device)

        lora_params = [p for p in model.parameters() if p.requires_grad]
        broadcast_params_cpu(lora_params, world_size)

        batch_pairs = int(params["smoke_batch_pairs"] if args.smoke else params["batch_pairs"])
        total_opt_steps = int(params["smoke_opt_steps"]) if args.smoke else max(1, len(pair_items) // batch_pairs)
        warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
        num_evals = int(params["num_evals_per_epoch"])
        eval_every = 1 if args.smoke else max(1, total_opt_steps // max(1, num_evals))
        log_every = 1 if args.smoke else int(params.get("log_every_steps", 10))

        base_lr_lora = float(params["lr_lora"])
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": base_lr_lora, "weight_decay": float(params["weight_decay"])}]
        )

        steps_log_path = ckpt_dir / "train_steps.jsonl"
        eval_log_path = ckpt_dir / "eval_history.jsonl"
        if is_main:
            steps_log_path.write_text("", encoding="utf-8")
            eval_log_path.write_text("", encoding="utf-8")

        ev0 = evaluate_implicit_distributed(
            model,
            eval_datasets,
            eval_enc_by_id,
            ref_cache,
            beta,
            device,
            rank,
            world_size,
            pad_token_id=pad_token_id,
            max_eval_tokens=max_eval_tokens,
            max_eval_bs=max_eval_bs,
            eval_chunk_size=eval_chunk_size,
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
                f"[{args.arm}] pairs={len(pair_items)} ({len(pair_items)*2} traces) "
                f"steps={total_opt_steps} batch_pairs={batch_pairs} eval_every={eval_every} "
                f"beta={beta} lr_lora={base_lr_lora}",
                flush=True,
            )
            print(_format_eval_log(args.arm, 0, total_opt_steps, 0.0, ev0, " *INIT*"), flush=True)
            save_lora_adapter(
                model,
                "prm",
                ckpt_dir / "ckpt_best_auroc.pt",
                metadata={"opt_step": 0, "val_outcome_auroc": best_auroc, "val_bce": best_bce, "beta": beta},
            )

        rng = random.Random(seed)
        pr_order: list[int] = []
        pr_ptr = 0

        def _next_pairs():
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
        pbar = tqdm(range(1, total_opt_steps + 1), desc=args.arm, disable=not is_main)
        for opt_step in pbar:
            t_step = time.time()
            lr_mult = _cosine_lr_mult(opt_step - 1, total_opt_steps, warmup_steps)
            cur_lr_lora = base_lr_lora * lr_mult
            opt.param_groups[0]["lr"] = cur_lr_lora
            opt.zero_grad(set_to_none=True)

            pr_batch = _next_pairs()
            local_pr = [item for idx, item in enumerate(pr_batch) if (idx % world_size) == rank]

            loss_sum = 0.0
            loss_cnt = 0.0
            r_pos_sum = 0.0
            r_neg_sum = 0.0
            r_abs_sum = 0.0
            r_cnt = 0.0
            n_pairs_loc = float(len(local_pr))
            acc_correct = 0.0
            acc_total = 0.0

            if local_pr:
                tr_encs: list[EncodedTrace] = []
                tr_refs: list[float] = []
                tr_ys: list[float] = []
                for (_, enc_p, ref_p), (_, enc_n, ref_n) in local_pr:
                    tr_encs.append(enc_p)
                    tr_refs.append(ref_p)
                    tr_ys.append(1.0)
                    tr_encs.append(enc_n)
                    tr_refs.append(ref_n)
                    tr_ys.append(0.0)

                if args.arm == "i1_implicit_prm_ce":
                    tr_scale = float(world_size) / float(2 * len(pr_batch))
                    for b_idx in pack_encoded_batches(tr_encs, max_tokens=max_train_tokens, max_bs=max_train_bs):
                        logp_sums = extract_batch_logp_sums(
                            model,
                            [tr_encs[i] for i in b_idx],
                            device,
                            pad_token_id=pad_token_id,
                            chunk_size=train_chunk_size,
                        )
                        batch_loss = torch.zeros((), dtype=torch.float32, device=device)
                        for i_tr, lp_t in zip(b_idx, logp_sums):
                            r_t = beta * (lp_t - float(tr_refs[i_tr]))
                            y_val = tr_ys[i_tr]
                            l_t = F.binary_cross_entropy_with_logits(
                                r_t, torch.tensor(y_val, dtype=torch.float32, device=device)
                            )
                            batch_loss = batch_loss + l_t * tr_scale

                            r_val = float(r_t.detach().item())
                            loss_sum += float(l_t.detach().item())
                            loss_cnt += 1.0
                            r_abs_sum += abs(r_val)
                            r_cnt += 1.0
                            acc_total += 1.0
                            if y_val > 0.5:
                                r_pos_sum += r_val
                                acc_correct += float(r_val >= 0.0)
                            else:
                                r_neg_sum += r_val
                                acc_correct += float(r_val < 0.0)
                        batch_loss.backward()
                else:
                    # i2_implicit_prm_dpo: exact 2-phase pairwise DPO gradient
                    # Phase 1 (no grad): compute exact pair weights w_p = sigmoid(r_neg - r_pos)
                    pair_scale = float(world_size) / float(len(pr_batch))
                    r_no_grad = [0.0] * len(tr_encs)
                    with torch.no_grad():
                        for b_idx in pack_encoded_batches(tr_encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs):
                            lp_s = extract_batch_logp_sums(
                                model,
                                [tr_encs[i] for i in b_idx],
                                device,
                                pad_token_id=pad_token_id,
                                chunk_size=eval_chunk_size,
                            )
                            for i_tr, lp_t in zip(b_idx, lp_s):
                                r_no_grad[i_tr] = beta * (float(lp_t.item()) - float(tr_refs[i_tr]))

                    coeff_by_trace = [0.0] * len(tr_encs)
                    for p_idx in range(len(local_pr)):
                        rp = r_no_grad[2 * p_idx]
                        rn = r_no_grad[2 * p_idx + 1]
                        margin = rp - rn
                        # d/d(rp) softplus(-margin) = -sigmoid(-margin); d/d(rn) = +sigmoid(-margin)
                        w_p = float(torch.sigmoid(torch.tensor(-margin, dtype=torch.float64)).item())
                        dpo_l = float(F.softplus(torch.tensor(-margin, dtype=torch.float64)).item())
                        coeff_by_trace[2 * p_idx] = -w_p * pair_scale
                        coeff_by_trace[2 * p_idx + 1] = +w_p * pair_scale
                        loss_sum += dpo_l
                        loss_cnt += 1.0
                        r_pos_sum += rp
                        r_neg_sum += rn
                        r_abs_sum += abs(rp) + abs(rn)
                        r_cnt += 2.0
                        acc_total += 1.0
                        acc_correct += float(margin > 0.0)

                    # Phase 2 (grad): linear surrogate coeff_i * r_i gives exact DPO gradient
                    for b_idx in pack_encoded_batches(tr_encs, max_tokens=max_train_tokens, max_bs=max_train_bs):
                        logp_sums = extract_batch_logp_sums(
                            model,
                            [tr_encs[i] for i in b_idx],
                            device,
                            pad_token_id=pad_token_id,
                            chunk_size=train_chunk_size,
                        )
                        batch_surr = torch.zeros((), dtype=torch.float32, device=device)
                        for i_tr, lp_t in zip(b_idx, logp_sums):
                            r_t = beta * (lp_t - float(tr_refs[i_tr]))
                            batch_surr = batch_surr + float(coeff_by_trace[i_tr]) * r_t
                        batch_surr.backward()

            sync_gradients_cpu(lora_params, world_size)
            max_gn = float(params["max_grad_norm"])
            grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, max_gn).item())
            opt.step()

            g = _reduce_step_stats(
                [loss_sum, loss_cnt, r_pos_sum, r_neg_sum, r_abs_sum, r_cnt, n_pairs_loc, acc_correct, acc_total],
                world_size,
            )

            if is_main:
                l_mean = g[0] / max(1.0, g[1])
                n_p = max(1.0, g[6])
                rp_m = g[2] / n_p
                rn_m = g[3] / n_p
                rabs_m = g[4] / max(1.0, g[5])
                tr_acc = g[7] / max(1.0, g[8])

                step_rec = {
                    "opt_step": opt_step,
                    "epoch_frac": round(opt_step / float(total_opt_steps), 4),
                    "elapsed_min": round((time.time() - t0) / 60.0, 3),
                    "step_sec": round(time.time() - t_step, 2),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0,
                    "lr_lora": cur_lr_lora,
                    "grad_norm": round(grad_norm, 4),
                    "grad_clipped": int(grad_norm > max_gn),
                    "total_loss": round(l_mean, 5),
                    "r_pos_mean": round(rp_m, 4),
                    "r_neg_mean": round(rn_m, 4),
                    "r_margin": round(rp_m - rn_m, 4),
                    "r_abs_mean": round(rabs_m, 4),
                    "train_acc": round(tr_acc, 4),
                }
                with steps_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(step_rec) + "\n")

                pbar.set_postfix(loss=f"{l_mean:.3f}", r_m=f"{rp_m - rn_m:+.2f}", acc=f"{tr_acc:.2f}", gn=f"{grad_norm:.2f}")
                if opt_step == 1 or (opt_step % log_every == 0) or opt_step == total_opt_steps:
                    print(
                        f"[{args.arm}] step {opt_step:3d}/{total_opt_steps} ({step_rec['elapsed_min']:5.1f}m) | "
                        f"loss={l_mean:.3f} r(+/-)={rp_m:+.2f}/{rn_m:+.2f} (margin={rp_m - rn_m:+.2f} |r|={rabs_m:.2f}) "
                        f"acc={tr_acc:.3f} | gn={grad_norm:.2f} lr={cur_lr_lora:.1e} vram={step_rec['peak_vram_gb']:.1f}G",
                        flush=True,
                    )

            if (opt_step % eval_every == 0) or (opt_step == total_opt_steps):
                ev = evaluate_implicit_distributed(
                    model,
                    eval_datasets,
                    eval_enc_by_id,
                    ref_cache,
                    beta,
                    device,
                    rank,
                    world_size,
                    pad_token_id=pad_token_id,
                    max_eval_tokens=max_eval_tokens,
                    max_eval_bs=max_eval_bs,
                    eval_chunk_size=eval_chunk_size,
                )
                elapsed_min = (time.time() - t0) / 60.0
                val_auc = float(ev["val_outcome_auroc"])
                val_bce = float(ev["val_bce"])
                improved_auroc = val_auc > best_auroc
                if improved_auroc:
                    best_auroc = val_auc
                    best_auroc_step = opt_step
                    if is_main:
                        save_lora_adapter(
                            model,
                            "prm",
                            ckpt_dir / "ckpt_best_auroc.pt",
                            metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bce": val_bce, "beta": beta},
                        )
                if val_bce < best_bce:
                    best_bce = val_bce
                    best_bce_step = opt_step
                if opt_step == total_opt_steps and is_main:
                    save_lora_adapter(
                        model,
                        "prm",
                        ckpt_dir / "ckpt_end.pt",
                        metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bce": val_bce, "beta": beta},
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

        if is_main:
            summary = {
                "arm": args.arm,
                "smoke": args.smoke,
                "seed": seed,
                "beta": beta,
                "lr_lora": base_lr_lora,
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
