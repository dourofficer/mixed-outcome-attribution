"""C010 Pillar 1B high-throughput 1-GPU / multi-GPU DDP training & 0.5-epoch evaluation runner (`p1b_clean_pooling`).

Inputs
    --config    resolved YAML config (written by src.utils.config)
    --out-dir   experiment output root (assets/experiments/c010_agentic_mil_full/p1b_clean_pooling[/smoke])
    --arm       one of {m1_softmin_k05, m1_softmin_k10, m1_per_prefix_bce, m1_hybrid_k05_prefix,
                        cap_softmin_k05, cap_softmin_k10, cap_per_prefix_bce, cap_hybrid_k05_prefix}
    --smoke     fast end-to-end verification (16 train / 8 val / 4 OOD traces, 1 epoch w/ 2 half-epoch evals)

Outputs
    <out>/arms/<arm>/checkpoints/ckpt_ep{tag}.pt      half-epoch checkpoints + best-by-{val_auroc,val_pair,val_interior}
    <out>/arms/<arm>/per_trace/<tag>_<split>.jsonl    full per-trace z_t curves + prompt-anchored z_0
    <out>/arms/<arm>/eval_history.json                all half-epoch val + full evaluate_predictions_v2 OOD metrics
    <out>/arms/<arm>/arm_results.json                 final arm summary, train log, and metadata
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import yaml
from tqdm import tqdm
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.agentic_mil_engine import (  # noqa: E402
    _cosine_lr_mult,
    _lora_b_mean_norm,
    load_c009_ckpt,
    save_c009_ckpt,
)
from src.utils.agentic_v2 import AgenticEncodedTrace, format_and_encode_agentic_v2  # noqa: E402
from src.utils.fast_mil_engine import (  # noqa: E402
    MILObjectiveConfig,
    broadcast_trainable_params,
    cleanup_fast_ddp,
    init_fast_ddp,
    load_fast_backbone_and_lora,
    run_fast_train_step,
    score_split_batched,
)
from src.utils.gen_ab_lora import set_active_adapter  # noqa: E402
from src.utils.outcome_core import binary_auroc  # noqa: E402
from src.utils.standardize_v2 import evaluate_predictions_v2  # noqa: E402


ADAPTER_NAME = "c010_p1b_mil"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def assign_epoch_view(task_id: str, epoch: int) -> str:
    """Deterministic per-task 50/50 Captain dual-view schedule flipped every epoch."""
    h = int(hashlib.sha1(str(task_id).encode("utf-8")).hexdigest()[:8], 16)
    return "ww_ag_view" if ((h + int(epoch)) % 2 == 0) else "te_cap_view"


def build_balanced_epoch_batches(
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int = 16,
    seed: int = 101,
    epoch: int = 0,
) -> list[list[int]]:
    """Build deterministic 50/50 pass/fail balanced mini-batches for pure outcome MIL."""
    half = max(1, int(batch_size) // 2)
    pos = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 1]
    neg = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 0]
    rng = random.Random(int(seed) + 1009 * int(epoch))
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_batches = min(len(pos), len(neg)) // half
    return [pos[b * half : (b + 1) * half] + neg[b * half : (b + 1) * half] for b in range(n_batches)]


def build_objective_config(params: dict[str, Any], arm_cfg: dict[str, Any]) -> MILObjectiveConfig:
    """Construct exact MILObjectiveConfig from global params + per-arm objective overrides."""
    return MILObjectiveConfig(
        objective=str(arm_cfg["objective"]),
        kappa=float(arm_cfg.get("kappa", 1.0)),
        topk=int(arm_cfg.get("topk", 3)),
        topk_frac=float(arm_cfg.get("topk_frac", 0.0)),
        bag_bce_weight=float(arm_cfg.get("bag_bce_weight", 1.0)),
        prefix_bce_weight=float(arm_cfg.get("prefix_bce_weight", 0.0)),
        z0_bce_weight=float(arm_cfg.get("z0_bce_weight", 0.0)),
        logit_l2_weight=float(params.get("logit_l2_weight", 0.0)),
        pass_var_weight=float(params.get("pass_var_weight", 0.0)),
        pooling_mode="last_token",
    )


def _softmin_np(vals: Sequence[float], kappa: float) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    k = float(kappa)
    x = -k * arr
    m = float(np.max(x))
    lse = m + math.log(float(np.sum(np.exp(x - m))))
    return -(lse - math.log(float(arr.size))) / k


def _pool_np(vals: Sequence[float], *, objective: str, kappa: float) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if objective in ("prefix_value_bce", "mean"):
        return float(np.mean(arr))
    if objective == "softmin":
        return _softmin_np(arr, kappa=kappa)
    kp = min(3, int(arr.size))
    return float(np.mean(np.sort(arr)[:kp]))


def evaluate_val_metrics_p1b(
    scored_val: Sequence[dict[str, Any]],
    *,
    objective: str,
    kappa: float = 0.5,
    interior_trim: int = 2,
) -> dict[str, Any]:
    """Compute objective-matched validation metrics + cross-arm diagnostics + anti-collapse stats."""
    if not scored_val:
        return {"n_val": 0}

    y_true = np.asarray([int(r["outcome_y"]) for r in scored_val], dtype=np.int64)
    bag_logits = np.asarray([float(r["bag_logit"]) for r in scored_val], dtype=np.float64)
    val_auroc = float(binary_auroc(y_true, bag_logits))

    bce_vals = [
        max(float(s), 0.0) - float(s) * int(y) + math.log1p(math.exp(-abs(float(s))))
        for y, s in zip(y_true, bag_logits)
    ]

    int_logits_list: list[float] = []
    mean_logits_list: list[float] = []
    sm05_logits_list: list[float] = []
    z0_vals: list[float] = []
    within_stds: list[float] = []
    pos_fp_steps: list[float] = []
    pos_min_zs: list[float] = []
    int_minus_last: list[float] = []
    fail_min_relpos: list[float] = []

    by_task_full: dict[str, tuple[list[float], list[float]]] = collections.defaultdict(lambda: ([], []))
    by_task_int: dict[str, tuple[list[float], list[float]]] = collections.defaultdict(lambda: ([], []))

    for r in scored_val:
        yi = int(r["outcome_y"])
        tid = f"{r.get('source', '')}::{r['task_id']}"
        z_all = r["step_logits"]
        mask = r.get("scoreable_mask")
        z_s = [float(z) for z, m in zip(z_all, mask) if m] if mask is not None else [float(z) for z in z_all]
        if not z_s:
            z_s = [0.0]

        if len(z_s) > interior_trim + 1:
            z_int = z_s[:-interior_trim]
        elif len(z_s) > 1:
            z_int = z_s[:-1]
        else:
            z_int = z_s

        int_bag = _pool_np(z_int, objective=objective, kappa=kappa)
        int_logits_list.append(int_bag)
        mean_logits_list.append(float(np.mean(z_s)))
        sm05_logits_list.append(_softmin_np(z_s, kappa=0.5))
        if "z0" in r:
            z0_vals.append(float(r["z0"]))
        if len(z_s) >= 2:
            within_stds.append(float(np.std(z_s)))

        slot = 0 if yi == 1 else 1
        by_task_full[tid][slot].append(float(r["bag_logit"]))
        by_task_int[tid][slot].append(int_bag)

        if yi == 1:
            pos_fp_steps.extend(1.0 if z < 0.0 else 0.0 for z in z_s)
            pos_min_zs.append(min(z_s))
        else:
            if len(z_s) > 1:
                fail_min_relpos.append(int(np.argmin(z_s)) / float(len(z_s) - 1))
        if len(z_s) >= 3:
            int_minus_last.append(float(np.mean(z_s[:-1]) - z_s[-1]))

    val_interior_auroc = float(binary_auroc(y_true, np.asarray(int_logits_list, dtype=np.float64)))
    val_mean_auroc = float(binary_auroc(y_true, np.asarray(mean_logits_list, dtype=np.float64)))
    val_softmin_k05_auroc = float(binary_auroc(y_true, np.asarray(sm05_logits_list, dtype=np.float64)))

    def _pair_stats(by_t: dict[str, tuple[list[float], list[float]]]) -> tuple[float, float]:
        hits: list[float] = []
        gaps: list[float] = []
        for ps, fs in by_t.values():
            for sp in ps:
                for sf in fs:
                    hits.append(1.0 if sp > sf else (0.5 if sp == sf else 0.0))
                    gaps.append(sp - sf)
        if not hits:
            return float("nan"), float("nan")
        return float(np.mean(hits)), float(np.mean(gaps))

    pair_acc, pair_gap = _pair_stats(by_task_full)
    int_pair_acc, _ = _pair_stats(by_task_int)
    composite = 0.5 * val_auroc + 0.5 * (pair_acc if math.isfinite(pair_acc) else val_auroc)

    return {
        "n_val": int(len(scored_val)),
        "val_auroc": round(val_auroc, 5),
        "val_pair_acc": round(pair_acc, 5) if math.isfinite(pair_acc) else float("nan"),
        "val_interior_auroc": round(val_interior_auroc, 5),
        "val_interior_pair_acc": round(int_pair_acc, 5) if math.isfinite(int_pair_acc) else float("nan"),
        "val_mean_auroc": round(val_mean_auroc, 5),
        "val_softmin_k05_auroc": round(val_softmin_k05_auroc, 5),
        "val_composite": round(composite, 5),
        "val_bce": round(float(np.mean(bce_vals)), 5),
        "val_pair_gap": round(pair_gap, 4) if math.isfinite(pair_gap) else float("nan"),
        "within_std_mean": round(float(np.mean(within_stds)), 4) if within_stds else float("nan"),
        "z0_mean": round(float(np.mean(z0_vals)), 4) if z0_vals else float("nan"),
        "z0_std": round(float(np.std(z0_vals)), 4) if z0_vals else float("nan"),
        "pos_fp": round(float(np.mean(pos_fp_steps)), 4) if pos_fp_steps else float("nan"),
        "pos_min_z_med": round(float(np.median(pos_min_zs)), 4) if pos_min_zs else float("nan"),
        "interior_minus_last_z": round(float(np.mean(int_minus_last)), 4) if int_minus_last else float("nan"),
        "fail_min_relpos_mean": round(float(np.mean(fail_min_relpos)), 4) if fail_min_relpos else float("nan"),
    }


def _encode_rows(
    rows: Sequence[dict[str, Any]],
    tok,
    *,
    max_seq_len: int,
    trunc_cfg: dict[str, Any],
) -> list[AgenticEncodedTrace]:
    return [
        format_and_encode_agentic_v2(
            str(r.get("prompt") or ""),
            r["steps"],
            tok,
            max_seq_len=max_seq_len,
            obs_max_tokens=int(trunc_cfg["obs_max_tokens"]),
            reason_max_tokens=int(trunc_cfg["reason_max_tokens"]),
            head_ratio=float(trunc_cfg.get("head_ratio", 0.6)),
            obs_agents=list(trunc_cfg["obs_agents"]),
            dynamic_shrink_to_fit=bool(trunc_cfg.get("dynamic_shrink_to_fit", True)),
            drop_leading_user_step=True,
            drop_final_answer_turn=False,
            use_canonical_agents=False,
            strip_terminate=False,
            append_eos=False,
        )
        for r in rows
    ]


def run_arm(cfg: dict[str, Any], out_dir: Path, arm_name: str, *, smoke: bool = False) -> dict[str, Any]:
    params = cfg["params"]
    arm_cfg = params["arms"][arm_name]
    sys_key = str(arm_cfg["system_key"])
    obj_cfg = build_objective_config(params, arm_cfg)
    ddp_backend = str(params.get("ddp_backend", "gloo"))
    rank, world_size, _local_rank, device, used_backend = init_fast_ddp(backend=ddp_backend)
    is_main = rank == 0

    try:
        model_cfg = cfg["setup"]["model"]["content"]
        trunc_cfg = model_cfg["step_truncation"]
        lora_cfg = model_cfg["lora"]
        ds_by_id = {entry["id"]: entry["content"] for entry in cfg["setup"]["dataset"]}
        ds_by_sys = {str(entry["content"].get("system") or ""): entry["content"] for entry in cfg["setup"]["dataset"]}
        eval_cfg = ds_by_id["agentic_eval_benchmarks_v2"]
        sys_ds_cfg = ds_by_sys["captain_agent"] if sys_key == "captain" else ds_by_sys["magentic_one"]
        dual_view = bool(sys_ds_cfg["dual_view"])
        eval_split_names = list(sys_ds_cfg["eval_splits"])

        train_seed = int(params["train_seed"])
        random.seed(train_seed)
        np.random.seed(train_seed)
        torch.manual_seed(train_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(train_seed)

        prep_dir = out_dir / "prepared" / sys_key
        eval_dir = REPO / eval_cfg["output_dir"]
        train_stem = f"clean_mixed_{int(params['subset_n'])}"

        if dual_view:
            train_views = {
                "ww_ag_view": _read_jsonl(prep_dir / f"{train_stem}_ww_ag_view.jsonl"),
                "te_cap_view": _read_jsonl(prep_dir / f"{train_stem}_te_cap_view.jsonl"),
            }
            val_views = {
                "ww_ag_view": _read_jsonl(prep_dir / "val_clean_ww_ag_view.jsonl"),
                "te_cap_view": _read_jsonl(prep_dir / "val_clean_te_cap_view.jsonl"),
            }
            base_train_rows = train_views["ww_ag_view"]
        else:
            train_views = {"standard": _read_jsonl(prep_dir / f"{train_stem}.jsonl")}
            val_views = {"standard": _read_jsonl(prep_dir / "val_clean.jsonl")}
            base_train_rows = train_views["standard"]

        ood_raw: dict[str, list[dict[str, Any]]] = {}
        for sp in eval_split_names:
            rows_sp = _read_jsonl(eval_dir / f"{sp}.jsonl")
            ood_raw[sp] = rows_sp[:4] if smoke else rows_sp

        model_path = str(model_cfg["model_path"])
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        pad_token_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
        tr_max_len = int(model_cfg["max_seq_len"])
        ev_max_len = int(model_cfg["eval_max_seq_len"])

        t0 = time.time()
        train_enc_by_view = {
            vn: _encode_rows(vrows, tok, max_seq_len=tr_max_len, trunc_cfg=trunc_cfg)
            for vn, vrows in train_views.items()
        }
        val_enc_by_view = {
            vn: _encode_rows(vrows, tok, max_seq_len=ev_max_len, trunc_cfg=trunc_cfg)
            for vn, vrows in val_views.items()
        }
        ood_enc = {
            sp: _encode_rows(rows_sp, tok, max_seq_len=ev_max_len, trunc_cfg=trunc_cfg)
            for sp, rows_sp in ood_raw.items()
        }
        if is_main:
            first_enc = next(iter(train_enc_by_view.values()))
            tr_lens = [len(e.input_ids) for e in first_enc]
            print(
                f"[{arm_name}] Tokenized N={len(base_train_rows)} (views={list(train_views.keys())}, "
                f"med={int(np.median(tr_lens))} p95={int(np.percentile(tr_lens, 95))} max={max(tr_lens)} toks, "
                f"world_size={world_size} backend={used_backend}) in {time.time() - t0:.1f}s",
                flush=True,
            )

        model, head, engine_info = load_fast_backbone_and_lora(
            model_path,
            lora_target_modules=list(lora_cfg["target_modules"]),
            lora_r=int(lora_cfg["r"]),
            lora_alpha=float(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            adapter_name=ADAPTER_NAME,
            device=device,
            prefer_flash_attn_2=True,
            use_fast_lora=bool(params.get("use_fast_lora", True)),
            compile_hotspots=bool(params.get("compile_hotspots", True)),
            init_head_bias=float(params.get("init_head_bias", 0.0)),
        )
        lora_params = [p for p in model.parameters() if p.requires_grad]
        head_params = list(head.parameters())
        if not lora_params:
            raise RuntimeError("No trainable LoRA parameters found!")

        lr_lora = float(arm_cfg.get("lr_lora", params["lr_lora"]))
        lr_head = float(arm_cfg.get("lr_head", params["lr_head"]))
        n_epochs = 1 if smoke else int(params["num_epochs"])
        eff_bs = 4 if smoke else int(params["batch_size"])
        epoch_batches = [
            build_balanced_epoch_batches(base_train_rows, batch_size=eff_bs, seed=train_seed, epoch=ep)
            for ep in range(n_epochs)
        ]
        total_steps = sum(len(b) for b in epoch_batches)
        warmup_steps = max(1, int(round(total_steps * float(params["warmup_ratio"]))))
        interior_trim = int(params.get("interior_trim_steps", 2))
        max_grad_norm = float(params["max_grad_norm"])
        pack_token_budget = int(params.get("pack_token_budget", 10240))
        eval_token_budget = int(params.get("eval_token_budget", 32768))
        pack_mode = str(params.get("pack_mode", "varlen"))
        adaptive_gc = bool(params.get("adaptive_grad_ckpt", True))

        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": lr_lora, "weight_decay": float(params["weight_decay"])},
                {"params": head_params, "lr": lr_head, "weight_decay": float(params["weight_decay"])},
            ],
            fused=torch.cuda.is_available(),
        )

        arm_dir = out_dir / "arms" / arm_name
        ckpt_dir = arm_dir / "checkpoints"
        pt_dir = arm_dir / "per_trace"
        if is_main:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            pt_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        eval_history: list[dict[str, Any]] = []
        train_log: list[dict[str, Any]] = []
        best_scores = {"val_auroc": -1.0, "val_pair_acc": -1.0, "val_interior_auroc": -1.0}
        best_tags = {"val_auroc": "ep0.0", "val_pair_acc": "ep0.0", "val_interior_auroc": "ep0.0"}
        resume_step = 0

        eh_path = arm_dir / "eval_history.json"
        if eh_path.is_file():
            prev_eh = json.loads(eh_path.read_text(encoding="utf-8"))
            if prev_eh and int(prev_eh[-1].get("step", 0)) > 0:
                last_rec = prev_eh[-1]
                last_ckpt = ckpt_dir / f"ckpt_{last_rec['tag']}.pt"
                if last_ckpt.is_file():
                    eval_history = list(prev_eh)
                    resume_step = int(last_rec["step"])
                    load_c009_ckpt(model, head, None, ADAPTER_NAME, last_ckpt, strict_head=True)
                    set_active_adapter(model, ADAPTER_NAME, trainable=True)
                    for rec_prev in eval_history:
                        if float(rec_prev.get("epoch", 0.0)) <= 0.0:
                            continue
                        for mk in ("val_auroc", "val_pair_acc", "val_interior_auroc"):
                            sv = float(rec_prev.get("val", {}).get(mk, float("nan")))
                            if math.isfinite(sv) and sv > best_scores[mk]:
                                best_scores[mk] = sv
                                best_tags[mk] = str(rec_prev["tag"])
                    opt_path = ckpt_dir / "resume_opt.pt"
                    if opt_path.is_file():
                        opt_state = torch.load(opt_path, map_location="cpu", weights_only=False)
                        if int(opt_state.get("step", -1)) == resume_step:
                            optimizer.load_state_dict(opt_state["optimizer_state_dict"])
                            train_log = list(opt_state.get("train_log") or [])
                    if is_main:
                        print(
                            f"[{arm_name}] Resuming from {last_ckpt.name} (step={resume_step}/{total_steps}, "
                            f"ep={last_rec['epoch']:.1f}, opt_restored={bool(train_log)}, best={best_tags})",
                            flush=True,
                        )

        broadcast_trainable_params(lora_params + head_params, world_size, backend=used_backend)
        if is_main:
            print(
                f"[{arm_name}] Cold-start ready | obj={obj_cfg.objective} kappa={obj_cfg.kappa} "
                f"w_bag={obj_cfg.bag_bce_weight} w_pfx={obj_cfg.prefix_bce_weight} "
                f"max_gn={max_grad_norm} engine={engine_info} lora_b_norm={_lora_b_mean_norm(model, ADAPTER_NAME):.4f}",
                flush=True,
            )

        def _eval_and_record(tag: str, step_num: int, epoch_f: float, *, save_per_trace: bool) -> dict[str, Any]:
            if dual_view:
                val_scored_all: list[dict[str, Any]] = []
                val_by_v: dict[str, Any] = {}
                for vn in ("ww_ag_view", "te_cap_view"):
                    sc_v = score_split_batched(
                        model, head, val_views[vn], val_enc_by_view[vn], device,
                        objective=obj_cfg.objective, kappa=obj_cfg.kappa, topk=obj_cfg.topk,
                        eval_token_budget=eval_token_budget, pack_mode=pack_mode, pad_token_id=pad_token_id,
                        rank=rank, world_size=world_size, desc=f"[{arm_name}] val {tag} {vn}",
                    )
                    if is_main:
                        val_by_v[vn] = evaluate_val_metrics_p1b(
                            sc_v, objective=obj_cfg.objective, kappa=obj_cfg.kappa, interior_trim=interior_trim
                        )
                        val_scored_all.extend(sc_v)
                val_m = (
                    evaluate_val_metrics_p1b(
                        val_scored_all, objective=obj_cfg.objective, kappa=obj_cfg.kappa, interior_trim=interior_trim
                    )
                    if is_main
                    else {}
                )
                if is_main:
                    val_m["per_view"] = val_by_v
            else:
                sc_v = score_split_batched(
                    model, head, val_views["standard"], val_enc_by_view["standard"], device,
                    objective=obj_cfg.objective, kappa=obj_cfg.kappa, topk=obj_cfg.topk,
                    eval_token_budget=eval_token_budget, pack_mode=pack_mode, pad_token_id=pad_token_id,
                    rank=rank, world_size=world_size, desc=f"[{arm_name}] val {tag}",
                )
                val_m = (
                    evaluate_val_metrics_p1b(
                        sc_v, objective=obj_cfg.objective, kappa=obj_cfg.kappa, interior_trim=interior_trim
                    )
                    if is_main
                    else {}
                )

            ood_metrics: dict[str, Any] = {}
            ood_traces_cache: dict[str, list[dict[str, Any]]] = {}
            for sp in eval_split_names:
                sc_sp = score_split_batched(
                    model, head, ood_raw[sp], ood_enc[sp], device,
                    objective=obj_cfg.objective, kappa=obj_cfg.kappa, topk=obj_cfg.topk,
                    eval_token_budget=eval_token_budget, pack_mode=pack_mode, pad_token_id=pad_token_id,
                    rank=rank, world_size=world_size, desc=f"[{arm_name}] {sp} {tag}",
                )
                if is_main:
                    z_map = {x["id"]: x["step_logits"] for x in sc_sp}
                    z0_map = {x["id"]: float(x["z0"]) for x in sc_sp}
                    ood_metrics[sp] = evaluate_predictions_v2(ood_raw[sp], z_map, z0_by_id=z0_map, exclude_recast_ids=False)
                    if sp == "ww_ag":
                        ood_metrics["ww_ag_recast124"] = evaluate_predictions_v2(
                            ood_raw[sp], z_map, z0_by_id=z0_map, exclude_recast_ids=True
                        )
                    ood_traces_cache[sp] = [
                        {"id": x["id"], "gt_orig": x.get("gt_orig", -1), "z0": x["z0"], "z": x["step_logits"]}
                        for x in sc_sp
                    ]
                    if save_per_trace:
                        _write_jsonl(ood_traces_cache[sp], pt_dir / f"{tag}_{sp}.jsonl")

            if is_main:
                ood_str = " | ".join(
                    f"{sp} ld={100.0 * ood_metrics[sp]['readouts']['logit_drop']['top1']:.2f}%"
                    f"(pd={100.0 * ood_metrics[sp]['readouts']['prob_drop']['top1']:.2f}%,"
                    f"fep={100.0 * ood_metrics[sp]['readouts']['first_error_post']['top1']:.2f}%,"
                    f"last={100.0 * ood_metrics[sp]['readouts']['logit_drop']['health']['pred_last_rate']:.0f}%)"
                    for sp in eval_split_names
                )
                print(
                    f"[{arm_name}] {tag} (step={step_num}, ep={epoch_f:.1f}) | "
                    f"val={val_m['val_auroc']:.4f} pair={val_m['val_pair_acc']:.4f} "
                    f"int={val_m['val_interior_auroc']:.4f} wstd={val_m['within_std_mean']:.2f} | {ood_str}",
                    flush=True,
                )
            return {
                "tag": tag,
                "step": step_num,
                "epoch": round(epoch_f, 2),
                "val": val_m,
                "ood": ood_metrics,
                "_ood_traces_cache": ood_traces_cache,
            }

        if resume_step == 0:
            h0 = _eval_and_record("ep0.0", 0, 0.0, save_per_trace=False)
            h0.pop("_ood_traces_cache", None)
            if is_main:
                eval_history.append(h0)
                save_c009_ckpt(
                    model, head, None, ADAPTER_NAME, ckpt_dir / "ckpt_ep0.0.pt",
                    metadata={"step": 0, "epoch": 0.0, "val": h0["val"]},
                )

        global_step = 0
        t_train_start = time.time()
        peak_vram_gb = 0.0

        for ep_idx, batches in enumerate(epoch_batches):
            steps_in_ep = len(batches)
            mid_step_in_ep = max(1, steps_in_ep // 2)

            if global_step + steps_in_ep <= resume_step:
                global_step += steps_in_ep
                continue

            if dual_view:
                ep_view_for_idx = [assign_epoch_view(str(r["task_id"]), ep_idx) for r in base_train_rows]
                if is_main:
                    n_ww = sum(1 for v in ep_view_for_idx if v == "ww_ag_view")
                    print(
                        f"[{arm_name}] Epoch {ep_idx + 1}/{n_epochs} dual-view: ww_ag={n_ww}, te_cap={len(ep_view_for_idx) - n_ww}",
                        flush=True,
                    )
            else:
                ep_view_for_idx = ["standard"] * len(base_train_rows)

            model.train()
            head.train()
            pbar = (
                tqdm(enumerate(batches, start=1), total=steps_in_ep, desc=f"[{arm_name}] ep{ep_idx + 1}/{n_epochs}", leave=True)
                if is_main
                else enumerate(batches, start=1)
            )

            for b_in_ep, batch in pbar:
                if global_step < resume_step:
                    global_step += 1
                    continue

                lr_mult = _cosine_lr_mult(global_step, total_steps, warmup_steps)
                optimizer.param_groups[0]["lr"] = lr_lora * lr_mult
                optimizer.param_groups[1]["lr"] = lr_head * lr_mult

                batch_rows = [train_views[ep_view_for_idx[idx_i]][idx_i] for idx_i in batch]
                batch_encs = [train_enc_by_view[ep_view_for_idx[idx_i]][idx_i] for idx_i in batch]

                step_stats = run_fast_train_step(
                    model,
                    head,
                    batch_rows,
                    batch_encs,
                    optimizer,
                    lora_params,
                    head_params,
                    device,
                    obj_cfg=obj_cfg,
                    max_grad_norm=max_grad_norm,
                    pack_token_budget=pack_token_budget,
                    pack_mode=pack_mode,
                    pad_token_id=pad_token_id,
                    adaptive_gc=adaptive_gc,
                    rank=rank,
                    world_size=world_size,
                    ddp_backend=used_backend,
                )
                global_step += 1

                if torch.cuda.is_available():
                    peak_vram_gb = max(peak_vram_gb, float(torch.cuda.max_memory_allocated(device) / (1024**3)))

                if is_main:
                    train_log.append(
                        {
                            "step": global_step,
                            "epoch": round(ep_idx + b_in_ep / float(steps_in_ep), 4),
                            "bce": round(float(step_stats["bce"]), 5),
                            "prefix_bce": round(float(step_stats["prefix_bce"]), 5),
                            "acc05": round(float(step_stats["acc05"]), 4),
                            "gn_lora": round(float(step_stats["gn_lora"]), 4),
                            "gn_head": round(float(step_stats["gn_head"]), 4),
                            "lr_lora": round(lr_lora * lr_mult, 8),
                            "n_packs": int(step_stats["n_local_packs"]),
                        }
                    )
                    pbar.set_postfix(
                        bce=f"{step_stats['bce']:.3f}",
                        pfx=f"{step_stats['prefix_bce']:.3f}",
                        acc=f"{step_stats['acc05']:.2f}",
                        gL=f"{step_stats['gn_lora']:.2f}",
                        gH=f"{step_stats['gn_head']:.2f}",
                    )

                is_mid = (b_in_ep == mid_step_in_ep) and (b_in_ep < steps_in_ep)
                is_end = b_in_ep == steps_in_ep
                if is_mid or is_end:
                    ep_val = (ep_idx + 0.5) if is_mid else float(ep_idx + 1)
                    tag = f"ep{ep_val:.1f}"
                    rec_h = _eval_and_record(tag, global_step, ep_val, save_per_trace=is_end)
                    ood_cache = rec_h.pop("_ood_traces_cache", {})
                    if is_main:
                        eval_history.append(rec_h)
                        save_c009_ckpt(
                            model, head, None, ADAPTER_NAME, ckpt_dir / f"ckpt_{tag}.pt",
                            metadata={"step": global_step, "epoch": ep_val, "val": rec_h["val"]},
                        )
                        is_new_best = False
                        for mk, fname in (
                            ("val_auroc", "ckpt_best_val_auroc.pt"),
                            ("val_pair_acc", "ckpt_best_val_pair.pt"),
                            ("val_interior_auroc", "ckpt_best_val_interior.pt"),
                        ):
                            sv = float(rec_h["val"].get(mk, float("nan")))
                            if math.isfinite(sv) and sv > best_scores[mk]:
                                best_scores[mk] = sv
                                best_tags[mk] = tag
                                is_new_best = True
                                save_c009_ckpt(
                                    model, head, None, ADAPTER_NAME, ckpt_dir / fname,
                                    metadata={"step": global_step, "epoch": ep_val, "metric": mk, "val": rec_h["val"]},
                                )
                        if is_new_best and not is_end:
                            for sp, rows_pt in ood_cache.items():
                                _write_jsonl(rows_pt, pt_dir / f"{tag}_{sp}.jsonl")
                        (arm_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2) + "\n", encoding="utf-8")
                        torch.save(
                            {"step": global_step, "optimizer_state_dict": optimizer.state_dict(), "train_log": train_log},
                            ckpt_dir / "resume_opt.pt",
                        )
                    if world_size > 1:
                        dist.barrier()
                    model.train()
                    head.train()

        wall_min = round((time.time() - t_train_start) / 60.0, 2)
        arm_results = {
            "arm": arm_name,
            "system_key": sys_key,
            "objective": obj_cfg.objective,
            "kappa": obj_cfg.kappa,
            "bag_bce_weight": obj_cfg.bag_bce_weight,
            "prefix_bce_weight": obj_cfg.prefix_bce_weight,
            "z0_bce_weight": obj_cfg.z0_bce_weight,
            "dual_view": dual_view,
            "smoke": smoke,
            "world_size": world_size,
            "engine_info": engine_info,
            "n_train": len(base_train_rows),
            "n_epochs": n_epochs,
            "total_steps": global_step,
            "lr_lora": lr_lora,
            "lr_head": lr_head,
            "max_grad_norm": max_grad_norm,
            "peak_vram_gb": round(peak_vram_gb, 2),
            "wall_clock_min": wall_min,
            "best_tags": best_tags,
            "best_scores": best_scores,
            "eval_history": eval_history,
            "train_log": train_log,
        }
        if is_main:
            (arm_dir / "arm_results.json").write_text(json.dumps(arm_results, indent=2) + "\n", encoding="utf-8")
            print(f"[{arm_name}] Done in {wall_min:.1f} min (peak VRAM {peak_vram_gb:.1f} GB); best={best_tags}", flush=True)
        return arm_results
    finally:
        cleanup_fast_ddp(world_size)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate one C010 Pillar 1B pooling arm.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.arm not in cfg["params"]["arms"]:
        raise ValueError(f"Unknown arm {args.arm}; valid: {sorted(cfg['params']['arms'].keys())}")
    run_arm(cfg, args.out_dir, args.arm, smoke=args.smoke)


if __name__ == "__main__":
    main()
