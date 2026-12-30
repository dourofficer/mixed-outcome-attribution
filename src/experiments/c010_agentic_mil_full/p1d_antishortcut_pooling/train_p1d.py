"""C010 Pillar 1D warm-start anti-shortcut pure pooling runner (`p1d_antishortcut_pooling`).

Inputs
    --config    resolved YAML config (written by src.utils.config)
    --out-dir   experiment output root (assets/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling[/smoke])
    --arm       one of {m1_warm_dual_notail_sm05, m1_warm_dual_notail_cvar35,
                        cap_warm_dual_notail_sm05, cap_warm_dual_notail_cvar35}
    --smoke     fast end-to-end verification (16 balanced train / 8 balanced val per view / 4 OOD traces, 1 epoch)

Outputs
    <out>/arms/<arm>/checkpoints/ckpt_ep{tag}.pt      half-epoch checkpoints + best-by-{val_auroc,val_pair,val_interior}
    <out>/arms/<arm>/per_trace/<tag>_<split>.jsonl    full per-trace z_t curves + prompt-anchored z_0 on every 0.5 ep
    <out>/arms/<arm>/eval_history.json                all half-epoch dual-view val + full all-7-readout OOD metrics
    <out>/arms/<arm>/arm_results.json                 final arm summary, train log (incl. int_bce/full_bce), and metadata
"""

from __future__ import annotations

import argparse
import collections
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

from src.experiments.c010_agentic_mil_full.p1d_antishortcut_pooling.pooling_p1d import (  # noqa: E402
    P1DObjectiveConfig,
    pool_p1d_np,
    run_p1d_train_step,
)
from src.utils.agentic_mil_engine import (  # noqa: E402
    _cosine_lr_mult,
    _lora_b_mean_norm,
    load_c009_ckpt,
    save_c009_ckpt,
)
from src.utils.agentic_v2 import AgenticEncodedTrace, format_and_encode_agentic_v2  # noqa: E402
from src.utils.fast_mil_engine import (  # noqa: E402
    broadcast_trainable_params,
    cleanup_fast_ddp,
    init_fast_ddp,
    load_fast_backbone_and_lora,
    score_split_batched,
)
from src.utils.gen_ab_lora import set_active_adapter  # noqa: E402
from src.utils.outcome_core import binary_auroc  # noqa: E402
from src.utils.standardize_v2 import evaluate_predictions_v2  # noqa: E402


ADAPTER_NAME = "c010_p1d_mil"
ALL_READOUTS = (
    "logit_drop",
    "logit_drop_z0",
    "prob_drop",
    "prob_drop_med0",
    "first_error_post",
    "first_thresh_05",
    "neg_logit",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _slice_balanced(rows: Sequence[dict[str, Any]], target_total: int) -> list[dict[str, Any]]:
    half = max(1, int(target_total) // 2)
    pos = [r for r in rows if int(r["outcome_y"]) == 1][:half]
    neg = [r for r in rows if int(r["outcome_y"]) == 0][:half]
    out: list[dict[str, Any]] = []
    for p, n in zip(pos, neg):
        out.append(p)
        out.append(n)
    return out


def build_balanced_epoch_batches(
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int = 16,
    seed: int = 101,
    epoch: int = 0,
) -> list[list[int]]:
    half = max(1, int(batch_size) // 2)
    pos = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 1]
    neg = [i for i, r in enumerate(rows) if int(r["outcome_y"]) == 0]
    rng = random.Random(int(seed) + 1009 * int(epoch))
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_batches = min(len(pos), len(neg)) // half
    return [pos[b * half : (b + 1) * half] + neg[b * half : (b + 1) * half] for b in range(n_batches)]


def build_p1d_objective_config(params: dict[str, Any], arm_cfg: dict[str, Any]) -> P1DObjectiveConfig:
    return P1DObjectiveConfig(
        objective=str(arm_cfg["objective"]),
        kappa=float(arm_cfg.get("kappa", params.get("kappa", 0.5))),
        interior_weight=float(arm_cfg.get("interior_weight", params.get("interior_weight", 0.65))),
        max_tail_trim=int(arm_cfg.get("max_tail_trim", params.get("max_tail_trim", 3))),
        max_tail_frac=float(arm_cfg.get("max_tail_frac", params.get("max_tail_frac", 0.25))),
        cvar_frac=float(arm_cfg.get("cvar_frac", params.get("cvar_frac", 0.35))),
        cvar_min_k=int(arm_cfg.get("cvar_min_k", params.get("cvar_min_k", 2))),
        cvar_max_k=int(arm_cfg.get("cvar_max_k", params.get("cvar_max_k", 4))),
        cvar_blend=float(arm_cfg.get("cvar_blend", params.get("cvar_blend", 0.50))),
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


def evaluate_val_metrics_p1d(
    scored_val: Sequence[dict[str, Any]],
    *,
    obj_cfg: P1DObjectiveConfig,
    interior_trim: int = 2,
) -> dict[str, Any]:
    if not scored_val:
        return {"n_val": 0}

    y_true = np.asarray([int(r["outcome_y"]) for r in scored_val], dtype=np.int64)
    bag_logits: list[float] = []
    int2_logits: list[float] = []
    int3_logits: list[float] = []
    sm05_logits: list[float] = []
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

        bag_l = pool_p1d_np(z_s, obj_cfg)
        r["bag_logit"] = bag_l
        bag_logits.append(bag_l)

        z_int2 = z_s[:-interior_trim] if len(z_s) > interior_trim + 1 else (z_s[:-1] if len(z_s) > 1 else z_s)
        z_int3 = z_s[:-3] if len(z_s) > 4 else (z_s[:-1] if len(z_s) > 1 else z_s)
        int2_b = _softmin_np(z_int2, kappa=obj_cfg.kappa)
        int3_b = _softmin_np(z_int3, kappa=obj_cfg.kappa)
        int2_logits.append(int2_b)
        int3_logits.append(int3_b)
        sm05_logits.append(_softmin_np(z_s, kappa=0.5))

        if "z0" in r:
            z0_vals.append(float(r["z0"]))
        if len(z_s) >= 2:
            within_stds.append(float(np.std(z_s)))

        slot = 0 if yi == 1 else 1
        by_task_full[tid][slot].append(bag_l)
        by_task_int[tid][slot].append(int2_b)

        if yi == 1:
            pos_fp_steps.extend(1.0 if z < 0.0 else 0.0 for z in z_s)
            pos_min_zs.append(min(z_s))
        else:
            if len(z_s) > 1:
                fail_min_relpos.append(int(np.argmin(z_s)) / float(len(z_s) - 1))
        if len(z_s) >= 3:
            int_minus_last.append(float(np.mean(z_s[:-1]) - z_s[-1]))

    bag_arr = np.asarray(bag_logits, dtype=np.float64)
    val_auroc = float(binary_auroc(y_true, bag_arr))
    bce_vals = [
        max(float(s), 0.0) - float(s) * int(y) + math.log1p(math.exp(-abs(float(s))))
        for y, s in zip(y_true, bag_arr)
    ]
    val_interior_auroc = float(binary_auroc(y_true, np.asarray(int2_logits, dtype=np.float64)))
    val_int_trim3_auroc = float(binary_auroc(y_true, np.asarray(int3_logits, dtype=np.float64)))
    val_softmin_k05_auroc = float(binary_auroc(y_true, np.asarray(sm05_logits, dtype=np.float64)))

    def _pair_stats(by_t: dict[str, tuple[list[float], list[float]]]) -> tuple[float, float]:
        hits, gaps = [], []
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
    return {
        "n_val": int(len(scored_val)),
        "val_auroc": round(val_auroc, 5),
        "val_pair_acc": round(pair_acc, 5) if math.isfinite(pair_acc) else float("nan"),
        "val_interior_auroc": round(val_interior_auroc, 5),
        "val_int_trim3_auroc": round(val_int_trim3_auroc, 5),
        "val_interior_pair_acc": round(int_pair_acc, 5) if math.isfinite(int_pair_acc) else float("nan"),
        "val_softmin_k05_auroc": round(val_softmin_k05_auroc, 5),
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
    obj_cfg = build_p1d_objective_config(params, arm_cfg)
    ddp_backend = str(params.get("ddp_backend", "gloo"))
    rank, world_size, _local_rank, device, used_backend = init_fast_ddp(backend=ddp_backend)
    is_main = rank == 0

    try:
        model_cfg = cfg["setup"]["model"]["content"]
        trunc_cfg = model_cfg["step_truncation"]
        lora_cfg = model_cfg["lora"]
        ds_by_id = {entry["id"]: entry["content"] for entry in cfg["setup"]["dataset"]}
        eval_cfg = ds_by_id["agentic_eval_benchmarks_v2"]

        train_seed = int(params["train_seed"])
        random.seed(train_seed)
        np.random.seed(train_seed)
        torch.manual_seed(train_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(train_seed)

        prep_root = REPO / str(params["prepared_dir"])
        prep_dir = prep_root / sys_key
        eval_dir = REPO / eval_cfg["output_dir"]
        n_by_sys = dict(params.get("subset_n_by_system") or {})
        sys_subset_n = int(n_by_sys.get(sys_key, params["subset_n"]))
        train_stem = f"clean_mixed_{sys_subset_n}_fixed_dual"
        train_rows = _read_jsonl(prep_dir / f"{train_stem}.jsonl")

        if sys_key == "m1":
            val_views = {
                "ww_hc_view": _read_jsonl(prep_dir / "val_clean_ww_hc_view.jsonl"),
                "te_m1_view": _read_jsonl(prep_dir / "val_clean_te_m1_view.jsonl"),
            }
            eval_split_names = ["ww_hc", "te_m1"]
            ood_raw = {
                "ww_hc": _read_jsonl(eval_dir / "ww_hc.jsonl"),
                "te_m1": _read_jsonl(eval_dir / "te_m1.jsonl"),
            }
            ww_ag_noterm_raw: list[dict[str, Any]] = []
        else:
            val_views = {
                "ww_ag_view": _read_jsonl(prep_dir / "val_clean_ww_ag_view.jsonl"),
                "te_cap_view": _read_jsonl(prep_dir / "val_clean_te_cap_view.jsonl"),
            }
            eval_split_names = ["ww_ag", "te_cap"]
            ww_ag_path = prep_root / "eval_ww_ag_merged.jsonl"
            ww_ag_nt_path = prep_root / "eval_ww_ag_merged_noterm.jsonl"
            ood_raw = {
                "ww_ag": _read_jsonl(ww_ag_path),
                "te_cap": _read_jsonl(eval_dir / "te_cap.jsonl"),
            }
            ww_ag_noterm_raw = _read_jsonl(ww_ag_nt_path) if ww_ag_nt_path.is_file() else []

        if smoke:
            train_rows = _slice_balanced(train_rows, 16)
            val_views = {vn: _slice_balanced(vr, 8) for vn, vr in val_views.items()}
            ood_raw = {sp: rows_sp[:4] for sp, rows_sp in ood_raw.items()}
            ww_ag_noterm_raw = ww_ag_noterm_raw[:4]

        model_path = str(model_cfg["model_path"])
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        pad_token_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
        tr_max_len = int(model_cfg["max_seq_len"])
        ev_max_len = int(model_cfg["eval_max_seq_len"])

        t0 = time.time()
        train_enc = _encode_rows(train_rows, tok, max_seq_len=tr_max_len, trunc_cfg=trunc_cfg)
        val_enc_by_view = {vn: _encode_rows(vr, tok, max_seq_len=ev_max_len, trunc_cfg=trunc_cfg) for vn, vr in val_views.items()}
        ood_enc = {sp: _encode_rows(rs, tok, max_seq_len=ev_max_len, trunc_cfg=trunc_cfg) for sp, rs in ood_raw.items()}
        if is_main:
            tr_lens = [len(e.input_ids) for e in train_enc]
            print(
                f"[{arm_name}] Tokenized read-only StandardizeV2.1 N={len(train_rows)} (med={int(np.median(tr_lens))} "
                f"p95={int(np.percentile(tr_lens, 95))} max={max(tr_lens)} toks) in {time.time() - t0:.1f}s",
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
        ws_path = REPO / str(params["c005_warm_start_ckpt"])
        if not ws_path.is_file():
            raise FileNotFoundError(f"C005 warm-start checkpoint not found: {ws_path}")
        load_c009_ckpt(model, head, None, ADAPTER_NAME, ws_path, strict_head=True)
        set_active_adapter(model, ADAPTER_NAME, trainable=True)

        lora_params = [p for p in model.parameters() if p.requires_grad]
        head_params = list(head.parameters())

        lr_lora = float(arm_cfg.get("lr_lora", params["lr_lora"]))
        lr_head = float(arm_cfg.get("lr_head", params["lr_head"]))
        ep_by_sys = dict(params.get("num_epochs_by_system") or {})
        n_epochs = 1 if smoke else int(arm_cfg.get("num_epochs", ep_by_sys.get(sys_key, params["num_epochs"])))
        eff_bs = 4 if smoke else int(params["batch_size"])
        epoch_batches = [
            build_balanced_epoch_batches(train_rows, batch_size=eff_bs, seed=train_seed, epoch=ep)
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
                        print(f"[{arm_name}] Resuming from {last_ckpt.name} (step={resume_step}/{total_steps})", flush=True)

        broadcast_trainable_params(lora_params + head_params, world_size, backend=used_backend)
        if is_main:
            print(
                f"[{arm_name}] Warm-start ready ({ws_path.name}, lora_b_norm={_lora_b_mean_norm(model, ADAPTER_NAME):.4f}) | "
                f"obj={obj_cfg.objective} kappa={obj_cfg.kappa} int_w={obj_cfg.interior_weight} "
                f"trim=({obj_cfg.max_tail_trim},{obj_cfg.max_tail_frac}) cvar=({obj_cfg.cvar_frac},{obj_cfg.cvar_min_k}..{obj_cfg.cvar_max_k},{obj_cfg.cvar_blend}) "
                f"epochs={n_epochs} lr=({lr_lora:.1e},{lr_head:.1e}) engine={engine_info}",
                flush=True,
            )

        def _eval_and_record(tag: str, step_num: int, epoch_f: float, *, save_per_trace: bool) -> dict[str, Any]:
            val_scored_all: list[dict[str, Any]] = []
            val_by_v: dict[str, Any] = {}
            for vn in val_views:
                sc_v = score_split_batched(
                    model, head, val_views[vn], val_enc_by_view[vn], device,
                    objective="softmin", kappa=obj_cfg.kappa, topk=3, topk_frac=0.0,
                    eval_token_budget=eval_token_budget, pack_mode=pack_mode, pad_token_id=pad_token_id,
                    rank=rank, world_size=world_size, desc=f"[{arm_name}] val {tag} {vn}",
                )
                if is_main:
                    val_by_v[vn] = evaluate_val_metrics_p1d(sc_v, obj_cfg=obj_cfg, interior_trim=interior_trim)
                    val_scored_all.extend(sc_v)
            val_m = evaluate_val_metrics_p1d(val_scored_all, obj_cfg=obj_cfg, interior_trim=interior_trim) if is_main else {}
            if is_main:
                val_m["per_view"] = val_by_v

            ood_metrics: dict[str, Any] = {}
            for sp in eval_split_names:
                sc_sp = score_split_batched(
                    model, head, ood_raw[sp], ood_enc[sp], device,
                    objective="softmin", kappa=obj_cfg.kappa, topk=3, topk_frac=0.0,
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
                        if ww_ag_noterm_raw:
                            z_nt = {
                                r_nt["id"]: z_map[r_nt["id"]][: len(r_nt["steps"])]
                                for r_nt in ww_ag_noterm_raw
                                if r_nt["id"] in z_map
                            }
                            ood_metrics["ww_ag_noterm_diag"] = evaluate_predictions_v2(
                                ww_ag_noterm_raw, z_nt, z0_by_id=z0_map, exclude_recast_ids=False
                            )
                    if save_per_trace:
                        rows_pt = [
                            {"id": x["id"], "gt_orig": x.get("gt_orig", -1), "z0": x["z0"], "z": x["step_logits"]}
                            for x in sc_sp
                        ]
                        _write_jsonl(rows_pt, pt_dir / f"{tag}_{sp}.jsonl")

            if is_main:
                parts = []
                for sp in eval_split_names:
                    rds = ood_metrics[sp]["readouts"]
                    t1s = "/".join(f"{100.0 * rds[rk]['top1']:.1f}" for rk in ALL_READOUTS)
                    last_r = 100.0 * rds["logit_drop"]["health"]["pred_last_rate"]
                    parts.append(f"{sp}[{t1s}](last={last_r:.0f}%)")
                print(
                    f"[{arm_name}] {tag} (step={step_num}, ep={epoch_f:.1f}) | "
                    f"val={val_m['val_auroc']:.4f} pair={val_m['val_pair_acc']:.4f} "
                    f"int={val_m['val_interior_auroc']:.4f} int3={val_m['val_int_trim3_auroc']:.4f} "
                    f"i-l={val_m['interior_minus_last_z']:+.2f} rel={val_m['fail_min_relpos_mean']:.3f} "
                    f"wstd={val_m['within_std_mean']:.2f} | " + " | ".join(parts),
                    flush=True,
                )
            return {
                "tag": tag,
                "step": step_num,
                "epoch": round(epoch_f, 2),
                "val": val_m,
                "ood": ood_metrics,
            }

        if resume_step == 0:
            h0 = _eval_and_record("ep0.0", 0, 0.0, save_per_trace=True)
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

                batch_rows = [train_rows[i] for i in batch]
                batch_encs = [train_enc[i] for i in batch]
                step_stats = run_p1d_train_step(
                    model, head, batch_rows, batch_encs, optimizer, lora_params, head_params, device,
                    obj_cfg=obj_cfg, max_grad_norm=max_grad_norm, pack_token_budget=pack_token_budget,
                    pack_mode=pack_mode, pad_token_id=pad_token_id, adaptive_gc=adaptive_gc,
                    rank=rank, world_size=world_size, ddp_backend=used_backend,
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
                            "int_bce": round(float(step_stats["int_bce"]), 5),
                            "full_bce": round(float(step_stats["full_bce"]), 5),
                            "acc05": round(float(step_stats["acc05"]), 4),
                            "gn_lora": round(float(step_stats["gn_lora"]), 4),
                            "gn_head": round(float(step_stats["gn_head"]), 4),
                            "lr_lora": round(lr_lora * lr_mult, 8),
                            "n_packs": int(step_stats["n_local_packs"]),
                        }
                    )
                    pbar.set_postfix(
                        bce=f"{step_stats['bce']:.3f}",
                        iB=f"{step_stats['int_bce']:.3f}",
                        fB=f"{step_stats['full_bce']:.3f}",
                        acc=f"{step_stats['acc05']:.2f}",
                        gL=f"{step_stats['gn_lora']:.2f}",
                    )

                is_mid = (b_in_ep == mid_step_in_ep) and (b_in_ep < steps_in_ep)
                is_end = b_in_ep == steps_in_ep
                if is_mid or is_end:
                    ep_val = (ep_idx + 0.5) if is_mid else float(ep_idx + 1)
                    tag = f"ep{ep_val:.1f}"
                    rec_h = _eval_and_record(tag, global_step, ep_val, save_per_trace=True)
                    if is_main:
                        eval_history.append(rec_h)
                        save_c009_ckpt(
                            model, head, None, ADAPTER_NAME, ckpt_dir / f"ckpt_{tag}.pt",
                            metadata={"step": global_step, "epoch": ep_val, "val": rec_h["val"]},
                        )
                        for mk, fname in (
                            ("val_auroc", "ckpt_best_val_auroc.pt"),
                            ("val_pair_acc", "ckpt_best_val_pair.pt"),
                            ("val_interior_auroc", "ckpt_best_val_interior.pt"),
                        ):
                            sv = float(rec_h["val"].get(mk, float("nan")))
                            if math.isfinite(sv) and sv > best_scores[mk]:
                                best_scores[mk] = sv
                                best_tags[mk] = tag
                                save_c009_ckpt(
                                    model, head, None, ADAPTER_NAME, ckpt_dir / fname,
                                    metadata={"step": global_step, "epoch": ep_val, "metric": mk, "val": rec_h["val"]},
                                )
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
            "warm_start": True,
            "fixed_dual_view": True,
            "objective": obj_cfg.objective,
            "kappa": obj_cfg.kappa,
            "interior_weight": obj_cfg.interior_weight,
            "max_tail_trim": obj_cfg.max_tail_trim,
            "max_tail_frac": obj_cfg.max_tail_frac,
            "cvar_frac": obj_cfg.cvar_frac,
            "cvar_min_k": obj_cfg.cvar_min_k,
            "cvar_max_k": obj_cfg.cvar_max_k,
            "cvar_blend": obj_cfg.cvar_blend,
            "smoke": smoke,
            "world_size": world_size,
            "engine_info": engine_info,
            "n_train": len(train_rows),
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
    ap = argparse.ArgumentParser(description="Train and evaluate one C010 Pillar 1D anti-shortcut pooling arm.")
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
