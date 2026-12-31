"""Unified single-stage Train-Readout Aligned MIL trainer for C010 `p235_train_readout_aligned`.

Inputs
    --config        Path to `config.resolved.yaml`
    --out-dir       Experiment output directory (`assets/experiments/c010_agentic_mil_full/p235_train_readout_aligned`)
    --arm           Arm id from `params.arms`
    --smoke         Optional smoke mode (16 train / 8 val / 4 eval, 1 epoch, 4 steps)

Outputs
    arms/<arm>/eval_history.json     Half-epoch validation + all OOD metrics (7 standard + 4 onset/2-seg readouts)
    arms/<arm>/arm_results.json      Final summary + best checkpoints by val selector
    arms/<arm>/per_trace/*.jsonl     Per-trace step logits + causal z0 at every checkpoint
    arms/<arm>/checkpoints/*.pt      Epoch checkpoints + val-best checkpoints + resume_opt.pt
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p235_train_readout_aligned.engine_p235 import (
    P235ArmSpec,
    cap_logits_np,
    compute_extra_readouts_np,
    run_p235_train_step,
    score_split_p235,
    softmin_lse_np,
)
from src.utils.agentic_mil_engine import (
    build_balanced_paired_batches,
    load_c009_ckpt,
    save_c009_ckpt,
)
from src.utils.agentic_v2 import AgenticEncodedTrace, format_and_encode_agentic_v2
from src.utils.fast_mil_engine import load_fast_backbone_and_lora
from src.utils.gen_ab_lora import set_active_adapter
from src.utils.outcome_core import binary_auroc
from src.utils.standardize_v2 import compute_readout_scores_v2, evaluate_predictions_v2
from src.utils.step_value_lora import StepValueHead

ADAPTER_NAME = "c010_p235_mil"
ALL_READOUTS = (
    "logit_drop",
    "logit_drop_z0",
    "prob_drop",
    "prob_drop_med0",
    "first_error_post",
    "first_thresh_05",
    "neg_logit",
)
EXTRA_READOUTS = ("runmin_p1", "sse2_z", "sse2_p", "sse2_z0")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(path)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_hidden_size(model: torch.nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if hasattr(cfg, "hidden_size"):
            return int(cfg.hidden_size)
        tc = getattr(cfg, "text_config", None)
        if tc is not None and hasattr(tc, "hidden_size"):
            return int(tc.hidden_size)
    raise AttributeError("Unable to infer hidden_size from model.config")


def _smoke_subset_paired(rows: Sequence[dict[str, Any]], max_n: int) -> list[dict[str, Any]]:
    by_task: dict[tuple[str, str], tuple[list[int], list[int]]] = collections.defaultdict(lambda: ([], []))
    pos_idx, neg_idx = [], []
    for i, r in enumerate(rows):
        y = int(r["outcome_y"])
        key = (str(r.get("source") or ""), str(r.get("task_id") or ""))
        if y == 1:
            pos_idx.append(i)
            by_task[key][0].append(i)
        else:
            neg_idx.append(i)
            by_task[key][1].append(i)

    half = max(1, max_n // 2)
    chosen_pos: list[int] = []
    chosen_neg: list[int] = []
    used: set[int] = set()
    for key in sorted(by_task.keys()):
        if len(chosen_pos) >= half:
            break
        ps, ns = by_task[key]
        if ps and ns:
            chosen_pos.append(ps[0])
            chosen_neg.append(ns[0])
            used.add(ps[0])
            used.add(ns[0])
    for i in pos_idx:
        if len(chosen_pos) >= half:
            break
        if i not in used:
            chosen_pos.append(i)
            used.add(i)
    for i in neg_idx:
        if len(chosen_neg) >= half:
            break
        if i not in used:
            chosen_neg.append(i)
            used.add(i)
    out: list[dict[str, Any]] = []
    for p, n in zip(chosen_pos, chosen_neg):
        out.append(rows[p])
        out.append(rows[n])
    return out


def build_p235_spec(params: dict[str, Any], arm_cfg: dict[str, Any]) -> P235ArmSpec:
    return P235ArmSpec(
        kappa=float(arm_cfg.get("kappa", params.get("kappa", 1.0))),
        logit_cap=float(arm_cfg.get("logit_cap", params.get("logit_cap", 3.0))),
        prefix_fail_trim=int(arm_cfg.get("prefix_fail_trim", params.get("prefix_fail_trim", 1))),
        lambda_prefix=float(arm_cfg.get("lambda_prefix", params.get("lambda_prefix", 0.75))),
        lambda_drop=float(arm_cfg.get("lambda_drop", params.get("lambda_drop", 0.0))),
        lambda_pref_drop=float(arm_cfg.get("lambda_pref_drop", params.get("lambda_pref_drop", 0.0))),
        drop_beta=float(arm_cfg.get("drop_beta", params.get("drop_beta", 10.0))),
        pref_drop_scale=float(arm_cfg.get("pref_drop_scale", params.get("pref_drop_scale", 4.0))),
        pooling_mode="last_token",
    )


def evaluate_val_metrics_p235(
    scored_val: Sequence[dict[str, Any]],
    *,
    spec: P235ArmSpec,
    interior_trim: int = 2,
) -> dict[str, Any]:
    if not scored_val:
        return {"n_val": 0}

    y_true = np.asarray([int(r["outcome_y"]) for r in scored_val], dtype=np.int64)
    bag_logits, int2_logits, int3_logits = [], [], []
    z0_vals, within_stds, pos_fp_steps, int_minus_last, fail_min_relpos = [], [], [], [], []

    by_task_full: dict[str, tuple[list[float], list[float]]] = collections.defaultdict(lambda: ([], []))
    by_task_z: dict[str, tuple[list[list[float]], list[list[float]]]] = collections.defaultdict(lambda: ([], []))

    for r in scored_val:
        yi = int(r["outcome_y"])
        tid = f"{r.get('source', '')}::{r['task_id']}"
        z_all = r["step_logits"]
        mask = r.get("scoreable_mask")
        z_s = [float(z) for z, m in zip(z_all, mask) if m] if mask is not None else [float(z) for z in z_all]
        if not z_s:
            z_s = [0.0]

        zc = cap_logits_np(z_s, spec.logit_cap)
        bag_l = softmin_lse_np(zc, kappa=spec.kappa)
        r["bag_logit"] = bag_l
        bag_logits.append(bag_l)

        z_int2 = zc[:-interior_trim] if len(zc) > interior_trim + 1 else (zc[:-1] if len(zc) > 1 else zc)
        z_int3 = zc[:-3] if len(zc) > 4 else (zc[:-1] if len(zc) > 1 else zc)
        int2_logits.append(softmin_lse_np(z_int2, kappa=spec.kappa))
        int3_logits.append(softmin_lse_np(z_int3, kappa=spec.kappa))

        if "z0" in r:
            z0_vals.append(float(r["z0"]))
        if len(z_s) >= 2:
            within_stds.append(float(np.std(z_s)))

        slot = 0 if yi == 1 else 1
        by_task_full[tid][slot].append(bag_l)
        by_task_z[tid][slot].append(z_s)

        if yi == 1:
            pos_fp_steps.extend(1.0 if z < 0.0 else 0.0 for z in z_s)
        elif len(z_s) > 1:
            fail_min_relpos.append(int(np.argmin(z_s)) / float(len(z_s) - 1))
        if len(z_s) >= 3:
            int_minus_last.append(float(np.mean(z_s[:-1]) - z_s[-1]))

    bag_arr = np.asarray(bag_logits, dtype=np.float64)
    val_auroc = float(binary_auroc(y_true, bag_arr))

    pair_hits, pair_gaps = [], []
    for ps, fs in by_task_full.values():
        for sp in ps:
            for sf in fs:
                pair_hits.append(1.0 if sp > sf else (0.5 if sp == sf else 0.0))
                pair_gaps.append(sp - sf)
    pair_acc = float(np.mean(pair_hits)) if pair_hits else float("nan")

    pref_hits, pref_int_hits = [], []
    for p_zs, f_zs in by_task_z.values():
        for zp in p_zs:
            for zf in f_zs:
                h_sh = max(1, min(len(zp), len(zf)))
                h_int = max(1, min(len(zp), len(zf) - int(spec.prefix_fail_trim)))
                sp_sh = softmin_lse_np(cap_logits_np(zp[:h_sh], spec.logit_cap), kappa=spec.kappa)
                sf_sh = softmin_lse_np(cap_logits_np(zf[:h_sh], spec.logit_cap), kappa=spec.kappa)
                pref_hits.append(1.0 if sp_sh > sf_sh else (0.5 if sp_sh == sf_sh else 0.0))
                sp_in = softmin_lse_np(cap_logits_np(zp[:h_int], spec.logit_cap), kappa=spec.kappa)
                sf_in = softmin_lse_np(cap_logits_np(zf[:h_int], spec.logit_cap), kappa=spec.kappa)
                pref_int_hits.append(1.0 if sp_in > sf_in else (0.5 if sp_in == sf_in else 0.0))

    return {
        "n_val": int(len(scored_val)),
        "val_auroc": round(val_auroc, 5),
        "val_pair_acc": round(pair_acc, 5) if math.isfinite(pair_acc) else float("nan"),
        "val_prefix_pair_acc": round(float(np.mean(pref_hits)), 5) if pref_hits else float("nan"),
        "val_int_prefix_pair_acc": round(float(np.mean(pref_int_hits)), 5) if pref_int_hits else float("nan"),
        "val_interior_auroc": round(float(binary_auroc(y_true, np.asarray(int2_logits, dtype=np.float64))), 5),
        "val_int_trim3_auroc": round(float(binary_auroc(y_true, np.asarray(int3_logits, dtype=np.float64))), 5),
        "val_pair_gap": round(float(np.mean(pair_gaps)), 4) if pair_gaps else float("nan"),
        "within_std_mean": round(float(np.mean(within_stds)), 4) if within_stds else float("nan"),
        "z0_mean": round(float(np.mean(z0_vals)), 4) if z0_vals else float("nan"),
        "pos_fp": round(float(np.mean(pos_fp_steps)), 4) if pos_fp_steps else float("nan"),
        "interior_minus_last_z": round(float(np.mean(int_minus_last)), 4) if int_minus_last else float("nan"),
        "fail_min_relpos_mean": round(float(np.mean(fail_min_relpos)), 4) if fail_min_relpos else float("nan"),
    }


def _attach_extra_and_health(
    ood_res: dict[str, Any],
    records: Sequence[dict[str, Any]],
    z_by_id: dict[str, Sequence[float]],
    z0_by_id: dict[str, float] | None = None,
    *,
    exclude_recast_ids: bool = False,
) -> dict[str, Any]:
    eval_recs = [r for r in records if not (exclude_recast_ids and r.get("recast_excluded"))]
    n_tot = len(eval_recs)
    if n_tot == 0 or not ood_res.get("readouts"):
        return ood_res
    z0_map = z0_by_id or {}
    last_hits = {rn: 0 for rn in ALL_READOUTS}
    extra_t1 = {rn: 0 for rn in EXTRA_READOUTS}
    extra_w1 = {rn: 0 for rn in EXTRA_READOUTS}
    extra_last = {rn: 0 for rn in EXTRA_READOUTS}

    for rec in eval_recs:
        rid = str(rec["id"])
        steps_all = rec["steps"]
        sc_idx = [i for i, st in enumerate(steps_all) if str(st.get("agent") or "").strip().lower() not in ("user", "human")]
        orig_map = rec.get("orig_step_map", list(range(len(steps_all))))
        sc_orig = [int(orig_map[i]) for i in sc_idx]
        z_in = np.asarray(z_by_id[rid], dtype=np.float64)
        z_sc = z_in[sc_idx] if len(z_in) == len(steps_all) else z_in
        if len(z_sc) == 0:
            continue

        ro_scores = compute_readout_scores_v2(z_sc, z_prompt=z0_map.get(rid))
        for rn in ALL_READOUTS:
            if rn in ro_scores and int(np.argsort(-ro_scores[rn], kind="mergesort")[0]) == len(z_sc) - 1:
                last_hits[rn] += 1

        gt_orig = int(rec["gt_orig"])
        gt_pos = sc_orig.index(gt_orig) if gt_orig in sc_orig else -1
        ex_scores = compute_extra_readouts_np(z_sc, z_prompt=z0_map.get(rid))
        for rn in EXTRA_READOUTS:
            pred = int(np.argsort(-ex_scores[rn], kind="mergesort")[0])
            if pred == len(z_sc) - 1:
                extra_last[rn] += 1
            if gt_pos >= 0:
                if pred == gt_pos:
                    extra_t1[rn] += 1
                if abs(pred - gt_pos) <= 1:
                    extra_w1[rn] += 1

    for rn in ALL_READOUTS:
        if rn in ood_res["readouts"]:
            ood_res["readouts"][rn]["health"]["pred_last_surviving_rate"] = round(last_hits[rn] / n_tot, 4)
    for rn in EXTRA_READOUTS:
        ood_res["readouts"][rn] = {
            "top1": round(extra_t1[rn] / n_tot, 5),
            "within1": round(extra_w1[rn] / n_tot, 5),
            "health": {"pred_last_surviving_rate": round(extra_last[rn] / n_tot, 4)},
        }
    return ood_res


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


def run_arm(
    cfg: dict[str, Any],
    out_dir: Path,
    arm_name: str,
    *,
    smoke: bool = False,
    config_path: Path | None = None,
) -> dict[str, Any]:
    params = cfg["params"]
    model_setup = cfg["setup"]["model"]["content"]
    arms_cfg = params["arms"]
    if arm_name not in arms_cfg:
        raise KeyError(f"Unknown arm '{arm_name}'. Available: {sorted(arms_cfg.keys())}")
    arm_cfg = arms_cfg[arm_name]
    sys_key = str(arm_cfg["system_key"])
    spec = build_p235_spec(params, arm_cfg)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_seed = int(arm_cfg.get("train_seed", params["train_seed"]))
    _set_seed(train_seed)
    t_start = time.time()

    prep_dir = REPO / str(params["prepared_dir"])
    if sys_key == "m1":
        train_path = prep_dir / "m1" / "clean_hybrid_75_25_fixed_dual.jsonl"
        val_views = [
            ("ww_hc_view", prep_dir / "m1" / "val_clean_ww_hc_view.jsonl"),
            ("te_m1_view_v24", prep_dir / "m1" / "val_clean_te_m1_view_v22.jsonl"),
        ]
        eval_specs = [
            ("ww_hc", prep_dir / "eval_ww_hc_v22.jsonl", False),
            ("te_m1", prep_dir / "eval_te_m1_v22.jsonl", False),
        ]
    elif sys_key == "captain":
        train_path = prep_dir / "captain" / "clean_hybrid_75_25_fixed_dual.jsonl"
        val_views = [
            ("ww_ag_view", prep_dir / "captain" / "val_clean_ww_ag_view.jsonl"),
            ("te_cap_view", prep_dir / "captain" / "val_clean_te_cap_view.jsonl"),
        ]
        eval_specs = [
            ("ww_ag", prep_dir / "eval_ww_ag_merged.jsonl", False),
            ("ww_ag_recast124", prep_dir / "eval_ww_ag_merged.jsonl", True),
            ("te_cap", prep_dir / "eval_te_cap_v25.jsonl", False),
        ]
    else:
        raise ValueError(f"Unsupported system_key: {sys_key}")

    train_rows = _read_jsonl(train_path)
    val_view_rows = [(vn, _read_jsonl(vp)) for vn, vp in val_views]
    eval_split_rows: dict[str, list[dict[str, Any]]] = {}
    for sname, spath, _excl in eval_specs:
        if spath.name not in eval_split_rows:
            eval_split_rows[spath.name] = _read_jsonl(spath)

    if smoke:
        train_rows = _smoke_subset_paired(train_rows, 16)
        val_view_rows = [(vn, _smoke_subset_paired(vr, 8)) for vn, vr in val_view_rows]
        eval_split_rows = {fn: rows[:4] for fn, rows in eval_split_rows.items()}

    model_path = str(model_setup["model_path"])
    lora_cfg = model_setup["lora"]
    trunc_cfg = model_setup["step_truncation"]
    max_seq_len = int(model_setup["max_seq_len"])
    eval_max_seq_len = int(model_setup["eval_max_seq_len"])

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    pad_token_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))

    train_enc = _encode_rows(train_rows, tok, max_seq_len=max_seq_len, trunc_cfg=trunc_cfg)
    val_view_enc = [(vn, vr, _encode_rows(vr, tok, max_seq_len=eval_max_seq_len, trunc_cfg=trunc_cfg)) for vn, vr in val_view_rows]
    eval_enc_by_file = {
        fn: _encode_rows(rows, tok, max_seq_len=eval_max_seq_len, trunc_cfg=trunc_cfg)
        for fn, rows in eval_split_rows.items()
    }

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
    hidden_size = _get_hidden_size(model)
    assert isinstance(head, StepValueHead)

    ws_path = REPO / str(params["c005_warm_start_ckpt"])
    load_c009_ckpt(model, head, None, ADAPTER_NAME, ws_path, strict_head=True)
    set_active_adapter(model, ADAPTER_NAME, trainable=True)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(head.parameters())

    lr_lora = float(arm_cfg.get("lr_lora", params["lr_lora"]))
    lr_head = float(arm_cfg.get("lr_head", params["lr_head"]))
    n_epochs = 1 if smoke else int(arm_cfg.get("num_epochs", params["num_epochs"]))
    eff_bs = 4 if smoke else int(params["batch_size"])
    epoch_batches = [
        build_balanced_paired_batches(train_rows, batch_size=eff_bs, seed=train_seed, epoch=ep)
        for ep in range(n_epochs)
    ]
    total_steps = sum(len(b) for b in epoch_batches)
    warmup_steps = max(1, int(round(total_steps * float(params["warmup_ratio"]))))
    interior_trim = int(params.get("interior_trim_steps", 2))
    max_grad_norm = float(params["max_grad_norm"])
    pack_token_budget = int(params.get("pack_token_budget", 10240))
    pair_singlepass_budget = int(params.get("pair_singlepass_budget", 20480))
    eval_token_budget = int(params.get("eval_token_budget", 32768))
    pack_mode = str(params.get("pack_mode", "varlen"))
    adaptive_gc = bool(params.get("adaptive_grad_ckpt", True))

    device_vram_gb = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 80.0
    )
    if device_vram_gb < 60.0:
        adaptive_gc = False
        pack_token_budget = min(pack_token_budget, 8192)
        pair_singlepass_budget = min(pair_singlepass_budget, 12288)
        eval_token_budget = min(eval_token_budget, 16384)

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
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pt_dir.mkdir(parents=True, exist_ok=True)
    if config_path is not None and config_path.is_file():
        shutil.copy2(config_path, arm_dir / "config.resolved.yaml")

    hist_path = arm_dir / "eval_history.json"
    eval_history: list[dict[str, Any]] = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else []
    done_tags = {e["tag"] for e in eval_history}

    start_step = 0
    resume_opt_path = ckpt_dir / "resume_opt.pt"
    if resume_opt_path.is_file():
        st_res = torch.load(resume_opt_path, map_location="cpu", weights_only=False)
        resume_tag = str(st_res["tag"])
        resume_ckpt = ckpt_dir / f"ckpt_{resume_tag}.pt"
        if resume_ckpt.is_file():
            load_c009_ckpt(model, head, None, ADAPTER_NAME, resume_ckpt, strict_head=True)
            optimizer.load_state_dict(st_res["optimizer"])
            start_step = int(st_res["step"])
            print(f"[{arm_name}] Resumed from {resume_tag} (step={start_step}/{total_steps})", flush=True)

    def _lr_mult(step_num: int) -> float:
        if step_num <= warmup_steps:
            return float(step_num) / float(max(1, warmup_steps))
        prog = float(step_num - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    def _run_eval(tag: str, step_num: int, epoch_f: float) -> dict[str, Any]:
        combined_val: list[dict[str, Any]] = []
        per_view_val: dict[str, dict[str, Any]] = {}
        for vn, vr, ve in val_view_enc:
            sc_v = score_split_p235(
                model, head, vr, ve, device, spec=spec,
                desc=f"[{arm_name}] val {tag} {vn}",
                eval_token_budget=eval_token_budget, pack_mode=pack_mode, pad_token_id=pad_token_id,
            )
            per_view_val[vn] = evaluate_val_metrics_p235(sc_v, spec=spec, interior_trim=interior_trim)
            combined_val.extend(sc_v)
        val_m = evaluate_val_metrics_p235(combined_val, spec=spec, interior_trim=interior_trim)
        val_m["per_view"] = per_view_val

        scored_by_file: dict[str, list[dict[str, Any]]] = {}
        for sname, spath, _excl in eval_specs:
            if spath.name not in scored_by_file:
                scored_by_file[spath.name] = score_split_p235(
                    model, head, eval_split_rows[spath.name], eval_enc_by_file[spath.name], device, spec=spec,
                    desc=f"[{arm_name}] {sname} {tag}",
                    eval_token_budget=eval_token_budget, pack_mode=pack_mode, pad_token_id=pad_token_id,
                )

        ood_metrics: dict[str, dict[str, Any]] = {}
        for sname, spath, excl_recast in eval_specs:
            rows_s = eval_split_rows[spath.name]
            sc_s = scored_by_file[spath.name]
            z_by_id = {r["id"]: r["step_logits"] for r in sc_s}
            z0_by_id = {r["id"]: r["z0"] for r in sc_s}
            ev_s = evaluate_predictions_v2(rows_s, z_by_id, z0_by_id=z0_by_id, exclude_recast_ids=excl_recast)
            ev_s = _attach_extra_and_health(ev_s, rows_s, z_by_id, z0_by_id=z0_by_id, exclude_recast_ids=excl_recast)
            ood_metrics[sname] = ev_s
            if not excl_recast:
                _write_jsonl(
                    pt_dir / f"{tag}_{sname}.jsonl",
                    [{"id": r["id"], "gt_orig": r["gt_orig"], "z0": r["z0"], "z": r["step_logits"]} for r in sc_s],
                )

        parts = []
        primary_splits = ["ww_hc", "te_m1"] if sys_key == "m1" else ["ww_ag", "te_cap"]
        for sp in primary_splits:
            rds = ood_metrics[sp]["readouts"]
            t1s = "/".join(f"{100.0 * rds[rk]['top1']:.1f}" for rk in ALL_READOUTS)
            rm = 100.0 * rds["runmin_p1"]["top1"]
            s2 = 100.0 * rds["sse2_z"]["top1"]
            last_r = 100.0 * float(rds["logit_drop"]["health"].get("pred_last_surviving_rate", 0.0))
            parts.append(f"{sp}[{t1s}|rm={rm:.1f},s2={s2:.1f}](last={last_r:.0f}%)")
        print(
            f"[{arm_name}] {tag} (step={step_num}, ep={epoch_f:.1f}) | "
            f"val={val_m['val_auroc']:.4f} pair={val_m['val_pair_acc']:.4f} "
            f"ipref={val_m['val_int_prefix_pair_acc']:.4f} int3={val_m['val_int_trim3_auroc']:.4f} "
            f"rel={val_m['fail_min_relpos_mean']:.3f} iml={val_m['interior_minus_last_z']:+.2f} | "
            + " | ".join(parts),
            flush=True,
        )
        return {"tag": tag, "step": int(step_num), "epoch": round(epoch_f, 3), "val": val_m, "ood": ood_metrics}

    best_sel = {k: (-1e9, None) for k in ("val_auroc", "val_pair_acc", "val_int_prefix_pair_acc", "val_int_trim3_auroc")}
    for e in eval_history:
        if e["tag"] == "ep0.0":
            continue
        for k in best_sel:
            v = float(e["val"].get(k, float("nan")))
            if math.isfinite(v) and v > best_sel[k][0]:
                best_sel[k] = (v, e["tag"])

    def _record_eval(entry: dict[str, Any], save_ckpt: bool) -> None:
        tag = entry["tag"]
        eval_history[:] = [e for e in eval_history if e["tag"] != tag] + [entry]
        _write_json(hist_path, eval_history)
        done_tags.add(tag)
        if save_ckpt:
            ckpt_p = ckpt_dir / f"ckpt_{tag}.pt"
            save_c009_ckpt(model, head, None, ADAPTER_NAME, ckpt_p)
            torch.save({"step": int(entry["step"]), "tag": tag, "optimizer": optimizer.state_dict()}, resume_opt_path)
            if tag != "ep0.0":
                for k in best_sel:
                    v = float(entry["val"].get(k, float("nan")))
                    if math.isfinite(v) and v > best_sel[k][0]:
                        best_sel[k] = (v, tag)
                        shutil.copy2(ckpt_p, ckpt_dir / f"ckpt_best_{k}.pt")

    if "ep0.0" not in done_tags:
        _record_eval(_run_eval("ep0.0", 0, 0.0), save_ckpt=False)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    global_step = 0
    step_logs: list[dict[str, float]] = []
    for ep_idx, batches in enumerate(epoch_batches):
        n_b = len(batches)
        mid_b = max(1, n_b // 2)
        pbar = tqdm(enumerate(batches, start=1), total=n_b, desc=f"[{arm_name}] ep{ep_idx + 1}/{n_epochs}")
        for b_i, b_indices in pbar:
            global_step += 1
            if global_step <= start_step:
                continue
            mult = _lr_mult(global_step)
            optimizer.param_groups[0]["lr"] = lr_lora * mult
            optimizer.param_groups[1]["lr"] = lr_head * mult

            model.train()
            head.train()
            set_active_adapter(model, ADAPTER_NAME, trainable=True)
            b_rows = [train_rows[i] for i in b_indices]
            b_encs = [train_enc[i] for i in b_indices]

            st = run_p235_train_step(
                model, head, b_rows, b_encs, optimizer, lora_params, head_params, device,
                spec=spec, max_grad_norm=max_grad_norm,
                pack_token_budget=pack_token_budget,
                pair_singlepass_budget=pair_singlepass_budget,
                pack_mode=pack_mode, pad_token_id=pad_token_id, adaptive_gc=adaptive_gc,
            )
            step_logs.append(st)
            pbar.set_postfix(
                mil=f"{st['mil_bce']:.3f}",
                drp=f"{st['drop_bce']:.3f}",
                prf=f"{st['prefix_bt']:.3f}",
                pdr=f"{st['prefix_drop_bt']:.3f}",
                gL=f"{st['gn_lora']:.2f}",
                np=int(st["n_pairs"]),
            )

            if b_i == mid_b:
                tag = f"ep{ep_idx + 0.5:.1f}"
                if tag not in done_tags:
                    _record_eval(_run_eval(tag, global_step, ep_idx + 0.5), save_ckpt=True)
            elif b_i == n_b:
                tag = f"ep{ep_idx + 1.0:.1f}"
                if tag not in done_tags:
                    _record_eval(_run_eval(tag, global_step, float(ep_idx + 1)), save_ckpt=True)

    peak_vram_gb = (
        round(float(torch.cuda.max_memory_allocated(device)) / float(1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    elapsed_min = round((time.time() - t_start) / 60.0, 2)
    summary = {
        "arm": arm_name,
        "system_key": sys_key,
        "spec": asdict(spec),
        "smoke": bool(smoke),
        "train_seed": train_seed,
        "n_train": len(train_rows),
        "total_steps": total_steps,
        "hidden_size": hidden_size,
        "elapsed_min": elapsed_min,
        "peak_vram_gb": peak_vram_gb,
        "engine_info": engine_info,
        "best_by_selector": {k: {"tag": t, "score": s} for k, (s, t) in best_sel.items()},
        "eval_history": eval_history,
        "mean_n_gradcache_pairs": round(float(np.mean([s["n_gradcache_pairs"] for s in step_logs])), 3) if step_logs else 0.0,
    }
    _write_json(arm_dir / "arm_results.json", summary)
    (arm_dir / ".done").write_text("ok\n", encoding="utf-8")
    print(
        f"[{arm_name}] DONE in {elapsed_min:.2f}m | peak_vram={peak_vram_gb:.2f}GB | "
        f"best={ {k: t for k, (_s, t) in best_sel.items()} }",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_arm(cfg, args.out_dir, args.arm, smoke=args.smoke, config_path=args.config)


if __name__ == "__main__":
    main()
