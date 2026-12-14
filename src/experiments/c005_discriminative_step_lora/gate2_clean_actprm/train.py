"""C005 Clean Gate-2: Unified pair-batch discriminative step-validity LoRA on clean mixed ActPRM (5k tasks).

Arms (exact same 16-pair = 32-trace batch order per step):
  - clean_actprm_pooled_survival    (lambda_pair=0.0, gamma=0.0, anchor=0.0)
  - clean_actprm_divergence_aligned (lambda_pair=0.5, gamma=1.5, anchor=0.25)
  - clean_actprm_match_anchor_only  (lambda_pair=0.5, gamma=0.0, anchor=0.25)

Observability (flushed continuously per arm under checkpoints/<arm>/):
  - train_steps.jsonl  : globally all-reduced per-step total/component losses, lr, grad_norm,
                         sibling alignment stats, batch outcome acc, and logit collapse profile
  - eval_history.jsonl : periodic multi-split evaluation on actprm_clean_val, actprm_clean_test,
                         prm800k_test, and processbench_test (outcomes, localization, ProcessBench F1,
                         and step-logit diagnostics)

Checkpoints saved strictly label-free (zero step-label or test leakage):
  - ckpt_best_auroc.pt (highest val_outcome_auroc on natural actprm_clean_val binary outcomes)
  - ckpt_end.pt        (1-epoch cosine-annealed endpoint)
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
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.utils.gen_ab_lora import EncodedTrace, format_and_encode_trace, inject_lora, set_active_adapter
from src.utils.outcome_core import binary_auroc
from src.utils.processbench_eval import (
    PROCESSBENCH_SUBSETS,
    calibrate_error_threshold,
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import (
    StepValueHead,
    broadcast_params_cpu,
    cleanup_distributed,
    compute_pair_step_grads,
    compute_sibling_match_weights,
    compute_step_value_readouts,
    eval_failed_split_scores,
    extract_batch_step_hidden,
    init_distributed,
    pack_encoded_batches,
    population_nll_from_log_p_pass,
    save_step_value_ckpt,
    step_logit_diagnostics,
    survival_nll_from_validity_logits,
    sync_gradients_cpu,
)

ARMS = (
    "clean_actprm_pooled_survival",
    "clean_actprm_divergence_aligned",
    "clean_actprm_match_anchor_only",
)
DIAG_EVAL_SPLITS = ("actprm_clean_val", "actprm_clean_test", "prm800k_test", "processbench_test")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _get_hidden_size(model: torch.nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError("Cannot determine hidden_size from model config")


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


def _safe_float(v: float) -> float:
    return float(v) if math.isfinite(float(v)) else float("nan")


def _pos_logit_profile(rows: list[dict], scored: dict[str, dict]) -> dict[str, float]:
    firsts, mids, lasts = [], [], []
    for r in rows:
        z = scored[str(r["id"])]["validity_logits"]
        if len(z) >= 3:
            firsts.append(float(z[0]))
            mids.append(float(np.mean(z[1:-1])))
            lasts.append(float(z[-1]))
    return {
        "first": round(float(np.mean(firsts)), 3) if firsts else float("nan"),
        "mid": round(float(np.mean(mids)), 3) if mids else float("nan"),
        "last": round(float(np.mean(lasts)), 3) if lasts else float("nan"),
    }


def build_clean_mixed_pairs(train_rows: list[dict]) -> list[tuple[dict, dict]]:
    """Group clean mixed K=2 rows into deterministic (pass, fail) sibling pairs."""
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for r in train_rows:
        by_task[str(r["task_id"])].append(r)
    pairs: list[tuple[dict, dict]] = []
    for tid in sorted(by_task):
        grp = by_task[tid]
        pos = [r for r in grp if int(r["outcome_y"]) == 1]
        neg = [r for r in grp if int(r["outcome_y"]) == 0]
        if len(pos) != 1 or len(neg) != 1:
            raise ValueError(f"Expected 1 pass + 1 fail for mixed task {tid}, got pos={len(pos)} neg={len(neg)}")
        pairs.append((pos[0], neg[0]))
    return pairs


def _outcome_metrics_from_scored(
    rows: list[dict],
    scored: dict[str, dict],
    *,
    w_pos: float = 1.0,
    w_neg: float = 1.0,
) -> dict[str, float]:
    ys = np.array([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    surv_err, max_err, bal_nlls, raw_nlls = [], [], [], []
    for r in rows:
        sr = scored[str(r["id"])]
        z = np.asarray(sr["validity_logits"], dtype=np.float64)
        lens = np.asarray(sr["step_tok_lens"], dtype=np.float64)
        ro = compute_step_value_readouts(z, lens)
        es = float(ro["traj_err_surv"])
        surv_err.append(es)
        max_err.append(float(ro["traj_err_max"]))
        y = int(r["outcome_y"])
        # Exact survival NLL from log_p_pass = -es
        if y == 1:
            nll = es
            w = w_pos
        else:
            log_p_pass = -es
            nll = -math.log(max(1e-12, -math.expm1(log_p_pass))) if log_p_pass > -1e-6 else -math.log1p(-math.exp(log_p_pass))
            w = w_neg
        raw_nlls.append(nll)
        bal_nlls.append(nll * w)

    surv_arr = np.asarray(surv_err, dtype=np.float64)
    max_arr = np.asarray(max_err, dtype=np.float64)
    lp1_arr = -surv_arr
    has_both = bool(ys.sum() > 0 and ys.sum() < len(ys))
    auroc_surv = float(binary_auroc(ys, lp1_arr)) if has_both else float("nan")
    auroc_max = float(binary_auroc(ys, -max_arr)) if has_both else float("nan")
    # Prediction at P(Y=1) >= 0.5 <=> -log P(Y=1) <= log(2)
    pred_pass_05 = (surv_arr <= math.log(2.0)).astype(np.int64)
    acc_05 = float(np.mean(pred_pass_05 == ys)) if len(ys) else float("nan")
    pop_nll = float(
        population_nll_from_log_p_pass(
            torch.tensor(lp1_arr, dtype=torch.float32),
            torch.tensor(ys, dtype=torch.float32),
            w_pos=w_pos,
            w_neg=w_neg,
        )
        .mean()
        .item()
    )
    out = {
        "outcome_auroc": auroc_surv,
        "outcome_auroc_max": auroc_max,
        "bal_nll": float(np.mean(bal_nlls)),
        "raw_nll": float(np.mean(raw_nlls)),
        "pop_nll": pop_nll,
        "outcome_acc_05": acc_05,
        "p_pass_pos_mean": float(np.mean(np.exp(lp1_arr[ys == 1]))) if np.any(ys == 1) else float("nan"),
        "p_pass_neg_mean": float(np.mean(np.exp(lp1_arr[ys == 0]))) if np.any(ys == 0) else float("nan"),
    }
    if has_both:
        is_err = 1 - ys
        thr_y = float(calibrate_youden_threshold(surv_arr, is_err))
        thr_r = float(calibrate_error_threshold(surv_arr, is_err))
        pred_err_y = (surv_arr >= thr_y).astype(np.int64)
        tpr = float(np.mean(pred_err_y[is_err == 1] == 1))
        tnr = float(np.mean(pred_err_y[is_err == 0] == 0))
        out["thr_youden"] = thr_y
        out["thr_rawf1"] = thr_r
        out["bal_acc_youden"] = 0.5 * (tpr + tnr)
    else:
        out["thr_youden"] = float("nan")
        out["thr_rawf1"] = float("nan")
        out["bal_acc_youden"] = float("nan")
    return out


def summarize_eval_diagnostics(
    eval_datasets: dict[str, list[dict]],
    scored_by_split: dict[str, dict[str, dict]],
    *,
    w_pos: float,
    w_neg: float,
) -> dict:
    """Compute full observability metrics across clean val, clean test, PRM800K test, and ProcessBench.

    Note: val/test step-level metrics and ProcessBench scores are logged strictly for debugging and
    learning-curve analysis; checkpoint selection uses ONLY actprm_clean_val outcome AUROC.
    """
    out: dict = {}

    # 1. Clean ActPRM val (calibration + label-free checkpoint selection + step diagnostics)
    val_rows = eval_datasets["actprm_clean_val"]
    val_sc = scored_by_split["actprm_clean_val"]
    val_oc = _outcome_metrics_from_scored(val_rows, val_sc, w_pos=w_pos, w_neg=w_neg)
    val_loc = eval_failed_split_scores(val_rows, val_sc)
    val_all = val_loc["first_error_post"]["overall"]["all"]
    val_ear = val_loc["first_error_post"]["overall"]["early"]
    out["actprm_clean_val"] = {
        **val_oc,
        "n_total": len(val_rows),
        "n_failed_labeled": int(val_loc["n_failed_labeled"]),
        "step1": _safe_float(val_all["step1"]),
        "step1_early": _safe_float(val_ear["step1"]),
        "step1_pm1": _safe_float(val_all["step1_pm1"]),
        "mrr": _safe_float(val_all["mrr"]),
        "auroc_1st": _safe_float(val_all["auroc_1st"]),
        "offset": _safe_float(val_all["offset"]),
        "neg_logit_step1": _safe_float(val_loc["neg_logit"]["overall"]["all"]["step1"]),
        "logit_profile": _pos_logit_profile(val_rows, val_sc),
        "diagnostics": val_loc["diagnostics"],
    }
    # Flat top-level keys kept for backwards compatibility with train_metrics.json / script.sh
    out["val_outcome_auroc"] = float(val_oc["outcome_auroc"])
    out["val_bal_nll"] = float(val_oc["bal_nll"])
    out["val_raw_nll"] = float(val_oc["raw_nll"])
    out["val_pop_nll"] = float(val_oc["pop_nll"])

    # 2. Failed-localization splits: actprm_clean_test & prm800k_test
    for sname in ("actprm_clean_test", "prm800k_test"):
        rows = eval_datasets[sname]
        sc = scored_by_split[sname]
        oc = _outcome_metrics_from_scored(rows, sc, w_pos=1.0, w_neg=1.0)
        loc = eval_failed_split_scores(rows, sc)
        m_all = loc["first_error_post"]["overall"]["all"]
        m_ear = loc["first_error_post"]["overall"]["early"]
        out[sname] = {
            "n_total": len(rows),
            "n_failed_labeled": int(loc["n_failed_labeled"]),
            "outcome_auroc": _safe_float(oc["outcome_auroc"]),
            "outcome_acc_05": _safe_float(oc["outcome_acc_05"]),
            "p_pass_pos_mean": _safe_float(oc["p_pass_pos_mean"]),
            "p_pass_neg_mean": _safe_float(oc["p_pass_neg_mean"]),
            "step1": _safe_float(m_all["step1"]),
            "step1_early": _safe_float(m_ear["step1"]),
            "step1_pm1": _safe_float(m_all["step1_pm1"]),
            "mrr": _safe_float(m_all["mrr"]),
            "auroc_1st": _safe_float(m_all["auroc_1st"]),
            "offset": _safe_float(m_all["offset"]),
            "neg_logit_step1": _safe_float(loc["neg_logit"]["overall"]["all"]["step1"]),
            "logit_profile": _pos_logit_profile(rows, sc),
            "diagnostics": loc["diagnostics"],
        }

    # 3. ProcessBench OOD (localization + official Macro F1 calibrated on actprm_clean_val)
    pb_rows = eval_datasets["processbench_test"]
    pb_sc = scored_by_split["processbench_test"]
    pb_post, pb_negz, pb_surv_err = [], [], []
    for r in pb_rows:
        sr = pb_sc[str(r["id"])]
        ro = compute_step_value_readouts(np.asarray(sr["validity_logits"]), np.asarray(sr["step_tok_lens"]))
        pb_post.append(np.asarray(ro["first_error_post"], dtype=np.float64))
        pb_negz.append(np.asarray(ro["neg_logit"], dtype=np.float64))
        pb_surv_err.append(float(ro["traj_err_surv"]))

    pb_loc_post = eval_processbench_localization(pb_rows, pb_post)
    pb_loc_negz = eval_processbench_localization(pb_rows, pb_negz)
    thr_y = float(val_oc["thr_youden"])
    thr_r = float(val_oc["thr_rawf1"])
    pb_f1_y = eval_processbench_f1(pb_rows, pb_post, threshold=thr_y, traj_scores=pb_surv_err, mode="argmax_if_above")
    pb_f1_r = eval_processbench_f1(pb_rows, pb_post, threshold=thr_r, traj_scores=pb_surv_err, mode="argmax_if_above")
    out["processbench_test"] = {
        "n_total": len(pb_rows),
        "loc_step1": _safe_float(pb_loc_post["overall"]["step1"]),
        "loc_mrr": _safe_float(pb_loc_post["overall"]["mrr"]),
        "neg_logit_step1": _safe_float(pb_loc_negz["overall"]["step1"]),
        "f1_youden": _safe_float(pb_f1_y["macro_f1"]["f1"]),
        "f1_youden_acc_err": _safe_float(pb_f1_y["overall_micro"]["acc_err"]),
        "f1_youden_acc_cor": _safe_float(pb_f1_y["overall_micro"]["acc_cor"]),
        "f1_youden_subsets": {
            sub: _safe_float(pb_f1_y[sub]["f1"]) for sub in PROCESSBENCH_SUBSETS if sub in pb_f1_y
        },
        "f1_rawf1": _safe_float(pb_f1_r["macro_f1"]["f1"]),
        "logit_profile": _pos_logit_profile(pb_rows, pb_sc),
        "diagnostics": step_logit_diagnostics(pb_rows, pb_sc, is_pb=True),
    }
    return out


@torch.no_grad()
def evaluate_diagnostics_distributed(
    model: torch.nn.Module,
    head: StepValueHead,
    eval_datasets: dict[str, list[dict]],
    eval_enc_by_id: dict[str, EncodedTrace],
    w_pos: float,
    w_neg: float,
    device: torch.device,
    rank: int,
    world_size: int,
    *,
    pad_token_id: int = 0,
    max_eval_tokens: int = 8192,
    max_eval_bs: int = 16,
) -> dict:
    model.eval()
    head.eval()
    t_ev = time.time()

    # Deduplicate and sort by token length before round-robin sharding so all ranks get balanced load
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
            z = head(s_hid).detach().cpu().numpy().tolist()
            local_scored.append(
                {
                    "id": rid,
                    "validity_logits": [float(v) for v in z],
                    "step_valid": list(s_valid),
                    "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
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
        ev = summarize_eval_diagnostics(eval_datasets, scored_by_split, w_pos=w_pos, w_neg=w_neg)
        ev["eval_sec"] = round(time.time() - t_ev, 2)
        summary_holder[0] = ev

    if world_size > 1 and dist.is_initialized():
        # Broadcast only the scalar selection keys to non-zero ranks to avoid sending full dicts
        scalars = (
            [float(summary_holder[0]["val_outcome_auroc"]), float(summary_holder[0]["val_bal_nll"])]
            if rank == 0
            else [0.0, 0.0]
        )
        dist.broadcast_object_list(scalars, src=0)
        if rank != 0:
            return {"val_outcome_auroc": scalars[0], "val_bal_nll": scalars[1]}
    assert summary_holder[0] is not None
    return summary_holder[0]


def _reduce_step_stats(local_vec: list[float], world_size: int) -> list[float]:
    t = torch.tensor(local_vec, dtype=torch.float64)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def _format_eval_log(arm: str, opt_step: int, total_steps: int, elapsed_min: float, ev: dict, tag: str) -> str:
    v = ev["actprm_clean_val"]
    ac = ev["actprm_clean_test"]
    pr = ev["prm800k_test"]
    pb = ev["processbench_test"]
    vlp, aclp, prlp = v["logit_profile"], ac["logit_profile"], pr["logit_profile"]
    return (
        f"[{arm}] EVAL step {opt_step}/{total_steps} ({elapsed_min:.1f}m, eval={ev['eval_sec']:.0f}s){tag}\n"
        f"  val_clean : auroc={v['outcome_auroc']:.4f} bal_nll={v['bal_nll']:.4f} acc05={v['outcome_acc_05']:.3f} "
        f"bal_acc={v['bal_acc_youden']:.3f} | step1={v['step1']:.3f} (early={v['step1_early']:.3f} off={v['offset']:+.2f} "
        f"negz={v['neg_logit_step1']:.3f}) | z(f/m/l)={vlp['first']:+.2f}/{vlp['mid']:+.2f}/{vlp['last']:+.2f}\n"
        f"  test_clean: auroc={ac['outcome_auroc']:.4f} acc05={ac['outcome_acc_05']:.3f} | "
        f"step1={ac['step1']:.3f} (early={ac['step1_early']:.3f} pm1={ac['step1_pm1']:.3f} off={ac['offset']:+.2f}) | "
        f"z(f/m/l)={aclp['first']:+.2f}/{aclp['mid']:+.2f}/{aclp['last']:+.2f}\n"
        f"  ood       : prm_step1={pr['step1']:.3f} (early={pr['step1_early']:.3f} off={pr['offset']:+.2f} "
        f"auroc={pr['outcome_auroc']:.3f} z={prlp['first']:+.2f}/{prlp['mid']:+.2f}/{prlp['last']:+.2f}) | "
        f"pb_loc={pb['loc_step1']:.3f} pb_f1={pb['f1_youden']:.3f}/{pb['f1_rawf1']:.3f} "
        f"(err={pb['f1_youden_acc_err']:.3f} cor={pb['f1_youden_acc_cor']:.3f})"
    )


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

        clean_rows = _load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
        train_rows = [r for r in clean_rows if r["split"] == "train_mc"]
        train_pairs = build_clean_mixed_pairs(train_rows)

        all_eval = load_clean_gate2_eval_datasets(
            cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"])
        )
        eval_datasets = {k: all_eval[k] for k in DIAG_EVAL_SPLITS}
        if args.smoke:
            train_pairs = train_pairs[: int(params["smoke_train_pairs"])]

        # Exact 50/50 pass/fail on mixed train tasks -> w_pos = w_neg = 1.0
        w_pos, w_neg = 1.0, 1.0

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
        head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"])).to(device)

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

        use_sib = args.arm != "clean_actprm_pooled_survival"
        lambda_pair = float(params["lambda_pair"]) if use_sib else 0.0
        kappa = float(params["softmin_kappa"])
        beta = float(params["pair_beta"])
        tau_lo = float(params["div_tau_lo"])
        tau_hi = float(params["div_tau_hi"])
        div_window = int(params["div_window"])
        gamma_div = float(params["div_gamma"]) if args.arm == "clean_actprm_divergence_aligned" else 0.0
        anchor_w = float(params["div_match_anchor_weight"]) if use_sib else 0.0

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
            model,
            head,
            eval_datasets,
            eval_enc_by_id,
            w_pos,
            w_neg,
            device,
            rank,
            world_size,
            pad_token_id=pad_token_id,
            max_eval_tokens=max_eval_tokens,
            max_eval_bs=max_eval_bs,
        )
        best_auroc = float(ev0["val_outcome_auroc"])
        best_auroc_step = 0
        best_nll = float(ev0["val_bal_nll"])
        best_nll_step = 0
        history: list[dict] = []
        if is_main:
            rec0 = {"opt_step": 0, "epoch_frac": 0.0, "elapsed_min": 0.0, **ev0}
            history.append(rec0)
            with eval_log_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(rec0) + "\n")
            print(
                f"[{args.arm}] pairs={len(pair_items)} ({len(pair_items)*2} traces) "
                f"eval_splits={{val:{len(eval_datasets['actprm_clean_val'])}, "
                f"test_clean:{len(eval_datasets['actprm_clean_test'])}, "
                f"prm:{len(eval_datasets['prm800k_test'])}, pb:{len(eval_datasets['processbench_test'])}}} | "
                f"steps={total_opt_steps} batch_pairs={batch_pairs} eval_every={eval_every} | "
                f"lambda={lambda_pair} gamma={gamma_div} anchor={anchor_w}",
                flush=True,
            )
            print(_format_eval_log(args.arm, 0, total_opt_steps, 0.0, ev0, " *INIT*"), flush=True)
            save_step_value_ckpt(
                model,
                head,
                "step",
                ckpt_dir / "ckpt_best_auroc.pt",
                metadata={"opt_step": 0, "val_outcome_auroc": best_auroc, "val_bal_nll": best_nll},
            )

        rng = random.Random(seed)
        pr_order: list[int] = []
        pr_ptr = 0

        def _next_pairs() -> list[tuple[EncodedTrace, EncodedTrace]]:
            nonlocal pr_order, pr_ptr
            out = []
            while len(out) < batch_pairs:
                if pr_ptr >= len(pr_order):
                    pr_order = list(range(len(pair_items)))
                    rng.shuffle(pr_order)
                    pr_ptr = 0
                take = min(batch_pairs - len(out), len(pr_order) - pr_ptr)
                out.extend(pair_items[i] for i in pr_order[pr_ptr : pr_ptr + take])
                pr_ptr += take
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

            pr_batch = _next_pairs()
            local_pr = [item for idx, item in enumerate(pr_batch) if (idx % world_size) == rank]
            # Unified pair-batch scaling: 2 * len(pr_batch) traces for survival, len(pr_batch) pairs for sibling
            tr_scale = float(world_size) / float(2 * len(pr_batch))
            pair_scale = float(world_size) * lambda_pair / float(len(pr_batch))

            # Local accumulators for exact global batch reduction across all ranks
            n_pairs_loc = 0.0
            surv_pos_sum = 0.0
            surv_neg_sum = 0.0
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

            # Phase 1 (sibling arms only): batched no-grad pass over all local pair traces
            n_pairs_loc = float(len(local_pr))
            g_sib_by_trace: list[torch.Tensor | None] = [None] * (2 * len(local_pr))
            if use_sib and local_pr:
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
                    with torch.no_grad():
                        z_pos_det = head(s_pos)
                        z_neg_det = head(s_neg)
                        vp_t = torch.tensor(vp, dtype=torch.bool, device=device)
                        vn_t = torch.tensor(vn, dtype=torch.bool, device=device)
                        mw, raw_sims = compute_sibling_match_weights(
                            p_pos, s_pos, p_neg, s_neg,
                            tau_lo=tau_lo, tau_hi=tau_hi, window=div_window,
                            valid_pos=vp_t, valid_neg=vn_t,
                        )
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
                    g_pos_sib, g_neg_sib, st = compute_pair_step_grads(
                        z_pos_det, z_neg_det,
                        kappa=kappa, beta=beta, valid_pos=vp_t, valid_neg=vn_t,
                        match_weights_neg=mw, gamma_div=gamma_div, match_anchor_weight=anchor_w,
                        loss_scale=pair_scale,
                    )
                    g_sib_by_trace[2 * p_idx] = g_pos_sib
                    g_sib_by_trace[2 * p_idx + 1] = g_neg_sib
                    pair_loss_sum += float(st["pair_loss"])
                    pair_margin_sum += float(st["margin"])
                    pair_acc_sum += float(st["pair_acc"])
                    anchor_loss_sum += float(st["anchor_loss"])

            # Phase 2: length-sorted padded micro-batched grad forward+backward (exact same gradient)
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
                        w_t = float(w_pos if y_val > 0.5 else w_neg)
                        t_loss = nll_t * w_t * tr_scale
                        g_sib = g_sib_by_trace[i_tr]
                        if g_sib is not None:
                            t_loss = t_loss + (z_t * g_sib).sum()
                        batch_loss = batch_loss + t_loss

                        z_det = z_t.detach().float()
                        z_v = z_det[vmask] if vmask.any() else z_det
                        pp_val = float(torch.exp(lp_t.detach().float()).item())
                        tr_acc_total += 1.0
                        if y_val > 0.5:
                            surv_pos_sum += float((nll_t * w_t).detach().item())
                            z_pos_sum += float(z_v.sum().item())
                            z_pos_cnt += float(z_v.numel())
                            z_pos_min_sum += float(z_v.min().item())
                            p_pass_pos_sum += pp_val
                            tr_acc_correct += float(pp_val >= 0.5)
                        else:
                            surv_neg_sum += float((nll_t * w_t).detach().item())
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
                    n_pairs_loc,
                    surv_pos_sum,
                    surv_neg_sum,
                    pair_loss_sum,
                    pair_margin_sum,
                    pair_acc_sum,
                    anchor_loss_sum,
                    match_w_sum,
                    match_steps_cnt,
                    match_nonzero_pairs,
                    raw_sim_sum,
                    raw_sim_cnt,
                    z_pos_sum,
                    z_pos_cnt,
                    z_pos_min_sum,
                    z_neg_sum,
                    z_neg_cnt,
                    z_neg_min_sum,
                    z_neg_first_sum,
                    z_neg_mid_sum,
                    z_neg_last_sum,
                    z_neg_prof_cnt,
                    p_pass_pos_sum,
                    p_pass_neg_sum,
                    tr_acc_correct,
                    tr_acc_total,
                ],
                world_size,
            )

            if is_main:
                n_p = max(1.0, g[0])
                surv_pos_l = g[1] / n_p
                surv_neg_l = g[2] / n_p
                surv_l = 0.5 * (surv_pos_l + surv_neg_l)
                pair_l = g[3] / n_p
                pair_margin = g[4] / n_p
                pair_acc = g[5] / n_p
                anc_l = g[6] / n_p
                total_l = surv_l + lambda_pair * (pair_l + anchor_w * anc_l)
                match_frac = (g[7] / g[8]) if g[8] > 0 else 0.0
                mean_match_sum = (g[7] / n_p) if use_sib else 0.0
                match_nz_frac = (g[9] / n_p) if use_sib else 0.0
                mean_raw_sim = (g[10] / g[11]) if g[11] > 0 else 0.0
                zp_mean = g[12] / max(1.0, g[13])
                zp_min = g[14] / n_p
                zn_mean = g[15] / max(1.0, g[16])
                zn_min = g[17] / n_p
                zn_f = (g[18] / g[21]) if g[21] > 0 else float("nan")
                zn_m = (g[19] / g[21]) if g[21] > 0 else float("nan")
                zn_l = (g[20] / g[21]) if g[21] > 0 else float("nan")
                pp_pos_m = g[22] / n_p
                pp_neg_m = g[23] / n_p
                tr_acc = g[24] / max(1.0, g[25])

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
                    "z_pos_mean": round(zp_mean, 4),
                    "z_pos_min_mean": round(zp_min, 4),
                    "z_neg_mean": round(zn_mean, 4),
                    "z_neg_min_mean": round(zn_min, 4),
                    "z_neg_first": round(zn_f, 3) if math.isfinite(zn_f) else float("nan"),
                    "z_neg_mid": round(zn_m, 3) if math.isfinite(zn_m) else float("nan"),
                    "z_neg_last": round(zn_l, 3) if math.isfinite(zn_l) else float("nan"),
                    "p_pass_pos_mean": round(pp_pos_m, 4),
                    "p_pass_neg_mean": round(pp_neg_m, 4),
                    "train_outcome_acc": round(tr_acc, 4),
                }
                with steps_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(step_rec) + "\n")

                pbar.set_postfix(
                    tot=f"{total_l:.3f}",
                    surv=f"{surv_l:.3f}",
                    pair=f"{pair_l:.3f}",
                    anc=f"{anc_l:.3f}",
                    acc=f"{tr_acc:.2f}",
                    gn=f"{grad_norm:.2f}",
                )
                if opt_step == 1 or (opt_step % log_every == 0) or opt_step == total_opt_steps:
                    print(
                        f"[{args.arm}] step {opt_step:3d}/{total_opt_steps} ({step_rec['elapsed_min']:5.1f}m) | "
                        f"tot={total_l:.3f} surv={surv_l:.3f} (+{surv_pos_l:.2f}/-{surv_neg_l:.2f}) "
                        f"pair={pair_l:.3f} anc={anc_l:.3f} | p_acc={pair_acc:.2f} m_frac={match_frac:.2f} "
                        f"tr_acc={tr_acc:.3f} | z_neg(f/m/l)={zn_f:+.2f}/{zn_m:+.2f}/{zn_l:+.2f} | "
                        f"gn={grad_norm:.2f} lr={cur_lr_lora:.1e}",
                        flush=True,
                    )

            if (opt_step % eval_every == 0) or (opt_step == total_opt_steps):
                ev = evaluate_diagnostics_distributed(
                    model,
                    head,
                    eval_datasets,
                    eval_enc_by_id,
                    w_pos,
                    w_neg,
                    device,
                    rank,
                    world_size,
                    pad_token_id=pad_token_id,
                    max_eval_tokens=max_eval_tokens,
                    max_eval_bs=max_eval_bs,
                )
                elapsed_min = (time.time() - t0) / 60.0
                val_auc = float(ev["val_outcome_auroc"])
                val_nll = float(ev["val_bal_nll"])
                improved_auroc = val_auc > best_auroc
                if improved_auroc:
                    best_auroc = val_auc
                    best_auroc_step = opt_step
                    if is_main:
                        save_step_value_ckpt(
                            model,
                            head,
                            "step",
                            ckpt_dir / "ckpt_best_auroc.pt",
                            metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bal_nll": val_nll},
                        )
                if val_nll < best_nll:
                    best_nll = val_nll
                    best_nll_step = opt_step
                if opt_step == total_opt_steps and is_main:
                    save_step_value_ckpt(
                        model,
                        head,
                        "step",
                        ckpt_dir / "ckpt_end.pt",
                        metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bal_nll": val_nll},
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
                "smoke": args.smoke,
                "seed": seed,
                "n_train_pairs": len(pair_items),
                "n_train_traces": len(pair_items) * 2,
                "n_val_traces": len(eval_datasets["actprm_clean_val"]),
                "w_pos": w_pos,
                "w_neg": w_neg,
                "total_opt_steps": total_opt_steps,
                "best_auroc_step": best_auroc_step,
                "best_val_auroc": best_auroc,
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
