"""Shared clean-ActPRM data loading, optimized MIL LoRA trainer, and evaluator for C007.

Inputs
    arm_spec     ArmSpec dataclass naming arm, curation ('mixed'|'disjoint'), objective, kappa, trim_m, topk
    cfg          resolved config dict (setup.dataset, setup.model, params)
    out_dir      experiment output directory under assets/experiments/<campaign>/<name>/

Outputs
    build_block_ab_splits       deterministic Block A (mixed) and Block A-pass + Block B-fail (disjoint) pairs
    load_clean_eval_datasets    all 5 locked evaluation splits (actprm_clean_val/test, actprm_test, prm800k, pb)
    run_mil_arm                 train + full mid-epoch evals + in-process 5-split scoring (zero backbone reload)
    evaluate_arms_suite         unified evaluation JSON + Markdown summary with FP and length/terminal slices
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import (
    EncodedTrace,
    format_and_encode_trace,
    get_adapter_state_dict,
    inject_lora,
    load_lora_adapter,
    set_active_adapter,
)
from src.utils.mil_objectives import (
    compute_mil_readouts,
    eval_bag_logit,
    mil_objective_loss,
    passing_trace_fp_diagnostics,
    slice_localization_diagnostics,
    softmin_lse_pool,
)
from src.utils.outcome_core import binary_auroc, eval_scores_all_and_early
from src.utils.processbench_eval import (
    calibrate_error_threshold,
    calibrate_youden_threshold,
    eval_processbench_f1,
    eval_processbench_localization,
)
from src.utils.step_value_lora import (
    StepValueHead,
    broadcast_params_cpu,
    cleanup_distributed,
    extract_batch_step_hidden,
    init_distributed,
    load_c005_eval_datasets,
    pack_encoded_batches,
    step_logit_diagnostics,
    sync_gradients_cpu,
)

DIAG_EVAL_SPLITS = ("actprm_clean_val", "actprm_clean_test", "prm800k_test", "processbench_test")
ALL_EVAL_SPLITS = ("actprm_clean_val", "actprm_clean_test", "actprm_test", "prm800k_test", "processbench_test")


@dataclass(frozen=True)
class ArmSpec:
    name: str
    curation: str  # "mixed" | "disjoint"
    objective: str  # "softmin" | "trimmed_y1_softmin" | "asym_topk_botk"
    kappa: float = 1.0
    trim_m: int = 0
    topk: int = 3
    label: str = ""


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _safe_float(v: float) -> float:
    return float(v) if math.isfinite(float(v)) else float("nan")


def _get_hidden_size(model: nn.Module) -> int:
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


def _reduce_step_stats(local_vec: list[float], world_size: int) -> list[float]:
    t = torch.tensor(local_vec, dtype=torch.float64)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def save_mil_ckpt(
    model: nn.Module,
    head: nn.Module,
    adapter_name: str,
    arm_name: str,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": str(arm_name),
        "adapter_name": adapter_name,
        "state_dict": get_adapter_state_dict(model, adapter_name),
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_mil_ckpt(
    model: nn.Module,
    head: nn.Module,
    adapter_name: str,
    path: Path,
) -> dict[str, Any]:
    meta = load_lora_adapter(model, adapter_name, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    head.load_state_dict(ckpt["head_state_dict"])
    return meta


def build_block_ab_splits(rows_5k: list[dict], rows_10k: list[dict]) -> dict[str, list]:
    """Partition 10k clean mixed train_mc into Block A (5k tasks) and disjoint Block B (5k tasks)."""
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

    return {
        "block_a_pairs": block_a_pairs,
        "block_b_pairs": block_b_pairs,
        "a1_disjoint_pairs": list(zip(a_pos, b_neg)),
    }


def load_clean_eval_datasets(cfg: dict, *, smoke: bool, smoke_eval_n: int) -> dict[str, list[dict]]:
    """Load all 5 locked evaluation splits matching C005 exactly."""
    datasets = load_c005_eval_datasets(cfg, smoke=smoke, smoke_eval_n=smoke_eval_n, include_actprm_val=False)
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    clean_rows = _load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
    clean_val = sorted([r for r in clean_rows if r["split"] == "val"], key=lambda r: str(r["id"]))
    clean_test = sorted([r for r in clean_rows if r["split"] == "test"], key=lambda r: str(r["id"]))
    if smoke:
        pos_v = [r for r in clean_val if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
        neg_v = [r for r in clean_val if int(r["outcome_y"]) == 0][: smoke_eval_n // 2]
        clean_val = pos_v + neg_v
        pos_t = [r for r in clean_test if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
        neg_t = [r for r in clean_test if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0][
            : smoke_eval_n // 2
        ]
        clean_test = pos_t + neg_t
    datasets["actprm_clean_val"] = clean_val
    datasets["actprm_clean_test"] = clean_test
    return datasets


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


def _outcome_metrics_from_bag_logits(rows: list[dict], scored: dict[str, dict]) -> dict[str, float]:
    ys = np.array([int(r["outcome_y"]) for r in rows], dtype=np.int64)
    logits = np.array([float(scored[str(r["id"])]["bag_logit"]) for r in rows], dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    bce = float(
        F.binary_cross_entropy_with_logits(
            torch.tensor(logits, dtype=torch.float32),
            torch.tensor(ys, dtype=torch.float32),
        ).item()
    )
    has_both = bool(ys.sum() > 0 and ys.sum() < len(ys))
    auroc = float(binary_auroc(ys, logits)) if has_both else float("nan")
    acc05 = float(np.mean((logits >= 0.0).astype(np.int64) == ys)) if len(ys) else float("nan")

    # Also compute mean(z) and softmin(z, kappa=1) AUROCs for transparent comparison on asymmetric arms
    mean_z = np.array(
        [float(np.mean(scored[str(r["id"])]["validity_logits"])) for r in rows], dtype=np.float64
    )
    softmin1_z = np.array(
        [
            float(
                softmin_lse_pool(
                    torch.tensor(scored[str(r["id"])]["validity_logits"], dtype=torch.float32), kappa=1.0
                ).item()
            )
            for r in rows
        ],
        dtype=np.float64,
    )
    auroc_mean = float(binary_auroc(ys, mean_z)) if has_both else float("nan")
    auroc_softmin1 = float(binary_auroc(ys, softmin1_z)) if has_both else float("nan")

    out = {
        "outcome_auroc": auroc,
        "outcome_auroc_mean_z": auroc_mean,
        "outcome_auroc_softmin1": auroc_softmin1,
        "bce": bce,
        "outcome_acc_05": acc05,
        "p_pass_pos_mean": float(np.mean(probs[ys == 1])) if np.any(ys == 1) else float("nan"),
        "p_pass_neg_mean": float(np.mean(probs[ys == 0])) if np.any(ys == 0) else float("nan"),
    }
    if has_both:
        is_err = 1 - ys
        err_score = -logits
        thr_y = float(calibrate_youden_threshold(err_score, is_err))
        thr_r = float(calibrate_error_threshold(err_score, is_err))
        pred_err = (err_score >= thr_y).astype(np.int64)
        tpr = float(np.mean(pred_err[is_err == 1] == 1))
        tnr = float(np.mean(pred_err[is_err == 0] == 0))
        out["thr_youden"] = thr_y
        out["thr_rawf1"] = thr_r
        out["bal_acc_youden"] = 0.5 * (tpr + tnr)
    else:
        out["thr_youden"] = float("nan")
        out["thr_rawf1"] = float("nan")
        out["bal_acc_youden"] = float("nan")
    return out


def _eval_readouts_on_failed(rows: list[dict], scored: dict[str, dict]) -> dict[str, dict]:
    fail_rows = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]
    if not fail_rows:
        return {}
    fe = np.array([int(r["first_error_step"]) for r in fail_rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in fail_rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    sample_keys = list(compute_mil_readouts(scored[str(fail_rows[0]["id"])]).keys())
    by_ro: dict[str, list[np.ndarray]] = {k: [] for k in sample_keys}
    for r in fail_rows:
        ro = compute_mil_readouts(scored[str(r["id"])])
        for k in sample_keys:
            by_ro[k].append(ro[k])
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


def summarize_eval_diagnostics(
    eval_datasets: dict[str, list[dict]],
    scored_by_split: dict[str, dict[str, dict]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    val_rows = eval_datasets["actprm_clean_val"]
    val_sc = scored_by_split["actprm_clean_val"]
    val_oc = _outcome_metrics_from_bag_logits(val_rows, val_sc)
    val_ro = _eval_readouts_on_failed(val_rows, val_sc)
    out["actprm_clean_val"] = {
        **val_oc,
        "n_total": len(val_rows),
        "readouts": val_ro,
        "logit_profile": _pos_logit_profile(val_rows, val_sc),
        "diagnostics": step_logit_diagnostics(val_rows, val_sc, is_pb=False),
        "fp_diagnostics": passing_trace_fp_diagnostics(val_rows, val_sc),
    }
    out["val_outcome_auroc"] = float(val_oc["outcome_auroc"])
    out["val_bce"] = float(val_oc["bce"])

    for sname in ("actprm_clean_test", "actprm_test", "prm800k_test"):
        if sname not in eval_datasets or sname not in scored_by_split:
            continue
        rows = eval_datasets[sname]
        sc = scored_by_split[sname]
        oc = _outcome_metrics_from_bag_logits(rows, sc)
        ro = _eval_readouts_on_failed(rows, sc)
        out[sname] = {
            "n_total": len(rows),
            "outcome_auroc": _safe_float(oc["outcome_auroc"]),
            "outcome_auroc_mean_z": _safe_float(oc["outcome_auroc_mean_z"]),
            "outcome_auroc_softmin1": _safe_float(oc["outcome_auroc_softmin1"]),
            "bce": _safe_float(oc["bce"]),
            "outcome_acc_05": _safe_float(oc["outcome_acc_05"]),
            "readouts": ro,
            "logit_profile": _pos_logit_profile(rows, sc),
            "diagnostics": step_logit_diagnostics(rows, sc, is_pb=False),
            "fp_diagnostics": passing_trace_fp_diagnostics(rows, sc),
            "slices_prob_drop": slice_localization_diagnostics(rows, sc, readout="prob_drop"),
        }

    if "processbench_test" in eval_datasets and "processbench_test" in scored_by_split:
        pb_rows = eval_datasets["processbench_test"]
        pb_sc = scored_by_split["processbench_test"]
        sample_keys = list(compute_mil_readouts(pb_sc[str(pb_rows[0]["id"])]).keys())
        pb_by_ro: dict[str, list[np.ndarray]] = {k: [] for k in sample_keys}
        pb_err_traj: list[float] = []
        for r in pb_rows:
            rec = pb_sc[str(r["id"])]
            ro = compute_mil_readouts(rec)
            for k in sample_keys:
                pb_by_ro[k].append(ro[k])
            pb_err_traj.append(-float(rec["bag_logit"]))

        pb_loc_full = {k: eval_processbench_localization(pb_rows, sc_list)["overall"] for k, sc_list in pb_by_ro.items()}
        pb_loc = {k: _safe_float(v["step1"]) for k, v in pb_loc_full.items()}
        pb_auroc = {k: _safe_float(v["auroc_1st"]) for k, v in pb_loc_full.items()}
        pb_f1_y = eval_processbench_f1(
            pb_rows,
            pb_by_ro["prob_drop"],
            threshold=float(val_oc["thr_youden"]),
            traj_scores=pb_err_traj,
            mode="argmax_if_above",
        )
        pb_f1_neg = eval_processbench_f1(
            pb_rows,
            pb_by_ro["neg_logit"],
            threshold=float(val_oc["thr_youden"]),
            traj_scores=pb_err_traj,
            mode="argmax_if_above",
        )
        out["processbench_test"] = {
            "n_total": len(pb_rows),
            "loc_step1_by_readout": pb_loc,
            "loc_auroc_by_readout": pb_auroc,
            "f1_youden": _safe_float(pb_f1_y["macro_f1"]["f1"]),
            "f1_youden_neg_logit": _safe_float(pb_f1_neg["macro_f1"]["f1"]),
            "logit_profile": _pos_logit_profile(pb_rows, pb_sc),
            "fp_diagnostics": passing_trace_fp_diagnostics(pb_rows, pb_sc),
            "slices_prob_drop": slice_localization_diagnostics(pb_rows, pb_sc, readout="prob_drop"),
        }
    return out


def _prepare_eval_packs(
    eval_datasets: dict[str, list[dict]],
    eval_enc_by_id: dict[str, EncodedTrace],
    split_names: Sequence[str],
    rank: int,
    world_size: int,
    *,
    max_eval_tokens: int,
    max_eval_bs: int,
) -> dict[str, tuple[list[dict], list[EncodedTrace], list[list[int]]]]:
    """Pre-pack evaluation batches once to avoid repeated sorting across mid-epoch evals."""
    packs: dict[str, tuple[list[dict], list[EncodedTrace], list[list[int]]]] = {}
    for sname in split_names:
        rows = eval_datasets[sname]
        local_rows = [r for i, r in enumerate(rows) if (i % world_size) == rank]
        encs = [eval_enc_by_id[str(r["id"])] for r in local_rows]
        batches = pack_encoded_batches(encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs)
        packs[sname] = (local_rows, encs, batches)
    return packs


@torch.no_grad()
def score_splits_in_memory(
    spec: ArmSpec,
    model: nn.Module,
    head: nn.Module,
    eval_packs: dict[str, tuple[list[dict], list[EncodedTrace], list[list[int]]]],
    split_names: Sequence[str],
    device: torch.device,
    rank: int,
    world_size: int,
    *,
    pad_token_id: int = 0,
) -> dict[str, dict[str, dict]]:
    """Score specified splits in-memory using pre-packed batches and return gathered dicts on rank 0."""
    model.eval()
    head.eval()
    local_scored: dict[str, dict[str, dict]] = {}
    for sname in split_names:
        local_rows, encs, batches = eval_packs[sname]
        sp_out: dict[str, dict] = {}
        for b_idx in batches:
            b_res = extract_batch_step_hidden(
                model, [encs[i] for i in b_idx], device, pad_token_id=pad_token_id
            )
            for idx_loc, (_, s_hid, s_valid) in zip(b_idx, b_res):
                r = local_rows[idx_loc]
                enc = encs[idx_loc]
                vmask = torch.tensor(s_valid, dtype=torch.bool, device=device)
                z = head(s_hid)
                b_logit = eval_bag_logit(
                    z,
                    spec.objective,
                    kappa=spec.kappa,
                    trim_m=spec.trim_m,
                    topk=spec.topk,
                    valid_mask=vmask,
                )
                sp_out[str(r["id"])] = {
                    "id": str(r["id"]),
                    "validity_logits": [float(v) for v in z.detach().cpu().tolist()],
                    "bag_logit": float(b_logit.detach().cpu().item()),
                    "step_valid": list(s_valid),
                    "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
                }
        local_scored[sname] = sp_out

    if world_size > 1 and dist.is_initialized():
        gathered: list[dict[str, dict[str, dict]] | None] = [None] * world_size
        dist.all_gather_object(gathered, local_scored)
        merged: dict[str, dict[str, dict]] = {s: {} for s in split_names}
        for part in gathered:
            if part is None:
                continue
            for sname, d in part.items():
                merged[sname].update(d)
        return merged
    return local_scored


def _write_scored_splits(
    scored_by_split: dict[str, dict[str, dict]],
    eval_datasets: dict[str, list[dict]],
    out_scores_dir: Path,
) -> None:
    out_scores_dir.mkdir(parents=True, exist_ok=True)
    for sname, scored_map in scored_by_split.items():
        out_path = out_scores_dir / f"{sname}_shard0.jsonl"
        with out_path.open("w", encoding="utf-8") as fout:
            for r in eval_datasets[sname]:
                rid = str(r["id"])
                if rid in scored_map:
                    fout.write(json.dumps(scored_map[rid]) + "\n")
    (out_scores_dir / ".scored").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


def _format_eval_log(arm_name: str, step: int, total: int, elapsed_min: float, ev: dict, eval_sec: float, tag: str) -> str:
    val_auc = ev["val_outcome_auroc"]
    val_bce = ev["val_bce"]
    ac_pd = ev["actprm_clean_test"]["readouts"]["prob_drop"]["step1"]
    ac_fp = ev["actprm_clean_test"]["fp_diagnostics"]["pos_step_fp_rate_micro"]
    prm_pd = ev["prm800k_test"]["readouts"]["prob_drop"]["step1"]
    pb_pd = ev["processbench_test"]["loc_step1_by_readout"]["prob_drop"]
    pb_f1 = ev["processbench_test"]["f1_youden"]
    return (
        f"[{arm_name}] EVAL step {step:3d}/{total} ({elapsed_min:5.1f}m, eval={eval_sec:.0f}s){tag} | "
        f"val_auc={val_auc:.4f} val_bce={val_bce:.3f} | "
        f"prob_drop(ac/prm/pb)={ac_pd:.3f}/{prm_pd:.3f}/{pb_pd:.3f} pb_f1={pb_f1:.3f} | "
        f"pos_fp={ac_fp:.3f}"
    )


def patch_triton_hopper_workaround() -> bool:
    """Avoid Triton 3.2.0 MLIR LinearLayout crash on Hopper (sm_90) when compiling fla kernels.

    Triton loads backends dynamically into `triton.backends.backends['nvidia'].compiler`, so we
    patch that exact registered compiler class to lower TTIR -> TTGIR -> LLIR with capability=80
    (Ampere mma.sync, fully supported on Hopper) while assembling PTX and cubin natively for sm_90a.
    No-op on non-Hopper GPUs or Triton >= 3.3.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    if major != 9:
        return False
    try:
        import triton
        from triton.backends import backends as triton_backends
    except ImportError:
        return False
    ver = tuple(int(p) for p in triton.__version__.split(".")[:2] if p.isdigit())
    if ver >= (3, 3):
        return False
    nv = triton_backends.get("nvidia")
    if nv is None or getattr(nv, "compiler", None) is None:
        return False
    cls = nv.compiler
    if getattr(cls, "_c007_hopper_patched", False):
        return True

    orig_add_stages = cls.add_stages
    orig_hash = cls.hash

    def _patched_add_stages(self, stages, options):
        orig_add_stages(self, stages, options)
        if self.capability == 90:
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, 80)
            stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, 80)

    def _patched_hash(self):
        base = orig_hash(self)
        return f"{base}-sm80ir" if self.capability == 90 else base

    cls.add_stages = _patched_add_stages
    cls.hash = _patched_hash
    cls._c007_hopper_patched = True
    return True


def run_mil_arm(spec: ArmSpec, cfg: dict, out_dir: Path, *, smoke: bool = False) -> int:
    """Train one C007 arm with full mid-epoch evals + in-process 5-split final scoring."""
    rank, world_size, _, device = init_distributed()
    is_main = rank == 0
    if patch_triton_hopper_workaround() and is_main:
        print(f"[{spec.name}] enabled Triton 3.2 Hopper sm_80 TTGIR/LLIR workaround (native sm_90a cubin)", flush=True)
    try:
        params = cfg["params"]
        ms = cfg["setup"]["model"]["content"]
        by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
        max_seq_len = int(ms["max_seq_len"])

        ckpt_dir = out_dir / "checkpoints" / spec.name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        scores_end_dir = out_dir / "scores" / spec.name / "end"
        scores_best_dir = out_dir / "scores" / spec.name / "best_auroc"

        train_done = (
            (ckpt_dir / "train_metrics.json").exists()
            and (ckpt_dir / "ckpt_end.pt").exists()
            and (ckpt_dir / "ckpt_best_auroc.pt").exists()
        )
        scores_done = (scores_end_dir / ".scored").exists() and (scores_best_dir / ".scored").exists()
        if train_done and scores_done:
            if is_main:
                print(f"[{spec.name}] already trained & scored, skipping", flush=True)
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
        if spec.curation == "mixed":
            train_pairs = splits_ab["block_a_pairs"]
        elif spec.curation == "disjoint":
            train_pairs = splits_ab["a1_disjoint_pairs"]
        else:
            raise ValueError(f"Unknown curation: {spec.curation}")
        if smoke:
            train_pairs = train_pairs[: int(params["smoke_train_pairs"])]

        all_eval = load_clean_eval_datasets(cfg, smoke=smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

        tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
        pad_token_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
        max_train_tokens = int(params.get("max_train_tokens", 16384))
        max_train_bs = int(params.get("max_train_bs", 16))
        max_eval_tokens = int(params.get("max_eval_tokens", 32768))
        max_eval_bs = int(params.get("max_eval_bs", 32))

        t_prep = time.time()
        eval_enc_by_id: dict[str, EncodedTrace] = {}
        for sname in ALL_EVAL_SPLITS:
            for r in all_eval[sname]:
                rid = str(r["id"])
                if rid not in eval_enc_by_id:
                    eval_enc_by_id[rid] = format_and_encode_trace(
                        r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                    )
        eval_packs = _prepare_eval_packs(
            all_eval,
            eval_enc_by_id,
            ALL_EVAL_SPLITS,
            rank,
            world_size,
            max_eval_tokens=max_eval_tokens,
            max_eval_bs=max_eval_bs,
        )

        load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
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
        if not train_done:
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
        set_active_adapter(model, "step", trainable=not train_done)
        model.to(device)

        head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"])).to(device)

        final_diag_scored: dict[str, dict[str, dict]] | None = None
        best_auroc_step = 0
        total_opt_steps = 0

        if not train_done:
            train_enc_by_id: dict[str, EncodedTrace] = {}
            for r in [p for p, _ in train_pairs] + [n for _, n in train_pairs]:
                rid = str(r["id"])
                if rid not in train_enc_by_id:
                    train_enc_by_id[rid] = format_and_encode_trace(
                        r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                    )
            pair_items = [(train_enc_by_id[str(p["id"])], train_enc_by_id[str(n["id"])]) for p, n in train_pairs]

            lora_params = [p for p in model.parameters() if p.requires_grad]
            head_params = list(head.parameters())
            all_params = lora_params + head_params
            broadcast_params_cpu(all_params, world_size)

            batch_pairs = int(params["smoke_batch_pairs"] if smoke else params["batch_pairs"])
            total_opt_steps = int(params["smoke_opt_steps"]) if smoke else max(1, len(pair_items) // batch_pairs)
            warmup_steps = max(1, int(round(total_opt_steps * float(params["warmup_ratio"]))))
            num_evals = int(params["num_evals_per_epoch"])
            eval_every = 1 if smoke else max(1, total_opt_steps // max(1, num_evals))
            log_every = 1 if smoke else int(params.get("log_every_steps", 10))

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
                    f"[{spec.name}] prep+load={time.time() - t_prep:.1f}s | pairs={len(pair_items)} "
                    f"curation={spec.curation} obj={spec.objective} kappa={spec.kappa} "
                    f"trim_m={spec.trim_m} topk={spec.topk} | "
                    f"steps={total_opt_steps} batch_pairs={batch_pairs} eval_every={eval_every} "
                    f"pack_train=({max_train_tokens},{max_train_bs}) pack_eval=({max_eval_tokens},{max_eval_bs})",
                    flush=True,
                )

            t_ev0 = time.time()
            sc0 = score_splits_in_memory(
                spec, model, head, eval_packs, DIAG_EVAL_SPLITS, device, rank, world_size, pad_token_id=pad_token_id
            )
            ev0 = summarize_eval_diagnostics({k: all_eval[k] for k in DIAG_EVAL_SPLITS}, sc0) if is_main else {}
            ev0_sec = time.time() - t_ev0
            if world_size > 1 and dist.is_initialized():
                bc = [ev0["val_outcome_auroc"], ev0["val_bce"]] if is_main else [0.0, 0.0]
                dist.broadcast_object_list(bc, src=0)
                best_auroc, best_bce = float(bc[0]), float(bc[1])
            else:
                best_auroc = float(ev0["val_outcome_auroc"])
                best_bce = float(ev0["val_bce"])
            best_auroc_step = 0
            best_bce_step = 0
            history: list[dict] = []

            if is_main:
                rec0 = {"opt_step": 0, "epoch_frac": 0.0, "elapsed_min": 0.0, "eval_sec": round(ev0_sec, 1), **ev0}
                history.append(rec0)
                with eval_log_path.open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(rec0) + "\n")
                print(_format_eval_log(spec.name, 0, total_opt_steps, 0.0, ev0, ev0_sec, " *INIT*"), flush=True)
                save_mil_ckpt(
                    model,
                    head,
                    "step",
                    spec.name,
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
            pbar = tqdm(range(1, total_opt_steps + 1), desc=spec.name, disable=not is_main)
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
                            z = head(s_hid)
                            out = mil_objective_loss(
                                z,
                                y_val,
                                spec.objective,
                                kappa=spec.kappa,
                                trim_m=spec.trim_m,
                                topk=spec.topk,
                                valid_mask=vmask,
                            )
                            batch_loss = batch_loss + out["loss"] * tr_scale

                            l_val = float(out["loss"].detach().item())
                            s_val = float(out["train_bag_logit"].detach().item())
                            z_det = z.detach().float()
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
                        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
                        if device.type == "cuda"
                        else 0.0,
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
                            f"[{spec.name}] step {opt_step:3d}/{total_opt_steps} ({step_rec['elapsed_min']:5.1f}m, "
                            f"{step_rec['step_sec']:.1f}s/st, vram={step_rec['peak_vram_gb']:.1f}G) | "
                            f"bce={l_tot:.3f} (+{l_pos:.2f}/-{l_neg:.2f}) S=({s_pos_m:+.2f}/{s_neg_m:+.2f}) "
                            f"tr_acc={tr_acc:.3f} | z_neg(f/m/l)={zn_f:+.2f}/{zn_m:+.2f}/{zn_l:+.2f} | gn={grad_norm:.2f}",
                            flush=True,
                        )

                if (opt_step % eval_every == 0) or (opt_step == total_opt_steps):
                    t_ev = time.time()
                    sc_ev = score_splits_in_memory(
                        spec,
                        model,
                        head,
                        eval_packs,
                        DIAG_EVAL_SPLITS,
                        device,
                        rank,
                        world_size,
                        pad_token_id=pad_token_id,
                    )
                    ev = summarize_eval_diagnostics({k: all_eval[k] for k in DIAG_EVAL_SPLITS}, sc_ev) if is_main else {}
                    ev_sec = time.time() - t_ev
                    elapsed_min = (time.time() - t0) / 60.0
                    if world_size > 1 and dist.is_initialized():
                        bc = [ev["val_outcome_auroc"], ev["val_bce"]] if is_main else [0.0, 0.0]
                        dist.broadcast_object_list(bc, src=0)
                        val_auc, val_bce = float(bc[0]), float(bc[1])
                    else:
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
                                spec.name,
                                ckpt_dir / "ckpt_best_auroc.pt",
                                metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bce": val_bce},
                            )
                    if val_bce < best_bce:
                        best_bce = val_bce
                        best_bce_step = opt_step
                    if opt_step == total_opt_steps:
                        final_diag_scored = sc_ev
                        if is_main:
                            save_mil_ckpt(
                                model,
                                head,
                                "step",
                                spec.name,
                                ckpt_dir / "ckpt_end.pt",
                                metadata={"opt_step": opt_step, "val_outcome_auroc": val_auc, "val_bce": val_bce},
                            )
                    if is_main:
                        rec = {
                            "opt_step": opt_step,
                            "epoch_frac": round(opt_step / float(total_opt_steps), 4),
                            "elapsed_min": round(elapsed_min, 3),
                            "eval_sec": round(ev_sec, 1),
                            **ev,
                        }
                        history.append(rec)
                        with eval_log_path.open("a", encoding="utf-8") as ef:
                            ef.write(json.dumps(rec) + "\n")
                        tag = " *BEST_AUROC*" if improved_auroc else ""
                        print(_format_eval_log(spec.name, opt_step, total_opt_steps, elapsed_min, ev, ev_sec, tag), flush=True)
                    model.train()
                    head.train()

            if is_main:
                summary = {
                    "arm": spec.name,
                    "curation": spec.curation,
                    "objective": spec.objective,
                    "kappa": spec.kappa,
                    "trim_m": spec.trim_m,
                    "topk": spec.topk,
                    "smoke": smoke,
                    "seed": seed,
                    "n_train_pairs": len(pair_items),
                    "n_train_traces": len(pair_items) * 2,
                    "n_val_traces": len(all_eval["actprm_clean_val"]),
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
        else:
            tm = json.loads((ckpt_dir / "train_metrics.json").read_text())
            best_auroc_step = int(tm["best_auroc_step"])
            total_opt_steps = int(tm["total_opt_steps"])

        # In-process scoring of all 5 splits for ckpt_end and ckpt_best_auroc (no 18GB backbone reload!)
        t_sc = time.time()
        if not (scores_end_dir / ".scored").exists():
            if final_diag_scored is not None:
                extra = score_splits_in_memory(
                    spec, model, head, eval_packs, ("actprm_test",), device, rank, world_size, pad_token_id=pad_token_id
                )
                end_all = {**final_diag_scored, **extra}
            else:
                load_mil_ckpt(model, head, "step", ckpt_dir / "ckpt_end.pt")
                set_active_adapter(model, "step", trainable=False)
                end_all = score_splits_in_memory(
                    spec, model, head, eval_packs, ALL_EVAL_SPLITS, device, rank, world_size, pad_token_id=pad_token_id
                )
            if is_main:
                _write_scored_splits(end_all, all_eval, scores_end_dir)
                print(f"[{spec.name}] wrote end scores ({time.time() - t_sc:.1f}s)", flush=True)

        if not (scores_best_dir / ".scored").exists():
            if best_auroc_step == total_opt_steps:
                if is_main:
                    scores_best_dir.mkdir(parents=True, exist_ok=True)
                    for p in scores_end_dir.glob("*_shard*.jsonl"):
                        shutil.copy2(p, scores_best_dir / p.name)
                    (scores_best_dir / ".scored").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
                    print(f"[{spec.name}] best_auroc == end (step {total_opt_steps}), copied end scores", flush=True)
            else:
                t_b = time.time()
                load_mil_ckpt(model, head, "step", ckpt_dir / "ckpt_best_auroc.pt")
                set_active_adapter(model, "step", trainable=False)
                best_all = score_splits_in_memory(
                    spec, model, head, eval_packs, ALL_EVAL_SPLITS, device, rank, world_size, pad_token_id=pad_token_id
                )
                if is_main:
                    _write_scored_splits(best_all, all_eval, scores_best_dir)
                    print(f"[{spec.name}] wrote best_auroc (step {best_auroc_step}) scores ({time.time() - t_b:.1f}s)", flush=True)
    finally:
        cleanup_distributed(world_size)
    return 0


def load_scored_dir(scores_dir: Path, split_names: Sequence[str]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for sname in split_names:
        mp: dict[str, dict] = {}
        for p in sorted(scores_dir.glob(f"{sname}_shard*.jsonl")):
            for rec in _load_jsonl(p):
                mp[str(rec["id"])] = rec
        out[sname] = mp
    return out


def evaluate_arms_suite(
    specs: Sequence[ArmSpec],
    cfg: dict,
    out_dir: Path,
    *,
    smoke: bool = False,
    results_name: str = "results.json",
    summary_name: str = "summary.md",
    title: str = "C007 Evaluation Summary",
    c005_anchors: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Evaluate all scored arms in specs across all 5 splits and write JSON + Markdown report."""
    params = cfg["params"]
    all_eval = load_clean_eval_datasets(cfg, smoke=smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    results: dict[str, Any] = {
        "title": title,
        "smoke": smoke,
        "arms": {},
        "c005_anchors": list(c005_anchors),
    }

    for spec in specs:
        arm_res: dict[str, Any] = {
            "curation": spec.curation,
            "objective": spec.objective,
            "kappa": spec.kappa,
            "trim_m": spec.trim_m,
            "topk": spec.topk,
            "label": spec.label or spec.name,
            "tags": {},
        }
        tm_path = out_dir / "checkpoints" / spec.name / "train_metrics.json"
        if tm_path.exists():
            tm = json.loads(tm_path.read_text())
            arm_res["best_auroc_step"] = tm.get("best_auroc_step")
            arm_res["total_opt_steps"] = tm.get("total_opt_steps")
            arm_res["elapsed_min"] = tm.get("elapsed_min")
        for tag in ("end", "best_auroc"):
            sdir = out_dir / "scores" / spec.name / tag
            if not (sdir / ".scored").exists():
                continue
            scored = load_scored_dir(sdir, ALL_EVAL_SPLITS)
            if any(len(scored[s]) == 0 for s in ALL_EVAL_SPLITS):
                continue
            arm_res["tags"][tag] = summarize_eval_diagnostics(all_eval, scored)
        if arm_res["tags"]:
            results["arms"][spec.name] = arm_res

    (out_dir / results_name).write_text(json.dumps(results, indent=2) + "\n")

    lines = [f"# {title}", ""]
    lines.append("## Primary Table (`ckpt_end`, `prob_drop` readout)")
    lines.append("")
    lines.append(
        "| Arm | Curation | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | "
        "ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0|y=1)` |"
    )
    lines.append("| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |")

    for anc in c005_anchors:
        lines.append(
            f"| {anc['label']} *(C005)* | {anc['curation']} | {anc['val_auroc']:.4f} | "
            f"{anc['actprm_s1']:.3f} / {anc['actprm_auc']:.3f} | "
            f"{anc['prm_s1']:.3f} / {anc['prm_auc']:.3f} | "
            f"{anc['pb_s1']:.3f} / {anc['pb_auc']:.3f} ({anc['pb_f1']}) | "
            f"{anc['ac_s1']:.3f} | — |"
        )

    for spec in specs:
        if spec.name not in results["arms"]:
            continue
        tags = results["arms"][spec.name]["tags"]
        if "end" not in tags:
            continue
        ev = tags["end"]
        ac = ev["actprm_clean_test"]["readouts"]["prob_drop"]
        ap = ev["actprm_test"]["readouts"]["prob_drop"]
        pr = ev["prm800k_test"]["readouts"]["prob_drop"]
        pb_s1 = ev["processbench_test"]["loc_step1_by_readout"]["prob_drop"]
        pb_auc = ev["processbench_test"]["loc_auroc_by_readout"]["prob_drop"]
        pb_f1 = ev["processbench_test"]["f1_youden"]
        pos_fp = ev["actprm_clean_test"]["fp_diagnostics"]["pos_step_fp_rate_micro"]
        lines.append(
            f"| `{spec.name}` | {spec.curation} | {ev['val_outcome_auroc']:.4f} | "
            f"{ap['step1']:.3f} / {ap['auroc_1st']:.3f} | "
            f"{pr['step1']:.3f} / {pr['auroc_1st']:.3f} | "
            f"{pb_s1:.3f} / {pb_auc:.3f} ({pb_f1:.3f}) | "
            f"{ac['step1']:.3f} | {pos_fp:.3f} |"
        )

    lines.extend(["", "## Diagnostic Slices (`ckpt_end`, `prob_drop` on ActPRM Clean Test + Secondary Readouts)", ""])
    lines.append(
        "| Arm | `-z_t` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | Short≤5 / Med6-12 / Long>12 | Term / Non-Term | "
        "`pos_min_z` | `fail_gap` |"
    )
    lines.append("| --- | :---: | :---: | :---: | :---: | ---: | ---: |")
    for spec in specs:
        if spec.name not in results["arms"] or "end" not in results["arms"][spec.name]["tags"]:
            continue
        ev = results["arms"][spec.name]["tags"]["end"]
        ap_nz = ev["actprm_test"]["readouts"]["neg_logit"]["step1"]
        pr_nz = ev["prm800k_test"]["readouts"]["neg_logit"]["step1"]
        pb_nz = ev["processbench_test"]["loc_step1_by_readout"]["neg_logit"]
        ap_fp = ev["actprm_test"]["readouts"]["first_error_post"]["step1"]
        pr_fp = ev["prm800k_test"]["readouts"]["first_error_post"]["step1"]
        pb_fp = ev["processbench_test"]["loc_step1_by_readout"]["first_error_post"]
        sl = ev["actprm_clean_test"]["slices_prob_drop"]
        fp = ev["actprm_clean_test"]["fp_diagnostics"]
        lines.append(
            f"| `{spec.name}` | {ap_nz:.3f}/{pr_nz:.3f}/{pb_nz:.3f} | {ap_fp:.3f}/{pr_fp:.3f}/{pb_fp:.3f} | "
            f"{sl['len_short_le5']['step1']:.3f}/{sl['len_med_6_12']['step1']:.3f}/{sl['len_long_gt12']['step1']:.3f} | "
            f"{sl['err_terminal']['step1']:.3f}/{sl['err_non_terminal']['step1']:.3f} | "
            f"{fp['pos_min_z_mean']:+.2f} | {fp['fail_pre_minus_err_gap']:+.2f} |"
        )

    (out_dir / summary_name).write_text("\n".join(lines) + "\n")
    return results
