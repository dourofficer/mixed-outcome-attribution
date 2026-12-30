"""Audit C: Step-Offset Counterfactuals, P1E-v2 vs C009 Head-to-Head Diff, and
GPU Counterfactual Forward Passes on Trained P1E-v2 Checkpoints (node06 4x H100).
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoTokenizer

REPO = Path("/export/home3/thanhdo/workspace/mixed-outcome-attribution")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.agentic_mil_engine import load_c009_ckpt  # noqa: E402
from src.utils.agentic_v2 import format_and_encode_agentic_v2, is_scoreable_agent  # noqa: E402
from src.utils.fast_mil_engine import load_fast_backbone_and_lora, score_split_batched  # noqa: E402
from src.utils.gen_ab_lora import set_active_adapter  # noqa: E402
from src.utils.standardize_v2 import (  # noqa: E402
    _render_te_output_raw,
    apply_global_hygiene,
    compute_readout_scores_v2,
    evaluate_predictions_v2,
)
from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.standardize_v22 import (  # noqa: E402
    clean_text_v22,
)

AUDIT_DIR = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/benchmark_failure_audit"
PREP_V23 = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepared_4k_v23"
EVAL_V2 = REPO / "assets/experiments/c010_agentic_mil_full/eval_suite_v2/eval_data"
ARMS_V23 = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23"
STAGE0_PT = REPO / "assets/experiments/c010_agentic_mil_full/eval_suite_v2/stage0_eval/per_trace"
DATA_ROOT = REPO / "data/attribution"
MODEL_9B = "/export/home3/thanhdo/hub/Qwen/Qwen3.5-9B"

ADAPTER_NAME = "c010_p1e_mil"
OBS_AGENTS = ["WebSurfer", "ComputerTerminal", "Computer_terminal", "FileSurfer", "user", "human"]
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]
KEY_READOUTS = ("logit_drop", "logit_drop_z0", "prob_drop", "first_error_post", "first_thresh_05", "neg_logit")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def load_z_maps(path: Path) -> tuple[dict[str, list[float]], dict[str, float]]:
    z_map: dict[str, list[float]] = {}
    z0_map: dict[str, float] = {}
    for r in read_jsonl(path):
        rid = str(r["id"])
        z_map[rid] = list(r["z"])
        if "z0" in r and r["z0"] is not None:
            z0_map[rid] = float(r["z0"])
    return z_map, z0_map


def coarse_role(agent: str, system: str) -> str:
    ag = str(agent or "").strip()
    if system == "captain_agent":
        if ag == "Orchestrator":
            return "Orchestrator"
        if "computer_terminal" in ag.lower():
            return "Computer_terminal"
        return "Expert"
    return ag


def analyze_offsets_for_model(
    records: Sequence[dict[str, Any]],
    z_map: dict[str, Sequence[float]],
    z0_map: dict[str, float],
    *,
    exclude_recast: bool = False,
) -> dict[str, Any]:
    eval_recs = [r for r in records if not (exclude_recast and r.get("recast_excluded"))]
    n = len(eval_recs)
    sys_name = str(eval_recs[0].get("system") or "magentic_one") if eval_recs else "magentic_one"

    out: dict[str, Any] = {"n": n, "readouts": {}}
    for rn in KEY_READOUTS:
        off_sc_hist = collections.Counter()
        off_orig_hist = collections.Counter()
        hit_base = 0
        hit_shift_m1 = 0  # blame pred_sc - 1 (maps t+1 drop back to t)
        hit_shift_p1 = 0  # blame pred_sc + 1 (maps t-1 delegation to t)
        hit_in_0_p1 = 0   # pred_sc in {gt_sc, gt_sc + 1}
        hit_in_m1_0 = 0   # pred_sc in {gt_sc - 1, gt_sc}
        hit_w1_sc = 0
        hit_w1_orig = 0
        hit_role_shift_m1 = 0  # shift back 1 ONLY if pred is Orchestrator/ComputerTerminal (non-worker reaction/CT)
        term_hijack = 0
        term_hijack_denom = 0
        role_pair_misses = collections.Counter()
        role_pair_plus1 = collections.Counter()
        role_pair_minus1 = collections.Counter()
        gt_missing_sc = 0

        for r in eval_recs:
            rid = str(r["id"])
            steps = r["steps"]
            omap_all = list(r["orig_step_map"])
            gt_orig = int(r["gt_orig"])
            sc_idx = [i for i, st in enumerate(steps) if is_scoreable_agent(st["agent"])]
            omap_sc = [omap_all[i] for i in sc_idx]
            steps_sc = [steps[i] for i in sc_idx]

            z_in = np.asarray(z_map[rid], dtype=np.float64)
            z_sc = z_in[sc_idx] if len(z_in) == len(steps) else z_in
            ro = compute_readout_scores_v2(z_sc, z_prompt=z0_map.get(rid))
            sc = ro[rn]
            order = np.argsort(-sc, kind="mergesort")
            pred_sc = int(order[0])
            pred_orig = omap_sc[pred_sc]
            gt_sc = omap_sc.index(gt_orig) if gt_orig in omap_sc else -1

            if gt_sc < 0:
                gt_missing_sc += 1
                continue

            d_sc = pred_sc - gt_sc
            d_orig = pred_orig - gt_orig
            k_sc = "<=-3" if d_sc <= -3 else (">=+3" if d_sc >= 3 else f"{d_sc:+d}")
            k_orig = "<=-3" if d_orig <= -3 else (">=+3" if d_orig >= 3 else f"{d_orig:+d}")
            off_sc_hist[k_sc] += 1
            off_orig_hist[k_orig] += 1

            if pred_orig == gt_orig:
                hit_base += 1
            if max(0, pred_sc - 1) == gt_sc:
                hit_shift_m1 += 1
            if min(len(sc_idx) - 1, pred_sc + 1) == gt_sc:
                hit_shift_p1 += 1
            if d_sc in (0, 1):
                hit_in_0_p1 += 1
            if d_sc in (-1, 0):
                hit_in_m1_0 += 1
            if abs(d_sc) <= 1:
                hit_w1_sc += 1
            if abs(d_orig) <= 1:
                hit_w1_orig += 1

            # Role-conditioned shift back 1 when pred is a reaction/CT/speaker-select step
            pred_st = steps_sc[pred_sc]
            pred_ag = str(pred_st["agent"])
            is_reaction_or_ct = (
                pred_ag in ("ComputerTerminal", "Computer_terminal")
                or (sys_name == "captain_agent" and pred_ag == "Orchestrator" and (
                    str(pred_st["content"]).startswith("Select next speaker:")
                    or "[Computer_terminal]:" in str(pred_st["content"])
                ))
                or (sys_name == "magentic_one" and pred_ag == "Orchestrator" and pred_sc > 0 and steps_sc[pred_sc - 1]["agent"] in ("WebSurfer", "Coder", "FileSurfer"))
            )
            eff_pred_sc = max(0, pred_sc - 1) if is_reaction_or_ct else pred_sc
            if eff_pred_sc == gt_sc:
                hit_role_shift_m1 += 1

            if gt_sc < len(sc_idx) - 2:
                term_hijack_denom += 1
                if pred_sc >= len(sc_idx) - 2:
                    term_hijack += 1

            if d_sc != 0:
                gr = coarse_role(steps_sc[gt_sc]["agent"], sys_name)
                pr = coarse_role(pred_ag, sys_name)
                role_pair_misses[f"gt={gr}->pred={pr}"] += 1
                if d_sc == 1:
                    role_pair_plus1[f"gt={gr}->pred(+1)={pr}"] += 1
                elif d_sc == -1:
                    role_pair_minus1[f"gt={gr}->pred(-1)={pr}"] += 1

        ordered_keys = ["<=-3", "-2", "-1", "+0", "+1", "+2", ">=+3"]
        out["readouts"][rn] = {
            "top1": round(hit_base / max(1, n), 4),
            "shift_back1_top1": round(hit_shift_m1 / max(1, n), 4),
            "shift_fwd1_top1": round(hit_shift_p1 / max(1, n), 4),
            "role_cond_shift_back1_top1": round(hit_role_shift_m1 / max(1, n), 4),
            "hit_gt_or_gt_plus1": round(hit_in_0_p1 / max(1, n), 4),
            "hit_gt_minus1_or_gt": round(hit_in_m1_0 / max(1, n), 4),
            "within1_sc": round(hit_w1_sc / max(1, n), 4),
            "within1_orig": round(hit_w1_orig / max(1, n), 4),
            "terminal_hijack_rate": round(term_hijack / max(1, term_hijack_denom), 4),
            "terminal_hijack_frac": f"{term_hijack}/{term_hijack_denom}",
            "gt_missing_sc": gt_missing_sc,
            "offset_sc_hist": {k: off_sc_hist.get(k, 0) for k in ordered_keys},
            "offset_orig_hist": {k: off_orig_hist.get(k, 0) for k in ordered_keys},
            "top_miss_role_pairs": dict(role_pair_misses.most_common(10)),
            "plus1_role_pairs": dict(role_pair_plus1.most_common(8)),
            "minus1_role_pairs": dict(role_pair_minus1.most_common(8)),
        }
    return out


def head_to_head_c009_vs_p1e(
    split: str,
    records: Sequence[dict[str, Any]],
    c009_path: Path,
    p1e_path: Path,
    c009_label: str,
    p1e_label: str,
) -> dict[str, Any]:
    z_c, z0_c = load_z_maps(c009_path)
    z_p, z0_p = load_z_maps(p1e_path)
    ev_c = evaluate_predictions_v2(records, z_c, z0_by_id=z0_c)
    ev_p = evaluate_predictions_v2(records, z_p, z0_by_id=z0_p)

    corrs: list[float] = []
    diffs_by_ro: dict[str, Any] = {}
    for rn in ("logit_drop", "prob_drop", "first_error_post", "neg_logit"):
        both_hit, c_only, p_only, both_miss = [], [], [], []
        for r in records:
            rid = str(r["id"])
            steps = r["steps"]
            omap_all = list(r["orig_step_map"])
            gt_orig = int(r["gt_orig"])
            sc_idx = [i for i, st in enumerate(steps) if is_scoreable_agent(st["agent"])]
            omap_sc = [omap_all[i] for i in sc_idx]
            steps_sc = [steps[i] for i in sc_idx]
            gt_sc = omap_sc.index(gt_orig) if gt_orig in omap_sc else -1

            zc = np.asarray(z_c[rid], dtype=np.float64)
            zc = zc[sc_idx] if len(zc) == len(steps) else zc
            zp = np.asarray(z_p[rid], dtype=np.float64)
            zp = zp[sc_idx] if len(zp) == len(steps) else zp

            if rn == "logit_drop" and len(zc) >= 3 and np.std(zc) > 1e-6 and np.std(zp) > 1e-6:
                corrs.append(float(np.corrcoef(zc, zp)[0, 1]))

            sc_c = compute_readout_scores_v2(zc, z_prompt=z0_c.get(rid))[rn]
            sc_p = compute_readout_scores_v2(zp, z_prompt=z0_p.get(rid))[rn]
            pc = int(np.argsort(-sc_c, kind="mergesort")[0])
            pp = int(np.argsort(-sc_p, kind="mergesort")[0])
            hc = omap_sc[pc] == gt_orig
            hp = omap_sc[pp] == gt_orig

            item = {
                "id": rid,
                "n_sc": len(sc_idx),
                "gt_orig": gt_orig,
                "gt_sc": gt_sc,
                "gt_agent": steps_sc[gt_sc]["agent"] if gt_sc >= 0 else str(r.get("gt_agent")),
                "c009_pred_orig": omap_sc[pc],
                "c009_pred_sc": pc,
                "c009_pred_agent": steps_sc[pc]["agent"],
                "p1e_pred_orig": omap_sc[pp],
                "p1e_pred_sc": pp,
                "p1e_pred_agent": steps_sc[pp]["agent"],
                "c009_z_gt": round(float(zc[gt_sc]), 3) if gt_sc >= 0 else None,
                "c009_z_gt_m1": round(float(zc[gt_sc - 1]), 3) if gt_sc > 0 else None,
                "p1e_z_gt": round(float(zp[gt_sc]), 3) if gt_sc >= 0 else None,
                "p1e_z_gt_m1": round(float(zp[gt_sc - 1]), 3) if gt_sc > 0 else None,
                "p1e_z_pred": round(float(zp[pp]), 3),
                "gt_reason": str(r.get("gt_reason") or "")[:240],
            }
            if hc and hp:
                both_hit.append(item)
            elif hc and not hp:
                c_only.append(item)
            elif hp and not hc:
                p_only.append(item)
            else:
                both_miss.append(item)

        diffs_by_ro[rn] = {
            "counts": {
                "both_hit": len(both_hit),
                "c009_only": len(c_only),
                "p1e_only": len(p_only),
                "both_miss": len(both_miss),
            },
            "c009_top1": round((len(both_hit) + len(c_only)) / max(1, len(records)), 4),
            "p1e_top1": round((len(both_hit) + len(p_only)) / max(1, len(records)), 4),
            "c009_only_gt_roles": dict(collections.Counter(x["gt_agent"] for x in c_only)),
            "c009_only_p1e_pred_roles": dict(collections.Counter(x["p1e_pred_agent"] for x in c_only)),
            "p1e_only_gt_roles": dict(collections.Counter(x["gt_agent"] for x in p_only)),
            "c009_only_traces": c_only,
            "p1e_only_traces": p_only,
        }

    return {
        "split": split,
        "c009_label": c009_label,
        "p1e_label": p1e_label,
        "mean_z_pearson_corr": round(float(np.mean(corrs)), 4) if corrs else None,
        "c009_role_mean_z": ev_c["role_mean_z"],
        "p1e_role_mean_z": ev_p["role_mean_z"],
        "c009_orch_minus_ws_z": ev_c["orch_minus_ws_z"],
        "p1e_orch_minus_ws_z": ev_p["orch_minus_ws_z"],
        "readout_diffs": diffs_by_ro,
    }


def run_cpu_part() -> dict[str, Any]:
    t0 = time.time()
    ww_hc = read_jsonl(PREP_V23 / "eval_ww_hc_v22.jsonl")
    ww_ag = read_jsonl(PREP_V23 / "eval_ww_ag_merged.jsonl")
    te_m1 = read_jsonl(PREP_V23 / "eval_te_m1_v22.jsonl")
    te_cap = read_jsonl(PREP_V23 / "eval_te_cap_v22.jsonl")

    offset_jobs = [
        ("ww_hc", "m1_botk3@ep3.0", ww_hc, ARMS_V23 / "m1_v23_paired_full_botk3/per_trace/ep3.0_ww_hc.jsonl", False),
        ("ww_hc", "m1_sm10@ep2.0", ww_hc, ARMS_V23 / "m1_v23_paired_full_sm10/per_trace/ep2.0_ww_hc.jsonl", False),
        ("ww_hc", "m1_sm10@ep3.0", ww_hc, ARMS_V23 / "m1_v23_paired_full_sm10/per_trace/ep3.0_ww_hc.jsonl", False),
        ("ww_hc", "c009_cur5_s1", ww_hc, STAGE0_PT / "c009_cur5_s1__ww_hc_stdv2_1536.jsonl", False),
        ("te_m1", "m1_botk3@ep3.0", te_m1, ARMS_V23 / "m1_v23_paired_full_botk3/per_trace/ep3.0_te_m1_v22.jsonl", False),
        ("te_m1", "m1_sm10@ep2.0", te_m1, ARMS_V23 / "m1_v23_paired_full_sm10/per_trace/ep2.0_te_m1_v22.jsonl", False),
        ("te_m1", "m1_sm10@ep3.0", te_m1, ARMS_V23 / "m1_v23_paired_full_sm10/per_trace/ep3.0_te_m1_v22.jsonl", False),
        ("te_m1", "c009_cur5_s1", te_m1, STAGE0_PT / "c009_cur5_s1__te_m1_stdv2_ocr_1536.jsonl", False),
        ("ww_ag", "cap_sm10@ep3.0", ww_ag, ARMS_V23 / "cap_v23_paired_full_sm10/per_trace/ep3.0_ww_ag.jsonl", False),
        ("ww_ag_recast124", "cap_sm10@ep3.0", ww_ag, ARMS_V23 / "cap_v23_paired_full_sm10/per_trace/ep3.0_ww_ag.jsonl", True),
        ("ww_ag", "cap_sm05@ep2.5", ww_ag, ARMS_V23 / "cap_v23_paired_full_sm05/per_trace/ep2.5_ww_ag.jsonl", False),
        ("ww_ag", "cap_sm05@ep3.0", ww_ag, ARMS_V23 / "cap_v23_paired_full_sm05/per_trace/ep3.0_ww_ag.jsonl", False),
        ("te_cap", "cap_sm10@ep3.0", te_cap, ARMS_V23 / "cap_v23_paired_full_sm10/per_trace/ep3.0_te_cap.jsonl", False),
        ("te_cap", "cap_sm10@ep2.5", te_cap, ARMS_V23 / "cap_v23_paired_full_sm10/per_trace/ep2.5_te_cap.jsonl", False),
        ("te_cap", "cap_sm05@ep2.5", te_cap, ARMS_V23 / "cap_v23_paired_full_sm05/per_trace/ep2.5_te_cap.jsonl", False),
        ("te_cap", "cap_sm05@ep3.0", te_cap, ARMS_V23 / "cap_v23_paired_full_sm05/per_trace/ep3.0_te_cap.jsonl", False),
    ]
    offsets: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    for sp, mtag, recs, fp, excl in offset_jobs:
        zm, z0m = load_z_maps(fp)
        offsets[sp][mtag] = analyze_offsets_for_model(recs, zm, z0m, exclude_recast=excl)

    h2h = {
        "ww_hc__c009_cur5_s1__vs__m1_botk3_ep30": head_to_head_c009_vs_p1e(
            "ww_hc", ww_hc, STAGE0_PT / "c009_cur5_s1__ww_hc_stdv2_1536.jsonl",
            ARMS_V23 / "m1_v23_paired_full_botk3/per_trace/ep3.0_ww_hc.jsonl",
            "c009_cur5_s1", "m1_botk3@ep3.0",
        ),
        "ww_hc__c009_cur5_s1__vs__m1_sm10_ep20": head_to_head_c009_vs_p1e(
            "ww_hc", ww_hc, STAGE0_PT / "c009_cur5_s1__ww_hc_stdv2_1536.jsonl",
            ARMS_V23 / "m1_v23_paired_full_sm10/per_trace/ep2.0_ww_hc.jsonl",
            "c009_cur5_s1", "m1_sm10@ep2.0",
        ),
        "te_m1__c009_cur5_s1__vs__m1_botk3_ep30": head_to_head_c009_vs_p1e(
            "te_m1", te_m1, STAGE0_PT / "c009_cur5_s1__te_m1_stdv2_ocr_1536.jsonl",
            ARMS_V23 / "m1_v23_paired_full_botk3/per_trace/ep3.0_te_m1_v22.jsonl",
            "c009_cur5_s1", "m1_botk3@ep3.0",
        ),
        "te_m1__c009_cur5_s1__vs__m1_sm10_ep20": head_to_head_c009_vs_p1e(
            "te_m1", te_m1, STAGE0_PT / "c009_cur5_s1__te_m1_stdv2_ocr_1536.jsonl",
            ARMS_V23 / "m1_v23_paired_full_sm10/per_trace/ep2.0_te_m1_v22.jsonl",
            "c009_cur5_s1", "m1_sm10@ep2.0",
        ),
        "ww_hc__c009_cur6_uniq__vs__m1_botk3_ep30": head_to_head_c009_vs_p1e(
            "ww_hc", ww_hc, STAGE0_PT / "c009_cur6_uniq__ww_hc_stdv2_1536.jsonl",
            ARMS_V23 / "m1_v23_paired_full_botk3/per_trace/ep3.0_ww_hc.jsonl",
            "c009_cur6_uniq", "m1_botk3@ep3.0",
        ),
        "te_m1__c009_cur6_uniq__vs__m1_botk3_ep30": head_to_head_c009_vs_p1e(
            "te_m1", te_m1, STAGE0_PT / "c009_cur6_uniq__te_m1_stdv2_ocr_1536.jsonl",
            ARMS_V23 / "m1_v23_paired_full_botk3/per_trace/ep3.0_te_m1_v22.jsonl",
            "c009_cur6_uniq", "m1_botk3@ep3.0",
        ),
    }

    res = {
        "elapsed_s": round(time.time() - t0, 2),
        "offset_analysis": dict(offsets),
        "c009_vs_p1e_diff": h2h,
    }
    (AUDIT_DIR / "audit_c_cpu.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Audit C CPU] Done in {res['elapsed_s']}s", flush=True)
    return res


# ==================== Counterfactual Dataset Variants for GPU Inference ====================


def build_te_cap_ct_reattached(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Move [Computer_terminal]: blocks wrongly attached to Orchestrator/Select-next-speaker onto preceding Expert."""
    out: list[dict[str, Any]] = []
    n_moved = 0
    n_stripped_no_prev = 0
    n_traces_changed = 0
    marker = "\n\n[Computer_terminal]:"

    for r in rows:
        steps = [dict(st) for st in r["steps"]]
        changed = False
        last_expert_idx: int | None = None
        last_code_expert_idx: int | None = None
        for i, st in enumerate(steps):
            ag = str(st["agent"])
            txt = str(st["content"])
            if ag != "Orchestrator" and ag.lower() not in ("user", "computer_terminal"):
                last_expert_idx = i
                if "```" in txt:
                    last_code_expert_idx = i
            elif ag == "Orchestrator" and marker in txt:
                head_txt, ct_tail = txt.split(marker, 1)
                ct_block = "[Computer_terminal]:" + ct_tail
                target = last_code_expert_idx if last_code_expert_idx is not None else last_expert_idx
                if target is not None:
                    steps[i]["content"] = head_txt.strip()
                    steps[target]["content"] = (steps[target]["content"].rstrip() + "\n\n" + ct_block).strip()
                    last_code_expert_idx = None
                    n_moved += 1
                    changed = True
                else:
                    n_stripped_no_prev += 1
        if changed:
            n_traces_changed += 1
        r2 = dict(r)
        r2["steps"] = steps
        out.append(r2)
    return out, {"n_moved": n_moved, "n_stripped_no_prev": n_stripped_no_prev, "n_traces_changed": n_traces_changed}


def build_te_m1_full_ledger_retained(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Replace unwrapped TE-M1 ledger turns with full cleaned 'Updated Ledger:\\n{JSON}' matching training ww_hc_view."""
    out: list[dict[str, Any]] = []
    n_restored = 0
    n_traces_changed = 0

    for r in rows:
        rid = str(r["id"])
        grp, rname = rid.split("__", 1)
        rdir = DATA_ROOT / "traceelephant/extracted/data" / grp / rname
        raw_steps = json.loads((rdir / "step_records.json").read_text(encoding="utf-8"))
        steps = [dict(st) for st in r["steps"]]
        changed = False
        for idx, st in enumerate(steps):
            oi = int(st.get("orig_idx", idx))
            raw_body = _render_te_output_raw(raw_steps[oi]).strip()
            if raw_body.startswith("{") and "instruction_or_question" in raw_body[:200]:
                try:
                    obj = json.loads(raw_body)
                except Exception:
                    obj = None
                if isinstance(obj, dict) and "instruction_or_question" in obj:
                    # Preserve full JSON ledger + any attached ComputerTerminal obs
                    existing = str(st["content"])
                    ct_part = ""
                    if "\n\n[ComputerTerminal]:" in existing:
                        ct_part = "\n\n[ComputerTerminal]:" + existing.split("\n\n[ComputerTerminal]:", 1)[1]
                    led_txt = "Updated Ledger:\n" + json.dumps(obj, indent=2, ensure_ascii=False)
                    led_txt = clean_text_v22(
                        apply_global_hygiene(led_txt, strip_metadata=True, strip_headers=True, strip_terminate=True),
                        strip_synthetic_wrappers=False,
                    )
                    steps[idx]["content"] = (led_txt + ct_part).strip()
                    n_restored += 1
                    changed = True
        if changed:
            n_traces_changed += 1
        r2 = dict(r)
        r2["steps"] = steps
        out.append(r2)
    return out, {"n_restored": n_restored, "n_traces_changed": n_traces_changed}


def encode_rows(
    rows: Sequence[dict[str, Any]],
    tok,
    *,
    max_seq_len: int,
    step_cap: int,
) -> list[Any]:
    return [
        format_and_encode_agentic_v2(
            str(r.get("prompt") or ""),
            r["steps"],
            tok,
            max_seq_len=max_seq_len,
            obs_max_tokens=step_cap,
            reason_max_tokens=step_cap,
            head_ratio=0.6,
            obs_agents=OBS_AGENTS,
            dynamic_shrink_to_fit=True,
            drop_leading_user_step=True,
            drop_final_answer_turn=False,
            use_canonical_agents=False,
            strip_terminate=False,
            append_eos=False,
        )
        for r in rows
    ]


def score_and_summarize(
    model,
    head,
    tok,
    device: torch.device,
    rows: Sequence[dict[str, Any]],
    *,
    max_seq_len: int,
    step_cap: int,
    desc: str,
    exclude_recast: bool = False,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, float]]:
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    encs = encode_rows(rows, tok, max_seq_len=max_seq_len, step_cap=step_cap)
    scored = score_split_batched(
        model,
        head,
        rows,
        encs,
        device,
        objective="softmin",
        kappa=1.0,
        topk=3,
        eval_token_budget=32768,
        pack_mode="varlen",
        pad_token_id=pad_id,
        desc=desc,
        show_progress=False,
    )
    z_map = {x["id"]: x["step_logits"] for x in scored}
    z0_map = {x["id"]: float(x["z0"]) for x in scored}
    ev = evaluate_predictions_v2(rows, z_map, z0_by_id=z0_map, exclude_recast_ids=exclude_recast)
    compact_ro = {
        rn: {
            "top1": ev["readouts"][rn]["top1"],
            "top3": ev["readouts"][rn]["top3"],
            "within1": ev["readouts"][rn]["within1"],
            "mrr": ev["readouts"][rn]["mrr"],
            "pred_last": ev["readouts"][rn]["health"]["pred_last_rate"],
            "bounce": ev["readouts"][rn]["health"]["bounce_rate"],
        }
        for rn in KEY_READOUTS
    }
    return (
        {
            "n": ev["n"],
            "max_seq_len": max_seq_len,
            "step_cap": step_cap,
            "n_truncated_traces": sum(1 for e in encs if e.truncated),
            "max_toks": max(len(e.input_ids) for e in encs),
            "role_mean_z": ev["role_mean_z"],
            "orch_minus_ws_z": ev["orch_minus_ws_z"],
            "orch_minus_expert_z": ev["orch_minus_expert_z"],
            "readouts": compact_ro,
        },
        z_map,
        z0_map,
    )


def compare_flips(
    rows: Sequence[dict[str, Any]],
    z_base: dict[str, Sequence[float]],
    z0_base: dict[str, float],
    z_cf: dict[str, Sequence[float]],
    z0_cf: dict[str, float],
    *,
    clipped_ids: set[str] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rn in ("logit_drop", "first_error_post", "prob_drop"):
        m2h, h2m = [], []
        clip_base_hit = 0
        clip_cf_hit = 0
        clip_tot = 0
        for r in rows:
            rid = str(r["id"])
            steps = r["steps"]
            omap_all = list(r["orig_step_map"])
            gt_orig = int(r["gt_orig"])
            sc_idx = [i for i, st in enumerate(steps) if is_scoreable_agent(st["agent"])]
            omap_sc = [omap_all[i] for i in sc_idx]

            zb = np.asarray(z_base[rid], dtype=np.float64)
            zb = zb[sc_idx] if len(zb) == len(steps) else zb
            zc = np.asarray(z_cf[rid], dtype=np.float64)
            zc = zc[sc_idx] if len(zc) == len(steps) else zc

            pb = omap_sc[int(np.argsort(-compute_readout_scores_v2(zb, z_prompt=z0_base.get(rid))[rn], kind="mergesort")[0])]
            pc = omap_sc[int(np.argsort(-compute_readout_scores_v2(zc, z_prompt=z0_cf.get(rid))[rn], kind="mergesort")[0])]
            hb = pb == gt_orig
            hc = pc == gt_orig
            if clipped_ids is not None and rid in clipped_ids:
                clip_tot += 1
                clip_base_hit += int(hb)
                clip_cf_hit += int(hc)
            if (not hb) and hc:
                m2h.append({"id": rid, "gt_orig": gt_orig, "base_pred": pb, "cf_pred": pc})
            elif hb and (not hc):
                h2m.append({"id": rid, "gt_orig": gt_orig, "base_pred": pb, "cf_pred": pc})
        out[rn] = {
            "miss_to_hit_count": len(m2h),
            "hit_to_miss_count": len(h2m),
            "net_delta_hits": len(m2h) - len(h2m),
            "miss_to_hit": m2h,
            "hit_to_miss": h2m,
            "clipped_subset_base_vs_cf": f"{clip_base_hit}/{clip_tot} -> {clip_cf_hit}/{clip_tot}" if clipped_ids is not None else None,
        }
    return out


def run_gpu_worker(worker_id: int, stagger_s: float) -> None:
    if stagger_s > 0:
        time.sleep(stagger_s)
    t0 = time.time()
    cf_dir = AUDIT_DIR / "audit_c_gpu_shards"
    cf_dir.mkdir(parents=True, exist_ok=True)

    worker_specs = {
        0: ("m1_sm10_ep20", "m1", ARMS_V23 / "m1_v23_paired_full_sm10/checkpoints/ckpt_ep2.0.pt"),
        1: ("m1_botk3_ep30", "m1", ARMS_V23 / "m1_v23_paired_full_botk3/checkpoints/ckpt_ep3.0.pt"),
        2: ("cap_sm10_ep30", "captain", ARMS_V23 / "cap_v23_paired_full_sm10/checkpoints/ckpt_ep3.0.pt"),
        3: ("cap_sm05_ep25", "captain", ARMS_V23 / "cap_v23_paired_full_sm05/checkpoints/ckpt_ep2.5.pt"),
    }
    label, sys_key, ckpt_path = worker_specs[worker_id]
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(MODEL_9B, trust_remote_code=True)

    model, head, _ = load_fast_backbone_and_lora(
        MODEL_9B,
        lora_target_modules=LORA_TARGET_MODULES,
        lora_r=16,
        lora_alpha=32.0,
        lora_dropout=0.05,
        adapter_name=ADAPTER_NAME,
        device=device,
        prefer_flash_attn_2=True,
        use_fast_lora=True,
        compile_hotspots=False,
    )
    load_c009_ckpt(model, head, None, ADAPTER_NAME, ckpt_path, strict_head=True)
    set_active_adapter(model, ADAPTER_NAME, trainable=False)
    model.eval()
    head.eval()
    print(f"[Audit C GPU {worker_id}] Loaded {label} ({ckpt_path.name}) in {time.time() - t0:.1f}s", flush=True)

    # Load Audit A clipped trace IDs if available
    audit_a_fp = AUDIT_DIR / "audit_a_results.json"
    clipped_by_sp: dict[str, set[str]] = {}
    if audit_a_fp.is_file():
        aa = json.loads(audit_a_fp.read_text(encoding="utf-8"))
        for sp, pt_map in aa.get("truncation_per_trace", {}).items():
            clipped_by_sp[sp] = {rid for rid, info in pt_map.items() if info.get("n_steps_clipped_3072", 0) > 0}

    results: dict[str, Any] = {"worker_id": worker_id, "label": label, "ckpt": str(ckpt_path), "experiments": {}}

    if sys_key == "m1":
        ww_hc = read_jsonl(PREP_V23 / "eval_ww_hc_v22.jsonl")
        te_m1 = read_jsonl(PREP_V23 / "eval_te_m1_v22.jsonl")
        te_m1_rr = read_jsonl(PREP_V23 / "eval_te_m1_raw_role_v22.jsonl")
        te_m1_full_led, led_stats = build_te_m1_full_ledger_retained(te_m1)

        # WW-HC: 3072 vs 8192
        b_hc, zb_hc, z0b_hc = score_and_summarize(model, head, tok, device, ww_hc, max_seq_len=48000, step_cap=3072, desc="ww_hc_3072")
        c_hc, zc_hc, z0c_hc = score_and_summarize(model, head, tok, device, ww_hc, max_seq_len=65536, step_cap=8192, desc="ww_hc_8192")
        results["experiments"]["ww_hc_trunc_3072_vs_8192"] = {
            "base_3072": b_hc,
            "cf_8192": c_hc,
            "flips": compare_flips(ww_hc, zb_hc, z0b_hc, zc_hc, z0c_hc, clipped_ids=clipped_by_sp.get("ww_hc")),
        }

        # TE-M1: 3072 vs 8192 vs full_ledger vs raw_role
        b_tm, zb_tm, z0b_tm = score_and_summarize(model, head, tok, device, te_m1, max_seq_len=48000, step_cap=3072, desc="te_m1_3072")
        c_tm, zc_tm, z0c_tm = score_and_summarize(model, head, tok, device, te_m1, max_seq_len=65536, step_cap=8192, desc="te_m1_8192")
        fl_tm, zfl_tm, z0fl_tm = score_and_summarize(model, head, tok, device, te_m1_full_led, max_seq_len=48000, step_cap=3072, desc="te_m1_full_ledger")
        rr_tm, zrr_tm, z0rr_tm = score_and_summarize(model, head, tok, device, te_m1_rr, max_seq_len=48000, step_cap=3072, desc="te_m1_raw_role")

        results["experiments"]["te_m1_trunc_3072_vs_8192"] = {
            "base_3072": b_tm,
            "cf_8192": c_tm,
            "flips": compare_flips(te_m1, zb_tm, z0b_tm, zc_tm, z0c_tm, clipped_ids=clipped_by_sp.get("te_m1")),
        }
        results["experiments"]["te_m1_full_ledger_retention"] = {
            "transform_stats": led_stats,
            "base_unwrapped": b_tm,
            "cf_full_ledger": fl_tm,
            "flips": compare_flips(te_m1, zb_tm, z0b_tm, zfl_tm, z0fl_tm),
        }
        results["experiments"]["te_m1_raw_role_vs_v22_step1_fix"] = {
            "base_v22": b_tm,
            "cf_raw_role": rr_tm,
            "flips": compare_flips(te_m1, zb_tm, z0b_tm, zrr_tm, z0rr_tm),
        }
    else:
        ww_ag = read_jsonl(PREP_V23 / "eval_ww_ag_merged.jsonl")
        ww_ag_rt = read_jsonl(PREP_V23 / "eval_ww_ag_merged_raw_term.jsonl")
        ww_ag_unm = read_jsonl(EVAL_V2 / "ww_ag.jsonl")
        te_cap = read_jsonl(PREP_V23 / "eval_te_cap_v22.jsonl")
        te_cap_reatt, ct_stats = build_te_cap_ct_reattached(te_cap)

        # WW-AG: 3072 vs 8192 + merged vs raw_term vs unmerged
        b_ag, zb_ag, z0b_ag = score_and_summarize(model, head, tok, device, ww_ag, max_seq_len=48000, step_cap=3072, desc="ww_ag_3072")
        c_ag, zc_ag, z0c_ag = score_and_summarize(model, head, tok, device, ww_ag, max_seq_len=65536, step_cap=8192, desc="ww_ag_8192")
        rt_ag, zrt_ag, z0rt_ag = score_and_summarize(model, head, tok, device, ww_ag_rt, max_seq_len=48000, step_cap=3072, desc="ww_ag_raw_term")
        unm_ag, _, _ = score_and_summarize(model, head, tok, device, ww_ag_unm, max_seq_len=48000, step_cap=3072, desc="ww_ag_unmerged")

        results["experiments"]["ww_ag_trunc_3072_vs_8192"] = {
            "base_3072": b_ag,
            "cf_8192": c_ag,
            "flips": compare_flips(ww_ag, zb_ag, z0b_ag, zc_ag, z0c_ag, clipped_ids=clipped_by_sp.get("ww_ag")),
        }
        results["experiments"]["ww_ag_merge_and_term_comparison"] = {
            "merged_v22": b_ag,
            "merged_raw_term": rt_ag,
            "unmerged_eval_v2": unm_ag,
        }

        # TE-Cap: 3072 vs 8192 + Orchestrator CT reattachment to preceding Expert!
        b_tc, zb_tc, z0b_tc = score_and_summarize(model, head, tok, device, te_cap, max_seq_len=48000, step_cap=3072, desc="te_cap_3072")
        c_tc, zc_tc, z0c_tc = score_and_summarize(model, head, tok, device, te_cap, max_seq_len=65536, step_cap=8192, desc="te_cap_8192")
        re_tc, zre_tc, z0re_tc = score_and_summarize(model, head, tok, device, te_cap_reatt, max_seq_len=48000, step_cap=3072, desc="te_cap_ct_reattached")

        results["experiments"]["te_cap_trunc_3072_vs_8192"] = {
            "base_3072": b_tc,
            "cf_8192": c_tc,
            "flips": compare_flips(te_cap, zb_tc, z0b_tc, zc_tc, z0c_tc, clipped_ids=clipped_by_sp.get("te_cap")),
        }
        results["experiments"]["te_cap_orch_ct_reattach_to_expert"] = {
            "transform_stats": ct_stats,
            "base_v22": b_tc,
            "cf_ct_reattached": re_tc,
            "flips": compare_flips(te_cap, zb_tc, z0b_tc, zre_tc, z0re_tc),
        }

    results["elapsed_s"] = round(time.time() - t0, 2)
    out_fp = cf_dir / f"worker_{worker_id}_{label}.json"
    out_fp.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Audit C GPU {worker_id}] Finished {label} in {results['elapsed_s']}s -> {out_fp}", flush=True)


def merge_all() -> None:
    cpu_res = json.loads((AUDIT_DIR / "audit_c_cpu.json").read_text(encoding="utf-8"))
    cf_dir = AUDIT_DIR / "audit_c_gpu_shards"
    gpu_res: dict[str, Any] = {}
    for fp in sorted(cf_dir.glob("worker_*.json")):
        doc = json.loads(fp.read_text(encoding="utf-8"))
        gpu_res[doc["label"]] = doc

    combined = {
        "cpu_analysis": cpu_res,
        "gpu_counterfactuals": gpu_res,
    }
    out_fp = AUDIT_DIR / "audit_c_results.json"
    out_fp.write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Audit C] Merged CPU + {len(gpu_res)} GPU workers -> {out_fp}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--gpu-worker", type=int, default=-1)
    ap.add_argument("--stagger-s", type=float, default=0.0)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.cpu_only:
        run_cpu_part()
    elif args.gpu_worker >= 0:
        run_gpu_worker(args.gpu_worker, args.stagger_s)
    elif args.merge:
        merge_all()
    else:
        raise ValueError("Specify --cpu-only, --gpu-worker N, or --merge")


if __name__ == "__main__":
    main()
