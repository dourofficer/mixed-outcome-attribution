"""DeltaBench v1 loader, paragraph-to-section readout aggregation, and evaluation metrics.

Inputs
    csv_path              path to DeltaBench CSV (`data/deltabench/Deltabench_v1.csv`)
    z_steps               1D float array [N] of per-paragraph validity logits (higher = more valid)
    section_step_ranges   list of (start, end) 0-indexed half-open paragraph ranges per section
    section_err_scores    list of 1D float arrays [M_i] of per-section error scores (higher = error)
    step_err_scores       optional list of 1D float arrays [N_i] of per-paragraph error scores
    pred_section_sets     list of predicted 0-indexed error section sets (for discrete critics)

Outputs
    parse_deltabench_csv                 canonical DeltaBench records from `sections` and `reason_error_section_numbers`
    aggregate_step_logits_to_sections    section-end, within-section min/softmin, and max-prob_drop readouts
    zscore_predict_error_sections        official DeltaBench per-trace Z-score outlier error predictor
    eval_deltabench_set_f1               exact DeltaBench Macro-F1 / Precision / Recall
    eval_deltabench_continuous           unified continuous-scorer evaluation across all domains & slices
    eval_deltabench_discrete             unified discrete-critic evaluation across all domains & slices
    format_deltabench_critic_prompt      DeltaBench section-level critique prompt for reasoning LLMs
    parse_critic_section_output          robust extractor of 0-indexed error section numbers from critic text
"""

from __future__ import annotations

import ast
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.utils.mil_objectives import compute_mil_readouts, softmin_lse_pool
from src.utils.outcome_core import binary_auroc


DOMAINS = ("math", "code", "Physics&Chemistry&Biology", "general")


def parse_deltabench_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Parse DeltaBench v1 CSV using `sections` (non-truncated) and `reason_error_section_numbers`.

    Every section's `content` is split on `\\n\\n` into non-empty paragraphs (`steps`), yielding a
    flat `steps` list plus `section_step_ranges` [(start, end), ...] (0-indexed half-open) so a
    single forward pass at paragraph granularity recovers both paragraph-level and section-level
    boundary hidden states identically.
    """
    csv.field_size_limit(sys.maxsize)
    records: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            raw_secs = ast.literal_eval(row["sections"])
            raw_lab = ast.literal_eval(row["sections_labeled_info"])
            raw_err_secs = ast.literal_eval(row["reason_error_section_numbers"])
            raw_refl_secs = ast.literal_eval(row["reflection_section_numbers"])
            raw_shift_secs = ast.literal_eval(row["stragegy_shift_section_numbers"])

            lab_by_sn: dict[int, dict[str, Any]] = {}
            has_unlabeled_tail = False
            for item in raw_lab:
                try:
                    sn = int(item["section_number"])
                    lab_by_sn[sn] = item
                except Exception:
                    continue
                if str(item.get("reasoning_correctness", "")).strip() == "":
                    has_unlabeled_tail = True

            sections: list[dict[str, Any]] = []
            flat_steps: list[str] = []
            section_step_ranges: list[tuple[int, int]] = []
            # Map 1-indexed original step numbers within each section to flat 0-indexed step indices.
            orig_step_to_flat: dict[tuple[int, int], int] = {}

            for sec_idx, s in enumerate(raw_secs):
                sn = sec_idx + 1
                content = str(s.get("content", "")).strip()
                paras = [p.strip() for p in content.split("\n\n") if p.strip()]
                if not paras:
                    paras = [content if content else "(empty section)"]
                start_flat = len(flat_steps)
                flat_steps.extend(paras)
                end_flat = len(flat_steps)
                section_step_ranges.append((start_flat, end_flat))

                orig_start = int(s.get("start", start_flat + 1))
                orig_end = int(s.get("end", orig_start + len(paras) - 1))
                if orig_end - orig_start + 1 == len(paras):
                    for k in range(len(paras)):
                        orig_step_to_flat[(sn, orig_start + k)] = start_flat + k

                sections.append(
                    {
                        "section_number": sn,
                        "start_step_orig": orig_start,
                        "end_step_orig": orig_end,
                        "description": str(s.get("description", "")),
                        "content": content,
                    }
                )

            num_secs = len(sections)
            err_sec_0 = sorted({int(x) - 1 for x in raw_err_secs if 1 <= int(x) <= num_secs})
            refl_sec_0 = sorted({int(x) - 1 for x in raw_refl_secs if 1 <= int(x) <= num_secs})
            shift_sec_0 = sorted({int(x) - 1 for x in raw_shift_secs if 1 <= int(x) <= num_secs})

            first_err_sec = err_sec_0[0] if err_sec_0 else -1
            first_err_step = -1
            if first_err_sec >= 0:
                sn = first_err_sec + 1
                item = lab_by_sn.get(sn, {})
                es_raw = str(item.get("error_step", "")).strip()
                if es_raw.isdigit():
                    es_int = int(es_raw)
                    sec_info = sections[first_err_sec]
                    if sec_info["start_step_orig"] <= es_int <= sec_info["end_step_orig"]:
                        mapped = orig_step_to_flat.get((sn, es_int))
                        if mapped is not None and 0 <= mapped < len(flat_steps):
                            first_err_step = mapped

            records.append(
                {
                    "id": str(row["id"]),
                    "origin": str(row["origin"]),
                    "domain": str(row["task_l1"]),
                    "task_l2": str(row["task_l2"]),
                    "prompt": str(row["question"]),
                    "answer": str(row["answer"]),
                    "outcome_y": 0,  # All 1,236 DeltaBench v1 traces have final_correct == 0
                    "sections": sections,
                    "steps": flat_steps,
                    "section_step_ranges": section_step_ranges,
                    "num_sections": num_secs,
                    "num_steps": len(flat_steps),
                    "error_sections": err_sec_0,
                    "first_error_section": first_err_sec,
                    "first_error_step": first_err_step,
                    "reflection_sections": refl_sec_0,
                    "strategy_shift_sections": shift_sec_0,
                    "has_reflection": len(refl_sec_0) > 0,
                    "has_strategy_shift": len(shift_sec_0) > 0,
                    "has_unlabeled_tail": has_unlabeled_tail,
                }
            )
    return records


def save_jsonl(records: Sequence[dict[str, Any]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def aggregate_step_logits_to_sections(
    z_steps: Sequence[float] | np.ndarray,
    section_step_ranges: Sequence[Sequence[int]],
    *,
    kappa: float = 1.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Aggregate per-paragraph validity logits z_steps into section-level & step-level error readouts.

    Returns a dict with:
      - `step`:    per-paragraph error scores from `compute_mil_readouts(z_steps)`
                   (`prob_drop`, `neg_logit`, `first_error_post`, `logit_drop`)
      - `section`: per-section error scores (higher = more likely error), offering both:
          * `pool_max_prob_drop`:     max paragraph `prob_drop` inside each section
          * `pool_neg_min_z`:         `-min(z_steps[s:e])` inside each section (exact hard-min)
          * `pool_neg_softmin_z`:     `-SoftMin_kappa(z_steps[s:e])` inside each section
          * `pool_max_fep`:           max paragraph `first_error_post` inside each section
          * `sec_end_prob_drop`:      `prob_drop` computed on section-end logits `z_steps[e-1]`
          * `sec_end_neg_logit`:      `-z_steps[e-1]` at each section's final paragraph
          * `sec_end_fep`:            `first_error_post` on section-end logits `z_steps[e-1]`
          * `sec_min_prob_drop`:      `prob_drop` computed on `sec_min_z[0..M-1]`
          * `sec_softmin_prob_drop`:  `prob_drop` computed on `sec_softmin_z[0..M-1]`
    """
    z_arr = np.asarray(z_steps, dtype=np.float64)
    n_steps = int(z_arr.shape[0])
    step_readouts = compute_mil_readouts({"validity_logits": z_arr})

    m_secs = len(section_step_ranges)
    sec_end_z = np.zeros(m_secs, dtype=np.float64)
    sec_min_z = np.zeros(m_secs, dtype=np.float64)
    sec_softmin_z = np.zeros(m_secs, dtype=np.float64)
    pool_max_pd = np.zeros(m_secs, dtype=np.float64)
    pool_max_fep = np.zeros(m_secs, dtype=np.float64)

    for j, (s_raw, e_raw) in enumerate(section_step_ranges):
        s = min(max(0, int(s_raw)), max(0, n_steps - 1))
        e = min(max(s + 1, int(e_raw)), n_steps)
        seg_z = z_arr[s:e]
        sec_end_z[j] = float(seg_z[-1])
        sec_min_z[j] = float(np.min(seg_z))
        sec_softmin_z[j] = float(softmin_lse_pool(torch.tensor(seg_z, dtype=torch.float32), kappa=kappa).item())
        pool_max_pd[j] = float(np.max(step_readouts["prob_drop"][s:e]))
        pool_max_fep[j] = float(np.max(step_readouts["first_error_post"][s:e]))

    end_readouts = compute_mil_readouts({"validity_logits": sec_end_z})
    min_readouts = compute_mil_readouts({"validity_logits": sec_min_z})
    sm_readouts = compute_mil_readouts({"validity_logits": sec_softmin_z})

    section_readouts = {
        "pool_max_prob_drop": pool_max_pd,
        "pool_neg_min_z": -sec_min_z,
        "pool_neg_softmin_z": -sec_softmin_z,
        "pool_max_fep": pool_max_fep,
        "sec_end_prob_drop": end_readouts["prob_drop"],
        "sec_end_neg_logit": end_readouts["neg_logit"],
        "sec_end_fep": end_readouts["first_error_post"],
        "sec_min_prob_drop": min_readouts["prob_drop"],
        "sec_softmin_prob_drop": sm_readouts["prob_drop"],
    }
    return {"step": step_readouts, "section": section_readouts}


def zscore_predict_error_sections(
    error_scores: Sequence[float] | np.ndarray,
    z_thresh: float = 1.0,
) -> list[int]:
    """Official DeltaBench Z-score outlier rule for continuous error scores (higher = more likely error).

    Flags every section j with error_score[j] > mean + z_thresh * std (exact equivalent of
    correctness_score[j] < mean - z_thresh * std when error_score = -correctness_score).
    """
    arr = np.asarray(error_scores, dtype=np.float64)
    if arr.size == 0:
        return []
    mu = float(np.mean(arr))
    sigma = float(np.std(arr))
    if not math.isfinite(sigma) or sigma <= 1e-12:
        return []
    thr = mu + float(z_thresh) * sigma
    return [int(i) for i, val in enumerate(arr) if math.isfinite(float(val)) and float(val) > thr]


def eval_deltabench_set_f1(
    pred_sets: Sequence[Sequence[int] | set[int]],
    true_sets: Sequence[Sequence[int] | set[int]],
) -> dict[str, float]:
    """Exact DeltaBench `evaluation.py` per-trace Precision, Recall, and Macro-F1."""
    if len(pred_sets) != len(true_sets):
        raise ValueError(f"Length mismatch: {len(pred_sets)} vs {len(true_sets)}")
    if len(pred_sets) == 0:
        return {"macro_precision": float("nan"), "macro_recall": float("nan"), "macro_f1": float("nan"), "n": 0}

    precs, recs, f1s = [], [], []
    n_empty_pred = 0
    for p_raw, t_raw in zip(pred_sets, true_sets):
        p = set(int(x) for x in p_raw)
        t = set(int(x) for x in t_raw)
        if not p:
            n_empty_pred += 1
        tp = len(p & t)
        fp = len(p - t)
        fn = len(t - p)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    return {
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "macro_f1": float(np.mean(f1s)),
        "empty_pred_rate": float(n_empty_pred / len(pred_sets)),
        "n": int(len(pred_sets)),
    }


def _rank_topk(scores: np.ndarray, k: int) -> list[int]:
    if scores.size == 0:
        return []
    # Stable descending sort so ties break toward earlier indices (conservative, deterministic).
    order = np.argsort(-scores, kind="mergesort")
    return [int(i) for i in order[: min(k, scores.size)]]


def _eval_subset_continuous(
    records: Sequence[dict[str, Any]],
    sec_scores_list: Sequence[np.ndarray],
    step_scores_list: Sequence[np.ndarray] | None,
    indices: Sequence[int],
    z_thresh: float,
) -> dict[str, Any]:
    all_pred_sets: list[list[int]] = []
    all_true_sets: list[list[int]] = []
    err_pred_sets: list[list[int]] = []
    err_true_sets: list[list[int]] = []

    sec_at_1: list[float] = []
    sec_hit_1: list[float] = []
    sec_at_3: list[float] = []
    sec_aurocs: list[float] = []
    pred_rel_pos: list[float] = []
    true_rel_pos: list[float] = []

    step_at_1: list[float] = []
    step_at_3: list[float] = []
    step_aurocs: list[float] = []

    for idx in indices:
        rec = records[idx]
        s_scores = np.asarray(sec_scores_list[idx], dtype=np.float64)
        t_secs = list(rec["error_sections"])
        p_secs = zscore_predict_error_sections(s_scores, z_thresh=z_thresh)
        all_pred_sets.append(p_secs)
        all_true_sets.append(t_secs)

        if t_secs and s_scores.size > 0:
            err_pred_sets.append(p_secs)
            err_true_sets.append(t_secs)
            top3 = _rank_topk(s_scores, 3)
            top1 = top3[0]
            first_err = int(rec["first_error_section"])
            sec_at_1.append(1.0 if top1 == first_err else 0.0)
            sec_hit_1.append(1.0 if top1 in t_secs else 0.0)
            sec_at_3.append(1.0 if first_err in top3 else 0.0)
            denom = max(1, s_scores.size - 1)
            pred_rel_pos.append(top1 / denom)
            true_rel_pos.append(first_err / denom)

            if len(t_secs) < s_scores.size:
                y_sec = np.zeros(s_scores.size, dtype=np.int64)
                for e_idx in t_secs:
                    if 0 <= e_idx < s_scores.size:
                        y_sec[e_idx] = 1
                if y_sec.sum() > 0 and y_sec.sum() < y_sec.size:
                    au = binary_auroc(y_sec, s_scores)
                    if math.isfinite(au):
                        sec_aurocs.append(au)

        if step_scores_list is not None:
            fes = int(rec.get("first_error_step", -1))
            st_scores = np.asarray(step_scores_list[idx], dtype=np.float64)
            if fes >= 0 and fes < st_scores.size and st_scores.size > 1:
                st_top3 = _rank_topk(st_scores, 3)
                step_at_1.append(1.0 if st_top3[0] == fes else 0.0)
                step_at_3.append(1.0 if fes in st_top3 else 0.0)
                y_st = np.zeros(st_scores.size, dtype=np.int64)
                y_st[fes] = 1
                au_st = binary_auroc(y_st, st_scores)
                if math.isfinite(au_st):
                    step_aurocs.append(au_st)

    f1_all = eval_deltabench_set_f1(all_pred_sets, all_true_sets)
    f1_err = eval_deltabench_set_f1(err_pred_sets, err_true_sets)
    out: dict[str, Any] = {
        "n_total": len(indices),
        "n_error_traces": len(sec_at_1),
        "section_macro_f1": f1_err["macro_f1"],
        "section_macro_precision": f1_err["macro_precision"],
        "section_macro_recall": f1_err["macro_recall"],
        "section_macro_f1_all1236": f1_all["macro_f1"],
        "empty_pred_rate": f1_err["empty_pred_rate"],
        "section_at_1": float(np.mean(sec_at_1)) if sec_at_1 else float("nan"),
        "section_hit_at_1": float(np.mean(sec_hit_1)) if sec_hit_1 else float("nan"),
        "section_at_3": float(np.mean(sec_at_3)) if sec_at_3 else float("nan"),
        "section_auroc": float(np.mean(sec_aurocs)) if sec_aurocs else float("nan"),
        "pred_rel_pos": float(np.mean(pred_rel_pos)) if pred_rel_pos else float("nan"),
        "true_rel_pos": float(np.mean(true_rel_pos)) if true_rel_pos else float("nan"),
        "rel_pos_bias": (
            float(np.mean(pred_rel_pos) - np.mean(true_rel_pos)) if pred_rel_pos else float("nan")
        ),
    }
    if step_scores_list is not None:
        out["n_clean_step_traces"] = len(step_at_1)
        out["step_at_1"] = float(np.mean(step_at_1)) if step_at_1 else float("nan")
        out["step_at_3"] = float(np.mean(step_at_3)) if step_at_3 else float("nan")
        out["step_auroc"] = float(np.mean(step_aurocs)) if step_aurocs else float("nan")
    return out


def _build_slice_indices(records: Sequence[dict[str, Any]]) -> dict[str, list[int]]:
    slices: dict[str, list[int]] = {"overall": list(range(len(records)))}
    for dom in DOMAINS:
        slices[dom] = [i for i, r in enumerate(records) if r["domain"] == dom]
    slices["has_reflection"] = [i for i, r in enumerate(records) if r.get("has_reflection")]
    slices["no_reflection"] = [i for i, r in enumerate(records) if not r.get("has_reflection")]
    slices["has_strategy_shift"] = [i for i, r in enumerate(records) if r.get("has_strategy_shift")]
    slices["single_error"] = [i for i, r in enumerate(records) if len(r["error_sections"]) == 1]
    slices["multi_error"] = [i for i, r in enumerate(records) if len(r["error_sections"]) >= 2]
    return slices


def eval_deltabench_continuous(
    records: Sequence[dict[str, Any]],
    section_err_scores: Sequence[Sequence[float] | np.ndarray],
    step_err_scores: Sequence[Sequence[float] | np.ndarray] | None = None,
    *,
    z_thresh: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Evaluate continuous section (and optional paragraph) error scores across all DeltaBench slices."""
    sec_arrays = [np.asarray(x, dtype=np.float64) for x in section_err_scores]
    step_arrays = [np.asarray(x, dtype=np.float64) for x in step_err_scores] if step_err_scores is not None else None
    slice_map = _build_slice_indices(records)
    return {
        name: _eval_subset_continuous(records, sec_arrays, step_arrays, idxs, z_thresh=z_thresh)
        for name, idxs in slice_map.items()
        if idxs
    }


def eval_deltabench_discrete(
    records: Sequence[dict[str, Any]],
    pred_section_sets: Sequence[Sequence[int] | set[int]],
    pred_first_sections: Sequence[int | None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate discrete section-set predictions (e.g. generative reasoning critics) across all slices."""
    slice_map = _build_slice_indices(records)
    results: dict[str, dict[str, Any]] = {}
    for name, idxs in slice_map.items():
        if not idxs:
            continue
        all_p, all_t = [], []
        err_p, err_t = [], []
        sec_at_1, sec_hit_1 = [], []
        pred_rel_pos, true_rel_pos = [], []
        for idx in idxs:
            rec = records[idx]
            p_set = sorted({int(x) for x in pred_section_sets[idx] if 0 <= int(x) < rec["num_sections"]})
            t_set = list(rec["error_sections"])
            all_p.append(p_set)
            all_t.append(t_set)
            if t_set:
                err_p.append(p_set)
                err_t.append(t_set)
                first_pred = None
                if pred_first_sections is not None and pred_first_sections[idx] is not None:
                    fp_val = int(pred_first_sections[idx])
                    if 0 <= fp_val < rec["num_sections"]:
                        first_pred = fp_val
                if first_pred is None and p_set:
                    first_pred = p_set[0]
                first_err = int(rec["first_error_section"])
                sec_at_1.append(1.0 if first_pred == first_err else 0.0)
                sec_hit_1.append(1.0 if (first_pred is not None and first_pred in t_set) else 0.0)
                denom = max(1, rec["num_sections"] - 1)
                if first_pred is not None:
                    pred_rel_pos.append(first_pred / denom)
                true_rel_pos.append(first_err / denom)
        f1_all = eval_deltabench_set_f1(all_p, all_t)
        f1_err = eval_deltabench_set_f1(err_p, err_t)
        results[name] = {
            "n_total": len(idxs),
            "n_error_traces": len(sec_at_1),
            "section_macro_f1": f1_err["macro_f1"],
            "section_macro_precision": f1_err["macro_precision"],
            "section_macro_recall": f1_err["macro_recall"],
            "section_macro_f1_all1236": f1_all["macro_f1"],
            "empty_pred_rate": f1_err["empty_pred_rate"],
            "section_at_1": float(np.mean(sec_at_1)) if sec_at_1 else float("nan"),
            "section_hit_at_1": float(np.mean(sec_hit_1)) if sec_hit_1 else float("nan"),
            "pred_rel_pos": float(np.mean(pred_rel_pos)) if pred_rel_pos else float("nan"),
            "true_rel_pos": float(np.mean(true_rel_pos)) if true_rel_pos else float("nan"),
            "rel_pos_bias": (
                float(np.mean(pred_rel_pos) - np.mean(true_rel_pos)) if pred_rel_pos else float("nan")
            ),
        }
    return results


def format_deltabench_critic_prompt(rec: dict[str, Any]) -> str:
    """Format a DeltaBench trace at section granularity for generative reasoning critics."""
    sec_blocks = []
    for s in rec["sections"]:
        sec_blocks.append(f"[Section {s['section_number']}]\n{s['content']}")
    joined = "\n\n".join(sec_blocks)
    return (
        "You are an expert verifier auditing a long chain-of-thought reasoning trace that has been "
        "segmented into numbered sections ([Section 1], [Section 2], ...).\n\n"
        "Carefully examine the problem and each section of the reasoning trace. Identify ALL sections "
        "that contain a factual, mathematical, coding, or logical error (do not flag sections that "
        "only explore or reflect accurately without making an error).\n\n"
        f"### Problem\n{rec['prompt'].strip()}\n\n"
        f"### Reasoning Trace ({rec['num_sections']} sections)\n{joined}\n\n"
        "### Output Format\n"
        "After your analysis, end your response with a single line in the exact JSON format:\n"
        "```json\n"
        '{"error_sections": [list of 1-indexed error section numbers, sorted ascending], "first_error_section": <earliest 1-indexed error section number or null>}\n'
        "```"
    )


def parse_critic_section_output(text: str, num_sections: int) -> tuple[list[int], int | None]:
    """Parse 0-indexed error section list and optional earliest error section from critic output."""
    if not text:
        return [], None
    # Strip thinking block if present so we parse the final verdict first.
    tail = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()

    # 1. Try JSON object containing "error_sections"
    json_matches = re.findall(r"\{[^{}]*\"error_sections\"[^{}]*\}", tail, flags=re.DOTALL)
    if json_matches:
        try:
            obj = json.loads(json_matches[-1])
            raw_list = obj.get("error_sections", [])
            secs_0 = sorted({int(x) - 1 for x in raw_list if isinstance(x, (int, float, str)) and str(x).isdigit() and 1 <= int(x) <= num_sections})
            first_raw = obj.get("first_error_section")
            first_0 = None
            if isinstance(first_raw, (int, float, str)) and str(first_raw).isdigit():
                fv = int(first_raw) - 1
                if 0 <= fv < num_sections:
                    first_0 = fv
            if first_0 is None and secs_0:
                first_0 = secs_0[0]
            return secs_0, first_0
        except Exception:
            pass

    # 2. Fallback: look for "error_sections: [1, 3]" or "Section 7" patterns near the end.
    m_list = re.search(r"error[_\s]+sections?\s*[:=]\s*\[([^\]]*)\]", tail, flags=re.IGNORECASE)
    if m_list:
        nums = [int(x) - 1 for x in re.findall(r"\d+", m_list.group(1)) if 1 <= int(x) <= num_sections]
        secs_0 = sorted(set(nums))
        return secs_0, (secs_0[0] if secs_0 else None)

    m_secs = re.findall(r"\bSection\s+(\d+)\b", tail[-400:], flags=re.IGNORECASE)
    if m_secs:
        nums = [int(x) - 1 for x in m_secs if 1 <= int(x) <= num_sections]
        secs_0 = sorted(set(nums))
        return secs_0, (secs_0[0] if secs_0 else None)

    return [], None
