"""Two-stage outcome-only MIL Top-5 shortlist + same-backbone Qwen3.5-9B zero-shot root-cause reranker.

Inputs
    config.resolved.yaml    Experiment config naming model setup (Qwen/Qwen3.5-9B), eval JSONLs, and arms
                            (zeroshot_full_critic baseline and mil_top5_rerank arms over saved MIL score JSONLs).

Outputs
    <out_dir>/<arm>/predictions_<split>.jsonl   Per-trace resumable predictions, raw LLM output, MIL shortlist,
                                                parse status, and hit flags.
    <out_dir>/<arm>/arm_results.json            Complete metrics (MIL-only vs Reranked Top-1/3/5, within-1/2,
                                                conditional accuracy inside Top-5, override wins/losses,
                                                pooled TE-M1, MP-Bench maj>=2 & union, 4-bucket ceiling slices).
    <out_dir>/results.json & summary.md         Cross-arm comparison table written by --eval-only or --arm all.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c009_agentic_mil_v2.mil_top5_reranker.ceiling_buckets import (
    BUCKET_ORDER,
    load_ceiling_buckets,
    summarize_by_bucket,
)
from src.utils.mil_train_eval import patch_triton_hopper_workaround


EVAL_SPLITS = (
    "who_and_when_hc",
    "traceelephant_m1_gaia",
    "traceelephant_m1_ab",
    "mp_bench_m1_gaia",
)

SYSTEM_PROMPT = (
    "You are an expert debugger of multi-agent AI trajectories. "
    "Each trajectory failed to solve the user's task. "
    "Your job is to pinpoint the single EARLIEST DECISIVE MISTAKE step that derailed the trajectory and caused the task failure—not downstream symptoms, repeated loops, or later final-answer guesses caused by an earlier mistake. "
    "Follow the exact output format requested."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_next_speaker_step(step: dict[str, Any]) -> bool:
    txt = (step.get("content") or "").strip()
    return txt.startswith("Next speaker ") and len(txt) < 80


def canon_role(step: dict[str, Any]) -> str:
    ag = str(step.get("canonical_agent") or step.get("agent") or "Other")
    if ag.startswith("Orchestrator"):
        return "Orchestrator"
    if ag in ("Assistant", "Coder"):
        return "Coder"
    return ag


def compute_readout_vector(
    step_logits: list[float],
    scoreable_mask: list[bool],
    steps: list[dict[str, Any]],
    readout: str,
    *,
    exclude_next_speaker: bool = False,
) -> tuple[list[int], np.ndarray]:
    """Compute per-step failure scores over scoreable steps under a chosen readout."""
    idx = [
        i
        for i, m in enumerate(scoreable_mask)
        if bool(m) and (not exclude_next_speaker or not is_next_speaker_step(steps[i]))
    ]
    if not idx:
        return [], np.zeros((0,), dtype=np.float64)

    z = np.asarray([float(step_logits[i]) for i in idx], dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    roles = [canon_role(steps[i]) for i in idx]

    if readout == "logit_drop":
        out = np.empty_like(z)
        out[0] = -z[0]
        if len(z) > 1:
            out[1:] = z[:-1] - z[1:]
        return idx, out

    if readout == "prob_drop":
        out = np.empty_like(p)
        out[0] = 1.0 - p[0]
        if len(p) > 1:
            out[1:] = p[:-1] - p[1:]
        return idx, out

    if readout == "neg_logit":
        return idx, -z

    if readout == "same_role_drop":
        out = np.empty_like(z)
        last_by_role: dict[str, float] = {}
        for j, rl in enumerate(roles):
            if rl in last_by_role:
                out[j] = last_by_role[rl] - z[j]
            else:
                out[j] = (z[j - 1] - z[j]) if j > 0 else -z[j]
            last_by_role[rl] = z[j]
        return idx, out

    if readout == "runmax_drop":
        out = np.empty_like(z)
        rmax = z[0]
        out[0] = -z[0]
        for j in range(1, len(z)):
            out[j] = rmax - z[j]
            if z[j] > rmax:
                rmax = z[j]
        return idx, out

    if readout == "first_error_post":
        out = np.empty_like(p)
        surv = 1.0
        for j in range(len(p)):
            err_j = 1.0 - p[j]
            out[j] = surv * err_j
            surv *= p[j]
        return idx, out

    if readout == "first_thresh_05":
        below = np.flatnonzero(p < 0.5)
        out = np.full_like(p, -1e6)
        if len(below) > 0:
            first_j = int(below[0])
            for k, j in enumerate(below):
                out[j] = 1e3 - float(k)
            for j in range(len(p)):
                if out[j] < -1e5:
                    out[j] = -p[j]
        else:
            out = -z
        return idx, out

    raise ValueError(f"Unsupported readout: {readout}")


def rank_mil_candidates(
    raw_row: dict[str, Any],
    source_rows: list[tuple[dict[str, Any], float, str]],
    *,
    exclude_next_speaker: bool = False,
) -> tuple[list[int], dict[int, float]]:
    """Combine one or more MIL score rows into a ranked list of original step indices.

    Each item in source_rows is (score_row, weight, readout_name).
    When len(source_rows) == 1, raw readout values are used directly (exact order preservation).
    When len(source_rows) > 1, each source's readout vector is per-trace z-normalized before weighted averaging
    so checkpoints/models with different logit scales combine cleanly.
    """
    steps = raw_row["steps"]
    if not source_rows:
        raise ValueError("source_rows must be non-empty")

    if len(source_rows) == 1:
        srow, _w, ro = source_rows[0]
        idx, scores = compute_readout_vector(
            srow["step_logits"],
            srow["scoreable_mask"],
            steps,
            ro,
            exclude_next_speaker=exclude_next_speaker,
        )
        order = [int(idx[j]) for j in np.argsort(-scores, kind="mergesort")]
        score_map = {int(idx[j]): float(scores[j]) for j in range(len(idx))}
        return order, score_map

    # Multi-source ensemble over shared valid indices
    common_idx: list[int] | None = None
    per_source: list[tuple[dict[int, float], float]] = []
    for srow, w, ro in source_rows:
        idx, scores = compute_readout_vector(
            srow["step_logits"],
            srow["scoreable_mask"],
            steps,
            ro,
            exclude_next_speaker=exclude_next_speaker,
        )
        if common_idx is None:
            common_idx = list(idx)
        else:
            s = set(idx)
            common_idx = [i for i in common_idx if i in s]
        mu = float(np.mean(scores)) if len(scores) else 0.0
        sd = float(np.std(scores)) if len(scores) else 1.0
        sd = sd if sd > 1e-6 else 1.0
        zmap = {int(idx[j]): float((scores[j] - mu) / sd) for j in range(len(idx))}
        per_source.append((zmap, float(w)))

    assert common_idx is not None
    w_sum = sum(w for _, w in per_source) or 1.0
    ens_scores = np.asarray(
        [sum(w * zmap[i] for zmap, w in per_source) / w_sum for i in common_idx],
        dtype=np.float64,
    )
    order = [int(common_idx[j]) for j in np.argsort(-ens_scores, kind="mergesort")]
    score_map = {int(common_idx[j]): float(ens_scores[j]) for j in range(len(common_idx))}
    return order, score_map


def truncate_head_tail(text: str, max_chars: int) -> str:
    """Keep head (65%) and tail (35%) of long step content so errors at either end remain visible."""
    cleaned = re.sub(r"\s+\n", "\n", (text or "").strip())
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    if max_chars < 40:
        return cleaned[:max_chars]
    head = int(max_chars * 0.65)
    tail = max_chars - head - 18
    if tail < 10:
        return cleaned[: max_chars - 3] + "..."
    return f"{cleaned[:head]}\n[...truncated...]\n{cleaned[-tail:]}"


def build_rerank_messages(
    raw_row: dict[str, Any],
    *,
    mode: str,
    scoreable_indices: list[int],
    candidate_indices_ranked: list[int] | None = None,
    strip_next_speaker: bool = False,
    show_mil_order: bool = False,
    max_total_chars: int = 56000,
    cand_char_cap: int = 1400,
    other_char_cap: int = 500,
) -> list[dict[str, str]]:
    """Render a compact, zero-leakage chat prompt for Qwen3.5-9B."""
    steps = raw_row["steps"]
    prompt_text = truncate_head_tail(str(raw_row.get("prompt") or raw_row.get("question_raw") or ""), 2000)

    cand_set = set(candidate_indices_ranked or [])
    cand_chrono = sorted(cand_set)

    # Select displayed steps (preserving exact original indices!)
    display_indices: list[int] = []
    for i, st in enumerate(steps):
        if strip_next_speaker and is_next_speaker_step(st) and i not in cand_set:
            continue
        display_indices.append(i)

    # Adapt non-candidate char cap cleanly if trajectory is very long, keeping candidate steps generous
    n_cands = len(cand_set)
    n_others = max(1, len(display_indices) - n_cands)
    if mode == "mil_top5_rerank":
        avail_for_others = max(n_others * 140, max_total_chars - n_cands * cand_char_cap - 4000)
        eff_other_cap = min(other_char_cap, max(140, avail_for_others // n_others))
        eff_cand_cap = cand_char_cap
        if n_cands * eff_cand_cap + n_others * eff_other_cap > max_total_chars:
            scale = max(0.35, (max_total_chars - 3000) / max(1, n_cands * eff_cand_cap + n_others * eff_other_cap))
            eff_cand_cap = max(350, int(eff_cand_cap * scale))
            eff_other_cap = max(100, int(eff_other_cap * scale))
    else:
        # zeroshot_full_critic: uniform budget across all displayed steps
        avail = max(len(display_indices) * 160, max_total_chars - 3500)
        eff_other_cap = min(750, max(160, avail // max(1, len(display_indices))))
        eff_cand_cap = eff_other_cap

    traj_lines: list[str] = []
    for i in display_indices:
        st = steps[i]
        agent = str(st.get("agent") or st.get("canonical_agent") or "Agent")
        cap = eff_cand_cap if i in cand_set else eff_other_cap
        body = truncate_head_tail(str(st.get("content") or ""), cap)
        tag = " [CANDIDATE]" if (mode == "mil_top5_rerank" and i in cand_set) else ""
        traj_lines.append(f"[Step {i}]{tag} ({agent}):\n{body}")

    traj_block = "\n\n".join(traj_lines)

    if mode == "mil_top5_rerank":
        assert candidate_indices_ranked is not None and len(candidate_indices_ranked) > 0
        if show_mil_order:
            cand_desc = ", ".join(f"Step {c} (detector rank #{r + 1})" for r, c in enumerate(candidate_indices_ranked))
        else:
            cand_desc = ", ".join(f"Step {c}" for c in cand_chrono)

        cand_summaries = []
        for c in cand_chrono:
            st = steps[c]
            agent = str(st.get("agent") or st.get("canonical_agent") or "Agent")
            snippet = truncate_head_tail(str(st.get("content") or ""), 600)
            cand_summaries.append(f"- Step {c} ({agent}): {snippet}")
        cand_summary_block = "\n".join(cand_summaries)

        user_content = (
            f"### Task\n{prompt_text}\n\n"
            f"### Failed Multi-Agent Trajectory\n{traj_block}\n\n"
            f"### Candidate Mistake Steps\n"
            f"A learned outcome-only detector shortlisted these {len(cand_chrono)} candidate steps: {cand_desc}.\n\n"
            f"Quick review of the {len(cand_chrono)} candidates:\n{cand_summary_block}\n\n"
            f"### Instructions\n"
            f"1. Carefully trace where the trajectory FIRST went decisively wrong (e.g., bad search query or missing constraint, wrong tool/page/file action, buggy code or wrong calculation, hallucinated/unverified claim, premature conclusion/replan, or unrecovered tool error that derailed subsequent steps).\n"
            f"2. Prefer the EARLIEST decisive root-cause step among the candidates rather than a later downstream symptom or final wrong answer.\n"
            f"3. You MUST select exactly ONE step index strictly from this candidate list: {cand_chrono}.\n"
            f"4. Respond with 2-4 concise sentences of analysis followed on the final line by:\n"
            f"FINAL_STEP: <integer from {cand_chrono}>"
        )
    elif mode == "zeroshot_full_critic":
        valid_str = f"[{scoreable_indices[0]}..{scoreable_indices[-1]}]" if scoreable_indices else "[]"
        user_content = (
            f"### Task\n{prompt_text}\n\n"
            f"### Failed Multi-Agent Trajectory\n{traj_block}\n\n"
            f"### Instructions\n"
            f"1. Carefully inspect the trajectory and identify the single EARLIEST DECISIVE MISTAKE step that caused the task to fail (e.g., bad search query or missing constraint, wrong tool/page/file action, buggy code or wrong calculation, hallucinated/unverified claim, premature conclusion/replan, or unrecovered tool error).\n"
            f"2. Prefer the EARLIEST root-cause step rather than a later downstream symptom or final wrong answer. Avoid selecting purely procedural routing turns unless no substantive mistake exists.\n"
            f"3. Valid scoreable step indices are: {scoreable_indices} (range {valid_str}).\n"
            f"4. Respond with 2-4 concise sentences of analysis followed on the final line by:\n"
            f"FINAL_STEP: <integer step index>"
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_final_step(
    raw_output: str,
    *,
    allowed_indices: list[int],
    fallback_step: int,
    strict_candidates: bool,
) -> tuple[int, str, int | None]:
    """Parse integer step index from model output with deterministic fallback.

    Returns (chosen_step, parse_status, raw_extracted_int).
    """
    text = (raw_output or "").strip()
    allowed_set = set(allowed_indices)

    # Priority 1: explicit FINAL_STEP marker (last occurrence wins if model self-corrects)
    matches = re.findall(r"FINAL[_\s-]*STEP\s*[:=\-]\s*\**\s*(?:Step\s*)?(\d+)", text, flags=re.IGNORECASE)
    extracted: int | None = int(matches[-1]) if matches else None

    # Priority 2: trailing "Step <int>" on last non-empty line
    if extracted is None:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            m = re.search(r"(?:step\s*|answer\s*[:=]\s*)(\d+)\b", lines[-1], flags=re.IGNORECASE)
            if m:
                extracted = int(m.group(1))
            else:
                nums = re.findall(r"\b(\d+)\b", lines[-1])
                if len(nums) == 1:
                    extracted = int(nums[0])

    if extracted is None:
        return int(fallback_step), "unparseable_fallback", None

    if extracted in allowed_set:
        return int(extracted), ("exact_in_candidates" if strict_candidates else "exact_scoreable"), extracted

    if strict_candidates:
        return int(fallback_step), "out_of_candidates_fallback", extracted

    # For zeroshot_full_critic: snap to nearest valid scoreable step if extracted is slightly off (e.g. off-by-1)
    if allowed_indices:
        nearest = min(allowed_indices, key=lambda s: (abs(s - extracted), s))
        return int(nearest), "snapped_nearest_scoreable", extracted
    return int(fallback_step), "unparseable_fallback", extracted


def eval_predictions_list(
    preds: list[dict[str, Any]],
    *,
    target_key: str = "target_steps",
) -> dict[str, Any]:
    """Compute exact Top-1/Top-3/Top-5, within-1/2, conditional-in-Top-5, override stats, and parse rates."""
    rows = [p for p in preds if p.get(target_key)]
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def _hit_k(ranking: list[int], targets: set[int], k: int) -> int:
        return int(any(s in targets for s in ranking[:k]))

    def _hit_win(pred1: int, targets: set[int], w: int) -> int:
        return int(min(abs(pred1 - t) for t in targets) <= w)

    top1 = sum(_hit_k(r["reranked_order"], set(r[target_key]), 1) for r in rows)
    top3 = sum(_hit_k(r["reranked_order"], set(r[target_key]), 3) for r in rows)
    top5 = sum(_hit_k(r["reranked_order"], set(r[target_key]), 5) for r in rows)
    w1 = sum(_hit_win(r["pred_step"], set(r[target_key]), 1) for r in rows)
    w2 = sum(_hit_win(r["pred_step"], set(r[target_key]), 2) for r in rows)

    mil_top1 = sum(_hit_k(r["mil_order"], set(r[target_key]), 1) for r in rows if r.get("mil_order"))
    mil_top3 = sum(_hit_k(r["mil_order"], set(r[target_key]), 3) for r in rows if r.get("mil_order"))
    mil_top5 = sum(_hit_k(r["mil_order"], set(r[target_key]), 5) for r in rows if r.get("mil_order"))
    mil_w1 = sum(_hit_win(r["mil_order"][0], set(r[target_key]), 1) for r in rows if r.get("mil_order"))

    in_top5_n = 0
    in_top5_hits = 0
    override_n = 0
    override_wins = 0
    override_losses = 0
    override_neutral = 0
    parse_counts = Counter(str(r.get("parse_status", "unknown")) for r in rows)

    for r in rows:
        tset = set(r[target_key])
        mil_ord = r.get("mil_order") or []
        if mil_ord:
            cands = set(r.get("candidates_ranked") or mil_ord[:5])
            if any(t in cands for t in tset):
                in_top5_n += 1
                if r["pred_step"] in tset:
                    in_top5_hits += 1
            mil1 = mil_ord[0]
            if r["pred_step"] != mil1:
                override_n += 1
                new_hit = r["pred_step"] in tset
                old_hit = mil1 in tset
                if new_hit and not old_hit:
                    override_wins += 1
                elif old_hit and not new_hit:
                    override_losses += 1
                else:
                    override_neutral += 1

    has_mil = any(bool(r.get("mil_order")) for r in rows)
    out: dict[str, Any] = {
        "n": n,
        "top1": float(top1 / n),
        "top1_hits": int(top1),
        "top3": float(top3 / n),
        "top5": float(top5 / n),
        "within_1": float(w1 / n),
        "within_2": float(w2 / n),
        "parse_counts": dict(parse_counts),
    }
    if has_mil:
        out.update(
            {
                "mil_top1": float(mil_top1 / n),
                "mil_top1_hits": int(mil_top1),
                "mil_top3": float(mil_top3 / n),
                "mil_top5": float(mil_top5 / n),
                "mil_top5_hits": int(mil_top5),
                "mil_within_1": float(mil_w1 / n),
                "delta_top1": float((top1 - mil_top1) / n),
                "shortlist_recall": float(in_top5_n / n),
                "cond_acc_in_shortlist": float(in_top5_hits / in_top5_n) if in_top5_n > 0 else 0.0,
                "cond_hits_in_shortlist": int(in_top5_hits),
                "cond_total_in_shortlist": int(in_top5_n),
                "override_n": int(override_n),
                "override_wins": int(override_wins),
                "override_losses": int(override_losses),
                "override_neutral": int(override_neutral),
            }
        )
    return out


def _resolve_readout(arm_cfg: dict[str, Any], split: str) -> str:
    ro = arm_cfg.get("readout", "logit_drop")
    if isinstance(ro, dict):
        return str(ro.get(split, ro.get("default", "logit_drop")))
    return str(ro)


def _load_split_score_sources(arm_cfg: dict[str, Any], split: str) -> list[tuple[dict[str, dict[str, Any]], float, str]]:
    """Load score maps {trace_id: score_row} for every MIL source configured on an arm."""
    loaded: list[tuple[dict[str, dict[str, Any]], float, str]] = []
    default_ro = _resolve_readout(arm_cfg, split)
    for src in arm_cfg.get("score_sources", []):
        ov = (src.get("override_split_files") or {}).get(split)
        if ov:
            spath = Path(ov)
        else:
            ckpt = str(src.get("ckpt", "ckpt_best_val"))
            spath = Path(src["dir"]) / f"{ckpt}_{split}.jsonl"
        if not spath.exists():
            raise FileNotFoundError(f"Missing MIL score file for arm={arm_cfg.get('name')} split={split}: {spath}")
        srows = {str(r["id"]): r for r in read_jsonl(spath)}
        ro_cfg = src.get("readout", default_ro)
        if isinstance(ro_cfg, dict):
            ro = str(ro_cfg.get(split, ro_cfg.get("default", default_ro)))
        else:
            ro = str(ro_cfg)
        w = float(src.get("weight", 1.0))
        loaded.append((srows, w, ro))
    return loaded


def _load_existing_preds(pred_path: Path) -> dict[str, dict[str, Any]]:
    if not pred_path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(pred_path):
        out[str(row["id"])] = row
    return out


def _generate_one(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_prompt_tokens: int,
    max_new_tokens: int,
    enable_thinking: bool,
) -> tuple[str, int, int]:
    prompt_str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    enc = tokenizer(
        prompt_str,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_prompt_tokens,
    )
    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)
    prompt_len = int(input_ids.shape[1])

    with torch.inference_mode():
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
    new_ids = gen_ids[0, prompt_len:]
    out_text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return out_text, prompt_len, int(new_ids.shape[0])


def summarize_arm(
    arm_name: str,
    arm_cfg: dict[str, Any],
    arm_dir: Path,
    eval_dir: Path,
    buckets: dict[str, dict[str, str]],
    splits: list[str],
) -> dict[str, Any]:
    """Evaluate all saved prediction JSONLs for one arm and write arm_results.json."""
    per_split_preds: dict[str, list[dict[str, Any]]] = {}
    metrics: dict[str, Any] = {}

    for sp in splits:
        pred_path = arm_dir / f"predictions_{sp}.jsonl"
        if not pred_path.exists():
            continue
        preds = read_jsonl(pred_path)
        per_split_preds[sp] = preds
        if sp == "mp_bench_m1_gaia":
            metrics["mp_bench_maj2"] = eval_predictions_list(preds, target_key="target_steps_maj2")
            metrics["mp_bench_union"] = eval_predictions_list(preds, target_key="target_steps_union")
        else:
            metrics[sp] = eval_predictions_list(preds, target_key="target_steps")

    # Pooled TraceElephant M1 (GAIA 74 + AB 16 = 90)
    if "traceelephant_m1_gaia" in per_split_preds and "traceelephant_m1_ab" in per_split_preds:
        pooled = per_split_preds["traceelephant_m1_gaia"] + per_split_preds["traceelephant_m1_ab"]
        metrics["traceelephant_m1_pooled"] = eval_predictions_list(pooled, target_key="target_steps")

    # 4-bucket ceiling-slice breakdowns for WW-HC and TE-M1 pooled
    bucket_breakdown: dict[str, Any] = {}
    for label, preds_list in [
        ("who_and_when_hc", per_split_preds.get("who_and_when_hc", [])),
        (
            "traceelephant_m1_pooled",
            per_split_preds.get("traceelephant_m1_gaia", []) + per_split_preds.get("traceelephant_m1_ab", []),
        ),
    ]:
        if not preds_list:
            continue
        rerank_recs = []
        mil_recs = []
        for r in preds_list:
            tset = set(r["target_steps"])
            rerank_recs.append(
                {
                    "id": r["id"],
                    "hit_top1": int(r["pred_step"] in tset),
                    "hit_top5": int(any(s in tset for s in r["reranked_order"][:5])),
                    "hit_within1": int(min(abs(r["pred_step"] - t) for t in tset) <= 1),
                }
            )
            if r.get("mil_order"):
                mil1 = r["mil_order"][0]
                mil_recs.append(
                    {
                        "id": r["id"],
                        "hit_top1": int(mil1 in tset),
                        "hit_top5": int(any(s in tset for s in r["mil_order"][:5])),
                        "hit_within1": int(min(abs(mil1 - t) for t in tset) <= 1),
                    }
                )
        bucket_breakdown[label] = {
            "reranked": summarize_by_bucket(rerank_recs, buckets),
            "mil_only": summarize_by_bucket(mil_recs, buckets) if mil_recs else {},
        }

    result = {
        "arm": arm_name,
        "mode": arm_cfg["mode"],
        "topk": int(arm_cfg.get("topk", 5)),
        "strip_next_speaker": bool(arm_cfg.get("strip_next_speaker", False)),
        "enable_thinking": bool(arm_cfg.get("enable_thinking", False)),
        "show_mil_order": bool(arm_cfg.get("show_mil_order", False)),
        "splits": splits,
        "metrics": metrics,
        "ceiling_buckets": bucket_breakdown,
    }
    (arm_dir / "arm_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_arm(
    arm_name: str,
    arm_cfg: dict[str, Any],
    *,
    model: Any,
    tokenizer: Any,
    out_dir: Path,
    eval_dir: Path,
    buckets: dict[str, dict[str, str]],
    smoke: bool,
    smoke_per_split: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    mode = str(arm_cfg["mode"])
    topk = int(arm_cfg.get("topk", 5))
    strip_ns_cfg = bool(arm_cfg.get("strip_next_speaker", False))
    enable_thinking = bool(arm_cfg.get("enable_thinking", False))
    show_mil_order = bool(arm_cfg.get("show_mil_order", False))
    splits = list(arm_cfg.get("splits", EVAL_SPLITS))

    t0 = time.time()
    for sp in splits:
        raw_rows = read_jsonl(eval_dir / f"{sp}.jsonl")
        if smoke:
            raw_rows = raw_rows[:smoke_per_split]

        strip_ns = strip_ns_cfg and (sp == "who_and_when_hc")
        sources = _load_split_score_sources(arm_cfg, sp) if mode == "mil_top5_rerank" else []

        pred_path = arm_dir / f"predictions_{sp}.jsonl"
        existing = _load_existing_preds(pred_path)
        n_skip = sum(1 for r in raw_rows if str(r["id"]) in existing)
        print(f"[{arm_name}] split={sp} total={len(raw_rows)} resumed={n_skip} strip_ns={strip_ns}", flush=True)

        with pred_path.open("a", encoding="utf-8") as fout:
            for raw_row in tqdm(raw_rows, desc=f"{arm_name}:{sp}", dynamic_ncols=True):
                rid = str(raw_row["id"])
                if rid in existing:
                    continue

                steps = raw_row["steps"]
                scoreable_indices = [
                    i
                    for i, m in enumerate(raw_row["scoreable_mask"])
                    if bool(m) and (not strip_ns or not is_next_speaker_step(steps[i]))
                ]

                if mode == "mil_top5_rerank":
                    per_trace_sources = [(smap[rid], w, ro) for smap, w, ro in sources]
                    mil_order, mil_score_map = rank_mil_candidates(
                        raw_row,
                        per_trace_sources,
                        exclude_next_speaker=strip_ns,
                    )
                    cands_ranked = mil_order[:topk]
                    allowed = list(cands_ranked)
                    fallback_step = cands_ranked[0]
                    messages = build_rerank_messages(
                        raw_row,
                        mode=mode,
                        scoreable_indices=scoreable_indices,
                        candidate_indices_ranked=cands_ranked,
                        strip_next_speaker=strip_ns,
                        show_mil_order=show_mil_order,
                    )
                else:
                    mil_order = []
                    mil_score_map = {}
                    cands_ranked = []
                    allowed = list(scoreable_indices)
                    fallback_step = scoreable_indices[0] if scoreable_indices else 0
                    messages = build_rerank_messages(
                        raw_row,
                        mode=mode,
                        scoreable_indices=scoreable_indices,
                        candidate_indices_ranked=None,
                        strip_next_speaker=strip_ns,
                    )

                raw_out, p_toks, g_toks = _generate_one(
                    model,
                    tokenizer,
                    messages,
                    max_prompt_tokens=max_prompt_tokens,
                    max_new_tokens=max_new_tokens,
                    enable_thinking=enable_thinking,
                )
                pred_step, parse_status, raw_extracted = parse_final_step(
                    raw_out,
                    allowed_indices=allowed,
                    fallback_step=fallback_step,
                    strict_candidates=(mode == "mil_top5_rerank"),
                )

                if mode == "mil_top5_rerank":
                    reranked_order = [pred_step] + [s for s in mil_order if s != pred_step]
                else:
                    # Single-choice critic: rank pred_step first, then nearby steps for diagnostic distance
                    reranked_order = [pred_step] + [s for s in scoreable_indices if s != pred_step]

                rec = {
                    "id": rid,
                    "split": sp,
                    "mode": mode,
                    "strip_next_speaker": strip_ns,
                    "target_steps": [int(x) for x in raw_row.get("target_steps", [])],
                    "target_steps_maj2": [int(x) for x in raw_row.get("target_steps_maj2", [])],
                    "target_steps_union": [int(x) for x in raw_row.get("target_steps_union", [])],
                    "pred_step": int(pred_step),
                    "parse_status": parse_status,
                    "raw_extracted": raw_extracted,
                    "candidates_ranked": [int(x) for x in cands_ranked],
                    "mil_order": [int(x) for x in mil_order],
                    "reranked_order": [int(x) for x in reranked_order],
                    "mil_top5_scores": {str(c): float(mil_score_map[c]) for c in cands_ranked} if mil_score_map else {},
                    "prompt_tokens": int(p_toks),
                    "gen_tokens": int(g_toks),
                    "raw_output": raw_out,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    res = summarize_arm(arm_name, arm_cfg, arm_dir, eval_dir, buckets, splits)
    res["wall_seconds"] = float(time.time() - t0)
    (arm_dir / "arm_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (arm_dir / ".done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8")
    return res


def aggregate_all_arms(cfg: dict[str, Any], out_dir: Path, eval_dir: Path, buckets: dict[str, dict[str, str]]) -> dict[str, Any]:
    params = cfg["params"]
    arms_cfg = params["arms"]
    all_res: dict[str, Any] = {}
    for arm_name, arm_cfg in arms_cfg.items():
        arm_dir = out_dir / arm_name
        if not arm_dir.exists():
            continue
        splits = list(arm_cfg.get("splits", EVAL_SPLITS))
        all_res[arm_name] = summarize_arm(arm_name, arm_cfg, arm_dir, eval_dir, buckets, splits)

    (out_dir / "results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    # Build clean markdown summary table
    lines = [
        "# Exp 9 (`mil_top5_reranker`) Summary",
        "",
        "| Arm | Mode | WW-HC MIL→Rerank Top-1 (w1 / Top-5) | TE-M1 Pooled MIL→Rerank Top-1 (GAIA / AB) | MP-Bench maj≥2 MIL→Rerank (union) |",
        "| --- | ---- | ------------------------------------ | ----------------------------------------- | --------------------------------- |",
    ]
    for name, r in all_res.items():
        m = r.get("metrics", {})
        ww = m.get("who_and_when_hc", {})
        te = m.get("traceelephant_m1_pooled", {})
        tg = m.get("traceelephant_m1_gaia", {})
        ta = m.get("traceelephant_m1_ab", {})
        mp2 = m.get("mp_bench_maj2", {})
        mpu = m.get("mp_bench_union", {})

        def _fmt_pair(d: dict[str, Any]) -> str:
            if not d:
                return "-"
            if "mil_top1" in d:
                return f"{d['mil_top1']:.3f}→**{d['top1']:.3f}**"
            return f"**{d['top1']:.3f}**"

        ww_s = f"{_fmt_pair(ww)} (w1={ww['within_1']:.3f}, T5={ww['top5']:.3f})" if ww else "-"
        te_s = f"{_fmt_pair(te)} ({tg.get('top1', 0):.3f}/{ta.get('top1', 0):.3f})" if te else "-"
        mp_s = f"{_fmt_pair(mp2)} (u={mpu.get('top1', 0):.3f})" if mp2 else "-"
        lines.append(f"| `{name}` | `{r['mode']}` | {ww_s} | {te_s} | {mp_s} |")

    # Ceiling-slice table
    lines.extend(["", "## 4-Bucket Predictability Ceiling Slices (Top-1)", ""])
    for split_key in ("who_and_when_hc", "traceelephant_m1_pooled"):
        lines.append(f"### `{split_key}`")
        lines.append("| Arm | explicit_tool_fail | visible_reasoning_code | hindsight_early_search | visual_ocr_external |")
        lines.append("| --- | ------------------ | ---------------------- | ---------------------- | ------------------- |")
        for name, r in all_res.items():
            cb = r.get("ceiling_buckets", {}).get(split_key, {})
            rr = cb.get("reranked", {})
            mm = cb.get("mil_only", {})
            if not rr:
                continue
            cells = []
            for b in BUCKET_ORDER:
                rb = rr.get(b)
                mb = mm.get(b)
                if not rb:
                    cells.append("-")
                elif mb:
                    cells.append(f"{mb['top1']:.3f}→{rb['top1']:.3f} ({rb['top1_hits']}/{rb['n']})")
                else:
                    cells.append(f"{rb['top1']:.3f} ({rb['top1_hits']}/{rb['n']})")
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
        lines.append("")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return all_res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", type=str, default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    params = cfg["params"]
    eval_dir = Path(params["eval_dir"])
    attr_root = Path(params.get("attr_root", "data/attribution"))
    buckets = load_ceiling_buckets(attr_root)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        res = aggregate_all_arms(cfg, args.out, eval_dir, buckets)
        print(f"[mil_top5_reranker] Aggregated {len(res)} arms -> {args.out / 'summary.md'}")
        return 0

    arms_cfg = params["arms"]
    arm_names = list(arms_cfg.keys()) if args.arm == "all" else [args.arm]
    for a in arm_names:
        if a not in arms_cfg:
            raise KeyError(f"Unknown arm '{a}'. Valid: {list(arms_cfg.keys())}")

    model_path = str(cfg["setup"]["model"]["model_path"])
    patch_triton_hopper_workaround()
    print(f"[mil_top5_reranker] Loading base backbone {model_path} in bf16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    max_prompt_tokens = int(params.get("max_prompt_tokens", 24576))
    max_new_tokens = int(params.get("max_new_tokens", 256))
    smoke_per_split = int(params.get("smoke_per_split", 3))

    for arm_name in arm_names:
        run_arm(
            arm_name,
            arms_cfg[arm_name],
            model=model,
            tokenizer=tokenizer,
            out_dir=args.out,
            eval_dir=eval_dir,
            buckets=buckets,
            smoke=args.smoke,
            smoke_per_split=smoke_per_split,
            max_prompt_tokens=max_prompt_tokens,
            max_new_tokens=max_new_tokens,
        )

    if args.arm == "all":
        aggregate_all_arms(cfg, args.out, eval_dir, buckets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
