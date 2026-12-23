"""Scan TE-M1 and WW-HC (non-filler steps) for the clearest 3-way qualitative figure trajectories:
  - Mean Pooling MIL: flat/diluted step logits, misses t*
  - Soft-Min MIL: collapses onto late/terminal failure symptom, misses t*
  - Bottom-k Mean MIL (Ours): sharp drop right at exact earliest error t* (exact Top-1 match)

Inputs
    --mean-scores-dir     directory with Mean Pooling MIL ckpt_ep3_<split>.jsonl
    --softmin-scores-dir  directory with Soft-Min MIL ckpt_end_<split>.jsonl
    --botk-scores-dir     directory with Bottom-k Mean MIL ckpt_ep3_<split>.jsonl
    --eval-dir            raw eval JSONLs directory
    --out                 output JSON path (figure_candidates.json)

Outputs
    JSON with top 3 overall candidates and per-split top candidates including exact step logits,
    logit_drop / neg_logit predictions, step metadata, and diagnostic contrast scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.magentic_align import is_wwhc_filler


SPLITS = ("traceelephant_m1_gaia", "traceelephant_m1_ab", "who_and_when_hc")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _logit_drop_scores(z_arr: np.ndarray) -> np.ndarray:
    ld = np.empty_like(z_arr, dtype=float)
    ld[0] = -z_arr[0]
    if len(z_arr) > 1:
        ld[1:] = z_arr[:-1] - z_arr[1:]
    return ld


def _analyze_model_on_trace(
    step_logits: list[float],
    valid_indices: list[int],
    gt_steps: set[int],
) -> dict[str, Any]:
    zv = np.array([float(step_logits[i]) for i in valid_indices], dtype=float)
    ld = _logit_drop_scores(zv)

    ord_ld = np.argsort(-ld, kind="stable")
    ord_nl = np.argsort(zv, kind="stable")

    pred_ld_pos = int(ord_ld[0])
    pred_nl_pos = int(ord_nl[0])
    pred_ld_orig = int(valid_indices[pred_ld_pos])
    pred_nl_orig = int(valid_indices[pred_nl_pos])

    ld_top1_margin = float(ld[ord_ld[0]] - ld[ord_ld[1]]) if len(ld) > 1 else 0.0
    z_std = float(np.std(zv))
    z_range = float(np.max(zv) - np.min(zv))
    ld_std = float(np.std(ld))
    z_max_drop = float(ld[ord_ld[0]])
    n_valid = len(valid_indices)

    return {
        "valid_logits": [round(float(x), 4) for x in zv],
        "valid_logit_drops": [round(float(x), 4) for x in ld],
        "pred_logit_drop_orig": pred_ld_orig,
        "pred_logit_drop_pos": pred_ld_pos,
        "pred_logit_drop_relpos": round(pred_ld_pos / max(1, n_valid - 1), 4),
        "pred_neg_logit_orig": pred_nl_orig,
        "pred_neg_logit_pos": pred_nl_pos,
        "pred_neg_logit_relpos": round(pred_nl_pos / max(1, n_valid - 1), 4),
        "hit_logit_drop": pred_ld_orig in gt_steps,
        "hit_neg_logit": pred_nl_orig in gt_steps,
        "ld_top1_margin": round(ld_top1_margin, 4),
        "z_std": round(z_std, 4),
        "z_range": round(z_range, 4),
        "ld_std": round(ld_std, 4),
        "max_logit_drop": round(z_max_drop, 4),
    }


def scan_candidates(
    *,
    mean_scores_dir: Path,
    softmin_scores_dir: Path,
    botk_scores_dir: Path,
    eval_dir: Path,
    mean_tag: str = "ckpt_ep3",
    softmin_tag: str = "ckpt_end",
    botk_tag: str = "ckpt_ep3",
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    stats_by_split: dict[str, dict[str, int]] = {}

    for sp in SPLITS:
        raw_rows = _read_jsonl(eval_dir / f"{sp}.jsonl")
        raw_by_id = {r["id"]: r for r in raw_rows}
        mean_by_id = {r["id"]: r for r in _read_jsonl(mean_scores_dir / f"{mean_tag}_{sp}.jsonl")}
        soft_by_id = {r["id"]: r for r in _read_jsonl(softmin_scores_dir / f"{softmin_tag}_{sp}.jsonl")}
        botk_by_id = {r["id"]: r for r in _read_jsonl(botk_scores_dir / f"{botk_tag}_{sp}.jsonl")}

        sp_stats = {"total": 0, "botk_hit_both_miss": 0, "ideal_story": 0}
        for rid, raw in raw_by_id.items():
            if rid not in mean_by_id or rid not in soft_by_id or rid not in botk_by_id:
                continue
            sp_stats["total"] += 1
            rm, rs, rb = mean_by_id[rid], soft_by_id[rid], botk_by_id[rid]
            gt_list = [int(t) for t in raw["target_steps"]]
            gt_set = set(gt_list)

            # Use intersection of scoreable masks; filter filler steps on WW-HC
            n_steps = min(len(rm["step_logits"]), len(rs["step_logits"]), len(rb["step_logits"]), len(raw["steps"]))
            valid_indices: list[int] = []
            for i in range(n_steps):
                sc = bool(rm["scoreable_mask"][i] and rs["scoreable_mask"][i] and rb["scoreable_mask"][i])
                if not sc:
                    continue
                if sp == "who_and_when_hc" and is_wwhc_filler(raw["steps"][i]):
                    continue
                valid_indices.append(i)
            if len(valid_indices) < 4:
                continue

            gt_valid_positions = [pos for pos, idx in enumerate(valid_indices) if idx in gt_set]
            if not gt_valid_positions:
                continue
            gt_pos = gt_valid_positions[0]
            gt_orig = valid_indices[gt_pos]
            n_valid = len(valid_indices)
            gt_relpos = gt_pos / max(1, n_valid - 1)

            am = _analyze_model_on_trace(rm["step_logits"], valid_indices, gt_set)
            asoft = _analyze_model_on_trace(rs["step_logits"], valid_indices, gt_set)
            ab = _analyze_model_on_trace(rb["step_logits"], valid_indices, gt_set)

            # Core criterion: Bottom-k hits t* (logit_drop), Mean misses t*, Soft-Min misses t*
            if not (ab["hit_logit_drop"] and (not am["hit_logit_drop"]) and (not asoft["hit_logit_drop"])):
                continue
            sp_stats["botk_hit_both_miss"] += 1

            # Check Soft-Min late/terminal collapse (both neg_logit and/or logit_drop late after t*)
            soft_ld_late = asoft["pred_logit_drop_pos"] > gt_pos
            soft_nl_late = asoft["pred_neg_logit_pos"] > gt_pos
            soft_terminal_bias = max(asoft["pred_logit_drop_relpos"], asoft["pred_neg_logit_relpos"])

            # Check Mean pooling flatness / dilution relative to Bottom-k sharpness
            mean_miss_both = (not am["hit_logit_drop"]) and (not am["hit_neg_logit"])
            soft_miss_both = (not asoft["hit_logit_drop"]) and (not asoft["hit_neg_logit"])
            flatness_ratio = ab["max_logit_drop"] / max(0.25, am["z_std"] + 0.25)

            # Check clean interior t* (not step 0 and not last step) and clean length T in [10, 24]
            len_bonus = 2.0 if 10 <= n_valid <= 24 else (0.5 if 8 <= n_valid <= 30 else -1.5)
            interior_bonus = 2.0 if (0.15 <= gt_relpos <= 0.70 and gt_pos >= 2 and gt_pos <= n_valid - 4) else (
                0.5 if (gt_pos >= 1 and gt_pos <= n_valid - 3) else -2.0
            )
            soft_late_bonus = 0.0
            if soft_ld_late and asoft["pred_logit_drop_relpos"] >= 0.75:
                soft_late_bonus += 2.5
            elif soft_ld_late:
                soft_late_bonus += 1.0
            if soft_nl_late and asoft["pred_neg_logit_relpos"] >= 0.80:
                soft_late_bonus += 1.5

            mean_flat_bonus = 0.0
            if am["z_std"] < ab["z_std"]:
                mean_flat_bonus += 1.5 * min(2.0, (ab["z_std"] - am["z_std"]) / max(0.3, am["z_std"]))
            if am["max_logit_drop"] < ab["max_logit_drop"]:
                mean_flat_bonus += 1.0 * min(2.0, (ab["max_logit_drop"] - am["max_logit_drop"]) / max(0.3, am["max_logit_drop"]))

            botk_sharp_bonus = min(3.0, ab["ld_top1_margin"]) + (0.5 if ab["hit_neg_logit"] else 0.0)
            miss_both_bonus = (1.0 if mean_miss_both else 0.0) + (1.0 if soft_miss_both else 0.0)

            ideal_story = bool(
                10 <= n_valid <= 24
                and gt_pos >= 2
                and gt_pos <= n_valid - 4
                and soft_ld_late
                and asoft["pred_logit_drop_relpos"] >= 0.70
                and mean_miss_both
                and soft_miss_both
            )
            if ideal_story:
                sp_stats["ideal_story"] += 1

            score = (
                len_bonus
                + interior_bonus
                + soft_late_bonus
                + mean_flat_bonus
                + botk_sharp_bonus
                + miss_both_bonus
                + 0.25 * min(4.0, flatness_ratio)
            )

            step_meta = []
            for pos, orig_idx in enumerate(valid_indices):
                st = raw["steps"][orig_idx]
                agent = str(st.get("agent") or st.get("role") or "")
                txt = str(st.get("content") or st.get("action") or st.get("text") or "").replace("\n", " ").strip()
                step_meta.append({
                    "valid_pos": pos,
                    "orig_step_idx": orig_idx,
                    "agent": agent,
                    "snippet": txt[:180],
                })

            candidates.append({
                "id": rid,
                "split": sp,
                "task_id": raw.get("task_id", ""),
                "mistake_agent": raw.get("mistake_agent", ""),
                "n_orig_steps": len(raw["steps"]),
                "n_valid_steps": n_valid,
                "valid_indices": valid_indices,
                "gt_orig_steps": gt_list,
                "gt_orig": gt_orig,
                "gt_valid_pos": gt_pos,
                "gt_relpos": round(gt_relpos, 4),
                "ideal_story": ideal_story,
                "composite_story_score": round(float(score), 4),
                "soft_terminal_bias": round(float(soft_terminal_bias), 4),
                "mean_mil": am,
                "softmin_mil": asoft,
                "botk_mean_mil": ab,
                "steps": step_meta,
            })

        stats_by_split[sp] = sp_stats

    candidates.sort(key=lambda c: (-int(c["ideal_story"]), -float(c["composite_story_score"])))
    top_by_split = {
        sp: [c for c in candidates if c["split"] == sp][:5]
        for sp in SPLITS
    }

    return {
        "sources": {
            "mean_mil": str(mean_scores_dir / f"{mean_tag}_<split>.jsonl"),
            "softmin_mil": str(softmin_scores_dir / f"{softmin_tag}_<split>.jsonl"),
            "botk_mean_mil": str(botk_scores_dir / f"{botk_tag}_<split>.jsonl"),
        },
        "stats_by_split": stats_by_split,
        "n_candidates_botk_hit_both_miss": len(candidates),
        "top3_overall": candidates[:3],
        "top10_overall": candidates[:10],
        "top5_by_split": top_by_split,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mean-scores-dir", type=Path, required=True)
    ap.add_argument(
        "--softmin-scores-dir",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/curation_ablation/cur4_expanded_web_balanced/scores"),
    )
    ap.add_argument(
        "--botk-scores-dir",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_botk_mean_k3_prefix_bt025/scores"),
    )
    ap.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval"),
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    payload = scan_candidates(
        mean_scores_dir=args.mean_scores_dir,
        softmin_scores_dir=args.softmin_scores_dir,
        botk_scores_dir=args.botk_scores_dir,
        eval_dir=args.eval_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[scan_figure_candidates] Stats: {payload['stats_by_split']}")
    for i, c in enumerate(payload["top3_overall"], 1):
        print(
            f"  #{i} [{c['split']}] {c['id']} | T={c['n_valid_steps']} t*={c['gt_valid_pos']} (orig {c['gt_orig']}) | "
            f"score={c['composite_story_score']} ideal={c['ideal_story']} | "
            f"Mean ld->{c['mean_mil']['pred_logit_drop_pos']} (std={c['mean_mil']['z_std']}) | "
            f"SoftMin ld->{c['softmin_mil']['pred_logit_drop_pos']} nl->{c['softmin_mil']['pred_neg_logit_pos']} | "
            f"BotK ld->{c['botk_mean_mil']['pred_logit_drop_pos']} (margin={c['botk_mean_mil']['ld_top1_margin']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
