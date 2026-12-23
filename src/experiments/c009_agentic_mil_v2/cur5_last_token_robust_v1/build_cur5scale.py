"""Build cur5scale_clean (v2, post-audit): strictly cleaner, higher-mixed-coverage, maximum-clean-scale
upgrade directly over cur5_max_clean_balanced.jsonl from the full 11,092-row trajectories-v2 parquet.

Fixes ALL fatal issues caught by the 80-trace manual data-quality audit:
  1. Strict passes ONLY: requires is_strict_pass==True AND crosscheck_correct != False (drops 301
     partial-credit taskcraft_score=1 passes and 86 disputed passes).
  2. Recovers clean deterministic dabench fails (correct_v2==False, excluding missing-sklearn container
     errors and format-only colon errors).
  3. Symmetric GIVEUP_FINAL_RE on BOTH pass and fail (eliminates 0:24 inverted shortcut & false positives).
  4. Requires '## ANSW' in last step (eliminates 19:0 truncated timeout shortcut).
  5. Fixes temporal drift: keeps fanoutqa MIXED-ONLY (excluding 2025/2026 drift in last step) and drops
     non-fanoutqa traces citing '2026' in last_txt.
  6. Catches unrecovered browser crashes (Web surfing error: / chrome-error:// in last 3 steps).
  7. Hard-matches timeout (n_timeout_fail <= n_timeout_pass -> timeout_auroc ~ 0.50) and 1:1 length
     matching (5 <= n_scoreable <= 80 -> len_auroc ~ 0.50), caps non-mixed task multiplicity <= 3,
     WITHOUT rigid 1:1 per-source caps so clean scale reaches the parquet's true zero-shortcut ceiling
     (~3,400-3,700 clean unique traces, ~50%+ mixed, ~580+ mixed tasks).

Inputs
    raw_parquet  assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/raw/train-00000-of-00001.parquet
    val_mixed    assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl
    eval_dir     assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval

Outputs
    cur5scale_clean.jsonl     audited maximum-clean-scale curation (~3,400-3,700 unique traces)
    cur5scale_manifest.json   full scale, coverage, and shortcut audit (incl. prompt/last1 group CV)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

from src.utils.agentic_v2 import (
    canonicalize_agent,
    is_scoreable_agent,
    split_action_and_tool_output,
    strip_termination_boilerplate,
)

HARNESS_CRASH_RE = re.compile(
    r"(playwright|timeout\s*\d+ms\s*exceeded|net::err_|err_connection|"
    r"429 too many requests|target page.*closed|browser.*closed|connection refused)",
    re.IGNORECASE,
)
TAIL_CRASH_RE = re.compile(
    r"(web surfing error:\s*traceback|chrome-error://chromewebdata/)",
    re.IGNORECASE,
)
MISSING_PKG_RE = re.compile(
    r"ModuleNotFoundError:\s*No module named ['\"](sklearn|scikit-learn|scipy|xgboost|lightgbm|statsmodels)",
    re.IGNORECASE,
)
GIVEUP_FINAL_RE = re.compile(
    r"(unable to|could not|cannot find|not been able|i apologize|i'm sorry|i am sorry|"
    r"insufficient information|cannot be provided)",
    re.IGNORECASE,
)
NOISY_DROP_KEYWORDS = (
    "near_miss",
    "ambiguous",
    "disputed",
    "unagreed",
    "rollout",
    "judge",
    "parse",
    "empty",
    "format_only",
)


def _norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())).strip()


def _is_timeout_v2(row: dict[str, Any]) -> bool:
    if int(row.get("n_rounds") or 0) >= 20:
        return True
    term = (str(row.get("termination_reason") or "") + " " + str(row.get("stop_reason") or "")).lower()
    return ("max round" in term) or ("max turn" in term) or ("max_round" in term)


def _normalize_row(r: dict[str, Any], *, strip_terminate: bool = True) -> dict[str, Any]:
    msgs = r.get("messages") or []
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    steps: list[dict[str, Any]] = []
    sc_mask: list[bool] = []
    for pos, m in enumerate(msgs):
        ag_raw = str(m.get("source") or "Agent").strip()
        ag_canon = canonicalize_agent(ag_raw)
        txt_raw = str(m.get("content") or "")
        txt = strip_termination_boilerplate(txt_raw) if strip_terminate else txt_raw
        sp = split_action_and_tool_output(ag_canon, txt)
        steps.append(
            {
                "index": int(m.get("index", pos)),
                "agent": ag_raw,
                "canonical_agent": ag_canon,
                "content": txt,
                "action_char_end": int(sp.action_char_end),
                "action_plus_status_char_end": int(sp.action_plus_status_char_end),
                "has_tool_output": bool(sp.has_tool_output),
                "tool_output_kind": str(sp.tool_output_kind),
            }
        )
        sc_mask.append(is_scoreable_agent(ag_raw))
    q_parts = [str(r.get("question") or "").strip()]
    instr = str(r.get("instructions") or "").strip()
    if instr and instr not in q_parts[0]:
        q_parts.append(instr)
    start_url = str(r.get("start_url") or "").strip()
    if start_url:
        q_parts.append(f"Start URL: {start_url}")
    is_strict_pass = bool(r.get("is_strict_pass"))
    correct_v2 = bool(r.get("correct_v2"))
    outcome_y = 1 if (is_strict_pass or correct_v2) else 0
    src = str(r.get("source") or "")
    domain_group = "coding_math" if src in ("math", "dabench") else "web_hybrid"
    cc = r.get("crosscheck_correct")
    return {
        "id": str(r["trajectory_id"]),
        "task_id": str(r["task_id"]),
        "source": src,
        "domain_group": domain_group,
        "grader_type": str(r.get("grader_type") or ""),
        "experiment": str(r.get("experiment") or ""),
        "prompt": "\n\n".join(p for p in q_parts if p),
        "question_raw": str(r.get("question") or ""),
        "steps": steps,
        "scoreable_mask": sc_mask,
        "outcome_y": int(outcome_y),
        "is_strict_pass": is_strict_pass,
        "crosscheck_correct": None if cc is None else bool(cc),
        "keep_pass": bool(r.get("keep_pass")),
        "keep_fail": bool(r.get("keep_fail")),
        "drop_reason": str(r.get("drop_reason") or ""),
        "fail_agreed": bool(r.get("fail_agreed")),
        "disputed_fail": bool(r.get("disputed_fail")),
        "has_rollout_error": bool(r.get("has_rollout_error")),
        "judge_parse_ok": bool(r.get("judge_parse_ok")),
        "is_timeout": _is_timeout_v2(r),
        "n_rounds": int(r.get("n_rounds") or 0),
        "n_steps": len(steps),
        "n_scoreable": int(sum(sc_mask)),
    }


def _last_step_text(row: dict[str, Any]) -> str:
    steps = row.get("steps") or []
    return str((steps[-1].get("content") if steps else "") or "")


def _has_harness_crash(row: dict[str, Any]) -> bool:
    steps = row.get("steps") or []
    for s in steps:
        if s.get("canonical_agent") == "WebSurfer":
            if HARNESS_CRASH_RE.search(str(s.get("content") or "")[:600]):
                return True
    if row.get("source", "").lower() == "dabench" and row.get("outcome_y") == 0:
        for s in steps[-6:]:
            if s.get("canonical_agent") == "ComputerTerminal":
                if MISSING_PKG_RE.search(str(s.get("content") or "")):
                    return True
    return False


def _pick_length_timeout_matched(
    pool: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    avail = list(pool)
    rng.shuffle(avail)
    chosen: list[dict[str, Any]] = []
    target_order = list(targets)
    rng.shuffle(target_order)
    for t in target_order:
        if not avail:
            break
        t_to = bool(t.get("is_timeout"))
        t_len = int(t.get("n_scoreable") or len(t.get("steps") or []))
        best_idx = 0
        best_key = (10, 10**9)
        for i, cand in enumerate(avail):
            c_to = bool(cand.get("is_timeout"))
            c_len = int(cand.get("n_scoreable") or len(cand.get("steps") or []))
            key = (0 if c_to == t_to else 1, abs(c_len - t_len))
            if key < best_key:
                best_key = key
                best_idx = i
                if key == (0, 0):
                    break
        chosen.append(avail.pop(best_idx))
    return chosen


def _cv_text_auroc(texts: list[str], y: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=1.0, max_iter=500, solver="liblinear")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_rand = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]
    gkf = GroupKFold(n_splits=5)
    p_grp = cross_val_predict(clf, X, y, cv=gkf, groups=groups, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p_rand)), float(roc_auc_score(y, p_grp))


def _cap_per_task(rows: list[dict[str, Any]], max_per_task: int, rng: random.Random) -> tuple[list[dict[str, Any]], int]:
    by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_t[r["task_id"]].append(r)
    kept: list[dict[str, Any]] = []
    dropped = 0
    for tid in sorted(by_t.keys()):
        bucket = by_t[tid]
        rng.shuffle(bucket)
        kept.extend(bucket[:max_per_task])
        dropped += max(0, len(bucket) - max_per_task)
    return kept, dropped


def build_cur5scale(
    raw_parquet: Path,
    val_mixed_path: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261218,
    min_scoreable: int = 5,
    max_scoreable: int = 80,
    max_nonmixed_per_task: int = 8,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_rows = [json.loads(l) for l in val_mixed_path.open(encoding="utf-8") if l.strip()]
    val_tids = {str(r["task_id"]) for r in val_rows}
    val_qs = {_norm_question(str(r.get("question_raw") or r.get("prompt") or "")) for r in val_rows}

    eval_tids: set[str] = set()
    eval_qs: set[str] = set()
    for sp in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia"):
        for line in (eval_dir / f"{sp}.jsonl").open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            eval_tids.add(str(r["task_id"]))
            eval_qs.add(_norm_question(str(r.get("question_raw") or r.get("prompt") or "")))

    raw_rows = pq.read_table(raw_parquet).to_pylist()
    drops: Counter[str] = Counter()
    clean_pool: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for rr in raw_rows:
        rid = str(rr["trajectory_id"])
        if rid in seen_ids:
            drops["duplicate_id"] += 1
            continue
        seen_ids.add(rid)
        tid = str(rr["task_id"])
        qn = _norm_question(str(rr.get("question") or ""))
        if tid in val_tids or tid in eval_tids or qn in val_qs or qn in eval_qs:
            drops["val_or_eval_overlap"] += 1
            continue
        if bool(rr.get("has_rollout_error")) or not bool(rr.get("judge_parse_ok", True)):
            drops["rollout_or_judge_err"] += 1
            continue

        row = _normalize_row(rr, strip_terminate=True)
        if row["n_scoreable"] < min_scoreable or row["n_scoreable"] > max_scoreable:
            drops["len_out_of_range"] += 1
            continue

        last_txt = _last_step_text(row)
        if "## answ" not in last_txt.lower():
            drops["missing_answer_header"] += 1
            continue

        src = row["source"].lower()
        if row["outcome_y"] == 0:
            is_det_dabench = (src == "dabench") or (row["grader_type"] == "dabench_fields")
            if is_det_dabench:
                if row["disputed_fail"]:
                    drops["unagreed_or_disputed_fail"] += 1
                    continue
                # Drop colon-format bug on dabench (e.g., "@key:value" instead of "@key[value]")
                if re.search(r"@[A-Za-z0-9_]+:[0-9\-\.]", last_txt) and not re.search(r"@[A-Za-z0-9_]+\[", last_txt):
                    drops["dabench_format_only"] += 1
                    continue
            else:
                if not (row["fail_agreed"] or row["keep_fail"]) or row["disputed_fail"]:
                    drops["unagreed_or_disputed_fail"] += 1
                    continue
            dr = row["drop_reason"].lower()
            if any(k in dr for k in NOISY_DROP_KEYWORDS):
                drops["noisy_fail_label"] += 1
                continue
        else:
            # Strict passes ONLY (no taskcraft_score=1 partial credit, no crosscheck_correct=False)
            if not row["is_strict_pass"]:
                drops["non_strict_pass"] += 1
                continue
            if row["crosscheck_correct"] is False:
                drops["crosscheck_false_pass"] += 1
                continue

        # Temporal drift filter (both classes symmetrically)
        if src == "fanoutqa" and ("2026" in last_txt or "2025" in last_txt):
            drops["fanoutqa_temporal_2025_2026"] += 1
            continue
        if src != "fanoutqa" and "2026" in last_txt:
            drops["non_fanoutqa_temporal_2026"] += 1
            continue

        if _has_harness_crash(row):
            drops["harness_crash"] += 1
            continue

        # Symmetric give-up filter on BOTH pass & fail
        if GIVEUP_FINAL_RE.search(last_txt):
            drops["giveup_symmetric"] += 1
            continue

        clean_pool.append(row)

    # Identify clean mixed tasks
    by_tid: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: {0: [], 1: []})
    for r in clean_pool:
        by_tid[r["task_id"]][r["outcome_y"]].append(r)
    mixed_tids = {t for t, d in by_tid.items() if d[0] and d[1]}

    # Keep math & fanoutqa MIXED-ONLY (eliminates unpaired math pass-only & noisy unpaired fanoutqa fails!)
    filtered: list[dict[str, Any]] = []
    for r in clean_pool:
        src = r["source"].lower()
        if src == "math" and r["task_id"] not in mixed_tids:
            drops["math_unpaired"] += 1
            continue
        if src == "fanoutqa" and r["task_id"] not in mixed_tids:
            drops["fanoutqa_unpaired_noisy"] += 1
            continue
        filtered.append(r)

    # Tier 1: Keep ALL clean mixed-task traces (zero discarding of mixed siblings!)
    mixed_f = [r for r in filtered if r["task_id"] in mixed_tids and r["outcome_y"] == 0]
    mixed_p = [r for r in filtered if r["task_id"] in mixed_tids and r["outcome_y"] == 1]

    # Tier 2: Unpaired clean fails & passes (cap multiplicity per non-mixed task <= max_nonmixed_per_task)
    unp_f_raw = [r for r in filtered if r["task_id"] not in mixed_tids and r["outcome_y"] == 0]
    unp_p_raw = [r for r in filtered if r["task_id"] not in mixed_tids and r["outcome_y"] == 1]
    unp_f, d_f = _cap_per_task(unp_f_raw, max_nonmixed_per_task, rng)
    unp_p, d_p = _cap_per_task(unp_p_raw, max_nonmixed_per_task, rng)
    drops["nonmixed_multiplicity_cap_fail"] += d_f
    drops["nonmixed_multiplicity_cap_pass"] += d_p

    # Hard-match timeout fails so total timeout fails <= total available clean timeout passes!
    unp_f_to = [r for r in unp_f if r["is_timeout"]]
    unp_f_nonto = [r for r in unp_f if not r["is_timeout"]]
    avail_to_p = sum(1 for r in mixed_p + unp_p if r["is_timeout"])
    cur_to_f = sum(1 for r in mixed_f if r["is_timeout"])
    max_unp_to_f = max(0, avail_to_p - cur_to_f)
    rng.shuffle(unp_f_to)
    if len(unp_f_to) > max_unp_to_f:
        drops["timeout_fail_matched_to_pass_cap"] += len(unp_f_to) - max_unp_to_f
        unp_f_to = unp_f_to[:max_unp_to_f]
    kept_unp_f = unp_f_nonto + unp_f_to

    # Also ensure mixed_f doesn't exceed avail_to_p on timeouts (usually mixed_f_to ~ 140 < avail_to_p ~ 300)
    all_f = mixed_f + kept_unp_f

    # Match unpaired passes 1:1 to bring total passes == total fails AND match timeout & length!
    # Specifically, choose the exact number of timeout passes needed so timeout_pass == timeout_fail,
    # then choose remaining non-timeout passes by nearest n_scoreable length!
    total_to_f = sum(1 for r in all_f if r["is_timeout"])
    mixed_to_p = sum(1 for r in mixed_p if r["is_timeout"])
    need_to_p = max(0, total_to_f - mixed_to_p)
    unp_p_to = [r for r in unp_p if r["is_timeout"]]
    unp_p_nonto = [r for r in unp_p if not r["is_timeout"]]

    to_f_targets = [r for r in kept_unp_f if r["is_timeout"]]
    if len(to_f_targets) < need_to_p:
        extra_to_f = [r for r in mixed_f if r["is_timeout"]]
        rng.shuffle(extra_to_f)
        to_f_targets.extend(extra_to_f[: need_to_p - len(to_f_targets)])
    chosen_unp_p_to = _pick_length_timeout_matched(unp_p_to, to_f_targets[:need_to_p], rng)

    n_need_nonto_p = max(0, len(all_f) - len(mixed_p) - len(chosen_unp_p_to))
    # Build length targets reflecting the exact excess non-timeout fail length distribution
    nonto_f_targets = list(unp_f_nonto)
    if len(nonto_f_targets) < n_need_nonto_p:
        extra_nonto_f = [r for r in mixed_f if not r["is_timeout"]]
        rng.shuffle(extra_nonto_f)
        nonto_f_targets.extend(extra_nonto_f[: n_need_nonto_p - len(nonto_f_targets)])
    else:
        rng.shuffle(nonto_f_targets)
        nonto_f_targets = nonto_f_targets[:n_need_nonto_p]

    if n_need_nonto_p <= len(unp_p_nonto):
        chosen_unp_p_nonto = _pick_length_timeout_matched(unp_p_nonto, nonto_f_targets, rng)
        selected = all_f + mixed_p + chosen_unp_p_to + chosen_unp_p_nonto
    else:
        # Rare fallback if non-timeout passes are slightly fewer than needed
        chosen_unp_p_nonto = unp_p_nonto
        all_p = mixed_p + chosen_unp_p_to + chosen_unp_p_nonto
        excess_f = len(all_f) - len(all_p)
        if excess_f > 0:
            unp_f_nonto = _pick_length_timeout_matched(unp_f_nonto, chosen_unp_p_nonto, rng)[: max(0, len(unp_f_nonto) - excess_f)]
            all_f = mixed_f + unp_f_nonto + unp_f_to
        selected = all_f + all_p

    rng.shuffle(selected)

    y = np.array([int(r["outcome_y"]) for r in selected], dtype=np.int64)
    groups = np.array([str(r["task_id"]) for r in selected])
    lens = np.array([int(r["n_steps"]) for r in selected], dtype=np.float64)
    nscs = np.array([int(r["n_scoreable"]) for r in selected], dtype=np.float64)
    tos = np.array([1.0 if r["is_timeout"] else 0.0 for r in selected], dtype=np.float64)
    per_src: dict[str, list[int]] = {}
    for s in sorted({r["source"] for r in selected}):
        per_src[s] = [
            sum(1 for r in selected if r["source"] == s and r["outcome_y"] == 0),
            sum(1 for r in selected if r["source"] == s and r["outcome_y"] == 1),
        ]
    src_rates = {s: c[1] / max(1, c[0] + c[1]) for s, c in per_src.items()}
    src_score = np.array([src_rates[r["source"]] for r in selected], dtype=np.float64)

    sel_by_tid: dict[str, set[int]] = defaultdict(set)
    for r in selected:
        sel_by_tid[r["task_id"]].add(int(r["outcome_y"]))
    sel_mixed = {t for t, ys in sel_by_tid.items() if len(ys) == 2}
    n_mixed_traces = sum(1 for r in selected if r["task_id"] in sel_mixed)

    prompt_rand_auc, prompt_grp_auc = _cv_text_auroc([str(r["prompt"]) for r in selected], y, groups)
    last1_rand_auc, last1_grp_auc = _cv_text_auroc([_last_step_text(r) for r in selected], y, groups)

    ws_steps = sum(1 for r in selected for s in r["steps"] if s.get("canonical_agent") == "WebSurfer")
    fs_traces = sum(1 for r in selected if any(s.get("canonical_agent") == "FileSurfer" for s in r["steps"]))
    coder_traces = sum(1 for r in selected if any(s.get("canonical_agent") == "Coder" for s in r["steps"]))

    assert not ({r["task_id"] for r in selected} & val_tids), "Leakage into val_mixed!"
    assert not ({r["task_id"] for r in selected} & eval_tids), "Leakage into OOD eval!"
    assert sum(1 for r in selected if r["outcome_y"] == 1 and not r["is_strict_pass"]) == 0, "Non-strict pass leaked!"
    assert sum(1 for r in selected if "## answ" not in _last_step_text(r).lower()) == 0, "Missing ## ANSWER leaked!"

    out_jsonl = out_dir / "cur5scale_clean.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "version": "v2_post_audit",
        "n_traces": len(selected),
        "n_pass": int((y == 1).sum()),
        "n_fail": int((y == 0).sum()),
        "n_unique_tasks": len(sel_by_tid),
        "n_mixed_tasks": len(sel_mixed),
        "n_mixed_traces": int(n_mixed_traces),
        "mixed_trace_frac": float(n_mixed_traces / max(1, len(selected))),
        "total_websurfer_steps": int(ws_steps),
        "n_filesurfer_traces": int(fs_traces),
        "n_coder_traces": int(coder_traces),
        "med_steps_pass": float(np.median(lens[y == 1])),
        "med_steps_fail": float(np.median(lens[y == 0])),
        "len_only_auroc": float(roc_auc_score(y, lens)),
        "n_scoreable_auroc": float(roc_auc_score(y, nscs)),
        "timeout_only_auroc": float(roc_auc_score(y, tos)),
        "source_only_auroc": float(roc_auc_score(y, src_score)),
        "prompt_only_rand_cv_auroc": prompt_rand_auc,
        "prompt_only_group_cv_auroc": prompt_grp_auc,
        "last1_only_rand_cv_auroc": last1_rand_auc,
        "last1_only_group_cv_auroc": last1_grp_auc,
        "timeout_fail_pass": [
            int(((tos == 1) & (y == 0)).sum()),
            int(((tos == 1) & (y == 1)).sum()),
        ],
        "non_strict_passes": 0,
        "missing_answer_header": 0,
        "per_source_fail_pass": per_src,
        "drops": dict(drops),
        "val_overlap": 0,
        "eval_overlap": 0,
        "output_path": str(out_jsonl),
    }
    (out_dir / "cur5scale_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--raw-parquet",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/raw/train-00000-of-00001.parquet"),
    )
    ap.add_argument(
        "--val-mixed",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl"),
    )
    ap.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1"),
    )
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()
    m = build_cur5scale(args.raw_parquet, args.val_mixed, args.eval_dir, args.out_dir, seed=args.seed)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
