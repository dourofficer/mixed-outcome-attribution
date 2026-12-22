"""Build cur8_debiased_counterfactual: shortcut-debiased, mixed-first unique agentic curation.

Inputs
    raw_parquet     cached trajectories-v2 parquet (11,092 rows)
    val_mixed       frozen val_mixed.jsonl (356 rows, strictly excluded)
    eval_dir        frozen OOD eval JSONLs (verified 0 overlap)

Outputs
    cur8_debiased_counterfactual.jsonl   ~2,500-2,900 ultra-clean unique traces (~50-60% exact-paired mixed tasks,
                                         strict max 1 trace per non-mixed task, 0 fanoutqa stale-2026 false negatives,
                                         jointly matched on source/timeout/n_steps/last_step_len/has_coder)
    cur8_manifest.json                   complete coverage & shortcut AUROC audit (prompt_ONLY, last1_ONLY,
                                         last_step_len, len_only, source_only, timeout_only, n_coder_only)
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
GIVEUP_FINAL_RE = re.compile(
    r"(unable to|could not|cannot find|not been able|i apologize|i'm sorry|i am sorry|"
    r"insufficient information|max.?round|max.?turn)",
    re.IGNORECASE,
)


def _norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())).strip()


def _is_timeout_v2(row: dict[str, Any]) -> bool:
    if int(row.get("n_rounds") or 0) >= 20:
        return True
    term = (str(row.get("termination_reason") or "") + " " + str(row.get("stop_reason") or "")).lower()
    return ("max round" in term) or ("max turn" in term) or ("max_round" in term)


def is_stale_fanoutqa_2026(source: str, last_step_text: str) -> bool:
    """Symmetric filter for fanoutqa's frozen-2024-gold temporal false negatives (407:49 = 8.3:1 fail:pass)."""
    return str(source or "").lower() == "fanoutqa" and ("2026" in str(last_step_text or ""))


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
    has_fs = any("FileSurfer" in str(st["agent"]) for st in steps)
    has_ws = any("WebSurfer" in str(st["agent"]) for st in steps)
    has_coder = any(("Coder" in str(st["agent"]) or "Assistant" in str(st["agent"])) for st in steps)
    last_chars = len(str(steps[-1]["content"])) if steps else 0
    return {
        "id": str(r["trajectory_id"]),
        "task_id": str(r["task_id"]),
        "source": src,
        "domain_group": "coding_math" if src in ("math", "dabench") else "web_hybrid",
        "experiment": str(r.get("experiment") or ""),
        "prompt": "\n\n".join(p for p in q_parts if p),
        "question_raw": str(r.get("question") or ""),
        "steps": steps,
        "scoreable_mask": sc_mask,
        "outcome_y": int(outcome_y),
        "is_strict_pass": is_strict_pass,
        "keep_pass": bool(r.get("keep_pass")),
        "keep_fail": bool(r.get("keep_fail")),
        "drop_reason": str(r.get("drop_reason") or ""),
        "fail_agreed": bool(r.get("fail_agreed")),
        "disputed_fail": bool(r.get("disputed_fail")),
        "has_rollout_error": bool(r.get("has_rollout_error")),
        "judge_parse_ok": bool(r.get("judge_parse_ok")),
        "is_timeout": _is_timeout_v2(r),
        "has_filesurfer": has_fs,
        "has_websurfer": has_ws,
        "has_coder": has_coder,
        "last_step_chars": int(last_chars),
        "task_is_mixed_strict_v2": bool(r.get("task_is_mixed_strict_v2")),
        "task_is_mixed_v2": bool(r.get("task_is_mixed_v2")),
        "n_rounds": int(r.get("n_rounds") or 0),
        "n_steps": len(steps),
        "n_scoreable": int(sum(sc_mask)),
    }


def _pair_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Joint matching distance across timeout, n_steps, last_step_chars, and has_coder."""
    to_pen = 80.0 if bool(a["is_timeout"]) != bool(b["is_timeout"]) else 0.0
    coder_pen = 6.0 if bool(a["has_coder"]) != bool(b["has_coder"]) else 0.0
    len_pen = abs(float(a["n_steps"]) - float(b["n_steps"])) / 3.0
    last_pen = abs(float(a["last_step_chars"]) - float(b["last_step_chars"])) / 100.0
    return to_pen + coder_pen + len_pen + last_pen


def select_cur8_records(
    clean_pool: list[dict[str, Any]],
    *,
    seed: int = 20261220,
    max_nonmixed_source_ratio: float = 1.6,
    max_mixed_timeout_excess: int = 12,
) -> list[dict[str, Any]]:
    """Select cur8 records: high-recall clean mixed core (with capped timeout/length skew) + strict
    1-per-nonmixed-task jointly matched top-up (keeping prompt_ONLY, last1_ONLY, timeout, and len all ~0.50)."""
    rng = random.Random(seed)
    by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clean_pool:
        by_tid[rec["task_id"]].append(rec)

    selected: list[dict[str, Any]] = []
    non_tasks_f: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    non_tasks_p: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)

    # 1. Recover clean solvable MIXED tasks with exact 1:1 sibling pairing within each task!
    #    Prioritize timeout-matched sibling pairs first, and keep extra 2nd sibling pair on tasks that have >=2 pass & >=2 fail.
    #    For mismatched-timeout mixed pairs (pass_nto vs fail_to), cap net timeout excess so timeout_only_auroc stays ~0.50!
    same_to_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    diff_to_f_to_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []  # pass_nto, fail_to
    diff_to_p_to_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []  # pass_to, fail_nto
    extra_mix_p: list[dict[str, Any]] = []
    extra_mix_f: list[dict[str, Any]] = []

    for tid in sorted(by_tid.keys()):
        xs = by_tid[tid]
        ps = [r for r in xs if int(r["outcome_y"]) == 1]
        fs = [r for r in xs if int(r["outcome_y"]) == 0]
        if ps and fs:
            rem_p = list(ps)
            rem_f = list(fs)
            k = min(len(rem_p), len(rem_f))
            for _ in range(k):
                best_ij = (0, 0)
                best_d = 1e18
                for i, pr in enumerate(rem_p):
                    for j, fr in enumerate(rem_f):
                        d = _pair_distance(pr, fr)
                        if d < best_d:
                            best_d = d
                            best_ij = (i, j)
                pr = rem_p.pop(best_ij[0])
                fr = rem_f.pop(best_ij[1])
                if bool(pr["is_timeout"]) == bool(fr["is_timeout"]):
                    same_to_pairs.append((pr, fr))
                elif fr["is_timeout"] and not pr["is_timeout"]:
                    diff_to_f_to_pairs.append((pr, fr))
                else:
                    diff_to_p_to_pairs.append((pr, fr))
            # Keep at most 1 clean non-timeout extra sibling per mixed task to boost WebSurfer scale without prompt bias!
            extra_mix_p.extend([r for r in rem_p if not r["is_timeout"]][:1])
            extra_mix_f.extend([r for r in rem_f if not r["is_timeout"]][:1])
        elif fs:
            non_tasks_f[fs[0]["source"]].append(fs)
        elif ps:
            non_tasks_p[ps[0]["source"]].append(ps)

    for pr, fr in same_to_pairs:
        selected.extend([pr, fr])
    # Pair opposite-timeout mixed pairs symmetrically + allow at most max_mixed_timeout_excess
    n_sym = min(len(diff_to_f_to_pairs), len(diff_to_p_to_pairs))
    diff_to_f_to_pairs.sort(key=lambda pf: (0 if pf[0]["has_filesurfer"] or pf[1]["has_filesurfer"] else 1, abs(pf[0]["n_steps"] - pf[1]["n_steps"])))
    diff_to_p_to_pairs.sort(key=lambda pf: (0 if pf[0]["has_filesurfer"] or pf[1]["has_filesurfer"] else 1, abs(pf[0]["n_steps"] - pf[1]["n_steps"])))
    for pr, fr in diff_to_p_to_pairs:
        selected.extend([pr, fr])
    for pr, fr in diff_to_f_to_pairs[: (len(diff_to_p_to_pairs) + max_mixed_timeout_excess)]:
        selected.extend([pr, fr])

    # Pair extra non-timeout mixed siblings 1-to-1 across tasks minimizing _pair_distance (all on solvable mixed tasks!)
    rng.shuffle(extra_mix_p)
    rng.shuffle(extra_mix_f)
    if len(extra_mix_f) <= len(extra_mix_p):
        rem_ep = list(extra_mix_p)
        for fr in sorted(extra_mix_f, key=lambda r: -r["n_steps"]):
            if not rem_ep:
                break
            bi = min(range(len(rem_ep)), key=lambda j: _pair_distance(fr, rem_ep[j]))
            selected.extend([fr, rem_ep.pop(bi)])
    else:
        rem_ef = list(extra_mix_f)
        for pr in sorted(extra_mix_p, key=lambda r: -r["n_steps"]):
            if not rem_ef:
                break
            bi = min(range(len(rem_ef)), key=lambda j: _pair_distance(pr, rem_ef[j]))
            selected.extend([pr, rem_ef.pop(bi)])

    # 2. Strict MAX 1 TRACE PER NON-MIXED TASK (zero 3-8x identical-prompt copies!).
    #    For each non-mixed task, pick one clean representative (preferring non-timeout, FileSurfer, and moderate
    #    last_step_chars close to the mixed-core median so last_step_len stays balanced!).
    mix_last_med = float(np.median([r["last_step_chars"] for r in selected])) if selected else 720.0
    mix_len_med = float(np.median([r["n_steps"] for r in selected])) if selected else 24.0

    def _pick_task_rep(xs: list[dict[str, Any]], *, prefer_timeout: bool = False) -> dict[str, Any]:
        cands = list(xs)
        rng.shuffle(cands)
        cands.sort(
            key=lambda r: (
                0 if bool(r["is_timeout"]) == prefer_timeout else 1,
                0 if r.get("has_filesurfer") else 1,
                abs(float(r["last_step_chars"]) - mix_last_med) / 200.0 + abs(float(r["n_steps"]) - mix_len_med) / 10.0,
            )
        )
        return cands[0]

    # Measure residual timeout imbalance from the mixed core so non-mixed selection cancels it to exact 0!
    mix_to_p = sum(1 for r in selected if r["outcome_y"] == 1 and r["is_timeout"])
    mix_to_f = sum(1 for r in selected if r["outcome_y"] == 0 and r["is_timeout"])

    # Per-source unique non-mixed candidates (STRICTLY 1 trace per unique task_id!)
    non_f_pool: list[dict[str, Any]] = []
    non_p_pool: list[dict[str, Any]] = []
    all_sources = sorted(set(non_tasks_f.keys()) | set(non_tasks_p.keys()))

    for src in all_sources:
        f_tasks = list(non_tasks_f.get(src, []))
        p_tasks = list(non_tasks_p.get(src, []))
        if not f_tasks and not p_tasks:
            continue
        # Soft-cap per-source skew among non-mixed tasks to keep source_only_auroc <= 0.55
        if src == "dabench":
            cap = min(len(f_tasks), len(p_tasks))
            f_tasks = f_tasks[:cap]
            p_tasks = p_tasks[:cap]
        else:
            f_cap = int(round(max_nonmixed_source_ratio * max(1, len(p_tasks))))
            p_cap = int(round(max_nonmixed_source_ratio * max(1, len(f_tasks))))
            if len(f_tasks) > f_cap:
                rng.shuffle(f_tasks)
                f_tasks.sort(key=lambda xs: (0 if any(not r["is_timeout"] for r in xs) else 1, 0 if any(r["has_filesurfer"] for r in xs) else 1))
                f_tasks = f_tasks[:f_cap]
            if len(p_tasks) > p_cap:
                rng.shuffle(p_tasks)
                p_tasks.sort(key=lambda xs: (0 if any(r["has_filesurfer"] for r in xs) else 1, -max(r["n_steps"] for r in xs)))
                p_tasks = p_tasks[:p_cap]

        for xs in f_tasks:
            non_f_pool.append(_pick_task_rep(xs, prefer_timeout=False))
        for xs in p_tasks:
            non_p_pool.append(_pick_task_rep(xs, prefer_timeout=(mix_to_f > mix_to_p)))

    # Jointly pair non-mixed fails and passes 1-to-1 minimizing _pair_distance + global timeout balance!
    # First balance timeout delta (mix_to_f - mix_to_p) using non-mixed timeout traces if available.
    to_delta = mix_to_f - mix_to_p  # positive -> mixed has more fail timeouts -> want more pass timeouts in non-mixed
    rem_f = list(non_f_pool)
    rem_p = list(non_p_pool)
    rng.shuffle(rem_f)
    rng.shuffle(rem_p)

    chosen_non_f: list[dict[str, Any]] = []
    chosen_non_p: list[dict[str, Any]] = []

    if to_delta > 0:
        # Pair timeout passes with non-timeout fails to neutralize mixed timeout skew!
        p_to = [r for r in rem_p if r["is_timeout"]]
        f_nto = [r for r in rem_f if not r["is_timeout"]]
        n_fix = min(to_delta, len(p_to), len(f_nto))
        for pr in p_to[:n_fix]:
            bi = min(range(len(f_nto)), key=lambda j: abs(f_nto[j]["n_steps"] - pr["n_steps"]) / 4.0 + abs(f_nto[j]["last_step_chars"] - pr["last_step_chars"]) / 120.0)
            fr = f_nto.pop(bi)
            chosen_non_p.append(pr)
            chosen_non_f.append(fr)
            rem_p.remove(pr)
            rem_f.remove(fr)
    elif to_delta < 0:
        f_to = [r for r in rem_f if r["is_timeout"]]
        p_nto = [r for r in rem_p if not r["is_timeout"]]
        n_fix = min(-to_delta, len(f_to), len(p_nto))
        for fr in f_to[:n_fix]:
            bi = min(range(len(p_nto)), key=lambda j: abs(p_nto[j]["n_steps"] - fr["n_steps"]) / 4.0 + abs(p_nto[j]["last_step_chars"] - fr["last_step_chars"]) / 120.0)
            pr = p_nto.pop(bi)
            chosen_non_f.append(fr)
            chosen_non_p.append(pr)
            rem_f.remove(fr)
            rem_p.remove(pr)

    # Now pair remaining non-mixed fails & passes with identical timeout flags & minimal joint distance!
    for to_flag in (False, True):
        sf = [r for r in rem_f if bool(r["is_timeout"]) == to_flag]
        sp = [r for r in rem_p if bool(r["is_timeout"]) == to_flag]
        if len(sf) <= len(sp):
            for fr in sorted(sf, key=lambda r: -r["n_steps"]):
                if not sp:
                    break
                bi = min(range(len(sp)), key=lambda j: _pair_distance(fr, sp[j]))
                chosen_non_f.append(fr)
                chosen_non_p.append(sp.pop(bi))
        else:
            for pr in sorted(sp, key=lambda r: -r["n_steps"]):
                if not sf:
                    break
                bi = min(range(len(sf)), key=lambda j: _pair_distance(pr, sf[j]))
                chosen_non_p.append(pr)
                chosen_non_f.append(sf.pop(bi))

    selected.extend(chosen_non_p)
    selected.extend(chosen_non_f)
    rng.shuffle(selected)
    return selected


def _tfidf_auroc(texts: list[str], y: np.ndarray, groups: np.ndarray | None = None) -> float:
    if len(set(y.tolist())) < 2 or len(y) < 30:
        return 0.5
    vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=1.0, max_iter=300, solver="liblinear")
    if groups is not None:
        cv = GroupKFold(n_splits=5)
        probs = cross_val_predict(clf, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        probs = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, probs))


def build_cur8(
    raw_parquet: Path,
    val_mixed_path: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261220,
    max_nonmixed_source_ratio: float = 1.6,
) -> dict[str, Any]:
    val_rows = [json.loads(l) for l in val_mixed_path.open(encoding="utf-8") if l.strip()]
    val_tids = {str(r["task_id"]) for r in val_rows}
    val_qs = {_norm_question(r.get("question_raw") or r.get("prompt")) for r in val_rows}
    eval_qs = set()
    for sp in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia"):
        for r in [json.loads(l) for l in (eval_dir / f"{sp}.jsonl").open(encoding="utf-8") if l.strip()]:
            eval_qs.add(_norm_question(r.get("question_raw") or r.get("prompt")))

    raw_rows = pq.read_table(raw_parquet).to_pylist()
    drops = Counter()
    clean_pool: list[dict[str, Any]] = []

    for r in raw_rows:
        tid = str(r.get("task_id") or "")
        q = _norm_question(r.get("question") or "")
        if tid in val_tids or q in val_qs or q in eval_qs:
            drops["val_or_eval_overlap"] += 1
            continue
        src = str(r.get("source") or "")
        if src == "math":
            drops["math_pass_only"] += 1
            continue
        if bool(r.get("has_rollout_error")) or not bool(r.get("judge_parse_ok")):
            drops["rollout_or_judge_err"] += 1
            continue
        y = 1 if (bool(r.get("is_strict_pass")) or bool(r.get("correct_v2"))) else 0
        if y == 1:
            if not (bool(r.get("is_strict_pass")) and bool(r.get("keep_pass"))):
                drops["non_strict_or_unkept_pass"] += 1
                continue
        else:
            dr = str(r.get("drop_reason") or "")
            if bool(r.get("disputed_fail")) or dr in ("disputed_fail", "near_miss", "rollout_error", "judge_parse_fail"):
                drops["noisy_fail_label"] += 1
                continue
            if not bool(r.get("fail_agreed")) and not bool(r.get("keep_fail")):
                drops["unagreed_fail"] += 1
                continue

        msgs = r["messages"] if isinstance(r["messages"], list) else json.loads(r["messages"])
        if len(msgs) < 6:
            drops["ultra_short_lt6"] += 1
            continue

        last_txt = str(msgs[-1].get("content") or "") if msgs else ""
        if GIVEUP_FINAL_RE.search(last_txt[:600]):
            drops["giveup_both"] += 1
            continue
        if is_stale_fanoutqa_2026(src, last_txt):
            drops["fanoutqa_stale_2026_both"] += 1
            continue
        ws_txts = [str(m.get("content") or "") for m in msgs if "WebSurfer" in str(m.get("source") or "")]
        if any(HARNESS_CRASH_RE.search(t[:600]) for t in ws_txts):
            drops["harness_crash_both"] += 1
            continue

        clean_pool.append(_normalize_row(r, strip_terminate=True))

    selected = select_cur8_records(
        clean_pool, seed=seed, max_nonmixed_source_ratio=max_nonmixed_source_ratio
    )

    # Strict invariants: 0 val/eval leakage, 0 duplicate trace IDs, max 1 trace per non-mixed task!
    seen_ids = set()
    t_outs = defaultdict(set)
    t_counts = Counter()
    for rec in selected:
        assert rec["id"] not in seen_ids, f"Duplicate trace id: {rec['id']}"
        seen_ids.add(rec["id"])
        assert rec["task_id"] not in val_tids, f"Val leak: {rec['task_id']}"
        q = _norm_question(rec["question_raw"])
        assert q not in val_qs and q not in eval_qs, f"Eval/Val Q leak: {rec['id']}"
        t_outs[rec["task_id"]].add(int(rec["outcome_y"]))
        t_counts[rec["task_id"]] += 1
    non_mixed_max_dups = max((t_counts[t] for t, s in t_outs.items() if len(s) == 1), default=0)
    assert non_mixed_max_dups <= 1, f"Non-mixed task duplicated: max={non_mixed_max_dups}"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "cur8_debiased_counterfactual.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Full shortcut & coverage audit
    y = np.asarray([int(r["outcome_y"]) for r in selected], dtype=int)
    g = np.asarray([str(r["task_id"]) for r in selected])
    lens = np.asarray([int(r["n_steps"]) for r in selected], dtype=float)
    last_lens = np.asarray([int(r["last_step_chars"]) for r in selected], dtype=float)
    has_coder = np.asarray([1.0 if r["has_coder"] else 0.0 for r in selected], dtype=float)
    src_c = defaultdict(lambda: [0, 0])
    for r in selected:
        src_c[r["source"]][int(r["outcome_y"])] += 1
    src_sc = np.asarray([src_c[r["source"]][1] / max(1, sum(src_c[r["source"]])) for r in selected], dtype=float)
    to_sc = np.asarray([0.0 if bool(r["is_timeout"]) else 1.0 for r in selected], dtype=float)

    mix_sel = {t for t, s in t_outs.items() if s == {0, 1}}
    ws_steps = sum(sum(1 for st in r["steps"] if "WebSurfer" in str(st["agent"])) for r in selected)
    prompts = [str(r.get("prompt") or "")[:1000] for r in selected]
    last1 = [str(r["steps"][-1].get("content") or "")[:1000] if r["steps"] else "" for r in selected]
    p10, p50, p75, p90 = np.percentile(lens, [10, 50, 75, 90])

    manifest = {
        "n_traces": len(selected),
        "n_pass": int(np.sum(y == 1)),
        "n_fail": int(np.sum(y == 0)),
        "n_unique_tasks": len(t_outs),
        "n_mixed_tasks": len(mix_sel),
        "n_mixed_traces": int(sum(1 for r in selected if r["task_id"] in mix_sel)),
        "mixed_trace_frac": float(sum(1 for r in selected if r["task_id"] in mix_sel) / max(1, len(selected))),
        "non_mixed_max_per_task": int(non_mixed_max_dups),
        "total_websurfer_steps": int(ws_steps),
        "n_filesurfer_traces": int(sum(1 for r in selected if r["has_filesurfer"])),
        "n_long_ge30": int(sum(1 for r in selected if r["n_steps"] >= 30)),
        "long_ge30_frac": float(sum(1 for r in selected if r["n_steps"] >= 30) / max(1, len(selected))),
        "steps_p10_p50_p75_p90_max": [float(p10), float(p50), float(p75), float(p90), int(np.max(lens))],
        "med_steps_pass": float(np.median([r["n_steps"] for r in selected if r["outcome_y"] == 1])),
        "med_steps_fail": float(np.median([r["n_steps"] for r in selected if r["outcome_y"] == 0])),
        "med_last_chars_pass": float(np.median([r["last_step_chars"] for r in selected if r["outcome_y"] == 1])),
        "med_last_chars_fail": float(np.median([r["last_step_chars"] for r in selected if r["outcome_y"] == 0])),
        "len_only_auroc": float(roc_auc_score(y, -lens)),
        "last_step_len_auroc": float(roc_auc_score(y, last_lens)),
        "source_only_auroc": float(roc_auc_score(y, src_sc)),
        "timeout_only_auroc": float(roc_auc_score(y, to_sc)),
        "has_coder_auroc": float(roc_auc_score(y, has_coder)),
        "prompt_only_rand_cv_auroc": _tfidf_auroc(prompts, y, None),
        "prompt_only_group_cv_auroc": _tfidf_auroc(prompts, y, g),
        "last1_only_rand_cv_auroc": _tfidf_auroc(last1, y, None),
        "last1_only_group_cv_auroc": _tfidf_auroc(last1, y, g),
        "timeout_pass_fail": [
            int(sum(1 for r in selected if r["outcome_y"] == 1 and r["is_timeout"])),
            int(sum(1 for r in selected if r["outcome_y"] == 0 and r["is_timeout"])),
        ],
        "per_source_fail_pass": {k: v for k, v in sorted(src_c.items())},
        "drops": dict(drops),
        "val_overlap": 0,
        "eval_overlap": 0,
    }
    (out_dir / "cur8_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-parquet", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/raw/train-00000-of-00001.parquet"))
    ap.add_argument("--val-mixed", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl"))
    ap.add_argument("--eval-dir", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval"))
    ap.add_argument("--out-dir", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual"))
    args = ap.parse_args()
    m = build_cur8(args.raw_parquet, args.val_mixed, args.eval_dir, args.out_dir)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
