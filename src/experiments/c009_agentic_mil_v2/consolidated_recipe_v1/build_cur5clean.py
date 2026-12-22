"""Build cur5clean_balanced: surgical high-precision cleanup directly on top of the
cur5_max_clean_balanced.jsonl anchor (4,393 traces) without throwing away cur5's scale.

Removes ONLY confirmed label/harness noise from cur5:
  1. Stale-2026 fanoutqa traces (375 false-negative fails + 55 passes due to 2024->2026 web drift)
  2. WebSurfer Playwright/browser harness crashes (first 600 chars)
  3. Explicit give-up/refusal final-step boilerplate
  4. Pass-only math source (0 fails / 23 passes)
Then preserves all clean mixed-outcome tasks and applies per-source 1:1 length- and timeout-matched
balancing to bring source_only_auroc from 0.669 -> 0.5000 while retaining ~3,000-3,150 unique traces
(~50% larger than cur10).

Inputs
    cur5_jsonl   assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_max_clean_balanced.jsonl
    val_mixed    assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl
    eval_dir     assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval

Outputs
    cur5clean_balanced.jsonl   ~3,000-3,150 unique clean traces (source=0.500, timeout~0.50, len~0.50)
    cur5clean_manifest.json    full coverage & shortcut AUROC audit
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

from src.experiments.c009_agentic_mil_v2.consolidated_recipe_v1.build_cur10 import (
    GIVEUP_FINAL_RE,
    HARNESS_CRASH_RE,
    _norm_question,
    is_stale_fanoutqa_2026,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _last_step_text(row: dict[str, Any]) -> str:
    steps = row.get("steps") or []
    return str((steps[-1].get("content") if steps else "") or "")


def _has_harness_crash(row: dict[str, Any]) -> bool:
    for s in row.get("steps") or []:
        if s.get("canonical_agent") == "WebSurfer":
            if HARNESS_CRASH_RE.search(str(s.get("content") or "")[:600]):
                return True
    return False


def _has_giveup(row: dict[str, Any]) -> bool:
    return bool(GIVEUP_FINAL_RE.search(_last_step_text(row)))


def _pick_length_timeout_matched(
    pool: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Greedily pick len(targets) items from pool matching timeout flag first, then nearest n_steps."""
    avail = list(pool)
    rng.shuffle(avail)
    chosen: list[dict[str, Any]] = []
    target_order = list(targets)
    rng.shuffle(target_order)
    for t in target_order:
        if not avail:
            break
        t_to = bool(t.get("is_timeout"))
        t_len = int(t.get("n_steps") or len(t.get("steps") or []))
        best_idx = 0
        best_key = (10, 10**9)
        for i, cand in enumerate(avail):
            c_to = bool(cand.get("is_timeout"))
            c_len = int(cand.get("n_steps") or len(cand.get("steps") or []))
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


def build_cur5clean(
    cur5_path: Path,
    val_mixed_path: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261218,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    cur5_rows = _read_jsonl(cur5_path)
    val_rows = _read_jsonl(val_mixed_path)
    val_tids = {str(r["task_id"]) for r in val_rows}

    eval_tids: set[str] = set()
    eval_qnorms: set[str] = set()
    for sp in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia"):
        for r in _read_jsonl(eval_dir / f"{sp}.jsonl"):
            eval_tids.add(str(r["task_id"]))
            eval_qnorms.add(_norm_question(str(r.get("question_raw") or r.get("prompt") or "")))

    drops: Counter[str] = Counter()
    clean: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in cur5_rows:
        rid = str(r["id"])
        if rid in seen_ids:
            drops["duplicate_id"] += 1
            continue
        seen_ids.add(rid)
        if str(r["task_id"]) in val_tids or str(r["task_id"]) in eval_tids:
            drops["val_or_eval_overlap"] += 1
            continue
        if _norm_question(str(r.get("question_raw") or r.get("prompt") or "")) in eval_qnorms:
            drops["val_or_eval_overlap"] += 1
            continue
        src = str(r.get("source") or "").lower()
        if src == "math":
            drops["math_pass_only"] += 1
            continue
        if is_stale_fanoutqa_2026(src, _last_step_text(r)):
            drops["fanoutqa_stale_2026"] += 1
            continue
        if _has_harness_crash(r):
            drops["harness_crash"] += 1
            continue
        if _has_giveup(r):
            drops["giveup"] += 1
            continue
        clean.append(r)

    # Identify clean mixed tasks (have >=1 pass AND >=1 fail in clean pool)
    by_tid: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: {0: [], 1: []})
    for r in clean:
        by_tid[str(r["task_id"])][int(r["outcome_y"])].append(r)

    # Per-source 1:1 balancing, prioritizing all mixed-task siblings (exact 1:1 core per mixed task first,
    # then matched mixed extras & unpaired items up to the minority side of each source).
    by_src: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: {0: [], 1: []})
    for r in clean:
        by_src[str(r["source"])][int(r["outcome_y"])].append(r)

    selected: list[dict[str, Any]] = []
    per_source_counts: dict[str, list[int]] = {}
    for src in sorted(by_src.keys()):
        fails_all = by_src[src][0]
        passes_all = by_src[src][1]
        if not fails_all or not passes_all:
            continue

        # Tier 1: paired 1:1 core from every mixed task in this source
        src_tids = sorted({str(r["task_id"]) for r in fails_all} & {str(r["task_id"]) for r in passes_all})
        core_f: list[dict[str, Any]] = []
        core_p: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        for tid in src_tids:
            tf = list(by_tid[tid][0])
            tp = list(by_tid[tid][1])
            rng.shuffle(tf)
            rng.shuffle(tp)
            k = min(len(tf), len(tp))
            for i in range(k):
                core_f.append(tf[i])
                core_p.append(tp[i])
                used_ids.add(str(tf[i]["id"]))
                used_ids.add(str(tp[i]["id"]))

        # Tier 2: remaining unused rows in this source (preferring mixed-task extras before unpaired)
        rem_f = [r for r in fails_all if str(r["id"]) not in used_ids]
        rem_p = [r for r in passes_all if str(r["id"]) not in used_ids]
        mixed_set = set(src_tids)
        rem_f.sort(key=lambda r: (0 if str(r["task_id"]) in mixed_set else 1, rng.random()))
        rem_p.sort(key=lambda r: (0 if str(r["task_id"]) in mixed_set else 1, rng.random()))

        if len(rem_f) <= len(rem_p):
            extra_f = rem_f
            extra_p = _pick_length_timeout_matched(rem_p, extra_f, rng)
        else:
            extra_p = rem_p
            extra_f = _pick_length_timeout_matched(rem_f, extra_p, rng)

        src_f = core_f + extra_f
        src_p = core_p + extra_p
        assert len(src_f) == len(src_p), f"Source {src} imbalanced: {len(src_f)} vs {len(src_p)}"
        per_source_counts[src] = [len(src_f), len(src_p)]
        selected.extend(src_f)
        selected.extend(src_p)

    rng.shuffle(selected)

    # Shortcut & quality audit
    y = np.array([int(r["outcome_y"]) for r in selected], dtype=np.int64)
    groups = np.array([str(r["task_id"]) for r in selected])
    lens = np.array([int(r.get("n_steps") or len(r.get("steps") or [])) for r in selected], dtype=np.float64)
    tos = np.array([1.0 if r.get("is_timeout") else 0.0 for r in selected], dtype=np.float64)
    src_rates = {s: (c[1] / (c[0] + c[1])) for s, c in per_source_counts.items()}
    src_score = np.array([src_rates[str(r["source"])] for r in selected], dtype=np.float64)
    last_lens = np.array([len(_last_step_text(r)) for r in selected], dtype=np.float64)

    sel_by_tid: dict[str, set[int]] = defaultdict(set)
    for r in selected:
        sel_by_tid[str(r["task_id"])].add(int(r["outcome_y"]))
    mixed_tids = {t for t, ys in sel_by_tid.items() if len(ys) == 2}
    n_mixed_traces = sum(1 for r in selected if str(r["task_id"]) in mixed_tids)

    prompt_rand_auc, prompt_grp_auc = _cv_text_auroc(
        [str(r.get("prompt") or "") for r in selected], y, groups
    )
    last1_rand_auc, last1_grp_auc = _cv_text_auroc(
        [_last_step_text(r) for r in selected], y, groups
    )

    ws_steps = sum(
        1 for r in selected for s in (r.get("steps") or []) if s.get("canonical_agent") == "WebSurfer"
    )
    fs_traces = sum(
        1 for r in selected if any(s.get("canonical_agent") == "FileSurfer" for s in (r.get("steps") or []))
    )
    coder_traces = sum(
        1 for r in selected if any(s.get("canonical_agent") == "Coder" for s in (r.get("steps") or []))
    )
    val_ov = sum(1 for r in selected if str(r["task_id"]) in val_tids)
    eval_ov = sum(
        1
        for r in selected
        if str(r["task_id"]) in eval_tids
        or _norm_question(str(r.get("question_raw") or r.get("prompt") or "")) in eval_qnorms
    )
    assert val_ov == 0 and eval_ov == 0, f"Leakage detected: val={val_ov}, eval={eval_ov}"

    out_jsonl = out_dir / "cur5clean_balanced.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "source_base": str(cur5_path),
        "n_traces": len(selected),
        "n_pass": int((y == 1).sum()),
        "n_fail": int((y == 0).sum()),
        "n_unique_tasks": len(sel_by_tid),
        "n_mixed_tasks": len(mixed_tids),
        "n_mixed_traces": int(n_mixed_traces),
        "mixed_trace_frac": float(n_mixed_traces / max(1, len(selected))),
        "total_websurfer_steps": int(ws_steps),
        "n_filesurfer_traces": int(fs_traces),
        "n_coder_traces": int(coder_traces),
        "med_steps_pass": float(np.median(lens[y == 1])),
        "med_steps_fail": float(np.median(lens[y == 0])),
        "len_only_auroc": float(roc_auc_score(y, lens)),
        "last_step_len_auroc": float(roc_auc_score(y, last_lens)),
        "source_only_auroc": float(roc_auc_score(y, src_score)),
        "timeout_only_auroc": float(roc_auc_score(y, tos)),
        "timeout_fail_pass": [
            int(((tos == 1) & (y == 0)).sum()),
            int(((tos == 1) & (y == 1)).sum()),
        ],
        "prompt_only_rand_cv_auroc": prompt_rand_auc,
        "prompt_only_group_cv_auroc": prompt_grp_auc,
        "last1_only_rand_cv_auroc": last1_rand_auc,
        "last1_only_group_cv_auroc": last1_grp_auc,
        "per_source_fail_pass": per_source_counts,
        "drops": dict(drops),
        "val_overlap": int(val_ov),
        "eval_overlap": int(eval_ov),
        "output_path": str(out_jsonl),
    }
    (out_dir / "cur5clean_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cur5",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_max_clean_balanced.jsonl"),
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
        default=Path("assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1"),
    )
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()
    m = build_cur5clean(args.cur5, args.val_mixed, args.eval_dir, args.out_dir, seed=args.seed)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
