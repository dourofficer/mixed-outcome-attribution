"""Build cur5_max_clean_balanced for C009 Stage C (cur5_scale_and_anticascade).

Inputs
    raw_parquet     cached trajectories-v2 parquet from Exp 1 (11,092 rows)
    val_mixed       frozen canonical val_mixed.jsonl (356 rows, 110 tasks — strictly excluded)
    cur4_jsonl      frozen cur4_expanded_web_balanced.jsonl (3,201 rows — preserved as exact core)
    eval_dir        OOD eval JSONLs (verified 0 task/question overlap)

Outputs
    cur5_max_clean_balanced.jsonl   expanded length-balanced non-timeout pure-agentic curation (~4.6k-5.4k traces)
    cur5_manifest.json              exact counts, Len-Only AUROC, timeout ratio, role distribution, 0-leakage check
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from src.utils.agentic_v2 import (
    canonicalize_agent,
    is_scoreable_agent,
    split_action_and_tool_output,
    strip_termination_boilerplate,
)


def _norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())).strip()


def _is_timeout_v2(row: dict[str, Any]) -> bool:
    if int(row.get("n_rounds") or 0) >= 20:
        return True
    term = (str(row.get("termination_reason") or "") + " " + str(row.get("stop_reason") or "")).lower()
    return ("max round" in term) or ("max turn" in term) or ("max_round" in term)


def _normalize_v2_row(r: dict[str, Any], *, strip_terminate: bool = True) -> dict[str, Any]:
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
    return {
        "id": str(r["trajectory_id"]),
        "task_id": str(r["task_id"]),
        "source": src,
        "domain_group": domain_group,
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
        "task_is_mixed_strict_v2": bool(r.get("task_is_mixed_strict_v2")),
        "task_is_mixed_v2": bool(r.get("task_is_mixed_v2")),
        "n_rounds": int(r.get("n_rounds") or 0),
        "n_steps": len(steps),
        "n_scoreable": int(sum(sc_mask)),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_cur5(
    raw_parquet: Path,
    val_mixed_path: Path,
    cur4_path: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261218,
    min_scoreable: int = 5,
    max_scoreable: int = 80,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    val_rows = _read_jsonl(val_mixed_path)
    val_tids = {r["task_id"] for r in val_rows}
    cur4_rows = _read_jsonl(cur4_path)
    cur4_ids = {r["id"] for r in cur4_rows}

    eval_tids: set[str] = set()
    eval_qnorms: set[str] = set()
    for sp in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia"):
        for r in _read_jsonl(eval_dir / f"{sp}.jsonl"):
            eval_tids.add(str(r["task_id"]))
            eval_qnorms.add(_norm_question(str(r.get("question_raw") or r.get("prompt") or "")))

    raw_rows = pq.read_table(raw_parquet).to_pylist()
    all_recs = [_normalize_v2_row(r, strip_terminate=True) for r in raw_rows]

    # Collect clean, unused non-timeout candidates outside val_mixed & cur4
    unused_fails: list[dict[str, Any]] = []
    unused_passes: list[dict[str, Any]] = []
    for r in all_recs:
        if r["id"] in cur4_ids or r["task_id"] in val_tids:
            continue
        if r["has_rollout_error"] or not r["judge_parse_ok"] or r["disputed_fail"]:
            continue
        if r["is_timeout"]:
            continue
        nsc = int(r["n_scoreable"])
        if not (min_scoreable <= nsc <= max_scoreable):
            continue
        qn = _norm_question(str(r.get("question_raw") or r.get("prompt") or ""))
        if r["task_id"] in eval_tids or qn in eval_qnorms:
            continue
        if r["outcome_y"] == 0 and r["fail_agreed"]:
            unused_fails.append(r)
        elif r["outcome_y"] == 1 and r["is_strict_pass"]:
            unused_passes.append(r)

    # Fine-grained length bins for 1-to-1 length-balanced matching
    bins = [0, 6, 8, 10, 12, 15, 18, 22, 26, 30, 36, 42, 50, 65, 999]

    def _bin_idx(n_sc: int) -> int:
        return max(0, min(len(bins) - 2, bisect.bisect_right(bins, n_sc) - 1))

    def _has_agent(rec: dict[str, Any], name: str) -> bool:
        return any(str(s.get("canonical_agent") or "") == name for s in rec["steps"])

    # Prioritize FileSurfer & WebSurfer fails first, matching 1-to-1 with passes in the SAME length bin
    # (preferring same domain_group first, then any domain_group in exact same length bin, then +/-1 bin)
    pass_by_dom_bin: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    pass_by_bin: dict[int, list[dict[str, Any]]] = defaultdict(list)
    unused_passes.sort(key=lambda x: (0 if _has_agent(x, "FileSurfer") else (1 if _has_agent(x, "WebSurfer") else 2), x["id"]))
    rng.shuffle(unused_passes)
    # Keep FileSurfer passes at the pop-end so they get selected first
    unused_passes.sort(key=lambda x: (1 if _has_agent(x, "FileSurfer") else 0))

    used_pass_ids: set[str] = set()
    for p in unused_passes:
        b = _bin_idx(int(p["n_scoreable"]))
        pass_by_dom_bin[(str(p["domain_group"]), b)].append(p)
        pass_by_bin[b].append(p)

    def _pop_pass(dom: str, b: int) -> dict[str, Any] | None:
        # 1. Exact (dom, b), 2. Exact b any dom, 3. (dom, b+/-1), 4. b+/-1 any dom
        for key in [(dom, b)]:
            pool = pass_by_dom_bin[key]
            while pool:
                cand = pool.pop()
                if cand["id"] not in used_pass_ids:
                    used_pass_ids.add(cand["id"])
                    return cand
        for nb in (b, b - 1, b + 1):
            if 0 <= nb <= len(bins) - 2:
                pool = pass_by_dom_bin[(dom, nb)]
                while pool:
                    cand = pool.pop()
                    if cand["id"] not in used_pass_ids:
                        used_pass_ids.add(cand["id"])
                        return cand
                pool2 = pass_by_bin[nb]
                while pool2:
                    cand = pool2.pop()
                    if cand["id"] not in used_pass_ids:
                        used_pass_ids.add(cand["id"])
                        return cand
        return None

    rng.shuffle(unused_fails)
    unused_fails.sort(key=lambda x: (0 if _has_agent(x, "FileSurfer") else (1 if _has_agent(x, "WebSurfer") else 2)))

    added_fails: list[dict[str, Any]] = []
    added_passes: list[dict[str, Any]] = []
    for f in unused_fails:
        p = _pop_pass(str(f["domain_group"]), _bin_idx(int(f["n_scoreable"])))
        if p is not None:
            added_fails.append(f)
            added_passes.append(p)

    combined = list(cur4_rows) + added_fails + added_passes
    combined.sort(key=lambda x: x["id"])

    # Verify strict 0 leakage & 0 val overlap
    c_tids = {r["task_id"] for r in combined}
    c_qnorms = {_norm_question(str(r.get("question_raw") or r.get("prompt") or "")) for r in combined}
    assert len(c_tids & val_tids) == 0, "Val overlap!"
    assert len(c_tids & eval_tids) == 0, "Eval task_id overlap!"
    assert len(c_qnorms & eval_qnorms) == 0, "Eval question overlap!"

    out_jsonl = out_dir / "cur5_max_clean_balanced.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for r in combined:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    ys = np.array([int(r["outcome_y"]) for r in combined])
    lens = np.array([int(r["n_scoreable"]) for r in combined])
    len_auroc = float(roc_auc_score(1 - ys, lens))
    n_pass = int(np.sum(ys == 1))
    n_fail = int(np.sum(ys == 0))
    n_to_fail = sum(1 for r in combined if r["outcome_y"] == 0 and r.get("is_timeout"))
    n_web = sum(1 for r in combined if _has_agent(r, "WebSurfer"))
    n_fs = sum(1 for r in combined if _has_agent(r, "FileSurfer"))
    n_cod = sum(1 for r in combined if _has_agent(r, "Coder") or _has_agent(r, "Assistant"))
    dom_counts = Counter(str(r.get("domain_group") or "unknown") for r in combined)

    manifest = {
        "n_total": len(combined),
        "n_cur4_core": len(cur4_rows),
        "n_added_pairs": len(added_fails),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_tasks": len(c_tids),
        "timeout_fail_frac": round(n_to_fail / max(1, n_fail), 4),
        "med_steps_pass": float(np.median(lens[ys == 1])),
        "med_steps_fail": float(np.median(lens[ys == 0])),
        "len_only_auroc": round(len_auroc, 4),
        "web_traces": n_web,
        "web_frac": round(n_web / len(combined), 4),
        "filesurfer_traces": n_fs,
        "coder_traces": n_cod,
        "domain_counts": dict(dom_counts),
        "val_overlap": 0,
        "eval_overlap": 0,
        "output_path": str(out_jsonl),
    }
    (out_dir / "cur5_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-parquet", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/raw/train-00000-of-00001.parquet"))
    ap.add_argument("--val-mixed", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl"))
    ap.add_argument("--cur4", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/curations/cur4_expanded_web_balanced.jsonl"))
    ap.add_argument("--eval-dir", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval"))
    ap.add_argument("--out-dir", type=Path, default=Path("assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade"))
    args = ap.parse_args()
    build_cur5(args.raw_parquet, args.val_mixed, args.cur4, args.eval_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
