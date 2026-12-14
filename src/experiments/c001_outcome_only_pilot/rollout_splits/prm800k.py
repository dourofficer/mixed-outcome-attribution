"""Prepare human-labeled PRM800K splits using strictly automatic answer verification for training outcome y.

No human step labels or finish_reason are used to define training outcome_y!
Test split uses PRM800K's official human-labeled test split (failed traces with human first_error_step).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

import sympy as sp


def norm_latex(s: str | None) -> str:
    if not s:
        return ""
    s = str(s).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace(" ", "")
    s = s.rstrip(".")
    # unwrap \boxed{...}
    m = re.fullmatch(r"\\boxed\{(.+)\}", s)
    if m:
        s = m.group(1)
    return s


def try_numeric(s: str) -> sp.Expr | None:
    """Convert simple integers, decimals, and \\frac{a}{b} into sympy expressions."""
    s = norm_latex(s)
    if not s:
        return None
    # Replace \frac{a}{b} with ((a)/(b)) for simple numeric fractions
    frac_pat = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    prev = None
    cur = s
    for _ in range(4):
        if cur == prev:
            break
        prev = cur
        cur = frac_pat.sub(r"((\1)/(\2))", cur)
    if re.fullmatch(r"[0-9+\-*/().]+", cur):
        try:
            return sp.simplify(sp.sympify(cur))
        except Exception:
            return None
    return None


def answers_match(pa: str | None, ga: str | None) -> bool:
    a = norm_latex(pa)
    b = norm_latex(ga)
    if not a or not b:
        return False
    if a == b:
        return True
    ea, eb = try_numeric(a), try_numeric(b)
    if ea is not None and eb is not None:
        try:
            return bool(sp.simplify(ea - eb) == 0)
        except Exception:
            return False
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--n-train-tasks", type=int, default=1500)
    ap.add_argument("--n-val-tasks", type=int, default=300)
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--min-steps", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--max-chars", type=int, default=12000)
    args = ap.parse_args()

    train_by_task: dict[str, list[dict]] = collections.defaultdict(list)
    test_rows: list[dict] = []
    match_vs_err = collections.Counter()

    with args.src.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            steps = r["steps"]
            if not (args.min_steps <= len(steps) <= args.max_steps):
                continue
            if any(not s.strip() for s in steps):
                continue
            if len(r["prompt"]) + sum(len(s) for s in steps) > args.max_chars:
                continue
            meta = r.get("metadata") or {}
            y_auto = int(answers_match(meta.get("pre_generated_answer"), meta.get("gold_answer")))
            match_vs_err[(r["split"], bool(r["has_error"]), y_auto)] += 1
            r["_y_auto"] = y_auto
            if r["split"] == "train":
                train_by_task[r["task_id"]].append(r)
            elif r["split"] == "test":
                test_rows.append(r)

    # Ensure zero task overlap between train and test
    test_tids = {r["task_id"] for r in test_rows}
    for tid in list(train_by_task.keys()):
        if tid in test_tids:
            del train_by_task[tid]

    # Pick tasks with >= 2 traces (preferring natural mix of tasks that have >=2 traces)
    eligible = sorted(tid for tid, rows in train_by_task.items() if len(rows) >= 2)
    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    train_tids = eligible[: args.n_train_tasks]
    val_tids = eligible[args.n_train_tasks : args.n_train_tasks + args.n_val_tasks]

    out_rows: list[dict] = []

    def add_tasks(tids: list[str], split_name: str) -> dict:
        n_pass, n_fail, n_mixed, n_tot = 0, 0, 0, 0
        for tid in tids:
            pool = list(train_by_task[tid])
            rng.shuffle(pool)
            chosen = pool[: args.max_k]
            ys = [r["_y_auto"] for r in chosen]
            p_hat = sum(ys) / len(ys)
            if 0 < sum(ys) < len(ys):
                n_mixed += 1
            for r_idx, (r, y) in enumerate(zip(chosen, ys)):
                n_tot += 1
                n_pass += y
                n_fail += 1 - y
                fe = r["first_error_step"]
                out_rows.append(
                    {
                        "id": r["id"],
                        "task_id": tid,
                        "split": split_name,
                        "rollout_idx": r_idx,
                        "prompt": r["prompt"],
                        "steps": r["steps"],
                        "num_steps": len(r["steps"]),
                        "outcome_y": y,
                        "task_pass_rate": p_hat,
                        "has_error": bool(r["has_error"]),
                        "first_error_step": -1 if fe is None else int(fe),
                        "error_steps": [int(x) for x in (r.get("error_steps") or [])],
                        "subset": r.get("subset", ""),
                        "step_char_lens": [len(s) for s in r["steps"]],
                    }
                )
        return {"tasks": len(tids), "traces": n_tot, "pass": n_pass, "fail": n_fail, "mixed_tasks": n_mixed}

    tr_stat = add_tasks(train_tids, "train_mc")
    va_stat = add_tasks(val_tids, "val")

    # Add official test split (use has_error for human-labeled eval set; store outcome_y = 0 for failed human traces)
    n_test_fail, n_test_early = 0, 0
    for r in test_rows:
        fe = r["first_error_step"]
        y_auto = r["_y_auto"]
        # For test evaluation we evaluate on human-labeled failed traces (has_error=True, first_error_step>=0)
        # Keep outcome_y=0 for has_error=True so get_eval_subset evaluates all human-labeled failures cleanly
        y_eval = 0 if r["has_error"] else 1
        if y_eval == 0 and fe is not None:
            n_test_fail += 1
            if fe < len(r["steps"]) - 1:
                n_test_early += 1
        out_rows.append(
            {
                "id": r["id"],
                "task_id": r["task_id"],
                "split": "test",
                "rollout_idx": 0,
                "prompt": r["prompt"],
                "steps": r["steps"],
                "num_steps": len(r["steps"]),
                "outcome_y": y_eval,
                "outcome_y_auto": y_auto,
                "task_pass_rate": 0.5,
                "has_error": bool(r["has_error"]),
                "first_error_step": -1 if fe is None else int(fe),
                "error_steps": [int(x) for x in (r.get("error_steps") or [])],
                "subset": r.get("subset", ""),
                "step_char_lens": [len(s) for s in r["steps"]],
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "prm800k_splits.jsonl").open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")

    summary = {
        "train_mc": tr_stat,
        "val": va_stat,
        "test": {"traces": len(test_rows), "human_failed_eval": n_test_fail, "early_eval": n_test_early},
        "total_traces": len(out_rows),
        "auto_vs_human_counts": {str(k): v for k, v in match_vs_err.items()},
    }
    (args.out / "prm800k_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
