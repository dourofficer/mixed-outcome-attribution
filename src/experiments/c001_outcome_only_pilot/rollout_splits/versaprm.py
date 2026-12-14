"""Prepare strictly task-disjoint VersaPRM splits for M1 vs M3 mixed-outcome experiments.

Creates:
  - train_mc:       1,000 tasks x 8 rollouts = 8,000 traces (natural pass-rate mix)
  - train_k1_extra: 3,000 disjoint tasks x 1 rollout = 3,000 traces (for fixed-budget (4000,1) ablation)
  - val:              250 tasks x 8 rollouts = 2,000 traces
  - test:             250 tasks x 8 rollouts = 2,000 traces
Total: 15,000 traces, strictly task-disjoint across all splits.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--n-train-mc", type=int, default=1000)
    ap.add_argument("--n-train-k1-extra", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=250)
    ap.add_argument("--n-test", type=int, default=250)
    ap.add_argument("--k-mc", type=int, default=8)
    ap.add_argument("--min-steps", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-chars", type=int, default=12000)
    args = ap.parse_args()

    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    seen = 0
    kept = 0
    with args.src.open("r", encoding="utf-8") as f:
        for line in f:
            seen += 1
            r = json.loads(line)
            steps = r["steps"]
            if not (args.min_steps <= len(steps) <= args.max_steps):
                continue
            if any(not s.strip() for s in steps):
                continue
            n_chars = len(r["prompt"]) + sum(len(s) for s in steps)
            if n_chars > args.max_chars:
                continue
            meta = r.get("metadata") or {}
            if "final_answer_correct" not in meta:
                continue
            kept += 1
            by_task[r["task_id"]].append(r)

    eligible_mc = sorted(tid for tid, rows in by_task.items() if len(rows) >= args.k_mc)
    rng = random.Random(args.seed)
    rng.shuffle(eligible_mc)

    need_mc = args.n_train_mc + args.n_val + args.n_test
    assert len(eligible_mc) >= need_mc, f"Only {len(eligible_mc)} tasks with K>={args.k_mc}, need {need_mc}"

    train_mc_tids = eligible_mc[: args.n_train_mc]
    val_tids = eligible_mc[args.n_train_mc : args.n_train_mc + args.n_val]
    test_tids = eligible_mc[args.n_train_mc + args.n_val : need_mc]
    used = set(train_mc_tids) | set(val_tids) | set(test_tids)

    remaining_tids = sorted(tid for tid in by_task.keys() if tid not in used)
    rng.shuffle(remaining_tids)
    assert len(remaining_tids) >= args.n_train_k1_extra, (
        f"Only {len(remaining_tids)} extra tasks, need {args.n_train_k1_extra}"
    )
    train_k1_extra_tids = remaining_tids[: args.n_train_k1_extra]

    # Verify strict task disjointness
    assert not (set(train_mc_tids) & set(val_tids))
    assert not (set(train_mc_tids) & set(test_tids))
    assert not (set(val_tids) & set(test_tids))
    assert not (set(train_k1_extra_tids) & used)

    out_rows: list[dict] = []

    def add_group(tids: list[str], split_name: str, k: int) -> dict:
        n_pass, n_fail, n_mixed, n_all_pass, n_all_fail = 0, 0, 0, 0, 0
        n_eval_fail, n_eval_early = 0, 0
        for tid in tids:
            pool = list(by_task[tid])
            rng.shuffle(pool)
            chosen = pool[:k]
            ys = [int(bool(r["metadata"]["final_answer_correct"])) for r in chosen]
            p_hat = sum(ys) / len(ys)
            if p_hat == 1.0:
                n_all_pass += 1
            elif p_hat == 0.0:
                n_all_fail += 1
            else:
                n_mixed += 1
            for r_idx, (r, y) in enumerate(zip(chosen, ys)):
                if y == 1:
                    n_pass += 1
                else:
                    n_fail += 1
                fe = r["first_error_step"]
                if y == 0 and fe is not None:
                    n_eval_fail += 1
                    if fe < len(r["steps"]) - 1:
                        n_eval_early += 1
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
        return {
            "tasks": len(tids),
            "traces": len(tids) * k,
            "k": k,
            "pass_traces": n_pass,
            "fail_traces": n_fail,
            "mixed_tasks": n_mixed,
            "all_pass_tasks": n_all_pass,
            "all_fail_tasks": n_all_fail,
            "eval_failed_with_label": n_eval_fail,
            "eval_early_failed_with_label": n_eval_early,
        }

    stats = {
        "source": str(args.src),
        "seen_traces": seen,
        "kept_traces": kept,
        "splits": {
            "train_mc": add_group(train_mc_tids, "train_mc", args.k_mc),
            "train_k1_extra": add_group(train_k1_extra_tids, "train_k1_extra", 1),
            "val": add_group(val_tids, "val", args.k_mc),
            "test": add_group(test_tids, "test", args.k_mc),
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out / "versaprm_splits.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")
    (args.out / "versaprm_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
