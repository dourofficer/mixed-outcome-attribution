"""Build a clean ActPRM K=2 dataset pool from all 198,558 valid exact_k=2 tasks.

Pipeline:
  1. Same structural filter as actprm_auto_outcome_k2_v1 (3<=steps<=30, no empty steps,
     <=12,000 chars, non-empty gold_answer, exact_k=2) -> 198,558 tasks (397,116 traces).
  2. Filter out MCQ, Yes/No, True/False, and ungradeable / long / unparseable gold_answer tasks.
  3. Require extractable \\boxed{...} in the last 2 steps of both rollouts.
  4. Grade outcome_y with upgraded symbolic/LaTeX verifier (answers_match_v2).
  5. Filter out tasks where either rollout has disagreement between outcome_y and first_error_step
     (emulating a strong outcome verifier).
  6. Keep strict task-ID disjointness from locked actprm_auto_outcome_k2_v1 val (3,000 tasks)
     and test (2,000 tasks).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import time
from pathlib import Path

import numpy as np

from src.experiments.c003_sibling_divergence_distillation.actprm_prep.splits import (
    answers_match as answers_match_v1,
)
from src.utils.math_grader import (
    answers_match_v2,
    extract_boxed_from_steps,
    is_mcq_or_boolean_task,
    is_parseable_gold_expr,
    is_ungradeable_gold,
)


def _process_chunk(tasks: list[tuple[str, list[dict]]]) -> dict:
    drop_counts: collections.Counter[str] = collections.Counter()
    old_agree = collections.Counter()
    new_agree = collections.Counter()
    kept_tasks: list[tuple[str, list[dict], list[int]]] = []
    trace_level_kept = 0
    trace_level_total_after_c = 0

    for tid, rows in tasks:
        prompt = rows[0]["prompt"]
        gold = (rows[0].get("metadata") or {}).get("gold_answer") or ""

        r_mcq = is_mcq_or_boolean_task(prompt, gold)
        if r_mcq is not None:
            drop_counts[f"filter_a:{r_mcq}"] += 1
            continue

        r_ung = is_ungradeable_gold(gold)
        if r_ung is not None:
            drop_counts[f"filter_b:{r_ung}"] += 1
            continue

        if not is_parseable_gold_expr(gold):
            drop_counts["filter_b:unparseable_gold"] += 1
            continue

        preds = [extract_boxed_from_steps(r["steps"], last_n=2) for r in rows]
        if any(not p for p in preds):
            drop_counts["filter_c:missing_boxed"] += 1
            continue

        ys_old = [int(answers_match_v1(p, gold)) for p in preds]
        ys_new = [int(answers_match_v2(p, gold)) for p in preds]

        disagree_any = False
        for r, yo, yn in zip(rows, ys_old, ys_new):
            trace_level_total_after_c += 1
            has_err = r.get("first_error_step") is not None
            old_agree[(yo, has_err)] += 1
            new_agree[(yn, has_err)] += 1
            ok = (yn == 1 and not has_err) or (yn == 0 and has_err)
            if ok:
                trace_level_kept += 1
            else:
                disagree_any = True

        if disagree_any:
            # Categorize the disagreement reason at task level
            has_y0_noerr = any(yn == 0 and r.get("first_error_step") is None for r, yn in zip(rows, ys_new))
            has_y1_err = any(yn == 1 and r.get("first_error_step") is not None for r, yn in zip(rows, ys_new))
            if has_y0_noerr and has_y1_err:
                drop_counts["filter_d:disagree_both"] += 1
            elif has_y0_noerr:
                drop_counts["filter_d:disagree_y0_fe_none"] += 1
            else:
                drop_counts["filter_d:disagree_y1_fe_ge0"] += 1
            continue

        kept_tasks.append((tid, rows, ys_new))

    return {
        "drop_counts": dict(drop_counts),
        "old_agree": {f"y{k[0]}_err{int(k[1])}": v for k, v in old_agree.items()},
        "new_agree": {f"y{k[0]}_err{int(k[1])}": v for k, v in new_agree.items()},
        "trace_level_kept": trace_level_kept,
        "trace_level_total_after_c": trace_level_total_after_c,
        "kept_tasks": kept_tasks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=Path("data/lrm_traces/normalized/actprm/data.jsonl"))
    ap.add_argument(
        "--locked-splits",
        type=Path,
        default=Path("assets/experiments/c003_sibling_divergence_distillation/actprm_prep/actprm_splits.jsonl"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("assets/experiments/c005_discriminative_step_lora/actprm_clean_prep"),
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-steps", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-chars", type=int, default=12000)
    ap.add_argument("--exact-k", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    locked_val_tids: set[str] = set()
    locked_test_tids: set[str] = set()
    locked_train_tids: set[str] = set()
    with args.locked_splits.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "val":
                locked_val_tids.add(r["task_id"])
            elif r["split"] == "test":
                locked_test_tids.add(r["task_id"])
            elif r["split"] == "train_mc":
                locked_train_tids.add(r["task_id"])
    print(
        f"[actprm_clean_prep] Loaded locked task IDs: train={len(locked_train_tids)}, "
        f"val={len(locked_val_tids)}, test={len(locked_test_tids)}",
        flush=True,
    )

    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    seen, kept = 0, 0
    with args.src.open("r", encoding="utf-8") as f:
        for line in f:
            seen += 1
            r = json.loads(line)
            steps = r["steps"]
            if not (args.min_steps <= len(steps) <= args.max_steps):
                continue
            if any(not s.strip() for s in steps):
                continue
            if len(r["prompt"]) + sum(len(s) for s in steps) > args.max_chars:
                continue
            meta = r.get("metadata") or {}
            if not meta.get("gold_answer"):
                continue
            kept += 1
            by_task[r["task_id"]].append(r)

    eligible_tasks = [(tid, by_task[tid]) for tid in sorted(by_task) if len(by_task[tid]) == args.exact_k]
    print(
        f"[actprm_clean_prep] Stage 1 complete in {time.time()-t0:.1f}s: "
        f"seen={seen}, kept={kept}, exact_k={args.exact_k} tasks={len(eligible_tasks)}",
        flush=True,
    )

    # Process in parallel chunks
    chunk_size = max(1, (len(eligible_tasks) + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [eligible_tasks[i : i + chunk_size] for i in range(0, len(eligible_tasks), chunk_size)]

    drop_counts: collections.Counter[str] = collections.Counter()
    old_agree: collections.Counter[str] = collections.Counter()
    new_agree: collections.Counter[str] = collections.Counter()
    trace_level_kept = 0
    trace_level_total_after_c = 0
    kept_tasks: list[tuple[str, list[dict], list[int]]] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_chunk, ch) for ch in chunks]
        for done_idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            drop_counts.update(res["drop_counts"])
            old_agree.update(res["old_agree"])
            new_agree.update(res["new_agree"])
            trace_level_kept += res["trace_level_kept"]
            trace_level_total_after_c += res["trace_level_total_after_c"]
            kept_tasks.extend(res["kept_tasks"])
            if done_idx % 8 == 0 or done_idx == len(futs):
                print(
                    f"[actprm_clean_prep] chunk {done_idx}/{len(futs)} ({time.time()-t0:.1f}s) "
                    f"clean_tasks_so_far={len(kept_tasks):,}",
                    flush=True,
                )
    kept_tasks.sort(key=lambda x: x[0])

    print(
        f"[actprm_clean_prep] Filtering & grading complete in {time.time()-t0:.1f}s: "
        f"clean exact_k=2 tasks={len(kept_tasks)} ({len(kept_tasks)*2} traces)",
        flush=True,
    )

    # Split into train_pool (disjoint from locked val & test), locked_val_clean, locked_test_clean
    args.out.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out / "actprm_clean_pool.jsonl"

    split_stats: dict[str, dict] = {}
    for sname in ("train_pool", "locked_val_clean", "locked_test_clean"):
        split_stats[sname] = {
            "tasks": 0,
            "traces": 0,
            "pass_traces": 0,
            "fail_traces": 0,
            "mixed_tasks": 0,
            "all_pass_tasks": 0,
            "all_fail_tasks": 0,
            "early_fail_traces": 0,
            "last_step_fail_traces": 0,
            "step_counts": [],
            "step_char_lens": [],
            "fe_positions": [],
        }

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for tid, rows, ys in kept_tasks:
            if tid in locked_val_tids:
                sname = "locked_val_clean"
            elif tid in locked_test_tids:
                sname = "locked_test_clean"
            else:
                sname = "train_pool"
            st = split_stats[sname]
            st["tasks"] += 1
            st["traces"] += len(rows)
            p_hat = sum(ys) / len(ys)
            if p_hat == 1.0:
                st["all_pass_tasks"] += 1
            elif p_hat == 0.0:
                st["all_fail_tasks"] += 1
            else:
                st["mixed_tasks"] += 1

            for r_idx, (r, y) in enumerate(zip(rows, ys)):
                fe = -1 if r["first_error_step"] is None else int(r["first_error_step"])
                n_s = len(r["steps"])
                if y == 1:
                    st["pass_traces"] += 1
                else:
                    st["fail_traces"] += 1
                    if fe < n_s - 1:
                        st["early_fail_traces"] += 1
                    else:
                        st["last_step_fail_traces"] += 1
                    st["fe_positions"].append(fe / max(1, n_s - 1))
                st["step_counts"].append(n_s)
                st["step_char_lens"].extend(len(s) for s in r["steps"])

                rec = {
                    "id": r["id"],
                    "task_id": tid,
                    "split": sname,
                    "rollout_idx": r_idx,
                    "prompt": r["prompt"],
                    "steps": r["steps"],
                    "num_steps": n_s,
                    "outcome_y": int(y),
                    "task_pass_rate": float(p_hat),
                    "has_error": bool(r["has_error"]),
                    "first_error_step": fe,
                    "error_steps": [int(x) for x in (r.get("error_steps") or [])],
                    "subset": r.get("subset", ""),
                    "step_char_lens": [len(s) for s in r["steps"]],
                }
                fout.write(json.dumps(rec) + "\n")

    # Summarize distributions
    summary_splits = {}
    for sname, st in split_stats.items():
        sc = np.array(st["step_counts"], dtype=np.float64) if st["step_counts"] else np.array([0.0])
        cl = np.array(st["step_char_lens"], dtype=np.float64) if st["step_char_lens"] else np.array([0.0])
        fp = np.array(st["fe_positions"], dtype=np.float64) if st["fe_positions"] else np.array([0.0])
        summary_splits[sname] = {
            "tasks": st["tasks"],
            "traces": st["traces"],
            "pass_traces": st["pass_traces"],
            "fail_traces": st["fail_traces"],
            "pass_rate": round(st["pass_traces"] / max(1, st["traces"]), 4),
            "mixed_tasks": st["mixed_tasks"],
            "mixed_rate": round(st["mixed_tasks"] / max(1, st["tasks"]), 4),
            "all_pass_tasks": st["all_pass_tasks"],
            "all_fail_tasks": st["all_fail_tasks"],
            "early_fail_traces": st["early_fail_traces"],
            "last_step_fail_traces": st["last_step_fail_traces"],
            "early_fail_rate": round(st["early_fail_traces"] / max(1, st["fail_traces"]), 4),
            "steps_mean": round(float(sc.mean()), 2),
            "steps_median": round(float(np.median(sc)), 1),
            "steps_p90": round(float(np.percentile(sc, 90)), 1),
            "step_chars_mean": round(float(cl.mean()), 1),
            "step_chars_median": round(float(np.median(cl)), 1),
            "fe_rel_pos_mean": round(float(fp.mean()), 3),
        }

    # Compute funnel totals
    n_start = len(eligible_tasks)
    drop_a = sum(v for k, v in drop_counts.items() if k.startswith("filter_a:"))
    drop_b = sum(v for k, v in drop_counts.items() if k.startswith("filter_b:"))
    drop_c = sum(v for k, v in drop_counts.items() if k.startswith("filter_c:"))
    drop_d = sum(v for k, v in drop_counts.items() if k.startswith("filter_d:"))
    after_a = n_start - drop_a
    after_b = after_a - drop_b
    after_c = after_b - drop_c
    after_d = after_c - drop_d
    assert after_d == len(kept_tasks)

    old_tot = sum(old_agree.values())
    new_tot = sum(new_agree.values())
    old_dis = old_agree["y0_err0"] + old_agree["y1_err1"]
    new_dis = new_agree["y0_err0"] + new_agree["y1_err1"]

    summary = {
        "source": str(args.src),
        "elapsed_sec": round(time.time() - t0, 1),
        "stage1_raw_traces": seen,
        "stage1_filtered_traces": kept,
        "stage1_exact_k2_tasks": n_start,
        "funnel_tasks": {
            "start_exact_k2": n_start,
            "after_filter_a_no_mcq_bool": after_a,
            "after_filter_b_parseable_gold": after_b,
            "after_filter_c_has_boxed": after_c,
            "after_filter_d_outcome_step_agree": after_d,
        },
        "drop_reasons_tasks": dict(sorted(drop_counts.items())),
        "grader_comparison_after_filter_c_traces": {
            "total_traces": new_tot,
            "old_grader": dict(sorted(old_agree.items())),
            "old_disagreement_rate": round(old_dis / max(1, old_tot), 4),
            "old_y0_noerr_rate_of_y0": round(old_agree["y0_err0"] / max(1, old_agree["y0_err0"] + old_agree["y0_err1"]), 4),
            "new_grader": dict(sorted(new_agree.items())),
            "new_disagreement_rate": round(new_dis / max(1, new_tot), 4),
            "new_y0_noerr_rate_of_y0": round(new_agree["y0_err0"] / max(1, new_agree["y0_err0"] + new_agree["y0_err1"]), 4),
            "trace_level_agree_kept": trace_level_kept,
            "trace_level_agree_rate": round(trace_level_kept / max(1, trace_level_total_after_c), 4),
        },
        "splits": summary_splits,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Clean ActPRM K=2 Pool Summary",
        "",
        "## Task Filtering Funnel (starting from `198,558` valid `exact_k = 2` tasks)",
        "",
        "| Stage | Surviving Tasks | Surviving Traces | Dropped Tasks |",
        "| --- | ---: | ---: | ---: |",
        f"| Stage 1 (`3–30` steps, `≤12k` chars, `gold_answer`, `exact_k=2`) | {n_start:,} | {n_start*2:,} | — |",
        f"| Filter A (drop MCQ `A–E`, `Yes/No`, `True/False`) | {after_a:,} | {after_a*2:,} | -{drop_a:,} |",
        f"| Filter B (drop long/prose/array/unparseable `gold_answer`) | {after_b:,} | {after_b*2:,} | -{drop_b:,} |",
        f"| Filter C (require extractable `\\boxed{{...}}` in last 2 steps) | {after_c:,} | {after_c*2:,} | -{drop_c:,} |",
        f"| Filter D (drop `outcome_y` vs. `first_error_step` disagreements, both rollouts) | **{after_d:,}** | **{after_d*2:,}** | -{drop_d:,} |",
        "",
        "## Grader Upgrade Impact (on all traces passing Filters A–C, before Filter D)",
        "",
        f"- Old regex/numeric grader (`splits.py`): disagreement = **{100*summary['grader_comparison_after_filter_c_traces']['old_disagreement_rate']:.2f}%** (`y=0, fe=-1` = `{old_agree['y0_err0']:,}`, `y=1, fe>=0` = `{old_agree['y1_err1']:,}`)",
        f"- Upgraded symbolic grader (`math_grader.py`): disagreement = **{100*summary['grader_comparison_after_filter_c_traces']['new_disagreement_rate']:.2f}%** (`y=0, fe=-1` = `{new_agree['y0_err0']:,}`, `y=1, fe>=0` = `{new_agree['y1_err1']:,}`)",
        "",
        "## Resulting Clean Pool Splits (strictly task-disjoint from locked `actprm_auto_outcome_k2_v1` `val` & `test`)",
        "",
        "| Pool Split | Tasks | Traces | Pass (%) | Fail | Mixed Tasks (%) | All-Pass | All-Fail | Early Fails (%) | Steps Mean/Med |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sname, s in summary_splits.items():
        lines.append(
            f"| `{sname}` | **{s['tasks']:,}** | **{s['traces']:,}** | {s['pass_traces']:,} ({100*s['pass_rate']:.1f}%) | "
            f"{s['fail_traces']:,} | **{s['mixed_tasks']:,}** ({100*s['mixed_rate']:.1f}%) | "
            f"{s['all_pass_tasks']:,} | {s['all_fail_tasks']:,} | {s['early_fail_traces']:,} ({100*s['early_fail_rate']:.1f}%) | "
            f"{s['steps_mean']:.1f} / {s['steps_median']:.0f} |"
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
