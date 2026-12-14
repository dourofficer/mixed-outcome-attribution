"""Build nested 10,000-task and 5,000-task mixed clean ActPRM splits with natural clean val/test.

Reads assets/experiments/c005_discriminative_step_lora/actprm_clean_prep/actprm_clean_pool.jsonl
and writes:
  - actprm_clean_mixed_10k_splits.jsonl  (10,000 mixed train tasks + 1,192 natural clean val + 829 natural clean test)
  - actprm_clean_mixed_5k_splits.jsonl   (first 5,000 mixed train tasks [nested subset] + same val + same test)
  - splits_summary.json / splits_summary.md
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import numpy as np


def _summarize_rows(rows: list[dict]) -> dict:
    by_t: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_t[r["task_id"]].append(r)
    n_pass = sum(int(r["outcome_y"]) == 1 for r in rows)
    n_fail = len(rows) - n_pass
    n_mix = sum(
        0 < sum(int(r["outcome_y"]) for r in grp) < len(grp)
        for grp in by_t.values()
    )
    n_ap = sum(all(int(r["outcome_y"]) == 1 for r in grp) for grp in by_t.values())
    n_af = sum(all(int(r["outcome_y"]) == 0 for r in grp) for grp in by_t.values())

    early_fails, last_fails = 0, 0
    fe_pos: list[float] = []
    step_counts: list[int] = []
    step_chars: list[int] = []
    disagree = 0
    for r in rows:
        y = int(r["outcome_y"])
        fe = int(r["first_error_step"])
        n_s = len(r["steps"])
        step_counts.append(n_s)
        step_chars.extend(len(s) for s in r["steps"])
        if (y == 1 and fe >= 0) or (y == 0 and fe < 0):
            disagree += 1
        if y == 0 and fe >= 0:
            if fe < n_s - 1:
                early_fails += 1
            else:
                last_fails += 1
            fe_pos.append(fe / max(1, n_s - 1))

    sc = np.array(step_counts, dtype=np.float64)
    cl = np.array(step_chars, dtype=np.float64)
    fp = np.array(fe_pos, dtype=np.float64) if fe_pos else np.array([0.0])
    return {
        "tasks": len(by_t),
        "traces": len(rows),
        "pass_traces": n_pass,
        "fail_traces": n_fail,
        "pass_rate": round(n_pass / max(1, len(rows)), 4),
        "mixed_tasks": n_mix,
        "mixed_rate": round(n_mix / max(1, len(by_t)), 4),
        "all_pass_tasks": n_ap,
        "all_fail_tasks": n_af,
        "sibling_pairs": n_mix,
        "disagreement_traces": disagree,
        "early_fail_traces": early_fails,
        "last_step_fail_traces": last_fails,
        "early_fail_rate": round(early_fails / max(1, early_fails + last_fails), 4),
        "steps_mean": round(float(sc.mean()), 2),
        "steps_median": round(float(np.median(sc)), 1),
        "steps_p90": round(float(np.percentile(sc, 90)), 1),
        "step_chars_mean": round(float(cl.mean()), 1),
        "step_chars_median": round(float(np.median(cl)), 1),
        "fe_rel_pos_mean": round(float(fp.mean()), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--pool",
        type=Path,
        default=Path("assets/experiments/c005_discriminative_step_lora/actprm_clean_prep/actprm_clean_pool.jsonl"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("assets/experiments/c005_discriminative_step_lora/actprm_clean_prep"),
    )
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--n-mixed-full", type=int, default=10000)
    ap.add_argument("--n-mixed-quick", type=int, default=5000)
    args = ap.parse_args()

    by_split_task: dict[str, dict[str, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    with args.pool.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_split_task[r["split"]][r["task_id"]].append(r)

    train_mixed_tids = sorted(
        tid
        for tid, grp in by_split_task["train_pool"].items()
        if len(grp) == 2 and sum(int(r["outcome_y"]) for r in grp) == 1
    )
    val_tids = sorted(by_split_task["locked_val_clean"].keys())
    test_tids = sorted(by_split_task["locked_test_clean"].keys())

    if len(train_mixed_tids) < args.n_mixed_full:
        raise RuntimeError(f"Need {args.n_mixed_full} mixed tasks, found {len(train_mixed_tids)}")

    rng = random.Random(args.seed)
    rng.shuffle(train_mixed_tids)
    tids_10k = train_mixed_tids[: args.n_mixed_full]
    tids_5k = tids_10k[: args.n_mixed_quick]

    # Strict disjointness assertions
    assert not (set(tids_10k) & set(val_tids))
    assert not (set(tids_10k) & set(test_tids))
    assert not (set(val_tids) & set(test_tids))
    assert set(tids_5k).issubset(set(tids_10k))

    def _emit_split(train_tids: list[str], out_path: Path) -> dict:
        out_rows: list[dict] = []
        split_buckets: dict[str, list[dict]] = {"train_mc": [], "val": [], "test": []}
        for sname, src_key, tids in (
            ("train_mc", "train_pool", train_tids),
            ("val", "locked_val_clean", val_tids),
            ("test", "locked_test_clean", test_tids),
        ):
            for tid in tids:
                for r in by_split_task[src_key][tid]:
                    rec = dict(r)
                    rec["split"] = sname
                    out_rows.append(rec)
                    split_buckets[sname].append(rec)

        with out_path.open("w", encoding="utf-8") as fout:
            for rec in out_rows:
                fout.write(json.dumps(rec) + "\n")
        return {k: _summarize_rows(v) for k, v in split_buckets.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    p10 = args.out / "actprm_clean_mixed_10k_splits.jsonl"
    p5 = args.out / "actprm_clean_mixed_5k_splits.jsonl"
    stats_10k = _emit_split(tids_10k, p10)
    stats_5k = _emit_split(tids_5k, p5)

    summary = {
        "seed": args.seed,
        "available_clean_mixed_train_tasks": len(train_mixed_tids),
        "files": {
            "mixed_10k": str(p10),
            "mixed_5k": str(p5),
        },
        "mixed_10k": stats_10k,
        "mixed_5k": stats_5k,
    }
    (args.out / "splits_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Clean ActPRM Mixed-Task Splits Summary (`10k` stored, `5k` quick nested subset)",
        "",
        "| Dataset / Split | Tasks | Traces | Pass (%) | Fail | Mixed Tasks (%) | Sibling Pairs | All-Pass / All-Fail | Disagreement | Early Fails (%) | Steps Mean/Med/p90 | Step Chars Mean/Med | Mean Error Rel Pos |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, s in (
        ("`10k` `train_mc` (stored)", stats_10k["train_mc"]),
        ("`5k` `train_mc` (quick, nested)", stats_5k["train_mc"]),
        ("`val` (natural clean, shared)", stats_5k["val"]),
        ("`test` (natural clean, shared)", stats_5k["test"]),
    ):
        lines.append(
            f"| {label} | **{s['tasks']:,}** | **{s['traces']:,}** | {s['pass_traces']:,} ({100*s['pass_rate']:.1f}%) | "
            f"{s['fail_traces']:,} | {s['mixed_tasks']:,} ({100*s['mixed_rate']:.1f}%) | {s['sibling_pairs']:,} | "
            f"{s['all_pass_tasks']:,} / {s['all_fail_tasks']:,} | {s['disagreement_traces']} | "
            f"{s['early_fail_traces']:,} ({100*s['early_fail_rate']:.1f}%) | "
            f"{s['steps_mean']:.1f} / {s['steps_median']:.0f} / {s['steps_p90']:.0f} | "
            f"{s['step_chars_mean']:.0f} / {s['step_chars_median']:.0f} | {s['fe_rel_pos_mean']:.3f} |"
        )
    (args.out / "splits_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
