"""The VersaPRM split must keep every task in one split, and must not let step labels pick the rollouts."""

from __future__ import annotations

import collections
import json
import random
import sys

from src.experiments.c001_outcome_only_pilot.rollout_splits import versaprm


def _write_source(path, n_tasks=60, k=6):
    rng = random.Random(0)
    with path.open("w") as f:
        for t in range(n_tasks):
            for r in range(k if t < 40 else 1):  # 40 tasks with several rollouts, 20 with one
                steps = [f"step {i} of rollout {r}" for i in range(rng.randint(3, 6))]
                ok = rng.random() < 0.5
                row = {"id": f"t{t}:r{r}", "task_id": f"t{t}", "prompt": f"question {t}", "steps": steps,
                       "metadata": {"final_answer_correct": ok}, "has_error": not ok,
                       "first_error_step": None if ok else rng.randrange(len(steps)), "error_steps": [], "subset": "s"}
                f.write(json.dumps(row) + "\n")


def _run(tmp_path, monkeypatch, seed="7"):
    src = tmp_path / "data.jsonl"
    _write_source(src)
    out = tmp_path / f"out{seed}"
    monkeypatch.setattr(sys, "argv", ["versaprm", "--src", str(src), "--out", str(out), "--seed", seed, "--n-train-mc", "20",
                                      "--n-train-k1-extra", "15", "--n-val", "8", "--n-test", "8", "--k-mc", "4"])
    versaprm.main()
    return [json.loads(line) for line in (out / "versaprm_splits.jsonl").open()]


def test_no_task_in_two_splits_and_rollout_counts(tmp_path, monkeypatch):
    rows = _run(tmp_path, monkeypatch)
    splits_of_task = collections.defaultdict(set)
    per_task = collections.Counter()
    for r in rows:
        splits_of_task[r["task_id"]].add(r["split"])
        per_task[(r["split"], r["task_id"])] += 1
    assert all(len(s) == 1 for s in splits_of_task.values())
    assert len({r["id"] for r in rows}) == len(rows)
    want = {"train_mc": (20, 4), "train_k1_extra": (15, 1), "val": (8, 4), "test": (8, 4)}
    for split, (n_tasks, k) in want.items():
        counts = [c for (s, _), c in per_task.items() if s == split]
        assert len(counts) == n_tasks and set(counts) == {k}


def test_pass_rate_is_the_mean_outcome_of_the_drawn_rollouts(tmp_path, monkeypatch):
    rows = _run(tmp_path, monkeypatch)
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    for group in by_task.values():
        rate = sum(r["outcome_y"] for r in group) / len(group)
        assert all(abs(r["task_pass_rate"] - rate) < 1e-12 for r in group)


def test_same_seed_same_split(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, "7") == _run(tmp_path, monkeypatch, "7")
