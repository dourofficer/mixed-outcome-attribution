"""Prepare strictly task-disjoint ActPRM K=2 splits with automatic boxed-answer outcomes.

Inputs
    --config   config.resolved.yaml naming setup.dataset = actprm_auto_outcome_k2_v1
Outputs
    <out>/actprm_splits.jsonl    task-disjoint train_mc (12k x 2), val (3k x 2), test (2k x 2) traces
    <out>/actprm_summary.json    split counts, pass rates, mixed-task counts, and label coverage
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

import sympy as sp

from src.utils.run_config import load


def extract_boxed(text: str) -> str | None:
    """Extract content of the last \\boxed{...} with balanced brace matching."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def norm_latex(s: str | None) -> str:
    if not s:
        return ""
    s = str(s).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("+\\infty", "\\infty")
    for cmd in ("\\text", "\\mathrm", "\\textbf", "\\mbox"):
        s = re.sub(re.escape(cmd) + r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\^\{([0-9a-zA-Z])\}", r"^\1", s)
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace(" ", "")
    s = re.sub(r"degrees?$", "", s, flags=re.IGNORECASE)
    s = s.rstrip(".")
    m = re.fullmatch(r"\\boxed\{(.+)\}", s)
    if m:
        s = m.group(1)
    return s


def try_numeric(s: str) -> sp.Expr | None:
    s = norm_latex(s)
    if not s:
        return None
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
    a, b = norm_latex(pa), norm_latex(ga)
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
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    ds = cfg["setup"]["dataset"]["content"]
    src = Path(ds["source"])
    flt = ds["filter"]
    min_s, max_s, max_c, exact_k = int(flt["min_steps"]), int(flt["max_steps"]), int(flt["max_chars"]), int(flt["exact_k"])
    seed = int(ds["seed"])

    if args.smoke:
        n_train, n_val, n_test = 20, 10, 10
    else:
        n_train = int(ds["splits"]["train_mc"]["tasks"])
        n_val = int(ds["splits"]["val"]["tasks"])
        n_test = int(ds["splits"]["test"]["tasks"])

    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    seen, kept = 0, 0
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            seen += 1
            r = json.loads(line)
            steps = r["steps"]
            if not (min_s <= len(steps) <= max_s):
                continue
            if any(not s.strip() for s in steps):
                continue
            if len(r["prompt"]) + sum(len(s) for s in steps) > max_c:
                continue
            meta = r.get("metadata") or {}
            if not meta.get("gold_answer"):
                continue
            kept += 1
            by_task[r["task_id"]].append(r)

    eligible = sorted(tid for tid, rows in by_task.items() if len(rows) == exact_k)
    rng = random.Random(seed)
    rng.shuffle(eligible)
    need = n_train + n_val + n_test
    if len(eligible) < need:
        raise RuntimeError(f"Only {len(eligible)} K={exact_k} tasks, need {need}")

    train_tids = eligible[:n_train]
    val_tids = eligible[n_train : n_train + n_val]
    test_tids = eligible[n_train + n_val : need]
    assert not (set(train_tids) & set(val_tids))
    assert not (set(train_tids) & set(test_tids))
    assert not (set(val_tids) & set(test_tids))

    out_rows: list[dict] = []

    def add_split(tids: list[str], split_name: str) -> dict:
        n_pass, n_fail, n_mixed, n_all_pass, n_all_fail = 0, 0, 0, 0, 0
        n_eval_fail, n_eval_early, n_mix_fail, n_mix_fail_lab = 0, 0, 0, 0
        for tid in tids:
            rows = list(by_task[tid])
            rng.shuffle(rows)
            ys = [
                int(answers_match(extract_boxed("\n".join(r["steps"][-2:])), (r.get("metadata") or {}).get("gold_answer")))
                for r in rows
            ]
            p_hat = sum(ys) / len(ys)
            is_mixed = 0.0 < p_hat < 1.0
            if p_hat == 1.0:
                n_all_pass += 1
            elif p_hat == 0.0:
                n_all_fail += 1
            else:
                n_mixed += 1
            for r_idx, (r, y) in enumerate(zip(rows, ys)):
                if y == 1:
                    n_pass += 1
                else:
                    n_fail += 1
                    if is_mixed:
                        n_mix_fail += 1
                fe = r["first_error_step"]
                if y == 0 and fe is not None:
                    n_eval_fail += 1
                    if is_mixed:
                        n_mix_fail_lab += 1
                    if int(fe) < len(r["steps"]) - 1:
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
            "traces": len(tids) * exact_k,
            "k": exact_k,
            "pass_traces": n_pass,
            "fail_traces": n_fail,
            "mixed_tasks": n_mixed,
            "all_pass_tasks": n_all_pass,
            "all_fail_tasks": n_all_fail,
            "mixed_fail_traces": n_mix_fail,
            "mixed_fail_with_label": n_mix_fail_lab,
            "eval_failed_with_label": n_eval_fail,
            "eval_early_failed_with_label": n_eval_early,
        }

    stats = {
        "source": str(src),
        "seen_traces": seen,
        "kept_traces": kept,
        "eligible_k2_tasks": len(eligible),
        "splits": {
            "train_mc": add_split(train_tids, "train_mc"),
            "val": add_split(val_tids, "val"),
            "test": add_split(test_tids, "test"),
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "actprm_splits.jsonl").open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")
    (args.out / "actprm_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
