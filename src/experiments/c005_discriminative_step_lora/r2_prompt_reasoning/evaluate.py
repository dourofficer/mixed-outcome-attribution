"""Evaluate C005 R2 (reasoning-mode prompting, 4096-token cap) on failed-trace localization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.r2_prompt_reasoning.score import (
    select_r2_failed_splits,
)
from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.processbench_eval import eval_processbench_localization


def _load_sharded(scores_dir: Path, split_name: str) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    for p in sorted(scores_dir.glob(f"{split_name}_shard*.jsonl")):
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    by_id[str(row["id"])] = row
    return by_id


def _eval_failed(rows: list[dict], scored: dict[str, dict], split_name: str) -> dict:
    expected = {str(r["id"]) for r in rows}
    missing = expected - set(scored.keys())
    if missing:
        raise RuntimeError(f"{split_name}: missing {len(missing)}/{len(expected)} scored traces")

    fe = np.array([int(r["first_error_step"]) for r in rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in rows], dtype=np.int64)
    ems = [(np.arange(L) == f).astype(np.int64) for f, L in zip(fe, lens)]
    sc_list = [np.asarray(scored[str(r["id"])]["lp_steps_error_known"], dtype=np.float64) for r in rows]
    think_toks = np.array([int(scored[str(r["id"])]["n_think_tokens"]) for r in rows], dtype=np.int64)
    closed = np.array([bool(scored[str(r["id"])]["closed_think"]) for r in rows], dtype=bool)

    out: dict = {
        "n_failed": len(rows),
        "mean_think_tokens": float(np.mean(think_toks)),
        "median_think_tokens": float(np.median(think_toks)),
        "closed_think_rate": float(np.mean(closed)),
        "overall": eval_scores_all_and_early(sc_list, fe, lens, ems),
    }

    # Diagnostic breakdown: naturally closed </think> vs capped at max_think_tokens
    for label, mask in (("closed_only", closed), ("capped_only", ~closed)):
        idx = np.where(mask)[0]
        if len(idx) >= 2:
            sub = eval_scores_all_and_early(
                [sc_list[i] for i in idx],
                fe[idx],
                lens[idx],
                [ems[i] for i in idx],
            )
            out[label] = {"n": int(len(idx)), "step1": sub["all"]["step1"], "auroc_1st": sub["all"]["auroc_1st"]}
        else:
            out[label] = {"n": int(len(idx))}

    if split_name == "processbench_test":
        out["by_subset"] = eval_processbench_localization(rows, sc_list)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    scored_splits = select_r2_failed_splits(cfg, smoke=args.smoke)
    scores_dir = args.out / "scores"

    by_split: dict[str, dict[str, dict]] = {}
    for sname in scored_splits:
        by_split[sname] = _load_sharded(scores_dir, sname)

    # Reconstruct full locked actprm_test by combining actprm_clean_test + actprm_test_extra
    ds_all = load_clean_gate2_eval_datasets(cfg, smoke=False, smoke_eval_n=int(params["smoke_eval_traces"]))
    act_locked_all = [
        r for r in ds_all["actprm_test"] if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0
    ]
    act_combined_scores = {**by_split["actprm_clean_test"], **by_split["actprm_test_extra"]}
    act_locked_rows = [r for r in act_locked_all if str(r["id"]) in act_combined_scores]
    if not args.smoke and int(params.get("max_traces_per_split", 0)) == 0:
        if len(act_locked_rows) != len(act_locked_all):
            raise RuntimeError(f"actprm_test coverage mismatch: {len(act_locked_rows)} vs {len(act_locked_all)}")

    eval_map = {
        "actprm_clean_test": _eval_failed(scored_splits["actprm_clean_test"], by_split["actprm_clean_test"], "actprm_clean_test"),
        "actprm_test": _eval_failed(act_locked_rows, act_combined_scores, "actprm_test"),
        "prm800k_test": _eval_failed(scored_splits["prm800k_test"], by_split["prm800k_test"], "prm800k_test"),
        "processbench_test": _eval_failed(scored_splits["processbench_test"], by_split["processbench_test"], "processbench_test"),
    }

    results = {
        "arm": "r2_prompt_reasoning",
        "smoke": args.smoke,
        "max_think_tokens": int(params["smoke_think_tokens"] if args.smoke else params["max_think_tokens"]),
        "max_prompt_tokens": int(params["max_prompt_tokens"]),
        "max_traces_per_split": int(params.get("max_traces_per_split", 0)),
        "splits": eval_map,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    lines = [
        f"# C005 R2: Frozen Qwen3.5-9B Reasoning-Mode Prompting (`enable_thinking=True`, cap `{results['max_think_tokens']}` tokens)",
        "",
        "| Eval Split | `n_failed` | Mean / Med Think Toks | Closed % | Step@1 (`all`) | Step@1 (`early`) | Step@1±1 | MRR | AUROC-1st | Offset |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sname in ("actprm_clean_test", "actprm_test", "prm800k_test", "processbench_test"):
        ev = eval_map[sname]
        a = ev["overall"]["all"]
        e = ev["overall"]["early"]
        lines.append(
            f"| `{sname}` | {ev['n_failed']} | "
            f"{ev['mean_think_tokens']:.0f} / {ev['median_think_tokens']:.0f} | "
            f"{100*ev['closed_think_rate']:.1f}% | "
            f"**{a['step1']:.3f}** | {e['step1']:.3f} | "
            f"{a['step1_pm1']:.3f} | {a['mrr']:.3f} | "
            f"**{a['auroc_1st']:.3f}** | {a['offset']:+.2f} |"
        )
    summary = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(summary)
    print(summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
