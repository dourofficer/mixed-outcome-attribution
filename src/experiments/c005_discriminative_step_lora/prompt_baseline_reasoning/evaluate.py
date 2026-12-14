"""Evaluate frozen Qwen3.5-9B reasoning-mode prompting baseline across PRM800K, ProcessBench, and ActPRM."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.processbench_eval import eval_processbench_f1, eval_processbench_localization
from src.experiments.c005_discriminative_step_lora.prompt_baseline_reasoning.score import (
    select_reasoning_eval_splits,
)


def _load_sharded(scores_dir: Path, split_name: str, expected_ids: set[str]) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    for p in sorted(scores_dir.glob(f"{split_name}_shard*.jsonl")):
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    by_id[str(row["id"])] = row
    missing = expected_ids - set(by_id.keys())
    if missing:
        raise RuntimeError(f"{split_name}: missing {len(missing)}/{len(expected_ids)} traces")
    return by_id


def _traj_log_odds(lp_none: float, lp_steps: list[float]) -> float:
    arr = np.asarray(lp_steps, dtype=np.float64)
    if arr.size == 0:
        return -1e9
    m = float(np.max(arr))
    return float(m + np.log(np.sum(np.exp(arr - m))) - float(lp_none))


def _eval_failed(rows: list[dict], scored: dict[str, dict]) -> dict:
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(int(r.get("task_pass_rate", 0.0) > 0.0))
    fe = np.array([int(r["first_error_step"]) for r in rows], dtype=np.int64)
    lens = np.array([len(r["steps"]) for r in rows], dtype=np.int64)
    ems = [np.arange(L) == f for f, L in zip(fe, lens)]
    sc_list = [np.asarray(scored[str(r["id"])]["lp_steps_neutral"], dtype=np.float64) for r in rows]
    think_toks = [int(scored[str(r["id"])]["n_think_tokens"]) for r in rows]
    closed = [bool(scored[str(r["id"])]["closed_think"]) for r in rows]
    return {
        "n": len(rows),
        "mean_think_tokens": float(np.mean(think_toks)),
        "closed_think_rate": float(np.mean(closed)),
        "overall": eval_scores_all_and_early(sc_list, fe, lens, ems),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    splits = select_reasoning_eval_splits(cfg, smoke=args.smoke)
    scores_dir = args.out / "scores"
    scored = {
        sname: _load_sharded(scores_dir, sname, {str(r["id"]) for r in rows})
        for sname, rows in splits.items()
    }

    prm_ev = _eval_failed(splits["prm800k_test"], scored["prm800k_test"])
    act_ev = _eval_failed(splits["actprm_test"], scored["actprm_test"])

    pb_rows = splits["processbench_test"]
    pb_sc = scored["processbench_test"]
    pb_steps = [np.asarray(pb_sc[str(r["id"])]["lp_steps_neutral"], dtype=np.float64) for r in pb_rows]
    pb_odds = np.array(
        [_traj_log_odds(pb_sc[str(r["id"])]["lp_none"], pb_sc[str(r["id"])]["lp_steps_neutral"]) for r in pb_rows],
        dtype=np.float64,
    )
    pb_ev = {
        "n": len(pb_rows),
        "mean_think_tokens": float(np.mean([int(pb_sc[str(r["id"])]["n_think_tokens"]) for r in pb_rows])),
        "closed_think_rate": float(np.mean([bool(pb_sc[str(r["id"])]["closed_think"]) for r in pb_rows])),
        "localization": eval_processbench_localization(pb_rows, pb_steps),
        "f1_native_argmax": eval_processbench_f1(
            pb_rows, pb_steps, threshold=0.0, traj_scores=pb_odds, mode="argmax_if_above"
        ),
    }

    results = {
        "arm": "prompt_baseline_reasoning",
        "smoke": args.smoke,
        "max_think_tokens": cfg["params"]["max_think_tokens"],
        "max_traces_per_split": cfg["params"].get("max_traces_per_split", 0),
        "prm800k_test": prm_ev,
        "processbench_test": pb_ev,
        "actprm_test": act_ev,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    p_all = prm_ev["overall"]["all"]
    p_ear = prm_ev["overall"]["early"]
    pb_loc = pb_ev["localization"]["overall"]
    pb_f1 = pb_ev["f1_native_argmax"]["macro_f1"]["f1"]
    a_all = act_ev["overall"]["all"]
    a_ear = act_ev["overall"]["early"]
    summary = "\n".join(
        [
            "# C005 Frozen Qwen3.5-9B Reasoning-Mode Prompting Baseline (`enable_thinking=True`)",
            "",
            f"Budget: `max_think_tokens={cfg['params']['max_think_tokens']}`, cap/split: `{cfg['params'].get('max_traces_per_split', 0)}` (0 = full).",
            "",
            "| Split | n | Mean Think Toks | Closed % | Step@1 (early) | AUROC-1st | Offset | PB Native Macro F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| `prm800k_test` | {prm_ev['n']} | {prm_ev['mean_think_tokens']:.0f} | {100*prm_ev['closed_think_rate']:.1f}% | **{p_all['step1']:.3f}** ({p_ear['step1']:.3f}) | {p_all['auroc_1st']:.3f} | {p_all['offset']:+.2f} | — |",
            f"| `processbench_test` | {pb_ev['n']} | {pb_ev['mean_think_tokens']:.0f} | {100*pb_ev['closed_think_rate']:.1f}% | **{pb_loc['step1']:.3f}** | {pb_loc['auroc_1st']:.3f} | {pb_loc['offset']:+.2f} | **{pb_f1:.3f}** |",
            f"| `actprm_test` | {act_ev['n']} | {act_ev['mean_think_tokens']:.0f} | {100*act_ev['closed_think_rate']:.1f}% | **{a_all['step1']:.3f}** ({a_ear['step1']:.3f}) | {a_all['auroc_1st']:.3f} | {a_all['offset']:+.2f} | — |",
            "",
        ]
    )
    (args.out / "summary.md").write_text(summary)
    print(summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
