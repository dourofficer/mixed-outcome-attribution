"""Unit tests for gen_ab_sft_pilot shard merging and evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.experiments.c004_lora_outcome_attribution.gen_ab_sft_pilot.evaluate import (
    evaluate_arm,
    format_summary_md,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_evaluate_arm_end_to_end_synthetic(tmp_path: Path):
    arm = "mixed_within_task"
    score_dir = tmp_path / "scores" / arm

    # Synthetic traces where step 1 has strong negative LLR on failed traces, flat positive on passing
    def _make_rows(prefix: str, n: int, subsets=("math",)):
        rows = []
        for i in range(n):
            sub = subsets[i % len(subsets)]
            is_pass = ((i // len(subsets)) % 2 == 0)
            if is_pass:
                la = [-2.0, -2.0, -2.0, -2.0]
                lb = [-3.0, -3.0, -3.0, -3.0]
                fe = -1
            else:
                la = [-2.0, -8.0, -3.0, -3.0]
                lb = [-2.0, -2.0, -2.5, -2.5]
                fe = 1
            rows.append(
                {
                    "id": f"{prefix}_{i}",
                    "task_id": f"t_{i // 2}",
                    "subset": sub,
                    "outcome_y": 1 if is_pass else 0,
                    "task_pass_rate": 0.5 if (i % 4 < 2) else 0.0,
                    "has_error": not is_pass,
                    "first_error_step": fe,
                    "num_steps": 4,
                    "truncated": False,
                    "logp_a": la,
                    "logp_b": lb,
                    "step_tok_lens": [10, 10, 10, 10],
                }
            )
        return rows

    # Write across 2 shards to verify shard merge + deduplication
    for ds_name, subsets in [
        ("actprm_val", ("math",)),
        ("actprm_test", ("math",)),
        ("prm800k_test", ("math",)),
        ("processbench_test", ("gsm8k", "math", "olympiadbench", "omnimath")),
    ]:
        rows = _make_rows(ds_name, 16, subsets=subsets)
        _write_jsonl(score_dir / f"{ds_name}_s0.jsonl", rows[0::2])
        _write_jsonl(score_dir / f"{ds_name}_s1.jsonl", rows[1::2])

    res = evaluate_arm(arm, tmp_path)
    assert res["val_calibrator"]["val_auroc_raw"] == pytest.approx(1.0)
    assert res["actprm_test"]["readouts"]["prob_drop"]["all"]["step1"] == pytest.approx(1.0)
    assert res["prm800k_test"]["readouts"]["prob_drop"]["all"]["step1"] == pytest.approx(1.0)
    assert res["processbench_test"]["readouts"]["prob_drop"]["localization"]["overall"]["step1"] == pytest.approx(1.0)
    assert res["processbench_test"]["readouts"]["prob_drop"]["f1_argmax_traj_thresh"]["macro_f1"]["f1"] == pytest.approx(1.0)

    md = format_summary_md({arm: res})
    assert "`mixed_within_task`" in md
