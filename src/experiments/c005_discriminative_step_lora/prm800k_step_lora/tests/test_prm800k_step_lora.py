"""End-to-end synthetic unit tests for C005 prm800k_step_lora evaluation logic."""

from __future__ import annotations

import json
from pathlib import Path

from src.experiments.c005_discriminative_step_lora.prm800k_step_lora.evaluate import evaluate_arms


def test_evaluate_arms_end_to_end_synthetic(tmp_path: Path) -> None:
    # Build tiny synthetic splits for prm800k, processbench, actprm
    prm_path = tmp_path / "prm.jsonl"
    pb_path = tmp_path / "pb.jsonl"
    act_path = tmp_path / "act.jsonl"

    prm_rows = [
        {"id": "v1", "task_id": "vt1", "split": "val", "prompt": "p", "steps": ["a", "b", "c"], "outcome_y": 1, "first_error_step": -1},
        {"id": "v2", "task_id": "vt1", "split": "val", "prompt": "p", "steps": ["a", "b", "c"], "outcome_y": 0, "first_error_step": 1},
        {"id": "t1", "task_id": "tt1", "split": "test", "prompt": "p", "steps": ["a", "b", "c"], "outcome_y": 1, "first_error_step": -1},
        {"id": "t2", "task_id": "tt1", "split": "test", "prompt": "p", "steps": ["a", "b", "c"], "outcome_y": 0, "first_error_step": 1},
    ]
    pb_rows = [
        {"id": "pb1", "subset": "gsm8k", "prompt": "p", "steps": ["a", "b", "c"], "num_steps": 3, "has_error": True, "first_error_step": 1},
        {"id": "pb2", "subset": "gsm8k", "prompt": "p", "steps": ["a", "b", "c"], "num_steps": 3, "has_error": False, "first_error_step": -1},
    ]
    act_rows = [
        {"id": "a1", "task_id": "at1", "split": "test", "prompt": "p", "steps": ["a", "b", "c"], "outcome_y": 0, "first_error_step": 0},
    ]
    for p, rows in ((prm_path, prm_rows), (pb_path, pb_rows), (act_path, act_rows)):
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    out_dir = tmp_path / "out"
    sc_dir = out_dir / "scores" / "pooled_survival"
    sc_dir.mkdir(parents=True)

    # Perfect validity logits: passing traces have [+4, +4, +4], failing traces have -4 at first_error_step
    def _write_scores(split: str, items: list[tuple[str, list[float]]]) -> None:
        lines = [
            json.dumps({"id": i, "split": split, "num_steps": len(z), "validity_logits": z, "step_tok_lens": [5] * len(z), "truncated": False})
            for i, z in items
        ]
        (sc_dir / f"{split}_shard0.jsonl").write_text("\n".join(lines) + "\n")

    _write_scores("prm800k_val", [("v1", [4.0, 4.0, 4.0]), ("v2", [4.0, -4.0, 1.0])])
    _write_scores("prm800k_test", [("t1", [4.0, 4.0, 4.0]), ("t2", [4.0, -4.0, 1.0])])
    _write_scores("processbench_test", [("pb1", [4.0, -4.0, 1.0]), ("pb2", [4.0, 4.0, 4.0])])
    _write_scores("actprm_test", [("a1", [-4.0, 2.0, 2.0])])

    cfg = {
        "setup": {
            "dataset": [
                {"id": "prm800k_auto_outcome_1500x8_v1", "content": {"splits_file": str(prm_path)}},
                {"id": "processbench_v1", "content": {"splits_file": str(pb_path)}},
                {"id": "actprm_auto_outcome_k2_v1", "content": {"splits_file": str(act_path)}},
            ]
        },
        "params": {"smoke_eval_traces": 16},
    }
    res = evaluate_arms(cfg, out_dir, ["pooled_survival"], smoke=False)
    arm_r = res["arms"]["pooled_survival"]
    assert arm_r["prm800k_val"]["val_outcome_auroc_surv"] == 1.0
    assert arm_r["prm800k_test"]["first_error_post"]["overall"]["all"]["step1"] == 1.0
    assert arm_r["processbench_test"]["localization"]["first_error_post"]["overall"]["step1"] == 1.0
    assert arm_r["processbench_test"]["f1_surv_post"]["macro_f1"]["f1"] == 1.0
    assert arm_r["actprm_test"]["first_error_post"]["overall"]["all"]["step1"] == 1.0
    assert (out_dir / "summary.md").exists()
