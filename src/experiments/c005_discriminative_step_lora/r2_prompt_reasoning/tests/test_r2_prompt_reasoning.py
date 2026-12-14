"""Unit tests for C005 R2 reasoning-mode prompting baseline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from src.experiments.c005_discriminative_step_lora.r2_prompt_reasoning.score import (
    select_r2_failed_splits,
)


def test_r2_splits_and_eval(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[5]
    cfg_src = root / "scripts/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/config.yaml"
    subprocess.run(
        [sys.executable, "-m", "src.utils.config", "resolve", str(cfg_src), "--out", str(tmp_path)],
        cwd=root,
        check=True,
    )
    cfg = yaml.safe_load((tmp_path / "config.resolved.yaml").read_text())

    full = select_r2_failed_splits(cfg, smoke=False)
    assert len(full["actprm_clean_test"]) == 846
    assert len(full["prm800k_test"]) == 2013
    assert len(full["processbench_test"]) == 2221
    assert len(full["actprm_test_extra"]) == 878
    # Strictly disjoint scoring between actprm_clean_test and actprm_test_extra
    assert not ({str(r["id"]) for r in full["actprm_clean_test"]} & {str(r["id"]) for r in full["actprm_test_extra"]})

    # Synthetic score files -> evaluate.py end-to-end check in smoke mode
    smoke = select_r2_failed_splits(cfg, smoke=True)
    scores_dir = tmp_path / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    for sname, rows in smoke.items():
        with (scores_dir / f"{sname}_shard0.jsonl").open("w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                T = len(r["steps"])
                fe = int(r["first_error_step"])
                lps = [-2.0] * T
                lps[fe] = -0.1
                f.write(
                    json.dumps(
                        {
                            "id": str(r["id"]),
                            "lp_steps_error_known": lps,
                            "n_think_tokens": 500 if i % 2 == 0 else 4096,
                            "closed_think": (i % 2 == 0),
                            "step_tok_lens": [20] * T,
                        }
                    )
                    + "\n"
                )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.experiments.c005_discriminative_step_lora.r2_prompt_reasoning.evaluate",
            "--config",
            str(tmp_path / "config.resolved.yaml"),
            "--out",
            str(tmp_path),
            "--smoke",
        ],
        cwd=root,
        check=True,
    )
    res = json.loads((tmp_path / "results.json").read_text())
    for sname in ("actprm_clean_test", "actprm_test", "prm800k_test", "processbench_test"):
        assert res["splits"][sname]["overall"]["all"]["step1"] == 1.0
        assert res["splits"][sname]["overall"]["all"]["auroc_1st"] == 1.0
