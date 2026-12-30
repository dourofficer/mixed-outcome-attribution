"""Fast CPU unit tests for scaled clean balanced Pillar 1E builder."""

from __future__ import annotations

import collections
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.prepare_p1e_scaled import (  # noqa: E402
    build_clean_balanced_scaled_subset,
    build_clean_disjoint_val_and_train,
)


def test_scaled_builder_balances_source_serp_timeout_and_caps_per_task() -> None:
    rows = []
    # Mixed tasks with skewed surplus rollouts + disjoint tasks
    for t in range(12):
        src = "dsqa" if t % 2 == 0 else "frames"
        for k in range(10):
            y = 1 if k < 6 else 0
            sb = "only_google" if (k % 3 == 0) else "only_ddg"
            rows.append(
                {
                    "id": f"m_{t}_{k}",
                    "task_id": f"t_{t}",
                    "source": src,
                    "outcome_y": y,
                    "is_timeout": False,
                    "n_steps": 10 + (k % 4),
                    "serp_bucket": sb,
                    "steps": [{"agent": "Orchestrator", "content": "x"}] * (10 + (k % 4)),
                }
            )
    for t in range(12, 24):
        y = 1 if t < 18 else 0
        for k in range(5):
            rows.append(
                {
                    "id": f"d_{t}_{k}",
                    "task_id": f"t_{t}",
                    "source": "dsqa",
                    "outcome_y": y,
                    "is_timeout": False,
                    "n_steps": 11 + (k % 3),
                    "serp_bucket": "only_ddg",
                    "steps": [{"agent": "Orchestrator", "content": "x"}] * (11 + (k % 3)),
                }
            )

    chosen, audit = build_clean_balanced_scaled_subset(rows, system="m1", cap_per_class_per_task=4, seed=42)
    assert audit["n_pass"] == audit["n_fail"]
    assert abs(audit["source_only_auroc"] - 0.5) < 1e-6
    assert abs(audit["serp_only_auroc"] - 0.5) < 1e-6
    assert abs(audit["timeout_only_auroc"] - 0.5) < 1e-6

    cnt: dict[tuple[str, int], int] = collections.Counter()
    for r in chosen:
        cnt[(r["task_id"], int(r["outcome_y"]))] += 1
    assert max(cnt.values()) <= 4


def test_scaled_builder_target_total_downsample_and_stage2_topup() -> None:
    # Case A: Stage 1 exceeds target_total (Captain-style exact source balance)
    cap_rows = []
    for t in range(30):
        src = "bigcodebench" if t < 18 else "frames"
        for k in range(6):
            y = 1 if k < 3 else 0
            cap_rows.append(
                {
                    "id": f"cap_{t}_{k}",
                    "task_id": f"ct_{t}",
                    "source": src,
                    "outcome_y": y,
                    "is_timeout": False,
                    "n_steps": 8 + (k % 3),
                    "steps": [{"agent": "Expert", "content": "x"}] * (8 + (k % 3)),
                }
            )
    chosen_a, audit_a = build_clean_balanced_scaled_subset(
        cap_rows, system="captain", cap_per_class_per_task=3, target_total=100, seed=7
    )
    assert len(chosen_a) == 100
    assert audit_a["n_pass"] == 50 and audit_a["n_fail"] == 50
    assert abs(audit_a["source_only_auroc"] - 0.5) < 1e-6
    assert audit_a["timeout_pass_fail"] == [0, 0]

    # Case B: Stage 1 < target_total, Stage 2 tops up strictly inside serp_bucket with zero timeouts
    m1_rows = []
    # Source A has 20 passes and 10 fails in only_google; Source B has 10 passes and 20 fails in only_google
    for i in range(20):
        m1_rows.append(
            {
                "id": f"sa_p_{i}",
                "task_id": f"ta_{i}",
                "source": "dsqa",
                "outcome_y": 1,
                "is_timeout": False,
                "n_steps": 12 + (i % 4),
                "serp_bucket": "only_google",
                "steps": [{"agent": "Orchestrator", "content": "x"}] * (12 + (i % 4)),
            }
        )
    for i in range(10):
        m1_rows.append(
            {
                "id": f"sa_f_{i}",
                "task_id": f"ta_{i}",
                "source": "dsqa",
                "outcome_y": 0,
                "is_timeout": False,
                "n_steps": 12 + (i % 4),
                "serp_bucket": "only_google",
                "steps": [{"agent": "Orchestrator", "content": "x"}] * (12 + (i % 4)),
            }
        )
    for i in range(10):
        m1_rows.append(
            {
                "id": f"sb_p_{i}",
                "task_id": f"tb_{i}",
                "source": "frames",
                "outcome_y": 1,
                "is_timeout": False,
                "n_steps": 12 + (i % 4),
                "serp_bucket": "only_google",
                "steps": [{"agent": "Orchestrator", "content": "x"}] * (12 + (i % 4)),
            }
        )
    for i in range(20):
        m1_rows.append(
            {
                "id": f"sb_f_{i}",
                "task_id": f"tb_{i}",
                "source": "frames",
                "outcome_y": 0,
                "is_timeout": False,
                "n_steps": 12 + (i % 4),
                "serp_bucket": "only_google",
                "steps": [{"agent": "Orchestrator", "content": "x"}] * (12 + (i % 4)),
            }
        )
    # Add timeout fail rows that must never be included when target_total is set
    for i in range(5):
        m1_rows.append(
            {
                "id": f"to_f_{i}",
                "task_id": f"tto_{i}",
                "source": "dsqa",
                "outcome_y": 0,
                "is_timeout": True,
                "n_steps": 20,
                "serp_bucket": "only_google",
                "steps": [{"agent": "Orchestrator", "content": "x"}] * 20,
            }
        )

    chosen_b, audit_b = build_clean_balanced_scaled_subset(
        m1_rows, system="m1", cap_per_class_per_task=4, target_total=56, seed=11
    )
    assert len(chosen_b) == 56
    assert audit_b["n_pass"] == 28 and audit_b["n_fail"] == 28
    assert abs(audit_b["serp_only_auroc"] - 0.5) < 1e-6
    assert abs(audit_b["timeout_only_auroc"] - 0.5) < 1e-6
    assert audit_b["timeout_pass_fail"] == [0, 0]
    cnt_b: dict[tuple[str, int], int] = collections.Counter()
    for r in chosen_b:
        cnt_b[(r["task_id"], int(r["outcome_y"]))] += 1
    assert max(cnt_b.values()) <= 4


def test_clean_disjoint_val_and_train_exact_targets_and_zero_overlap() -> None:
    tr_pool, val_pool = [], []
    for t in range(45):
        src = "frames" if t % 2 == 0 else "dsqa"
        sb = "only_google" if t % 3 == 0 else "only_ddg"
        dst = val_pool if t < 10 else tr_pool
        for k in range(6):
            y = 1 if k < 3 else 0
            dst.append(
                {
                    "id": f"r_{t}_{k}",
                    "task_id": f"task_{t}",
                    "source": src,
                    "question_raw": f"Unique question text number {t} with extra words for overlap check",
                    "outcome_y": y,
                    "is_timeout": (k == 5 and t < 5),
                    "n_steps": 10 + (k % 3),
                    "serp_bucket": sb,
                    "steps": [{"agent": "Orchestrator", "content": "x"}] * (10 + (k % 3)),
                }
            )
    tr_c, tr_au, val_c, val_au = build_clean_disjoint_val_and_train(
        tr_pool, val_pool, system="m1", train_cap=3, train_target=120, val_cap=2, val_target=40, seed=99
    )
    assert len(tr_c) == 120 and tr_au["n_pass"] == 60 and tr_au["n_fail"] == 60
    assert len(val_c) == 40 and val_au["n_pass"] == 20 and val_au["n_fail"] == 20
    assert tr_au["timeout_pass_fail"] == [0, 0] and val_au["timeout_pass_fail"] == [0, 0]
    assert abs(val_au["source_only_auroc"] - 0.5) < 1e-6
    assert abs(val_au["serp_only_auroc"] - 0.5) < 1e-6
    assert not ({r["task_id"] for r in tr_c} & {r["task_id"] for r in val_c})
