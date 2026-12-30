"""Fast CPU invariant tests for C010 Pillar 1 (strict-mixed/disjoint subsets, dual-view schedule, 3 val metrics, correlation)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from src.experiments.c010_agentic_mil_full.p1_data_and_coldstart.analyze_p1 import (
    compute_val_ood_correlations,
    spearman_rho,
)
from src.experiments.c010_agentic_mil_full.p1_data_and_coldstart.prepare_subsets import (
    build_strict_disjoint_subset,
    build_strict_mixed_subset,
    compute_subset_audit,
    prerender_split_records,
)
from src.experiments.c010_agentic_mil_full.p1_data_and_coldstart.train_p1 import (
    assign_epoch_view,
    build_p1_epoch_batches,
    evaluate_val_three_metrics,
)


def _make_synthetic_pool(n_mixed_tasks: int = 40, n_single_per_class: int = 20) -> list[dict]:
    """Build a realistic multi-source synthetic trajectory pool with mixed and single-class tasks."""
    rows: list[dict] = []
    sources = ["src_a", "src_b"]
    idx = 0
    for t in range(n_mixed_tasks):
        src = sources[t % 2]
        tid = f"{src}_mixed_{t}"
        for k in range(2):
            for y in (0, 1):
                rows.append(
                    {
                        "id": f"tr_{idx}",
                        "task_id": tid,
                        "source": src,
                        "k": k * 2 + y,
                        "prompt": f"Solve task {tid}",
                        "steps": [{"agent": "Orchestrator", "content": f"step {j}"} for j in range(10 + (t % 5))],
                        "n_steps": 10 + (t % 5),
                        "outcome_y": y,
                        "is_timeout": (t % 7 == 0),
                    }
                )
                idx += 1
    for y in (0, 1):
        for t in range(n_single_per_class):
            src = sources[t % 2]
            tid = f"{src}_only{y}_{t}"
            rows.append(
                {
                    "id": f"tr_{idx}",
                    "task_id": tid,
                    "source": src,
                    "k": 0,
                    "prompt": f"Solve task {tid}",
                    "steps": [{"agent": "Orchestrator", "content": f"step {j}"} for j in range(10 + (t % 5))],
                    "n_steps": 10 + (t % 5),
                    "outcome_y": y,
                    "is_timeout": (t % 7 == 0),
                }
            )
            idx += 1
    return rows


def test_strict_mixed_invariants() -> None:
    pool = _make_synthetic_pool()
    sub, audit = build_strict_mixed_subset(pool, target_n=100, seed=7)
    assert len(sub) == 100
    assert audit["n_pass"] == 50 and audit["n_fail"] == 50
    assert audit["mixed_trace_frac"] == 1.0
    assert audit["exact_equal_per_task_pairs"] is True
    assert audit["source_only_auroc"] == 0.5
    assert abs(audit["len_only_auroc"] - 0.5) < 0.05


def test_strict_disjoint_invariants() -> None:
    pool = _make_synthetic_pool()
    sub, audit = build_strict_disjoint_subset(pool, target_n=100, seed=7)
    assert len(sub) == 100
    assert audit["n_pass"] == 50 and audit["n_fail"] == 50
    assert audit["n_shared_pass_fail_tasks"] == 0
    assert audit["mixed_trace_frac"] == 0.0
    assert audit["source_only_auroc"] == 0.5
    assert abs(audit["len_only_auroc"] - 0.5) < 0.05
    # Verify exact IDs have zero task overlap
    p_tasks = {r["task_id"] for r in sub if r["outcome_y"] == 1}
    f_tasks = {r["task_id"] for r in sub if r["outcome_y"] == 0}
    assert p_tasks.isdisjoint(f_tasks)


def test_scheduled_dual_view_flips_and_preserves_siblings() -> None:
    tids = [f"task_{i}" for i in range(100)]
    v_ep0 = [assign_epoch_view(t, 0) for t in tids]
    v_ep1 = [assign_epoch_view(t, 1) for t in tids]
    # Every task flips between epoch 0 and epoch 1
    assert all(a != b for a, b in zip(v_ep0, v_ep1))
    # Roughly 50/50 balance
    n_ww = sum(1 for v in v_ep0 if v == "ww_ag_view")
    assert 35 <= n_ww <= 65
    # Same task_id always maps to identical view in a given epoch
    assert assign_epoch_view("same_task", 2) == assign_epoch_view("same_task", 2)


def test_captain_prerender_k0_prepending(tmp_path: Path) -> None:
    # Build mock k0 and k1 llm_calls directories
    k0_dir = tmp_path / "rollouts" / "taskA" / "k0" / "llm_calls"
    k1_dir = tmp_path / "rollouts" / "taskA" / "k1" / "llm_calls"
    k0_dir.mkdir(parents=True)
    k1_dir.mkdir(parents=True)
    (k0_dir / "0001.json").write_text(
        json.dumps({"output": {"choices": [{"message": {"role": "assistant", "content": '```json\n{"team": ["Coder_Expert"]}\n```'}}]}}),
        encoding="utf-8",
    )
    (k1_dir / "0001.json").write_text(
        json.dumps(
            {
                "input": {"messages": [{"role": "system", "content": "# Group chat instruction\n**Your role is**: Coder_Expert\nGroup chat members: ['Coder_Expert']"}]},
                "output": {"choices": [{"message": {"role": "assistant", "content": "```json\n{\"step\": 1}\n```"}}]},
            }
        ),
        encoding="utf-8",
    )
    (k1_dir / "0002.json").write_text(
        json.dumps(
            {
                "input": {
                    "messages": [
                        {"role": "system", "content": "# Your role\nYou are a perfect manager of a group of advanced experts."},
                        {"role": "user", "name": "Computer_terminal", "content": "exitcode: 0\n42"},
                    ]
                },
                "output": {"choices": [{"message": {"role": "assistant", "content": "The answer is 42.\nTERMINATE"}}]},
            }
        ),
        encoding="utf-8",
    )
    rec = {
        "id": "taskA_k1",
        "task_id": "taskA",
        "source": "frames",
        "k": 1,
        "outcome_y": 1,
        "prompt": "Compute 42",
        "raw_llm_calls_dir": "rollouts/taskA/k1/llm_calls",
        "steps": [
            {"agent": "user", "content": "Compute 42"},
            {"agent": "Coder_Expert", "content": "# General Task\nCompute 42"},
            {"agent": "Computer_terminal", "content": "exitcode: 0\n42"},
        ],
    }
    views, stats = prerender_split_records([rec], system="captain_agent", synthetic_repo_root=tmp_path)
    assert stats["te_cap_view_ok"] == 1 and stats["te_cap_k0_prepended"] == 1
    assert len(views["ww_ag_view"][0]["steps"]) == 2  # leading user dropped
    te_steps = views["te_cap_view"][0]["steps"]
    assert te_steps[0]["agent"] == "Orchestrator" and '"team"' in te_steps[0]["content"]
    assert te_steps[1]["agent"] == "Coder_Expert"
    assert "[Computer_terminal]:" in te_steps[1]["content"]
    assert te_steps[2]["agent"] == "Orchestrator"


def test_captain_prerender_uses_self_contained_te_cap_steps(tmp_path: Path) -> None:
    rec = {
        "id": "taskB_k3",
        "task_id": "taskB",
        "source": "bigcodebench",
        "k": 3,
        "outcome_y": 0,
        "prompt": "Solve taskB",
        "steps": [
            {"agent": "user", "content": "Solve taskB"},
            {"agent": "AlgorithmDesign_Expert", "content": "# General Task\nSolve /local/thanhdo/captain_work/r1/a.py"},
        ],
        "te_cap_steps": [
            {"index": 0, "agent": "Orchestrator", "content": '```json\n{"team": ["AlgorithmDesign_Expert"]}\n```'},
            {"index": 1, "agent": "Orchestrator", "content": "AlgorithmDesign_Expert"},
            {"index": 2, "agent": "AlgorithmDesign_Expert", "content": "## ANSWER\nRead /local/thanhdo/captain_work/r1/a.py\nTERMINATE"},
            {"index": 3, "agent": "Orchestrator", "content": "   "},
        ],
        "n_te_cap_steps": 4,
    }
    views, stats = prerender_split_records([rec], system="captain_agent", synthetic_repo_root=tmp_path)
    assert stats["te_cap_view_ok"] == 1
    assert stats["te_cap_from_field"] == 1
    assert "te_cap_steps" not in views["ww_ag_view"][0]
    assert "te_cap_steps" not in views["te_cap_view"][0]
    te_steps = views["te_cap_view"][0]["steps"]
    assert len(te_steps) == 3  # blank step dropped
    assert te_steps[1]["content"] == "Select next speaker: AlgorithmDesign_Expert"
    assert "/workspace/a.py" in te_steps[2]["content"]
    assert "## ANSWER" not in te_steps[2]["content"]
    assert "TERMINATE" not in te_steps[2]["content"]


def test_val_three_metrics_catches_terminal_collapse() -> None:
    # Construct synthetic terminal-collapse predictions:
    # Every pass has z=[1,1,1,1, 5.0], every fail has z=[1,1,1,1, -5.0].
    # Full bag_logit separates perfectly (val_auroc=1.0, val_pair_acc=1.0),
    # while interior z[:-2] is completely flat -> val_interior_auroc == 0.5!
    scored = []
    for t in range(10):
        scored.append(
            {
                "id": f"t{t}_p",
                "task_id": f"t{t}",
                "outcome_y": 1,
                "bag_logit": 1.0,
                "step_logits": [1.0, 1.0, 1.0, 1.0, 5.0],
                "scoreable_mask": [True] * 5,
            }
        )
        scored.append(
            {
                "id": f"t{t}_f",
                "task_id": f"t{t}",
                "outcome_y": 0,
                "bag_logit": -1.0,
                "step_logits": [1.0, 1.0, 1.0, 1.0, -5.0],
                "scoreable_mask": [True] * 5,
            }
        )
    m = evaluate_val_three_metrics(scored, topk=3, interior_trim=2)
    assert m["val_auroc"] == 1.0
    assert m["val_pair_acc"] == 1.0
    assert m["val_interior_auroc"] == 0.5
    assert m["val_interior_pair_acc"] == 0.5


def test_balanced_batches_and_correlation() -> None:
    pool = _make_synthetic_pool(n_mixed_tasks=10, n_single_per_class=0)
    batches = build_p1_epoch_batches(pool, batch_size=8, seed=101, epoch=0)
    assert len(batches) == 5
    for b in batches:
        ys = [pool[i]["outcome_y"] for i in b]
        assert sum(ys) == 4 and len(ys) == 8

    pts = [
        {"val": {"val_auroc": 0.5 + 0.05 * i, "val_pair_acc": 0.5 + 0.05 * i, "val_interior_auroc": 0.8 - 0.05 * i}, "ood_mean_top1": 0.1 + 0.02 * i}
        for i in range(6)
    ]
    corr = compute_val_ood_correlations(pts, val_keys=("val_auroc", "val_interior_auroc"))
    assert math.isclose(corr["val_auroc"]["spearman_rho"], 1.0, abs_tol=1e-6)
    assert math.isclose(corr["val_interior_auroc"]["spearman_rho"], -1.0, abs_tol=1e-6)
    assert math.isclose(spearman_rho([1, 2, 3, 4], [2, 4, 6, 8]), 1.0, abs_tol=1e-6)
    assert compute_subset_audit(pool)["n_traces"] == len(pool)
