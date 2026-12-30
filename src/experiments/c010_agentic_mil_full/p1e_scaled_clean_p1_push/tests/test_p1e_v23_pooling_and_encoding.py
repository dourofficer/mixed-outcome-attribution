"""Fast CPU unit tests for P1E-v2 (StandardizeV2.3 encoding, 24k GC guard, and full-trace objectives)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[5]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.pooling_p1e import (  # noqa: E402
    P1EObjectiveConfig,
    compute_cvar_k,
    compute_p1e_trace_loss,
    pool_p1e_bag_from_logits,
    pool_p1e_np,
)
from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.train_p1e import (  # noqa: E402
    _select_smoke_train_rows,
)
from src.utils.agentic_v2 import split_action_and_tool_output  # noqa: E402
from src.utils.fast_mil_engine import compute_adaptive_gc_fraction  # noqa: E402


def test_split_action_and_tool_output_merged_captain_expert() -> None:
    expert_code = "Let's parse the CSV file.\n```python\nimport pandas as pd\nprint(pd.read_csv('x.csv').head())\n```"
    stdout_blob = "exitcode: 0 (execution succeeded)\nCode output:\n" + ("row_value_12345\n" * 400)
    content = f"{expert_code}\n\n[Computer_terminal]:\n{stdout_blob}"

    sp = split_action_and_tool_output("Data_Analyst", content)
    assert sp.has_tool_output is True
    assert sp.tool_output_kind == "merged_computer_terminal"
    assert content[: sp.action_char_end] == expert_code
    assert sp.action_plus_status_char_end > sp.action_char_end

    # Single-newline variant also splits cleanly
    content_1nl = f"{expert_code}\n[Computer_terminal]:\n{stdout_blob}"
    sp1 = split_action_and_tool_output("Expert", content_1nl)
    assert sp1.has_tool_output is True
    assert sp1.tool_output_kind == "merged_computer_terminal"
    assert content_1nl[: sp1.action_char_end] == expert_code

    # Orchestrator remains pure_action even if it mentions [Computer_terminal]:
    sp_orch = split_action_and_tool_output("Orchestrator", content)
    assert sp_orch.has_tool_output is False
    assert sp_orch.tool_output_kind == "pure_action"


def test_adaptive_gc_fraction_clamps_above_16k_on_80gb() -> None:
    assert compute_adaptive_gc_fraction(24576, 32, total_vram_gb=79.2) == 1.0
    assert compute_adaptive_gc_fraction(16385, 32, total_vram_gb=80.0) == 1.0
    assert compute_adaptive_gc_fraction(10240, 32, total_vram_gb=79.2) < 1.0
    assert compute_adaptive_gc_fraction(16384, 32, total_vram_gb=79.2) < 1.0


def test_compute_cvar_k_schedule() -> None:
    assert compute_cvar_k(1) == 1
    assert compute_cvar_k(2) == 2
    for t in (5, 8, 10, 12):
        assert compute_cvar_k(t) == 2
    assert compute_cvar_k(15) == 3
    assert compute_cvar_k(20) == 4
    for t in (25, 40, 60):
        assert compute_cvar_k(t) == 5


@pytest.mark.parametrize("objective", ("full_sm05", "full_sm10", "full_botk3", "full_cvar20_sm10"))
def test_full_trace_objectives_torch_numpy_parity_and_gradients(objective: str) -> None:
    rng = np.random.default_rng(2026)
    cfg = P1EObjectiveConfig(
        objective=objective,
        kappa=0.5 if objective == "full_sm05" else 1.0,
        botk_k=3,
        botk_blend=0.50,
        cvar_frac=0.20,
        cvar_min_k=2,
        cvar_max_k=5,
        interior_weight=0.0,
        max_tail_trim=0,
        max_tail_frac=0.0,
    )
    for t in (2, 5, 15, 30):
        vals = rng.normal(loc=0.2, scale=1.5, size=t).astype(np.float32)
        z = torch.tensor(vals, dtype=torch.float32, requires_grad=True)
        bag, int_l, full_l = pool_p1e_bag_from_logits(z, cfg)
        assert torch.allclose(bag, int_l)
        assert torch.allclose(bag, full_l)

        np_bag = pool_p1e_np(vals.tolist(), cfg)
        assert abs(float(bag.item()) - np_bag) < 1e-5

        bag.backward()
        assert z.grad is not None
        assert torch.isfinite(z.grad).all()
        if objective in ("full_sm05", "full_sm10", "full_cvar20_sm10"):
            # Smooth anchor ensures strictly positive gradient reaches every valid step (zero gradient starvation)
            assert (z.grad > 0.0).all(), f"{objective} starved step(s) at T={t}: {z.grad}"
        else:
            # Pure botk3 activates exactly min(3, T) lowest steps
            assert int((z.grad > 0.0).sum().item()) == min(3, t)


def test_compute_p1e_trace_loss_full_trace_single_bce() -> None:
    head = nn.Linear(4, 1)
    hidden = torch.randn(12, 4, requires_grad=True)
    cfg = P1EObjectiveConfig(objective="full_cvar20_sm10", kappa=1.0)
    out = compute_p1e_trace_loss(head, hidden, [True] * 12, y_val=0.0, obj_cfg=cfg)
    assert torch.allclose(out["bag_bce"], out["full_bce"])
    assert torch.allclose(out["int_bce"], out["full_bce"])
    out["loss"].backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()


def test_select_smoke_train_rows_includes_longest_and_balanced_pairs() -> None:
    rows = []
    for i in range(12):
        rows.append({"id": f"p{i}", "task_id": f"t{i}", "source": "s1", "outcome_y": 1, "steps": [{"content": "a" * (100 + i)}]})
        rows.append({"id": f"f{i}", "task_id": f"t{i}", "source": "s1", "outcome_y": 0, "steps": [{"content": "b" * (100 + i)}]})
    # Make task t9 pass trace huge so it is unambiguously the longest trace
    rows[18]["steps"] = [{"content": "X" * 50000}]
    smoke_rows = _select_smoke_train_rows(rows, target_total=16)
    assert len(smoke_rows) == 16
    assert sum(int(r["outcome_y"]) == 1 for r in smoke_rows) == 8
    assert sum(int(r["outcome_y"]) == 0 for r in smoke_rows) == 8
    ids = {r["id"] for r in smoke_rows}
    assert "p9" in ids and "f9" in ids
