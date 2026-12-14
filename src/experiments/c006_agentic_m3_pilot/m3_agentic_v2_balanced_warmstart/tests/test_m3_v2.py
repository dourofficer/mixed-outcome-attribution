"""Unit tests for C006 v2 exact 50/50 balanced paired batching, smoke slicing, and warm-start ckpt I/O."""

from __future__ import annotations

import collections
from pathlib import Path

import torch
import torch.nn as nn

from src.experiments.c006_agentic_m3_pilot.m3_agentic_v2_balanced_warmstart.train import select_balanced_smoke_rows
from src.utils.agentic_m3 import (
    build_balanced_paired_batches,
    load_agentic_m3_ckpt,
    save_agentic_m3_ckpt,
)
from src.utils.gen_ab_lora import inject_lora
from src.utils.step_value_lora import StepValueHead


def _make_synthetic_dataset() -> list[dict]:
    """Synthetic dataset mirroring Option A: imbalanced classes, mixed + disjoint tasks, 6 sources."""
    rows: list[dict] = []
    sources = ["dabench", "dsqa", "frames", "math", "taskcraft", "webwalkerqa"]
    # 30 mixed tasks (2 pass, 1 fail each) + 20 all-pass tasks (2 each) + 10 all-fail tasks (2 each)
    # Total: 100 pass, 50 fail
    tid = 0
    for i in range(30):
        src = sources[i % len(sources)]
        rows.append({"task_id": f"m_{tid}", "outcome_y": 1, "source": src})
        rows.append({"task_id": f"m_{tid}", "outcome_y": 1, "source": src})
        rows.append({"task_id": f"m_{tid}", "outcome_y": 0, "source": src})
        tid += 1
    for i in range(20):
        src = sources[i % len(sources)]
        rows.append({"task_id": f"p_{tid}", "outcome_y": 1, "source": src})
        rows.append({"task_id": f"p_{tid}", "outcome_y": 1, "source": src})
        tid += 1
    for i in range(10):
        src = sources[i % len(sources)]
        rows.append({"task_id": f"f_{tid}", "outcome_y": 0, "source": src})
        rows.append({"task_id": f"f_{tid}", "outcome_y": 0, "source": src})
        tid += 1
    return rows


def test_balanced_paired_batches_invariants() -> None:
    rows = _make_synthetic_dataset()
    batches_ep1 = build_balanced_paired_batches(rows, batch_size=16, seed=42, epoch=1)
    batches_ep2 = build_balanced_paired_batches(rows, batch_size=16, seed=42, epoch=2)

    assert len(batches_ep1) == 13  # ceil(100 / 8) = 13
    assert batches_ep1 != batches_ep2, "Epochs must produce distinct shuffles"

    seen_pos = collections.Counter()
    seen_neg = collections.Counter()
    mixed_colocated = 0

    for b in batches_ep1:
        assert len(b) == 16
        assert len(set(b)) == 16, "No duplicate trace indices within the same batch"
        ys = [rows[i]["outcome_y"] for i in b]
        assert sum(ys) == 8, "Every batch must have exact 8 passes"
        assert sum(1 - y for y in ys) == 8, "Every batch must have exact 8 fails"
        # Rank-0 and rank-1 strided slices must each get 4 pass + 4 fail
        for rank in (0, 1):
            local_ys = [rows[i]["outcome_y"] for i in b[rank::2]]
            assert sum(local_ys) == 4 and len(local_ys) == 8

        # Count mixed-task sibling co-locations in this batch
        pos_tasks = {rows[i]["task_id"] for i in b if rows[i]["outcome_y"] == 1}
        neg_tasks = {rows[i]["task_id"] for i in b if rows[i]["outcome_y"] == 0}
        mixed_colocated += len(pos_tasks & neg_tasks)

        for i in b:
            if rows[i]["outcome_y"] == 1:
                seen_pos[i] += 1
            else:
                seen_neg[i] += 1

    # Every unique pass and fail must be visited at least once
    assert len(seen_pos) == 100
    assert len(seen_neg) == 50
    # Minority class (50 fails for 104 slots) appears at most 3x (actually 2x or 3x for 104/50)
    assert max(seen_neg.values()) <= 3
    # All 30 mixed tasks have at least one sibling pair co-located in the same batch
    assert mixed_colocated >= 30


def test_select_balanced_smoke_rows_handles_sorted_input() -> None:
    # Mimics prep smoke file where all passes come before all fails
    rows = [{"task_id": f"t{i}", "outcome_y": 1} for i in range(16)] + [
        {"task_id": f"t{i}", "outcome_y": 0} for i in range(16)
    ]
    sub = select_balanced_smoke_rows(rows, n_traces=8)
    assert len(sub) == 8
    assert sum(r["outcome_y"] == 1 for r in sub) == 4
    assert sum(r["outcome_y"] == 0 for r in sub) == 4
    # Mixed tasks must be preferred so pass and fail share task_ids
    pos_tids = {r["task_id"] for r in sub if r["outcome_y"] == 1}
    neg_tids = {r["task_id"] for r in sub if r["outcome_y"] == 0}
    assert pos_tids == neg_tids


def test_warm_start_save_and_load_roundtrip(tmp_path: Path) -> None:
    class _TinyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)

    m1 = _TinyBackbone()
    inject_lora(m1, target_modules=("q_proj",), r=2, alpha=4.0, dropout=0.0, adapter_names=("step",))
    h1 = StepValueHead(hidden_size=8, init_bias=0.0)
    with torch.no_grad():
        m1.q_proj.lora_A["step"].weight.fill_(0.25)
        m1.q_proj.lora_B["step"].weight.fill_(-0.5)
        h1.proj.weight.fill_(0.75)
        h1.proj.bias.fill_(-1.25)

    ckpt_path = tmp_path / "warm.pt"
    save_agentic_m3_ckpt(m1, h1, adapter_name="step", path=ckpt_path, metadata={"opt_step": 312})

    m2 = _TinyBackbone()
    inject_lora(m2, target_modules=("q_proj",), r=2, alpha=4.0, dropout=0.0, adapter_names=("step",))
    h2 = StepValueHead(hidden_size=8, init_bias=0.0)
    meta = load_agentic_m3_ckpt(m2, h2, adapter_name="step", path=ckpt_path)

    assert meta["opt_step"] == 312
    assert torch.allclose(m2.q_proj.lora_A["step"].weight, m1.q_proj.lora_A["step"].weight)
    assert torch.allclose(m2.q_proj.lora_B["step"].weight, m1.q_proj.lora_B["step"].weight)
    assert torch.allclose(h2.proj.weight, h1.proj.weight)
    assert torch.allclose(h2.proj.bias, h1.proj.bias)
