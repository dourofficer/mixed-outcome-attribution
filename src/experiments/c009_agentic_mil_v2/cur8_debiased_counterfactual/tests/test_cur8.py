"""Unit tests for Exp 12 (cur8_debiased_counterfactual): stale-2026 filter, 1-per-nonmixed-task cap,
exact mixed pairing, symmetric ledger exposure (zero filler), and config resolution."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from src.experiments.c009_agentic_mil_v2.cur8_debiased_counterfactual.build_cur8 import (
    is_stale_fanoutqa_2026,
    select_cur8_records,
)
from src.experiments.c009_agentic_mil_v2.cur8_debiased_counterfactual.ledger_exposure import (
    apply_symmetric_ledger_exposure,
    format_orchestrator_as_ledger_json,
)
from src.experiments.c009_agentic_mil_v2.cur8_debiased_counterfactual.eval_align_and_soup import (
    average_c009_checkpoints,
    normalize_te_toolcalls,
)
from src.experiments.c009_agentic_mil_v2.cur8_debiased_counterfactual.run import build_arm_configs
from src.utils.config import resolve


def _make_rec(rid: str, tid: str, src: str, y: int, *, n_steps: int = 20, last_chars: int = 700, is_to: bool = False, coder: bool = False):
    return {
        "id": rid,
        "task_id": tid,
        "source": src,
        "outcome_y": y,
        "n_steps": n_steps,
        "last_step_chars": last_chars,
        "is_timeout": is_to,
        "has_filesurfer": False,
        "has_websurfer": True,
        "has_coder": coder,
        "steps": [
            {"index": 0, "agent": "User", "canonical_agent": "User", "content": "q"},
            {"index": 1, "agent": "Orchestrator", "canonical_agent": "Orchestrator", "content": "We are working to address the request."},
            {"index": 2, "agent": "Orchestrator", "canonical_agent": "Orchestrator", "content": "Search Wikipedia for X."},
            {"index": 3, "agent": "WebSurfer", "canonical_agent": "WebSurfer", "content": "I typed X into the browser search bar."},
            {"index": 4, "agent": "Orchestrator", "canonical_agent": "Orchestrator", "content": "## ANSWER 42"},
        ],
        "scoreable_mask": [False, True, True, True, True],
    }


def test_stale_fanoutqa_2026_symmetric() -> None:
    assert is_stale_fanoutqa_2026("fanoutqa", "As of 2026, the top 5 are...")
    assert not is_stale_fanoutqa_2026("fanoutqa", "As of 2024, the top 5 are...")
    assert not is_stale_fanoutqa_2026("dsqa", "As of 2026, the answer is...")


def test_select_cur8_enforces_exact_mixed_and_max1_nonmixed() -> None:
    pool = [
        # Mixed task t_mix: 1 pass + 3 fails -> exact 1:1 pair (2 traces)
        _make_rec("m_p1", "t_mix", "dsqa", 1, n_steps=20, last_chars=700),
        _make_rec("m_f1", "t_mix", "dsqa", 0, n_steps=21, last_chars=710),
        _make_rec("m_f2", "t_mix", "dsqa", 0, n_steps=40, last_chars=1500),
        _make_rec("m_f3", "t_mix", "dsqa", 0, n_steps=45, last_chars=1600),
        # Non-mixed all-fail task t_af with 4 duplicate rollouts -> STRICTLY max 1 trace!
        _make_rec("af_1", "t_af1", "dsqa", 0, n_steps=22, last_chars=720),
        _make_rec("af_2", "t_af1", "dsqa", 0, n_steps=23, last_chars=730),
        _make_rec("af_3", "t_af1", "dsqa", 0, n_steps=24, last_chars=740),
        _make_rec("af_4", "t_af1", "dsqa", 0, n_steps=25, last_chars=750),
        # Non-mixed all-pass task t_ap with 3 duplicate rollouts -> STRICTLY max 1 trace!
        _make_rec("ap_1", "t_ap1", "dsqa", 1, n_steps=22, last_chars=720),
        _make_rec("ap_2", "t_ap1", "dsqa", 1, n_steps=23, last_chars=730),
        _make_rec("ap_3", "t_ap1", "dsqa", 1, n_steps=24, last_chars=740),
    ]
    sel = select_cur8_records(pool, seed=42)
    assert len(sel) == 4  # 2 mixed + 1 non-mixed fail + 1 non-mixed pass
    assert sum(r["outcome_y"] for r in sel) == 2
    by_t = defaultdict(list)
    for r in sel:
        by_t[r["task_id"]].append(r)
    assert len(by_t["t_mix"]) == 2 and {r["outcome_y"] for r in by_t["t_mix"]} == {0, 1}
    assert len(by_t["t_af1"]) == 1
    assert len(by_t["t_ap1"]) == 1
    # Verify closest sibling was chosen for t_mix
    mix_ids = {r["id"] for r in by_t["t_mix"]}
    assert mix_ids == {"m_p1", "m_f1"}


def test_symmetric_ledger_exposure_invariants() -> None:
    rows = [
        _make_rec("r1", "t1", "dsqa", 1),
        _make_rec("r2", "t1", "dsqa", 0),
    ]
    out, stats = apply_symmetric_ledger_exposure(rows, frac=1.0, seed=42)
    assert stats["n_traces_modified"] == 2
    for orig, mod in zip(rows, out):
        assert len(mod["steps"]) == len(orig["steps"])  # ZERO filler steps injected!
        assert mod["scoreable_mask"] == orig["scoreable_mask"]
        assert mod["outcome_y"] == orig["outcome_y"]
        # Initial plan & final answer untouched; interior Orch step 2 becomes Updated Ledger JSON
        assert mod["steps"][1]["content"] == orig["steps"][1]["content"]
        assert mod["steps"][2]["content"].startswith("Updated Ledger:\n{")
        parsed = json.loads(mod["steps"][2]["content"].split("Updated Ledger:\n", 1)[1])
        assert parsed["next_speaker"]["answer"] == "WebSurfer"
        assert "Search Wikipedia for X." in parsed["instruction_or_question"]["answer"]
        assert mod["steps"][4]["content"] == orig["steps"][4]["content"]
        assert all("Next speaker " not in st["content"] for st in mod["steps"])


def test_build_exp12_arm_configs() -> None:
    cfg = resolve(Path("scripts/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/config.yaml"))
    arms = build_arm_configs(cfg, smoke=False)
    assert len(arms) == 4
    assert arms["cur8_k3_prefbt025_ctrl"].max_seq_len == 24576
    assert arms["cur8_k3_prefbt025_ctrl"].prefix_horizon_trim_last is False
    assert arms["cur8_k3_intbt050"].pairwise_bt_weight == 0.5
    assert arms["cur8_k3_intbt050"].prefix_horizon_trim_last is True
    assert arms["cur8_k3_intbt050_l2"].logit_l2_weight == 5e-4
    assert arms["cur8_k3_intbt050_l2"].pass_var_weight == 0.0
    assert arms["cur8_ledger25_k3_intbt050"].prefix_horizon_trim_last is True
    assert "ledger25" in arms["cur8_ledger25_k3_intbt050"].train_file


def test_normalize_te_toolcalls_dedups_and_renders() -> None:
    raw = (
        'ToolCalls: [{"id": "call_1", "type": "function", "function": {"name": "web_search", '
        '"arguments": "{\\"query\\":\\"Carl Nebel\\",\\"reasoning\\":\\"Find dates\\"}"}}]\n'
        'ToolLogs: [{"id": "call_1", "type": "function", "function": {"name": "web_search", '
        '"arguments": "{\\"query\\":\\"Carl Nebel\\",\\"reasoning\\":\\"Find dates\\"}"}}]'
    )
    out = normalize_te_toolcalls(raw)
    assert "I typed 'Carl Nebel' into the browser search bar. (Find dates)" == out
    assert "ToolCalls:" not in out and "ToolLogs:" not in out
    assert normalize_te_toolcalls("Regular prose step") == "Regular prose step"

