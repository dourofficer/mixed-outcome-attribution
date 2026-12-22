"""Unit tests for Exp 13 (engineering_refinements_v1): cur9 max-2 non-mixed cap, training-only terminal-pool masking,
and 2x2 factorial config resolution."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch

from src.experiments.c009_agentic_mil_v2.engineering_refinements_v1.build_cur9 import select_cur9_records
from src.experiments.c009_agentic_mil_v2.engineering_refinements_v1.eval_unified_align import (
    normalize_mpbench_text,
    normalize_te_toolcalls,
    normalize_wwhc_text,
    unwrap_te_instruction_json,
)
from src.experiments.c009_agentic_mil_v2.engineering_refinements_v1.run import build_arm_configs
from src.utils.agentic_mil_engine import _mask_last_valid
from src.utils.config import resolve


def _rec(rid: str, tid: str, src: str, y: int, *, n_steps: int = 20, last_chars: int = 700):
    return {
        "id": rid,
        "task_id": tid,
        "source": src,
        "outcome_y": y,
        "n_steps": n_steps,
        "last_step_chars": last_chars,
        "is_timeout": False,
        "has_filesurfer": False,
        "has_websurfer": True,
        "has_coder": False,
    }


def test_select_cur9_caps_nonmixed_at_2() -> None:
    pool = [
        _rec("af1", "t_af", "dsqa", 0),
        _rec("af2", "t_af", "dsqa", 0),
        _rec("af3", "t_af", "dsqa", 0),
        _rec("af4", "t_af", "dsqa", 0),
        _rec("ap1", "t_ap", "dsqa", 1),
        _rec("ap2", "t_ap", "dsqa", 1),
        _rec("ap3", "t_ap", "dsqa", 1),
    ]
    sel = select_cur9_records(pool, seed=42, max_per_nonmixed_task=2)
    by_t = defaultdict(list)
    for r in sel:
        by_t[r["task_id"]].append(r)
    assert len(by_t["t_af"]) == 2
    assert len(by_t["t_ap"]) == 2


def test_mask_last_valid_excludes_only_final_true_slot() -> None:
    m = torch.tensor([False, True, True, True, False], dtype=torch.bool)
    out = _mask_last_valid(m)
    assert out.tolist() == [False, True, True, False, False]
    # Single-valid mask is preserved so pooling never sees empty mask
    m1 = torch.tensor([False, True, False], dtype=torch.bool)
    assert _mask_last_valid(m1).tolist() == [False, True, False]


def test_build_exp13_arm_configs() -> None:
    cfg = resolve(Path("scripts/experiments/c009_agentic_mil_v2/engineering_refinements_v1/config.yaml"))
    arms = build_arm_configs(cfg, smoke=False)
    assert len(arms) == 4
    assert arms["cur9_last_prefbt025"].pooling_mode == "last_token"
    assert arms["cur9_last_prefbt025"].mask_last_step_in_train_pool is False
    assert arms["cur9_actlast_prefbt025"].pooling_mode == "action_plus_step_last"
    assert arms["cur9_last_maskterm_prefbt025"].mask_last_step_in_train_pool is True
    assert arms["cur9_actlast_maskterm_l2"].pooling_mode == "action_plus_step_last"
    assert arms["cur9_actlast_maskterm_l2"].mask_last_step_in_train_pool is True
    assert arms["cur9_actlast_maskterm_l2"].logit_l2_weight == 5e-4


def test_unified_magentic_one_artifact_cleaners() -> None:
    # WW-HC UserWarning + Initial plan + WebSurfer boilerplate
    ww_o = "Initial plan:\n\nWe are working.\n/usr/local/lib/python3.11/site-packages/autogen_magentic_one/agents/orchestrator.py:184: UserWarning: Resolved model mismatch\n  response = await x"
    ww_o_clean = normalize_wwhc_text("Orchestrator", ww_o)
    assert ww_o_clean == "We are working."
    # MP-Bench harness footer + FINAL ANSWER -> ## ANSWER
    mp_o = "FINAL ANSWER: Alfonso Visconti\nSCENARIO.PY COMPLETE !#!#\nSCENARIO.PY RUNTIME: 252 !#!#\nRUN.SH COMPLETE !#!#"
    assert normalize_mpbench_text("Orchestrator", mp_o) == "## ANSWER Alfonso Visconti"
    # TE-M1 raw progress-ledger JSON unwrap
    te_j = '{"instruction_or_question":{"answer":"Search ScienceDirect.","reason":"Need data."},"is_in_loop":{"answer":false}}'
    ans, unwrapped = unwrap_te_instruction_json(te_j)
    assert unwrapped is True and ans == "Search ScienceDirect."
    # TE-M1 duplicated ToolCalls/ToolLogs
    tc = 'ToolCalls: [{"id":"c1","type":"function","function":{"name":"click","arguments":"{\\"target_id\\":42,\\"reasoning\\":\\"open\\"}"}}]\nToolLogs: [{"id":"c1"}]'
    assert normalize_te_toolcalls(tc) == "I clicked element 42. (open)"

