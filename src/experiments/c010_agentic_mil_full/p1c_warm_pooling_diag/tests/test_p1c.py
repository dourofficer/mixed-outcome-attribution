"""Fast CPU unit tests for C010 Pillar 1C (`p1c_warm_pooling_diag`)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.experiments.c010_agentic_mil_full.p1c_warm_pooling_diag.analyze_p1c import analyze_out_dir
from src.experiments.c010_agentic_mil_full.p1c_warm_pooling_diag.prepare_p1c import (
    partition_disjoint_dual_view_pools,
)
from src.experiments.c010_agentic_mil_full.p1c_warm_pooling_diag.standardize_v21 import (
    assign_fixed_dual_view,
    clean_te_cap_steps_v21,
    clean_text_v21,
    is_captain_ww_ag_eligible,
    is_infra_crash_trace,
    merge_computer_terminal_steps,
    render_m1_dual_views_v21,
    slice_last_captain_groupchat,
    standardize_ww_ag_eval_v21,
)
from src.experiments.c010_agentic_mil_full.p1c_warm_pooling_diag.train_p1c import (
    build_objective_config,
    evaluate_val_metrics_p1c,
)


def test_clean_text_v21_hygiene_and_wrappers() -> None:
    raw = (
        "Consider the local file '/local/thanhdo/manhdo/m1_work/abc/foo.csv'. Today's date is 2026-12-26.\n"
        "System: Linux 6.8.0-51-generic (x86_64). Do not use sudo if you need to run commands.\n\n"
        "# Task\nYou need to solve the below question given by a user. You MUST delegate execution to your expert team using the `seek_experts_help` tool.\n\n"
        "# Question\nWhat is 2 + 2?\n\n"
        "# Important Constraint\nYou MUST solve this problem within 35 rounds of conversation. Plan your approach efficiently.\n\n"
        "# Output format (MANDATORY)\nPlease respond in the following structure:\n## ANSWER\n[concise final answer]\n## REASON\n[brief reasoning or evidence used to reach the answer]\n\n"
        "If you obtain and output the final answer, please output 'terminate' in **uppercase** format.\n"
        "Traceback in /export/home3/thanhdo/workspace/foo.py and /local/thanhdo/enroot/data/cap-1/bar and grep /local/thanhdo/ \n"
        "Raw PNG: iVBORw0KGgo" + ("A" * 120) + "\n"
        "## ANSWER: 42\n## REASON: simple"
    )
    cleaned = clean_text_v21(raw, strip_synthetic_wrappers=True)
    for forbidden in (
        "Today's date",
        "System: Linux",
        "seek_experts_help",
        "# Important Constraint",
        "# Output format (MANDATORY)",
        "please output 'terminate'",
        "/export/home3",
        "/local/thanhdo",
        "iVBORw0KGgo",
        "## ANSWER",
        "## REASON",
    ):
        assert forbidden not in cleaned, f"Leaked: {forbidden}"
    assert "/workspace" in cleaned
    assert "<image_omitted>" in cleaned
    assert "What is 2 + 2?" in cleaned
    assert "42" in cleaned and "simple" in cleaned


def test_infra_crash_and_captain_ww_ag_eligibility() -> None:
    enroot_rec = {"outcome_y": 1, "steps": [{"agent": "Exp", "content": "enroot-mount: failed to mount: /workspace"}]}
    assert is_infra_crash_trace(enroot_rec, system="captain_agent")
    ctx_rec = {"outcome_y": 0, "steps": [{"agent": "WebSurfer", "content": "openai.BadRequestError: Error code: 400 - exceeds model's maximum context length (131072)"}]}
    assert is_infra_crash_trace(ctx_rec, system="magentic_one")
    ok_rec = {"outcome_y": 1, "is_timeout": False, "steps": [{"agent": "Exp", "content": "Final answer: 42"}], "te_cap_steps": [{"agent": "Orchestrator", "content": "## Results\nSuccess: 42"}]}
    assert not is_infra_crash_trace(ok_rec, system="captain_agent")
    assert is_captain_ww_ag_eligible(ok_rec)

    # Phantom-rescue & timeout / unexecuted search / orch-failure gates
    to_rec = {**ok_rec, "is_timeout": True}
    assert not is_captain_ww_ag_eligible(to_rec)

    unexec_search = {
        "outcome_y": 1,
        "is_timeout": False,
        "steps": [{"agent": "WebServing_Expert", "content": "Searching...\n```python\nperform_web_search('q')\n```"}],
    }
    assert not is_captain_ww_ag_eligible(unexec_search)

    # Valid bigcodebench/mbpp final function code MUST stay eligible!
    bcb_final = {
        "outcome_y": 1,
        "is_timeout": False,
        "steps": [{"agent": "AlgorithmDesign_Expert", "content": "Solution:\n```python\ndef task_func(x):\n    return x + 1\n```"}],
    }
    assert is_captain_ww_ag_eligible(bcb_final)

    orch_fail_rec = {
        "outcome_y": 1,
        "is_timeout": False,
        "steps": [{"agent": "Exp", "content": "Answer: 99"}],
        "te_cap_steps": [{"agent": "Orchestrator", "content": "The expert team failed to retrieve the data and hallucinated values."}],
    }
    assert not is_captain_ww_ag_eligible(orch_fail_rec)


def test_captain_slicing_and_te_cap_cleanup() -> None:
    steps = [
        {"agent": "Exp1", "content": "You are given: (1) a task and advises from your manager\nAttempt 1"},
        {"agent": "Exp2", "content": "Wrong attempt 1"},
        {"agent": "Exp1", "content": "You are given: (1) a task and advises from your manager\nAttempt 2"},
        {"agent": "Exp2", "content": "Final attempt 2"},
    ]
    sliced, flag = slice_last_captain_groupchat(steps)
    assert flag == 1 and len(sliced) == 2 and "Attempt 2" in sliced[0]["content"]

    te_steps = [
        {"agent": "Orchestrator", "content": 'ToolCalls: [{"name": "seek_experts_help"}]\n\n[Computer_terminal]:\nexitcode: 1\nerr'},
        {"agent": "Orchestrator", "content": "Select next speaker: Computer_terminal\n\n[Computer_terminal]:\nexitcode: 1"},
        {"agent": "Orchestrator", "content": "Select next speaker: WebServing_Expert"},
        {"agent": "Orchestrator", "content": "Select next speaker: WebServing_Expert"},
        {"agent": "WebServing_Expert", "content": "Code\n\n[Computer_terminal]:\nexitcode: 0\n42"},
    ]
    cleaned, st = clean_te_cap_steps_v21(te_steps)
    assert st["n_orch_ct_stripped"] == 2
    assert st["n_sel_ct_dropped"] == 1
    assert st["n_dup_sel_dropped"] == 1
    assert len(cleaned) == 3
    assert "[Computer_terminal]" not in cleaned[0]["content"]
    assert "[Computer_terminal]" in cleaned[2]["content"]


def test_fixed_dual_view_and_disjoint_partition() -> None:
    views = [assign_fixed_dual_view(f"task_{i}", "ww_hc_view", "te_m1_view") for i in range(200)]
    assert assign_fixed_dual_view("task_7", "ww_hc_view", "te_m1_view") == assign_fixed_dual_view("task_7", "ww_hc_view", "te_m1_view")
    n_a = sum(1 for v in views if v == "ww_hc_view")
    assert 80 <= n_a <= 120

    rows = []
    for i in range(20):
        for y in (0, 1):
            rows.append(
                {
                    "id": f"r_{i}_{y}",
                    "source": "frames",
                    "task_id": f"t_{i}",
                    "outcome_y": y,
                    "is_timeout": (i < 4),
                    "steps": [{"agent": "Exp", "content": "Done"}],
                }
            )
    pa, pb, _ = partition_disjoint_dual_view_pools(rows, system="captain_agent", target_per_view=8)
    ta = {r["task_id"] for r in pa}
    tb = {r["task_id"] for r in pb}
    assert ta.isdisjoint(tb)
    assert all(not r["is_timeout"] for r in pa)


def test_m1_updated_ledger_interleaving_and_ww_hc_syntax(tmp_path: Path) -> None:
    lc_dir = tmp_path / "llm_calls"
    lc_dir.mkdir()
    led1 = {
        "output": {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "is_request_satisfied": {"reason": "Not yet", "answer": False},
                                "is_in_loop": {"reason": "No", "answer": False},
                                "is_progress_being_made": {"reason": "Yes", "answer": True},
                                "next_speaker": {"reason": "Search", "answer": "WebSurfer"},
                                "instruction_or_question": {"reason": "Go", "answer": "Please visit example.com"},
                            }
                        )
                    }
                }
            ]
        }
    }
    (lc_dir / "001.json").write_text(json.dumps(led1), encoding="utf-8")
    rec = {
        "id": "r0",
        "task_id": "t0",
        "prompt": "Find X",
        "raw_llm_calls_dir": str(lc_dir),
        "steps": [
            {"agent": "user", "content": "Today's date is 2026-12-26.\nSystem: Linux 6.8\n\nFind X"},
            {"agent": "Orchestrator", "content": "We are working to address the following user request:\n\nFind X"},
            {"agent": "Orchestrator", "content": "Please visit example.com"},
            {"agent": "WebSurfer", "content": "Visited example.com"},
        ],
    }
    te_v, ww_v, st = render_m1_dual_views_v21(rec)
    assert st["n_ledgers_inserted"] == 1
    assert len(te_v["steps"]) == 4
    assert len(ww_v["steps"]) == 5
    assert ww_v["steps"][1]["content"].startswith("Initial plan:\n\nWe are working to address")
    assert ww_v["steps"][2]["agent"] == "Orchestrator"
    assert ww_v["steps"][2]["content"].startswith("Updated Ledger:\n{")
    assert ww_v["steps"][3]["content"] == "Please visit example.com"
    assert ww_v["last_step_chars"] == len("Visited example.com")
    assert "Today's date" not in te_v["steps"][0]["content"]


def test_canonical_computer_terminal_merge_and_eval_mapping() -> None:
    steps = [
        {"agent": "Excel_Expert", "content": "print(1)"},
        {"agent": "Computer_terminal", "content": "exitcode: 0\n1"},
        {"agent": "Verify_Expert", "content": "Looks right"},
        {"agent": "Verify_Expert", "content": "**TERMINATE**"},
    ]
    m_steps, m_omap, st = merge_computer_terminal_steps(steps, [0, 1, 2, 3], drop_standalone_terminate=False)
    assert st["n_merged_ct"] == 1 and st["n_dropped_term"] == 0
    assert len(m_steps) == 3 and m_omap == [0, 2, 3]
    assert "[Computer_terminal]:\nexitcode: 0\n1" in m_steps[0]["content"]

    st0, om0, info0 = merge_computer_terminal_steps([{"agent": "Computer_terminal", "content": "orphan"}], [5])
    assert len(st0) == 1 and om0 == [5] and info0["n_standalone_ct"] == 1

    # WW-AG eval preserves gt_orig -> Expert step, sets gt_local=None (never -1) if gt was merged CT, and strips **TERMINATE** when flagged
    rows = [
        {"id": "w1", "steps": steps, "orig_step_map": [0, 1, 2, 3], "gt_orig": 0},
        {"id": "w2", "steps": steps, "orig_step_map": [0, 1, 2, 3], "gt_orig": 1},
    ]
    ev_keep, info_k = standardize_ww_ag_eval_v21(rows, merge_computer_terminal=True, drop_standalone_terminate=False)
    assert ev_keep[0]["gt_local"] == 0 and ev_keep[1]["gt_local"] is None
    assert info_k["gt_preserved"] == 1 and info_k["gt_lost_to_ct_merge"] == 1

    ev_nt, info_nt = standardize_ww_ag_eval_v21(rows, merge_computer_terminal=True, drop_standalone_terminate=True)
    assert len(ev_nt[0]["steps"]) == 2 and info_nt["n_dropped_term"] == 2


def test_p1c_config_and_botk_frac_val() -> None:
    cfg = yaml.safe_load(Path("scripts/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/config.yaml").read_text())
    p = cfg["params"]
    assert p["lr_lora"] == 2.0e-5 and p["lr_head"] == 1.0e-4
    assert p["pass_var_weight"] == 0.0 and p["logit_l2_weight"] == 0.0 and p["max_grad_norm"] == 1.0
    assert p["fixed_dual_view"] is True and p["merge_computer_terminal_ww_ag"] is True
    assert p["drop_standalone_terminate"] is False
    assert len(p["arms"]) == 8

    for name, ac in p["arms"].items():
        oc = build_objective_config(p, ac)
        assert oc.prefix_bce_weight == 0.0 and oc.bag_bce_weight == 1.0
        if "botk_frac_20" in name:
            assert oc.objective == "sym_botk_frac_mean" and oc.topk_frac == 0.20

    scored = [
        {"id": "p1", "task_id": "t1", "source": "s", "outcome_y": 1, "bag_logit": 2.0, "z0": 0.1, "step_logits": [1, 1, 1, 1, 1, 2], "scoreable_mask": [True] * 6},
        {"id": "f1", "task_id": "t1", "source": "s", "outcome_y": 0, "bag_logit": -2.0, "z0": 0.1, "step_logits": [1, 1, 1, 1, 1, -5], "scoreable_mask": [True] * 6},
    ]
    vm = evaluate_val_metrics_p1c(scored, objective="sym_botk_frac_mean", topk_frac=0.20, interior_trim=2)
    assert vm["val_auroc"] == 1.0 and vm["val_interior_auroc"] == 0.5


def test_analyze_p1c_all_readouts(tmp_path: Path) -> None:
    arm_dir = tmp_path / "arms" / "m1_warm_softmin_k05"
    arm_dir.mkdir(parents=True)
    rd_one = {"top1": 0.3, "top3": 0.5, "top5": 0.6, "health": {"pred_last_rate": 0.1, "max_single_step_idx": 4, "max_single_step_rate": 0.15}}
    rds = {k: rd_one for k in ("logit_drop", "logit_drop_z0", "prob_drop", "prob_drop_med0", "first_error_post", "first_thresh_05", "neg_logit")}
    res = {
        "arm": "m1_warm_softmin_k05",
        "system_key": "m1",
        "eval_history": [
            {
                "tag": "ep1.0",
                "epoch": 1.0,
                "val": {"val_auroc": 0.72, "val_pair_acc": 0.74, "val_interior_auroc": 0.68, "val_softmin_k05_auroc": 0.72, "within_std_mean": 1.5, "interior_minus_last_z": 0.2},
                "ood": {"ww_hc": {"readouts": rds}, "te_m1": {"readouts": rds}},
            }
        ],
    }
    (arm_dir / "arm_results.json").write_text(json.dumps(res), encoding="utf-8")
    out = analyze_out_dir(tmp_path)
    assert "m1_warm_softmin_k05" in out["arms"]
    assert (tmp_path / "summary.md").is_file()
