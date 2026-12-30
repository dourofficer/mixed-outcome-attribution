"""Fast CPU property & invariant tests for StandardizeV2, Captain dual-view rendering, and z_t health metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.utils.standardize_v2 import (
    WW_OCR_PREFIX,
    apply_global_hygiene,
    compute_readout_scores_v2,
    evaluate_predictions_v2,
    load_all_eval_splits_v2,
    load_te_cap_v2,
    render_captain_dual_views,
    standardize_m1_train_trace,
    strip_duplicate_dom_viewport,
)

REPO = Path(__file__).resolve().parents[5]
DATA_ROOT = REPO / "data/attribution"
OCR_CACHE = REPO / "baselines/assets/te_m1_ocr_cache.json"


def test_global_hygiene_invariants() -> None:
    raw = (
        "## ANSWER\n42\n\n## REASON\n"
        "Loaded /local/thanhdo/m1_work/run_123/data.csv and /local/thanhdo/captain_work/abc/x.py\n"
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==\n"
        "The following metadata was extracted from the webpage:\n{\"jsonld\": [\"huge\"]}\n"
        "Here is a screenshot of the page.\n"
        "SCENARIO.PY COMPLETE !#!#\n"
        "TERMINATE"
    )
    out = apply_global_hygiene(raw, strip_metadata=True, strip_headers=True, strip_terminate=True)
    assert "## ANSWER" not in out
    assert "## REASON" not in out
    assert "42" in out
    assert "/local/thanhdo" not in out
    assert "/workspace/data.csv" in out
    assert "/workspace/x.py" in out
    assert "base64," not in out
    assert "<data:image_omitted>" in out
    assert "jsonld" not in out
    assert "SCENARIO.PY COMPLETE" not in out
    assert not out.endswith("TERMINATE")
    # Preserve non-empty content when entire step is TERMINATE
    assert apply_global_hygiene("TERMINATE") == "TERMINATE"


def test_strip_duplicate_dom_only_when_ocr_nonempty() -> None:
    with_ocr = (
        "The web browser is open.\n"
        "The following text is visible in the viewport:\nDOM line 1\nDOM line 2\n"
        f"{WW_OCR_PREFIX}\nOCR line 1\n<Image>"
    )
    cleaned = strip_duplicate_dom_viewport(with_ocr)
    assert "DOM line 1" not in cleaned
    assert "OCR line 1" in cleaned

    no_ocr = "The web browser is open.\nThe following text is visible in the viewport:\nDOM line 1\n"
    assert "DOM line 1" in strip_duplicate_dom_viewport(no_ocr)


def test_standardize_v2_real_benchmarks_counts_ocr_and_zero_leakage() -> None:
    if not DATA_ROOT.is_dir():
        pytest.skip("data/attribution not mounted")
    splits, diag = load_all_eval_splits_v2(
        DATA_ROOT,
        ocr_cache_path=OCR_CACHE if OCR_CACHE.is_file() else None,
        unified=True,
        te_cap_drop_speaker_select=False,
    )
    assert len(splits["ww_hc"]) == 58
    assert len(splits["ww_ag"]) == 126
    assert sum(1 for r in splits["ww_ag"] if not r["recast_excluded"]) == 124
    assert len(splits["te_m1"]) == 90
    assert len(splits["te_cap"]) == 85

    # Zero future-LLM leakage
    assert diag["te_m1_diag"]["leak_violations"] == []
    assert diag["te_cap_diag"]["leak_violations"] == []

    # Exact 100% OCR attachment on TE-M1 screenshots when cache is present
    if OCR_CACHE.is_file():
        assert diag["te_m1_diag"]["counts"]["env_imgs_seen"] > 0
        assert diag["te_m1_diag"]["counts"]["env_imgs_ocred"] == diag["te_m1_diag"]["counts"]["env_imgs_seen"]
        n_ocr_traces = sum(1 for r in splits["te_m1"] if any(WW_OCR_PREFIX in st["content"] for st in r["steps"]))
        assert n_ocr_traces == 68
    # Strict role-matched, single-post-action TE-M1 env observation invariants (no Orchestrator OCR pollution or repeats)
    for r in splits["te_m1"]:
        for st in r["steps"]:
            oroles = st.get("obs_roles") or []
            assert len(oroles) <= 1, f"{r['id']} step {st['index']} attached >1 obs: {oroles}"
            assert st["content"].count(WW_OCR_PREFIX) <= 1, f"{r['id']} step {st['index']} duplicated OCR block"
            if st["agent"] != "WebSurfer":
                assert "WebSurfer" not in oroles, f"Non-WebSurfer step {st['agent']} polluted with WebSurfer obs"
                assert WW_OCR_PREFIX not in st["content"], f"Non-WebSurfer step {st['agent']} contains browser OCR"
            if st["agent"] != "FileSurfer":
                assert "FileSurfer" not in oroles, f"Non-FileSurfer step {st['agent']} polluted with FileSurfer obs"

    # WW-HC: no Next speaker fillers, no raw HTML metadata, valid orig_step_map bijection
    # (1/58 known trace ww_hc_16 has gt_orig=15 on a 'Next speaker WebSurfer' filler; denominator stays n=58)
    assert sum(1 for r in splits["ww_hc"] if r["gt_local"] >= 0) == 57
    for r in splits["ww_hc"]:
        if r["gt_local"] >= 0:
            assert r["orig_step_map"][r["gt_local"]] == r["gt_orig"]
        for st in r["steps"]:
            assert not (st["content"].startswith("Next speaker ") and len(st["content"]) < 80)
            assert "The following metadata was extracted from the webpage:" not in st["content"]

    # WW-AG: uses `name` before `role` (so agent names are not just 'user'/'assistant')
    ww_ag_agents = {st["agent"] for r in splits["ww_ag"] for st in r["steps"]}
    assert "Computer_terminal" in ww_ag_agents
    assert any(ag.endswith("_Expert") for ag in ww_ag_agents)

    # TE-Cap: 100% Step 0 is Orchestrator team-assemble JSON; speaker-select canonicalized when drop=False
    assert all(r["steps"][0]["agent"] == "Orchestrator" for r in splits["te_cap"])
    assert diag["te_cap_diag"]["counts"]["canonicalized_speaker_select"] >= 700
    assert diag["te_cap_diag"]["counts"]["steps_with_term_obs"] >= 300

    # TE-Cap drop_speaker_select=True drops speaker-select turns cleanly without corrupting remaining orig_step_map
    te_cap_drop, diag_drop = load_te_cap_v2(DATA_ROOT, unified=True, drop_speaker_select=True)
    assert len(te_cap_drop) == 85
    assert diag_drop["counts"]["dropped_speaker_select"] >= 700
    assert sum(1 for r in te_cap_drop if r["gt_local"] < 0) == 4  # the 4 known speaker-select GT traces


def test_captain_dual_view_rendering_and_k1_step0_prepend(tmp_path: Path) -> None:
    lc_dir = tmp_path / "llm_calls"
    lc_dir.mkdir()
    # Synthetic k=1 rollout missing Step-0 team-assemble JSON (reloaded from _team_states)
    (lc_dir / "001.json").write_text(
        json.dumps({"input": {"messages": []}, "output": {"choices": [{"message": {"content": "WebServing_Expert"}}]}}),
        encoding="utf-8",
    )
    (lc_dir / "002.json").write_text(
        json.dumps(
            {
                "input": {"messages": [{"role": "system", "content": "You are WebServing_Expert"}]},
                "output": {"choices": [{"message": {"content": "```python\nprint(1)\n```"}}]},
            }
        ),
        encoding="utf-8",
    )
    (lc_dir / "003.json").write_text(
        json.dumps(
            {
                "input": {"messages": [{"name": "Computer_terminal", "role": "user", "content": "exitcode: 0\n1"}]},
                "output": {"choices": [{"message": {"content": "## ANSWER\n1\n## REASON\ndone"}}]},
            }
        ),
        encoding="utf-8",
    )
    rec = {
        "id": "cap/t1/k1",
        "task_id": "t1",
        "outcome_y": 1,
        "steps": [
            {"index": 0, "agent": "user", "content": "Solve Q"},
            {"index": 1, "agent": "WebServing_Expert", "content": "# General Task\nSolve Q"},
            {"index": 2, "agent": "Computer_terminal", "content": "exitcode: 0\n1"},
        ],
    }
    k0_s0 = {"agent": "Orchestrator", "content": '```json\n{"Web": "WebServing_Expert"}\n```'}
    views = render_captain_dual_views(rec, llm_calls_dir=lc_dir, k0_team_assemble_step=k0_s0)

    # WW-AG view drops redundant leading 'user' step so Step 0 is '# General Task'
    ww_v = views["ww_ag_view"]
    assert ww_v["steps"][0]["agent"] == "WebServing_Expert"
    assert len(ww_v["steps"]) == 2

    # TE-Cap view prepends k=0 Step-0 team-assemble JSON, canonicalizes speaker-select, attaches terminal stdout, strips ## ANSWER
    te_v = views["te_cap_view"]
    assert te_v["steps"][0]["agent"] == "Orchestrator"
    assert "```json" in te_v["steps"][0]["content"]
    assert te_v["steps"][1]["content"] == "Select next speaker: WebServing_Expert"
    assert "[Computer_terminal]:" in te_v["steps"][2]["content"]
    assert "## ANSWER" not in te_v["steps"][3]["content"]


def test_standardize_m1_train_trace() -> None:
    rec = {
        "id": "m1/t1/k0",
        "steps": [
            {"index": 0, "agent": "MagenticOneOrchestrator", "content": "## ANSWER\nHi\n/local/thanhdo/m1_work/x/f.csv\nTERMINATE"},
        ],
    }
    out = standardize_m1_train_trace(rec)
    assert out["steps"][0]["agent"] == "Orchestrator"
    assert "## ANSWER" not in out["steps"][0]["content"]
    assert "/workspace/f.csv" in out["steps"][0]["content"]
    assert not out["steps"][0]["content"].endswith("TERMINATE")


def test_readouts_and_health_metrics_invariants() -> None:
    # Trace 1: GT=0 with prompt prior z0=+3.0 and step 0 dropping to -2.0 (legacy z0=0 gives drop=+2; z0=+3 gives drop=+5)
    # Trace 2: GT=2 with crisp unrecovered drop (+4 -> +4 -> -3 -> -3) vs temporary 1-step bounce at step 1
    recs = [
        {
            "id": "r1",
            "steps": [{"agent": "Orchestrator"}, {"agent": "WebSurfer"}, {"agent": "Orchestrator"}],
            "orig_step_map": [0, 2, 4],  # simulates stripped fillers
            "raw_num_steps": 5,
            "gt_orig": 0,
            "gt_local": 0,
            "recast_excluded": False,
        },
        {
            "id": "r2",
            "steps": [{"agent": "user"}, {"agent": "Orchestrator"}, {"agent": "WebSurfer"}, {"agent": "Orchestrator"}],
            "orig_step_map": [0, 1, 2, 3],
            "raw_num_steps": 4,
            "gt_orig": 2,
            "gt_local": 2,
            "recast_excluded": True,
        },
    ]
    z_by_id = {
        "r1": [-2.0, -2.5, -2.6],
        "r2": [4.0, -3.0, -3.5],  # scoreable steps only (3 steps; user step 0 excluded)
    }
    z0_by_id = {"r1": 3.0, "r2": 4.0}
    ro_r1 = compute_readout_scores_v2(z_by_id["r1"], z_prompt=z0_by_id["r1"])
    assert np.isclose(ro_r1["logit_drop"][0], 2.0)
    assert np.isclose(ro_r1["logit_drop_z0"][0], 5.0)

    ev_all = evaluate_predictions_v2(recs, z_by_id, z0_by_id=z0_by_id, exclude_recast_ids=False)
    assert ev_all["n"] == 2
    assert ev_all["readouts"]["logit_drop_z0"]["top1"] == 1.0
    assert ev_all["readouts"]["logit_drop_z0"]["health"]["pred_last_rate"] == 0.0

    ev_recast = evaluate_predictions_v2(recs, z_by_id, z0_by_id=z0_by_id, exclude_recast_ids=True)
    assert ev_recast["n"] == 1
