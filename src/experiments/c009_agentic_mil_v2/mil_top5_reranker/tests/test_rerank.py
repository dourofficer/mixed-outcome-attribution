"""Unit tests for Exp 9 (mil_top5_reranker): readouts, ensembling, pre-strip mapping, prompts, parsing, buckets."""

from __future__ import annotations

import numpy as np

from src.experiments.c009_agentic_mil_v2.mil_top5_reranker.ceiling_buckets import (
    BUCKET_ORDER,
    classify_failure_bucket,
    summarize_by_bucket,
)
from src.experiments.c009_agentic_mil_v2.mil_top5_reranker.prestrip_wwhc import (
    map_stripped_scores_to_original,
    strip_next_speaker_for_encoding,
)
from src.experiments.c009_agentic_mil_v2.mil_top5_reranker.rerank import (
    build_rerank_messages,
    compute_readout_vector,
    eval_predictions_list,
    parse_final_step,
    rank_mil_candidates,
)


def _make_sample_row() -> dict:
    return {
        "id": "ww_hc_demo",
        "prompt": "Find the 2023 roster of Hokkaido Nippon-Ham Fighters.",
        "steps": [
            {"index": 0, "agent": "user", "canonical_agent": "user", "content": "Find the 2023 roster."},
            {"index": 1, "agent": "Orchestrator (thought)", "canonical_agent": "Orchestrator", "content": "Plan: search roster."},
            {"index": 2, "agent": "Orchestrator (-> WebSurfer)", "canonical_agent": "Orchestrator", "content": "Search 2023 roster."},
            {"index": 3, "agent": "Orchestrator (thought)", "canonical_agent": "Orchestrator", "content": "Next speaker WebSurfer"},
            {"index": 4, "agent": "WebSurfer", "canonical_agent": "WebSurfer", "content": "Searched 2025 current roster instead of 2023."},
            {"index": 5, "agent": "Orchestrator (thought)", "canonical_agent": "Orchestrator", "content": "Next speaker Assistant"},
            {"index": 6, "agent": "Assistant", "canonical_agent": "Coder", "content": "Counted 2025 players."},
            {"index": 7, "agent": "Orchestrator (thought)", "canonical_agent": "Orchestrator", "content": "Final answer: 60 players."},
        ],
        "scoreable_mask": [False, True, True, True, True, True, True, True],
        "target_steps": [4],
        "outcome_y": 0,
    }


def test_readouts_and_next_speaker_exclusion() -> None:
    row = _make_sample_row()
    # Step 3 & 5 are "Next speaker ..." with artificial high logits (sawtooth); step 4 has real drop
    logits = [0.0, 2.0, 2.0, 3.0, -2.0, 3.0, -0.5, -1.5]
    idx_raw, sc_sr = compute_readout_vector(logits, row["scoreable_mask"], row["steps"], "same_role_drop")
    assert 3 in idx_raw and 5 in idx_raw
    # Step 4 is first WebSurfer turn -> compares against prev step 3 (3.0 - (-2.0) = 5.0 > step 7's 4.5)
    assert idx_raw[int(np.argmax(sc_sr))] == 4

    idx_no_ns, sc_ld = compute_readout_vector(
        logits, row["scoreable_mask"], row["steps"], "logit_drop", exclude_next_speaker=True
    )
    assert 3 not in idx_no_ns and 5 not in idx_no_ns
    assert idx_no_ns == [1, 2, 4, 6, 7]
    # Exact drop at original index 4: z[2] - z[4] = 2.0 - (-1.0) = 3.0
    assert idx_no_ns[int(np.argmax(sc_ld))] == 4


def test_ensemble_scale_invariance() -> None:
    row = _make_sample_row()
    s1 = {"step_logits": [0.0, 2.0, 2.0, 2.0, -1.0, 2.0, 0.0, 0.0], "scoreable_mask": row["scoreable_mask"]}
    s2 = {"step_logits": [0.0, 20.0, 20.0, 20.0, -10.0, 20.0, 0.0, 0.0], "scoreable_mask": row["scoreable_mask"]}
    order_single, _ = rank_mil_candidates(row, [(s1, 1.0, "logit_drop")], exclude_next_speaker=True)
    order_ens, _ = rank_mil_candidates(
        row, [(s1, 1.0, "logit_drop"), (s2, 1.0, "logit_drop")], exclude_next_speaker=True
    )
    assert order_single == order_ens
    assert order_ens[0] == 4


def test_prestrip_preserves_exact_original_indices() -> None:
    row = _make_sample_row()
    stripped_rows, orig_maps = strip_next_speaker_for_encoding([row])
    assert len(stripped_rows) == 1
    assert stripped_rows[0]["n_steps"] == 6  # removed original indices 3 and 5
    assert orig_maps[0] == [0, 1, 2, 4, 6, 7]
    assert stripped_rows[0]["target_steps"] == [3]  # original step 4 -> stripped index 3

    fake_scored = {
        "bag_logit": -1.2,
        "step_logits": [0.0, 1.5, 1.4, -2.1, -1.8, -1.9],
        "scoreable_mask": stripped_rows[0]["scoreable_mask"],
    }
    mapped = map_stripped_scores_to_original(row, fake_scored, orig_maps[0])
    assert len(mapped["step_logits"]) == len(row["steps"])
    assert mapped["scoreable_mask"][3] is False
    assert mapped["scoreable_mask"][5] is False
    assert mapped["scoreable_mask"][4] is True
    assert mapped["step_logits"][4] == -2.1
    assert mapped["target_steps"] == [4]


def test_prompt_construction_zero_leakage_and_candidates() -> None:
    row = _make_sample_row()
    cands = [6, 4, 2]  # ranked order; prompt should list chronologically [2, 4, 6] when show_mil_order=False
    msgs = build_rerank_messages(
        row,
        mode="mil_top5_rerank",
        scoreable_indices=[1, 2, 4, 6, 7],
        candidate_indices_ranked=cands,
        strip_next_speaker=True,
        show_mil_order=False,
    )
    assert len(msgs) == 2
    user_txt = msgs[1]["content"]
    assert "Next speaker WebSurfer" not in user_txt
    assert "[Step 4] [CANDIDATE]" in user_txt
    assert "[2, 4, 6]" in user_txt
    assert "target_steps" not in user_txt


def test_strict_parser_and_fallbacks() -> None:
    # Exact match inside candidates
    st, status, raw_i = parse_final_step(
        "Step 4 searched the wrong year.\nFINAL_STEP: 4",
        allowed_indices=[2, 4, 6, 7, 1],
        fallback_step=6,
        strict_candidates=True,
    )
    assert (st, status, raw_i) == (4, "exact_in_candidates", 4)

    # Markdown bold + Step prefix
    st, status, raw_i = parse_final_step(
        "**FINAL_STEP:** Step 2",
        allowed_indices=[2, 4, 6],
        fallback_step=6,
        strict_candidates=True,
    )
    assert (st, status, raw_i) == (2, "exact_in_candidates", 2)

    # Out-of-candidate strict fallback -> MIL Top-1
    st, status, raw_i = parse_final_step(
        "FINAL_STEP: 7",
        allowed_indices=[2, 4, 6],
        fallback_step=6,
        strict_candidates=True,
    )
    assert (st, status, raw_i) == (6, "out_of_candidates_fallback", 7)

    # Full critic snaps to nearest scoreable step
    st, status, raw_i = parse_final_step(
        "FINAL_STEP: 3",
        allowed_indices=[1, 2, 4, 6],
        fallback_step=1,
        strict_candidates=False,
    )
    assert st in (2, 4) and status == "snapped_nearest_scoreable" and raw_i == 3


def test_eval_and_ceiling_buckets() -> None:
    preds = [
        {
            "id": "a",
            "target_steps": [4],
            "pred_step": 4,
            "parse_status": "exact_in_candidates",
            "candidates_ranked": [6, 4, 2, 1, 7],
            "mil_order": [6, 4, 2, 1, 7],
            "reranked_order": [4, 6, 2, 1, 7],
        },
        {
            "id": "b",
            "target_steps": [2],
            "pred_step": 6,
            "parse_status": "exact_in_candidates",
            "candidates_ranked": [2, 6, 4, 1, 7],
            "mil_order": [2, 6, 4, 1, 7],
            "reranked_order": [6, 2, 4, 1, 7],
        },
    ]
    m = eval_predictions_list(preds, target_key="target_steps")
    assert m["n"] == 2
    assert m["top1"] == 0.5
    assert m["mil_top1"] == 0.5
    assert m["shortlist_recall"] == 1.0
    assert m["cond_acc_in_shortlist"] == 0.5
    assert m["override_wins"] == 1 and m["override_losses"] == 1

    assert classify_failure_bucket("Encountered a CAPTCHA and was unable to solve it.") == "visual_ocr_external"
    assert classify_failure_bucket("FileSurfer failed to access the article due to a 404 File Not Found error") == "explicit_tool_fail"
    assert classify_failure_bucket("The code is wrong.") == "visible_reasoning_code"
    assert classify_failure_bucket("The key word should include Monterey Bay Aquarium website.") == "hindsight_early_search"

    buckets = {"a": {"bucket": "visible_reasoning_code"}, "b": {"bucket": "visual_ocr_external"}}
    bs = summarize_by_bucket(
        [
            {"id": "a", "hit_top1": 1, "hit_top5": 1, "hit_within1": 1},
            {"id": "b", "hit_top1": 0, "hit_top5": 1, "hit_within1": 0},
        ],
        buckets,
    )
    assert set(bs.keys()).issubset(set(BUCKET_ORDER))
    assert bs["visible_reasoning_code"]["top1"] == 1.0
    assert bs["visual_ocr_external"]["top1"] == 0.0
