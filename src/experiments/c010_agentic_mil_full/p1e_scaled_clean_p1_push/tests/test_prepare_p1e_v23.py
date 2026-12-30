"""Fast CPU unit tests for redesigned v2.3 4K dataset builder (`prepare_p1e_v23.py`)."""

from __future__ import annotations

import collections
from typing import Any

from src.experiments.c010_agentic_mil_full.p1e_scaled_clean_p1_push.prepare_p1e_v23 import (
    build_clean_balanced_v23_subset,
    build_clean_disjoint_val_and_train_v23,
    compute_modality_and_hygiene_audit,
    compute_paired_batch_audit,
    prune_stage1_candidates_for_te_cap,
)


def _mk_row(
    rid: str,
    tid: str,
    source: str,
    y: int,
    *,
    n_steps: int = 10,
    is_timeout: bool = False,
    serp_bucket: str = "no_serp",
    prompt: str | None = None,
) -> dict[str, Any]:
    q = prompt or f"Unique question text for task identifier {tid} in {source}."
    steps = [
        {"index": i, "agent": "Orchestrator" if i == 0 else "WebSurfer", "content": f"Step {i} content for {rid}"}
        for i in range(n_steps)
    ]
    return {
        "id": rid,
        "task_id": tid,
        "source": source,
        "outcome_y": int(y),
        "is_timeout": bool(is_timeout),
        "serp_bucket": serp_bucket,
        "n_steps": n_steps,
        "steps": steps,
        "prompt": q,
        "question_raw": q,
    }


def test_differentiated_task_caps_and_source_cap_exact_balance() -> None:
    rows: list[dict[str, Any]] = []
    # Mixed task in frames: 8P / 8F -> must cap at 6P / 6F
    for k in range(8):
        rows.append(_mk_row(f"fr_mix_p{k}", "frames/t_mix", "frames", 1, n_steps=10 + k % 3))
        rows.append(_mk_row(f"fr_mix_f{k}", "frames/t_mix", "frames", 0, n_steps=10 + k % 3))
    # Non-mixed tasks in frames: 10 single-outcome pass tasks (5 traces each) & 10 fail tasks (5 traces each)
    # -> each non-mixed task must cap at <= 2 traces
    for t in range(10):
        for k in range(5):
            rows.append(_mk_row(f"fr_np_{t}_{k}", f"frames/np_{t}", "frames", 1, n_steps=12))
            rows.append(_mk_row(f"fr_nf_{t}_{k}", f"frames/nf_{t}", "frames", 0, n_steps=12))
    # BigCodeBench: 30 mixed tasks x (2P, 2F) = 120 traces -> must cap at <= 20 traces (10P / 10F)
    for t in range(30):
        for k in range(2):
            rows.append(_mk_row(f"bcb_p_{t}_{k}", f"bigcodebench/t_{t}", "bigcodebench", 1, n_steps=8))
            rows.append(_mk_row(f"bcb_f_{t}_{k}", f"bigcodebench/t_{t}", "bigcodebench", 0, n_steps=8))
    # Timeout traces must be excluded completely
    for k in range(6):
        rows.append(_mk_row(f"to_p_{k}", f"frames/to_{k}", "frames", 1, is_timeout=True))
        rows.append(_mk_row(f"to_f_{k}", f"frames/to_{k}", "frames", 0, is_timeout=True))

    chosen, audit, _diag = build_clean_balanced_v23_subset(
        rows,
        system="captain",
        mixed_cap_per_class_per_task=6,
        nonmixed_cap_per_task=2,
        target_total=64,
        source_max_traces={"bigcodebench": 20},
        seed=42,
    )
    assert len(chosen) == 64
    assert audit["n_pass"] == 32 and audit["n_fail"] == 32
    assert audit["source_only_auroc"] == 0.5
    assert audit["timeout_pass_fail"] == [0, 0]
    assert sum(audit["per_source_fail_pass"].get("bigcodebench", [0, 0])) <= 20

    # Verify per-task caps
    by_tk = collections.defaultdict(lambda: [0, 0])
    for r in chosen:
        by_tk[r["task_id"]][int(r["outcome_y"])] += 1
    assert max(by_tk["frames/t_mix"]) <= 6
    for tid, (nf, np_) in by_tk.items():
        if tid.startswith("frames/np_") or tid.startswith("frames/nf_"):
            assert nf + np_ <= 2, f"Non-mixed task {tid} exceeded cap=2: {(nf, np_)}"


def test_m1_stage15_preserves_exact_source_auroc_05() -> None:
    rows: list[dict[str, Any]] = []
    # 10 pairs in (frames, only_google) + 10 pairs mismatched SERP inside frames (only_google P vs only_ddg F)
    for t in range(10):
        rows.append(_mk_row(f"g_p_{t}", f"frames/g_{t}", "frames", 1, serp_bucket="only_google"))
        rows.append(_mk_row(f"g_f_{t}", f"frames/g_{t}", "frames", 0, serp_bucket="only_google"))
    for t in range(10):
        rows.append(_mk_row(f"x_p_{t}", f"frames/xp_{t}", "frames", 1, serp_bucket="only_google"))
        rows.append(_mk_row(f"x_f_{t}", f"frames/xf_{t}", "frames", 0, serp_bucket="only_ddg"))
    # 6 pairs in musique (no_serp)
    for t in range(6):
        rows.append(_mk_row(f"m_p_{t}", f"musique/m_{t}", "musique", 1, serp_bucket="no_serp"))
        rows.append(_mk_row(f"m_f_{t}", f"musique/m_{t}", "musique", 0, serp_bucket="no_serp"))

    chosen, audit, diag = build_clean_balanced_v23_subset(
        rows,
        system="m1",
        mixed_cap_per_class_per_task=6,
        nonmixed_cap_per_task=2,
        target_total=48,
        seed=7,
    )
    assert len(chosen) == 48
    assert audit["source_only_auroc"] == 0.5
    assert diag["s15_same_source_pairs_added"] > 0
    for src, (nf, np_) in audit["per_source_fail_pass"].items():
        assert nf == np_, f"Source {src} imbalanced: {(nf, np_)}"


def test_disjoint_val_and_train_plus_paired_batch_audit() -> None:
    tr_pool: list[dict[str, Any]] = []
    va_pool: list[dict[str, Any]] = []
    for src in ("frames", "musique", "databench"):
        for t in range(20):
            tid = f"{src}/t_{t}"
            for k in range(2):
                rec_p = _mk_row(f"{src}_p_{t}_{k}", tid, src, 1, n_steps=10 + (t % 4))
                rec_f = _mk_row(f"{src}_f_{t}_{k}", tid, src, 0, n_steps=10 + (t % 4))
                if t < 4:
                    va_pool.extend([rec_p, rec_f])
                else:
                    tr_pool.extend([rec_p, rec_f])
    # Also add bigcodebench to verify val cap & train cap
    for t in range(15):
        tid = f"bigcodebench/t_{t}"
        for k in range(2):
            rec_p = _mk_row(f"bcb_p_{t}_{k}", tid, "bigcodebench", 1, n_steps=8)
            rec_f = _mk_row(f"bcb_f_{t}_{k}", tid, "bigcodebench", 0, n_steps=8)
            if t < 4:
                va_pool.extend([rec_p, rec_f])
            else:
                tr_pool.extend([rec_p, rec_f])

    tr_sel, tr_aud, _diag, va_sel, va_aud = build_clean_disjoint_val_and_train_v23(
        tr_pool,
        va_pool,
        system="captain",
        mixed_cap_per_class_per_task=6,
        nonmixed_cap_per_task=2,
        train_target=160,
        val_cap=3,
        val_target=32,
        train_source_max_traces={"bigcodebench": 16},
        val_source_max_traces={"bigcodebench": 4},
        seed=123,
    )
    assert len(va_sel) == 32 and len(tr_sel) == 160
    assert va_aud["source_only_auroc"] == 0.5
    assert tr_aud["source_only_auroc"] == 0.5
    assert sum(va_aud["per_source_fail_pass"].get("bigcodebench", [0, 0])) <= 4
    assert sum(tr_aud["per_source_fail_pass"].get("bigcodebench", [0, 0])) <= 16
    assert not ({r["task_id"] for r in tr_sel} & {r["task_id"] for r in va_sel})

    pba = compute_paired_batch_audit(tr_sel, batch_size=16, seed=101)
    assert pba["n_batches"] == 10
    assert pba["same_source_pair_frac"] == 1.0
    assert pba["same_task_pair_frac"] >= 0.8
    assert pba["n_intra_batch_dups"] == 0

    mod, hyg = compute_modality_and_hygiene_audit(tr_sel, system="captain")
    assert mod["n_traces"] == 160
    assert hyg["n_trailing_terminate_last"] == 0
    assert hyg["n_host_path_hits"] == 0
    assert hyg["n_raw_b64_hits"] == 0
    assert hyg["min_scoreable_steps"] >= 2


def test_prune_stage1_candidates_drops_unpairable_excess_passes() -> None:
    existing = [_mk_row(f"ex_p{i}", f"databench/ex_{i}", "databench", 1) for i in range(10)] + [
        _mk_row(f"ex_f{i}", f"databench/ex_{i}", "databench", 0) for i in range(10)
    ]
    # 500 excess non-mixed passes vs 5 new fails -> pruning keeps all 5 fails and caps excess passes to minority+buffer
    cands = [_mk_row(f"new_f{i}", f"databench/nf_{i}", "databench", 0) for i in range(5)] + [
        _mk_row(f"new_p{t}_{k}", f"databench/np_{t}", "databench", 1) for t in range(100) for k in range(5)
    ]
    pruned = prune_stage1_candidates_for_te_cap(
        cands, existing, mixed_cap=6, nonmixed_cap=2, source_buffer=10, seed=42
    )
    n_f = sum(1 for r in pruned if int(r["outcome_y"]) == 0)
    n_p = sum(1 for r in pruned if int(r["outcome_y"]) == 1)
    assert n_f == 5
    assert n_p <= 15  # max_p_src = 15, +10 buffer - 10 existing = 15

