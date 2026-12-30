"""Audit A: Standardization, step-boundary, indexing, OCR, truncation, and train-vs-eval integrity audit
across all 359 official C010 benchmark traces (WW-HC, WW-AG, TE-M1, TE-Cap).
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

REPO = Path("/export/home3/thanhdo/workspace/mixed-outcome-attribution")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.agentic_v2 import (  # noqa: E402
    format_and_encode_agentic_v2,
    is_scoreable_agent,
    split_action_and_tool_output,
)
from src.utils.magentic_align import canonical_m1_role, is_wwhc_filler  # noqa: E402
from src.utils.standardize_v2 import (  # noqa: E402
    WW_OCR_PREFIX,
    _render_te_output_raw,
    _sort_key_numeric,
    load_ocr_cache,
)

AUDIT_DIR = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/benchmark_failure_audit"
PREP_V23 = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepared_4k_v23"
EVAL_V2 = REPO / "assets/experiments/c010_agentic_mil_full/eval_suite_v2/eval_data"
DATA_ROOT = REPO / "data/attribution"
MODEL_9B = "/export/home3/thanhdo/hub/Qwen/Qwen3.5-9B"

OBS_AGENTS = ["WebSurfer", "ComputerTerminal", "Computer_terminal", "FileSurfer", "user", "human"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def pct_stats(vals: list[int | float]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min": round(float(np.min(arr)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def load_raw_benchmarks() -> dict[str, dict[str, dict[str, Any]]]:
    raw_by_split: dict[str, dict[str, dict[str, Any]]] = {
        "ww_hc": {},
        "ww_ag": {},
        "te_m1": {},
        "te_cap": {},
    }

    # WW-HC
    d_hc = DATA_ROOT / "who_and_when/Who&When/Hand-Crafted"
    for fp in sorted(d_hc.glob("*.json"), key=_sort_key_numeric):
        doc = json.loads(fp.read_text(encoding="utf-8"))
        raw_by_split["ww_hc"][f"ww_hc_{fp.stem}"] = {"path": str(fp), "raw": doc}

    # WW-AG
    d_ag = DATA_ROOT / "who_and_when/Who&When/Algorithm-Generated"
    for fp in sorted(d_ag.glob("*.json"), key=_sort_key_numeric):
        doc = json.loads(fp.read_text(encoding="utf-8"))
        raw_by_split["ww_ag"][f"ww_ag_{fp.stem}"] = {"path": str(fp), "raw": doc}

    # TE-M1
    for grp in ("magentic-runs-gaia", "magentic-runs-assistant-bench"):
        gdir = DATA_ROOT / "traceelephant/extracted/data" / grp
        for rdir in sorted(p for p in gdir.iterdir() if p.is_dir()):
            meta = json.loads((rdir / "trace_metadata.json").read_text(encoding="utf-8"))
            steps = json.loads((rdir / "step_records.json").read_text(encoding="utf-8"))
            tid = f"{grp}__{rdir.name}"
            raw_by_split["te_m1"][tid] = {"path": str(rdir), "meta": meta, "steps": steps}

    # TE-Cap
    for grp in ("captain-runs-gaia", "captain-runs-assistantbench"):
        gdir = DATA_ROOT / "traceelephant/extracted/data" / grp
        for rdir in sorted(p for p in gdir.iterdir() if p.is_dir()):
            meta = json.loads((rdir / "trace_metadata.json").read_text(encoding="utf-8"))
            steps = json.loads((rdir / "step_records.json").read_text(encoding="utf-8"))
            tid = f"{grp}__{rdir.name}"
            raw_by_split["te_cap"][tid] = {"path": str(rdir), "meta": meta, "steps": steps}

    return raw_by_split


def analyze_tokenization_and_truncation(
    rows: list[dict[str, Any]],
    tok,
    *,
    max_seq_len: int = 48000,
    obs_max_tokens: int = 3072,
    reason_max_tokens: int = 3072,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    per_trace: dict[str, dict[str, Any]] = {}
    n_prompt_trunc = 0
    n_any_step_trunc = 0
    n_gt_trunc = 0
    n_gt_m1_trunc = 0
    n_gt_p1_trunc = 0
    n_seq_shrink = 0
    n_empty_steps = 0
    trace_tok_lens: list[int] = []
    raw_step_tok_lens: list[int] = []
    gt_tok_lens: list[int] = []
    split_kinds: collections.Counter[str] = collections.Counter()
    clipped_gt_examples: list[dict[str, Any]] = []
    clipped_neighbor_examples: list[dict[str, Any]] = []

    prompt_cap = min(1024, max(64, max_seq_len // 8))

    for r in rows:
        rid = str(r["id"])
        steps = r["steps"]
        omap = list(r["orig_step_map"])
        gt_orig = int(r["gt_orig"])
        gt_local = r.get("gt_local")
        if gt_local is None:
            gt_local = omap.index(gt_orig) if gt_orig in omap else -1

        prompt_str = str(r.get("prompt") or "").strip()
        if steps and not is_scoreable_agent(str(steps[0].get("agent") or "")) and not prompt_str:
            prompt_str = str(steps[0].get("content") or "").strip()
        prompt_text = f"Task:\n{prompt_str}\n\nTrajectory:"
        p_ids = tok.encode(prompt_text, add_special_tokens=False)
        p_trunc = len(p_ids) > prompt_cap
        if p_trunc:
            n_prompt_trunc += 1

        step_raw_toks: list[int] = []
        step_clipped_indices: list[int] = []
        for idx, st in enumerate(steps):
            ag = str(st.get("agent") or "")
            txt = str(st.get("content") or "").strip()
            if not txt:
                n_empty_steps += 1
            sp = split_action_and_tool_output(ag, txt)
            split_kinds[sp.tool_output_kind] += 1
            n_tok = len(tok.encode(txt, add_special_tokens=False)) if txt else 0
            step_raw_toks.append(n_tok)
            raw_step_tok_lens.append(n_tok)
            cap = obs_max_tokens if ag.lower() in {a.lower() for a in OBS_AGENTS} else reason_max_tokens
            if n_tok > cap:
                step_clipped_indices.append(idx)

        enc = format_and_encode_agentic_v2(
            str(r.get("prompt") or ""),
            steps,
            tok,
            max_seq_len=max_seq_len,
            obs_max_tokens=obs_max_tokens,
            reason_max_tokens=reason_max_tokens,
            head_ratio=0.6,
            obs_agents=OBS_AGENTS,
            dynamic_shrink_to_fit=True,
            drop_leading_user_step=True,
            drop_final_answer_turn=False,
            use_canonical_agents=False,
            strip_terminate=False,
            append_eos=False,
        )
        trace_tok_lens.append(len(enc.input_ids))

        # Detect sequence-level shrink (total capped > avail)
        capped_sum = sum(min(t, obs_max_tokens) for t in step_raw_toks)
        seq_shrink = (len(p_ids) + capped_sum + len(steps) * 14) > max_seq_len
        if seq_shrink:
            n_seq_shrink += 1

        any_step_tr = len(step_clipped_indices) > 0
        if any_step_tr:
            n_any_step_trunc += 1
        gt_tr = gt_local in step_clipped_indices
        gt_m1_tr = (gt_local - 1) in step_clipped_indices
        gt_p1_tr = (gt_local + 1) in step_clipped_indices
        if gt_tr:
            n_gt_trunc += 1
            clipped_gt_examples.append(
                {
                    "id": rid,
                    "gt_orig": gt_orig,
                    "gt_local": gt_local,
                    "agent": steps[gt_local]["agent"],
                    "raw_toks": step_raw_toks[gt_local],
                    "cap": obs_max_tokens,
                    "split_kind": split_action_and_tool_output(steps[gt_local]["agent"], steps[gt_local]["content"]).tool_output_kind,
                }
            )
        if gt_m1_tr:
            n_gt_m1_trunc += 1
        if gt_p1_tr:
            n_gt_p1_trunc += 1
        if (gt_m1_tr or gt_p1_tr) and not gt_tr:
            clipped_neighbor_examples.append(
                {
                    "id": rid,
                    "gt_orig": gt_orig,
                    "gt_local": gt_local,
                    "gt_m1_toks": step_raw_toks[gt_local - 1] if gt_local - 1 >= 0 else None,
                    "gt_p1_toks": step_raw_toks[gt_local + 1] if gt_local + 1 < len(steps) else None,
                }
            )
        if 0 <= gt_local < len(step_raw_toks):
            gt_tok_lens.append(step_raw_toks[gt_local])

        sc_idx = [i for i, st in enumerate(steps) if is_scoreable_agent(str(st.get("agent") or ""))]
        gt_in_sc = gt_local in sc_idx
        gt_in_enc = gt_local in enc.orig_step_indices
        gt_enc_sc = False
        if gt_in_enc:
            pos = enc.orig_step_indices.index(gt_local)
            gt_enc_sc = bool(enc.scoreable_mask[pos])

        per_trace[rid] = {
            "n_steps": len(steps),
            "n_scoreable": len(sc_idx),
            "gt_orig": gt_orig,
            "gt_local": gt_local,
            "gt_in_sc": gt_in_sc,
            "gt_in_enc": gt_in_enc,
            "gt_enc_scoreable": gt_enc_sc,
            "prompt_toks": len(p_ids),
            "prompt_trunc": p_trunc,
            "encoded_toks": len(enc.input_ids),
            "encoded_truncated_flag": bool(enc.truncated),
            "seq_shrink": seq_shrink,
            "n_steps_clipped_3072": len(step_clipped_indices),
            "clipped_step_indices": step_clipped_indices,
            "gt_raw_toks": step_raw_toks[gt_local] if 0 <= gt_local < len(step_raw_toks) else None,
            "gt_clipped_3072": gt_tr,
            "gt_m1_clipped_3072": gt_m1_tr,
            "gt_p1_clipped_3072": gt_p1_tr,
        }

    summary = {
        "n_traces": len(rows),
        "n_prompt_trunc_1024": n_prompt_trunc,
        "n_any_step_clipped_3072": n_any_step_trunc,
        "n_gt_clipped_3072": n_gt_trunc,
        "n_gt_m1_clipped_3072": n_gt_m1_trunc,
        "n_gt_p1_clipped_3072": n_gt_p1_trunc,
        "n_seq_shrink_48000": n_seq_shrink,
        "n_empty_steps": n_empty_steps,
        "trace_tok_stats": pct_stats(trace_tok_lens),
        "step_raw_tok_stats": pct_stats(raw_step_tok_lens),
        "gt_raw_tok_stats": pct_stats(gt_tok_lens),
        "split_action_tool_kinds": dict(split_kinds.most_common()),
        "clipped_gt_examples": clipped_gt_examples,
        "clipped_neighbor_examples": clipped_neighbor_examples[:20],
    }
    return summary, per_trace


def audit_ww_hc(raw_map: dict[str, Any], v2_rows: list[dict[str, Any]], v22_rows: list[dict[str, Any]]) -> dict[str, Any]:
    v2_by_id = {r["id"]: r for r in v2_rows}
    issues: list[dict[str, Any]] = []
    gt_non_scoreable: list[dict[str, Any]] = []
    gt_role_mismatches: list[dict[str, Any]] = []
    mid_trace_user_steps: list[dict[str, Any]] = []
    filler_near_gt: list[dict[str, Any]] = []
    v2_vs_v22_diffs = 0
    gt_relpos: list[float] = []
    gt_agent_counts: collections.Counter[str] = collections.Counter()
    step_agent_counts: collections.Counter[str] = collections.Counter()
    dom_stripped_on_gt = 0
    terminate_stripped_traces = 0

    for r in v22_rows:
        rid = r["id"]
        raw_doc = raw_map[rid]["raw"]
        raw_hist = raw_doc["history"]
        gt_orig = int(r["gt_orig"])
        gt_local = r.get("gt_local")
        omap = r["orig_step_map"]
        steps = r["steps"]
        gt_agent_raw = str(r.get("gt_agent") or "").strip()

        if rid in v2_by_id:
            if len(v2_by_id[rid]["steps"]) != len(steps):
                v2_vs_v22_diffs += 1
            elif any(a["content"] != b["content"] or a["agent"] != b["agent"] for a, b in zip(v2_by_id[rid]["steps"], steps)):
                v2_vs_v22_diffs += 1

        # Check raw filler steps
        removed_origs = [i for i in range(len(raw_hist)) if i not in set(omap)]
        if any(abs(i - gt_orig) <= 1 for i in removed_origs):
            filler_near_gt.append({"id": rid, "gt_orig": gt_orig, "removed_near": [i for i in removed_origs if abs(i - gt_orig) <= 1]})

        if gt_orig not in omap or gt_local is None or gt_local < 0:
            issues.append({"id": rid, "type": "gt_missing_after_std", "gt_orig": gt_orig, "gt_agent": gt_agent_raw})
            continue

        st_gt = steps[gt_local]
        sc_idx = [i for i, st in enumerate(steps) if is_scoreable_agent(st["agent"])]
        if gt_local not in sc_idx:
            gt_non_scoreable.append(
                {
                    "id": rid,
                    "gt_orig": gt_orig,
                    "gt_local": gt_local,
                    "step_agent": st_gt["agent"],
                    "raw_agent": st_gt.get("raw_agent"),
                    "gt_agent_meta": gt_agent_raw,
                    "gt_reason": r.get("gt_reason", ""),
                    "step_snippet": st_gt["content"][:300],
                }
            )
        else:
            sc_pos = sc_idx.index(gt_local)
            gt_relpos.append(sc_pos / max(1, len(sc_idx) - 1))

        canon_gt_meta = canonical_m1_role(gt_agent_raw)
        if canon_gt_meta.lower() != str(st_gt["agent"]).lower():
            gt_role_mismatches.append(
                {
                    "id": rid,
                    "gt_orig": gt_orig,
                    "gt_local": gt_local,
                    "meta_gt_agent": gt_agent_raw,
                    "meta_canon": canon_gt_meta,
                    "step_agent": st_gt["agent"],
                    "raw_step_agent": st_gt.get("raw_agent"),
                    "gt_reason": r.get("gt_reason", "")[:240],
                }
            )

        for i, st in enumerate(steps):
            step_agent_counts[st["agent"]] += 1
            if i > 0 and not is_scoreable_agent(st["agent"]):
                mid_trace_user_steps.append(
                    {"id": rid, "local_idx": i, "orig_idx": omap[i], "agent": st["agent"], "is_gt": i == gt_local, "snippet": st["content"][:160]}
                )

        gt_agent_counts[st_gt["agent"]] += 1
        raw_gt_txt = str(raw_hist[gt_orig].get("content") or "")
        if "The following text is visible in the viewport:" in raw_gt_txt and "The following text is visible in the viewport:" not in st_gt["content"]:
            dom_stripped_on_gt += 1
        if len(v2_by_id[rid]["steps"]) > len(steps):
            terminate_stripped_traces += 1

    return {
        "n_raw": len(raw_map),
        "n_v22": len(v22_rows),
        "v2_vs_v22_changed_traces": v2_vs_v22_diffs,
        "trailing_terminate_step_stripped_traces": terminate_stripped_traces,
        "gt_missing_issues": issues,
        "gt_non_scoreable_user_steps": gt_non_scoreable,
        "mid_trace_user_steps_count": len(mid_trace_user_steps),
        "mid_trace_user_steps": mid_trace_user_steps,
        "gt_role_mismatches_count": len(gt_role_mismatches),
        "gt_role_mismatches": gt_role_mismatches,
        "filler_removed_within_1_of_gt_count": len(filler_near_gt),
        "dom_viewport_stripped_on_gt_count": dom_stripped_on_gt,
        "gt_agent_dist": dict(gt_agent_counts.most_common()),
        "all_step_agent_dist": dict(step_agent_counts.most_common()),
        "gt_relpos_stats": pct_stats(gt_relpos),
        "gt_last_step_count": sum(1 for r in v22_rows if r.get("gt_local") == len(r["steps"]) - 1),
        "gt_last2_step_count": sum(1 for r in v22_rows if r.get("gt_local") is not None and r["gt_local"] >= len(r["steps"]) - 2),
    }


def audit_ww_ag(
    raw_map: dict[str, Any],
    v2_rows: list[dict[str, Any]],
    merged_rows: list[dict[str, Any]],
    merged_rt_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    v2_by_id = {r["id"]: r for r in v2_rows}
    rt_by_id = {r["id"]: r for r in merged_rt_rows}
    gt_lost_ct_or_term: list[dict[str, Any]] = []
    gt_non_scoreable: list[dict[str, Any]] = []
    gt_role_mismatches: list[dict[str, Any]] = []
    recast_details: list[dict[str, Any]] = []
    ct_raw_count = 0
    ct_merged_count = 0
    term_stripped_count = 0
    gt_on_raw_ct = 0
    gt_on_raw_term = 0
    gt_relpos: list[float] = []
    gt_on_step0 = 0
    gt_on_last = 0
    gt_on_last2 = 0
    raw_gt_agent_is_ct: list[str] = []

    for r in merged_rows:
        rid = r["id"]
        raw_doc = raw_map[rid]["raw"]
        raw_hist = raw_doc["history"]
        gt_orig = int(r["gt_orig"])
        gt_local = r.get("gt_local")
        omap = r["orig_step_map"]
        steps = r["steps"]
        gt_agent_meta = str(r.get("gt_agent") or "").strip()

        raw_gt_entry = raw_hist[gt_orig] if 0 <= gt_orig < len(raw_hist) else {}
        raw_gt_name = str(raw_gt_entry.get("name") or raw_gt_entry.get("role") or "")
        raw_gt_c = str(raw_gt_entry.get("content") or "")

        if "computer_terminal" in raw_gt_name.lower() or "computer_terminal" in gt_agent_meta.lower():
            gt_on_raw_ct += 1
            raw_gt_agent_is_ct.append(rid)
        if re.match(r"^[\s*_`'\"]*TERMINATE[\s*_`'\".!]*$", raw_gt_c.strip(), re.IGNORECASE):
            gt_on_raw_term += 1

        ct_raw_count += sum(1 for h in raw_hist if str(h.get("name") or "").lower() == "computer_terminal")
        ct_merged_count += sum(1 for st in steps if "[Computer_terminal]:" in str(st.get("content") or ""))
        if len(rt_by_id[rid]["steps"]) != len(steps):
            term_stripped_count += 1

        if r.get("recast_excluded"):
            recast_details.append(
                {
                    "id": rid,
                    "raw_len": len(raw_hist),
                    "merged_len": len(steps),
                    "gt_orig": gt_orig,
                    "gt_local": gt_local,
                    "gt_agent": gt_agent_meta,
                    "raw_gt_name": raw_gt_name,
                    "gt_reason": r.get("gt_reason", ""),
                    "raw_gt_snippet": raw_gt_c[:300],
                    "all_raw_agents": [str(h.get("name") or h.get("role")) for h in raw_hist],
                }
            )

        if gt_orig not in omap or gt_local is None or gt_local < 0:
            gt_lost_ct_or_term.append(
                {
                    "id": rid,
                    "recast_excluded": bool(r.get("recast_excluded")),
                    "gt_orig": gt_orig,
                    "raw_gt_name": raw_gt_name,
                    "gt_agent_meta": gt_agent_meta,
                    "raw_gt_snippet": raw_gt_c[:250],
                    "gt_reason": r.get("gt_reason", ""),
                }
            )
            continue

        sc_idx = [i for i, st in enumerate(steps) if is_scoreable_agent(st["agent"])]
        if gt_local not in sc_idx:
            gt_non_scoreable.append({"id": rid, "gt_orig": gt_orig, "gt_local": gt_local, "agent": steps[gt_local]["agent"]})
        else:
            sc_pos = sc_idx.index(gt_local)
            gt_relpos.append(sc_pos / max(1, len(sc_idx) - 1))
            if sc_pos == 0:
                gt_on_step0 += 1
            if sc_pos == len(sc_idx) - 1:
                gt_on_last += 1
            if sc_pos >= len(sc_idx) - 2:
                gt_on_last2 += 1

        if gt_agent_meta.lower() != str(steps[gt_local]["agent"]).lower():
            gt_role_mismatches.append(
                {
                    "id": rid,
                    "gt_orig": gt_orig,
                    "gt_local": gt_local,
                    "meta_gt_agent": gt_agent_meta,
                    "step_agent": steps[gt_local]["agent"],
                    "raw_gt_name": raw_gt_name,
                    "gt_reason": r.get("gt_reason", "")[:220],
                }
            )

    return {
        "n_raw": len(raw_map),
        "n_merged": len(merged_rows),
        "ct_raw_steps_total": ct_raw_count,
        "steps_containing_merged_ct_block": ct_merged_count,
        "traces_with_trailing_terminate_stripped": term_stripped_count,
        "gt_on_raw_computer_terminal_count": gt_on_raw_ct,
        "gt_on_raw_computer_terminal_ids": raw_gt_agent_is_ct,
        "gt_on_raw_standalone_terminate_count": gt_on_raw_term,
        "gt_lost_after_merge_or_strip": gt_lost_ct_or_term,
        "gt_non_scoreable": gt_non_scoreable,
        "gt_role_mismatches_count": len(gt_role_mismatches),
        "gt_role_mismatches": gt_role_mismatches[:25],
        "recast_excluded_details": recast_details,
        "gt_relpos_stats": pct_stats(gt_relpos),
        "gt_on_step0_count": gt_on_step0,
        "gt_on_last_count": gt_on_last,
        "gt_on_last2_count": gt_on_last2,
        "merged_n_steps_stats": pct_stats([len(r["steps"]) for r in merged_rows]),
        "raw_n_steps_stats": pct_stats([len(r["steps"]) for r in v2_rows]),
    }


def audit_te_m1(
    raw_map: dict[str, Any],
    v2_rows: list[dict[str, Any]],
    v22_rows: list[dict[str, Any]],
    raw_role_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    rr_by_id = {r["id"]: r for r in raw_role_rows}
    gt_role_mismatches_v22: list[dict[str, Any]] = []
    gt_role_mismatches_rr: list[dict[str, Any]] = []
    step1_retagged_traces: list[dict[str, Any]] = []
    step1_retagged_is_gt: list[dict[str, Any]] = []
    unwrapped_gt_ledgers: list[dict[str, Any]] = []
    dropped_ledger_reason_hits: list[dict[str, Any]] = []
    ocr_stats = collections.Counter()
    gt_ocr_issues: list[dict[str, Any]] = []
    unattached_env_obs_on_gt: list[dict[str, Any]] = []
    gt_agent_dist: collections.Counter[str] = collections.Counter()
    all_agent_dist: collections.Counter[str] = collections.Counter()
    gt_relpos: list[float] = []

    ledger_ref_re = re.compile(
        r"\b(satisf|next_speaker|next speaker|progress|loop|ledger|wrong agent|select|delegat|assign|conclud|premature|terminat|stuck)\b",
        re.IGNORECASE,
    )

    for r in v22_rows:
        rid = r["id"]
        raw_entry = raw_map[rid]
        raw_steps = raw_entry["steps"]
        meta = raw_entry["meta"]
        steps = r["steps"]
        gt_orig = int(r["gt_orig"])
        gt_local = int(r["gt_local"])
        gt_agent_meta = str(r.get("gt_agent") or "").strip()
        gt_reason = str(r.get("gt_reason") or "").strip()

        for st in steps:
            all_agent_dist[st["agent"]] += 1
        gt_agent_dist[steps[gt_local]["agent"]] += 1
        gt_relpos.append(gt_local / max(1, len(steps) - 1))

        # Compare raw_role vs v22 step[1] fix
        rr = rr_by_id[rid]
        if len(steps) > 1 and steps[1]["agent"] != rr["steps"][1]["agent"]:
            info = {
                "id": rid,
                "old_agent": rr["steps"][1]["agent"],
                "new_agent": steps[1]["agent"],
                "gt_local": gt_local,
                "gt_agent_meta": gt_agent_meta,
                "snippet": steps[1]["content"][:200],
            }
            step1_retagged_traces.append(info)
            if gt_local == 1:
                step1_retagged_is_gt.append(info)

        canon_meta = canonical_m1_role(gt_agent_meta)
        if canon_meta.lower() != str(steps[gt_local]["agent"]).lower():
            gt_role_mismatches_v22.append(
                {
                    "id": rid,
                    "gt_orig": gt_orig,
                    "gt_step_id": r.get("gt_step_id"),
                    "meta_gt_agent": gt_agent_meta,
                    "meta_canon": canon_meta,
                    "v22_agent": steps[gt_local]["agent"],
                    "raw_step_agent": raw_steps[gt_orig].get("agent_name"),
                    "gt_reason": gt_reason[:240],
                }
            )
        if canon_meta.lower() != str(rr["steps"][gt_local]["agent"]).lower():
            gt_role_mismatches_rr.append(
                {
                    "id": rid,
                    "gt_orig": gt_orig,
                    "meta_gt_agent": gt_agent_meta,
                    "rr_agent": rr["steps"][gt_local]["agent"],
                }
            )

        # Check raw JSON ledger unwrapping on gt_orig!
        raw_gt_body = _render_te_output_raw(raw_steps[gt_orig])
        if raw_gt_body.strip().startswith("{") and "instruction_or_question" in raw_gt_body[:200]:
            try:
                obj = json.loads(raw_gt_body.strip())
            except Exception:
                obj = None
            if isinstance(obj, dict):
                dropped_keys = [k for k in obj.keys() if k != "instruction_or_question"]
                iq = obj.get("instruction_or_question") or {}
                iq_reason = str(iq.get("reason") or "") if isinstance(iq, dict) else ""
                iq_ans = str(iq.get("answer") or "") if isinstance(iq, dict) else ""
                is_sat = obj.get("is_request_satisfied")
                nxt_spk = obj.get("next_speaker")
                in_loop = obj.get("is_in_loop")
                prog = obj.get("is_progress_being_made")
                rec_led = {
                    "id": rid,
                    "gt_orig": gt_orig,
                    "gt_agent_meta": gt_agent_meta,
                    "raw_agent": raw_steps[gt_orig].get("agent_name"),
                    "kept_answer": iq_ans[:240],
                    "dropped_iq_reason": iq_reason[:240],
                    "dropped_is_request_satisfied": is_sat,
                    "dropped_next_speaker": nxt_spk,
                    "dropped_is_in_loop": in_loop,
                    "dropped_is_progress_being_made": prog,
                    "gt_reason": gt_reason[:320],
                }
                unwrapped_gt_ledgers.append(rec_led)
                if ledger_ref_re.search(gt_reason):
                    dropped_ledger_reason_hits.append(rec_led)

        # Check OCR & image coverage across trace and specifically on gt_local / gt_local+1
        for idx, st in enumerate(steps):
            txt = str(st.get("content") or "")
            if WW_OCR_PREFIX in txt:
                ocr_stats["steps_with_ocr_block"] += 1
                if "(no text detected)" in txt:
                    ocr_stats["steps_with_empty_ocr"] += 1
                    if abs(idx - gt_local) <= 1:
                        gt_ocr_issues.append({"id": rid, "idx": idx, "gt_local": gt_local, "issue": "empty_ocr_no_text"})
            elif "<Image>" in txt:
                ocr_stats["steps_with_unocred_image_tag"] += 1
                if abs(idx - gt_local) <= 1:
                    gt_ocr_issues.append({"id": rid, "idx": idx, "gt_local": gt_local, "issue": "unocred_image_tag"})

        # Check if raw step[gt_orig+1].input.messages had a ComputerTerminal/WebSurfer/FileSurfer msg NOT attached to gt_local
        if gt_orig + 1 < len(raw_steps):
            nxt_msgs = (raw_steps[gt_orig + 1].get("input") or {}).get("messages") or []
            nxt_roles = [str(m.get("role") or "") for m in nxt_msgs if isinstance(m, dict)]
            has_raw_ct = "ComputerTerminal" in nxt_roles
            has_raw_ws = "WebSurfer" in nxt_roles
            has_raw_fs = "FileSurfer" in nxt_roles
            if not steps[gt_local].get("obs_attached") and (
                (steps[gt_local]["agent"] == "WebSurfer" and has_raw_ws)
                or (steps[gt_local]["agent"] == "FileSurfer" and has_raw_fs)
                or (steps[gt_local]["agent"] == "Coder" and has_raw_ct)
            ):
                unattached_env_obs_on_gt.append(
                    {
                        "id": rid,
                        "gt_orig": gt_orig,
                        "agent": steps[gt_local]["agent"],
                        "has_toolcall": steps[gt_local].get("has_toolcall"),
                        "next_step_agent": steps[gt_local + 1]["agent"] if gt_local + 1 < len(steps) else None,
                        "gt_snippet": steps[gt_local]["content"][:200],
                    }
                )

    return {
        "n_raw_dirs": len(raw_map),
        "n_v22": len(v22_rows),
        "step1_retagged_count": len(step1_retagged_traces),
        "step1_retagged_is_gt": step1_retagged_is_gt,
        "gt_role_mismatches_v22_count": len(gt_role_mismatches_v22),
        "gt_role_mismatches_v22": gt_role_mismatches_v22,
        "gt_role_mismatches_raw_role_count": len(gt_role_mismatches_rr),
        "gt_is_unwrapped_json_ledger_count": len(unwrapped_gt_ledgers),
        "gt_unwrapped_ledger_reason_cites_dropped_fields_count": len(dropped_ledger_reason_hits),
        "gt_unwrapped_ledger_samples": dropped_ledger_reason_hits[:15],
        "ocr_stats": dict(ocr_stats),
        "gt_or_neighbor_ocr_issues": gt_ocr_issues,
        "unattached_env_obs_on_gt_count": len(unattached_env_obs_on_gt),
        "unattached_env_obs_on_gt": unattached_env_obs_on_gt[:15],
        "gt_agent_dist": dict(gt_agent_dist.most_common()),
        "all_step_agent_dist": dict(all_agent_dist.most_common()),
        "gt_relpos_stats": pct_stats(gt_relpos),
        "gt_last_step_count": sum(1 for r in v22_rows if r["gt_local"] == len(r["steps"]) - 1),
        "gt_last2_step_count": sum(1 for r in v22_rows if r["gt_local"] >= len(r["steps"]) - 2),
    }


def audit_te_cap(raw_map: dict[str, Any], v2_rows: list[dict[str, Any]], v22_rows: list[dict[str, Any]]) -> dict[str, Any]:
    orch_ct_steps: list[dict[str, Any]] = []
    sel_spk_ct_steps: list[dict[str, Any]] = []
    sel_next_ct_steps: list[dict[str, Any]] = []
    dup_sel_steps = 0
    gt_on_speaker_select: list[dict[str, Any]] = []
    gt_on_orch_with_ct: list[dict[str, Any]] = []
    gt_precedes_orch_with_ct: list[dict[str, Any]] = []
    gt_role_mismatches: list[dict[str, Any]] = []
    gt_agent_dist: collections.Counter[str] = collections.Counter()
    all_agent_is_orch = 0
    all_steps_tot = 0
    all_spk_sel_tot = 0
    gt_relpos: list[float] = []
    gt_step0_count = 0

    for r in v22_rows:
        rid = r["id"]
        steps = r["steps"]
        gt_orig = int(r["gt_orig"])
        gt_local = int(r["gt_local"])
        gt_agent_meta = str(r.get("gt_agent") or "").strip()
        gt_reason = str(r.get("gt_reason") or "").strip()
        gt_relpos.append(gt_local / max(1, len(steps) - 1))
        if gt_local == 0:
            gt_step0_count += 1

        gt_ag_step = str(steps[gt_local]["agent"])
        gt_agent_dist["Orchestrator" if gt_ag_step == "Orchestrator" else "Expert"] += 1
        if gt_agent_meta.lower() != gt_ag_step.lower():
            gt_role_mismatches.append(
                {"id": rid, "gt_local": gt_local, "meta_gt_agent": gt_agent_meta, "step_agent": gt_ag_step}
            )

        for i, st in enumerate(steps):
            all_steps_tot += 1
            ag = str(st["agent"])
            txt = str(st["content"])
            is_sel = txt.startswith("Select next speaker:")
            has_ct = "[Computer_terminal]:" in txt
            if ag == "Orchestrator":
                all_agent_is_orch += 1
            if is_sel:
                all_spk_sel_tot += 1
                if re.match(r"^Select next speaker:\s*Computer_?terminal\b", txt, re.IGNORECASE):
                    sel_next_ct_steps.append({"id": rid, "idx": i, "is_gt": i == gt_local, "snippet": txt[:180]})
                if i > 0 and steps[i - 1]["agent"] == ag and steps[i - 1]["content"] == txt:
                    dup_sel_steps += 1
            if ag == "Orchestrator" and has_ct:
                prev_ag = steps[i - 1]["agent"] if i > 0 else None
                prev_has_code = ("```" in steps[i - 1]["content"]) if i > 0 else False
                entry = {
                    "id": rid,
                    "idx": i,
                    "gt_local": gt_local,
                    "is_gt": i == gt_local,
                    "is_gt_plus_1": i == gt_local + 1,
                    "is_speaker_select": is_sel,
                    "prev_agent": prev_ag,
                    "prev_has_code": prev_has_code,
                    "snippet": txt[:260],
                }
                orch_ct_steps.append(entry)
                if is_sel:
                    sel_spk_ct_steps.append(entry)
                if i == gt_local:
                    gt_on_orch_with_ct.append(entry)
                if i == gt_local + 1:
                    gt_precedes_orch_with_ct.append(
                        {
                            **entry,
                            "gt_agent": steps[gt_local]["agent"],
                            "gt_has_code": "```" in steps[gt_local]["content"],
                            "gt_reason": gt_reason[:240],
                        }
                    )

        if steps[gt_local]["content"].startswith("Select next speaker:"):
            gt_on_speaker_select.append(
                {
                    "id": rid,
                    "gt_local": gt_local,
                    "content": steps[gt_local]["content"][:220],
                    "gt_reason": gt_reason[:240],
                }
            )

    return {
        "n_raw_dirs": len(raw_map),
        "n_v22": len(v22_rows),
        "all_steps_total": all_steps_tot,
        "all_orch_steps": all_agent_is_orch,
        "all_speaker_select_steps": all_spk_sel_tot,
        "orch_steps_with_attached_ct_count": len(orch_ct_steps),
        "orch_steps_with_attached_ct_traces": len({e["id"] for e in orch_ct_steps}),
        "speaker_select_steps_with_attached_ct_count": len(sel_spk_ct_steps),
        "speaker_select_with_ct_where_prev_is_code_expert": sum(
            1 for e in sel_spk_ct_steps if e["prev_agent"] != "Orchestrator" and e["prev_has_code"]
        ),
        "select_next_speaker_is_computer_terminal_count": len(sel_next_ct_steps),
        "dup_speaker_select_count": dup_sel_steps,
        "gt_on_speaker_select_count": len(gt_on_speaker_select),
        "gt_on_speaker_select": gt_on_speaker_select,
        "gt_on_orch_with_attached_ct_count": len(gt_on_orch_with_ct),
        "gt_on_orch_with_attached_ct": gt_on_orch_with_ct,
        "gt_is_step_immediately_before_orch_with_ct_count": len(gt_precedes_orch_with_ct),
        "gt_precedes_orch_with_ct_samples": gt_precedes_orch_with_ct[:20],
        "gt_role_mismatches_count": len(gt_role_mismatches),
        "gt_role_mismatches": gt_role_mismatches,
        "gt_agent_coarse_dist": dict(gt_agent_dist),
        "gt_relpos_stats": pct_stats(gt_relpos),
        "gt_step0_count": gt_step0_count,
        "gt_last_step_count": sum(1 for r in v22_rows if r["gt_local"] == len(r["steps"]) - 1),
        "gt_last2_step_count": sum(1 for r in v22_rows if r["gt_local"] >= len(r["steps"]) - 2),
        "orch_ct_samples": orch_ct_steps[:15],
    }


def profile_corpus_structure(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n_steps = [len(r["steps"]) for r in rows]
    trace_chars = [sum(len(str(st.get("content") or "")) for st in r["steps"]) for r in rows]
    step_chars = [len(str(st.get("content") or "")) for r in rows for st in r["steps"]]
    role_counts: collections.Counter[str] = collections.Counter()
    n_orch_ct = 0
    n_sel_spk = 0
    n_sel_ct = 0
    n_updated_ledger = 0
    n_ws_reasoning = 0
    n_ocr = 0
    n_trailing_term = 0
    n_merged_ct_blocks = 0
    step0_agents: collections.Counter[str] = collections.Counter()
    last_agents: collections.Counter[str] = collections.Counter()

    for r in rows:
        steps = r["steps"]
        if not steps:
            continue
        step0_agents[str(steps[0].get("agent") or "")] += 1
        last_agents[str(steps[-1].get("agent") or "")] += 1
        if "TERMINATE" in str(steps[-1].get("content") or ""):
            n_trailing_term += 1
        for st in steps:
            ag = str(st.get("agent") or "")
            txt = str(st.get("content") or "")
            coarse = ag if ag in ("Orchestrator", "WebSurfer", "FileSurfer", "Coder", "ComputerTerminal", "Computer_terminal", "user", "User") else "Expert_Other"
            role_counts[coarse] += 1
            if txt.startswith("Select next speaker:"):
                n_sel_spk += 1
                if re.match(r"^Select next speaker:\s*Computer_?terminal\b", txt, re.IGNORECASE):
                    n_sel_ct += 1
            if "[Computer_terminal]:" in txt:
                n_merged_ct_blocks += 1
                if ag == "Orchestrator":
                    n_orch_ct += 1
            if txt.startswith("Updated Ledger:"):
                n_updated_ledger += 1
            if txt.startswith("Reasoning:"):
                n_ws_reasoning += 1
            if WW_OCR_PREFIX in txt:
                n_ocr += 1

    tot_steps = max(1, sum(n_steps))
    return {
        "label": label,
        "n_traces": len(rows),
        "n_steps_stats": pct_stats(n_steps),
        "trace_chars_stats": pct_stats(trace_chars),
        "step_chars_stats": pct_stats(step_chars),
        "role_fracs": {k: round(v / tot_steps, 4) for k, v in role_counts.most_common()},
        "step0_top_agents": dict(step0_agents.most_common(5)),
        "last_step_top_agents": dict(last_agents.most_common(5)),
        "orch_ct_steps": n_orch_ct,
        "orch_ct_frac_of_steps": round(n_orch_ct / tot_steps, 4),
        "speaker_select_steps": n_sel_spk,
        "speaker_select_frac": round(n_sel_spk / tot_steps, 4),
        "select_ct_steps": n_sel_ct,
        "merged_ct_blocks": n_merged_ct_blocks,
        "updated_ledger_steps": n_updated_ledger,
        "ws_reasoning_steps": n_ws_reasoning,
        "ocr_steps": n_ocr,
        "last_step_contains_TERMINATE_traces": n_trailing_term,
    }


def main() -> None:
    t0 = time.time()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Audit A] Loading raw benchmarks, eval_v2, eval_v22/v23, and Qwen3.5-9B tokenizer...", flush=True)

    raw_by_split = load_raw_benchmarks()
    tok = AutoTokenizer.from_pretrained(MODEL_9B, trust_remote_code=True)

    eval_files = {
        "ww_hc": PREP_V23 / "eval_ww_hc_v22.jsonl",
        "ww_ag": PREP_V23 / "eval_ww_ag_merged.jsonl",
        "ww_ag_raw_term": PREP_V23 / "eval_ww_ag_merged_raw_term.jsonl",
        "te_m1_raw_role": PREP_V23 / "eval_te_m1_raw_role_v22.jsonl",
        "te_m1_v22": PREP_V23 / "eval_te_m1_v22.jsonl",
        "te_cap": PREP_V23 / "eval_te_cap_v22.jsonl",
    }
    eval_v23 = {k: read_jsonl(p) for k, p in eval_files.items()}
    eval_v2 = {
        "ww_hc": read_jsonl(EVAL_V2 / "ww_hc.jsonl"),
        "ww_ag": read_jsonl(EVAL_V2 / "ww_ag.jsonl"),
        "te_m1": read_jsonl(EVAL_V2 / "te_m1.jsonl"),
        "te_cap": read_jsonl(EVAL_V2 / "te_cap.jsonl"),
    }

    print("[Audit A] Running split-specific provenance & bug forensics...", flush=True)
    split_forensics = {
        "ww_hc": audit_ww_hc(raw_by_split["ww_hc"], eval_v2["ww_hc"], eval_v23["ww_hc"]),
        "ww_ag": audit_ww_ag(raw_by_split["ww_ag"], eval_v2["ww_ag"], eval_v23["ww_ag"], eval_v23["ww_ag_raw_term"]),
        "te_m1": audit_te_m1(raw_by_split["te_m1"], eval_v2["te_m1"], eval_v23["te_m1_v22"], eval_v23["te_m1_raw_role"]),
        "te_cap": audit_te_cap(raw_by_split["te_cap"], eval_v2["te_cap"], eval_v23["te_cap"]),
    }

    print("[Audit A] Running exact format_and_encode_agentic_v2 tokenization & truncation audit...", flush=True)
    trunc_summary: dict[str, Any] = {}
    trunc_per_trace: dict[str, dict[str, Any]] = {}
    for sp, key in [("ww_hc", "ww_hc"), ("ww_ag", "ww_ag"), ("te_m1", "te_m1_v22"), ("te_cap", "te_cap")]:
        s_sum, s_pt = analyze_tokenization_and_truncation(eval_v23[key], tok, max_seq_len=48000, obs_max_tokens=3072, reason_max_tokens=3072)
        trunc_summary[sp] = s_sum
        trunc_per_trace[sp] = s_pt

    print("[Audit A] Profiling train vs eval structural distributions...", flush=True)
    m1_train = read_jsonl(PREP_V23 / "m1/clean_hybrid_75_25_fixed_dual.jsonl")
    cap_train = read_jsonl(PREP_V23 / "captain/clean_hybrid_75_25_fixed_dual.jsonl")

    train_vs_eval = {
        "m1_train_ww_hc_view": profile_corpus_structure([r for r in m1_train if r.get("view") == "ww_hc_view"], "m1_train_ww_hc_view"),
        "eval_ww_hc_v22": profile_corpus_structure(eval_v23["ww_hc"], "eval_ww_hc_v22"),
        "m1_train_te_m1_view_v22": profile_corpus_structure([r for r in m1_train if r.get("view") == "te_m1_view_v22"], "m1_train_te_m1_view_v22"),
        "eval_te_m1_v22": profile_corpus_structure(eval_v23["te_m1_v22"], "eval_te_m1_v22"),
        "cap_train_ww_ag_view_merged": profile_corpus_structure([r for r in cap_train if r.get("view") == "ww_ag_view_merged"], "cap_train_ww_ag_view_merged"),
        "eval_ww_ag_merged": profile_corpus_structure(eval_v23["ww_ag"], "eval_ww_ag_merged"),
        "cap_train_te_cap_view": profile_corpus_structure([r for r in cap_train if r.get("view") == "te_cap_view"], "cap_train_te_cap_view"),
        "eval_te_cap_v22": profile_corpus_structure(eval_v23["te_cap"], "eval_te_cap_v22"),
    }

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "split_forensics": split_forensics,
        "truncation_summary": trunc_summary,
        "truncation_per_trace": trunc_per_trace,
        "train_vs_eval": train_vs_eval,
    }
    out_path = AUDIT_DIR / "audit_a_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Audit A] Done in {out['elapsed_s']}s -> {out_path}", flush=True)

    # Print crisp console summary
    for sp in ("ww_hc", "ww_ag", "te_m1", "te_cap"):
        ts = trunc_summary[sp]
        print(
            f"  [{sp}] n={ts['n_traces']} | any_clip3072={ts['n_any_step_clipped_3072']} "
            f"gt_clip={ts['n_gt_clipped_3072']} gt-1_clip={ts['n_gt_m1_clipped_3072']} gt+1_clip={ts['n_gt_p1_clipped_3072']} "
            f"seq_shrink48k={ts['n_seq_shrink_48000']} p_trunc={ts['n_prompt_trunc_1024']} max_toks={ts['trace_tok_stats']['max']}",
            flush=True,
        )
    print(
        f"  [WW-HC] gt_non_scoreable={len(split_forensics['ww_hc']['gt_non_scoreable_user_steps'])} "
        f"gt_role_mismatch={split_forensics['ww_hc']['gt_role_mismatches_count']} "
        f"mid_user_steps={split_forensics['ww_hc']['mid_trace_user_steps_count']}",
        flush=True,
    )
    print(
        f"  [WW-AG] gt_lost={len(split_forensics['ww_ag']['gt_lost_after_merge_or_strip'])} "
        f"gt_on_raw_ct={split_forensics['ww_ag']['gt_on_raw_computer_terminal_count']} "
        f"gt_on_raw_term={split_forensics['ww_ag']['gt_on_raw_standalone_terminate_count']}",
        flush=True,
    )
    print(
        f"  [TE-M1] gt_unwrapped_ledger={split_forensics['te_m1']['gt_is_unwrapped_json_ledger_count']} "
        f"(reason_cites_dropped={split_forensics['te_m1']['gt_unwrapped_ledger_reason_cites_dropped_fields_count']}) "
        f"gt_role_mismatch_v22={split_forensics['te_m1']['gt_role_mismatches_v22_count']} "
        f"unattached_env_gt={split_forensics['te_m1']['unattached_env_obs_on_gt_count']} "
        f"gt_ocr_issues={len(split_forensics['te_m1']['gt_or_neighbor_ocr_issues'])}",
        flush=True,
    )
    print(
        f"  [TE-Cap] orch_with_ct={split_forensics['te_cap']['orch_steps_with_attached_ct_count']} "
        f"(across {split_forensics['te_cap']['orch_steps_with_attached_ct_traces']} traces; "
        f"spk_sel_with_ct={split_forensics['te_cap']['speaker_select_steps_with_attached_ct_count']}) "
        f"gt_on_orch_ct={split_forensics['te_cap']['gt_on_orch_with_attached_ct_count']} "
        f"gt_before_orch_ct={split_forensics['te_cap']['gt_is_step_immediately_before_orch_with_ct_count']} "
        f"sel_ct_steps={split_forensics['te_cap']['select_next_speaker_is_computer_terminal_count']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
