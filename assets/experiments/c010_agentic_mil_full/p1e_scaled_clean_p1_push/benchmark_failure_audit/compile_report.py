"""Compile Audit A, Audit B, and Audit C into unified audit_results.json and audit_report.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO = Path("/export/home3/thanhdo/workspace/mixed-outcome-attribution")
AUDIT_DIR = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/benchmark_failure_audit"


def pct(x: float) -> str:
    return f"{100.0 * float(x):.1f}%"


def main() -> None:
    a = json.loads((AUDIT_DIR / "audit_a_results.json").read_text(encoding="utf-8"))
    b = json.loads((AUDIT_DIR / "audit_b_results.json").read_text(encoding="utf-8"))
    c = json.loads((AUDIT_DIR / "audit_c_results.json").read_text(encoding="utf-8"))

    # Save unified machine-readable results (compact truncation_per_trace kept inside audit_a_results.json)
    a_compact = {k: v for k, v in a.items() if k != "truncation_per_trace"}
    unified = {
        "audit_a": a_compact,
        "audit_b": b,
        "audit_c": c,
    }
    (AUDIT_DIR / "audit_results.json").write_text(
        json.dumps(unified, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines: list[str] = []
    lines.append("# C010 Benchmark Failure Mode Audit Report (Auto-Compiled Summary)")
    lines.append("")
    lines.append("## 1. Audit A — Standardization, Indexing, & Truncation Integrity (359 Traces)")
    lines.append("")
    lines.append("| Split | N | Any Step >3072 | GT >3072 | GT-1 >3072 | GT+1 >3072 | Seq Shrink >48k | Prompt >1024 | Max Toks |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sp in ("ww_hc", "ww_ag", "te_m1", "te_cap"):
        ts = a["truncation_summary"][sp]
        lines.append(
            f"| `{sp}` | {ts['n_traces']} | {ts['n_any_step_clipped_3072']} | {ts['n_gt_clipped_3072']} | "
            f"{ts['n_gt_m1_clipped_3072']} | {ts['n_gt_p1_clipped_3072']} | {ts['n_seq_shrink_48000']} | "
            f"{ts['n_prompt_trunc_1024']} | {int(ts['trace_tok_stats']['max'])} |"
        )
    lines.append("")

    sf = a["split_forensics"]
    lines.append("### Split-Specific Integrity Findings")
    lines.append(
        f"- **WW-HC (`n={sf['ww_hc']['n_v22']}`):** `gt_missing={len(sf['ww_hc']['gt_missing_issues'])}`, "
        f"`gt_non_scoreable_user={len(sf['ww_hc']['gt_non_scoreable_user_steps'])}`, "
        f"`mid_trace_user_steps={sf['ww_hc']['mid_trace_user_steps_count']}`, "
        f"`gt_role_mismatches={sf['ww_hc']['gt_role_mismatches_count']}`, "
        f"`dom_viewport_stripped_on_gt={sf['ww_hc']['dom_viewport_stripped_on_gt_count']}`."
    )
    lines.append(
        f"- **WW-AG (`n={sf['ww_ag']['n_merged']}`):** `gt_lost_after_merge_or_strip={len(sf['ww_ag']['gt_lost_after_merge_or_strip'])}`, "
        f"`gt_on_raw_ct={sf['ww_ag']['gt_on_raw_computer_terminal_count']}`, "
        f"`gt_on_raw_term={sf['ww_ag']['gt_on_raw_standalone_terminate_count']}`, "
        f"`gt_role_mismatches={sf['ww_ag']['gt_role_mismatches_count']}`, "
        f"`ct_raw_steps={sf['ww_ag']['ct_raw_steps_total']}` -> `merged_ct_blocks={sf['ww_ag']['steps_containing_merged_ct_block']}`."
    )
    lines.append(
        f"- **TE-M1 (`n={sf['te_m1']['n_v22']}`):** `step1_retagged={sf['te_m1']['step1_retagged_count']}` (is_gt={len(sf['te_m1']['step1_retagged_is_gt'])}), "
        f"`gt_role_mismatches_v22={sf['te_m1']['gt_role_mismatches_v22_count']}` (vs raw_role={sf['te_m1']['gt_role_mismatches_raw_role_count']}), "
        f"`gt_is_unwrapped_json_ledger={sf['te_m1']['gt_is_unwrapped_json_ledger_count']}` "
        f"(reason cites dropped ledger fields: {sf['te_m1']['gt_unwrapped_ledger_reason_cites_dropped_fields_count']}), "
        f"`unattached_env_obs_on_gt={sf['te_m1']['unattached_env_obs_on_gt_count']}`, "
        f"`gt_or_neighbor_ocr_issues={len(sf['te_m1']['gt_or_neighbor_ocr_issues'])}`."
    )
    lines.append(
        f"- **TE-Cap (`n={sf['te_cap']['n_v22']}`):** `orch_steps_with_attached_ct={sf['te_cap']['orch_steps_with_attached_ct_count']}` "
        f"across `{sf['te_cap']['orch_steps_with_attached_ct_traces']}` traces "
        f"(`speaker_select_with_ct={sf['te_cap']['speaker_select_steps_with_attached_ct_count']}`, "
        f"`prev_is_code_expert={sf['te_cap']['speaker_select_with_ct_where_prev_is_code_expert']}`), "
        f"`gt_on_orch_with_ct={sf['te_cap']['gt_on_orch_with_attached_ct_count']}`, "
        f"`gt_immediately_before_orch_with_ct={sf['te_cap']['gt_is_step_immediately_before_orch_with_ct_count']}`, "
        f"`gt_on_speaker_select={sf['te_cap']['gt_on_speaker_select_count']}`, "
        f"`select_next_speaker_is_ct={sf['te_cap']['select_next_speaker_is_computer_terminal_count']}`, "
        f"`dup_speaker_select={sf['te_cap']['dup_speaker_select_count']}`."
    )
    lines.append("")

    lines.append("## 2. Audit B — Qwen3.5-27B Observability Horizon, Root-Cause Taxonomy & Miss Diagnosis")
    lines.append("")
    lines.append("| Split | N | Intrinsic @ t | Delayed t+1 | Needs Ext/Vis/Gold | Ambiguous/Noisy | Multi-Error % |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sp in ("ww_hc", "ww_ag", "ww_ag_recast124", "te_m1", "te_cap", "ALL"):
        bs = b[sp]
        oh = bs["observability_horizon"]
        n = max(1, bs["n"])
        lines.append(
            f"| `{sp}` | {bs['n']} | {oh.get('intrinsic_at_t', 0)} ({100*oh.get('intrinsic_at_t',0)/n:.1f}%) | "
            f"{oh.get('delayed_t_plus_1', 0)} ({100*oh.get('delayed_t_plus_1',0)/n:.1f}%) | "
            f"{oh.get('needs_external_or_visual_or_gold', 0)} ({100*oh.get('needs_external_or_visual_or_gold',0)/n:.1f}%) | "
            f"{oh.get('ambiguous_or_noisy_label', 0)} ({100*oh.get('ambiguous_or_noisy_label',0)/n:.1f}%) | "
            f"{bs['has_multiple_genuine_errors_pct']:.1f}% |"
        )
    lines.append("")

    lines.append("### Primary `logit_drop` Miss Diagnosis Breakdown")
    lines.append("")
    lines.append("| Split | Hit | Off-by-1/2 Conv | Terminal Hijack | Valid Alt Fault | Genuine Miss/Blindness |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for sp in ("ww_hc", "ww_ag", "te_m1", "te_cap", "ALL"):
        mt = b[sp]["primary_ld_miss_type"]
        n = max(1, b[sp]["n"])
        lines.append(
            f"| `{sp}` | {mt.get('hit', 0)} ({100*mt.get('hit',0)/n:.1f}%) | "
            f"{mt.get('off_by_1_or_2_convention', 0)} ({100*mt.get('off_by_1_or_2_convention',0)/n:.1f}%) | "
            f"{mt.get('terminal_synthesis_hijack', 0)} ({100*mt.get('terminal_synthesis_hijack',0)/n:.1f}%) | "
            f"{mt.get('valid_alt_fault_multi_error', 0)} ({100*mt.get('valid_alt_fault_multi_error',0)/n:.1f}%) | "
            f"{mt.get('genuine_miss_or_blindness', 0)} ({100*mt.get('genuine_miss_or_blindness',0)/n:.1f}%) |"
        )
    lines.append("")

    lines.append("## 3. Audit C — Step-Offset Histograms, Counterfactuals & C009 Diff")
    lines.append("")
    lines.append("### Signed Offset Histograms (`pred_sc - gt_sc`, `logit_drop`) & Shift Counterfactuals")
    lines.append("")
    lines.append("| Split | Model | Top-1 | Shift -1 | Role-Shift -1 | {gt,gt+1} | Within-1 | <=-3 | -2 | -1 | 0 | +1 | +2 | >=+3 | Term Hijack |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    off = c["cpu_analysis"]["offset_analysis"]
    for sp, mtag in [
        ("ww_hc", "m1_botk3@ep3.0"),
        ("ww_hc", "m1_sm10@ep2.0"),
        ("ww_hc", "c009_cur5_s1"),
        ("te_m1", "m1_botk3@ep3.0"),
        ("te_m1", "m1_sm10@ep2.0"),
        ("te_m1", "c009_cur5_s1"),
        ("ww_ag", "cap_sm10@ep3.0"),
        ("ww_ag_recast124", "cap_sm10@ep3.0"),
        ("te_cap", "cap_sm10@ep3.0"),
        ("te_cap", "cap_sm05@ep2.5"),
    ]:
        d = off[sp][mtag]["readouts"]["logit_drop"]
        h = d["offset_sc_hist"]
        lines.append(
            f"| `{sp}` | `{mtag}` | {pct(d['top1'])} | {pct(d['shift_back1_top1'])} | {pct(d['role_cond_shift_back1_top1'])} | "
            f"{pct(d['hit_gt_or_gt_plus1'])} | {pct(d['within1_sc'])} | "
            f"{h['<=-3']} | {h['-2']} | {h['-1']} | {h['+0']} | {h['+1']} | {h['+2']} | {h['>=+3']} | {d['terminal_hijack_frac']} |"
        )
    lines.append("")

    lines.append("### GPU Counterfactual Forward Passes Summary (`logit_drop` / `first_error_post` Top-1)")
    lines.append("")
    for mlabel, mdoc in sorted(c["gpu_counterfactuals"].items()):
        lines.append(f"#### `{mlabel}`")
        for ename, edoc in mdoc["experiments"].items():
            if "base_3072" in edoc:
                b_ld = edoc["base_3072"]["readouts"]["logit_drop"]["top1"]
                c_ld = edoc["cf_8192"]["readouts"]["logit_drop"]["top1"]
                b_fp = edoc["base_3072"]["readouts"]["first_error_post"]["top1"]
                c_fp = edoc["cf_8192"]["readouts"]["first_error_post"]["top1"]
                cl_ld = edoc["flips"]["logit_drop"].get("clipped_subset_base_vs_cf")
                lines.append(f"- `{ename}`: LD {pct(b_ld)} -> {pct(c_ld)} (clipped: {cl_ld}) | FEP {pct(b_fp)} -> {pct(c_fp)}")
            elif "cf_ct_reattached" in edoc:
                b_ld = edoc["base_v22"]["readouts"]["logit_drop"]["top1"]
                c_ld = edoc["cf_ct_reattached"]["readouts"]["logit_drop"]["top1"]
                b_fp = edoc["base_v22"]["readouts"]["first_error_post"]["top1"]
                c_fp = edoc["cf_ct_reattached"]["readouts"]["first_error_post"]["top1"]
                st = edoc["transform_stats"]
                lines.append(
                    f"- `{ename}` (moved={st['n_moved']} across {st['n_traces_changed']} traces): "
                    f"LD {pct(b_ld)} -> {pct(c_ld)} (net={edoc['flips']['logit_drop']['net_delta_hits']:+d}) | "
                    f"FEP {pct(b_fp)} -> {pct(c_fp)} (net={edoc['flips']['first_error_post']['net_delta_hits']:+d})"
                )
            elif "cf_full_ledger" in edoc:
                b_ld = edoc["base_unwrapped"]["readouts"]["logit_drop"]["top1"]
                c_ld = edoc["cf_full_ledger"]["readouts"]["logit_drop"]["top1"]
                b_fp = edoc["base_unwrapped"]["readouts"]["first_error_post"]["top1"]
                c_fp = edoc["cf_full_ledger"]["readouts"]["first_error_post"]["top1"]
                st = edoc["transform_stats"]
                lines.append(
                    f"- `{ename}` (restored={st['n_restored']}): "
                    f"LD {pct(b_ld)} -> {pct(c_ld)} (net={edoc['flips']['logit_drop']['net_delta_hits']:+d}) | "
                    f"FEP {pct(b_fp)} -> {pct(c_fp)} (net={edoc['flips']['first_error_post']['net_delta_hits']:+d})"
                )
            elif "unmerged_eval_v2" in edoc:
                m_ld = edoc["merged_v22"]["readouts"]["logit_drop"]["top1"]
                rt_ld = edoc["merged_raw_term"]["readouts"]["logit_drop"]["top1"]
                u_ld = edoc["unmerged_eval_v2"]["readouts"]["logit_drop"]["top1"]
                lines.append(f"- `{ename}`: merged_v22 LD={pct(m_ld)} | merged_raw_term LD={pct(rt_ld)} | unmerged_v2 LD={pct(u_ld)}")
    lines.append("")

    (AUDIT_DIR / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Compile] Wrote audit_results.json and audit_report.md in {AUDIT_DIR}", flush=True)


if __name__ == "__main__":
    main()
