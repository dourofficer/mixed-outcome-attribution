"""Audit B: Qwen3.5-27B GPU Causal Observability, Failure Taxonomy & Miss Diagnosis Audit
across all 359 official C010 benchmark traces (sharded 4-way across node06's 4x H100 GPUs).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path("/export/home3/thanhdo/workspace/mixed-outcome-attribution")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.agentic_v2 import is_scoreable_agent  # noqa: E402
from src.utils.mil_train_eval import patch_triton_hopper_workaround  # noqa: E402
from src.utils.standardize_v2 import compute_readout_scores_v2  # noqa: E402

AUDIT_DIR = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/benchmark_failure_audit"
PREP_V23 = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepared_4k_v23"
ARMS_V23 = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23"
MODEL_27B = "/export/home3/thanhdo/hub/Qwen/Qwen3.5-27B"

VALID_OBS = {
    "intrinsic_at_t",
    "delayed_t_plus_1",
    "needs_external_or_visual_or_gold",
    "ambiguous_or_noisy_label",
}
VALID_ROOT = {
    "web_search_or_nav",
    "visual_ocr_ui",
    "code_or_terminal_bug",
    "file_pdf_table_parse",
    "hallucination_or_premature_answer",
    "orchestrator_plan_or_delegation",
    "loop_or_stagnation",
    "instruction_or_format",
    "math_or_logic_error",
    "other",
}
VALID_MISS = {
    "hit",
    "off_by_1_or_2_convention",
    "terminal_synthesis_hijack",
    "valid_alt_fault_multi_error",
    "genuine_miss_or_blindness",
}
VALID_QUALITY = {
    "clear_single_fault",
    "valid_among_multi_fault",
    "off_by_1_convention_arguable",
    "questionable_or_noisy",
}
VALID_MISSING = {
    "none",
    "ocr_or_visual_missing",
    "dropped_ledger_or_tool_field",
    "truncated_content",
    "external_gold_needed",
}

SYSTEM_PROMPT = """You are a rigorous, brutally honest failure-attribution auditor evaluating multi-agent LLM benchmark traces.
You will inspect one failed multi-agent trace, the benchmark's gold mistake step (`gt_orig` / `gt_local`), `gt_agent`, `gt_reason`, and our MIL failure-attribution model's predicted step(s) with step-level logits `z_t`.
Respond ONLY with a single valid JSON object matching the exact schema requested. No markdown fences, no commentary outside JSON."""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def load_preds_for_split(split: str, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if split == "ww_hc":
        p_files = {
            "primary": ("m1_botk3@ep3.0", ARMS_V23 / "m1_v23_paired_full_botk3/per_trace/ep3.0_ww_hc.jsonl"),
            "secondary": ("m1_sm10@ep2.0", ARMS_V23 / "m1_v23_paired_full_sm10/per_trace/ep2.0_ww_hc.jsonl"),
        }
    elif split == "te_m1":
        p_files = {
            "primary": ("m1_botk3@ep3.0", ARMS_V23 / "m1_v23_paired_full_botk3/per_trace/ep3.0_te_m1_v22.jsonl"),
            "secondary": ("m1_sm10@ep2.0", ARMS_V23 / "m1_v23_paired_full_sm10/per_trace/ep2.0_te_m1_v22.jsonl"),
        }
    elif split == "ww_ag":
        p_files = {
            "primary": ("cap_sm10@ep3.0", ARMS_V23 / "cap_v23_paired_full_sm10/per_trace/ep3.0_ww_ag.jsonl"),
            "secondary": ("cap_sm05@ep2.5", ARMS_V23 / "cap_v23_paired_full_sm05/per_trace/ep2.5_ww_ag.jsonl"),
        }
    elif split == "te_cap":
        p_files = {
            "primary": ("cap_sm10@ep3.0", ARMS_V23 / "cap_v23_paired_full_sm10/per_trace/ep3.0_te_cap.jsonl"),
            "secondary": ("cap_sm05@ep2.5", ARMS_V23 / "cap_v23_paired_full_sm05/per_trace/ep2.5_te_cap.jsonl"),
        }
    else:
        raise ValueError(split)

    loaded = {k: (tag, {r["id"]: r for r in read_jsonl(fp)}) for k, (tag, fp) in p_files.items()}
    out: dict[str, dict[str, Any]] = {}

    for rec in rows:
        rid = str(rec["id"])
        steps = rec["steps"]
        omap_all = list(rec["orig_step_map"])
        gt_orig = int(rec["gt_orig"])
        sc_idx = [i for i, st in enumerate(steps) if is_scoreable_agent(st["agent"])]
        omap_sc = [omap_all[i] for i in sc_idx]
        gt_sc_pos = omap_sc.index(gt_orig) if gt_orig in omap_sc else -1

        entry: dict[str, Any] = {"n_scoreable": len(sc_idx), "gt_sc_pos": gt_sc_pos}
        for key, (tag, by_id) in loaded.items():
            pt = by_id[rid]
            z_all = np.asarray(pt["z"], dtype=np.float64)
            z_sc = z_all[sc_idx] if len(z_all) == len(steps) else z_all
            z0 = float(pt.get("z0", 0.0))
            ro = compute_readout_scores_v2(z_sc, z_prompt=z0)
            model_info: dict[str, Any] = {"tag": tag, "z0": round(z0, 3), "z_sc": [round(float(x), 3) for x in z_sc]}
            for rn in ("logit_drop", "prob_drop", "first_error_post", "first_thresh_05", "neg_logit"):
                order = np.argsort(-ro[rn], kind="mergesort")
                top_sc = int(order[0])
                top_local = sc_idx[top_sc]
                top_orig = omap_sc[top_sc]
                rank_gt = (
                    (int(np.where(order == gt_sc_pos)[0][0]) + 1)
                    if 0 <= gt_sc_pos < len(order)
                    else -1
                )
                model_info[rn] = {
                    "pred_sc": top_sc,
                    "pred_local": top_local,
                    "pred_orig": top_orig,
                    "pred_agent": steps[top_local]["agent"],
                    "hit": bool(top_orig == gt_orig),
                    "rank_gt": rank_gt,
                    "offset_sc": (top_sc - gt_sc_pos) if gt_sc_pos >= 0 else None,
                    "offset_orig": top_orig - gt_orig,
                }
            entry[key] = model_info
        out[rid] = entry
    return out


def clip_text(txt: str, max_chars: int) -> str:
    s = str(txt or "").strip()
    if len(s) <= max_chars:
        return s
    head = int(max_chars * 0.62)
    tail = max_chars - head - 22
    return s[:head].rstrip() + "\n... [clipped] ...\n" + s[-tail:].lstrip()


def build_judge_prompt(split: str, rec: dict[str, Any], pred_info: dict[str, Any]) -> str:
    steps = rec["steps"]
    omap = list(rec["orig_step_map"])
    gt_orig = int(rec["gt_orig"])
    gt_local = rec.get("gt_local")
    if gt_local is None:
        gt_local = omap.index(gt_orig) if gt_orig in omap else -1

    prim = pred_info["primary"]
    sec = pred_info["secondary"]
    p_ld = prim["logit_drop"]
    p_fep = prim["first_error_post"]
    p_pd = prim["prob_drop"]
    s_ld = sec["logit_drop"]

    focus_locals: set[int] = {len(steps) - 1}
    if gt_local >= 0:
        for d in (-2, -1, 0, 1, 2):
            if 0 <= gt_local + d < len(steps):
                focus_locals.add(gt_local + d)
    for m in (p_ld, p_fep, p_pd, s_ld):
        if 0 <= m["pred_local"] < len(steps):
            focus_locals.add(m["pred_local"])
            if m["pred_local"] - 1 >= 0:
                focus_locals.add(m["pred_local"] - 1)
            if m["pred_local"] + 1 < len(steps):
                focus_locals.add(m["pred_local"] + 1)

    # Budget total trace rendering to ~24,000 chars (~6.5k tokens) so 27B stays ultra-fast & focused
    n_steps = len(steps)
    far_budget = 550 if n_steps <= 25 else (320 if n_steps <= 50 else 180)
    near_budget = 1900 if n_steps <= 35 else 1300

    sc_idx = [i for i, st in enumerate(steps) if is_scoreable_agent(st["agent"])]
    sc_pos_by_local = {loc: pos for pos, loc in enumerate(sc_idx)}
    z_sc = prim["z_sc"]

    lines: list[str] = []
    for i, st in enumerate(steps):
        oi = omap[i]
        ag = str(st.get("agent") or "Agent")
        z_str = f"z={z_sc[sc_pos_by_local[i]]:+.2f}" if i in sc_pos_by_local else "z=N/A(non-scoreable)"
        tags = []
        if i == gt_local:
            tags.append("GOLD_GT")
        if i == p_ld["pred_local"]:
            tags.append("PRED_LD")
        if i == p_fep["pred_local"]:
            tags.append("PRED_FEP")
        if i == s_ld["pred_local"]:
            tags.append("SEC_LD")
        tag_s = (" [" + ",".join(tags) + "]") if tags else ""
        bud = near_budget if i in focus_locals else far_budget
        body = clip_text(str(st.get("content") or ""), bud)
        lines.append(f"--- Step local={i} (orig={oi}) | {ag} | {z_str}{tag_s} ---\n{body}")

    trace_block = "\n\n".join(lines)
    prompt_str = clip_text(str(rec.get("prompt") or ""), 1600)

    user_msg = f"""Audit this failed multi-agent trace from benchmark split `{split}`.

=== TASK PROMPT ===
{prompt_str}

=== GOLD BENCHMARK ANNOTATION ===
- Trace ID: {rec['id']} (num_steps_standardized={len(steps)}, raw_num_steps={rec.get('raw_num_steps', len(steps))})
- gt_orig: {gt_orig} | gt_local: {gt_local}
- gt_agent (metadata): {rec.get('gt_agent', '')}
- gt_reason: {rec.get('gt_reason', '')}

=== OUR P1E-v2 MODEL PREDICTIONS ===
- Primary model ({prim['tag']}):
  * logit_drop (LD): pred_local={p_ld['pred_local']} (orig={p_ld['pred_orig']}, agent={p_ld['pred_agent']}, hit={p_ld['hit']}, offset_orig={p_ld['offset_orig']}, gt_rank={p_ld['rank_gt']}/{pred_info['n_scoreable']})
  * first_error_post (FEP): pred_local={p_fep['pred_local']} (orig={p_fep['pred_orig']}, agent={p_fep['pred_agent']}, hit={p_fep['hit']}, offset_orig={p_fep['offset_orig']})
  * prob_drop (PD): pred_local={p_pd['pred_local']} (orig={p_pd['pred_orig']}, agent={p_pd['pred_agent']}, hit={p_pd['hit']})
- Secondary model ({sec['tag']}):
  * logit_drop (LD): pred_local={s_ld['pred_local']} (orig={s_ld['pred_orig']}, agent={s_ld['pred_agent']}, hit={s_ld['hit']})

=== STANDARDIZED TRACE ===
{trace_block}

=== AUDIT INSTRUCTIONS ===
Carefully verify when the gold mistake at `gt_local={gt_local}` (orig={gt_orig}) actually becomes causally observable in the standardized trace above, what its root cause is, and why `PRED_LD` and `PRED_FEP` hit or missed.

Return ONLY one JSON object with these exact keys:
{{
  "observability_horizon": one of ["intrinsic_at_t", "delayed_t_plus_1", "needs_external_or_visual_or_gold", "ambiguous_or_noisy_label"],
  "observability_evidence": "1-2 concise sentences citing exact local/orig step numbers and observable evidence",
  "earliest_observable_step_orig": <integer orig step number where the mistake first becomes clearly detectable from the trace alone, or null if needs_external_or_visual_or_gold>,
  "root_cause_category": one of ["web_search_or_nav", "visual_ocr_ui", "code_or_terminal_bug", "file_pdf_table_parse", "hallucination_or_premature_answer", "orchestrator_plan_or_delegation", "loop_or_stagnation", "instruction_or_format", "math_or_logic_error", "other"],
  "has_multiple_genuine_errors": true or false,
  "gt_label_quality": one of ["clear_single_fault", "valid_among_multi_fault", "off_by_1_convention_arguable", "questionable_or_noisy"],
  "primary_ld_miss_type": "hit" if PRED_LD hit==True else one of ["off_by_1_or_2_convention", "terminal_synthesis_hijack", "valid_alt_fault_multi_error", "genuine_miss_or_blindness"],
  "primary_ld_miss_note": "1 concise sentence explaining why PRED_LD missed (or 'hit')",
  "primary_fep_miss_type": "hit" if PRED_FEP hit==True else one of ["off_by_1_or_2_convention", "terminal_synthesis_hijack", "valid_alt_fault_multi_error", "genuine_miss_or_blindness"],
  "missing_info_in_standardized_text": one of ["none", "ocr_or_visual_missing", "dropped_ledger_or_tool_field", "truncated_content", "external_gold_needed"]
}}

Definitions:
- `intrinsic_at_t`: The mistake at gt_local is clearly detectable from steps[0..gt_local] alone (wrong code/logic/math, hallucinated claim contradicting prior step, wrong delegation/query/constraint violation).
- `delayed_t_plus_1`: steps[gt_local] looks plausible in isolation and ONLY reveals itself as wrong in steps[gt_local+1] (or +2) via tool error/empty output/wrong execution/agent reaction.
- `needs_external_or_visual_or_gold`: Even reading the full standardized trace, detecting why gt_local is wrong requires external world knowledge, visual screenshot layout missing from OCR, or hindsight using the benchmark's gold answer.
- `ambiguous_or_noisy_label`: The gold label is questionable, mis-indexed, or another earlier step is clearly more responsible.
- `terminal_synthesis_hijack`: pred_local >= num_steps - 2 while gt_local < num_steps - 2 (model blamed final synthesis/wrap-up instead of the earlier error).
- `off_by_1_or_2_convention`: |pred_local - gt_local| <= 2 or |pred_orig - gt_orig| <= 2 and model flagged the adjacent tool output/reaction/delegation of the same fault.
- `valid_alt_fault_multi_error`: pred is a genuinely erroneous step elsewhere in the trace (multi-fault trace).
- `genuine_miss_or_blindness`: pred is a benign step; model missed the real error."""
    return user_msg


def parse_json_response(raw_text: str) -> dict[str, Any] | None:
    s = raw_text.strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    # Strip markdown fences if any
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    i0 = s.find("{")
    i1 = s.rfind("}")
    if i0 < 0 or i1 <= i0:
        return None
    frag = s[i0 : i1 + 1]
    try:
        obj = json.loads(frag)
        return obj if isinstance(obj, dict) else None
    except Exception:
        # Attempt minor trailing comma cleanup
        frag2 = re.sub(r",\s*}", "}", frag)
        try:
            obj = json.loads(frag2)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def sanitize_judgement(
    parsed: dict[str, Any] | None,
    ld_hit: bool,
    fep_hit: bool,
) -> tuple[dict[str, Any], bool]:
    if parsed is None:
        return (
            {
                "observability_horizon": "parse_failed",
                "observability_evidence": "",
                "earliest_observable_step_orig": None,
                "root_cause_category": "other",
                "has_multiple_genuine_errors": False,
                "gt_label_quality": "parse_failed",
                "primary_ld_miss_type": "hit" if ld_hit else "parse_failed",
                "primary_ld_miss_note": "",
                "primary_fep_miss_type": "hit" if fep_hit else "parse_failed",
                "missing_info_in_standardized_text": "none",
            },
            False,
        )

    obs = str(parsed.get("observability_horizon") or "").strip()
    if obs not in VALID_OBS:
        obs = "ambiguous_or_noisy_label"
    rc = str(parsed.get("root_cause_category") or "other").strip()
    if rc not in VALID_ROOT:
        rc = "other"
    qual = str(parsed.get("gt_label_quality") or "clear_single_fault").strip()
    if qual not in VALID_QUALITY:
        qual = "clear_single_fault"
    miss_ld = "hit" if ld_hit else str(parsed.get("primary_ld_miss_type") or "genuine_miss_or_blindness").strip()
    if not ld_hit and (miss_ld not in VALID_MISS or miss_ld == "hit"):
        miss_ld = "genuine_miss_or_blindness"
    miss_fep = "hit" if fep_hit else str(parsed.get("primary_fep_miss_type") or "genuine_miss_or_blindness").strip()
    if not fep_hit and (miss_fep not in VALID_MISS or miss_fep == "hit"):
        miss_fep = "genuine_miss_or_blindness"
    mi = str(parsed.get("missing_info_in_standardized_text") or "none").strip()
    if mi not in VALID_MISSING:
        mi = "none"

    eos_orig = parsed.get("earliest_observable_step_orig")
    if isinstance(eos_orig, str) and eos_orig.lstrip("-").isdigit():
        eos_orig = int(eos_orig)
    elif not isinstance(eos_orig, int):
        eos_orig = None

    return (
        {
            "observability_horizon": obs,
            "observability_evidence": str(parsed.get("observability_evidence") or "")[:400],
            "earliest_observable_step_orig": eos_orig,
            "root_cause_category": rc,
            "has_multiple_genuine_errors": bool(parsed.get("has_multiple_genuine_errors", False)),
            "gt_label_quality": qual,
            "primary_ld_miss_type": miss_ld,
            "primary_ld_miss_note": str(parsed.get("primary_ld_miss_note") or "")[:300],
            "primary_fep_miss_type": miss_fep,
            "missing_info_in_standardized_text": mi,
        },
        True,
    )


def load_all_items() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    splits = [
        ("ww_hc", PREP_V23 / "eval_ww_hc_v22.jsonl"),
        ("ww_ag", PREP_V23 / "eval_ww_ag_merged.jsonl"),
        ("te_m1", PREP_V23 / "eval_te_m1_v22.jsonl"),
        ("te_cap", PREP_V23 / "eval_te_cap_v22.jsonl"),
    ]
    items: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for sp, fp in splits:
        rows = read_jsonl(fp)
        preds = load_preds_for_split(sp, rows)
        for r in rows:
            items.append((sp, r, preds[str(r["id"])]))
    # Sort descending by char length for balanced LPT modulo sharding
    items.sort(key=lambda x: -sum(len(str(s.get("content") or "")) for s in x[1]["steps"]))
    return items


def run_shard(shard_id: int, num_shards: int, stagger_s: float) -> None:
    if stagger_s > 0:
        time.sleep(stagger_s)
    t0 = time.time()
    shard_dir = AUDIT_DIR / "audit_b_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_fp = shard_dir / f"shard_{shard_id}.jsonl"

    all_items = load_all_items()
    my_items = [it for idx, it in enumerate(all_items) if idx % num_shards == shard_id]

    done_ids: set[str] = set()
    if out_fp.is_file():
        for line in out_fp.open("r", encoding="utf-8"):
            if line.strip():
                try:
                    done_ids.add(str(json.loads(line)["id"]))
                except Exception:
                    pass

    todo = [it for it in my_items if str(it[1]["id"]) not in done_ids]
    print(f"[Audit B shard {shard_id}/{num_shards}] total={len(my_items)} done={len(done_ids)} todo={len(todo)}", flush=True)
    if not todo:
        return

    patch_triton_hopper_workaround()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda:0")

    tok = AutoTokenizer.from_pretrained(MODEL_27B, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_27B,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.to(device)
    model.eval()
    vram_gb = torch.cuda.memory_allocated(device) / (1024**3)
    print(f"[Audit B shard {shard_id}] Loaded Qwen3.5-27B bf16+FA2 in {time.time() - t0:.1f}s (VRAM={vram_gb:.1f} GB)", flush=True)

    n_ok = 0
    n_fail = 0
    t_gen = time.time()
    with out_fp.open("a", encoding="utf-8") as fout:
        for k, (sp, rec, pinfo) in enumerate(todo, start=1):
            rid = str(rec["id"])
            user_prompt = build_judge_prompt(sp, rec, pinfo)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            chat_str = tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            enc = tok(chat_str, return_tensors="pt", truncation=True, max_length=12288)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)

            with torch.inference_mode():
                gen_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=320,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            new_tokens = gen_ids[0, input_ids.shape[1] :]
            raw_out = tok.decode(new_tokens, skip_special_tokens=True)
            parsed = parse_json_response(raw_out)

            ld_hit = bool(pinfo["primary"]["logit_drop"]["hit"])
            fep_hit = bool(pinfo["primary"]["first_error_post"]["hit"])
            clean_j, parse_ok = sanitize_judgement(parsed, ld_hit=ld_hit, fep_hit=fep_hit)
            if parse_ok:
                n_ok += 1
            else:
                n_fail += 1

            row_out = {
                "id": rid,
                "split": sp,
                "gt_orig": int(rec["gt_orig"]),
                "gt_local": rec.get("gt_local"),
                "gt_agent": str(rec.get("gt_agent") or ""),
                "gt_reason": str(rec.get("gt_reason") or ""),
                "recast_excluded": bool(rec.get("recast_excluded", False)),
                "n_steps": len(rec["steps"]),
                "primary_model": pinfo["primary"]["tag"],
                "primary_ld": pinfo["primary"]["logit_drop"],
                "primary_fep": pinfo["primary"]["first_error_post"],
                "primary_pd": pinfo["primary"]["prob_drop"],
                "secondary_model": pinfo["secondary"]["tag"],
                "secondary_ld": pinfo["secondary"]["logit_drop"],
                "parse_ok": parse_ok,
                "prompt_toks": int(input_ids.shape[1]),
                "gen_toks": int(new_tokens.shape[0]),
                "judgement": clean_j,
                "raw_out": raw_out[:600] if not parse_ok else "",
            }
            fout.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            fout.flush()

            if k % 15 == 0 or k == len(todo):
                dt = time.time() - t_gen
                print(
                    f"[Audit B shard {shard_id}] {k}/{len(todo)} ({dt/k:.2f}s/trace) ok={n_ok} fail={n_fail}",
                    flush=True,
                )


def merge_shards(num_shards: int) -> None:
    shard_dir = AUDIT_DIR / "audit_b_shards"
    by_id: dict[str, dict[str, Any]] = {}
    for s in range(num_shards):
        fp = shard_dir / f"shard_{s}.jsonl"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing shard file: {fp}")
        for line in fp.open("r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                by_id[str(r["id"])] = r

    rows = sorted(by_id.values(), key=lambda x: (x["split"], x["id"]))
    pt_path = AUDIT_DIR / "audit_b_per_trace.jsonl"
    with pt_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Aggregate statistics by split
    summary_by_split: dict[str, Any] = {}
    for sp in ("ww_hc", "ww_ag", "ww_ag_recast124", "te_m1", "te_cap", "ALL"):
        if sp == "ALL":
            sub = rows
        elif sp == "ww_ag_recast124":
            sub = [r for r in rows if r["split"] == "ww_ag" and not r.get("recast_excluded")]
        else:
            sub = [r for r in rows if r["split"] == sp]

        n = len(sub)
        obs_c = collections.Counter(r["judgement"]["observability_horizon"] for r in sub)
        rc_c = collections.Counter(r["judgement"]["root_cause_category"] for r in sub)
        qual_c = collections.Counter(r["judgement"]["gt_label_quality"] for r in sub)
        mi_c = collections.Counter(r["judgement"]["missing_info_in_standardized_text"] for r in sub)
        ld_miss_c = collections.Counter(r["judgement"]["primary_ld_miss_type"] for r in sub)
        fep_miss_c = collections.Counter(r["judgement"]["primary_fep_miss_type"] for r in sub)
        multi_err = sum(1 for r in sub if r["judgement"].get("has_multiple_genuine_errors"))
        parse_ok = sum(1 for r in sub if r.get("parse_ok"))

        # Hit rate conditioned on observability_horizon!
        hit_by_obs: dict[str, dict[str, Any]] = {}
        for oh in sorted(obs_c.keys()):
            grp = [r for r in sub if r["judgement"]["observability_horizon"] == oh]
            ld_h = sum(1 for r in grp if r["primary_ld"]["hit"])
            fep_h = sum(1 for r in grp if r["primary_fep"]["hit"])
            sec_h = sum(1 for r in grp if r["secondary_ld"]["hit"])
            hit_by_obs[oh] = {
                "n": len(grp),
                "pct_of_split": round(100.0 * len(grp) / max(1, n), 1),
                "primary_ld_hit": f"{ld_h}/{len(grp)} ({100.0 * ld_h / max(1, len(grp)):.1f}%)",
                "primary_fep_hit": f"{fep_h}/{len(grp)} ({100.0 * fep_h / max(1, len(grp)):.1f}%)",
                "secondary_ld_hit": f"{sec_h}/{len(grp)} ({100.0 * sec_h / max(1, len(grp)):.1f}%)",
            }

        # Hit rate conditioned on root_cause_category
        hit_by_rc: dict[str, dict[str, Any]] = {}
        for rc_k, cnt in rc_c.most_common():
            grp = [r for r in sub if r["judgement"]["root_cause_category"] == rc_k]
            ld_h = sum(1 for r in grp if r["primary_ld"]["hit"])
            hit_by_rc[rc_k] = {
                "n": cnt,
                "pct_of_split": round(100.0 * cnt / max(1, n), 1),
                "primary_ld_hit": f"{ld_h}/{cnt} ({100.0 * ld_h / max(1, cnt):.1f}%)",
            }

        # Delay distribution: earliest_observable_step_orig - gt_orig
        delay_c = collections.Counter()
        for r in sub:
            eo = r["judgement"].get("earliest_observable_step_orig")
            if isinstance(eo, int):
                d = eo - int(r["gt_orig"])
                k_d = "<=-2" if d <= -2 else (">=+3" if d >= 3 else f"{d:+d}")
                delay_c[k_d] += 1
            else:
                delay_c["null"] += 1

        # Concrete exemplar trace IDs for each key category
        exemplars: dict[str, list[dict[str, Any]]] = {}
        for bucket_name, pred_fn in [
            ("delayed_t_plus_1_misses", lambda r: r["judgement"]["observability_horizon"] == "delayed_t_plus_1" and not r["primary_ld"]["hit"]),
            ("needs_external_or_visual", lambda r: r["judgement"]["observability_horizon"] == "needs_external_or_visual_or_gold"),
            ("ambiguous_or_noisy", lambda r: r["judgement"]["observability_horizon"] == "ambiguous_or_noisy_label"),
            ("off_by_1_or_2_misses", lambda r: r["judgement"]["primary_ld_miss_type"] == "off_by_1_or_2_convention"),
            ("terminal_hijack_misses", lambda r: r["judgement"]["primary_ld_miss_type"] == "terminal_synthesis_hijack"),
            ("valid_alt_fault_misses", lambda r: r["judgement"]["primary_ld_miss_type"] == "valid_alt_fault_multi_error"),
            ("genuine_blindness_intrinsic", lambda r: r["judgement"]["observability_horizon"] == "intrinsic_at_t" and r["judgement"]["primary_ld_miss_type"] == "genuine_miss_or_blindness"),
        ]:
            matches = [r for r in sub if pred_fn(r)]
            exemplars[bucket_name] = [
                {
                    "id": r["id"],
                    "gt_orig": r["gt_orig"],
                    "gt_local": r["gt_local"],
                    "gt_agent": r["gt_agent"],
                    "pred_ld_orig": r["primary_ld"]["pred_orig"],
                    "pred_ld_agent": r["primary_ld"]["pred_agent"],
                    "offset_orig": r["primary_ld"]["offset_orig"],
                    "obs": r["judgement"]["observability_horizon"],
                    "rc": r["judgement"]["root_cause_category"],
                    "evidence": r["judgement"]["observability_evidence"],
                    "miss_note": r["judgement"]["primary_ld_miss_note"],
                    "gt_reason": r["gt_reason"][:240],
                }
                for r in matches[:8]
            ]

        summary_by_split[sp] = {
            "n": n,
            "parse_ok": parse_ok,
            "has_multiple_genuine_errors": multi_err,
            "has_multiple_genuine_errors_pct": round(100.0 * multi_err / max(1, n), 1),
            "observability_horizon": dict(obs_c),
            "hit_by_observability": hit_by_obs,
            "root_cause_category": dict(rc_c.most_common()),
            "hit_by_root_cause": hit_by_rc,
            "gt_label_quality": dict(qual_c),
            "primary_ld_miss_type": dict(ld_miss_c),
            "primary_fep_miss_type": dict(fep_miss_c),
            "missing_info_in_standardized_text": dict(mi_c),
            "earliest_obs_minus_gt_orig": dict(delay_c),
            "exemplars": exemplars,
        }

    out_path = AUDIT_DIR / "audit_b_results.json"
    out_path.write_text(json.dumps(summary_by_split, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Audit B] Merged {len(rows)} traces -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--stagger-s", type=float, default=0.0)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.merge:
        merge_shards(args.num_shards)
    else:
        run_shard(args.shard_id, args.num_shards, args.stagger_s)


if __name__ == "__main__":
    main()
