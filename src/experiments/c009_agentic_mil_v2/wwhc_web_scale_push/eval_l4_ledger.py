"""Zero-retraining 1-GPU test of L4_compact_ledger (compacting AutoGen v0.2 JSON boilerplate in Updated Ledger
steps while preserving every decision, fact, and exact original step index) on WW-HC (n=58 unchanged).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c009_agentic_mil_v2.mil_4knob_push.eval_input_align import (
    is_filler_step,
    normalize_ws_content,
    score_readouts_orig,
    strict_canonical_role,
)
from src.utils.agentic_mil_engine import (
    _get_hidden_size,
    load_c009_ckpt,
    score_encoded_split,
)
from src.utils.agentic_v2 import format_and_encode_agentic_v2
from src.utils.gen_ab_lora import inject_lora, set_active_adapter
from src.utils.mil_train_eval import patch_triton_hopper_workaround
from src.utils.step_value_lora import StepValueHead


EVAL_WW = Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval/who_and_when_hc.jsonl")


def compact_updated_ledger(content: str) -> str:
    """Losslessly compact AutoGen v0.2 JSON 'Updated Ledger:' boilerplate into concise natural prose."""
    txt = str(content or "").strip()
    if not txt.startswith("Updated Ledger:"):
        return txt
    brace = txt.find("{")
    if brace < 0:
        return txt
    try:
        obj = json.loads(txt[brace:])
    except Exception:
        return txt
    if not isinstance(obj, dict):
        return txt

    parts: list[str] = []
    sat = obj.get("is_request_satisfied") or {}
    loop = obj.get("is_in_loop") or {}
    prog = obj.get("is_progress_being_made") or {}
    nxt = obj.get("next_speaker") or {}
    inst = obj.get("instruction_or_question") or {}

    sat_ans = sat.get("answer")
    sat_rsn = str(sat.get("reason") or "").strip()
    loop_ans = loop.get("answer")
    loop_rsn = str(loop.get("reason") or "").strip()
    prog_ans = prog.get("answer")
    prog_rsn = str(prog.get("reason") or "").strip()
    nxt_ans = str(nxt.get("answer") or "").strip()
    nxt_rsn = str(nxt.get("reason") or "").strip()
    inst_ans = str(inst.get("answer") or "").strip()

    status = f"Ledger update: satisfied={sat_ans}, in_loop={loop_ans}, progress={prog_ans}."
    parts.append(status)
    if sat_rsn:
        parts.append(f"Status: {sat_rsn}")
    if loop_ans is True and loop_rsn:
        parts.append(f"Loop: {loop_rsn}")
    if prog_ans is False and prog_rsn:
        parts.append(f"Stall: {prog_rsn}")
    if nxt_ans:
        parts.append(f"Next speaker: {nxt_ans}" + (f" ({nxt_rsn})" if nxt_rsn else ""))
    if inst_ans:
        parts.append(f"Instruction: {inst_ans}")
    return "\n".join(parts)


def transform_wwhc_l4(raw_rows: list[dict[str, Any]], *, compact_ledger: bool) -> tuple[list[dict[str, Any]], list[list[int]]]:
    out_rows: list[dict[str, Any]] = []
    orig_maps: list[list[int]] = []
    for r in raw_rows:
        kept_steps = []
        kept_mask = []
        omap: list[int] = []
        for i, (st, m) in enumerate(zip(r["steps"], r["scoreable_mask"])):
            if bool(m) and is_filler_step(st):
                continue
            nst = dict(st)
            crole = strict_canonical_role(nst.get("agent") or nst.get("canonical_agent") or "Agent")
            nst["agent"] = crole
            nst["canonical_agent"] = crole
            body = normalize_ws_content(crole, nst.get("content") or "")
            if compact_ledger:
                body = compact_updated_ledger(body)
            nst["content"] = body
            nst["index"] = len(kept_steps)
            kept_steps.append(nst)
            kept_mask.append(bool(m))
            omap.append(i)
        nr = dict(r)
        nr["steps"] = kept_steps
        nr["scoreable_mask"] = kept_mask
        nr["n_steps"] = len(kept_steps)
        nr["n_scoreable"] = sum(1 for x in kept_mask if x)
        inv = {orig_i: new_i for new_i, orig_i in enumerate(omap)}
        nr["target_steps"] = [inv[t] for t in r["target_steps"] if t in inv]
        out_rows.append(nr)
        orig_maps.append(omap)
    return out_rows, orig_maps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    model_cfg = yaml.safe_load(Path("setup/model/qwen35_9b_lora_longctx_v1.yaml").read_text(encoding="utf-8"))
    model_path = str(model_cfg["model_path"])
    patch_triton_hopper_workaround()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    enc_kw = dict(
        max_seq_len=int(model_cfg["eval_max_seq_len"]),
        obs_max_tokens=int(model_cfg["step_truncation"]["obs_max_tokens"]),
        reason_max_tokens=int(model_cfg["step_truncation"]["reason_max_tokens"]),
        head_ratio=float(model_cfg["step_truncation"]["head_ratio"]),
        drop_leading_user_step=True,
        drop_final_answer_turn=False,
        use_canonical_agents=True,
        strip_terminate=True,
        append_eos=False,
    )

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, trust_remote_code=True)
    if hasattr(model, "lm_head"):
        model.lm_head = torch.nn.Identity()
    model.config.use_cache = False
    lora_cfg = model_cfg["lora"]
    adapter_name = "c009_agentic_mil"
    inject_lora(
        model,
        target_modules=list(lora_cfg["target_modules"]),
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
        adapter_names=[adapter_name],
    )
    set_active_adapter(model, adapter_name, trainable=False)
    model.to(device)
    head = StepValueHead(_get_hidden_size(model), init_bias=0.0).to(device)
    load_c009_ckpt(model, head, None, adapter_name, args.ckpt)
    model.eval()
    head.eval()

    raw_rows = [json.loads(l) for l in EVAL_WW.open(encoding="utf-8") if l.strip()]
    results: dict[str, Any] = {"label": args.label, "ckpt": str(args.ckpt)}

    for lv, compact in (("L3_norm_format", False), ("L4_compact_ledger", True)):
        t_rows, omaps = transform_wwhc_l4(raw_rows, compact_ledger=compact)
        enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in t_rows]
        seq_lens = [len(e.input_ids) for e in enc]
        n_trunc = sum(int(e.truncated) for e in enc)
        scored = score_encoded_split(
            model,
            head,
            None,
            t_rows,
            enc,
            device,
            pooling_mode="last_token",
            objective="sym_botk_mean",
            kappa=1.0,
            topk=3,
            desc=f"{args.label}:{lv}",
        )
        m = score_readouts_orig(raw_rows, scored, omaps, target_key="target_steps")
        # Slice by len <= 20, 21-50, >50!
        slices = {}
        for sname, lo, hi in (("len<=20", 0, 20), ("len21-50", 21, 50), ("len>50", 51, 999)):
            sub_idx = [k for k, r in enumerate(raw_rows) if lo <= len(r["steps"]) <= hi]
            sm = score_readouts_orig(
                [raw_rows[k] for k in sub_idx],
                [scored[k] for k in sub_idx],
                [omaps[k] for k in sub_idx],
                target_key="target_steps",
            )
            slices[sname] = {rn: sm[rn]["top1"] for rn in ("neg_logit", "prob_drop", "prob_drop_med0", "logit_drop")}
        results[lv] = {
            "seq_len_med": float(np.median(seq_lens)),
            "seq_len_p90": float(np.percentile(seq_lens, 90)),
            "seq_len_max": int(max(seq_lens)),
            "n_truncated": int(n_trunc),
            "metrics": m,
            "by_len": slices,
        }
        print(
            f"\n[{args.label} | {lv}] toks med={np.median(seq_lens):.0f} p90={np.percentile(seq_lens,90):.0f} trunc={n_trunc}/58\n"
            f"  ALL (n=58): nl={m['neg_logit']['top1']:.3f} pd={m['prob_drop']['top1']:.3f} pd0={m['prob_drop_med0']['top1']:.3f} ld={m['logit_drop']['top1']:.3f} (T3={m['logit_drop']['top3']:.3f} T5={m['logit_drop']['top5']:.3f} w1={m['logit_drop']['w1']:.3f})\n"
            f"  by_len ld : <=20={slices['len<=20']['logit_drop']:.3f} | 21-50={slices['len21-50']['logit_drop']:.3f} | >50={slices['len>50']['logit_drop']:.3f}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
