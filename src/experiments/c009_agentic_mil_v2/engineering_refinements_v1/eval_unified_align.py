"""Unified Magentic-One v0.4 framework-version alignment evaluator across ALL THREE benchmarks
(WW-HC, TE-M1 GAIA+AB, MP-Bench) — strictly fixing versioned framework/harness artifacts while preserving
exact original step indices and zero label/oracle leakage.

Benchmarks & Version Artifacts Normalized (against trajectories-v2 magentic_one_te_v5):
  - Universal: strip AutoGenBench harness footers ('SCENARIO.PY COMPLETE !#!# ... RUN.SH COMPLETE !#!#'),
               strip AutoGen v0.2 Python UserWarning tracebacks ('/usr/local/lib/.../autogen_magentic_one/... UserWarning: ...'),
               canonicalize role names (Assistant->Coder, Orchestrator (...)->Orchestrator, MagenticOneOrchestrator->Orchestrator)
  - WW-HC:     pre-strip 'Next speaker ...' & 'Orchestrator (termination condition)' filler steps (n=58 unchanged),
               strip 'Initial plan:' prefix, normalize v0.2 WebSurfer screenshot/search-bar boilerplate
  - TE-M1:     losslessly deduplicate & render verbatim-duplicated ToolCalls/ToolLogs JSON (830 steps) into v0.4 browser prose,
               unwrap raw progress-ledger JSON {'instruction_or_question': {'answer': ..., 'reason': ...}} (1,225 steps)
               into clean v0.4 Orchestrator instruction prose (ablating keep_role vs fix_role=Orchestrator)
  - MP-Bench:  strip harness footers (100 steps), Assistant->Coder (100 steps), normalize 'FINAL ANSWER:' -> '## ANSWER' (84 steps)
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

from src.utils.agentic_mil_engine import (
    _get_hidden_size,
    load_c009_ckpt,
    score_encoded_split,
)
from src.utils.agentic_v2 import format_and_encode_agentic_v2
from src.utils.gen_ab_lora import inject_lora, set_active_adapter
from src.utils.mil_train_eval import patch_triton_hopper_workaround
from src.utils.step_value_lora import StepValueHead


EVAL_DIR = Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval")
SPLITS = ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia")

HARNESS_FOOTER_RE = re.compile(
    r"(?:\n|^)\s*(?:SCENARIO\.PY\s+COMPLETE|SCENARIO\.PY\s+RUNTIME:|RUN\.SH\s+COMPLETE)[^\n]*!#!#[^\n]*",
    re.IGNORECASE,
)
PYTHON_WARN_RE = re.compile(
    r"(?:\n|^)\s*/usr/local/lib/python[^\n]*autogen_magentic_one[^\n]*UserWarning:[^\n]*(?:\n\s*response\s*=\s*await[^\n]*)?",
    re.IGNORECASE,
)


def is_wwhc_filler(step: dict[str, Any]) -> bool:
    txt = str(step.get("content") or "").strip()
    ag = str(step.get("agent") or "").lower()
    return (txt.startswith("Next speaker ") and len(txt) < 80) or ("termination condition" in ag)


def canonical_role(ag: str) -> str:
    s = str(ag or "").strip()
    sl = s.lower()
    if "orchestrator" in sl or "verification_expert" in sl:
        return "Orchestrator"
    if "websurfer" in sl or "web_surfer" in sl:
        return "WebSurfer"
    if "filesurfer" in sl or "file_surfer" in sl:
        return "FileSurfer"
    if "assistant" in sl or "coder" in sl:
        return "Coder"
    if "terminal" in sl or "executor" in sl:
        return "ComputerTerminal"
    if sl in ("human", "user"):
        return "User"
    return s


def strip_harness_and_warnings(text: str) -> str:
    t = HARNESS_FOOTER_RE.sub("", str(text or ""))
    t = PYTHON_WARN_RE.sub("", t)
    return t.strip()


def normalize_wwhc_text(role: str, text: str) -> str:
    t = strip_harness_and_warnings(text)
    if role == "Orchestrator" and t.startswith("Initial plan:"):
        t = t[len("Initial plan:") :].lstrip()
    if role == "WebSurfer":
        t = t.replace("into '0 characters out of 2000'.", "into the browser search bar.")
        t = re.sub(
            r"\.\s+Here is a screenshot of\s+",
            ".\n\nThe web browser is open to the page ",
            t,
            count=1,
        )
        t = re.sub(r"^Here is a screenshot of\s+", "The web browser is open to the page ", t)
    return t


def _render_toolcall(fn_name: str, args_obj: dict[str, Any]) -> str:
    rsn = str(args_obj.get("reasoning") or "").strip()
    suffix = f" ({rsn})" if rsn else ""
    fn = fn_name.lower()
    if fn == "web_search":
        return f"I typed '{str(args_obj.get('query') or '').strip()}' into the browser search bar.{suffix}"
    if fn == "click":
        return f"I clicked element {args_obj.get('target_id', '')}.{suffix}"
    if fn == "scroll_down":
        return f"I scrolled down one page in the browser.{suffix}"
    if fn == "scroll_up":
        return f"I scrolled up one page in the browser.{suffix}"
    if fn == "visit_url":
        return f"I visited the URL '{str(args_obj.get('url') or '').strip()}'.{suffix}"
    if fn == "input_text":
        txt = str(args_obj.get("text") or args_obj.get("input_text") or "").strip()
        return f"I typed '{txt}' into input field {args_obj.get('input_field_id', '')}.{suffix}"
    if fn == "open_path":
        return f"I opened the file '{str(args_obj.get('path') or '').strip()}'.{suffix}"
    if fn == "summarize_page":
        return f"I summarized the current webpage.{suffix}"
    if fn == "answer_question":
        return f"I answered the question '{str(args_obj.get('question') or '').strip()}' from the current page.{suffix}"
    if fn == "find_on_page_ctrl_f":
        return f"I searched the page for '{str(args_obj.get('search_string') or '').strip()}'.{suffix}"
    if fn == "history_back":
        return f"I went back one page in the browser.{suffix}"
    if fn == "hover":
        return f"I hovered over element {args_obj.get('target_id', '')}.{suffix}"
    return f"I executed {fn_name}({json.dumps(args_obj, ensure_ascii=False)})."


def normalize_te_toolcalls(text: str) -> str:
    txt = str(text or "").strip()
    if "ToolCalls:" not in txt:
        return txt
    m_tc = re.search(r"ToolCalls:\s*(\[.*?\])(?:\s*ToolLogs:|$)", txt, flags=re.S)
    if not m_tc:
        return txt
    try:
        calls = json.loads(m_tc.group(1))
    except Exception:
        return txt
    if not isinstance(calls, list) or not calls:
        return txt
    rendered = []
    for c in calls:
        fb = (c or {}).get("function") if isinstance(c, dict) else None
        if not isinstance(fb, dict):
            continue
        raw_args = fb.get("arguments") or "{}"
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        rendered.append(_render_toolcall(str(fb.get("name") or ""), args_obj))
    if not rendered:
        return txt
    prefix = txt[: m_tc.start()].strip()
    return "\n".join(([prefix] if prefix else []) + rendered)


def unwrap_te_instruction_json(text: str) -> tuple[str, bool]:
    """Unwrap TraceElephant's raw progress-ledger JSON {'instruction_or_question': {'answer': ..., 'reason': ...}}
    into v0.4 MagenticOneOrchestrator natural instruction prose. Returns (new_text, was_unwrapped)."""
    txt = str(text or "").strip()
    if not txt.startswith("{") or "instruction_or_question" not in txt[:160]:
        return txt, False
    try:
        obj = json.loads(txt)
    except Exception:
        return txt, False
    if not isinstance(obj, dict):
        return txt, False
    iq = obj.get("instruction_or_question")
    if not isinstance(iq, dict):
        return txt, False
    ans = str(iq.get("answer") or "").strip()
    if not ans:
        return txt, False
    return ans, True


def normalize_mpbench_text(role: str, text: str) -> str:
    t = strip_harness_and_warnings(text)
    if role == "Orchestrator" and t.startswith("FINAL ANSWER:"):
        t = "## ANSWER " + t[len("FINAL ANSWER:") :].lstrip()
    return t


def transform_split_unified(
    split_name: str,
    raw_rows: list[dict[str, Any]],
    *,
    level: str,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Levels:
      - L0_raw: untouched
      - L4_unified_keep_te_role: all Magentic-One v0.4 framework fixes across all 3 benchmarks (keeping TE raw roles)
      - L4_unified_fix_te_role:  same + fix TE misattributed Orchestrator role on unwrapped instruction_or_question JSON
    """
    out_rows: list[dict[str, Any]] = []
    orig_maps: list[list[int]] = []
    for r in raw_rows:
        kept_steps = []
        kept_mask = []
        omap: list[int] = []
        for i, (st, m) in enumerate(zip(r["steps"], r["scoreable_mask"])):
            if level != "L0_raw" and split_name == "who_and_when_hc" and bool(m) and is_wwhc_filler(st):
                continue
            nst = dict(st)
            if level != "L0_raw":
                crole = canonical_role(nst.get("agent") or nst.get("canonical_agent") or "Agent")
                body = str(nst.get("content") or "")
                if split_name == "who_and_when_hc":
                    body = normalize_wwhc_text(crole, body)
                elif split_name.startswith("traceelephant"):
                    body = strip_harness_and_warnings(body)
                    body = normalize_te_toolcalls(body)
                    body, unwrapped = unwrap_te_instruction_json(body)
                    if unwrapped and level == "L4_unified_fix_te_role":
                        crole = "Orchestrator"
                elif split_name == "mp_bench_m1_gaia":
                    body = normalize_mpbench_text(crole, body)
                nst["agent"] = crole
                nst["canonical_agent"] = crole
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
        for tk in ("target_steps", "target_steps_maj2", "target_steps_union"):
            if tk in r and isinstance(r[tk], list):
                nr[tk] = [inv[t] for t in r[tk] if t in inv]
        out_rows.append(nr)
        orig_maps.append(omap)
    return out_rows, orig_maps


def score_readouts_orig(
    raw_rows: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
    orig_maps: list[list[int]],
    *,
    target_key: str = "target_steps",
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for rn in ("neg_logit", "prob_drop", "prob_drop_med0", "logit_drop"):
        t1 = t3 = t5 = w1 = n = 0
        for rr, sr, omap in zip(raw_rows, scored_rows, orig_maps):
            gts = set(int(x) for x in (rr.get(target_key) or []))
            if not gts:
                continue
            n += 1
            z = sr["step_logits"]
            idx = [j for j, m in enumerate(sr["scoreable_mask"]) if m]
            if not idx:
                continue
            zv = np.array([float(z[j]) for j in idx], dtype=float)
            pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
            if rn == "neg_logit":
                sc = -zv
            elif rn == "prob_drop":
                sc = np.empty_like(pv)
                sc[0] = 1.0 - pv[0]
                if len(pv) > 1:
                    sc[1:] = pv[:-1] - pv[1:]
            elif rn == "prob_drop_med0":
                sc = np.empty_like(pv)
                sc[0] = float(np.median(pv)) - pv[0]
                if len(pv) > 1:
                    sc[1:] = pv[:-1] - pv[1:]
            else:
                sc = np.empty_like(zv)
                sc[0] = -zv[0]
                if len(zv) > 1:
                    sc[1:] = zv[:-1] - zv[1:]
            order = [omap[idx[k]] for k in np.argsort(-sc, kind="stable")]
            t1 += int(order[0] in gts)
            t3 += int(any(p in gts for p in order[:3]))
            t5 += int(any(p in gts for p in order[:5]))
            w1 += int(any(abs(order[0] - g) <= 1 for g in gts))
        out[rn] = {
            "n": n,
            "top1": t1 / max(1, n),
            "top3": t3 / max(1, n),
            "top5": t5 / max(1, n),
            "w1": w1 / max(1, n),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=("exp13", "anchors"), required=True)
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
    model.eval()
    head.eval()

    raw_splits = {sp: [json.loads(l) for l in (EVAL_DIR / f"{sp}.jsonl").open(encoding="utf-8") if l.strip()] for sp in SPLITS}
    b13 = Path("assets/experiments/c009_agentic_mil_v2/engineering_refinements_v1")
    c5 = Path("assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_botk_mean_k3_prefix_bt025/checkpoints")
    c6 = Path("assets/experiments/c009_agentic_mil_v2/mil_4knob_push/cur6_uniq_k3_prefbt/checkpoints")
    c8 = Path("assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual")

    if args.batch == "exp13":
        jobs = [
            ("cur9_actlast_ep1", b13 / "cur9_actlast_prefbt025/checkpoints/ckpt_ep1.pt", "action_plus_step_last"),
            ("cur9_actlast_ep2", b13 / "cur9_actlast_prefbt025/checkpoints/ckpt_ep2.pt", "action_plus_step_last"),
            ("cur9_actlast_bv", b13 / "cur9_actlast_prefbt025/checkpoints/ckpt_best_val.pt", "action_plus_step_last"),
            ("cur9_last_bv", b13 / "cur9_last_prefbt025/checkpoints/ckpt_best_val.pt", "last_token"),
            ("cur9_last_ep2", b13 / "cur9_last_prefbt025/checkpoints/ckpt_ep2.pt", "last_token"),
            ("cur9_last_ep3", b13 / "cur9_last_prefbt025/checkpoints/ckpt_ep3.pt", "last_token"),
            ("cur9_actlast_maskterm_l2_bv", b13 / "cur9_actlast_maskterm_l2/checkpoints/ckpt_best_val.pt", "action_plus_step_last"),
        ]
    else:
        jobs = [
            ("cur5_prefbt_ep1", c5 / "ckpt_ep1.pt", "last_token"),
            ("cur5_prefbt_ep3", c5 / "ckpt_ep3.pt", "last_token"),
            ("cur6_uniq_ep3", c6 / "ckpt_ep3.pt", "last_token"),
            ("cur8_intbt_bv", c8 / "cur8_k3_intbt050/checkpoints/ckpt_best_val.pt", "last_token"),
            ("cur8_intbt_l2_ep3", c8 / "cur8_k3_intbt050_l2/checkpoints/ckpt_ep3.pt", "last_token"),
        ]

    levels = ["L4_unified_keep_te_role", "L4_unified_fix_te_role"]
    all_out: dict[str, Any] = {}
    for label, ckpt, pmode in jobs:
        if not ckpt.exists():
            print(f"[SKIP] missing {ckpt}", flush=True)
            continue
        load_c009_ckpt(model, head, None, adapter_name, ckpt)
        res = {"label": label, "ckpt": str(ckpt), "pooling_mode": pmode, "levels": {}}
        for lv in levels:
            lv_out: dict[str, Any] = {}
            tg_r = ta_r = tg_s = ta_s = tg_o = ta_o = None
            for sp in SPLITS:
                t_rows, omaps = transform_split_unified(sp, raw_splits[sp], level=lv)
                enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in t_rows]
                scored = score_encoded_split(
                    model, head, None, t_rows, enc, device,
                    pooling_mode=pmode, objective="sym_botk_mean", kappa=1.0, topk=3, desc=f"{label}:{lv}:{sp}",
                )
                if sp == "mp_bench_m1_gaia":
                    lv_out["mp_bench_maj2"] = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps_maj2")
                    lv_out["mp_bench_union"] = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps_union")
                else:
                    lv_out[sp] = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps")
                if sp == "traceelephant_m1_gaia":
                    tg_r, tg_s, tg_o = raw_splits[sp], scored, omaps
                elif sp == "traceelephant_m1_ab":
                    ta_r, ta_s, ta_o = raw_splits[sp], scored, omaps
            if tg_r is not None and ta_r is not None:
                lv_out["traceelephant_m1_pooled"] = score_readouts_orig(
                    tg_r + ta_r, tg_s + ta_s, tg_o + ta_o, target_key="target_steps"
                )
            res["levels"][lv] = lv_out
            ww = lv_out["who_and_when_hc"]
            te = lv_out["traceelephant_m1_pooled"]
            mp = lv_out["mp_bench_maj2"]
            print(
                f"[{label} | {lv}] "
                f"WW nl/pd0/ld={ww['neg_logit']['top1']:.3f}/{ww['prob_drop_med0']['top1']:.3f}/{ww['logit_drop']['top1']:.3f}(T5={ww['logit_drop']['top5']:.3f}) | "
                f"TE nl/pd0/ld={te['neg_logit']['top1']:.3f}/{te['prob_drop_med0']['top1']:.3f}/{te['logit_drop']['top1']:.3f}(T5={te['logit_drop']['top5']:.3f}) | "
                f"MP2 nl/pd0/ld={mp['neg_logit']['top1']:.3f}/{mp['prob_drop_med0']['top1']:.3f}/{mp['logit_drop']['top1']:.3f}",
                flush=True,
            )
        all_out[label] = res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
