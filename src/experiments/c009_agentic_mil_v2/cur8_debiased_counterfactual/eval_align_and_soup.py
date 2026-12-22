"""Zero-retraining evaluation of:
(1) L3_norm_format + L3_te_clean (lossless deduplication & natural rendering of TE-M1 ToolCalls/ToolLogs JSON)
    on Exp 12 (cur8) arms and cur5/cur6 anchors across WW-HC, TE-M1 (GAIA+AB), and MP-Bench;
(2) Linear LoRA+head Model Soups (within-run epoch soups & cross-curation soups from identical C005 M3 init)
    targeting one unified checkpoint + one unified readout across all three benchmarks.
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
    EVAL_DIR,
    SPLITS,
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


def _render_single_toolcall(fn_name: str, args_obj: dict[str, Any]) -> str:
    rsn = str(args_obj.get("reasoning") or "").strip()
    suffix = f" ({rsn})" if rsn else ""
    fn = fn_name.lower()
    if fn == "web_search":
        q = str(args_obj.get("query") or "").strip()
        return f"I typed '{q}' into the browser search bar.{suffix}"
    if fn == "click":
        tid = args_obj.get("target_id", "")
        return f"I clicked element {tid}.{suffix}"
    if fn == "scroll_down":
        return f"I scrolled down one page in the browser.{suffix}"
    if fn == "scroll_up":
        return f"I scrolled up one page in the browser.{suffix}"
    if fn == "visit_url":
        u = str(args_obj.get("url") or "").strip()
        return f"I visited the URL '{u}'.{suffix}"
    if fn == "input_text":
        txt = str(args_obj.get("text") or args_obj.get("input_text") or "").strip()
        fid = args_obj.get("input_field_id", "")
        return f"I typed '{txt}' into input field {fid}.{suffix}"
    if fn == "open_path":
        p = str(args_obj.get("path") or "").strip()
        return f"I opened the file '{p}'.{suffix}"
    if fn == "summarize_page":
        return f"I summarized the current webpage.{suffix}"
    if fn == "answer_question":
        q = str(args_obj.get("question") or "").strip()
        return f"I answered the question '{q}' from the current page.{suffix}"
    if fn == "find_on_page_ctrl_f":
        s = str(args_obj.get("search_string") or "").strip()
        return f"I searched the page for '{s}'.{suffix}"
    if fn == "history_back":
        return f"I went back one page in the browser.{suffix}"
    if fn == "hover":
        tid = args_obj.get("target_id", "")
        return f"I hovered over element {tid}.{suffix}"
    return f"I executed {fn_name}({json.dumps(args_obj, ensure_ascii=False)})."


def normalize_te_toolcalls(content: str) -> str:
    """Losslessly deduplicate & render TE-M1 ToolCalls/ToolLogs OpenAI JSON into natural trajectories-v2 browser prose."""
    txt = str(content or "").strip()
    if "ToolCalls:" not in txt:
        return txt

    # Split ToolCalls JSON array and optional ToolLogs tail
    m_tc = re.search(r"ToolCalls:\s*(\[.*?\])(?:\s*ToolLogs:|$)", txt, flags=re.S)
    if not m_tc:
        return txt
    try:
        calls = json.loads(m_tc.group(1))
    except Exception:
        return txt
    if not isinstance(calls, list) or not calls:
        return txt

    rendered: list[str] = []
    for c in calls:
        fn_block = (c or {}).get("function") if isinstance(c, dict) else None
        if not isinstance(fn_block, dict):
            continue
        fn_name = str(fn_block.get("name") or "")
        raw_args = fn_block.get("arguments") or "{}"
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        rendered.append(_render_single_toolcall(fn_name, args_obj))

    if not rendered:
        return txt

    # Keep any non-duplicate trailing text after ToolLogs (if ToolLogs isn't just a verbatim echo of ToolCalls)
    prefix = txt[: m_tc.start()].strip()
    parts = ([prefix] if prefix else []) + rendered
    return "\n".join(parts)


def transform_split_aligned(
    split_name: str,
    raw_rows: list[dict[str, Any]],
    *,
    level: str,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Levels: L0_raw, L3_norm_format, L3_te_clean."""
    out_rows: list[dict[str, Any]] = []
    orig_maps: list[list[int]] = []
    for r in raw_rows:
        kept_steps = []
        kept_mask = []
        omap: list[int] = []
        for i, (st, m) in enumerate(zip(r["steps"], r["scoreable_mask"])):
            if level != "L0_raw" and split_name == "who_and_when_hc" and bool(m) and is_filler_step(st):
                continue
            nst = dict(st)
            if level != "L0_raw":
                crole = strict_canonical_role(nst.get("agent") or nst.get("canonical_agent") or "Agent")
                nst["agent"] = crole
                nst["canonical_agent"] = crole
                body = normalize_ws_content(crole, nst.get("content") or "")
                if level == "L3_te_clean" and split_name.startswith("traceelephant"):
                    body = normalize_te_toolcalls(body)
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


def average_c009_checkpoints(ckpt_paths: list[Path], weights: list[float] | None = None) -> dict[str, Any]:
    """Linearly average LoRA adapter + StepValueHead weights from C009 checkpoints sharing the same init."""
    assert len(ckpt_paths) >= 1
    if weights is None:
        w = [1.0 / len(ckpt_paths)] * len(ckpt_paths)
    else:
        s = float(sum(weights))
        w = [float(x) / s for x in weights]
    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    out: dict[str, Any] = {}
    for top_k in loaded[0].keys():
        v0 = loaded[0][top_k]
        if isinstance(v0, dict) and v0 and all(isinstance(t, torch.Tensor) for t in v0.values()):
            avg_sd: dict[str, torch.Tensor] = {}
            for k in v0.keys():
                acc = torch.zeros_like(v0[k], dtype=torch.float32)
                for wi, ld in zip(w, loaded):
                    acc.add_(ld[top_k][k].to(torch.float32), alpha=wi)
                avg_sd[k] = acc.to(v0[k].dtype)
            out[top_k] = avg_sd
        else:
            out[top_k] = v0
    return out


def eval_checkpoint_state(
    model: torch.nn.Module,
    head: StepValueHead,
    tok: Any,
    enc_kw: dict[str, Any],
    raw_splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    *,
    label: str,
    levels: list[str],
) -> dict[str, Any]:
    res: dict[str, Any] = {"label": label, "levels": {}}
    for lv in levels:
        lv_out: dict[str, Any] = {}
        te_gaia_raw = te_ab_raw = te_gaia_sc = te_ab_sc = te_gaia_om = te_ab_om = None
        for sp in SPLITS:
            t_rows, omaps = transform_split_aligned(sp, raw_splits[sp], level=lv)
            enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in t_rows]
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
                desc=f"{label}:{lv}:{sp}",
            )
            if sp == "mp_bench_m1_gaia":
                lv_out["mp_bench_maj2"] = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps_maj2")
                lv_out["mp_bench_union"] = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps_union")
            else:
                lv_out[sp] = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps")
            if sp == "traceelephant_m1_gaia":
                te_gaia_raw, te_gaia_sc, te_gaia_om = raw_splits[sp], scored, omaps
            elif sp == "traceelephant_m1_ab":
                te_ab_raw, te_ab_sc, te_ab_om = raw_splits[sp], scored, omaps
        if te_gaia_raw is not None and te_ab_raw is not None:
            lv_out["traceelephant_m1_pooled"] = score_readouts_orig(
                te_gaia_raw + te_ab_raw,
                te_gaia_sc + te_ab_sc,
                te_gaia_om + te_ab_om,
                target_key="target_steps",
            )
        res["levels"][lv] = lv_out
        ww = lv_out["who_and_when_hc"]
        te = lv_out["traceelephant_m1_pooled"]
        mp = lv_out["mp_bench_maj2"]
        print(
            f"[{label} | {lv}] "
            f"WW nl/pd0/ld={ww['neg_logit']['top1']:.3f}/{ww['prob_drop_med0']['top1']:.3f}/{ww['logit_drop']['top1']:.3f}(T5={ww['logit_drop']['top5']:.3f}) | "
            f"TE nl/pd0/ld={te['neg_logit']['top1']:.3f}/{te['prob_drop_med0']['top1']:.3f}/{te['logit_drop']['top1']:.3f} | "
            f"MP2 nl/pd0/ld={mp['neg_logit']['top1']:.3f}/{mp['prob_drop_med0']['top1']:.3f}/{mp['logit_drop']['top1']:.3f}",
            flush=True,
        )
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cur8_and_anchors", "soups"), required=True)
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
    base8 = Path("assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual")
    c5 = Path("assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_botk_mean_k3_prefix_bt025/checkpoints")
    c6 = Path("assets/experiments/c009_agentic_mil_v2/mil_4knob_push/cur6_uniq_k3_prefbt/checkpoints")

    all_out: dict[str, Any] = {}
    if args.mode == "cur8_and_anchors":
        jobs = [
            ("cur8_ctrl_ep2", base8 / "cur8_k3_prefbt025_ctrl/checkpoints/ckpt_ep2.pt"),
            ("cur8_intbt_bv", base8 / "cur8_k3_intbt050/checkpoints/ckpt_best_val.pt"),
            ("cur8_intbt_l2_ep3", base8 / "cur8_k3_intbt050_l2/checkpoints/ckpt_ep3.pt"),
            ("cur8_led25_ep2", base8 / "cur8_ledger25_k3_intbt050/checkpoints/ckpt_ep2.pt"),
            ("cur5_prefbt_ep1", c5 / "ckpt_ep1.pt"),
            ("cur5_prefbt_ep3", c5 / "ckpt_ep3.pt"),
            ("cur6_uniq_ep3", c6 / "ckpt_ep3.pt"),
        ]
        for label, ckpt in jobs:
            load_c009_ckpt(model, head, None, adapter_name, ckpt)
            all_out[label] = eval_checkpoint_state(
                model, head, tok, enc_kw, raw_splits, device, label=label, levels=["L3_norm_format", "L3_te_clean"]
            )
    else:
        tmp_ckpt = args.out.parent / ".tmp_soup_ckpt.pt"
        soup_specs = [
            ("soup_cur5_ep123", [c5 / "ckpt_ep1.pt", c5 / "ckpt_ep2.pt", c5 / "ckpt_ep3.pt"], None),
            ("soup_cur5_ep13", [c5 / "ckpt_ep1.pt", c5 / "ckpt_ep3.pt"], None),
            ("soup_cur8_intbt_ep123", [base8 / "cur8_k3_intbt050/checkpoints/ckpt_ep1.pt", base8 / "cur8_k3_intbt050/checkpoints/ckpt_ep2.pt", base8 / "cur8_k3_intbt050/checkpoints/ckpt_ep3.pt"], None),
            ("soup_cur5ep3_cur6ep3", [c5 / "ckpt_ep3.pt", c6 / "ckpt_ep3.pt"], None),
            ("soup_cur5ep3_cur8bv", [c5 / "ckpt_ep3.pt", base8 / "cur8_k3_intbt050/checkpoints/ckpt_best_val.pt"], None),
            ("soup_3way_c5_c6_c8", [c5 / "ckpt_ep3.pt", c6 / "ckpt_ep3.pt", base8 / "cur8_k3_intbt050/checkpoints/ckpt_best_val.pt"], None),
        ]
        for label, paths, wts in soup_specs:
            avg = average_c009_checkpoints(paths, wts)
            torch.save(avg, tmp_ckpt)
            load_c009_ckpt(model, head, None, adapter_name, tmp_ckpt)
            all_out[label] = eval_checkpoint_state(
                model, head, tok, enc_kw, raw_splits, device, label=label, levels=["L0_raw", "L3_norm_format", "L3_te_clean"]
            )
        if tmp_ckpt.exists():
            tmp_ckpt.unlink()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
