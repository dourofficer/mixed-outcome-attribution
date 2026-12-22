"""Canonical 3-benchmark Magentic-One v0.4 alignment evaluator for C009 Exp 14 & anchor comparisons,
plus a fast 2-minute WW-HC sub-ablation isolating L3 vs warning/footer/init_plan stripping.

Inputs
    --mode   'wwhc_ablate' | 'anchors_canonical' | 'exp14_canonical'
    --out    output JSON path

Outputs
    JSON containing exact Top-1/Top-3/Top-5/Within-1 for neg_logit, prob_drop, prob_drop_med0, logit_drop
    across WW-HC, TE-M1 (GAIA, AB, Pooled), and MP-Bench (maj>=2, union).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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
from src.utils.magentic_align import score_mpbench_rigorous, score_readouts_orig, transform_split_m1_v04
from src.utils.mil_train_eval import patch_triton_hopper_workaround
from src.utils.step_value_lora import StepValueHead


EVAL_DIR = Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval")
SPLITS = ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia")


def _load_model_and_tok() -> tuple[Any, Any, Any, dict[str, Any], str, torch.device]:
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
    return model, head, tok, enc_kw, adapter_name, device


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("wwhc_ablate", "anchors_canonical", "exp14_canonical"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of Exp 14 arms")
    args = ap.parse_args()

    model, head, tok, enc_kw, adapter_name, device = _load_model_and_tok()
    raw_splits = {sp: [json.loads(l) for l in (EVAL_DIR / f"{sp}.jsonl").open(encoding="utf-8") if l.strip()] for sp in SPLITS}

    b13 = Path("assets/experiments/c009_agentic_mil_v2/engineering_refinements_v1")
    b14 = Path("assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1")
    c5 = Path("assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_botk_mean_k3_prefix_bt025/checkpoints")
    c6 = Path("assets/experiments/c009_agentic_mil_v2/mil_4knob_push/cur6_uniq_k3_prefbt/checkpoints")
    c8 = Path("assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual")

    if args.mode == "wwhc_ablate":
        jobs = [
            ("cur5_prefbt_ep3", c5 / "ckpt_ep3.pt", "last_token"),
            ("cur6_uniq_ep3", c6 / "ckpt_ep3.pt", "last_token"),
            ("cur8_intbt_bv", c8 / "cur8_k3_intbt050/checkpoints/ckpt_best_val.pt", "last_token"),
            ("cur9_actlast_ep2", b13 / "cur9_actlast_prefbt025/checkpoints/ckpt_ep2.pt", "action_plus_step_last"),
        ]
        variants = [
            ("L3_exact", dict(strip_wwhc_warnings=False, strip_wwhc_footers=False, strip_wwhc_init_plan=False)),
            ("L3_plus_footers", dict(strip_wwhc_warnings=False, strip_wwhc_footers=True, strip_wwhc_init_plan=False)),
            ("L3_plus_warnings", dict(strip_wwhc_warnings=True, strip_wwhc_footers=False, strip_wwhc_init_plan=False)),
            ("L3_plus_all", dict(strip_wwhc_warnings=True, strip_wwhc_footers=True, strip_wwhc_init_plan=True)),
        ]
        out: dict[str, Any] = {}
        for label, ckpt, pmode in jobs:
            if not ckpt.exists():
                continue
            load_c009_ckpt(model, head, None, adapter_name, ckpt)
            out[label] = {}
            for vname, vkw in variants:
                t_rows, omaps = transform_split_m1_v04("who_and_when_hc", raw_splits["who_and_when_hc"], level="L4_m1_v04", **vkw)
                enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in t_rows]
                scored = score_encoded_split(
                    model, head, None, t_rows, enc, device,
                    pooling_mode=pmode, objective="sym_botk_mean", kappa=1.0, topk=3, desc=f"{label}:{vname}",
                )
                m = score_readouts_orig(raw_splits["who_and_when_hc"], scored, omaps, target_key="target_steps")
                out[label][vname] = m
                print(
                    f"[WW-Ablate | {label} | {vname}] nl/pd0/ld="
                    f"{m['neg_logit']['top1']:.3f}/{m['prob_drop_med0']['top1']:.3f}/{m['logit_drop']['top1']:.3f} "
                    f"(T5={m['logit_drop']['top5']:.3f})",
                    flush=True,
                )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return 0

    if args.mode == "anchors_canonical":
        jobs = [
            ("cur5_prefbt_ep1", c5 / "ckpt_ep1.pt", "last_token"),
            ("cur5_prefbt_ep3", c5 / "ckpt_ep3.pt", "last_token"),
            ("cur6_uniq_ep3", c6 / "ckpt_ep3.pt", "last_token"),
            ("cur8_intbt_bv", c8 / "cur8_k3_intbt050/checkpoints/ckpt_best_val.pt", "last_token"),
            ("cur9_actlast_ep1", b13 / "cur9_actlast_prefbt025/checkpoints/ckpt_ep1.pt", "action_plus_step_last"),
            ("cur9_actlast_ep2", b13 / "cur9_actlast_prefbt025/checkpoints/ckpt_ep2.pt", "action_plus_step_last"),
            ("cur9_actlast_bv", b13 / "cur9_actlast_prefbt025/checkpoints/ckpt_best_val.pt", "action_plus_step_last"),
        ]
    else:
        jobs = []
        default_arms = (
            "cur10_actlast_intbt025",
            "cur6_actlast_intbt025",
            "cur5_actlast_prefbt025",
            "cur5clean_actlast_prefbt025",
        )
        arm_list = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(default_arms)
        for arm in arm_list:
            for ck in ("ckpt_ep1", "ckpt_best_val", "ckpt_ep2", "ckpt_ep3"):
                p = b14 / arm / "checkpoints" / f"{ck}.pt"
                if p.exists():
                    jobs.append((f"{arm}__{ck}", p, "action_plus_step_last"))

    all_out: dict[str, Any] = {}
    for label, ckpt, pmode in jobs:
        if not ckpt.exists():
            print(f"[SKIP] missing {ckpt}", flush=True)
            continue
        load_c009_ckpt(model, head, None, adapter_name, ckpt)
        res = {"label": label, "ckpt": str(ckpt), "pooling_mode": pmode, "levels": {}}
        for lv in ("L0_raw", "L4_m1_v04"):
            lv_out: dict[str, Any] = {}
            tg_r = ta_r = tg_s = ta_s = tg_o = ta_o = None
            for sp in SPLITS:
                t_rows, omaps = transform_split_m1_v04(sp, raw_splits[sp], level=lv, fix_te_role=True)
                enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in t_rows]
                scored = score_encoded_split(
                    model, head, None, t_rows, enc, device,
                    pooling_mode=pmode, objective="sym_botk_mean", kappa=1.0, topk=3, desc=f"{label}:{lv}:{sp}",
                )
                if sp == "mp_bench_m1_gaia":
                    lv_out["mp_bench_maj2"] = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps_maj2")
                    lv_out["mp_bench_union"] = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps_union")
                    lv_out["mp_bench_rigorous"] = score_mpbench_rigorous(raw_splits[sp], scored, omaps)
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
            mean_pd0 = (ww["prob_drop_med0"]["top1"] + te["prob_drop_med0"]["top1"] + mp["prob_drop_med0"]["top1"]) / 3.0
            mean_ld = (ww["logit_drop"]["top1"] + te["logit_drop"]["top1"] + mp["logit_drop"]["top1"]) / 3.0
            print(
                f"[{label} | {lv}] "
                f"WW nl/pd0/ld={ww['neg_logit']['top1']:.3f}/{ww['prob_drop_med0']['top1']:.3f}/{ww['logit_drop']['top1']:.3f} | "
                f"TE nl/pd0/ld={te['neg_logit']['top1']:.3f}/{te['prob_drop_med0']['top1']:.3f}/{te['logit_drop']['top1']:.3f} | "
                f"MP2 nl/pd0/ld={mp['neg_logit']['top1']:.3f}/{mp['prob_drop_med0']['top1']:.3f}/{mp['logit_drop']['top1']:.3f} | "
                f"3-Mean pd0={mean_pd0:.3f} ld={mean_ld:.3f}",
                flush=True,
            )
        all_out[label] = res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
