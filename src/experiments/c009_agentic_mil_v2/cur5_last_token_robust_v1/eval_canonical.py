"""Canonical 3-benchmark evaluator for C009 Exp 15 (cur5_last_token_robust_v1): scores Exp 15
arms + Exp 8 cur5 seed-1 + cur6_uniq anchor under L0_raw, L4_m1_v04_keep_te (optimal for last_token),
and L4_m1_v04_fix_te, including full rigorous MP-Bench metrics.

Inputs
    --out    output JSON path
    --arms   optional comma-separated subset of arms/anchors

Outputs
    JSON with L0_raw, L4_m1_v04_keep_te, and L4_m1_v04_fix_te metrics across WW-HC, TE-M1, and MP-Bench.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.agentic_mil_engine import _get_hidden_size, load_c009_ckpt, score_encoded_split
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
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of Exp 15 arms")
    args = ap.parse_args()

    model, head, tok, enc_kw, adapter_name, device = _load_model_and_tok()
    raw_splits = {
        sp: [json.loads(line) for line in (EVAL_DIR / f"{sp}.jsonl").open(encoding="utf-8") if line.strip()]
        for sp in SPLITS
    }

    b15 = Path("assets/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1")
    c5 = Path("assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_botk_mean_k3_prefix_bt025/checkpoints")
    c6 = Path("assets/experiments/c009_agentic_mil_v2/mil_4knob_push/cur6_uniq_k3_prefbt/checkpoints")

    default_arms = (
        "cur5_s1_anchor",
        "cur5_last_prefbt025_s2",
        "cur5_last_prefbt025_s3",
        "cur5clean_last_prefbt025_s1",
        "cur5scale_last_prefbt025_s1",
        "cur5clean_last_prefbt025_s2",
        "cur6_uniq_anchor",
    )
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(default_arms)

    jobs: list[tuple[str, Path]] = []
    for arm in arm_list:
        if arm == "cur5_s1_anchor":
            for ck in ("ckpt_ep1", "ckpt_best_val", "ckpt_ep2", "ckpt_ep3"):
                p = c5 / f"{ck}.pt"
                if p.exists():
                    jobs.append((f"{arm}__{ck}", p))
        elif arm == "cur6_uniq_anchor":
            for ck in ("ckpt_ep1", "ckpt_best_val", "ckpt_ep2", "ckpt_ep3"):
                p = c6 / f"{ck}.pt"
                if p.exists():
                    jobs.append((f"{arm}__{ck}", p))
        else:
            for ck in ("ckpt_ep1", "ckpt_best_val", "ckpt_ep2", "ckpt_ep3"):
                p = b15 / arm / "checkpoints" / f"{ck}.pt"
                if p.exists():
                    jobs.append((f"{arm}__{ck}", p))

    level_specs = (
        ("L0_raw", "L0_raw", False),
        ("L4_keep_te", "L4_m1_v04", False),
        ("L4_fix_te", "L4_m1_v04", True),
    )

    # Pre-encode splits per level once for speed
    enc_cache: dict[tuple[str, str], tuple[list[dict[str, Any]], list[list[int]], list[dict[str, Any]]]] = {}
    for lv_name, lv_arg, fix_te in level_specs:
        for sp in SPLITS:
            t_rows, omaps = transform_split_m1_v04(sp, raw_splits[sp], level=lv_arg, fix_te_role=fix_te)
            enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in t_rows]
            enc_cache[(lv_name, sp)] = (t_rows, omaps, enc)

    all_out: dict[str, Any] = {}
    for label, ckpt in jobs:
        load_c009_ckpt(model, head, None, adapter_name, ckpt)
        res = {"label": label, "ckpt": str(ckpt), "pooling_mode": "last_token", "levels": {}}
        # Note: WW-HC & MP-Bench are identical between L4_keep_te and L4_fix_te; reuse them!
        cached_l4_shared: dict[str, Any] = {}
        for lv_name, _lv_arg, _fix_te in level_specs:
            lv_out: dict[str, Any] = {}
            tg_r = ta_r = tg_s = ta_s = tg_o = ta_o = None
            for sp in SPLITS:
                if lv_name == "L4_fix_te" and sp in ("who_and_when_hc", "mp_bench_m1_gaia") and sp in cached_l4_shared:
                    for k_sub, v_sub in cached_l4_shared[sp].items():
                        lv_out[k_sub] = v_sub
                    continue
                t_rows, omaps, enc = enc_cache[(lv_name, sp)]
                scored = score_encoded_split(
                    model, head, None, t_rows, enc, device,
                    pooling_mode="last_token", objective="sym_botk_mean", kappa=1.0, topk=3, desc=f"{label}:{lv_name}:{sp}",
                )
                if sp == "mp_bench_m1_gaia":
                    sub = {
                        "mp_bench_maj2": score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps_maj2"),
                        "mp_bench_union": score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps_union"),
                        "mp_bench_rigorous": score_mpbench_rigorous(raw_splits[sp], scored, omaps),
                    }
                    lv_out.update(sub)
                    if lv_name == "L4_keep_te":
                        cached_l4_shared[sp] = sub
                else:
                    sub_m = score_readouts_orig(raw_splits[sp], scored, omaps, target_key="target_steps")
                    lv_out[sp] = sub_m
                    if lv_name == "L4_keep_te" and sp == "who_and_when_hc":
                        cached_l4_shared[sp] = {sp: sub_m}
                if sp == "traceelephant_m1_gaia":
                    tg_r, tg_s, tg_o = raw_splits[sp], scored, omaps
                elif sp == "traceelephant_m1_ab":
                    ta_r, ta_s, ta_o = raw_splits[sp], scored, omaps
            if tg_r is not None and ta_r is not None:
                lv_out["traceelephant_m1_pooled"] = score_readouts_orig(
                    tg_r + ta_r, tg_s + ta_s, tg_o + ta_o, target_key="target_steps"
                )
            res["levels"][lv_name] = lv_out
            ww = lv_out["who_and_when_hc"]
            te = lv_out["traceelephant_m1_pooled"]
            mpr = lv_out["mp_bench_rigorous"]["logit_drop"]
            print(
                f"[{label} | {lv_name}] "
                f"WW ld={ww['logit_drop']['top1']:.3f} pd0={ww['prob_drop_med0']['top1']:.3f} | "
                f"TE ld={te['logit_drop']['top1']:.3f} pd0={te['prob_drop_med0']['top1']:.3f} | "
                f"MP ld auc={mpr['step_auroc']:.3f} iAuc={mpr['interior_step_auroc']:.3f} iT1={mpr['interior_top1']:.3f} mAP={mpr['map_ap']:.3f} last={mpr['pred_last_rate']:.2f}",
                flush=True,
            )
        all_out[label] = res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
