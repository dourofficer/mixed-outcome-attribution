"""Canonical L0_raw and L4_keep_te evaluator for C009 Exp 16 Mean-Pooling MIL.

Inputs
    --ckpt-dir   directory containing ckpt_ep1.pt, ckpt_best_val.pt, ckpt_ep2.pt, ckpt_ep3.pt
    --out        output JSON path (canonical_eval.json)
    --ckpts      comma-separated checkpoint names to evaluate (default: ckpt_ep3,ckpt_best_val,ckpt_ep1,ckpt_ep2)

Outputs
    JSON with L0_raw and L4_keep_te metrics (Top-1/3/5 across neg_logit, prob_drop, prob_drop_med0,
    logit_drop, first_error_post, first_thresh_05) on WW-HC, TE-M1, and MP-Bench.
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
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpts", type=str, default="ckpt_ep3,ckpt_best_val,ckpt_ep1,ckpt_ep2")
    ap.add_argument(
        "--extra-ckpt",
        action="append",
        default=[],
        help="Optional extra checkpoint spec 'label=objective=path' (e.g. cur5_botk_no_bt__ckpt_ep3=sym_botk_mean=path/to/ckpt_ep3.pt)",
    )
    args = ap.parse_args()

    model, head, tok, enc_kw, adapter_name, device = _load_model_and_tok()
    raw_splits = {
        sp: [json.loads(line) for line in (EVAL_DIR / f"{sp}.jsonl").open(encoding="utf-8") if line.strip()]
        for sp in SPLITS
    }

    ckpt_names = [c.strip() for c in args.ckpts.split(",") if c.strip()]
    jobs: list[tuple[str, str, Path]] = []
    for ck in ckpt_names:
        p = args.ckpt_dir / f"{ck}.pt"
        if p.exists():
            jobs.append((ck, "mean", p))
    for spec in args.extra_ckpt:
        parts = spec.split("=", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid --extra-ckpt '{spec}'; expected label=objective=path")
        lbl, obj, p_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Extra checkpoint not found: {p}")
        jobs.append((lbl, obj, p))
    if not jobs:
        raise FileNotFoundError(f"No checkpoints found in {args.ckpt_dir} matching {ckpt_names}")

    level_specs = (
        ("L0_raw", "L0_raw", False),
        ("L4_keep_te", "L4_m1_v04", False),
    )

    enc_cache: dict[tuple[str, str], tuple[list[dict[str, Any]], list[list[int]], list[Any]]] = {}
    for lv_name, lv_arg, fix_te in level_specs:
        for sp in SPLITS:
            t_rows, omaps = transform_split_m1_v04(sp, raw_splits[sp], level=lv_arg, fix_te_role=fix_te)
            enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in t_rows]
            enc_cache[(lv_name, sp)] = (t_rows, omaps, enc)

    all_out: dict[str, Any] = {}
    for label, objective, ckpt in jobs:
        load_c009_ckpt(model, head, None, adapter_name, ckpt)
        res: dict[str, Any] = {"label": label, "ckpt": str(ckpt), "pooling_mode": "last_token", "objective": objective, "levels": {}}
        for lv_name, _lv_arg, _fix_te in level_specs:
            lv_out: dict[str, Any] = {}
            tg_r = ta_r = tg_s = ta_s = tg_o = ta_o = None
            for sp in SPLITS:
                t_rows, omaps, enc = enc_cache[(lv_name, sp)]
                scored = score_encoded_split(
                    model,
                    head,
                    None,
                    t_rows,
                    enc,
                    device,
                    pooling_mode="last_token",
                    objective=objective,
                    kappa=1.0,
                    topk=3,
                    desc=f"{label}:{lv_name}:{sp}",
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
            res["levels"][lv_name] = lv_out
            ww = lv_out["who_and_when_hc"]
            te = lv_out["traceelephant_m1_pooled"]
            mpr = lv_out["mp_bench_rigorous"]["logit_drop"]
            print(
                f"[{label} | {lv_name}] "
                f"WW ld={ww['logit_drop']['top1']:.3f}/{ww['logit_drop']['top3']:.3f}/{ww['logit_drop']['top5']:.3f} "
                f"nl={ww['neg_logit']['top1']:.3f} pd0={ww['prob_drop_med0']['top1']:.3f} | "
                f"TE ld={te['logit_drop']['top1']:.3f}/{te['logit_drop']['top3']:.3f}/{te['logit_drop']['top5']:.3f} "
                f"nl={te['neg_logit']['top1']:.3f} pd0={te['prob_drop_med0']['top1']:.3f} | "
                f"MP ld auc={mpr['step_auroc']:.3f} iT1={mpr['interior_top1']:.3f}",
                flush=True,
            )
        all_out[label] = res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
