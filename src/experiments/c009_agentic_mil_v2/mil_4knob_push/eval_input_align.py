"""Zero-retraining 1-GPU ablation of clean input/embedding preprocessing levels (L0 -> L1 -> L2 -> L3)
on frozen C009 MIL checkpoints across WW-HC, TraceElephant M1, and MP-Bench.

Inputs
    --ckpt          Saved C009 MIL checkpoint (.pt)
    --out           Output JSON path with full per-level metrics (neg_logit, prob_drop, prob_drop_med0, logit_drop)
    --objective     Aggregator used when checkpoint was trained (default: sym_botk_mean)
    --topk          Bottom-k parameter (default: 3)

Outputs
    JSON + printed table showing exact Top-1 / Top-3 / Top-5 / w1 across L0_raw, L1_strip_filler,
    L2_canon_roles (Assistant->Coder, Orchestrator(...)->Orchestrator), and L3_norm_format
    (WW-HC WebSurfer screenshot/search-bar alignment & TE-M1 ToolCalls/ToolLogs alignment).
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


def is_filler_step(step: dict[str, Any]) -> bool:
    txt = str(step.get("content") or "").strip()
    ag = str(step.get("agent") or "").strip().lower()
    if txt.startswith("Next speaker ") and len(txt) < 80:
        return True
    if "termination condition" in ag:
        return True
    return False


def strict_canonical_role(agent: str) -> str:
    raw = str(agent or "Agent").strip()
    low = raw.lower()
    if low in ("user", "human"):
        return "user"
    if "orchestrator" in low:
        return "Orchestrator"
    if low == "assistant" or low == "coder":
        return "Coder"
    if "websurfer" in low:
        return "WebSurfer"
    if "filesurfer" in low:
        return "FileSurfer"
    if "computerterminal" in low:
        return "ComputerTerminal"
    return raw


def normalize_ws_content(agent_canon: str, content: str) -> str:
    txt = str(content or "")
    if agent_canon == "WebSurfer":
        # Align AutoGen v0.2 WebSurfer search-bar & screenshot phrasing with trajectories-v2
        txt = re.sub(r"into '0 characters out of \d+'\.?\s*", "into the browser search bar.\n\n", txt)
        txt = re.sub(r"\s*Here is a screenshot of\s*", "\n\nThe web browser is open to the page ", txt)
        # Clean TraceElephant ToolCalls / ToolLogs JSON wrapper lightly without altering any semantics
        if txt.startswith("ToolCalls:") and "\nToolLogs:" in txt:
            txt = txt.replace("ToolCalls:", "Action:", 1).replace("\nToolLogs:", "\n\nThe web browser is open to the page:\n", 1)
    return txt


def transform_rows(
    raw_rows: list[dict[str, Any]],
    *,
    split: str,
    level: str,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Transform eval rows according to preprocessing level while keeping exact original step indices."""
    do_strip = level in ("L1_strip_filler", "L2_canon_roles", "L3_norm_format") and split == "who_and_when_hc"
    do_canon = level in ("L2_canon_roles", "L3_norm_format")
    do_norm = level == "L3_norm_format"

    out_rows: list[dict[str, Any]] = []
    orig_maps: list[list[int]] = []

    for r in raw_rows:
        kept_steps = []
        kept_mask = []
        omap: list[int] = []
        for i, (st, m) in enumerate(zip(r["steps"], r["scoreable_mask"])):
            if do_strip and bool(m) and is_filler_step(st):
                continue
            nst = dict(st)
            if do_canon:
                crole = strict_canonical_role(nst.get("agent") or nst.get("canonical_agent") or "Agent")
                nst["agent"] = crole
                nst["canonical_agent"] = crole
            else:
                crole = str(nst.get("canonical_agent") or nst.get("agent") or "Agent")
            if do_norm:
                nst["content"] = normalize_ws_content(crole, nst.get("content") or "")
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


def score_readouts_orig(
    raw_rows: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
    orig_maps: list[list[int]],
    *,
    target_key: str = "target_steps",
) -> dict[str, dict[str, float]]:
    """Evaluate simple readouts (neg_logit, prob_drop, prob_drop_med0, logit_drop) in exact original indices."""
    ros = ("neg_logit", "prob_drop", "prob_drop_med0", "logit_drop")
    hits = {rn: [0, 0, 0, 0] for rn in ros}  # [t1, t3, t5, w1]
    n = 0
    for rr, sr, omap in zip(raw_rows, scored_rows, orig_maps):
        targets = rr.get(target_key) or []
        if not targets:
            continue
        tset = set(targets)
        n += 1
        # Active scoreable positions mapped to original indices
        s_logits = sr["step_logits"]
        s_mask = sr["scoreable_mask"]
        orig_idx = [omap[j] for j, m in enumerate(s_mask) if bool(m) and j < len(s_logits)]
        z = np.asarray([float(s_logits[j]) for j, m in enumerate(s_mask) if bool(m) and j < len(s_logits)], dtype=float)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))

        def _drop(arr: np.ndarray, base0: float) -> np.ndarray:
            out = np.empty_like(arr)
            out[0] = base0 - arr[0]
            if len(arr) > 1:
                out[1:] = arr[:-1] - arr[1:]
            return out

        vecs = {
            "neg_logit": -z,
            "prob_drop": _drop(p, 1.0),
            "prob_drop_med0": _drop(p, float(np.median(p))),
            "logit_drop": _drop(z, 0.0),
        }
        for rn, sc in vecs.items():
            order = [orig_idx[j] for j in np.argsort(-sc, kind="mergesort")]
            hits[rn][0] += int(order[0] in tset)
            hits[rn][1] += int(any(s in tset for s in order[:3]))
            hits[rn][2] += int(any(s in tset for s in order[:5]))
            hits[rn][3] += int(min(abs(order[0] - t) for t in tset) <= 1)

    return {
        rn: {
            "n": n,
            "top1": h[0] / max(1, n),
            "top3": h[1] / max(1, n),
            "top5": h[2] / max(1, n),
            "w1": h[3] / max(1, n),
        }
        for rn, h in hits.items()
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--objective", type=str, default="sym_botk_mean")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--topk-frac", type=float, default=0.0)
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

    raw_by_split = {
        sp: [json.loads(l) for l in (EVAL_DIR / f"{sp}.jsonl").open(encoding="utf-8") if l.strip()]
        for sp in SPLITS
    }

    levels = ("L0_raw", "L1_strip_filler", "L2_canon_roles", "L3_norm_format")
    all_out: dict[str, Any] = {"label": args.label, "ckpt": str(args.ckpt), "levels": {}}

    for lv in levels:
        lv_res: dict[str, Any] = {}
        te_raw_all: list[dict[str, Any]] = []
        te_sc_all: list[dict[str, Any]] = []
        te_om_all: list[list[int]] = []

        for sp in SPLITS:
            t_rows, omaps = transform_rows(raw_by_split[sp], split=sp, level=lv)
            enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in t_rows]
            scored = score_encoded_split(
                model,
                head,
                None,
                t_rows,
                enc,
                device,
                pooling_mode="last_token",
                objective=args.objective,
                kappa=1.0,
                topk=args.topk,
                topk_frac=args.topk_frac,
                desc=f"{lv}:{sp}",
            )
            if sp == "mp_bench_m1_gaia":
                lv_res["mp_bench_maj2"] = score_readouts_orig(raw_by_split[sp], scored, omaps, target_key="target_steps_maj2")
                lv_res["mp_bench_union"] = score_readouts_orig(raw_by_split[sp], scored, omaps, target_key="target_steps_union")
            else:
                lv_res[sp] = score_readouts_orig(raw_by_split[sp], scored, omaps, target_key="target_steps")
            if sp in ("traceelephant_m1_gaia", "traceelephant_m1_ab"):
                te_raw_all.extend(raw_by_split[sp])
                te_sc_all.extend(scored)
                te_om_all.extend(omaps)

        lv_res["traceelephant_m1_pooled"] = score_readouts_orig(te_raw_all, te_sc_all, te_om_all, target_key="target_steps")
        all_out["levels"][lv] = lv_res

        ww = lv_res["who_and_when_hc"]
        te = lv_res["traceelephant_m1_pooled"]
        mp = lv_res["mp_bench_maj2"]
        print(
            f"\n[{args.label} | {lv:15s}]\n"
            f"  WW-HC  (n=58): nl={ww['neg_logit']['top1']:.3f}  pd={ww['prob_drop']['top1']:.3f}  pd0={ww['prob_drop_med0']['top1']:.3f}  ld={ww['logit_drop']['top1']:.3f} (T5={ww['logit_drop']['top5']:.3f})\n"
            f"  TE-M1  (n=90): nl={te['neg_logit']['top1']:.3f}  pd={te['prob_drop']['top1']:.3f}  pd0={te['prob_drop_med0']['top1']:.3f}  ld={te['logit_drop']['top1']:.3f} (T5={te['logit_drop']['top5']:.3f})\n"
            f"  MP-mj2 (n=88): nl={mp['neg_logit']['top1']:.3f}  pd={mp['prob_drop']['top1']:.3f}  pd0={mp['prob_drop_med0']['top1']:.3f}  ld={mp['logit_drop']['top1']:.3f} (T5={mp['logit_drop']['top5']:.3f})",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
