"""Pre-encoding 'Next speaker ...' filler strip scorer for Who&When HC (n=58 unchanged).

Inputs
    --ckpt          Saved C009 MIL checkpoint (.pt)
    --out-jsonl     Output score JSONL mapped back to exact original step indices (mask=False on stripped fillers)
    --eval-file     Official who_and_when_hc.jsonl (default: audit_and_curate_v2/eval/who_and_when_hc.jsonl)
    --model-cfg     Frozen model setup YAML (default: setup/model/qwen35_9b_lora_longctx_v1.yaml)

Outputs
    Per-trace score JSONL compatible with rerank.py (exact original indices, n=58 unchanged, zero target leakage)
    plus printed readout summary (logit_drop, prob_drop, same_role_drop, first_error_post, neg_logit).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c009_agentic_mil_v2.mil_top5_reranker.rerank import (
    compute_readout_vector,
    is_next_speaker_step,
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


def strip_next_speaker_for_encoding(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Strip 'Next speaker ...' scoreable filler steps before tokenization while tracking original step indices."""
    stripped_rows: list[dict[str, Any]] = []
    orig_maps: list[list[int]] = []
    for r in rows:
        kept_steps = []
        kept_mask = []
        omap: list[int] = []
        for i, (st, m) in enumerate(zip(r["steps"], r["scoreable_mask"])):
            if bool(m) and is_next_speaker_step(st):
                continue
            new_st = dict(st)
            new_st["index"] = len(kept_steps)
            kept_steps.append(new_st)
            kept_mask.append(bool(m))
            omap.append(i)
        nr = dict(r)
        nr["steps"] = kept_steps
        nr["scoreable_mask"] = kept_mask
        nr["n_steps"] = len(kept_steps)
        nr["n_scoreable"] = sum(1 for x in kept_mask if x)
        inv = {orig_i: new_i for new_i, orig_i in enumerate(omap)}
        nr["target_steps"] = [inv[t] for t in r["target_steps"] if t in inv]
        stripped_rows.append(nr)
        orig_maps.append(omap)
    return stripped_rows, orig_maps


def map_stripped_scores_to_original(
    raw_row: dict[str, Any],
    stripped_score_row: dict[str, Any],
    orig_map: list[int],
) -> dict[str, Any]:
    """Map pre-stripped logits back to exact original step indices with mask=False on stripped fillers."""
    n_orig = len(raw_row["steps"])
    full_logits = [0.0] * n_orig
    full_mask = [False] * n_orig
    s_logits = stripped_score_row["step_logits"]
    s_mask = stripped_score_row["scoreable_mask"]
    for new_i, orig_i in enumerate(orig_map):
        if new_i < len(s_logits):
            full_logits[orig_i] = float(s_logits[new_i])
            full_mask[orig_i] = bool(s_mask[new_i])
    return {
        "id": raw_row["id"],
        "task_id": raw_row.get("task_id", ""),
        "source": raw_row.get("source", "who_and_when_hc"),
        "outcome_y": int(raw_row.get("outcome_y", 0)),
        "bag_logit": float(stripped_score_row.get("bag_logit", 0.0)),
        "step_logits": full_logits,
        "scoreable_mask": full_mask,
        "target_steps": [int(t) for t in raw_row["target_steps"]],
        "pre_stripped_next_speaker": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--objective", type=str, default="sym_botk_mean")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--topk-frac", type=float, default=0.0)
    ap.add_argument(
        "--eval-file",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval/who_and_when_hc.jsonl"),
    )
    ap.add_argument(
        "--model-cfg",
        type=Path,
        default=Path("setup/model/qwen35_9b_lora_longctx_v1.yaml"),
    )
    args = ap.parse_args()

    raw_rows = [json.loads(l) for l in args.eval_file.open(encoding="utf-8") if l.strip()]
    stripped_rows, orig_maps = strip_next_speaker_for_encoding(raw_rows)

    model_cfg = yaml.safe_load(args.model_cfg.read_text(encoding="utf-8"))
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
    stripped_enc = [format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw) for r in stripped_rows]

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

    scored = score_encoded_split(
        model,
        head,
        None,
        stripped_rows,
        stripped_enc,
        device,
        pooling_mode="last_token",
        objective=args.objective,
        kappa=1.0,
        topk=args.topk,
        topk_frac=args.topk_frac,
    )
    mapped_rows = [
        map_stripped_scores_to_original(raw_r, sc_r, om)
        for raw_r, sc_r, om in zip(raw_rows, scored, orig_maps)
    ]

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for mr in mapped_rows:
            f.write(json.dumps(mr) + "\n")

    print(f"[prestrip_wwhc] Wrote {len(mapped_rows)} mapped traces -> {args.out_jsonl}")
    for ro in ("logit_drop", "prob_drop", "same_role_drop", "first_error_post", "neg_logit"):
        t1 = t3 = t5 = w1 = 0
        for raw_r, mr in zip(raw_rows, mapped_rows):
            idx, sc = compute_readout_vector(mr["step_logits"], mr["scoreable_mask"], raw_r["steps"], ro)
            order = [int(idx[j]) for j in np.argsort(-sc, kind="mergesort")]
            tset = set(raw_r["target_steps"])
            t1 += int(order[0] in tset)
            t3 += int(any(s in tset for s in order[:3]))
            t5 += int(any(s in tset for s in order[:5]))
            w1 += int(min(abs(order[0] - t) for t in tset) <= 1)
        n = len(raw_rows)
        print(f"  {ro:18s}: Top-1={t1/n:.3f} ({t1}/{n})  Top-3={t3/n:.3f}  Top-5={t5/n:.3f}  w1={w1/n:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
