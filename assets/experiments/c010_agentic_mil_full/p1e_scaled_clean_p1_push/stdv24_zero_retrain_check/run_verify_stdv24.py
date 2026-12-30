"""Zero-retraining GPU sanity check scoring existing P1E-v2 checkpoints on StandardizeV2.4 eval splits (prepared_4k_v24/)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

REPO = Path("/export/home3/thanhdo/workspace/mixed-outcome-attribution")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.agentic_mil_engine import load_c009_ckpt
from src.utils.agentic_v2 import format_and_encode_agentic_v2
from src.utils.fast_mil_engine import load_fast_backbone_and_lora, score_split_batched
from src.utils.standardize_v2 import compute_readout_scores_v2, evaluate_predictions_v2

OUT_ROOT = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push"
PREP_V23 = OUT_ROOT / "prepared_4k_v23"
PREP_V24 = OUT_ROOT / "prepared_4k_v24"
CHECK_DIR = OUT_ROOT / "stdv24_zero_retrain_check"
READOUTS = ("logit_drop", "logit_drop_z0", "prob_drop", "prob_drop_med0", "first_error_post", "first_thresh_05", "neg_logit")


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def _encode(rows: list[dict[str, Any]], tok, trunc_cfg: dict[str, Any], max_seq_len: int):
    return [
        format_and_encode_agentic_v2(
            str(r.get("prompt") or ""),
            r["steps"],
            tok,
            max_seq_len=max_seq_len,
            obs_max_tokens=int(trunc_cfg["obs_max_tokens"]),
            reason_max_tokens=int(trunc_cfg["reason_max_tokens"]),
            head_ratio=float(trunc_cfg.get("head_ratio", 0.6)),
            obs_agents=list(trunc_cfg["obs_agents"]),
            dynamic_shrink_to_fit=bool(trunc_cfg.get("dynamic_shrink_to_fit", True)),
            drop_leading_user_step=True,
            drop_final_answer_turn=False,
            use_canonical_agents=False,
            strip_terminate=False,
            append_eos=False,
        )
        for r in rows
    ]


def _eval_split(model, head, rows, enc, pad_id: int, device: torch.device, desc: str, exclude_recast: bool = False) -> dict[str, Any]:
    scored = score_split_batched(
        model,
        head,
        rows,
        enc,
        device,
        objective="softmin",
        kappa=1.0,
        topk=3,
        topk_frac=0.0,
        eval_token_budget=48000,
        pack_mode="pad",
        pad_token_id=pad_id,
        rank=0,
        world_size=1,
        desc=desc,
    )
    z_by_id = {str(x["id"]): x["step_logits"] for x in scored}
    z0_by_id = {str(x["id"]): float(x["z0"]) for x in scored}
    res = evaluate_predictions_v2(rows, z_by_id, z0_by_id=z0_by_id, exclude_recast_ids=exclude_recast)
    # Attach pred_last_surviving_rate
    eval_recs = [r for r in rows if not (exclude_recast and r.get("recast_excluded"))]
    n_tot = len(eval_recs)
    last_hits = {rn: 0 for rn in READOUTS}
    for rec in eval_recs:
        rid = str(rec["id"])
        steps_all = rec["steps"]
        sc_idx = [i for i, st in enumerate(steps_all) if str(st.get("agent") or "").strip().lower() not in ("user", "human")]
        z_in = np.asarray(z_by_id[rid], dtype=np.float64)
        z_sc = z_in[sc_idx] if len(z_in) == len(steps_all) else z_in
        ro = compute_readout_scores_v2(z_sc, z_prompt=z0_by_id.get(rid))
        for rn in READOUTS:
            if rn in ro and int(np.argsort(-ro[rn], kind="mergesort")[0]) == len(z_sc) - 1:
                last_hits[rn] += 1
    compact = {
        "n": int(res["n"]),
        "max_toks": max(len(e.input_ids) for e in enc),
        "role_mean_z": res.get("role_mean_z", {}),
        "readouts": {},
    }
    for rn in READOUTS:
        if rn in res["readouts"]:
            d = res["readouts"][rn]
            compact["readouts"][rn] = {
                "top1": round(float(d["top1"]), 5),
                "top3": round(float(d["top3"]), 5),
                "top5": round(float(d["top5"]), 5),
                "within1": round(float(d.get("within1", 0.0)), 5),
                "pred_last_surv": round(last_hits[rn] / n_tot, 4) if n_tot else 0.0,
            }
    return compact


def main() -> None:
    t0 = time.time()
    model_cfg = yaml.safe_load((REPO / "setup/model/qwen35_9b_lora_longctx_v3.yaml").read_text(encoding="utf-8"))
    trunc_cfg = model_cfg["step_truncation"]
    lora_cfg = model_cfg["lora"]
    model_path = str(model_cfg["model_path"])
    ev_max_len = int(model_cfg["eval_max_seq_len"])

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    device = torch.device("cuda:0")

    splits_data = {
        "te_m1_v23_base": _read_jsonl(PREP_V23 / "eval_te_m1_v22.jsonl"),
        "te_m1_v24_ledger_only": _read_jsonl(PREP_V24 / "eval_te_m1_ledger_only_diag.jsonl"),
        "te_m1_v24_full": _read_jsonl(PREP_V24 / "eval_te_m1_v22.jsonl"),
        "ww_hc_v24": _read_jsonl(PREP_V24 / "eval_ww_hc_v22.jsonl"),
        "ww_ag_v24": _read_jsonl(PREP_V24 / "eval_ww_ag_merged.jsonl"),
    }
    splits_enc = {k: _encode(v, tok, trunc_cfg, ev_max_len) for k, v in splits_data.items()}

    model, head, _ = load_fast_backbone_and_lora(
        model_path,
        lora_target_modules=list(lora_cfg["target_modules"]),
        lora_r=int(lora_cfg["r"]),
        lora_alpha=float(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        adapter_name="c010_p1e_mil",
        device=device,
        prefer_flash_attn_2=True,
        use_fast_lora=True,
        compile_hotspots=False,
    )
    model.eval()
    head.eval()

    ckpts = [
        ("m1_sm10_ep20", OUT_ROOT / "arms_v23/m1_v23_paired_full_sm10/checkpoints/ckpt_ep2.0.pt", ("te_m1_v23_base", "te_m1_v24_ledger_only", "te_m1_v24_full", "ww_hc_v24")),
        ("m1_sm10_ep30", OUT_ROOT / "arms_v23/m1_v23_paired_full_sm10/checkpoints/ckpt_ep3.0.pt", ("te_m1_v23_base", "te_m1_v24_ledger_only", "te_m1_v24_full")),
        ("m1_botk3_ep25", OUT_ROOT / "arms_v23/m1_v23_paired_full_botk3/checkpoints/ckpt_ep2.5.pt", ("te_m1_v23_base", "te_m1_v24_ledger_only", "te_m1_v24_full")),
        ("m1_botk3_ep30", OUT_ROOT / "arms_v23/m1_v23_paired_full_botk3/checkpoints/ckpt_ep3.0.pt", ("te_m1_v23_base", "te_m1_v24_ledger_only", "te_m1_v24_full", "ww_hc_v24")),
        ("cap_sm10_ep30", OUT_ROOT / "arms_v23/cap_v23_paired_full_sm10/checkpoints/ckpt_ep3.0.pt", ("ww_ag_v24",)),
    ]

    results: dict[str, Any] = {"elapsed_sec": 0.0, "checkpoints": {}}
    for name, ckpt_p, sp_list in ckpts:
        load_c009_ckpt(model, head, None, "c010_p1e_mil", ckpt_p, strict_head=True)
        results["checkpoints"][name] = {}
        for sp in sp_list:
            results["checkpoints"][name][sp] = _eval_split(
                model, head, splits_data[sp], splits_enc[sp], pad_id, device, desc=f"{name}:{sp}", exclude_recast=False
            )
            if sp == "ww_ag_v24":
                results["checkpoints"][name]["ww_ag_v24_recast124"] = _eval_split(
                    model, head, splits_data[sp], splits_enc[sp], pad_id, device, desc=f"{name}:ww_ag_124", exclude_recast=True
                )
            r0 = results["checkpoints"][name][sp]["readouts"]
            h1 = "/".join(f"{100*r0[r]['top1']:.1f}" for r in READOUTS)
            print(f"[{name:14s}] {sp:22s}: {h1} | LD_W1={100*r0['logit_drop']['within1']:.1f}% last={100*r0['logit_drop']['pred_last_surv']:.0f}%", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    (CHECK_DIR / "stdv24_check_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[verify_stdv24] Done in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
