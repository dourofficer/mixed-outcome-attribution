"""C010 eval_suite_v2: build frozen StandardizeV2 eval splits (0 GPU) and run Stage 0 causal eval of C009 checkpoints (1 GPU).

Inputs
    --config       resolved YAML config (written by src.utils.config)
    --out-dir      output directory (assets/experiments/c010_agentic_mil_full/eval_suite_v2[/smoke])
    --stage        prepare | stage0_eval | all
    --smoke        optional smoke mode (handful of traces per split)

Outputs
    <out>/eval_data/{ww_hc,ww_ag,te_m1,te_cap}.jsonl     canonical StandardizeV2 eval splits
    <out>/eval_data/eval_manifest.json                   split counts, OCR stats, 0-leakage check, token truncation stats
    <out>/stage0_eval/stage0_causal_report.json          C009 cur5_s1 & cur6_uniq legacy@512 vs StandardizeV2@1536 delta
    <out>/stage0_eval/per_trace/<arm>_<split>.jsonl      full per-trace z_t curves + z_0 prompt logits
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.standardize_v2 import (  # noqa: E402
    WW_OCR_PREFIX,
    evaluate_predictions_v2,
    load_all_eval_splits_v2,
    load_te_cap_v2,
)


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _compute_token_stats(
    splits: dict[str, list[dict[str, Any]]],
    tokenizer_path: str,
    obs_max_tokens: int,
    eval_max_seq_len: int,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    out: dict[str, Any] = {}
    for sname, rows in splits.items():
        gt_lens: list[int] = []
        trace_lens: list[int] = []
        for r in rows:
            q_toks = min(1024, len(tok.encode(str(r.get("prompt") or "")[:4000], add_special_tokens=False)))
            st_lens = [
                len(tok.encode(f"[{st['agent']}]\n{st['content']}", add_special_tokens=False))
                for st in r["steps"]
            ]
            gt_i = int(r.get("gt_local", -1))
            if 0 <= gt_i < len(st_lens):
                gt_lens.append(st_lens[gt_i])
            trace_lens.append(q_toks + sum(min(n, obs_max_tokens) for n in st_lens))
        tl = np.asarray(trace_lens, dtype=int) if trace_lens else np.zeros(1, dtype=int)
        n_gt_clip = sum(1 for n in gt_lens if n > obs_max_tokens)
        out[sname] = {
            "n_traces": len(rows),
            "gt_clipped_at_cap": n_gt_clip,
            "gt_clipped_pct": round(100.0 * n_gt_clip / max(1, len(gt_lens)), 2),
            "trace_p50": int(np.percentile(tl, 50)),
            "trace_p90": int(np.percentile(tl, 90)),
            "trace_max": int(tl.max()),
            "n_exceed_eval_max_seq": int(np.sum(tl > eval_max_seq_len)),
        }
    return out


def run_prepare(cfg: dict[str, Any], out_dir: Path, *, smoke: bool = False) -> dict[str, Any]:
    ds_cfg = cfg["setup"]["dataset"]["content"]
    model_cfg = cfg["setup"]["model"]["content"]
    params = cfg["params"]
    data_root = REPO / ds_cfg["source"]
    ocr_cache_path = REPO / ds_cfg["ocr_cache_te_m1"]
    std = ds_cfg["standardization"]
    obs_max_tokens = int(std["obs_max_tokens"])
    eval_max_seq_len = int(std["eval_max_seq_len"])

    splits, diag = load_all_eval_splits_v2(
        data_root,
        ocr_cache_path=ocr_cache_path,
        unified=True,
        te_cap_drop_speaker_select=bool(std.get("te_cap_drop_speaker_select", False)),
    )
    # Also verify drop_speaker_select=True diagnostic variant on TE-Cap
    te_cap_nospk, te_cap_nospk_diag = load_te_cap_v2(data_root, unified=True, drop_speaker_select=True)

    assert len(diag["te_m1_diag"]["leak_violations"]) == 0, f"TE-M1 leakage: {diag['te_m1_diag']['leak_violations']}"
    assert len(diag["te_cap_diag"]["leak_violations"]) == 0, f"TE-Cap leakage: {diag['te_cap_diag']['leak_violations']}"

    if smoke:
        limit = int(params.get("smoke_limit_per_split", 4))
        splits = {k: v[:limit] for k, v in splits.items()}
        te_cap_nospk = te_cap_nospk[:limit]
    else:
        assert len(splits["ww_hc"]) == 58
        assert len(splits["ww_ag"]) == 126
        assert sum(1 for r in splits["ww_ag"] if not r["recast_excluded"]) == 124
        assert len(splits["te_m1"]) == 90
        assert len(splits["te_cap"]) == 85

    eval_dir = out_dir / "eval_data"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for sname, rows in splits.items():
        _write_jsonl(rows, eval_dir / f"{sname}.jsonl")
    _write_jsonl(te_cap_nospk, eval_dir / "te_cap_drop_speaker_select.jsonl")

    tok_path = str(model_cfg.get("model_path") or model_cfg.get("model_id") or "/export/home3/thanhdo/hub/Qwen/Qwen3.5-9B")
    tok_stats = _compute_token_stats(splits, tok_path, obs_max_tokens=obs_max_tokens, eval_max_seq_len=eval_max_seq_len)

    te_m1_ocr_traces = sum(1 for r in splits["te_m1"] if any(WW_OCR_PREFIX in st["content"] for st in r["steps"]))
    manifest = {
        "smoke": smoke,
        "standardization": std,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "ww_ag_recast124_count": sum(1 for r in splits["ww_ag"] if not r["recast_excluded"]),
        "te_m1_traces_with_ocr": te_m1_ocr_traces,
        "diagnostics": diag,
        "te_cap_drop_speaker_select_diag": te_cap_nospk_diag,
        "token_stats": tok_stats,
    }
    (eval_dir / "eval_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / ".prepare.done").write_text("ok\n", encoding="utf-8")
    print(json.dumps(manifest["split_counts"]))
    print("TOKEN STATS:", json.dumps(tok_stats, indent=2))
    return manifest


def _score_conditions_with_c009_ckpt(
    ckpt_path: Path,
    model_cfg: dict[str, Any],
    conditions: list[tuple[str, list[dict[str, Any]], int, int, Path]],
    *,
    drop_leading_user_step: bool = True,
) -> dict[str, tuple[dict[str, list[float]], dict[str, float]]]:
    """Load a saved C009 LoRA + StepValueHead checkpoint once and score all uncached conditions in bf16."""
    results: dict[str, tuple[dict[str, list[float]], dict[str, float]]] = {}
    todo: list[tuple[str, list[dict[str, Any]], int, int, Path]] = []
    for cname, rows, obs_cap, max_seq, pt_file in conditions:
        if pt_file.is_file():
            saved = _read_jsonl(pt_file)
            results[cname] = (
                {str(x["id"]): x["z"] for x in saved},
                {str(x["id"]): float(x["z0"]) for x in saved},
            )
        else:
            todo.append((cname, rows, obs_cap, max_seq, pt_file))
    if not todo:
        return results

    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.utils.agentic_mil_engine import (
        _get_hidden_size,
        load_c009_ckpt,
        pool_hidden_from_sequence,
        scatter_encoded_scores_to_full_trace,
    )
    from src.utils.agentic_v2 import format_and_encode_agentic_v2
    from src.utils.gen_ab_lora import inject_lora, set_active_adapter
    from src.utils.mil_train_eval import patch_triton_hopper_workaround
    from src.utils.step_value_lora import StepValueHead, get_backbone

    patch_triton_hopper_workaround()
    model_id = str(model_cfg.get("model_path") or model_cfg["model_id"])
    lora_cfg = model_cfg["lora"]
    adapter_name = "c009_agentic_mil"

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    if hasattr(model, "lm_head"):
        model.lm_head = nn.Identity()
    model.config.use_cache = False
    inject_lora(
        model,
        target_modules=list(lora_cfg["target_modules"]),
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=0.0,
        adapter_names=[adapter_name],
    )
    set_active_adapter(model, adapter_name, trainable=False)
    backbone = get_backbone(model)
    h_dim = _get_hidden_size(model)
    head = StepValueHead(h_dim, init_bias=0.0)
    load_c009_ckpt(model, head, None, adapter_name, ckpt_path, strict_head=True)

    model.to(device).eval()
    head.to(device).eval()

    with torch.no_grad():
        for cname, rows, obs_cap, max_seq, pt_file in todo:
            z_by_id: dict[str, list[float]] = {}
            z0_by_id: dict[str, float] = {}
            for r in tqdm(rows, desc=f"{ckpt_path.parents[1].name}:{cname}", unit="trace"):
                enc = format_and_encode_agentic_v2(
                    r.get("prompt") or "",
                    r["steps"],
                    tok,
                    max_seq_len=max_seq,
                    obs_max_tokens=obs_cap,
                    reason_max_tokens=max(1024, obs_cap),
                    drop_leading_user_step=drop_leading_user_step,
                    drop_final_answer_turn=False,
                    use_canonical_agents=False,
                    strip_terminate=False,
                )
                inp = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
                out = backbone(input_ids=inp, use_cache=False)
                h_seq = out.last_hidden_state[0]

                p_pos = min(max(0, enc.prompt_len - 1), int(h_seq.shape[0]) - 1)
                z0 = float(head(h_seq[p_pos : p_pos + 1].float()).item())

                step_vecs, _ = pool_hidden_from_sequence(h_seq, enc, "last_token", token_pooler=None)
                z_enc = head(step_vecs.float()).detach().cpu().numpy().tolist()
                z_full = scatter_encoded_scores_to_full_trace(z_enc, enc.orig_step_indices, len(r["steps"]), fill_value=0.0)

                z_by_id[str(r["id"])] = [float(v) for v in z_full]
                z0_by_id[str(r["id"])] = z0

            _write_jsonl(
                [{"id": r["id"], "gt_orig": r["gt_orig"], "z0": z0_by_id[r["id"]], "z": z_by_id[r["id"]]} for r in rows],
                pt_file,
            )
            results[cname] = (z_by_id, z0_by_id)

    del model, head
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def run_stage0_eval(cfg: dict[str, Any], out_dir: Path, *, smoke: bool = False) -> dict[str, Any]:
    ds_cfg = cfg["setup"]["dataset"]["content"]
    params = cfg["params"]
    data_root = REPO / ds_cfg["source"]
    std = ds_cfg["standardization"]
    model_cfg = cfg["setup"]["model"]["content"]
    eval_dir = out_dir / "eval_data"

    # Load StandardizeV2 splits from Stage A
    ww_hc_v2 = _read_jsonl(eval_dir / "ww_hc.jsonl")
    te_m1_v2 = _read_jsonl(eval_dir / "te_m1.jsonl")

    # Load legacy control splits (L0 output-only TE-M1 + raw WW-HC at 512 cap, matching C009)
    legacy_splits, _ = load_all_eval_splits_v2(data_root, ocr_cache_path=None, unified=False)
    ww_hc_leg = legacy_splits["ww_hc"][: len(ww_hc_v2)]
    te_m1_leg = legacy_splits["te_m1"][: len(te_m1_v2)]

    eval_max_len = 8192 if smoke else int(std["eval_max_seq_len"])
    v2_obs_cap = int(std["obs_max_tokens"])
    leg_obs_cap = 512

    stage0_dir = out_dir / "stage0_eval"
    pt_dir = stage0_dir / "per_trace"
    pt_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"smoke": smoke, "arms": {}}
    ckpts: dict[str, str] = params["stage0_checkpoints"]

    for arm_name, rel_ckpt in ckpts.items():
        ckpt_path = REPO / rel_ckpt
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Stage 0 checkpoint missing: {ckpt_path}")
        arm_res: dict[str, Any] = {"checkpoint": rel_ckpt, "conditions": {}}

        cond_specs = [
            ("ww_hc_legacy_512", ww_hc_leg, leg_obs_cap, 32768 if not smoke else 8192, pt_dir / f"{arm_name}__ww_hc_legacy_512.jsonl"),
            ("ww_hc_stdv2_1536", ww_hc_v2, v2_obs_cap, eval_max_len, pt_dir / f"{arm_name}__ww_hc_stdv2_1536.jsonl"),
            ("te_m1_legacy_512", te_m1_leg, leg_obs_cap, 32768 if not smoke else 8192, pt_dir / f"{arm_name}__te_m1_legacy_512.jsonl"),
            ("te_m1_stdv2_ocr_1536", te_m1_v2, v2_obs_cap, eval_max_len, pt_dir / f"{arm_name}__te_m1_stdv2_ocr_1536.jsonl"),
        ]
        scored = _score_conditions_with_c009_ckpt(ckpt_path, model_cfg, cond_specs)
        for cname, rows, _, _, _ in cond_specs:
            z_by_id, z0_by_id = scored[cname]
            arm_res["conditions"][cname] = evaluate_predictions_v2(rows, z_by_id, z0_by_id=z0_by_id)

        report["arms"][arm_name] = arm_res

    (stage0_dir / "stage0_causal_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / ".stage0_eval.done").write_text("ok\n", encoding="utf-8")
    print(f"Wrote Stage 0 causal report to {stage0_dir / 'stage0_causal_report.json'}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C010 eval_suite_v2 prepare & Stage 0 causal eval.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stage", choices=["prepare", "stage0_eval", "all"], default="prepare")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("prepare", "all"):
        run_prepare(cfg, args.out_dir, smoke=args.smoke)
    if args.stage in ("stage0_eval", "all"):
        run_stage0_eval(cfg, args.out_dir, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
