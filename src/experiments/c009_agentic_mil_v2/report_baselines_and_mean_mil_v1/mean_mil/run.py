"""Run and summarize C009 Exp 16 Mean-Pooling MIL baseline (apples-to-apples with Recipe A cur5_s1).

Inputs
    --config     resolved YAML config
    --out        output directory (assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil[/smoke])
    --arm        arm name or 'all'
    --smoke      fast 1-GPU smoke check
    --eval-only  aggregate completed arm + anchors into summary.md and results.json

Outputs
    <arm>/{checkpoints/,scores/,arm_results.json,.done}
    summary.md, results.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.utils.agentic_mil_engine import AgenticArmConfig, run_single_gpu_agentic_arm
from src.utils.magentic_align import is_wwhc_filler


def _get_setup(cfg: dict[str, Any], kind: str, target_id: str | None = None) -> dict[str, Any]:
    node = cfg["setup"][kind]
    if isinstance(node, list):
        for item in node:
            if target_id is None or item.get("id") == target_id:
                return item["content"]
        raise KeyError(f"Setup {kind}/{target_id} not found")
    return node["content"] if "content" in node else node


def build_arm_configs(cfg: dict[str, Any], *, smoke: bool) -> dict[str, AgenticArmConfig]:
    params = cfg["params"]
    model_cfg = _get_setup(cfg, "model")
    trunc = model_cfg["step_truncation"]
    default_train = str(params["smoke_train_file"] if smoke else params["train_file"])
    default_pool = str(params["pooling_mode"])
    valid_fields = {f.name for f in dataclasses.fields(AgenticArmConfig)}

    arms: dict[str, AgenticArmConfig] = {}
    for arm_name, spec in params["arms"].items():
        ws_ckpt = spec["warm_start_ckpt"] if "warm_start_ckpt" in spec else params.get("warm_start_ckpt")
        tr_file = str(params["smoke_train_file"]) if smoke else str(spec.get("train_file", default_train))
        kw: dict[str, Any] = dict(
            name=str(arm_name),
            train_file=tr_file,
            pooling_mode=str(spec.get("pooling_mode", default_pool)),
            objective=str(spec["objective"]),
            kappa=float(spec.get("kappa", 1.0)),
            topk=int(spec.get("topk", 3)),
            topk_frac=float(spec.get("topk_frac", 0.0)),
            pairwise_bt_weight=float(spec.get("pairwise_bt_weight", 0.0)),
            prefix_horizon_bt=bool(spec.get("prefix_horizon_bt", False)),
            prefix_horizon_trim_last=bool(spec.get("prefix_horizon_trim_last", False)),
            logit_l2_weight=float(spec.get("logit_l2_weight", params.get("logit_l2_weight", 0.0))),
            pass_var_weight=float(spec.get("pass_var_weight", params.get("pass_var_weight", 0.0))),
            warm_start_ckpt=str(ws_ckpt) if ws_ckpt else None,
            drop_leading_user_step=bool(params.get("drop_leading_user_step", True)),
            drop_final_answer_turn=bool(spec.get("drop_final_answer_turn", params.get("drop_final_answer_turn", False))),
            use_canonical_agents=bool(params.get("use_canonical_agents", True)),
            strip_terminate=bool(params.get("strip_terminate", True)),
            num_epochs=int(spec.get("num_epochs", params.get("num_epochs", 3))),
            batch_size=int(spec.get("batch_size", params.get("batch_size", 16))),
            lr_lora=float(spec.get("lr_lora", params.get("lr_lora", 2e-5))),
            lr_head=float(spec.get("lr_head", params.get("lr_head", 1e-4))),
            weight_decay=float(spec.get("weight_decay", params.get("weight_decay", 0.05))),
            warmup_ratio=float(params.get("warmup_ratio", 0.10)),
            max_grad_norm=float(params.get("max_grad_norm", 1.0)),
            max_seq_len=int(spec.get("max_seq_len", params.get("max_seq_len", model_cfg["max_seq_len"]))),
            eval_max_seq_len=int(model_cfg["eval_max_seq_len"]),
            obs_max_tokens=int(trunc["obs_max_tokens"]),
            reason_max_tokens=int(trunc["reason_max_tokens"]),
            head_ratio=float(trunc["head_ratio"]),
            eval_every_steps=int(params.get("eval_every_steps", 0)),
            seed=int(spec.get("seed", params.get("seed", 20261218))),
        )
        if "mask_last_step_in_train_pool" in valid_fields:
            kw["mask_last_step_in_train_pool"] = bool(spec.get("mask_last_step_in_train_pool", False))
        if "adaptive_grad_ckpt" in valid_fields:
            kw["adaptive_grad_ckpt"] = bool(spec.get("adaptive_grad_ckpt", params.get("adaptive_grad_ckpt", True)))
        if "skip_ep0_ood_eval" in valid_fields:
            kw["skip_ep0_ood_eval"] = bool(spec.get("skip_ep0_ood_eval", params.get("skip_ep0_ood_eval", False)))
        arms[arm_name] = AgenticArmConfig(**kw)
    return arms


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_extra_metrics(score_dir: Path, tag: str, eval_raw: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    out: dict[str, float] = {}
    ww_p = score_dir / f"{tag}_who_and_when_hc.jsonl"
    if ww_p.exists():
        raw_by_id = {r["id"]: r for r in eval_raw["who_and_when_hc"]}
        srows = _read_jsonl(ww_p)
        nf_nl = nf_pd = nf_pd0 = nf_ld = nf_ld_t3 = nf_ld_t5 = 0
        n_matched = 0
        for sr in srows:
            raw = raw_by_id.get(sr["id"])
            if raw is None:
                continue
            n_matched += 1
            gt = int(raw["target_steps"][0])
            z = sr["step_logits"]
            idx2 = [i for i, m in enumerate(sr["scoreable_mask"]) if m and not is_wwhc_filler(raw["steps"][i])]
            zv2 = np.array([float(z[i]) for i in idx2], dtype=float)
            pv2 = 1.0 / (1.0 + np.exp(-np.clip(zv2, -40.0, 40.0)))
            ld2 = np.empty_like(zv2)
            ld2[0] = -zv2[0]
            if len(zv2) > 1:
                ld2[1:] = zv2[:-1] - zv2[1:]
            pd2 = np.empty_like(pv2)
            pd2[0] = 1.0 - pv2[0]
            if len(pv2) > 1:
                pd2[1:] = pv2[:-1] - pv2[1:]
            pd02 = pd2.copy()
            pd02[0] = float(np.median(pv2)) - pv2[0]
            ord_ld = [idx2[j] for j in np.argsort(-ld2, kind="stable")]
            nf_nl += int(idx2[int(np.argmax(-zv2))] == gt)
            nf_pd += int(idx2[int(np.argmax(pd2))] == gt)
            nf_pd0 += int(idx2[int(np.argmax(pd02))] == gt)
            nf_ld += int(ord_ld[0] == gt)
            nf_ld_t3 += int(gt in ord_ld[:3])
            nf_ld_t5 += int(gt in ord_ld[:5])
        n = max(1, n_matched)
        out["ww_noFill_nl_t1"] = round(nf_nl / n, 4)
        out["ww_noFill_pd_t1"] = round(nf_pd / n, 4)
        out["ww_noFill_pd0_t1"] = round(nf_pd0 / n, 4)
        out["ww_noFill_ld_t1"] = round(nf_ld / n, 4)
        out["ww_noFill_ld_t3"] = round(nf_ld_t3 / n, 4)
        out["ww_noFill_ld_t5"] = round(nf_ld_t5 / n, 4)
    return out


def summarize_experiment(cfg: dict[str, Any], out_dir: Path, *, smoke: bool) -> dict[str, Any]:
    params = cfg["params"]
    data_dir = Path(params["smoke_data_dir"] if smoke else params["data_dir"])
    eval_dir = data_dir / "eval"
    eval_raw = {
        sp: _read_jsonl(eval_dir / f"{sp}.jsonl")
        for sp in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia")
    }

    arm_results: dict[str, Any] = {}
    if not smoke:
        for anchor_name, anchor_path in (params.get("anchors") or {}).items():
            p = Path(anchor_path)
            if p.exists():
                arm_results[anchor_name] = json.loads(p.read_text(encoding="utf-8"))
                arm_results[anchor_name]["_score_dir"] = str(p.parent / "scores")
    for arm_name in params["arms"].keys():
        p = out_dir / arm_name / "arm_results.json"
        if p.exists():
            arm_results[arm_name] = json.loads(p.read_text(encoding="utf-8"))
            arm_results[arm_name]["_score_dir"] = str(p.parent / "scores")

    ckpts = ("ckpt_ep1", "ckpt_best_val", "ckpt_ep2", "ckpt_ep3", "ckpt_end")
    extras: dict[str, dict[str, dict[str, float]]] = {}
    for name, res in arm_results.items():
        sdir = Path(res["_score_dir"])
        extras[name] = {}
        for ck in ckpts:
            if ck in res.get("checkpoints", {}):
                extras[name][ck] = compute_extra_metrics(sdir, ck, eval_raw)

    def _t1(d: dict[str, Any]) -> float:
        return float(d["top_k"]["top1"] if "top_k" in d else d["top1"])

    lines = [
        "# C009 Exp 16 Mean-Pooling MIL (`cur5_mean_prefix_bt025_s1`) Summary",
        "",
        "| Arm | Ckpt | Val AUROC / PairAcc | Pos FP | Int-Last | WW raw `nl/pd/ld` | WW noFill `nl/pd0/ld (T3/T5)` | TE-M1 `nl/pd0/ld` | MP2 `nl/pd0/ld` |",
        "| --- | --- | :---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for name, res in arm_results.items():
        for ck in ckpts:
            c = res.get("checkpoints", {}).get(ck)
            if not c:
                continue
            v = c.get("val_mixed") or c.get("val") or {}
            o = c["ood"]
            ww = o["who_and_when_hc"]
            te = o["traceelephant_m1_pooled"]
            mp = o["mp_bench_maj2"]
            ex = extras.get(name, {}).get(ck, {})
            te_pd0 = _t1(te.get("prob_drop_med0", te["prob_drop"]))
            mp_pd0 = _t1(mp.get("prob_drop_med0", mp["prob_drop"]))
            lines.append(
                f"| `{name}` | `{ck}` | {v.get('val_auroc',0):.3f} / {v.get('val_pair_acc',0):.3f} | {v.get('pos_fp',0):.3f} | {v.get('interior_minus_last_z',0):+.2f} "
                f"| {_t1(ww['neg_logit']):.3f}/{_t1(ww['prob_drop']):.3f}/{_t1(ww['logit_drop']):.3f} "
                f"| {ex.get('ww_noFill_nl_t1',0):.3f}/{ex.get('ww_noFill_pd0_t1',0):.3f}/{ex.get('ww_noFill_ld_t1',0):.3f} ({ex.get('ww_noFill_ld_t3',0):.3f}/{ex.get('ww_noFill_ld_t5',0):.3f}) "
                f"| {_t1(te['neg_logit']):.3f}/{te_pd0:.3f}/{_t1(te['logit_drop']):.3f} "
                f"| {_t1(mp['neg_logit']):.3f}/{mp_pd0:.3f}/{_t1(mp['logit_drop']):.3f} |"
            )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {"arms": arm_results, "extras": extras}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", type=str, default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        summarize_experiment(cfg, args.out, smoke=args.smoke)
        print(f"[mean_mil] Summary written -> {args.out / 'summary.md'}")
        return 0

    params = cfg["params"]
    model_cfg = _get_setup(cfg, "model")
    data_dir = Path(params["smoke_data_dir"] if args.smoke else params["data_dir"])
    val_file = data_dir / "val_mixed.jsonl"
    eval_dir = data_dir / "eval"

    arms = build_arm_configs(cfg, smoke=args.smoke)
    run_names = list(arms.keys()) if args.arm == "all" else [args.arm]
    for name in run_names:
        if name not in arms:
            raise KeyError(f"Unknown arm '{name}'; valid: {list(arms.keys())}")
        run_single_gpu_agentic_arm(
            arms[name],
            model_cfg=model_cfg,
            val_file=val_file,
            eval_dir=eval_dir,
            out_dir=args.out,
            smoke=args.smoke,
            smoke_train_traces=int(params.get("smoke_train_traces", 8)),
            smoke_val_traces=int(params.get("smoke_val_traces", 8)),
            smoke_eval_per_split=int(params.get("smoke_eval_per_split", 4)),
            smoke_max_seq_len=int(params.get("smoke_max_seq_len", 4096)),
        )
    if args.arm == "all":
        summarize_experiment(cfg, args.out, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
