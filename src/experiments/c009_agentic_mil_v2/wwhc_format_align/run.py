"""Run and summarize C009 Exp 6 (wwhc_format_align): symmetric AutoGen v0.2 format alignment for WW-HC.

Inputs
    --config     resolved YAML config specifying source curation, v02_frac per arm, objective, and eval dir
    --out        output directory (assets/experiments/c009_agentic_mil_v2/wwhc_format_align[/smoke])
    --arm        arm name or 'all'
    --eval-only  aggregate completed arms + Exp 4/5 anchors into unified results.json and summary.md
    --smoke      fast 1-GPU smoke verification

Outputs
    <arm>/aligned_data/{train.jsonl,val_mixed.jsonl}
    <arm>/checkpoints/, <arm>/scores/, <arm>/arm_results.json
    results.json, summary.md   fair val-selected and ckpt_end comparison across all 4 OOD suites (WW-HC focus)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from src.experiments.c009_agentic_mil_v2.wwhc_format_align.align import build_aligned_jsonl
from src.utils.agentic_mil_engine import AgenticArmConfig, run_single_gpu_agentic_arm


def _get_setup(cfg: dict[str, Any], kind: str, target_id: str | None = None) -> dict[str, Any]:
    node = cfg["setup"][kind]
    if isinstance(node, list):
        for item in node:
            if target_id is None or item.get("id") == target_id:
                return item["content"]
        raise KeyError(f"Setup {kind}/{target_id} not found")
    return node["content"] if "content" in node else node


def _fmt_tk(ood: dict[str, Any], split: str, readout: str, *, include_w1: bool = False) -> str:
    node = ood.get(split, {}).get(readout, {})
    d = node.get("top_k")
    if not d:
        return "—"
    base = f"{d['top1']:.3f}/{d['top3']:.3f}/{d['top5']:.3f}"
    if include_w1 and "within1_top1" in node:
        return f"{base} ({node['within1_top1']:.3f})"
    return base


def prepare_arm_config_and_data(
    cfg: dict[str, Any],
    arm_name: str,
    out_dir: Path,
    *,
    smoke: bool,
) -> tuple[AgenticArmConfig, Path]:
    params = cfg["params"]
    model_cfg = _get_setup(cfg, "model")
    trunc = model_cfg["step_truncation"]
    data_root = Path(params["smoke_data_dir"] if smoke else params["data_dir"])
    spec = params["arms"][arm_name]

    cur_name = str(spec.get("curation_name", params["curation_name"]))
    v02_frac = float(spec.get("v02_frac", 0.5))
    seed = int(spec.get("seed", params.get("seed", 20261218)))

    src_train = data_root / "curations" / f"{cur_name}.jsonl"
    src_val = data_root / "val_mixed.jsonl"

    aligned_dir = out_dir / arm_name / "aligned_data"
    aligned_train = aligned_dir / "train.jsonl"
    aligned_val = aligned_dir / "val_mixed.jsonl"

    drop_final = bool(spec.get("drop_final_answer_turn", params.get("drop_final_answer_turn", False)))
    if not aligned_train.exists():
        st_tr = build_aligned_jsonl(
            src_train, aligned_train, v02_frac=v02_frac, seed=seed, include_final_answer=(not drop_final)
        )
        print(f"[{arm_name}] Built aligned train ({cur_name}, v02_frac={v02_frac}, drop_final={drop_final}): {st_tr}", flush=True)
    if not aligned_val.exists():
        # Val uses matching schema mix so held-out checkpoint selection is in-schema & leak-free!
        st_va = build_aligned_jsonl(
            src_val, aligned_val, v02_frac=v02_frac, seed=seed, include_final_answer=(not drop_final)
        )
        print(f"[{arm_name}] Built aligned val_mixed (v02_frac={v02_frac}, drop_final={drop_final}): {st_va}", flush=True)

    ws_ckpt = spec["warm_start_ckpt"] if "warm_start_ckpt" in spec else params.get("warm_start_ckpt")
    arm = AgenticArmConfig(
        name=str(arm_name),
        train_file=str(aligned_train),
        pooling_mode=str(spec.get("pooling_mode", params.get("pooling_mode", "last_token"))),
        objective=str(spec["objective"]),
        kappa=float(spec.get("kappa", 1.0)),
        topk=int(spec.get("topk", 5)),
        pairwise_bt_weight=float(spec.get("pairwise_bt_weight", 0.0)),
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
        max_seq_len=int(spec.get("max_seq_len", model_cfg["max_seq_len"])),
        eval_max_seq_len=int(model_cfg["eval_max_seq_len"]),
        obs_max_tokens=int(trunc["obs_max_tokens"]),
        reason_max_tokens=int(trunc["reason_max_tokens"]),
        head_ratio=float(trunc["head_ratio"]),
        eval_every_steps=int(params.get("eval_every_steps", 0)),
        seed=seed,
    )
    return arm, aligned_val


def aggregate_suite(
    out_dir: Path,
    arm_names: Sequence[str],
    *,
    anchors: dict[str, Path] | None = None,
) -> dict[str, Any]:
    arms_data: dict[str, Any] = {}
    ordered_keys: list[str] = []
    for k, p in (anchors or {}).items():
        if p.exists():
            arms_data[k] = json.loads(p.read_text(encoding="utf-8"))
            ordered_keys.append(k)
    for name in arm_names:
        p = out_dir / name / "arm_results.json"
        if p.exists():
            arms_data[name] = json.loads(p.read_text(encoding="utf-8"))
            ordered_keys.append(name)

    ranked = sorted(
        [(k, v) for k, v in arms_data.items() if k in arm_names],
        key=lambda kv: float(kv[1]["checkpoints"]["ckpt_best_val"]["val_mixed"]["val_composite"]),
        reverse=True,
    )
    val_winner = ranked[0][0] if ranked else None

    suite = {
        "n_new_arms_complete": sum(1 for k in arm_names if k in arms_data),
        "val_selected_winner": val_winner,
        "arms": arms_data,
    }
    (out_dir / "results.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")

    lines = [
        "# C009 Exp 6 (`wwhc_format_align`) Summary",
        "",
        f"- **Completed new arms:** `{suite['n_new_arms_complete']}/{len(arm_names)}` | **Val-selected new winner:** `{val_winner}`",
        "",
        "## 1. Held-Out Validation (`val_mixed`) & Anti-Drift Diagnostics",
        "",
        "| Arm | Objective / Params | Best Step / Total | Val AUROC (best / end) | Val PairAcc (best / end) | Pos FP (best) | Int-Last z (best) | Fail Min RelPos (best) |",
        "| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for k in ordered_keys:
        r = arms_data[k]
        a = r["arm"]
        obj_s = f"{a['objective']}(K={a.get('topk',3)}, bt={a.get('pairwise_bt_weight',0.0)}, nofinal={a.get('drop_final_answer_turn',False)})"
        vb = r["checkpoints"]["ckpt_best_val"]["val_mixed"]
        ve = r["checkpoints"]["ckpt_end"]["val_mixed"]
        lines.append(
            f"| `{k}` | `{obj_s}` | {r['best_val_step']} / {r['total_opt_steps']} | "
            f"{vb['val_auroc']:.4f} / {ve['val_auroc']:.4f} | {vb['val_pair_acc']:.4f} / {ve['val_pair_acc']:.4f} | "
            f"{vb['pos_fp']:.3f} | {vb['interior_minus_last_z']:+.2f} | {vb['fail_min_relpos_mean']:.3f} |"
        )

    all_tags_order = ("ckpt_best_val", "ckpt_ep1", "ckpt_ep2", "ckpt_ep3", "ckpt_end")
    present_tags = [
        t for t in all_tags_order if any(t in arms_data[k].get("checkpoints", {}) for k in ordered_keys)
    ]
    for tag in present_tags:
        lines.extend(
            [
                "",
                f"## 2. OOD Failure Attribution — `{tag}` (`Top-1 / Top-3 / Top-5`, `(w1)` = `|offset|≤1`)",
                "",
                "| Arm | Readout | Who&When HC (`n=58`) | TE-GAIA (`n=74`) | TE-AB (`n=16`) | TE-M1 Pooled (`n=90`) | MP-Bench maj≥2 (`n=88`) | MP-Bench union (`n=100`) |",
                "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k in ordered_keys:
            if tag not in arms_data[k].get("checkpoints", {}):
                continue
            ood = arms_data[k]["checkpoints"][tag]["ood"]
            for ro in ("prob_drop", "first_error_post", "first_thresh_05", "logit_drop", "neg_logit"):
                lines.append(
                    f"| `{k}` | `{ro}` | "
                    f"{_fmt_tk(ood, 'who_and_when_hc', ro, include_w1=True)} | "
                    f"{_fmt_tk(ood, 'traceelephant_m1_gaia', ro, include_w1=True)} | "
                    f"{_fmt_tk(ood, 'traceelephant_m1_ab', ro, include_w1=True)} | "
                    f"{_fmt_tk(ood, 'traceelephant_m1_pooled', ro, include_w1=True)} | "
                    f"{_fmt_tk(ood, 'mp_bench_maj2', ro)} | "
                    f"{_fmt_tk(ood, 'mp_bench_union', ro)} |"
                )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return suite


def main() -> int:
    ap = argparse.ArgumentParser(description="C009 Exp 6: wwhc_format_align")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="all")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = cfg["params"]
    model_cfg = _get_setup(cfg, "model")
    arm_order = list(params["arms"].keys())
    raw_anchors = params.get("anchors") or {}
    anchors = {str(k): Path(str(v)) for k, v in raw_anchors.items()} if not args.smoke else {}

    if args.eval_only:
        aggregate_suite(out_dir, arm_order, anchors=anchors)
        print((out_dir / "summary.md").read_text(encoding="utf-8"))
        return 0

    data_root = Path(params["smoke_data_dir"] if args.smoke else params["data_dir"])
    eval_dir = data_root / "eval"
    targets = arm_order if args.arm == "all" else [args.arm]
    for name in targets:
        if name not in params["arms"]:
            raise ValueError(f"Unknown --arm {name!r}; expected one of {arm_order} or 'all'")
        arm_cfg, val_file = prepare_arm_config_and_data(cfg, name, out_dir, smoke=bool(args.smoke))
        run_single_gpu_agentic_arm(
            arm_cfg,
            model_cfg=model_cfg,
            val_file=val_file,
            eval_dir=eval_dir,
            out_dir=out_dir,
            smoke=bool(args.smoke),
            smoke_train_traces=int(params.get("smoke_train_traces", 8)),
            smoke_val_traces=int(params.get("smoke_val_traces", 8)),
            smoke_eval_per_split=int(params.get("smoke_eval_per_split", 4)),
            smoke_max_seq_len=int(params.get("smoke_max_seq_len", 4096)),
        )

    if args.arm == "all":
        aggregate_suite(out_dir, arm_order, anchors=anchors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
