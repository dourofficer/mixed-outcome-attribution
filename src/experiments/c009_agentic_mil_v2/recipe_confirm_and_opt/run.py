"""Run and summarize C009 Exp 5 (recipe_confirm_and_opt): cur4 scaling, cold-start control, and multi-seed confirmation.

Inputs
    --config     resolved YAML config specifying curations, winning pooling, aggregators, init, and seeds
    --out        output directory (assets/experiments/c009_agentic_mil_v2/recipe_confirm_and_opt[/smoke])
    --arm        arm name or 'all'
    --eval-only  aggregate completed arms + Exp 2/Exp 4 anchors into unified results.json and summary.md (with seed mean+/-std)
    --smoke      fast 1-GPU smoke verification

Outputs
    <arm>/checkpoints/, <arm>/scores/, <arm>/arm_results.json
    results.json, summary.md   fair val_mixed-selected and ckpt_end comparison across all arms, readouts, and seeds
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from src.utils.agentic_mil_engine import AgenticArmConfig, run_single_gpu_agentic_arm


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
    data_root = Path(params["smoke_data_dir"] if smoke else params["data_dir"])
    default_cur = str(params["curation_name"])
    default_pool = str(params["pooling_mode"])

    arms: dict[str, AgenticArmConfig] = {}
    for arm_name, spec in params["arms"].items():
        cur_name = str(spec.get("curation_name", default_cur))
        train_file = str(data_root / "curations" / f"{cur_name}.jsonl")
        ws_ckpt = spec["warm_start_ckpt"] if "warm_start_ckpt" in spec else params.get("warm_start_ckpt")
        arms[arm_name] = AgenticArmConfig(
            name=str(arm_name),
            train_file=train_file,
            pooling_mode=str(spec.get("pooling_mode", default_pool)),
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
            seed=int(spec.get("seed", params.get("seed", 20261218))),
        )
    return arms


def _fmt_tk(ood: dict[str, Any], split: str, readout: str, *, include_w1: bool = False) -> str:
    node = ood.get(split, {}).get(readout, {})
    d = node.get("top_k")
    if not d:
        return "—"
    base = f"{d['top1']:.3f}/{d['top3']:.3f}/{d['top5']:.3f}"
    if include_w1 and "within1_top1" in node:
        return f"{base} ({node['within1_top1']:.3f})"
    return base


def compute_seed_group_stats(
    arms_data: dict[str, dict[str, Any]],
    seed_groups: dict[str, list[str]],
) -> dict[str, Any]:
    """Compute mean +/- std across completed multi-seed groups for fair reporting."""
    out: dict[str, Any] = {}
    splits = ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "traceelephant_m1_pooled", "mp_bench_maj2", "mp_bench_union")
    readouts = ("prob_drop", "logit_drop", "first_thresh_05", "neg_logit")
    for gname, members in seed_groups.items():
        present = [m for m in members if m in arms_data]
        if len(present) < 2:
            continue
        g_res: dict[str, Any] = {"members": present, "n_seeds": len(present), "checkpoints": {}}
        for tag in ("ckpt_best_val", "ckpt_end"):
            val_aurocs = [float(arms_data[m]["checkpoints"][tag]["val_mixed"]["val_auroc"]) for m in present]
            val_pairs = [float(arms_data[m]["checkpoints"][tag]["val_mixed"]["val_pair_acc"]) for m in present]
            tag_obj: dict[str, Any] = {
                "val_auroc_mean": round(float(np.mean(val_aurocs)), 4),
                "val_auroc_std": round(float(np.std(val_aurocs, ddof=1)), 4),
                "val_pair_acc_mean": round(float(np.mean(val_pairs)), 4),
                "val_pair_acc_std": round(float(np.std(val_pairs, ddof=1)), 4),
                "ood": {},
            }
            for sp in splits:
                tag_obj["ood"][sp] = {}
                for ro in readouts:
                    t1s = [float(arms_data[m]["checkpoints"][tag]["ood"][sp][ro]["top_k"]["top1"]) for m in present]
                    t3s = [float(arms_data[m]["checkpoints"][tag]["ood"][sp][ro]["top_k"]["top3"]) for m in present]
                    t5s = [float(arms_data[m]["checkpoints"][tag]["ood"][sp][ro]["top_k"]["top5"]) for m in present]
                    entry: dict[str, Any] = {
                        "top1_mean": round(float(np.mean(t1s)), 4),
                        "top1_std": round(float(np.std(t1s, ddof=1)), 4),
                        "top3_mean": round(float(np.mean(t3s)), 4),
                        "top3_std": round(float(np.std(t3s, ddof=1)), 4),
                        "top5_mean": round(float(np.mean(t5s)), 4),
                        "top5_std": round(float(np.std(t5s, ddof=1)), 4),
                    }
                    if "within1_top1" in arms_data[present[0]]["checkpoints"][tag]["ood"][sp][ro]:
                        w1s = [float(arms_data[m]["checkpoints"][tag]["ood"][sp][ro]["within1_top1"]) for m in present]
                        entry["w1_mean"] = round(float(np.mean(w1s)), 4)
                        entry["w1_std"] = round(float(np.std(w1s, ddof=1)), 4)
                    tag_obj["ood"][sp][ro] = entry
            g_res["checkpoints"][tag] = tag_obj
        out[gname] = g_res
    return out


def aggregate_suite(
    out_dir: Path,
    arm_names: Sequence[str],
    *,
    anchors: dict[str, Path] | None = None,
    seed_groups: dict[str, list[str]] | None = None,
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
    seed_stats = compute_seed_group_stats(arms_data, seed_groups or {})

    suite = {
        "n_new_arms_complete": sum(1 for k in arm_names if k in arms_data),
        "val_selected_winner": val_winner,
        "seed_group_stats": seed_stats,
        "arms": arms_data,
    }
    (out_dir / "results.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")

    lines = [
        "# C009 Exp 5 (`recipe_confirm_and_opt`) Summary",
        "",
        f"- **Completed new arms:** `{suite['n_new_arms_complete']}/{len(arm_names)}` | **Val-selected new winner (strictly held-out `val_mixed`):** `{val_winner}`",
        "",
        "## 1. Held-Out Validation (`val_mixed`) & Anti-Drift Diagnostics",
        "",
        "| Arm | Curation / Objective / Init / Seed | Best Step / Total | Val AUROC (best / end) | Val PairAcc (best / end) | Pos FP (best) | Int-Last z (best) | Fail Min RelPos (best) |",
        "| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for k in ordered_keys:
        r = arms_data[k]
        a = r["arm"]
        cur_short = Path(str(a.get("train_file", ""))).stem
        init_tag = "warm" if a.get("warm_start_ckpt") else "cold"
        obj_s = f"{cur_short} / {a['objective']}(K={a.get('topk',3)}, bt={a.get('pairwise_bt_weight',0.0)}) / {init_tag} / s={a.get('seed')}"
        vb = r["checkpoints"]["ckpt_best_val"]["val_mixed"]
        ve = r["checkpoints"]["ckpt_end"]["val_mixed"]
        lines.append(
            f"| `{k}` | `{obj_s}` | {r['best_val_step']} / {r['total_opt_steps']} | "
            f"{vb['val_auroc']:.4f} / {ve['val_auroc']:.4f} | {vb['val_pair_acc']:.4f} / {ve['val_pair_acc']:.4f} | "
            f"{vb['pos_fp']:.3f} | {vb['interior_minus_last_z']:+.2f} | {vb['fail_min_relpos_mean']:.3f} |"
        )

    for tag in ("ckpt_best_val", "ckpt_ep1", "ckpt_ep2", "ckpt_ep3", "ckpt_end"):
        present_keys = [k for k in ordered_keys if tag in arms_data[k].get("checkpoints", {})]
        if not present_keys:
            continue
        lines.extend(
            [
                "",
                f"## 2. OOD Failure Attribution — `{tag}` (`Top-1 / Top-3 / Top-5`, `(w1)` = `|offset|≤1`)",
                "",
                "| Arm | Readout | Who&When HC (`n=58`) | TE-GAIA (`n=74`) | TE-AB (`n=16`) | TE-M1 Pooled (`n=90`) | MP-Bench maj≥2 (`n=88`) | MP-Bench union (`n=100`) |",
                "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k in present_keys:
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

    if seed_stats:
        lines.extend(
            [
                "",
                "## 3. Multi-Seed Confirmation (`mean ± std`, `ckpt_best_val`)",
                "",
                "| Group (`n` seeds) | Val AUROC / PairAcc | Readout | WW-HC Top-1 (`w1`) | TE-M1 Top-1 / Top-3 / Top-5 | MP-Bench maj≥2 Top-1 | MP-Bench union Top-1 |",
                "| --- | :---: | --- | :---: | :---: | :---: | :---: |",
            ]
        )
        for gname, gd in seed_stats.items():
            cb = gd["checkpoints"]["ckpt_best_val"]
            val_s = f"{cb['val_auroc_mean']:.3f}±{cb['val_auroc_std']:.3f} / {cb['val_pair_acc_mean']:.3f}±{cb['val_pair_acc_std']:.3f}"
            for ro in ("prob_drop", "logit_drop", "first_thresh_05"):
                ww = cb["ood"]["who_and_when_hc"][ro]
                te = cb["ood"]["traceelephant_m1_pooled"][ro]
                m2 = cb["ood"]["mp_bench_maj2"][ro]
                mu = cb["ood"]["mp_bench_union"][ro]
                lines.append(
                    f"| `{gname}` (`n={gd['n_seeds']}`) | {val_s} | `{ro}` | "
                    f"{ww['top1_mean']:.3f}±{ww['top1_std']:.3f} ({ww['w1_mean']:.3f}±{ww['w1_std']:.3f}) | "
                    f"{te['top1_mean']:.3f}±{te['top1_std']:.3f} / {te['top3_mean']:.3f}±{te['top3_std']:.3f} / {te['top5_mean']:.3f}±{te['top5_std']:.3f} | "
                    f"{m2['top1_mean']:.3f}±{m2['top1_std']:.3f} | {mu['top1_mean']:.3f}±{mu['top1_std']:.3f} |"
                )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return suite


def main() -> int:
    ap = argparse.ArgumentParser(description="C009 Exp 5: recipe_confirm_and_opt")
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
    arms = build_arm_configs(cfg, smoke=bool(args.smoke))
    arm_order = list(arms.keys())

    raw_anchors = params.get("anchors") or {}
    anchors = {str(k): Path(str(v)) for k, v in raw_anchors.items()} if not args.smoke else {}
    seed_groups = params.get("seed_groups") or {}

    if args.eval_only:
        aggregate_suite(out_dir, arm_order, anchors=anchors, seed_groups=seed_groups)
        print((out_dir / "summary.md").read_text(encoding="utf-8"))
        return 0

    data_root = Path(params["smoke_data_dir"] if args.smoke else params["data_dir"])
    val_file = data_root / "val_mixed.jsonl"
    eval_dir = data_root / "eval"

    targets = arm_order if args.arm == "all" else [args.arm]
    for name in targets:
        if name not in arms:
            raise ValueError(f"Unknown --arm {name!r}; expected one of {arm_order} or 'all'")
        run_single_gpu_agentic_arm(
            arms[name],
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
        aggregate_suite(out_dir, arm_order, anchors=anchors, seed_groups=seed_groups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
