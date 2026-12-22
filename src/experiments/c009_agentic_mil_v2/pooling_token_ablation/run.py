"""Run and summarize C009 Exp 3 (pooling_token_ablation): step embedding & token selection ablation.

Inputs
    --config     resolved YAML config specifying winning curation_name from Exp 2, model, and metrics
    --out        output directory (assets/experiments/c009_agentic_mil_v2/pooling_token_ablation[/smoke])
    --arm        specific pooling arm ('mean_all', 'action_only_mean', 'action_status_mean', 'learned_token_attn') or 'all'
    --eval-only  aggregate completed arms alongside Exp 2's last_token anchor into results.json and summary.md
    --smoke      fast 1-GPU smoke verification

Outputs
    <arm>/checkpoints/, <arm>/scores/, <arm>/arm_results.json
    results.json, summary.md   side-by-side comparison including Exp 2 last_token anchor + WebSurfer/Orchestrator slices
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from src.utils.agentic_mil_engine import AgenticArmConfig, run_single_gpu_agentic_arm


ARM_SPECS: dict[str, tuple[str, bool]] = {
    "last_token_nofinal": ("last_token", True),
    "mean_all_nofinal": ("mean_all", True),
    "action_only_mean_nofinal": ("action_only_mean", True),
    "learned_token_attn_nofinal": ("learned_token_attn", True),
    "action_status_mean_nofinal": ("action_status_mean", True),
}

ARM_ORDER = (
    "last_token_nofinal",
    "mean_all_nofinal",
    "action_only_mean_nofinal",
    "learned_token_attn_nofinal",
)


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
    cur_name = str(params["curation_name"])
    train_file = str(data_root / "curations" / f"{cur_name}.jsonl")

    arms: dict[str, AgenticArmConfig] = {}
    for arm_name, (mode, drop_final) in ARM_SPECS.items():
        arms[arm_name] = AgenticArmConfig(
            name=arm_name,
            train_file=train_file,
            pooling_mode=mode,
            objective=str(params.get("objective", "softmin")),
            kappa=float(params.get("kappa", 1.0)),
            topk=int(params.get("topk", 3)),
            pairwise_bt_weight=float(params.get("pairwise_bt_weight", 0.0)),
            warm_start_ckpt=params.get("warm_start_ckpt"),
            drop_leading_user_step=bool(params.get("drop_leading_user_step", True)),
            drop_final_answer_turn=bool(drop_final),
            use_canonical_agents=bool(params.get("use_canonical_agents", True)),
            strip_terminate=bool(params.get("strip_terminate", True)),
            num_epochs=int(params.get("num_epochs", 3)),
            batch_size=int(params.get("batch_size", 16)),
            lr_lora=float(params.get("lr_lora", 2e-5)),
            lr_head=float(params.get("lr_head", 1e-4)),
            weight_decay=float(params.get("weight_decay", 0.05)),
            warmup_ratio=float(params.get("warmup_ratio", 0.10)),
            max_grad_norm=float(params.get("max_grad_norm", 1.0)),
            max_seq_len=int(model_cfg["max_seq_len"]),
            eval_max_seq_len=int(model_cfg["eval_max_seq_len"]),
            obs_max_tokens=int(trunc["obs_max_tokens"]),
            reason_max_tokens=int(trunc["reason_max_tokens"]),
            head_ratio=float(trunc["head_ratio"]),
            eval_every_steps=int(params.get("eval_every_steps", 0)),
            seed=int(params.get("seed", 20261218)),
        )
    return arms


def _fmt_tk(ood: dict[str, Any], split: str, readout: str) -> str:
    d = ood.get(split, {}).get(readout, {}).get("top_k")
    if not d:
        return "—"
    return f"{d['top1']:.3f}/{d['top3']:.3f}/{d['top5']:.3f}"


def _fmt_agent_slice(ood: dict[str, Any], split: str, readout: str, agent: str) -> str:
    d = ood.get(split, {}).get(readout, {}).get("by_mistake_agent_top1", {}).get(agent)
    if not d:
        return "—"
    return f"{d['top1']:.3f} ({d['n']})"


def aggregate_suite(
    out_dir: Path,
    *,
    anchor_path: Path | None = None,
    arm_names: Sequence[str] = ARM_ORDER,
) -> dict[str, Any]:
    arms_data: dict[str, Any] = {}
    ordered_keys: list[str] = []
    if anchor_path is not None and anchor_path.exists():
        arms_data["last_token_anchor"] = json.loads(anchor_path.read_text(encoding="utf-8"))
        ordered_keys.append("last_token_anchor")
    for name in arm_names:
        p = out_dir / name / "arm_results.json"
        if p.exists():
            arms_data[name] = json.loads(p.read_text(encoding="utf-8"))
            ordered_keys.append(name)

    ranked = sorted(
        arms_data.items(),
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
        "# C009 Exp 3 (`pooling_token_ablation`) Summary",
        "",
        f"- **Completed new arms:** `{suite['n_new_arms_complete']}/{len(arm_names)}` | **Val-selected winner (strictly held-out `val_mixed`):** `{val_winner}`",
        "",
        "## 1. Held-Out Validation (`val_mixed`) & Anti-Drift Diagnostics",
        "",
        "| Pooling Arm | Best Step / Total | Val AUROC (best / end) | Val PairAcc (best / end) | Pos FP (best) | Int-Last z (best) | Fail Min RelPos (best) | Peak VRAM |",
        "| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ordered_keys:
        ad = arms_data[name]
        vb = ad["checkpoints"]["ckpt_best_val"]["val_mixed"]
        ve = ad["checkpoints"]["ckpt_end"]["val_mixed"]
        lines.append(
            f"| `{name}` | {ad['best_val_step']} / {ad['total_opt_steps']} | "
            f"{vb['val_auroc']:.4f} / {ve['val_auroc']:.4f} | {vb['val_pair_acc']:.4f} / {ve['val_pair_acc']:.4f} | "
            f"{vb['pos_fp']:.3f} | {vb['interior_minus_last_z']:+.2f} | {vb['fail_min_relpos_mean']:.3f} | {ad['peak_vram_gb']:.1f} GB |"
        )

    for tag in ("ckpt_best_val", "ckpt_end"):
        lines += [
            "",
            f"## 2. OOD Failure Attribution — `{tag}` (`Top-1 / Top-3 / Top-5` + `WebSurfer`/`Orchestrator` Top-1)",
            "",
            "| Pooling Arm | Readout | Who&When HC (`n=58`) | TE-GAIA (`n=74`) | TE-AB (`n=16`) | TE-M1 Pooled (`n=90`) | MP-Bench maj≥2 (`n=88`) | MP-Bench union (`n=100`) | TE WS / Orch Top-1 |",
            "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for name in ordered_keys:
            if tag not in arms_data[name]["checkpoints"]:
                continue
            ood = arms_data[name]["checkpoints"][tag]["ood"]
            for ro in ("prob_drop", "first_error_post", "first_thresh_05", "logit_drop", "neg_logit"):
                ws_s = _fmt_agent_slice(ood, "traceelephant_m1_pooled", ro, "WebSurfer")
                or_s = _fmt_agent_slice(ood, "traceelephant_m1_pooled", ro, "Orchestrator")
                lines.append(
                    f"| `{name}` | `{ro}` | {_fmt_tk(ood, 'who_and_when_hc', ro)} | "
                    f"{_fmt_tk(ood, 'traceelephant_m1_gaia', ro)} | {_fmt_tk(ood, 'traceelephant_m1_ab', ro)} | "
                    f"{_fmt_tk(ood, 'traceelephant_m1_pooled', ro)} | {_fmt_tk(ood, 'mp_bench_maj2', ro)} | "
                    f"{_fmt_tk(ood, 'mp_bench_union', ro)} | {ws_s} / {or_s} |"
                )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return suite


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", type=str, default="all")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    params = cfg["params"]
    model_cfg = _get_setup(cfg, "model")
    data_root = Path(params["smoke_data_dir"] if args.smoke else params["data_dir"])
    val_file = data_root / "val_mixed.jsonl"
    eval_dir = data_root / "eval"
    anchor_p = Path(params["anchor_arm_results"]) if params.get("anchor_arm_results") else None

    if args.eval_only:
        suite = aggregate_suite(args.out, anchor_path=None if args.smoke else anchor_p)
        print((args.out / "summary.md").read_text(encoding="utf-8"))
        return 0 if suite["n_new_arms_complete"] > 0 else 1

    arms = build_arm_configs(cfg, smoke=bool(args.smoke))
    if args.arm == "all":
        to_run = [ARM_ORDER[0]] if args.smoke else list(ARM_ORDER)
    else:
        if args.arm not in arms:
            raise ValueError(f"Unknown --arm {args.arm!r}; expected one of {list(arms.keys())} or 'all'")
        to_run = [args.arm]

    for arm_name in to_run:
        run_single_gpu_agentic_arm(
            arms[arm_name],
            model_cfg=model_cfg,
            val_file=val_file,
            eval_dir=eval_dir,
            out_dir=args.out,
            smoke=bool(args.smoke),
            smoke_train_traces=int(params.get("smoke_train_traces", 8)),
            smoke_val_traces=int(params.get("smoke_val_traces", 8)),
            smoke_eval_per_split=int(params.get("smoke_eval_per_split", 4)),
            smoke_max_seq_len=int(params.get("smoke_max_seq_len", 4096)),
        )

    if args.arm == "all" or all((args.out / a / ".done").exists() for a in ARM_ORDER):
        aggregate_suite(args.out, anchor_path=None if args.smoke else anchor_p, arm_names=to_run if args.smoke else ARM_ORDER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
