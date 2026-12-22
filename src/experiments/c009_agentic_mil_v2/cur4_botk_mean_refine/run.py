"""Run and summarize C009 Exp 7 (cur4_botk_mean_refine, Stage B): clean zero-filler cur4 sym_botk_mean refinement.

Inputs
    --config     resolved YAML config specifying clean cur4 arms (k3_bt05, k5_bt05, k3_lr1e5, k3_nofinal)
    --out        output directory (assets/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine[/smoke])
    --arm        arm name or 'all'
    --eval-only  aggregate completed arms + Wave 4a/Exp 6 anchors across ckpt_ep1/2/3 & ckpt_best_val,
                 including label-free same_role_drop, runmax_drop, and post-hoc no-NextSpeaker WW-HC diagnostics
    --smoke      fast 1-GPU smoke verification

Outputs
    <arm>/checkpoints/, <arm>/scores/, <arm>/arm_results.json
    results.json, summary.md
"""

from __future__ import annotations

import argparse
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
            topk=int(spec.get("topk", 3)),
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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _canon_role(step: dict[str, Any]) -> str:
    ag = str(step.get("canonical_agent") or step.get("agent") or "Other")
    if ag.startswith("Orchestrator"):
        return "Orchestrator"
    if ag in ("Assistant", "Coder"):
        return "Coder"
    return ag


def _is_next_speaker(step: dict[str, Any]) -> bool:
    txt = (step.get("content") or "").strip()
    return txt.startswith("Next speaker ") and len(txt) < 80


def compute_extra_readout_metrics(
    score_dir: Path,
    tag: str,
    eval_raw: dict[str, list[dict[str, Any]]],
) -> dict[str, float]:
    """Compute Stage-A label-free readouts: WW_raw same_role_drop, WW_noNS logit/prob_drop, MP2 runmax_drop."""
    out: dict[str, float] = {}
    ww_p = score_dir / f"{tag}_who_and_when_hc.jsonl"
    if ww_p.exists():
        raw_by_id = {r["id"]: r for r in eval_raw["who_and_when_hc"]}
        srows = _read_jsonl(ww_p)
        sr_hit = nons_ld_hit = nons_pd_hit = nons_ld_t5 = 0
        for sr in srows:
            raw = raw_by_id[sr["id"]]
            gt = int(raw["target_steps"][0])
            z = sr["step_logits"]
            idx = [i for i, m in enumerate(sr["scoreable_mask"]) if m]
            zv = np.array([float(z[i]) for i in idx], dtype=float)
            roles = [_canon_role(raw["steps"][i]) for i in idx]
            sv = np.empty_like(zv)
            last_r: dict[str, float] = {}
            for j, rl in enumerate(roles):
                sv[j] = (last_r[rl] - zv[j]) if rl in last_r else ((zv[j - 1] - zv[j]) if j > 0 else -zv[j])
                last_r[rl] = zv[j]
            if idx[int(np.argmax(sv))] == gt:
                sr_hit += 1

            idx2 = [i for i in idx if not _is_next_speaker(raw["steps"][i])]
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
            ord_ld = [idx2[j] for j in np.argsort(-ld2, kind="stable")]
            ord_pd = [idx2[j] for j in np.argsort(-pd2, kind="stable")]
            if ord_ld[0] == gt:
                nons_ld_hit += 1
            if gt in ord_ld[:5]:
                nons_ld_t5 += 1
            if ord_pd[0] == gt:
                nons_pd_hit += 1
        n = max(1, len(srows))
        out["ww_raw_same_role_t1"] = round(sr_hit / n, 4)
        out["ww_noNS_logit_t1"] = round(nons_ld_hit / n, 4)
        out["ww_noNS_logit_t5"] = round(nons_ld_t5 / n, 4)
        out["ww_noNS_prob_t1"] = round(nons_pd_hit / n, 4)

    mp_p = score_dir / f"{tag}_mp_bench_m1_gaia.jsonl"
    if mp_p.exists():
        raw_by_id = {r["id"]: r for r in eval_raw["mp_bench_m1_gaia"]}
        srows = _read_jsonl(mp_p)
        rm_hit = n_mp = 0
        for sr in srows:
            raw = raw_by_id[sr["id"]]
            targets = set(raw.get("target_steps_maj2") or [])
            if not targets:
                continue
            n_mp += 1
            z = sr["step_logits"]
            idx = [i for i, m in enumerate(sr["scoreable_mask"]) if m]
            zv = np.array([float(z[i]) for i in idx], dtype=float)
            rm = np.empty_like(zv)
            mx = zv[0]
            rm[0] = -zv[0]
            for j in range(1, len(zv)):
                rm[j] = mx - zv[j]
                if zv[j] > mx:
                    mx = zv[j]
            if idx[int(np.argmax(rm))] in targets:
                rm_hit += 1
        out["mp2_runmax_t1"] = round(rm_hit / max(1, n_mp), 4)
    return out


def _fmt_tk(ood: dict[str, Any], split: str, readout: str, *, include_w1: bool = False) -> str:
    node = ood.get(split, {}).get(readout, {})
    d = node.get("top_k")
    if not d:
        return "—"
    base = f"{d['top1']:.3f}/{d['top3']:.3f}/{d['top5']:.3f}"
    if include_w1 and "within1_top1" in node:
        return f"{base} ({node['within1_top1']:.3f})"
    return base


def aggregate_suite(
    out_dir: Path,
    arm_names: Sequence[str],
    eval_dir: Path,
    *,
    anchors: dict[str, Path] | None = None,
) -> dict[str, Any]:
    eval_raw = {
        s: _read_jsonl(eval_dir / f"{s}.jsonl")
        for s in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab", "mp_bench_m1_gaia")
        if (eval_dir / f"{s}.jsonl").exists()
    }
    arms_data: dict[str, Any] = {}
    score_dirs: dict[str, Path] = {}
    ordered_keys: list[str] = []
    for k, p in (anchors or {}).items():
        if p.exists():
            arms_data[k] = json.loads(p.read_text(encoding="utf-8"))
            score_dirs[k] = p.parent / "scores"
            ordered_keys.append(k)
    for name in arm_names:
        p = out_dir / name / "arm_results.json"
        if p.exists():
            arms_data[name] = json.loads(p.read_text(encoding="utf-8"))
            score_dirs[name] = p.parent / "scores"
            ordered_keys.append(name)

    extra_by_arm_tag: dict[str, dict[str, dict[str, float]]] = {}
    for k in ordered_keys:
        extra_by_arm_tag[k] = {}
        for tag in ("ckpt_ep1", "ckpt_best_val", "ckpt_ep2", "ckpt_ep3"):
            if tag in arms_data[k].get("checkpoints", {}):
                extra_by_arm_tag[k][tag] = compute_extra_readout_metrics(score_dirs[k], tag, eval_raw)

    ranked = sorted(
        [(k, v) for k, v in arms_data.items() if k in arm_names],
        key=lambda kv: float(kv[1]["checkpoints"]["ckpt_best_val"]["val_mixed"]["val_composite"]),
        reverse=True,
    )
    val_winner = ranked[0][0] if ranked else None

    suite = {
        "n_new_arms_complete": sum(1 for k in arm_names if k in arms_data),
        "val_selected_winner": val_winner,
        "extra_readouts": extra_by_arm_tag,
        "arms": arms_data,
    }
    (out_dir / "results.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")

    lines = [
        "# C009 Exp 7 (`cur4_botk_mean_refine`, Stage B) Summary",
        "",
        f"- **Completed new arms:** `{suite['n_new_arms_complete']}/{len(arm_names)}` | **Val-selected new winner:** `{val_winner}`",
        "",
        "## 1. Held-Out Validation (`val_mixed`) & Stage-A Extra Readouts (`same_role_drop`, `noNS`, `runmax`)",
        "",
        "| Arm | Checkpoint | Val AUROC / PairAcc | Pos FP | Int-Last z | WW_raw `same_role` | WW_noNS `logit` (`T5`) | WW_noNS `prob` | MP2 `runmax` |",
        "| --- | --- | :---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for k in ordered_keys:
        for tag in ("ckpt_ep1", "ckpt_best_val", "ckpt_ep2", "ckpt_ep3"):
            if tag not in arms_data[k].get("checkpoints", {}):
                continue
            vm = arms_data[k]["checkpoints"][tag]["val_mixed"]
            ex = extra_by_arm_tag[k].get(tag, {})
            lines.append(
                f"| `{k}` | `{tag}` | {vm['val_auroc']:.4f} / {vm['val_pair_acc']:.4f} | {vm['pos_fp']:.3f} | "
                f"{vm['interior_minus_last_z']:+.2f} | {ex.get('ww_raw_same_role_t1', 0.0):.3f} | "
                f"{ex.get('ww_noNS_logit_t1', 0.0):.3f} ({ex.get('ww_noNS_logit_t5', 0.0):.3f}) | "
                f"{ex.get('ww_noNS_prob_t1', 0.0):.3f} | {ex.get('mp2_runmax_t1', 0.0):.3f} |"
            )

    for tag in ("ckpt_ep1", "ckpt_best_val", "ckpt_ep2", "ckpt_ep3"):
        present = [k for k in ordered_keys if tag in arms_data[k].get("checkpoints", {})]
        if not present:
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
        for k in present:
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
    ap = argparse.ArgumentParser(description="C009 Exp 7: cur4_botk_mean_refine (Stage B)")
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
    data_root = Path(params["smoke_data_dir"] if args.smoke else params["data_dir"])
    val_file = data_root / "val_mixed.jsonl"
    eval_dir = data_root / "eval"

    raw_anchors = params.get("anchors") or {}
    anchors = {str(k): Path(str(v)) for k, v in raw_anchors.items()} if not args.smoke else {}

    if args.eval_only:
        aggregate_suite(out_dir, arm_order, eval_dir, anchors=anchors)
        print((out_dir / "summary.md").read_text(encoding="utf-8"))
        return 0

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
        aggregate_suite(out_dir, arm_order, eval_dir, anchors=anchors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
