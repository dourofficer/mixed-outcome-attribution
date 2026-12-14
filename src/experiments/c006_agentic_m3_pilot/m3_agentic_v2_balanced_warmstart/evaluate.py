"""Evaluate scored C006 v2 M3 checkpoints (ep0, ep1, ep2) on Top-1 / Top-3 / Top-5 across 4 OOD benchmarks.

Inputs
    config          resolved YAML config
    out             experiment output directory with scores/<tag>/shard_*.jsonl
    tags            checkpoint tags to evaluate (default: ep0 ep1 ep2)

Outputs
    results.json    structured Top-1 / Top-3 / Top-5 metrics + per-agent & logit diagnostics
    summary.md      human-readable comparison table across ep0/ep1/ep2, splits, and readouts
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.utils.agentic_m3 import compute_agentic_readouts, eval_topk_hit


READOUTS = ("prob_drop", "first_error_post", "neg_logit")
EVAL_SPLITS = (
    "who_and_when_hc",
    "traceelephant_m1_gaia",
    "traceelephant_m1_ab",
    "mp_bench_m1_gaia",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_scored_tag(score_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for p in sorted(score_dir.glob("shard_*.jsonl")):
        for row in _load_jsonl(p):
            by_key[(str(row["split"]), str(row["id"]))] = row
    return by_key


def _logit_profile(rows: list[dict[str, Any]], scored: dict[tuple[str, str], dict[str, Any]], split: str) -> dict[str, float]:
    firsts, mids, lasts, bags = [], [], [], []
    for r in rows:
        sc = scored[(split, str(r["id"]))]
        z = np.asarray(sc["validity_logits"], dtype=np.float64)
        m = np.asarray(sc["scoreable_mask"], dtype=bool)
        zs = z[m] if np.any(m) else z
        bags.append(float(sc["bag_logit"]))
        if len(zs) >= 3:
            firsts.append(float(zs[0]))
            mids.append(float(np.mean(zs[1:-1])))
            lasts.append(float(zs[-1]))
    return {
        "bag_logit_mean": round(float(np.mean(bags)), 3) if bags else float("nan"),
        "z_first": round(float(np.mean(firsts)), 3) if firsts else float("nan"),
        "z_mid": round(float(np.mean(mids)), 3) if mids else float("nan"),
        "z_last": round(float(np.mean(lasts)), 3) if lasts else float("nan"),
    }


def _eval_split_for_tag(
    rows: list[dict[str, Any]],
    scored: dict[tuple[str, str], dict[str, Any]],
    split: str,
    target_key: str,
) -> dict[str, Any]:
    targets_list: list[list[int]] = []
    masks_list: list[list[bool]] = []
    ro_scores: dict[str, list[np.ndarray]] = {ro: [] for ro in READOUTS}
    kept_rows: list[dict[str, Any]] = []

    for r in rows:
        t_steps = [int(t) for t in r.get(target_key, [])]
        if not t_steps:
            continue
        sc = scored[(split, str(r["id"]))]
        ro = compute_agentic_readouts(sc["validity_logits"], sc["scoreable_mask"])
        for name in READOUTS:
            ro_scores[name].append(ro[name])
        targets_list.append(t_steps)
        masks_list.append(list(sc["scoreable_mask"]))
        kept_rows.append(r)

    by_readout: dict[str, Any] = {}
    for name in READOUTS:
        by_readout[name] = eval_topk_hit(ro_scores[name], targets_list, masks_list, ks=(1, 3, 5))

    by_agent: dict[str, Any] = {}
    if kept_rows and kept_rows[0].get("mistake_agent"):
        groups: dict[str, list[int]] = collections.defaultdict(list)
        for i, r in enumerate(kept_rows):
            ag = str(r.get("mistake_agent") or "unknown").strip().lower()
            if "websurfer" in ag:
                ag = "WebSurfer"
            elif "orch" in ag:
                ag = "Orchestrator"
            elif "file" in ag:
                ag = "FileSurfer"
            elif "coder" in ag or "assistant" in ag:
                ag = "Coder/Assistant"
            groups[ag].append(i)
        for ag, idxs in sorted(groups.items(), key=lambda x: -len(x[1])):
            by_agent[ag] = {
                ro: eval_topk_hit(
                    [ro_scores[ro][i] for i in idxs],
                    [targets_list[i] for i in idxs],
                    [masks_list[i] for i in idxs],
                    ks=(1, 3, 5),
                )["top_k"]
                for ro in READOUTS
            }
            by_agent[ag]["n"] = len(idxs)

    return {
        "n": len(kept_rows),
        "readouts": by_readout,
        "random_top_k": by_readout["prob_drop"]["random_top_k"],
        "logit_profile": _logit_profile(kept_rows, scored, split),
        "by_mistake_agent": by_agent,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tags", nargs="+", default=["ep0", "ep1", "ep2"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    params = cfg["params"]
    by_ds = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    eval_dir = Path(params["smoke_eval_dir"] if args.smoke else by_ds["agentic_eval_benchmarks_v1"]["output_dir"])

    eval_rows: dict[str, list[dict[str, Any]]] = {}
    for sname in EVAL_SPLITS:
        rows = _load_jsonl(eval_dir / f"{sname}.jsonl")
        if args.smoke:
            rows = rows[: int(params["smoke_eval_per_split"])]
        eval_rows[sname] = rows

    eval_views = [
        ("who_and_when_hc", "who_and_when_hc", "target_steps"),
        ("traceelephant_m1_gaia", "traceelephant_m1_gaia", "target_steps"),
        ("traceelephant_m1_ab", "traceelephant_m1_ab", "target_steps"),
        ("mp_bench_m1_maj2", "mp_bench_m1_gaia", "target_steps_maj2"),
        ("mp_bench_m1_union", "mp_bench_m1_gaia", "target_steps_union"),
    ]

    results: dict[str, Any] = {"smoke": bool(args.smoke), "tags": {}}
    train_metrics_path = args.out / "checkpoints" / "train_metrics.json"
    if train_metrics_path.exists():
        results["train_metrics"] = json.loads(train_metrics_path.read_text(encoding="utf-8"))

    for tag in args.tags:
        scored = _load_scored_tag(args.out / "scores" / tag)
        tag_res: dict[str, Any] = {}
        for view_name, split_name, target_key in eval_views:
            missing = [str(r["id"]) for r in eval_rows[split_name] if (split_name, str(r["id"])) not in scored]
            if missing:
                raise RuntimeError(f"Tag {tag} split {split_name} missing {len(missing)} scored rows (e.g. {missing[:3]})")
            tag_res[view_name] = _eval_split_for_tag(eval_rows[split_name], scored, split_name, target_key)
        results["tags"][tag] = tag_res

    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# C006 `m3_agentic_v2_balanced_warmstart` Results (Top-1 / Top-3 / Top-5)",
        "",
        f"- **Smoke:** `{args.smoke}`",
    ]
    if "train_metrics" in results:
        tm = results["train_metrics"]
        lines.append(f"- **Warm-start:** `{tm.get('warm_start_ckpt', 'none')}`")
        for ep in tm.get("epochs", []):
            lines.append(
                f"- **Epoch {ep['epoch']}:** raw BCE `{ep['mean_raw_bce']:.4f}`, "
                f"train outcome acc `{ep['mean_acc05']:.3f}`, "
                f"train `z_first/mid/last` `{ep['mean_z_first']:+.2f}/{ep['mean_z_mid']:+.2f}/{ep['mean_z_last']:+.2f}` "
                f"(`{ep['epoch_min']:.1f}` min, peak VRAM `{ep['peak_vram_gb']:.1f}` GB)"
            )
    lines += [
        "",
        "## Benchmark Top-1 / Top-3 / Top-5 Accuracy",
        "",
        "| Epoch | Readout | Who&When HC (`n=58`) | TraceElephant GAIA (`n=74`) | TraceElephant AB (`n=16`) | MP-Bench maj≥2 (`n=88`) | MP-Bench union (`n=100`) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    ref_tag = args.tags[0]
    rand_cells = []
    for view_name, _, _ in eval_views:
        rk = results["tags"][ref_tag][view_name]["random_top_k"]
        rand_cells.append(f"{rk['top1']:.3f} / {rk['top3']:.3f} / {rk['top5']:.3f}")
    lines.append("| *Random* | *uniform* | " + " | ".join(rand_cells) + " |")

    for tag in args.tags:
        for ro in READOUTS:
            cells = []
            for view_name, _, _ in eval_views:
                tk = results["tags"][tag][view_name]["readouts"][ro]["top_k"]
                cells.append(f"{tk['top1']:.3f} / {tk['top3']:.3f} / {tk['top5']:.3f}")
            lines.append(f"| `{tag}` | `{ro}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Position & Logit Diagnostics (Diagnosing Shortcuts & Collapse)",
        "",
        "| Epoch | Split | Bag `z` | `z_first / z_mid / z_last` | `prob_drop` off (rel_pos) | `first_error_post` off (rel_pos) | `neg_logit` off (rel_pos) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag in args.tags:
        for view_name, _, _ in eval_views:
            item = results["tags"][tag][view_name]
            lp = item["logit_profile"]
            r_pd = item["readouts"]["prob_drop"]
            r_fp = item["readouts"]["first_error_post"]
            r_nl = item["readouts"]["neg_logit"]
            lines.append(
                f"| `{tag}` | `{view_name}` | {lp['bag_logit_mean']:+.2f} | "
                f"{lp['z_first']:+.2f} / {lp['z_mid']:+.2f} / {lp['z_last']:+.2f} | "
                f"{r_pd['mean_offset_top1']:+.1f} ({r_pd['mean_rel_pos_top1']:.2f}) | "
                f"{r_fp['mean_offset_top1']:+.1f} ({r_fp['mean_rel_pos_top1']:.2f}) | "
                f"{r_nl['mean_offset_top1']:+.1f} ({r_nl['mean_rel_pos_top1']:.2f}) |"
            )

    # Per-mistake_agent breakdown for ep1 and ep2 (or last two tags)
    for show_tag in args.tags[-2:] if len(args.tags) >= 2 else args.tags:
        lines += ["", f"## Per-Mistake-Agent Breakdown (`{show_tag}`, Top-1 / Top-3 / Top-5)", ""]
        for view_name in ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab"):
            ba = results["tags"][show_tag][view_name].get("by_mistake_agent") or {}
            if not ba:
                continue
            lines.append(f"### `{view_name}`")
            lines.append("| Mistake Agent | n | `prob_drop` | `first_error_post` | `neg_logit` |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for ag, d in ba.items():
                c_pd = d["prob_drop"]
                c_fp = d["first_error_post"]
                c_nl = d["neg_logit"]
                lines.append(
                    f"| `{ag}` | {d['n']} | {c_pd['top1']:.3f}/{c_pd['top3']:.3f}/{c_pd['top5']:.3f} | "
                    f"{c_fp['top1']:.3f}/{c_fp['top3']:.3f}/{c_fp['top5']:.3f} | "
                    f"{c_nl['top1']:.3f}/{c_nl['top3']:.3f}/{c_nl['top5']:.3f} |"
                )
            lines.append("")

    summary_text = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
