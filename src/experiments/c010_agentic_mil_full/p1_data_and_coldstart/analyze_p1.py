"""Aggregate C010 Pillar 1 arms and compute Q1-Q4 decision tables + outcome-only val correlations.

Inputs
    --out-dir    experiment output root (assets/experiments/c010_agentic_mil_full/p1_data_and_coldstart[/smoke])

Outputs
    <out-dir>/results.json    structured Q1 (cold vs warm), Q2 (mixed vs disjoint), Q3 (val Spearman/Pearson), Q4 (epochs)
    <out-dir>/summary.md      human-readable decision report
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _rankdata(xs: Sequence[float]) -> np.ndarray:
    """Average-tie rank transform (no scipy dependency required)."""
    arr = np.asarray(xs, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3:
        return float("nan")
    return pearson_r(_rankdata(a), _rankdata(b))


def compute_val_ood_correlations(
    eval_points: Sequence[dict[str, Any]],
    *,
    val_keys: Sequence[str] = ("val_auroc", "val_pair_acc", "val_interior_auroc", "val_interior_pair_acc", "val_composite"),
    ood_key: str = "ood_mean_top1",
) -> dict[str, dict[str, float]]:
    """Compute Spearman rho and Pearson r between each outcome-only validation metric and OOD Top-1."""
    ys = [float(p.get(ood_key, float("nan"))) for p in eval_points]
    out: dict[str, dict[str, float]] = {}
    for vk in val_keys:
        xs = [float(p.get("val", {}).get(vk, float("nan"))) for p in eval_points]
        n_valid = sum(1 for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y))
        out[vk] = {
            "n": int(n_valid),
            "spearman_rho": round(spearman_rho(xs, ys), 4) if n_valid >= 3 else float("nan"),
            "pearson_r": round(pearson_r(xs, ys), 4) if n_valid >= 3 else float("nan"),
        }
    return out


def _extract_ood_summary(ood_dict: dict[str, Any], readout: str = "logit_drop_z0") -> dict[str, float]:
    out: dict[str, float] = {}
    t1s: list[float] = []
    t3s: list[float] = []
    t5s: list[float] = []
    for sp, res in sorted(ood_dict.items()):
        if sp.endswith("_recast124"):
            continue
        ro = (res.get("readouts") or {}).get(readout) or {}
        if "top1" in ro:
            t1 = float(ro["top1"])
            t3 = float(ro["top3"])
            t5 = float(ro["top5"])
            out[f"{sp}_t1"] = t1
            out[f"{sp}_t3"] = t3
            out[f"{sp}_t5"] = t5
            t1s.append(t1)
            t3s.append(t3)
            t5s.append(t5)
    out["ood_mean_top1"] = float(np.mean(t1s)) if t1s else float("nan")
    out["ood_mean_top3"] = float(np.mean(t3s)) if t3s else float("nan")
    out["ood_mean_top5"] = float(np.mean(t5s)) if t5s else float("nan")
    return out


def analyze_p1(out_dir: Path, *, primary_readout: str = "logit_drop_z0") -> dict[str, Any]:
    arms_root = out_dir / "arms"
    arm_files = sorted(arms_root.glob("*/arm_results.json")) if arms_root.is_dir() else []
    loaded: dict[str, dict[str, Any]] = {}
    for p in arm_files:
        rec = json.loads(p.read_text(encoding="utf-8"))
        loaded[str(rec["arm"])] = rec

    by_sys_points: dict[str, list[dict[str, Any]]] = {"m1": [], "captain": []}
    arm_tables: dict[str, Any] = {}

    for arm_name, rec in sorted(loaded.items()):
        sys_key = str(rec["system_key"])
        hist = rec.get("eval_history") or []
        pts: list[dict[str, Any]] = []
        for h in hist:
            ep = float(h.get("epoch", 0.0))
            ood_ld0 = _extract_ood_summary(h.get("ood") or {}, readout=primary_readout)
            ood_ld = _extract_ood_summary(h.get("ood") or {}, readout="logit_drop")
            pt = {
                "arm": arm_name,
                "epoch": ep,
                "step": int(h.get("step", 0)),
                "val": h.get("val") or {},
                "ood_mean_top1": ood_ld0["ood_mean_top1"],
                "ood_mean_top3": ood_ld0["ood_mean_top3"],
                "ood_mean_top5": ood_ld0["ood_mean_top5"],
                "ood_ld0": ood_ld0,
                "ood_ld": ood_ld,
            }
            pts.append(pt)
            if ep > 0.0:
                by_sys_points.setdefault(sys_key, []).append(pt)

        # Selection summary by each val metric + oracle peak (ep > 0)
        nz = [p for p in pts if p["epoch"] > 0.0]
        sel: dict[str, Any] = {}
        if nz:
            for vk in ("val_auroc", "val_pair_acc", "val_interior_auroc", "val_composite"):
                best_p = max(nz, key=lambda p: float(p["val"].get(vk, -1.0)))
                sel[f"best_by_{vk}"] = {
                    "epoch": best_p["epoch"],
                    "val_score": best_p["val"].get(vk),
                    "ood_mean_top1": round(best_p["ood_mean_top1"], 4),
                    "ood_ld0": best_p["ood_ld0"],
                }
            oracle_p = max(nz, key=lambda p: p["ood_mean_top1"])
            sel["oracle_peak"] = {
                "epoch": oracle_p["epoch"],
                "ood_mean_top1": round(oracle_p["ood_mean_top1"], 4),
                "ood_ld0": oracle_p["ood_ld0"],
            }
            sel["final"] = {
                "epoch": nz[-1]["epoch"],
                "ood_mean_top1": round(nz[-1]["ood_mean_top1"], 4),
                "ood_ld0": nz[-1]["ood_ld0"],
            }
        arm_tables[arm_name] = {"system_key": sys_key, "selections": sel, "curve": pts}

    correlations = {
        sk: compute_val_ood_correlations(pts) for sk, pts in by_sys_points.items() if pts
    }
    all_pts = [p for pts in by_sys_points.values() for p in pts]
    if all_pts:
        correlations["all_combined"] = compute_val_ood_correlations(all_pts)

    results = {
        "primary_readout": primary_readout,
        "arms_completed": sorted(loaded.keys()),
        "arm_summaries": arm_tables,
        "val_ood_correlations": correlations,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Build concise Markdown summary
    lines = [
        "# C010 Pillar 1 (`p1_data_and_coldstart`) Summary",
        "",
        f"Primary readout: `{primary_readout}` (prompt-anchored `logit_drop_z0`). Completed arms: `{len(loaded)}/6`.",
        "",
        "## Arm Comparison (Selected by `val_auroc` vs. Oracle Peak vs. Final Epoch)",
        "",
        "| Arm | Best `val_auroc` Ep | Val AUROC | OOD Mean T1 (`val_auroc`) | Oracle Peak Ep | Oracle OOD T1 | Final Ep OOD T1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, info in sorted(arm_tables.items()):
        s = info["selections"]
        if not s:
            continue
        ba = s["best_by_val_auroc"]
        op = s["oracle_peak"]
        fn = s["final"]
        lines.append(
            f"| `{arm_name}` | {ba['epoch']:.1f} | {ba['val_score']:.4f} | "
            f"{100.0 * ba['ood_mean_top1']:.2f}% | {op['epoch']:.1f} | "
            f"{100.0 * op['ood_mean_top1']:.2f}% | {100.0 * fn['ood_mean_top1']:.2f}% |"
        )

    lines.extend([
        "",
        "## Q3: Outcome-Only Validation Correlation With Downstream OOD Top-1",
        "",
        "| Group | Metric | $n$ Ckpts | Spearman $\\rho$ | Pearson $r$ |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for grp, cmap in sorted(correlations.items()):
        for vk, stats in cmap.items():
            lines.append(
                f"| `{grp}` | `{vk}` | {stats['n']} | {stats['spearman_rho']} | {stats['pearson_r']} |"
            )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze C010 Pillar 1 runs and compute Q1-Q4 metrics.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--readout", default="logit_drop_z0")
    args = ap.parse_args()
    res = analyze_p1(args.out_dir, primary_readout=args.readout)
    print(f"[analyze_p1] Wrote summary for {len(res['arms_completed'])} arms -> {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
