"""Cross-arm analyzer for C010 Pillar 1B (`p1b_clean_pooling`).

Inputs
    --out-dir   experiment output root containing arms/<arm>/arm_results.json (or eval_history.json)

Outputs
    <out-dir>/results.json   structured per-arm best-by-val & oracle-epoch summary + val/OOD Spearman correlations
    <out-dir>/summary.md     human-readable markdown report across M1 and Captain pooling arms
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


ARM_ORDER = [
    "m1_softmin_k05",
    "m1_softmin_k10",
    "m1_per_prefix_bce",
    "m1_hybrid_k05_prefix",
    "cap_softmin_k05",
    "cap_softmin_k10",
    "cap_per_prefix_bce",
    "cap_hybrid_k05_prefix",
]

VAL_METRICS = ("val_auroc", "val_pair_acc", "val_interior_auroc", "val_mean_auroc", "val_softmin_k05_auroc")
KEY_READOUTS = ("logit_drop", "logit_drop_z0", "prob_drop", "prob_drop_med0", "first_error_post", "first_thresh_05", "neg_logit")


def _rankdata(vals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(arr)
    i = 0
    n = len(arr)
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return float("nan")
    rx = _rankdata([p[0] for p in pairs])
    ry = _rankdata([p[1] for p in pairs])
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _extract_ood_summary(ood: dict[str, Any], splits: Sequence[str], readout: str = "logit_drop") -> dict[str, Any]:
    out: dict[str, Any] = {}
    t1s: list[float] = []
    for sp in splits:
        if sp not in ood:
            continue
        rd = ood[sp]["readouts"][readout]
        t1 = float(rd["top1"])
        t1s.append(t1)
        all_rds: dict[str, dict[str, float]] = {}
        for rk in KEY_READOUTS:
            if rk in ood[sp]["readouts"]:
                r_obj = ood[sp]["readouts"][rk]
                all_rds[rk] = {
                    "top1": round(float(r_obj["top1"]), 5),
                    "top3": round(float(r_obj["top3"]), 5),
                    "top5": round(float(r_obj["top5"]), 5),
                    "pred_last_rate": round(float(r_obj["health"]["pred_last_rate"]), 4),
                }
        out[sp] = {
            "top1": round(t1, 5),
            "top3": round(float(rd["top3"]), 5),
            "top5": round(float(rd["top5"]), 5),
            "pred_last_rate": round(float(rd["health"]["pred_last_rate"]), 4),
            "prob_drop_top1": round(float(ood[sp]["readouts"]["prob_drop"]["top1"]), 5),
            "prob_drop_med0_top1": round(float(ood[sp]["readouts"]["prob_drop_med0"]["top1"]), 5),
            "fep_top1": round(float(ood[sp]["readouts"]["first_error_post"]["top1"]), 5),
            "ft05_top1": round(float(ood[sp]["readouts"]["first_thresh_05"]["top1"]), 5),
            "ld0_top1": round(float(ood[sp]["readouts"]["logit_drop_z0"]["top1"]), 5),
            "neg_top1": round(float(ood[sp]["readouts"]["neg_logit"]["top1"]), 5),
            "all_readouts": all_rds,
        }
    out["mean_top1"] = round(float(np.mean(t1s)), 5) if t1s else float("nan")
    return out


def analyze_out_dir(out_dir: Path) -> dict[str, Any]:
    arms_root = out_dir / "arms"
    loaded: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        res_p = arms_root / arm / "arm_results.json"
        eh_p = arms_root / arm / "eval_history.json"
        if res_p.is_file():
            loaded[arm] = json.loads(res_p.read_text(encoding="utf-8"))
        elif eh_p.is_file():
            eh = json.loads(eh_p.read_text(encoding="utf-8"))
            loaded[arm] = {
                "arm": arm,
                "system_key": "captain" if arm.startswith("cap_") else "m1",
                "eval_history": eh,
                "partial": True,
            }

    sys_splits = {"m1": ("ww_hc", "te_m1"), "captain": ("ww_ag", "te_cap")}
    arm_summaries: dict[str, Any] = {}
    corr_pool: dict[str, list[tuple[dict[str, Any], float]]] = {"m1": [], "captain": []}

    for arm, data in loaded.items():
        sk = str(data.get("system_key") or ("captain" if arm.startswith("cap_") else "m1"))
        splits = sys_splits[sk]
        hist = [h for h in (data.get("eval_history") or []) if float(h.get("epoch", 0.0)) > 0.0]
        if not hist:
            continue

        by_selector: dict[str, Any] = {}
        for mk in ("val_auroc", "val_pair_acc", "val_interior_auroc"):
            valid_h = [h for h in hist if math.isfinite(float(h.get("val", {}).get(mk, float("nan"))))]
            if not valid_h:
                continue
            best_h = max(valid_h, key=lambda h: float(h["val"][mk]))
            by_selector[mk] = {
                "tag": best_h["tag"],
                "epoch": best_h["epoch"],
                "val": {k: best_h["val"].get(k) for k in ("val_auroc", "val_pair_acc", "val_interior_auroc", "within_std_mean", "interior_minus_last_z", "fail_min_relpos_mean")},
                "ood": _extract_ood_summary(best_h["ood"], splits, readout="logit_drop"),
            }

        # Oracle epoch on mean logit_drop top1 across system's 2 official splits
        oracle_h = max(hist, key=lambda h: _extract_ood_summary(h["ood"], splits, "logit_drop")["mean_top1"])
        by_selector["oracle_ld"] = {
            "tag": oracle_h["tag"],
            "epoch": oracle_h["epoch"],
            "val": {k: oracle_h["val"].get(k) for k in ("val_auroc", "val_pair_acc", "val_interior_auroc", "within_std_mean", "interior_minus_last_z")},
            "ood": _extract_ood_summary(oracle_h["ood"], splits, readout="logit_drop"),
        }

        for h in hist:
            ood_s = _extract_ood_summary(h["ood"], splits, "logit_drop")
            corr_pool[sk].append((h["val"], float(ood_s["mean_top1"])))

        arm_summaries[arm] = {
            "system_key": sk,
            "n_evals": len(hist),
            "wall_clock_min": data.get("wall_clock_min"),
            "peak_vram_gb": data.get("peak_vram_gb"),
            "selectors": by_selector,
        }

    val_correlations: dict[str, dict[str, float]] = {}
    for sk, items in corr_pool.items():
        if not items:
            continue
        val_correlations[sk] = {
            mk: round(spearman_corr([v.get(mk, float("nan")) for v, _ in items], [y for _, y in items]), 4)
            for mk in VAL_METRICS
        }

    results = {"arms": arm_summaries, "val_ood_spearman": val_correlations}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Render concise markdown summary
    lines = ["# Pillar 1B (`p1b_clean_pooling`) Summary", ""]
    for sk, label, sp1, sp2 in (
        ("m1", "Magentic-One (`WW-HC` / `TE-M1`)", "ww_hc", "te_m1"),
        ("captain", "CaptainAgent (`WW-AG` / `TE-Cap`)", "ww_ag", "te_cap"),
    ):
        sk_arms = [a for a in ARM_ORDER if a in arm_summaries and arm_summaries[a]["system_key"] == sk]
        if not sk_arms:
            continue
        lines.append(f"## {label}")
        lines.append("")
        lines.append(
            f"| Arm | Selector | Ep | Val AUC | Int AUC | W-Std | `{sp1}` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `{sp2}` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- | --- |")
        for a in sk_arms:
            for sel in ("val_interior_auroc", "val_auroc", "oracle_ld"):
                s = arm_summaries[a]["selectors"].get(sel)
                if not s:
                    continue
                v = s["val"]
                o1 = s["ood"].get(sp1, {})
                o2 = s["ood"].get(sp2, {})
                c1 = (
                    f"{100*o1.get('top1', 0):.1f}/{100*o1.get('ld0_top1', 0):.1f}/{100*o1.get('prob_drop_top1', 0):.1f}/"
                    f"{100*o1.get('prob_drop_med0_top1', 0):.1f}/{100*o1.get('fep_top1', 0):.1f}/"
                    f"{100*o1.get('ft05_top1', 0):.1f}/{100*o1.get('neg_top1', 0):.1f} ({100*o1.get('pred_last_rate', 0):.0f}%)"
                )
                c2 = (
                    f"{100*o2.get('top1', 0):.1f}/{100*o2.get('ld0_top1', 0):.1f}/{100*o2.get('prob_drop_top1', 0):.1f}/"
                    f"{100*o2.get('prob_drop_med0_top1', 0):.1f}/{100*o2.get('fep_top1', 0):.1f}/"
                    f"{100*o2.get('ft05_top1', 0):.1f}/{100*o2.get('neg_top1', 0):.1f} ({100*o2.get('pred_last_rate', 0):.0f}%)"
                )
                lines.append(
                    f"| `{a}` | `{sel}` | {s['epoch']:.1f} | {v.get('val_auroc', 0):.4f} | "
                    f"{v.get('val_interior_auroc', 0):.4f} | {v.get('within_std_mean', 0):.2f} | {c1} | {c2} |"
                )
        lines.append("")
        if sk in val_correlations:
            lines.append(f"Val-to-OOD Spearman (`n={len(corr_pool[sk])}` ckpts): `{json.dumps(val_correlations[sk])}`")
            lines.append("")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze C010 Pillar 1B results across arms.")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    res = analyze_out_dir(args.out_dir)
    print(f"[analyze_p1b] Summarized {len(res['arms'])} arms -> {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
