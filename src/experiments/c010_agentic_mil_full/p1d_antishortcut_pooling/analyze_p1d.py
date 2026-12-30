"""Cross-arm analyzer for C010 Pillar 1D (`p1d_antishortcut_pooling`) reporting ALL 7 readouts and anti-shortcut diagnostics.

Inputs
    --out-dir   experiment output root containing arms/<arm>/arm_results.json (or eval_history.json)

Outputs
    <out-dir>/results.json   full all-7-readout best-by-val & oracle-epoch summary + val-to-OOD Spearman + role bias checks
    <out-dir>/summary.md     human-readable markdown report across M1 and Captain Pillar 1D arms
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[4]

ARM_ORDER = [
    "m1_warm_dual_notail_sm05",
    "m1_warm_dual_notail_cvar35",
    "cap_warm_dual_notail_sm05",
    "cap_warm_dual_notail_cvar35",
]

VAL_METRICS = ("val_auroc", "val_pair_acc", "val_interior_auroc", "val_int_trim3_auroc", "val_softmin_k05_auroc")
KEY_READOUTS = (
    "logit_drop",
    "logit_drop_z0",
    "prob_drop",
    "prob_drop_med0",
    "first_error_post",
    "first_thresh_05",
    "neg_logit",
)


def _rankdata(vals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(arr)
    i, n = 0, len(arr)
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
    if float(np.std(rx)) == 0.0 or float(np.std(ry)) == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _extract_ood_summary(ood: dict[str, Any], splits: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ld_t1s: list[float] = []
    for sp in splits:
        if sp not in ood:
            continue
        rds = ood[sp]["readouts"]
        all_r: dict[str, Any] = {}
        for rk in KEY_READOUTS:
            if rk in rds:
                all_r[rk] = {
                    "top1": round(float(rds[rk]["top1"]), 5),
                    "top3": round(float(rds[rk]["top3"]), 5),
                    "top5": round(float(rds[rk]["top5"]), 5),
                    "pred_last": round(float(rds[rk]["health"]["pred_last_rate"]), 4),
                    "max_idx": int(rds[rk]["health"]["max_single_step_idx"]),
                    "max_rate": round(float(rds[rk]["health"]["max_single_step_rate"]), 4),
                }
        ld_t1s.append(float(rds["logit_drop"]["top1"]))
        out[sp] = all_r
        if "role_mean_z" in ood[sp]:
            out[f"{sp}_role_mean_z"] = ood[sp]["role_mean_z"]
    out["mean_ld_top1"] = round(float(np.mean(ld_t1s)), 5) if ld_t1s else float("nan")
    return out


def _compute_cap_expert_ct_gap(arm_dir: Path, tag: str) -> dict[str, Any]:
    """Compute Expert+CT vs Expert_only mean z on TE-Cap and WW-AG from saved per_trace JSONLs if available."""
    out: dict[str, Any] = {}
    eval_paths = {
        "te_cap": REPO / "assets/experiments/c010_agentic_mil_full/eval_suite_v2/eval_data/te_cap.jsonl",
        "ww_ag": REPO / "assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/prepared/eval_ww_ag_merged.jsonl",
    }
    for sp, ep in eval_paths.items():
        pt = arm_dir / "per_trace" / f"{tag}_{sp}.jsonl"
        if not (ep.is_file() and pt.is_file()):
            continue
        ev_map = {r["id"]: r for r in (json.loads(x) for x in ep.open("r", encoding="utf-8") if x.strip())}
        ct_zs: list[float] = []
        only_zs: list[float] = []
        for line in pt.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            ev = ev_map.get(row["id"])
            if not ev:
                continue
            for st, zv in zip(ev["steps"], row["z"]):
                if st["agent"] == "Orchestrator":
                    continue
                if "[Computer_terminal]:" in st["content"]:
                    ct_zs.append(float(zv))
                else:
                    only_zs.append(float(zv))
        if ct_zs and only_zs:
            m_ct = float(np.mean(ct_zs))
            m_only = float(np.mean(only_zs))
            out[sp] = {
                "expert_ct_mean_z": round(m_ct, 3),
                "expert_only_mean_z": round(m_only, 3),
                "ct_minus_only_z": round(m_ct - m_only, 3),
            }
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
            loaded[arm] = {
                "arm": arm,
                "system_key": "captain" if arm.startswith("cap_") else "m1",
                "eval_history": json.loads(eh_p.read_text(encoding="utf-8")),
                "partial": True,
            }

    sys_splits = {"m1": ("ww_hc", "te_m1"), "captain": ("ww_ag", "te_cap")}
    arm_summaries: dict[str, Any] = {}
    corr_pool: dict[str, list[tuple[dict[str, Any], float]]] = {"m1": [], "captain": []}

    for arm, data in loaded.items():
        sk = str(data.get("system_key") or ("captain" if arm.startswith("cap_") else "m1"))
        splits = sys_splits[sk]
        hist_all = list(data.get("eval_history") or [])
        hist = [h for h in hist_all if float(h.get("epoch", 0.0)) > 0.0]
        if not hist:
            continue

        by_sel: dict[str, Any] = {}
        val_keys = (
            "val_auroc",
            "val_pair_acc",
            "val_interior_auroc",
            "val_int_trim3_auroc",
            "within_std_mean",
            "interior_minus_last_z",
            "fail_min_relpos_mean",
        )
        for mk in ("val_auroc", "val_pair_acc", "val_interior_auroc"):
            valid_h = [h for h in hist if math.isfinite(float(h.get("val", {}).get(mk, float("nan"))))]
            if not valid_h:
                continue
            bh = max(valid_h, key=lambda h: float(h["val"][mk]))
            sel_entry: dict[str, Any] = {
                "tag": bh["tag"],
                "epoch": bh["epoch"],
                "val": {k: bh["val"].get(k) for k in val_keys},
                "ood": _extract_ood_summary(bh["ood"], splits),
            }
            if sk == "captain":
                sel_entry["cap_expert_ct_gap"] = _compute_cap_expert_ct_gap(arms_root / arm, bh["tag"])
            by_sel[mk] = sel_entry

        oh = max(hist, key=lambda h: _extract_ood_summary(h["ood"], splits)["mean_ld_top1"])
        o_entry: dict[str, Any] = {
            "tag": oh["tag"],
            "epoch": oh["epoch"],
            "val": {k: oh["val"].get(k) for k in val_keys},
            "ood": _extract_ood_summary(oh["ood"], splits),
        }
        if sk == "captain":
            o_entry["cap_expert_ct_gap"] = _compute_cap_expert_ct_gap(arms_root / arm, oh["tag"])
        by_sel["oracle_ld"] = o_entry

        for h in hist:
            corr_pool[sk].append((h["val"], float(_extract_ood_summary(h["ood"], splits)["mean_ld_top1"])))

        by_epoch = [
            {
                "tag": h["tag"],
                "epoch": h["epoch"],
                "val": {k: h.get("val", {}).get(k) for k in val_keys},
                "ood": _extract_ood_summary(h["ood"], splits),
            }
            for h in hist_all
        ]
        arm_summaries[arm] = {
            "system_key": sk,
            "n_evals": len(hist),
            "wall_clock_min": data.get("wall_clock_min"),
            "peak_vram_gb": data.get("peak_vram_gb"),
            "selectors": by_sel,
            "by_epoch": by_epoch,
        }

    val_corr: dict[str, dict[str, float]] = {}
    for sk, items in corr_pool.items():
        if items:
            val_corr[sk] = {
                mk: round(spearman_corr([v.get(mk, float("nan")) for v, _ in items], [y for _, y in items]), 4)
                for mk in VAL_METRICS
            }

    results = {"arms": arm_summaries, "val_ood_spearman": val_corr}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = ["# Pillar 1D (`p1d_antishortcut_pooling`) Summary — All 7 Readouts", ""]
    lines.append("Readouts: `LD / LD0 / PD / PDm / FEP / FT05 / Neg` (Top-1 %).")
    lines.append("")
    for sk, title, sp1, sp2 in (
        ("m1", "Magentic-One (`WW-HC` / `TE-M1`)", "ww_hc", "te_m1"),
        ("captain", "CaptainAgent (`WW-AG` merged / `TE-Cap`)", "ww_ag", "te_cap"),
    ):
        sk_arms = [a for a in ARM_ORDER if a in arm_summaries and arm_summaries[a]["system_key"] == sk]
        if not sk_arms:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            f"| Arm | Selector | Ep | Val AUC | Int AUC | i-l | FailRel | W-Std | `{sp1}` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `{sp2}` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        for a in sk_arms:
            for sel in ("val_auroc", "val_pair_acc", "val_interior_auroc", "oracle_ld"):
                s = arm_summaries[a]["selectors"].get(sel)
                if not s:
                    continue
                v = s["val"]

                def _fmt_sp(sp_dict: dict[str, Any]) -> str:
                    vals = "/".join(f"{100.0 * sp_dict.get(rk, {}).get('top1', 0.0):.1f}" for rk in KEY_READOUTS)
                    lr = 100.0 * sp_dict.get("logit_drop", {}).get("pred_last", 0.0)
                    return f"{vals} ({lr:.0f}%)"

                lines.append(
                    f"| `{a}` | `{sel}` | {s['epoch']:.1f} | {v.get('val_auroc', 0):.4f} | "
                    f"{v.get('val_interior_auroc', 0):.4f} | {v.get('interior_minus_last_z', 0):+.2f} | "
                    f"{v.get('fail_min_relpos_mean', 0):.3f} | {v.get('within_std_mean', 0):.2f} | "
                    f"{_fmt_sp(s['ood'].get(sp1, {}))} | {_fmt_sp(s['ood'].get(sp2, {}))} |"
                )
        lines.append("")
        if sk == "captain":
            lines.append("### Captain `Expert+CT` vs `Expert_only` Mean Logit Diagnostics (`val_auroc` selector)")
            lines.append("")
            for a in sk_arms:
                gap = arm_summaries[a]["selectors"].get("val_auroc", {}).get("cap_expert_ct_gap", {})
                if gap:
                    lines.append(f"- `{a}`: `{json.dumps(gap)}`")
            lines.append("")
        if sk in val_corr:
            lines.append(f"Val-to-OOD Spearman (`n={len(corr_pool[sk])}` ckpts): `{json.dumps(val_corr[sk])}`")
            lines.append("")
        lines.append("### Per-Epoch Downstream Progression (All Checkpoints, All 7 Readouts)")
        lines.append("")
        lines.append(
            f"| Arm | Ep | Val AUC | Pair | Int AUC | i-l | FailRel | W-Std | `{sp1}` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `{sp2}` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        for a in sk_arms:
            for e in arm_summaries[a].get("by_epoch") or []:
                v = e["val"]

                def _fmt_ep_sp(sp_dict: dict[str, Any]) -> str:
                    vals = "/".join(f"{100.0 * sp_dict.get(rk, {}).get('top1', 0.0):.1f}" for rk in KEY_READOUTS)
                    lr = 100.0 * sp_dict.get("logit_drop", {}).get("pred_last", 0.0)
                    return f"{vals} ({lr:.0f}%)"

                lines.append(
                    f"| `{a}` | {e['epoch']:.1f} | {v.get('val_auroc', 0):.4f} | {v.get('val_pair_acc', 0):.4f} | "
                    f"{v.get('val_interior_auroc', 0):.4f} | {v.get('interior_minus_last_z', 0):+.2f} | "
                    f"{v.get('fail_min_relpos_mean', 0):.3f} | {v.get('within_std_mean', 0):.2f} | "
                    f"{_fmt_ep_sp(e['ood'].get(sp1, {}))} | {_fmt_ep_sp(e['ood'].get(sp2, {}))} |"
                )
        lines.append("")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze C010 Pillar 1D anti-shortcut pooling results.")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    res = analyze_out_dir(args.out_dir)
    print(f"[analyze_p1d] Summarized {len(res['arms'])} arms -> {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
