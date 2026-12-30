"""Cross-arm analyzer for C010 Pillar 1E (`p1e_scaled_clean_p1_push`) reporting ALL 7 readouts and full per-epoch curves.

Inputs
    --out-dir   experiment output root containing arms/<arm>/arm_results.json (or eval_history.json)

Outputs
    <out-dir>/results.json   full all-7-readout best-by-val & oracle-epoch summary + by_epoch + val-to-OOD Spearman + role gaps
    <out-dir>/summary.md     human-readable markdown report across M1 (`ww_hc`, `te_m1`, `te_m1_v22`) and Captain (`ww_ag`, `te_cap`)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[4]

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
                    "within1": round(float(rds[rk].get("within1", 0.0)), 5),
                    "pred_last": round(float(rds[rk]["health"]["pred_last_rate"]), 4),
                    "pred_last_surv": round(
                        float(rds[rk]["health"].get("pred_last_surviving_rate", rds[rk]["health"]["pred_last_rate"])), 4
                    ),
                    "max_idx": int(rds[rk]["health"]["max_single_step_idx"]),
                    "max_rate": round(float(rds[rk]["health"]["max_single_step_rate"]), 4),
                }
        if sp in ("ww_hc", "te_m1", "ww_ag", "te_cap"):
            ld_t1s.append(float(rds["logit_drop"]["top1"]))
        out[sp] = all_r
        if "role_mean_z" in ood[sp]:
            out[f"{sp}_role_mean_z"] = ood[sp]["role_mean_z"]
    out["mean_ld_top1"] = round(float(np.mean(ld_t1s)), 5) if ld_t1s else float("nan")
    return out


def _resolve_arm_prep_root(arm_dir: Path) -> Path:
    cfg_p = arm_dir / "config.resolved.yaml"
    if cfg_p.is_file():
        try:
            cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
            pdir = (cfg.get("params") or {}).get("prepared_dir")
            if pdir:
                cand = REPO / str(pdir)
                if cand.is_dir():
                    return cand
        except Exception:
            pass
    for sub in ("prepared_4k_v23", "prepared_4k", "prepared"):
        cand = arm_dir.parents[1] / sub
        if cand.is_dir():
            return cand
    return arm_dir.parents[1] / "prepared"


def _compute_cap_expert_ct_gap(arm_dir: Path, tag: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    prep_root = _resolve_arm_prep_root(arm_dir)
    te_cap_v22 = prep_root / "eval_te_cap_v22.jsonl"
    eval_files = {
        "ww_ag": prep_root / "eval_ww_ag_merged.jsonl",
        "te_cap": te_cap_v22 if te_cap_v22.is_file() else (REPO / "assets/experiments/c010_agentic_mil_full/eval_suite_v2/eval_data/te_cap.jsonl"),
    }
    for sp, ep_path in eval_files.items():
        pt_path = arm_dir / "per_trace" / f"{tag}_{sp}.jsonl"
        if not (ep_path.is_file() and pt_path.is_file()):
            continue
        ev_map = {r["id"]: r for r in (json.loads(l) for l in ep_path.open("r", encoding="utf-8") if l.strip())}
        ct_zs: list[float] = []
        only_zs: list[float] = []
        for l in pt_path.open("r", encoding="utf-8"):
            if not l.strip():
                continue
            row = json.loads(l)
            ev = ev_map.get(row["id"])
            if not ev or len(ev["steps"]) != len(row["z"]):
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


def analyze_out_dir(out_dir: Path, *, arms_subdir: str = "arms") -> dict[str, Any]:
    arms_root = out_dir / arms_subdir
    loaded: dict[str, dict[str, Any]] = {}
    if arms_root.is_dir():
        for adir in sorted(p for p in arms_root.iterdir() if p.is_dir()):
            arm = adir.name
            res_p = adir / "arm_results.json"
            eh_p = adir / "eval_history.json"
            if res_p.is_file():
                loaded[arm] = json.loads(res_p.read_text(encoding="utf-8"))
            elif eh_p.is_file():
                loaded[arm] = {
                    "arm": arm,
                    "system_key": "captain" if arm.startswith("cap_") else "m1",
                    "eval_history": json.loads(eh_p.read_text(encoding="utf-8")),
                    "partial": True,
                }

    sys_splits = {
        "m1": ("ww_hc", "te_m1", "te_m1_v22"),
        "captain": ("ww_ag", "te_cap", "ww_ag_recast124", "ww_ag_raw_term_diag"),
    }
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
            "dataset_kind": data.get("dataset_kind"),
            "n_train": data.get("n_train"),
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

    results = {"arms_subdir": arms_subdir, "arms": arm_summaries, "val_ood_spearman": val_corr}
    suffix = "" if arms_subdir == "arms" else f"_{arms_subdir.removeprefix('arms_')}"
    results_path = out_dir / f"results{suffix}.json"
    summary_path = out_dir / f"summary{suffix}.md"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = ["# Pillar 1E (`p1e_scaled_clean_p1_push`) Summary — All 7 Readouts", ""]
    lines.append("Readouts: `LD / LD0 / PD / PDm / FEP / FT05 / Neg` (Top-1 %).")
    lines.append("")
    for sk, title, sp_list in (
        ("m1", "Magentic-One (`WW-HC` / `TE-M1` official / `TE-M1 v22` role-fixed)", ("ww_hc", "te_m1", "te_m1_v22")),
        ("captain", "CaptainAgent (`WW-AG` merged / `TE-Cap`)", ("ww_ag", "te_cap")),
    ):
        sk_arms = [a for a in sorted(arm_summaries.keys()) if arm_summaries[a]["system_key"] == sk]
        if not sk_arms:
            continue
        lines.append(f"## {title}")
        lines.append("")
        sp_hdr = " | ".join(f"`{sp}` LD/LD0/PD/PDm/FEP/FT05/Neg (last%)" for sp in sp_list)
        sp_sep = " | ".join("---" for _ in sp_list)
        lines.append(f"| Arm | Selector | Ep | Val AUC | Int AUC | i-l | FailRel | W-Std | {sp_hdr} |")
        lines.append(f"| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | {sp_sep} |")
        for a in sk_arms:
            for sel in ("val_auroc", "val_pair_acc", "val_interior_auroc", "oracle_ld"):
                s = arm_summaries[a]["selectors"].get(sel)
                if not s:
                    continue
                v = s["val"]

                def _fmt(sp_dict: dict[str, Any]) -> str:
                    vals = "/".join(f"{100.0 * sp_dict.get(rk, {}).get('top1', 0.0):.1f}" for rk in KEY_READOUTS)
                    lr = 100.0 * sp_dict.get("logit_drop", {}).get("pred_last", 0.0)
                    return f"{vals} ({lr:.0f}%)"

                sp_cells = " | ".join(_fmt(s["ood"].get(sp, {})) for sp in sp_list)
                lines.append(
                    f"| `{a}` | `{sel}` | {s['epoch']:.1f} | {v.get('val_auroc', 0):.4f} | "
                    f"{v.get('val_interior_auroc', 0):.4f} | {v.get('interior_minus_last_z', 0):+.2f} | "
                    f"{v.get('fail_min_relpos_mean', 0):.3f} | {v.get('within_std_mean', 0):.2f} | {sp_cells} |"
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
        lines.append(f"| Arm | Ep | Val AUC | Pair | Int AUC | i-l | FailRel | W-Std | {sp_hdr} |")
        lines.append(f"| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | {sp_sep} |")
        for a in sk_arms:
            for e in arm_summaries[a].get("by_epoch") or []:
                v = e["val"]

                def _fmt_ep(sp_dict: dict[str, Any]) -> str:
                    vals = "/".join(f"{100.0 * sp_dict.get(rk, {}).get('top1', 0.0):.1f}" for rk in KEY_READOUTS)
                    lr = 100.0 * sp_dict.get("logit_drop", {}).get("pred_last", 0.0)
                    return f"{vals} ({lr:.0f}%)"

                sp_cells = " | ".join(_fmt_ep(e["ood"].get(sp, {})) for sp in sp_list)
                lines.append(
                    f"| `{a}` | {e['epoch']:.1f} | {v.get('val_auroc', 0):.4f} | {v.get('val_pair_acc', 0):.4f} | "
                    f"{v.get('val_interior_auroc', 0):.4f} | {v.get('interior_minus_last_z', 0):+.2f} | "
                    f"{v.get('fail_min_relpos_mean', 0):.3f} | {v.get('within_std_mean', 0):.2f} | {sp_cells} |"
                )
        lines.append("")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze C010 Pillar 1E results.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms-subdir", default="arms", help="Subdirectory under --out-dir containing arm folders (e.g. arms_v23).")
    args = ap.parse_args()
    res = analyze_out_dir(args.out_dir, arms_subdir=args.arms_subdir)
    suffix = "" if args.arms_subdir == "arms" else f"_{args.arms_subdir.removeprefix('arms_')}"
    print(f"[analyze_p1e] Summarized {len(res['arms'])} arms ({args.arms_subdir}) -> {args.out_dir / f'summary{suffix}.md'}", flush=True)


if __name__ == "__main__":
    main()
