"""Aggregate all C010 `p235_train_readout_aligned` arm outputs into `results.json` and `summary.md`.

Inputs
    --out-dir   `assets/experiments/c010_agentic_mil_full/p235_train_readout_aligned` (or `smoke/`)

Outputs
    results.json  Structured summary across all arms, selectors, and readouts (7 standard + 4 change-point)
    summary.md    Compact markdown comparison table
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _pick_best(history: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    best_e, best_v = None, -1e18
    for e in history:
        if e.get("tag") == "ep0.0":
            continue
        v = float(e.get("val", {}).get(key, float("nan")))
        if math.isfinite(v) and v > best_v:
            best_v = v
            best_e = e
    return best_e


def analyze(out_dir: Path) -> dict[str, Any]:
    arms_dir = out_dir / "arms"
    if not arms_dir.is_dir():
        return {"n_arms": 0, "arms": {}}
    results: dict[str, Any] = {}
    lines = ["# C010 `p235_train_readout_aligned` Summary", ""]
    lines.append("| Arm | Sys | Sel | Ep | Val AUC | Pair | IntPref | FailRel | iml | Primary 1 (`LD/PD/FT05/rm/s2`) | Primary 2 (`LD/PD/FT05/rm/s2`) |")
    lines.append("| --- | --- | --- | -- | ------- | ---- | ------- | ------- | --- | --- | --- |")

    for ad in sorted(arms_dir.iterdir()):
        if not ad.is_dir():
            continue
        eh_p = ad / "eval_history.json"
        if not eh_p.is_file():
            continue
        hist = json.loads(eh_p.read_text(encoding="utf-8"))
        if not hist:
            continue
        sys_key = "m1" if ad.name.startswith("m1_") else "captain"
        p_splits = ("ww_hc", "te_m1") if sys_key == "m1" else ("ww_ag", "te_cap")
        arm_rec: dict[str, Any] = {"system_key": sys_key, "n_evals": len(hist), "selectors": {}}
        for sel in ("val_auroc", "val_pair_acc", "val_int_prefix_pair_acc", "val_int_trim3_auroc"):
            e = _pick_best(hist, sel)
            if e is None:
                continue
            v = e["val"]
            arm_rec["selectors"][sel] = {
                "tag": e["tag"],
                "val": {k: v.get(k) for k in ("val_auroc", "val_pair_acc", "val_int_prefix_pair_acc", "val_int_trim3_auroc", "fail_min_relpos_mean", "interior_minus_last_z")},
                "ood": {
                    sp: {
                        rn: e["ood"][sp]["readouts"][rn]["top1"]
                        for rn in ("logit_drop", "prob_drop", "prob_drop_med0", "first_error_post", "first_thresh_05", "runmin_p1", "sse2_z", "sse2_p", "sse2_z0")
                        if rn in e["ood"][sp]["readouts"]
                    }
                    for sp in p_splits
                    if sp in e["ood"]
                },
            }
            if sel in ("val_auroc", "val_int_prefix_pair_acc"):
                def _fmt(sp: str) -> str:
                    r = e["ood"][sp]["readouts"]
                    return "/".join(
                        f"{100.0 * r[k]['top1']:.1f}"
                        for k in ("logit_drop", "prob_drop", "first_thresh_05", "runmin_p1", "sse2_z")
                        if k in r
                    )
                lines.append(
                    f"| `{ad.name}` | {sys_key} | `{sel}` | {e['tag']} | {v['val_auroc']:.4f} | {v['val_pair_acc']:.4f} | "
                    f"{v['val_int_prefix_pair_acc']:.4f} | {v['fail_min_relpos_mean']:.3f} | {v['interior_minus_last_z']:+.2f} | "
                    f"{_fmt(p_splits[0])} | {_fmt(p_splits[1])} |"
                )
        results[ad.name] = arm_rec

    payload = {"n_arms": len(results), "arms": results}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[analyze_p235] Analyzed {len(results)} arm(s) -> {out_dir / 'summary.md'}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    analyze(args.out_dir)


if __name__ == "__main__":
    main()
