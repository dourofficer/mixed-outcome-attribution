"""Cross-arm factorial analyzer for C010 `p234_method_design` (`2x2x2` Lookahead-W2 x Shared-Prefix Contrast).

Inputs
    --out-dir   experiment output root containing arms/<arm>/arm_results.json (or eval_history.json) + per_trace/

Outputs
    <out-dir>/results.json   all-7-readout summary, factorial main effects, deconfounded AUC, interior hijack, bounce rate,
                             Captain CT-gap, and 359-trace observability breakdown (`intrinsic_at_t` vs `delayed_t_plus_1`)
    <out-dir>/summary.md     human-readable markdown report across M1 (`ww_hc`, `te_m1`) and Captain (`ww_ag`, `te_cap`)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.outcome_core import binary_auroc  # noqa: E402
from src.utils.standardize_v2 import compute_readout_scores_v2  # noqa: E402


VAL_METRICS = (
    "val_auroc",
    "val_pair_acc",
    "val_prefix_pair_acc",
    "val_interior_auroc",
    "val_int_trim3_auroc",
    "val_softmin_k05_auroc",
)
KEY_READOUTS = (
    "logit_drop",
    "logit_drop_z0",
    "prob_drop",
    "prob_drop_med0",
    "first_error_post",
    "first_thresh_05",
    "neg_logit",
)
AUDIT_B_PATH = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/benchmark_failure_audit/audit_b_per_trace.jsonl"
DEFAULT_PREP_V25 = REPO / "assets/experiments/c010_agentic_mil_full/p234_method_design/prepared_4k_v25"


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


def _load_audit_observability() -> dict[tuple[str, str], str]:
    if not AUDIT_B_PATH.is_file():
        return {}
    out: dict[tuple[str, str], str] = {}
    for line in AUDIT_B_PATH.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        obs = str((r.get("judgement") or {}).get("observability_horizon") or "unknown")
        out[(str(r["split"]), str(r["id"]))] = obs
    return out


def _resolve_prep_root(arm_dir: Path) -> Path:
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
    return DEFAULT_PREP_V25


def _extract_ood_summary(ood: dict[str, Any], splits: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ld_t1s: list[float] = []
    fep_t1s: list[float] = []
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
            fep_t1s.append(float(rds["first_error_post"]["top1"]))
        out[sp] = all_r
    out["mean_ld_top1"] = round(float(np.mean(ld_t1s)), 5) if ld_t1s else float("nan")
    out["mean_fep_top1"] = round(float(np.mean(fep_t1s)), 5) if fep_t1s else float("nan")
    return out


def _compute_per_trace_diagnostics(
    arm_dir: Path,
    tag: str,
    sys_key: str,
    audit_obs: dict[tuple[str, str], str],
) -> dict[str, Any]:
    """Compute deconfounded StepAUC/OnsetAUC, interior hijack, bounce rate, CT-gap, and observability slices."""
    prep_root = _resolve_prep_root(arm_dir)
    if sys_key == "m1":
        eval_files = {
            "ww_hc": prep_root / "eval_ww_hc_v22.jsonl",
            "te_m1": prep_root / "eval_te_m1_v22.jsonl",
        }
    else:
        te_cap_v25 = prep_root / "eval_te_cap_v25.jsonl"
        eval_files = {
            "ww_ag": prep_root / "eval_ww_ag_merged.jsonl",
            "te_cap": te_cap_v25 if te_cap_v25.is_file() else (prep_root / "eval_te_cap_v22.jsonl"),
        }

    out: dict[str, Any] = {}
    for sp, ep_path in eval_files.items():
        pt_path = arm_dir / "per_trace" / f"{tag}_{sp}.jsonl"
        if not (ep_path.is_file() and pt_path.is_file()):
            continue
        ev_map = {str(r["id"]): r for r in (json.loads(l) for l in ep_path.open("r", encoding="utf-8") if l.strip())}

        step_aucs: list[float] = []
        onset_aucs: list[float] = []
        int_hits_ld: list[float] = []
        tail_hits_ld: list[float] = []
        int_hijack_ld: list[float] = []
        int_hijack_fep: list[float] = []
        bounce_flags: list[float] = []
        ct_zs: list[float] = []
        only_zs: list[float] = []
        obs_hits: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: {"ld": [], "fep": [], "pd": []})

        for line in pt_path.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row["id"])
            ev = ev_map.get(rid)
            if not ev:
                continue
            steps = ev["steps"]
            z_full = row["z"]
            if len(steps) != len(z_full):
                continue

            orig_map = ev.get("orig_step_map") or list(range(len(steps)))
            gt_orig = int(ev.get("gt_orig", -1))
            sc_idx = [i for i, st in enumerate(steps) if str(st.get("agent") or "").strip().lower() not in ("user", "human")]
            if not sc_idx:
                continue
            z_sc = np.asarray([float(z_full[i]) for i in sc_idx], dtype=np.float64)
            m_len = len(z_sc)

            # Locate GT index in scoreable space.
            gt_sc = -1
            for pos, orig_i in enumerate(sc_idx):
                if int(orig_map[orig_i]) == gt_orig:
                    gt_sc = pos
                    break

            if m_len >= 2:
                diffs = np.diff(z_sc)
                bounce_flags.extend(1.0 if float(d) > 1.0 else 0.0 for d in diffs)

            if sys_key == "captain":
                for orig_i in sc_idx:
                    st = steps[orig_i]
                    if str(st.get("agent") or "") == "Orchestrator":
                        continue
                    if "[Computer_terminal]:" in str(st.get("content") or ""):
                        ct_zs.append(float(z_full[orig_i]))
                    else:
                        only_zs.append(float(z_full[orig_i]))

            if gt_sc < 0:
                continue

            ro = compute_readout_scores_v2(z_sc, z_prompt=float(row.get("z0", 0.0)))
            pred_ld = int(np.argsort(-ro["logit_drop"], kind="mergesort")[0])
            pred_fep = int(np.argsort(-ro["first_error_post"], kind="mergesort")[0])
            pred_pd = int(np.argsort(-ro["prob_drop"], kind="mergesort")[0])

            # StepAUC: pre-error (0) vs error+post-error (1) using -z_t
            if 0 < gt_sc < m_len:
                y_step = np.asarray([0 if i < gt_sc else 1 for i in range(m_len)], dtype=np.int64)
                step_aucs.append(float(binary_auroc(y_step, -z_sc)))
            # OnsetAUC: gt_sc (1) vs all other steps (0) using logit_drop
            if m_len >= 2:
                y_on = np.asarray([1 if i == gt_sc else 0 for i in range(m_len)], dtype=np.int64)
                onset_aucs.append(float(binary_auroc(y_on, ro["logit_drop"])))

            is_tail = gt_sc >= max(0, m_len - 2)
            if is_tail:
                tail_hits_ld.append(1.0 if pred_ld == gt_sc else 0.0)
            else:
                int_hits_ld.append(1.0 if pred_ld == gt_sc else 0.0)
                int_hijack_ld.append(1.0 if pred_ld >= max(0, m_len - 2) else 0.0)
                int_hijack_fep.append(1.0 if pred_fep >= max(0, m_len - 2) else 0.0)

            obs_cls = audit_obs.get((sp, rid))
            if obs_cls:
                obs_hits[obs_cls]["ld"].append(1.0 if pred_ld == gt_sc else 0.0)
                obs_hits[obs_cls]["fep"].append(1.0 if pred_fep == gt_sc else 0.0)
                obs_hits[obs_cls]["pd"].append(1.0 if pred_pd == gt_sc else 0.0)

        sp_diag: dict[str, Any] = {
            "step_auc": round(float(np.mean(step_aucs)), 4) if step_aucs else float("nan"),
            "onset_auc_ld": round(float(np.mean(onset_aucs)), 4) if onset_aucs else float("nan"),
            "interior_n": len(int_hits_ld),
            "interior_top1_ld": round(float(np.mean(int_hits_ld)), 4) if int_hits_ld else float("nan"),
            "tail_n": len(tail_hits_ld),
            "tail_top1_ld": round(float(np.mean(tail_hits_ld)), 4) if tail_hits_ld else float("nan"),
            "interior_hijack_ld": round(float(np.mean(int_hijack_ld)), 4) if int_hijack_ld else float("nan"),
            "interior_hijack_fep": round(float(np.mean(int_hijack_fep)), 4) if int_hijack_fep else float("nan"),
            "bounce_rate_gt1": round(float(np.mean(bounce_flags)), 4) if bounce_flags else float("nan"),
            "by_observability": {
                cls: {
                    "n": len(vals["ld"]),
                    "ld_top1": round(float(np.mean(vals["ld"])), 4),
                    "fep_top1": round(float(np.mean(vals["fep"])), 4),
                    "pd_top1": round(float(np.mean(vals["pd"])), 4),
                }
                for cls, vals in sorted(obs_hits.items())
                if vals["ld"]
            },
        }
        if ct_zs and only_zs:
            m_ct = float(np.mean(ct_zs))
            m_only = float(np.mean(only_zs))
            sp_diag["cap_expert_ct_gap"] = {
                "expert_ct_mean_z": round(m_ct, 3),
                "expert_only_mean_z": round(m_only, 3),
                "ct_minus_only_z": round(m_ct - m_only, 3),
            }
        out[sp] = sp_diag
    return out


def analyze_out_dir(out_dir: Path) -> dict[str, Any]:
    arms_root = out_dir / "arms"
    audit_obs = _load_audit_observability()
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
                    "lookahead_window": 2 if "lookw2" in arm else 0,
                    "lambda_prefix": 0.25 if "pref25" in arm else 0.0,
                    "eval_history": json.loads(eh_p.read_text(encoding="utf-8")),
                    "partial": True,
                }

    sys_splits = {
        "m1": ("ww_hc", "te_m1", "te_m1_ledger_only_diag"),
        "captain": ("ww_ag", "te_cap", "ww_ag_recast124", "ww_ag_raw_term_diag"),
    }
    arm_summaries: dict[str, Any] = {}
    corr_pool: dict[str, list[tuple[dict[str, Any], float, float]]] = {"m1": [], "captain": []}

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
            "val_prefix_pair_acc",
            "val_interior_auroc",
            "val_int_trim3_auroc",
            "within_std_mean",
            "interior_minus_last_z",
            "fail_min_relpos_mean",
        )
        for mk in ("val_auroc", "val_pair_acc", "val_interior_auroc", "val_int_trim3_auroc"):
            valid_h = [h for h in hist if math.isfinite(float(h.get("val", {}).get(mk, float("nan"))))]
            if not valid_h:
                continue
            bh = max(valid_h, key=lambda h: float(h["val"][mk]))
            by_sel[mk] = {
                "tag": bh["tag"],
                "epoch": bh["epoch"],
                "val": {k: bh["val"].get(k) for k in val_keys},
                "ood": _extract_ood_summary(bh["ood"], splits),
                "diagnostics": _compute_per_trace_diagnostics(arms_root / arm, bh["tag"], sk, audit_obs),
            }

        oh = max(hist, key=lambda h: _extract_ood_summary(h["ood"], splits)["mean_ld_top1"])
        by_sel["oracle_ld"] = {
            "tag": oh["tag"],
            "epoch": oh["epoch"],
            "val": {k: oh["val"].get(k) for k in val_keys},
            "ood": _extract_ood_summary(oh["ood"], splits),
            "diagnostics": _compute_per_trace_diagnostics(arms_root / arm, oh["tag"], sk, audit_obs),
        }

        for h in hist:
            s_ood = _extract_ood_summary(h["ood"], splits)
            corr_pool[sk].append((h["val"], float(s_ood["mean_ld_top1"]), float(s_ood["mean_fep_top1"])))

        by_epoch = [
            {
                "tag": h["tag"],
                "epoch": h["epoch"],
                "val": {k: h.get("val", {}).get(k) for k in val_keys},
                "ood": _extract_ood_summary(h["ood"], splits),
                "head_stats": h.get("head_stats"),
            }
            for h in hist_all
        ]
        arm_summaries[arm] = {
            "system_key": sk,
            "lookahead_window": int(data.get("lookahead_window", 2 if "lookw2" in arm else 0)),
            "lambda_prefix": float(data.get("lambda_prefix", 0.25 if "pref25" in arm else 0.0)),
            "n_train": data.get("n_train"),
            "n_evals": len(hist),
            "wall_clock_min": data.get("wall_clock_min"),
            "peak_vram_gb": data.get("peak_vram_gb"),
            "final_head_stats": data.get("final_head_stats"),
            "selectors": by_sel,
            "by_epoch": by_epoch,
        }

    val_corr: dict[str, dict[str, dict[str, float]]] = {}
    for sk, items in corr_pool.items():
        if items:
            val_corr[sk] = {
                "mean_ld_top1": {
                    mk: round(spearman_corr([v.get(mk, float("nan")) for v, _, _ in items], [y for _, y, _ in items]), 4)
                    for mk in VAL_METRICS
                },
                "mean_fep_top1": {
                    mk: round(spearman_corr([v.get(mk, float("nan")) for v, _, _ in items], [y for _, _, y in items]), 4)
                    for mk in VAL_METRICS
                },
            }

    # Factorial main effects when all 4 arms of a system are present.
    factorial_effects: dict[str, Any] = {}
    for sk, prefix in (("m1", "m1_v24"), ("captain", "cap_v24")):
        names = (
            f"{prefix}_causal_sm10",
            f"{prefix}_lookw2_sm10",
            f"{prefix}_causal_sm10_pref25",
            f"{prefix}_lookw2_sm10_pref25",
        )
        if all(n in arm_summaries for n in names):
            eff_by_sel: dict[str, Any] = {}
            for sel in ("val_auroc", "val_int_trim3_auroc", "oracle_ld"):
                if not all(sel in arm_summaries[n]["selectors"] for n in names):
                    continue
                vals_ld = [arm_summaries[n]["selectors"][sel]["ood"]["mean_ld_top1"] for n in names]
                vals_fep = [arm_summaries[n]["selectors"][sel]["ood"]["mean_fep_top1"] for n in names]
                c0, l0, c1, l1 = vals_ld
                f_c0, f_l0, f_c1, f_l1 = vals_fep
                eff_by_sel[sel] = {
                    "ld_lookahead_main_pp": round(100.0 * 0.5 * ((l0 - c0) + (l1 - c1)), 2),
                    "ld_prefix_main_pp": round(100.0 * 0.5 * ((c1 - c0) + (l1 - l0)), 2),
                    "ld_interaction_pp": round(100.0 * ((l1 - l0) - (c1 - c0)), 2),
                    "fep_lookahead_main_pp": round(100.0 * 0.5 * ((f_l0 - f_c0) + (f_l1 - f_c1)), 2),
                    "fep_prefix_main_pp": round(100.0 * 0.5 * ((f_c1 - f_c0) + (f_l1 - f_l0)), 2),
                }
            factorial_effects[sk] = eff_by_sel

    return {
        "n_arms": len(arm_summaries),
        "arms": arm_summaries,
        "val_to_ood_spearman": val_corr,
        "factorial_effects": factorial_effects,
    }


def _fmt_pct(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{100.0 * float(v):.1f}%"


def render_summary_md(res: dict[str, Any]) -> str:
    lines: list[str] = [
        "# C010 `p234_method_design` — Pillars 2 + 5 Unified `2×2×2` Factorial Summary",
        "",
        f"- Arms analyzed: `{res['n_arms']}`",
        "",
    ]

    for sk, title, sp1, sp2 in (
        ("m1", "Magentic-One (`WW-HC` n=58, `TE-M1` n=90)", "ww_hc", "te_m1"),
        ("captain", "CaptainAgent (`WW-AG` n=126, `TE-Cap` n=85)", "ww_ag", "te_cap"),
    ):
        sk_arms = [(a, d) for a, d in res["arms"].items() if d["system_key"] == sk]
        if not sk_arms:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            f"| Arm | W | λ | Selector | Ep | Val AUROC | {sp1} LD / PD / FEP | {sp2} LD / PD / FEP | IntHijack LD | StepAUC | delayed_t+1 LD | VRAM / Min |"
        )
        lines.append("| --- | - | - | --- | -- | --------- | --- | --- | --- | --- | --- | --- |")
        for arm, d in sk_arms:
            for sel in ("val_auroc", "val_int_trim3_auroc", "oracle_ld"):
                s = d["selectors"].get(sel)
                if not s:
                    continue
                o1 = s["ood"].get(sp1, {})
                o2 = s["ood"].get(sp2, {})
                s1_str = f"{_fmt_pct(o1.get('logit_drop', {}).get('top1'))} / {_fmt_pct(o1.get('prob_drop', {}).get('top1'))} / {_fmt_pct(o1.get('first_error_post', {}).get('top1'))}"
                s2_str = f"{_fmt_pct(o2.get('logit_drop', {}).get('top1'))} / {_fmt_pct(o2.get('prob_drop', {}).get('top1'))} / {_fmt_pct(o2.get('first_error_post', {}).get('top1'))}"
                d1 = s["diagnostics"].get(sp1, {})
                d2 = s["diagnostics"].get(sp2, {})
                hij_str = f"{_fmt_pct(d1.get('interior_hijack_ld'))} / {_fmt_pct(d2.get('interior_hijack_ld'))}"
                auc_str = f"{d1.get('step_auc', float('nan')):.3f} / {d2.get('step_auc', float('nan')):.3f}"
                del1 = (d1.get("by_observability") or {}).get("delayed_t_plus_1", {}).get("ld_top1")
                del2 = (d2.get("by_observability") or {}).get("delayed_t_plus_1", {}).get("ld_top1")
                del_str = f"{_fmt_pct(del1)} / {_fmt_pct(del2)}"
                vm_str = f"{d.get('peak_vram_gb')}G / {d.get('wall_clock_min')}m"
                lines.append(
                    f"| `{arm}` | {d['lookahead_window']} | {d['lambda_prefix']} | `{sel}` | {s['tag']} | "
                    f"{s['val'].get('val_auroc')} | {s1_str} | {s2_str} | {hij_str} | {auc_str} | {del_str} | {vm_str} |"
                )
        lines.append("")

        if sk in res.get("factorial_effects", {}):
            lines.append(f"### `{sk}` 2×2 Factorial Effects (pp on 2-benchmark mean)")
            lines.append("")
            for sel, eff in res["factorial_effects"][sk].items():
                lines.append(
                    f"- `{sel}`: Lookahead-W2 main = `{eff['ld_lookahead_main_pp']:+.2f} pp` LD (`{eff['fep_lookahead_main_pp']:+.2f} pp` FEP), "
                    f"Pref25 main = `{eff['ld_prefix_main_pp']:+.2f} pp` LD (`{eff['fep_prefix_main_pp']:+.2f} pp` FEP), "
                    f"interaction = `{eff['ld_interaction_pp']:+.2f} pp` LD."
                )
            lines.append("")

    if res.get("val_to_ood_spearman"):
        lines.append("## Val-to-OOD Spearman Correlations")
        lines.append("")
        for sk, by_tgt in res["val_to_ood_spearman"].items():
            lines.append(f"- `{sk}` `mean_ld_top1`: `{by_tgt['mean_ld_top1']}`")
            lines.append(f"- `{sk}` `mean_fep_top1`: `{by_tgt['mean_fep_top1']}`")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze C010 p234_method_design arms.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    res = analyze_out_dir(args.out_dir)
    (args.out_dir / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "summary.md").write_text(render_summary_md(res), encoding="utf-8")
    print(f"[analyze_p234] Analyzed {res['n_arms']} arm(s) -> {args.out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
