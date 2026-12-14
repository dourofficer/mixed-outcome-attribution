"""Generate LaTeX tables (generated/) and vector PDF figures (figures/) for the mixed-outcome attribution report.

Reads the JSON result files of campaign C001 under assets/experiments/c001_outcome_only_pilot/<experiment>/
and writes:
  - generated/table_versaprm_exp1.tex
  - generated/table_versaprm_exp2.tex
  - generated/table_prm800k_exp3.tex
  - figures/fig1_versaprm_exp1.pdf
  - figures/fig2_k_ablation.pdf
  - figures/fig3_prm800k_exp3.pdf
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-mixed-outcomes-report")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
RES_DIR = HERE.parents[2] / "assets" / "experiments" / "c001_outcome_only_pilot"
GEN_DIR = HERE / "generated"
FIG_DIR = HERE / "figures"

# Clean publication palette
C_BASE = "#7a8288"
C_M1 = "#2a78d6"
C_M1_LT = "#7bb0f0"
C_M3 = "#eb6834"
C_M3_LT = "#f4a582"
C_SURV = "#1baf7a"
C_ORACLE = "#6250d6"
C_DARK = "#1f2428"


def set_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def get_ms(d: dict, key: str) -> tuple[float, float]:
    """Return (mean, std) whether d stores aggregated *_mean/*_std or raw float."""
    if f"{key}_mean" in d:
        return float(d[f"{key}_mean"]), float(d[f"{key}_std"])
    return float(d[key]), 0.0


def fmt_cell(d: dict, key: str, signed: bool = False, bold: bool = False, show_std: bool = True) -> str:
    m, s = get_ms(d, key)
    if signed:
        core = f"{m:+.2f}" if not show_std or f"{key}_mean" not in d else f"{m:+.2f}$\\pm${s:.2f}"
    else:
        core = f"{m:.3f}" if not show_std or f"{key}_mean" not in d else f"{m:.3f}$\\pm${s:.3f}"
    return f"\\textbf{{{core}}}" if bold else core


def write_tables(v27: dict, v18: dict, diag: dict, exp2_mlp: dict, prm: dict) -> None:
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- Table 1: VersaPRM Exp 1 + M3-sink diagnostic ----------
    rows_t1 = [
        ("Random", v27["exp1"]["Random"], None, False),
        ("Always-Last", v27["exp1"]["Always-Last"], None, False),
        ("Position-Prior", v27["exp1"]["Position-Prior"], None, False),
        ("Step-Length", v27["exp1"]["Step-Length"], None, False),
        ("OAT-L2 (success-only)", v27["exp1"]["OAT-L2"], None, False),
        ("OAT-Cos (success-only)", v27["exp1"]["OAT-Cos"], None, False),
        ("\\midrule", None, None, False),
        ("M1-Transformer / maxdrop (unwt.)", v27["exp1"]["M1-Unweighted/maxdrop"], v27["exp1"]["M1-Unweighted/maxdrop"].get("val_outcome_auroc"), False),
        ("M1-Transformer / maxdrop (cal.)", v27["exp1"]["M1-Calibrated/maxdrop"], v27["exp1"]["M1-Calibrated/maxdrop"].get("val_outcome_auroc"), False),
        ("M1-StepMLP / maxdrop", diag["versaprm_L27.npz"]["M1-StepMLP/maxdrop"], diag["versaprm_L27.npz"]["M1-StepMLP/maxdrop"].get("val_outcome_auroc"), False),
        ("M1-StepMLP / logodds", diag["versaprm_L27.npz"]["M1-StepMLP/logodds"], diag["versaprm_L27.npz"]["M1-StepMLP/logodds"].get("val_outcome_auroc"), False),
        ("M1-StepMLP / reldrop", diag["versaprm_L27.npz"]["M1-StepMLP/reldrop"], diag["versaprm_L27.npz"]["M1-StepMLP/reldrop"].get("val_outcome_auroc"), True),
        ("\\midrule", None, None, False),
        ("M3-Bidir / NoisyOR (L27, $\\lambda{=}0.05$)", v27["exp1"]["M3(lam=0.05,mu=0.0)/NoisyOR"], v27["exp1"]["M3(lam=0.05,mu=0.0)/NoisyOR"].get("val_outcome_auroc"), False),
        ("M3-Bidir / Survival (L27, $\\lambda{=}0.05$)", v27["exp1"]["M3(lam=0.05,mu=0.0)/Survival"], v27["exp1"]["M3(lam=0.05,mu=0.0)/Survival"].get("val_outcome_auroc"), False),
        ("M3-Causal / Survival (L27)", diag["versaprm_L27.npz"]["M3-Causal/Survival"], diag["versaprm_L27.npz"]["M3-Causal/Survival"].get("val_outcome_auroc"), False),
        ("M3-StepMLP / Survival (L27)", diag["versaprm_L27.npz"]["M3-StepMLP/Survival"], diag["versaprm_L27.npz"]["M3-StepMLP/Survival"].get("val_outcome_auroc"), False),
        ("M3-StepDiffOnly / Survival (L27)", diag["versaprm_L27.npz"]["M3-StepDiffOnly/Survival"], diag["versaprm_L27.npz"]["M3-StepDiffOnly/Survival"].get("val_outcome_auroc"), False),
        ("M3-StepMLP / NoisyOR (L18)", diag["versaprm_L18.npz"]["M3-StepMLP/NoisyOR"], diag["versaprm_L18.npz"]["M3-StepMLP/NoisyOR"].get("val_outcome_auroc"), False),
        ("\\midrule", None, None, False),
        ("\\emph{L2-Oracle (L27, step labels)}", v27["exp1"]["L2-Oracle"], None, False),
    ]
    lines = []
    for label, entry, vauc, is_best in rows_t1:
        if entry is None:
            lines.append(label)
            continue
        a, e = entry["all"], entry["early"]
        va_s = f"{vauc:.3f}" if vauc is not None else "--"
        lines.append(
            f"{label} & "
            f"{fmt_cell(a, 'step1', bold=is_best)} & {fmt_cell(a, 'step1_pm1', show_std=False)} & "
            f"{fmt_cell(a, 'auroc_1st', show_std=False)} & {fmt_cell(a, 'offset', signed=True, show_std=False)} & "
            f"{fmt_cell(e, 'step1', bold=is_best)} & {fmt_cell(e, 'auroc_1st', show_std=False, bold=is_best)} & "
            f"{va_s} \\\\"
        )
    lines.append("\\bottomrule")
    (GEN_DIR / "table_versaprm_exp1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- Table 2: VersaPRM Exp 2 (Fixed-budget K-ablation + calibration) ----------
    rows_t2 = [
        ("$(N{=}1000,\\,K{=}1)$", "1,000", "unweighted", exp2_mlp["n1000_k1/unweighted"], False),
        ("$(N{=}4000,\\,K{=}1)$", "4,000", "unweighted", exp2_mlp["n4000_k1/unweighted"], False),
        ("$(N{=}1000,\\,K{=}4)$", "4,000", "unweighted", exp2_mlp["n1000_k4/unweighted"], True),
        ("$(N{=}500,\\,K{=}8)$", "4,000", "unweighted", exp2_mlp["n500_k8/unweighted"], False),
        ("\\midrule", "", "", None, False),
        ("$(N{=}1000,\\,K{=}8)$", "8,000", "unweighted", exp2_mlp["n1000_k8/unweighted"], True),
        ("$(N{=}1000,\\,K{=}8)$", "8,000", "calibrated ($\\hat{p}_i$ var-wt.)", exp2_mlp["n1000_k8/calibrated"], False),
        ("$(N{=}1000,\\,K{=}8)$", "8,000", "within-task pair ($0.5$)", exp2_mlp["n1000_k8/pair0.5"], False),
        ("$(N{=}1000,\\,K{=}8)$", "8,000", "cal. + pair ($0.5$)", exp2_mlp["n1000_k8/cal+pair0.5"], False),
    ]
    lines2 = []
    for reg, tot, loss_lbl, entry, is_best in rows_t2:
        if entry is None:
            lines2.append(reg)
            continue
        rd = entry["reldrop"]
        a, e = rd["all"], rd["early"]
        va_s = f"{entry['val_outcome_auroc']:.3f}"
        lines2.append(
            f"{reg} & {tot} & {loss_lbl} & "
            f"{fmt_cell(a, 'step1', bold=is_best)} & {fmt_cell(a, 'step1_pm1', show_std=False)} & "
            f"{fmt_cell(a, 'auroc_1st', show_std=False)} & "
            f"{fmt_cell(e, 'step1', bold=is_best)} & {fmt_cell(e, 'auroc_1st', show_std=False, bold=is_best)} & "
            f"{fmt_cell(e, 'offset', signed=True, show_std=False)} & {va_s} \\\\"
        )
    lines2.append("\\bottomrule")
    (GEN_DIR / "table_versaprm_exp2.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")

    # ---------- Table 3: PRM800K Human-Labeled Exp 3 ----------
    pr = prm["results"]
    rows_t3 = [
        ("Random", pr["Random"], None, False),
        ("Always-Last", pr["Always-Last"], None, False),
        ("Position-Prior", pr["Position-Prior"], None, False),
        ("Step-Length", pr["Step-Length"], None, False),
        ("OAT-L2 (success-only)", pr["OAT-L2"], None, False),
        ("OAT-Cos (success-only)", pr["OAT-Cos"], None, False),
        ("\\midrule", None, None, False),
        ("M1-StepMLP / maxdrop", pr["M1-StepMLP/maxdrop"], pr["M1-StepMLP/maxdrop"].get("val_outcome_auroc"), False),
        ("M1-StepMLP / reldrop", pr["M1-StepMLP/reldrop"], pr["M1-StepMLP/reldrop"].get("val_outcome_auroc"), False),
        ("M1-StepMLP+pair / reldrop", pr["M1-StepMLP+pair/reldrop"], pr["M1-StepMLP+pair/reldrop"].get("val_outcome_auroc"), False),
        ("M1-Transformer / maxdrop", pr["M1-Transformer/maxdrop"], pr["M1-Transformer/maxdrop"].get("val_outcome_auroc"), False),
        ("\\midrule", None, None, False),
        ("M3-StepDiffOnly / Survival", pr["M3-StepDiffOnly/Survival"], pr["M3-StepDiffOnly/Survival"].get("val_outcome_auroc"), False),
        ("M3-StepMLP / NoisyOR", pr["M3-StepMLP/NoisyOR"], pr["M3-StepMLP/NoisyOR"].get("val_outcome_auroc"), False),
        ("M3-StepMLP / Survival", pr["M3-StepMLP/Survival"], pr["M3-StepMLP/Survival"].get("val_outcome_auroc"), False),
        ("M3-Bidir / NoisyOR", pr["M3-Bidir/NoisyOR"], pr["M3-Bidir/NoisyOR"].get("val_outcome_auroc"), False),
        ("M3-Bidir / Survival", pr["M3-Bidir/Survival"], pr["M3-Bidir/Survival"].get("val_outcome_auroc"), True),
        ("\\midrule", None, None, False),
        ("\\emph{L2-Oracle (human step labels)}", pr["L2-Oracle"], None, False),
    ]
    lines3 = []
    for label, entry, vauc, is_best in rows_t3:
        if entry is None:
            lines3.append(label)
            continue
        a, e = entry["all"], entry["early"]
        va_s = f"{vauc:.3f}" if vauc is not None else "--"
        lines3.append(
            f"{label} & "
            f"{fmt_cell(a, 'step1', bold=is_best)} & {fmt_cell(a, 'step1_pm1', show_std=False, bold=is_best)} & "
            f"{fmt_cell(a, 'auroc_1st', show_std=False, bold=is_best)} & {fmt_cell(a, 'offset', signed=True, show_std=False)} & "
            f"{fmt_cell(e, 'step1', bold=is_best)} & {fmt_cell(e, 'auroc_1st', show_std=False, bold=is_best)} & "
            f"{va_s} \\\\"
        )
    lines3.append("\\bottomrule")
    (GEN_DIR / "table_prm800k_exp3.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")


def write_ps_table(v27: dict, diag: dict, prm: dict, ps: dict) -> None:
    """Table 4 (Exp 4): Prefix-Supervised Survival & Two-Sinks Symmetry across both datasets."""
    vp = ps["versaprm_L27.npz"]
    pp = ps["prm800k_L27.npz"]
    pr = prm["results"]

    rows = [
        ("\\emph{Ref: M1-StepMLP / reldrop}", diag["versaprm_L27.npz"]["M1-StepMLP/reldrop"], pr["M1-StepMLP/reldrop"], False, False),
        ("\\emph{Ref: M1-StepMLP+pair / reldrop}", None, pr["M1-StepMLP+pair/reldrop"], False, False),
        ("\\emph{Ref: M3-Bidir / Survival ($\\gamma{=}0$)}", v27["exp1"]["M3(lam=0.05,mu=0.0)/Survival"], pr["M3-Bidir/Survival"], False, True),
        ("\\midrule", None, None, False, False),
        ("PS-Bidir ($\\gamma{=}0.5$, no prior) / Surv.", vp["PS-Bidir(g=0.5,noPrior)/Survival"], pp["PS-Bidir(g=0.5,noPrior)/Survival"], False, False),
        ("PS-Causal ($\\gamma{=}0.5$, no prior) / Surv.", vp["PS-Causal(g=0.5,noPrior)/Survival"], pp["PS-Causal(g=0.5,noPrior)/Survival"], False, False),
        ("PS-StepMLP ($\\gamma{=}0.5$, no prior) / Surv.", vp["PS-StepMLP(g=0.5,noPrior)/Survival"], pp["PS-StepMLP(g=0.5,noPrior)/Survival"], False, False),
        ("\\midrule", None, None, False, False),
        ("PS-Causal ($\\gamma{=}0.5$, +prior) / Haz.", vp["PS-Causal(g=0.5,prior)/Hazard"], pp["PS-Causal(g=0.5,prior)/Hazard"], False, False),
        ("PS-StepMLP ($\\gamma{=}0.5$, +prior) / Haz.", vp["PS-StepMLP(g=0.5,prior)/Hazard"], pp["PS-StepMLP(g=0.5,prior)/Hazard"], False, False),
        ("PS-StepMLP ($\\gamma{=}0.5$, +prior) / Surv.", vp["PS-StepMLP(g=0.5,prior)/Survival"], pp["PS-StepMLP(g=0.5,prior)/Survival"], False, False),
        ("PS-StepMLP ($\\gamma{=}0.5$, +prior+pair) / Haz.", vp["PS-StepMLP(g=0.5,prior+pair)/Hazard"], pp["PS-StepMLP(g=0.5,prior+pair)/Hazard"], True, False),
        ("PS-StepMLP ($\\gamma{=}0.5$, +prior+pair) / Surv.", vp["PS-StepMLP(g=0.5,prior+pair)/Survival"], pp["PS-StepMLP(g=0.5,prior+pair)/Survival"], True, False),
    ]
    lines = []
    for label, ve, pe, bv, bp in rows:
        if ve is None and pe is None:
            lines.append(label)
            continue
        if ve is None:
            v_str = "-- & -- & -- & --"
        else:
            va, vr = ve["all"], ve["early"]
            v_str = (
                f"{fmt_cell(va, 'step1', bold=bv, show_std=False)} & "
                f"{fmt_cell(vr, 'step1', show_std=False)} & "
                f"{fmt_cell(va, 'auroc_1st', bold=bv, show_std=False)} & "
                f"{fmt_cell(va, 'offset', signed=True, show_std=False)}"
            )
        pa = pe["all"]
        p_str = (
            f"{fmt_cell(pa, 'step1', bold=bp, show_std=False)} & "
            f"{fmt_cell(pa, 'auroc_1st', bold=bp, show_std=False)} & "
            f"{fmt_cell(pa, 'offset', signed=True, show_std=False)}"
        )
        lines.append(f"{label} & {v_str} & {p_str} \\\\")
    lines.append("\\bottomrule")
    (GEN_DIR / "table_ps_survival.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_fig1_versaprm(v27: dict, diag: dict) -> None:
    """Figure 1: VersaPRM All vs Early Step@1 (left) and Mean Signed Offset vs Early AUROC (right)."""
    items = [
        ("Random", v27["exp1"]["Random"], C_BASE),
        ("Always-Last", v27["exp1"]["Always-Last"], C_BASE),
        ("Position-Prior", v27["exp1"]["Position-Prior"], C_BASE),
        ("Step-Length", v27["exp1"]["Step-Length"], C_BASE),
        ("OAT-Cos", v27["exp1"]["OAT-Cos"], C_BASE),
        ("M1-Transf / maxdrop", v27["exp1"]["M1-Unweighted/maxdrop"], C_M1_LT),
        ("M1-StepMLP / reldrop", diag["versaprm_L27.npz"]["M1-StepMLP/reldrop"], C_M1),
        ("M3-Bidir / Surv (L27)", v27["exp1"]["M3(lam=0.05,mu=0.0)/Survival"], C_M3),
        ("M3-StepMLP / Surv (L27)", diag["versaprm_L27.npz"]["M3-StepMLP/Survival"], C_M3_LT),
        ("M3-StepMLP / NOR (L18)", diag["versaprm_L18.npz"]["M3-StepMLP/NoisyOR"], C_SURV),
        ("L2-Oracle (upper bound)", v27["exp1"]["L2-Oracle"], C_ORACLE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    y = np.arange(len(items))
    h = 0.36
    all_m, all_s, ear_m, ear_s = [], [], [], []
    for _, ent, _ in items:
        am, as_ = get_ms(ent["all"], "step1")
        em, es_ = get_ms(ent["early"], "step1")
        all_m.append(am)
        all_s.append(as_)
        ear_m.append(em)
        ear_s.append(es_)

    ax1.barh(y - h / 2, all_m, height=h, xerr=all_s, color="#3b6ea5", alpha=0.88, label="All failed (n=942)", error_kw={"lw": 0.9, "capsize": 2})
    ax1.barh(y + h / 2, ear_m, height=h, xerr=ear_s, color="#e67e22", alpha=0.88, label="Early errors $t^\\star < T{-}1$ (n=670)", error_kw={"lw": 0.9, "capsize": 2})
    ax1.set_yticks(y)
    ax1.set_yticklabels([it[0] for it in items])
    ax1.invert_yaxis()
    ax1.set_xlabel("Step@1 Accuracy")
    ax1.set_xlim(0, 0.59)
    ax1.set_title("(a) VersaPRM: All vs. Early Step@1")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
    # Annotate collapse and winner
    ax1.annotate("last-step sink\n(0.065 early)", xy=(0.075, 7.25), xytext=(0.355, 7.35),
                 arrowprops=dict(arrowstyle="->", color="#b03a2e", lw=0.9), fontsize=7.2, color="#b03a2e", fontweight="bold")
    ax1.annotate("best pure-outcome\n(0.342 / 0.293)", xy=(0.355, 6.0), xytext=(0.405, 4.4),
                 arrowprops=dict(arrowstyle="->", color=C_M1, lw=0.9), fontsize=7.2, color=C_M1, fontweight="bold")

    # Right panel: Offset vs Early AUROC
    scatter_items = [
        ("Always-Last", v27["exp1"]["Always-Last"], C_BASE, (-44, -12)),
        ("Pos-Prior", v27["exp1"]["Position-Prior"], C_BASE, (-44, -12)),
        ("OAT-Cos", v27["exp1"]["OAT-Cos"], C_BASE, (6, -3)),
        ("M3-Bidir/NOR (L27)", v27["exp1"]["M3(lam=0.05,mu=0.0)/NoisyOR"], "#c0392b", (-78, 8)),
        ("M3-Bidir/Surv (L27)", v27["exp1"]["M3(lam=0.05,mu=0.0)/Survival"], C_M3, (-78, -14)),
        ("M3-StepMLP/Surv (L27)", diag["versaprm_L27.npz"]["M3-StepMLP/Survival"], C_M3_LT, (-24, 10)),
        ("M3-StepMLP/NOR (L18)", diag["versaprm_L18.npz"]["M3-StepMLP/NoisyOR"], C_SURV, (-18, -20)),
        ("M1-Transf / maxdrop", v27["exp1"]["M1-Unweighted/maxdrop"], C_M1_LT, (-24, 15)),
        ("M1-StepMLP / reldrop", diag["versaprm_L27.npz"]["M1-StepMLP/reldrop"], C_M1, (10, 4)),
        ("L2-Oracle", v27["exp1"]["L2-Oracle"], C_ORACLE, (8, -3)),
    ]
    ax2.axvline(0.0, color=C_DARK, lw=1.0, ls=":", alpha=0.7)
    ax2.axvspan(1.5, 2.8, color="#f5b7b1", alpha=0.22, label="Last-step sink zone")
    for lbl, ent, col, dxy in scatter_items:
        ox, _ = get_ms(ent["all"], "offset")
        ay, _ = get_ms(ent["early"], "auroc_1st")
        mk = "*" if "Oracle" in lbl else ("D" if "M1-StepMLP" in lbl else "o")
        sz = 90 if mk != "o" else 42
        ax2.scatter([ox], [ay], color=col, s=sz, marker=mk, zorder=4, edgecolors="white", linewidths=0.5)
        ax2.annotate(lbl, xy=(ox, ay), xytext=dxy, textcoords="offset points", fontsize=6.7, color=C_DARK)
    ax2.set_xlabel("Mean Signed Step Offset $\\mathbb{E}[\\hat{t} - t^\\star]$ (All Failed)")
    ax2.set_ylabel("Early-Error Step AUROC ($t^\\star < T{-}1$)")
    ax2.set_xlim(-1.25, 2.8)
    ax2.set_ylim(0.51, 0.84)
    ax2.set_title("(b) Step Bias vs. Early-Error Ranking")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig1_versaprm_exp1.pdf")
    plt.close(fig)


def make_fig2_k_ablation(exp2_mlp: dict) -> None:
    """Figure 2: Fixed-budget K-ablation (left) and calibration/pairing ablation (right) on VersaPRM L27."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.5), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Left: Fixed-budget (4,000 traces) + 1k and 8k anchors
    regimes = [
        ("1000×1\n(1k)", "n1000_k1/unweighted"),
        ("4000×1\n(4k)", "n4000_k1/unweighted"),
        ("1000×4\n(4k)", "n1000_k4/unweighted"),
        ("500×8\n(4k)", "n500_k8/unweighted"),
        ("1000×8\n(8k)", "n1000_k8/unweighted"),
    ]
    x = np.arange(len(regimes))
    w = 0.34
    am = [get_ms(exp2_mlp[k]["reldrop"]["all"], "step1")[0] for _, k in regimes]
    as_ = [get_ms(exp2_mlp[k]["reldrop"]["all"], "step1")[1] for _, k in regimes]
    em = [get_ms(exp2_mlp[k]["reldrop"]["early"], "step1")[0] for _, k in regimes]
    es_ = [get_ms(exp2_mlp[k]["reldrop"]["early"], "step1")[1] for _, k in regimes]

    ax1.axvspan(0.55, 3.45, color="#ebf5fb", alpha=0.65, zorder=0, label="Fixed 4,000-trace budget")
    ax1.bar(x - w / 2, am, width=w, yerr=as_, color=C_M1, alpha=0.9, label="All Step@1", error_kw={"lw": 0.9, "capsize": 2.5})
    ax1.bar(x + w / 2, em, width=w, yerr=es_, color="#e67e22", alpha=0.9, label="Early Step@1", error_kw={"lw": 0.9, "capsize": 2.5})
    for i in range(len(x)):
        ax1.text(x[i] - w / 2, am[i] + as_[i] + 0.005, f"{am[i]:.3f}", ha="center", va="bottom", fontsize=6.8, color=C_M1, fontweight="bold")
        ax1.text(x[i] + w / 2, em[i] + es_[i] + 0.005, f"{em[i]:.3f}", ha="center", va="bottom", fontsize=6.8, color="#b95c00", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in regimes])
    ax1.set_ylabel("Step@1 Accuracy (M1-StepMLP / reldrop)")
    ax1.set_ylim(0.18, 0.39)
    ax1.set_title("(a) Contrast ($K$) vs. Task Breadth ($N$)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    # Right: Weighting & pairing ablation at (N=1000, K=8)
    abl = [
        ("Unweighted\n(all tasks)", "n1000_k8/unweighted"),
        ("Calibrated\n($\\hat{p}_i$ var-wt.)", "n1000_k8/calibrated"),
        ("Within-task\npair (0.5)", "n1000_k8/pair0.5"),
        ("Cal. +\npair (0.5)", "n1000_k8/cal+pair0.5"),
    ]
    x2 = np.arange(len(abl))
    am2 = [get_ms(exp2_mlp[k]["reldrop"]["all"], "step1")[0] for _, k in abl]
    as2 = [get_ms(exp2_mlp[k]["reldrop"]["all"], "step1")[1] for _, k in abl]
    em2 = [get_ms(exp2_mlp[k]["reldrop"]["early"], "step1")[0] for _, k in abl]
    es2 = [get_ms(exp2_mlp[k]["reldrop"]["early"], "step1")[1] for _, k in abl]

    ax2.bar(x2 - w / 2, am2, width=w, yerr=as2, color=C_M1, alpha=0.9, label="All Step@1", error_kw={"lw": 0.9, "capsize": 2.5})
    ax2.bar(x2 + w / 2, em2, width=w, yerr=es2, color="#e67e22", alpha=0.9, label="Early Step@1", error_kw={"lw": 0.9, "capsize": 2.5})
    for i in range(len(x2)):
        ax2.text(x2[i] - w / 2, am2[i] + as2[i] + 0.005, f"{am2[i]:.3f}", ha="center", va="bottom", fontsize=6.8, color=C_M1, fontweight="bold")
        ax2.text(x2[i] + w / 2, em2[i] + es2[i] + 0.005, f"{em2[i]:.3f}", ha="center", va="bottom", fontsize=6.8, color="#b95c00", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([a[0] for a in abl])
    ax2.set_ylim(0.18, 0.39)
    ax2.set_title("(b) Loss Weighting & Pairing at $1000{\\times}8$")

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig2_k_ablation.pdf")
    plt.close(fig)


def make_fig3_prm800k(prm: dict) -> None:
    """Figure 3: Human-labeled PRM800K Step@1 & AUROC (left) and NoisyOR->Survival jump (right)."""
    pr = prm["results"]
    items = [
        ("Random", pr["Random"], C_BASE),
        ("Always-Last", pr["Always-Last"], C_BASE),
        ("Position-Prior", pr["Position-Prior"], C_BASE),
        ("OAT-Cos (success-only)", pr["OAT-Cos"], C_BASE),
        ("Step-Length", pr["Step-Length"], C_BASE),
        ("M1-StepMLP / reldrop", pr["M1-StepMLP/reldrop"], C_M1_LT),
        ("M1-StepMLP+pair / reldrop", pr["M1-StepMLP+pair/reldrop"], C_M1),
        ("M1-Transformer / maxdrop", pr["M1-Transformer/maxdrop"], C_M1_LT),
        ("M3-Bidir / NoisyOR", pr["M3-Bidir/NoisyOR"], C_M3_LT),
        ("M3-StepMLP / Survival", pr["M3-StepMLP/Survival"], C_SURV),
        ("M3-Bidir / Survival", pr["M3-Bidir/Survival"], "#0e8a5c"),
        ("L2-Oracle (human labels)", pr["L2-Oracle"], C_ORACLE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.45, 0.95]})

    y = np.arange(len(items))
    s1_m = [get_ms(it[1]["all"], "step1")[0] for it in items]
    s1_s = [get_ms(it[1]["all"], "step1")[1] for it in items]
    cols = [it[2] for it in items]

    bars = ax1.barh(y, s1_m, height=0.64, xerr=s1_s, color=cols, alpha=0.92, error_kw={"lw": 0.9, "capsize": 2})
    for i, (m, s) in enumerate(zip(s1_m, s1_s)):
        auc, _ = get_ms(items[i][1]["all"], "auroc_1st")
        ax1.text(m + s + 0.008, i, f"{m:.3f}  (AUC {auc:.3f})", va="center", fontsize=7.0,
                 fontweight="bold" if i in (6, 9, 10, 11) else "normal", color=C_DARK)
    ax1.set_yticks(y)
    ax1.set_yticklabels([it[0] for it in items])
    ax1.invert_yaxis()
    ax1.set_xlabel("Step@1 Accuracy on Human-Labeled PRM800K Test (n=2,013)")
    ax1.set_xlim(0, 0.63)
    ax1.set_title("(a) Human-Labeled PRM800K: Outcome-Only vs. Oracle")
    ax1.annotate("78% of L2 Oracle\n(zero step labels)", xy=(0.362, 10), xytext=(0.41, 7.9),
                 arrowprops=dict(arrowstyle="->", color="#0e8a5c", lw=1.0), fontsize=7.3, color="#0e8a5c", fontweight="bold")

    # Right panel: NoisyOR -> Survival transformation (Offset vs Step@1)
    pairs = [
        ("M3-Bidir", pr["M3-Bidir/NoisyOR"], pr["M3-Bidir/Survival"], "#0e8a5c", (4, 10), (-10, 12)),
        ("M3-StepMLP", pr["M3-StepMLP/NoisyOR"], pr["M3-StepMLP/Survival"], C_M1, (-6, -24), (8, -22)),
    ]
    ax2.axvline(0.0, color=C_DARK, lw=1.0, ls=":", alpha=0.7)
    for name, nor, srv, col, off0, off1 in pairs:
        x0, _ = get_ms(nor["all"], "offset")
        y0, _ = get_ms(nor["all"], "step1")
        x1, _ = get_ms(srv["all"], "offset")
        y1, _ = get_ms(srv["all"], "step1")
        ax2.scatter([x0], [y0], color=C_M3, s=58, marker="s", zorder=4)
        ax2.scatter([x1], [y1], color=col, s=72, marker="D", zorder=5)
        ax2.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=col, lw=1.4, shrinkA=5, shrinkB=5))
        ax2.annotate(f"{name}\nNoisyOR ({y0:.3f})", xy=(x0, y0), xytext=off0, textcoords="offset points",
                     ha="center", fontsize=6.7, color=C_DARK)
        ax2.annotate(f"{name}\nSurvival ({y1:.3f})", xy=(x1, y1), xytext=off1, textcoords="offset points",
                     ha="center", fontsize=7.0, fontweight="bold", color=col)
    # Reference points
    for rname, ent, col, mk, dxy in [
        ("M1+pair/reldrop", pr["M1-StepMLP+pair/reldrop"], C_M1, "o", (-24, -18)),
        ("L2-Oracle", pr["L2-Oracle"], C_ORACLE, "*", (8, -3)),
    ]:
        rx, _ = get_ms(ent["all"], "offset")
        ry, _ = get_ms(ent["all"], "step1")
        ax2.scatter([rx], [ry], color=col, s=85 if mk == "*" else 48, marker=mk, zorder=4)
        ax2.annotate(f"{rname} ({ry:.3f})", xy=(rx, ry), xytext=dxy, textcoords="offset points", fontsize=6.8, color=col)
    ax2.set_xlabel("Mean Signed Step Offset $\\mathbb{E}[\\hat{t} - t^\\star]$")
    ax2.set_ylabel("Step@1 Accuracy")
    ax2.set_xlim(-2.9, 4.9)
    ax2.set_ylim(0.18, 0.50)
    ax2.set_title("(b) Survival Posterior Fixes Late-Symptom Bias")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig3_prm800k_exp3.pdf")
    plt.close(fig)


def make_fig4_ps_survival(v27: dict, diag: dict, prm: dict, ps: dict) -> None:
    """Figure 4: Two-Sinks Symmetry (left: signed offsets) and Dual-Dataset Pareto (right: VersaPRM vs PRM800K AUROC)."""
    vp = ps["versaprm_L27.npz"]
    pp = ps["prm800k_L27.npz"]
    pr = prm["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Signed Offset across both datasets showing First-Step Sink vs Zero-Bias vs Last-Step Sink
    bar_items = [
        ("PS-Bidir ($\\gamma{=}0.5$, no prior)", vp["PS-Bidir(g=0.5,noPrior)/Survival"], pp["PS-Bidir(g=0.5,noPrior)/Survival"]),
        ("PS-StepMLP ($\\gamma{=}0.5$, no prior)", vp["PS-StepMLP(g=0.5,noPrior)/Survival"], pp["PS-StepMLP(g=0.5,noPrior)/Survival"]),
        ("PS-StepMLP (+prior+pair) / Surv", vp["PS-StepMLP(g=0.5,prior+pair)/Survival"], pp["PS-StepMLP(g=0.5,prior+pair)/Survival"]),
        ("PS-StepMLP (+prior+pair) / Haz", vp["PS-StepMLP(g=0.5,prior+pair)/Hazard"], pp["PS-StepMLP(g=0.5,prior+pair)/Hazard"]),
        ("M1-StepMLP / reldrop", diag["versaprm_L27.npz"]["M1-StepMLP/reldrop"], pr["M1-StepMLP/reldrop"]),
        ("M3-Bidir / Survival ($\\gamma{=}0$)", v27["exp1"]["M3(lam=0.05,mu=0.0)/Survival"], pr["M3-Bidir/Survival"]),
        ("M3-Bidir / NoisyOR ($\\gamma{=}0$)", v27["exp1"]["M3(lam=0.05,mu=0.0)/NoisyOR"], pr["M3-Bidir/NoisyOR"]),
    ]
    y = np.arange(len(bar_items))
    h = 0.35
    v_off = [get_ms(it[1]["all"], "offset")[0] for it in bar_items]
    p_off = [get_ms(it[2]["all"], "offset")[0] for it in bar_items]

    ax1.axvspan(-5.3, -3.3, color="#f5b7b1", alpha=0.22, label="First-step sink")
    ax1.axvspan(1.6, 4.1, color="#fad7a0", alpha=0.28, label="Last-step / late sink")
    ax1.axvline(0.0, color=C_DARK, lw=1.0, ls=":")
    ax1.barh(y - h / 2, v_off, height=h, color=C_M1, alpha=0.9, label="VersaPRM offset")
    ax1.barh(y + h / 2, p_off, height=h, color=C_SURV, alpha=0.9, label="PRM800K offset")
    ax1.set_yticks(y)
    ax1.set_yticklabels([it[0] for it in bar_items])
    ax1.invert_yaxis()
    ax1.set_xlim(-5.3, 4.1)
    ax1.set_xlabel("Mean Signed Step Offset $\\mathbb{E}[\\hat{t} - t^\\star]$")
    ax1.set_title("(a) Two-Sinks Symmetry Across Both Datasets")
    ax1.legend(loc="lower left", ncol=2, fontsize=6.8, frameon=True, framealpha=0.92)

    # Right: Dual-dataset Step AUROC (VersaPRM Early AUROC vs PRM800K All AUROC)
    pts = [
        ("OAT-Cos", v27["exp1"]["OAT-Cos"], pr["OAT-Cos"], C_BASE, "o", (6, -3)),
        ("M1-StepMLP/reldrop", diag["versaprm_L27.npz"]["M1-StepMLP/reldrop"], pr["M1-StepMLP/reldrop"], C_M1_LT, "o", (-46, -15)),
        ("M1-Transf/maxdrop", v27["exp1"]["M1-Unweighted/maxdrop"], pr["M1-Transformer/maxdrop"], C_M1_LT, "o", (7, -4)),
        ("M3-Bidir/Surv ($\\gamma{=}0$)", v27["exp1"]["M3(lam=0.05,mu=0.0)/Survival"], pr["M3-Bidir/Survival"], C_M3, "s", (7, -3)),
        ("PS-Bidir (no prior)", vp["PS-Bidir(g=0.5,noPrior)/Survival"], pp["PS-Bidir(g=0.5,noPrior)/Survival"], "#c0392b", "x", (6, -3)),
        ("PS-StepMLP (no prior)", vp["PS-StepMLP(g=0.5,noPrior)/Survival"], pp["PS-StepMLP(g=0.5,noPrior)/Survival"], "#d98880", "x", (-58, 9)),
        ("PS-StepMLP/Haz\n(+prior+pair)", vp["PS-StepMLP(g=0.5,prior+pair)/Hazard"], pp["PS-StepMLP(g=0.5,prior+pair)/Hazard"], C_M1, "D", (8, -14)),
        ("PS-StepMLP/Surv\n(+prior+pair)", vp["PS-StepMLP(g=0.5,prior+pair)/Survival"], pp["PS-StepMLP(g=0.5,prior+pair)/Survival"], "#0e8a5c", "D", (-82, 8)),
        ("L2-Oracle", v27["exp1"]["L2-Oracle"], pr["L2-Oracle"], C_ORACLE, "*", (-52, -4)),
    ]
    for lbl, ve, pe, col, mk, dxy in pts:
        vx, _ = get_ms(ve["all"], "auroc_1st")
        py, _ = get_ms(pe["all"], "auroc_1st")
        sz = 95 if mk == "*" else (60 if mk == "D" else 44)
        kw = {"linewidths": 1.5} if mk == "x" else {"edgecolors": "white", "linewidths": 0.7}
        ax2.scatter([vx], [py], color=col, s=sz, marker=mk, zorder=4, **kw)
        ax2.annotate(lbl, xy=(vx, py), xytext=dxy, textcoords="offset points", fontsize=6.7, color=C_DARK,
                     fontweight="bold" if "+prior+pair" in lbl or "Oracle" in lbl else "normal")
    ax2.set_xlabel("VersaPRM Step AUROC (All Failed)")
    ax2.set_ylabel("PRM800K Step AUROC (Human-Labeled)")
    ax2.set_xlim(0.36, 0.90)
    ax2.set_ylim(0.54, 0.89)
    ax2.set_title("(b) Dual-Dataset AUROC Frontier (Layer 27)")

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig4_ps_survival.pdf")
    plt.close(fig)


def main() -> None:
    set_mpl_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    v27 = json.loads((RES_DIR / "versaprm_head_to_head" / "versaprm_L27.json").read_text())
    v18 = json.loads((RES_DIR / "versaprm_head_to_head" / "versaprm_L18.json").read_text())
    diag = json.loads((RES_DIR / "last_step_collapse" / "diag_m3_sink.json").read_text())
    exp2_mlp = json.loads((RES_DIR / "rollouts_vs_breadth" / "exp2_stepmlp_L27.json").read_text())
    prm = json.loads((RES_DIR / "prm800k_human_labels" / "exp3_prm800k_L27.json").read_text())
    ps = json.loads((RES_DIR / "prefix_supervised_survival" / "ps_survival_both.json").read_text())

    write_tables(v27, v18, diag, exp2_mlp, prm)
    write_ps_table(v27, diag, prm, ps)
    make_fig1_versaprm(v27, diag)
    make_fig2_k_ablation(exp2_mlp)
    make_fig3_prm800k(prm)
    make_fig4_ps_survival(v27, diag, prm, ps)
    print("Generated tables and figures successfully.")


if __name__ == "__main__":
    main()
