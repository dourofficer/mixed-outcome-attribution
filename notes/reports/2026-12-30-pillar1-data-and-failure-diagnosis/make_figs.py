"""Generate publication-grade vector figures for the Pillar 1 technical report.

Follows notes/writing_guide/writing_guide.tex Section 4.1 strictly:
- Regular (non-bold) serif typography everywhere (Computer Modern / DejaVu Serif fallback)
- Exact consolidated palette (#1A387A, #1F802E, #B83227, #D97706, #6B3FA0, #6C757D)
- Target print widths matching A4 with 1.45 cm margins (text width = 18.1 cm = 7.126 in)
- Open top/right spines, dotted horizontal gridlines, 300 dpi tight vector PDFs
- Zero legend or label overlap verified visually
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Exact Writing Guide Section 4.1 Palette ----
PAL_NAVY = "#1A387A"
PAL_GREEN = "#1F802E"
PAL_RED = "#B83227"
PAL_AMBER = "#D97706"
PAL_PURPLE = "#6B3FA0"
PAL_SLATE = "#6C757D"
PAL_GRID = "#BDC3C7"
PAL_LEGEND_EDGE = "#DEE2E6"

TEXTWIDTH_IN = 7.126  # 18.1 cm on A4 with 1.45 cm margins

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.weight": "normal",
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#222222",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "axes.labelsize": 8.1,
        "axes.titlesize": 8.3,
        "legend.fontsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

OUT_DIR = Path(__file__).resolve().parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.65, color=PAL_GRID, alpha=0.50, zorder=0)
    ax.set_axisbelow(True)


def make_fig1_observability_collapse() -> None:
    """Grouped bar chart: Top-1 logit-drop accuracy by causal observability regime (359 traces)."""
    splits = [
        "WW-HC\n(n=58)",
        "WW-AG*\n(n=124)",
        "TE-M1\n(n=90)",
        "TE-Cap\n(n=85)",
        "All Splits\n(n=359)",
    ]
    intrinsic = [37.50, 36.54, 15.79, 20.69, 29.84]
    delayed = [20.00, 5.56, 10.00, 5.00, 9.40]
    external = [14.29, 30.56, 16.13, 33.33, 25.42]

    fig, ax = plt.subplots(figsize=(0.94 * TEXTWIDTH_IN, 2.45))
    x = np.arange(len(splits))
    w = 0.24

    b1 = ax.bar(
        x - w,
        intrinsic,
        width=w,
        color=PAL_NAVY,
        edgecolor="#111111",
        linewidth=0.6,
        label="Intrinsic at step $t$ (34.54%)",
        zorder=3,
    )
    b2 = ax.bar(
        x,
        delayed,
        width=w,
        color=PAL_RED,
        edgecolor="#111111",
        linewidth=0.6,
        label="Delayed to step $t{+}1$ (32.59%)",
        zorder=3,
    )
    b3 = ax.bar(
        x + w,
        external,
        width=w,
        color=PAL_SLATE,
        edgecolor="#111111",
        linewidth=0.6,
        label="External, visual, or gold (32.87%)",
        zorder=3,
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.9,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.7,
                color="#1A1A1A",
            )

    ax.axvline(3.5, color=PAL_GRID, linestyle="--", linewidth=0.9, alpha=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=7.5)
    ax.set_ylabel("Logit-drop Top-1 accuracy (%)", fontsize=8.1)
    ax.set_ylim(0, 44.0)
    ax.set_yticks([0, 10, 20, 30, 40])
    _clean_axes(ax)
    # Place legend cleanly above axes so zero bars/labels are ever touched
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
        facecolor="white",
        edgecolor=PAL_LEGEND_EDGE,
        framealpha=0.94,
        ncol=3,
        columnspacing=1.1,
        borderpad=0.32,
        handlelength=1.35,
    )
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "observability_collapse.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_te_cap_sawtooth() -> None:
    """Line chart: Real TraceElephant CaptainAgent GAIA Task 0 step-validity sawtooth curve."""
    steps = np.arange(21)
    z = np.array(
        [
            2.30,
            2.69,
            1.07,
            3.91,
            2.04,
            3.63,
            1.54,
            4.26,
            2.52,
            5.77,
            -0.08,
            4.50,
            2.44,
            3.91,
            3.95,
            6.37,
            1.40,
            3.53,
            -3.52,
            0.88,
            0.56,
        ],
        dtype=float,
    )
    is_speaker_select = np.array([i in {1, 3, 5, 7, 9, 11, 13, 15, 17} for i in steps])
    is_orch_other = np.array([i in {0, 19, 20} for i in steps])
    is_expert = ~(is_speaker_select | is_orch_other)

    fig, ax = plt.subplots(figsize=(0.96 * TEXTWIDTH_IN, 2.65))

    ax.axhspan(2.6, 6.6, color="#EAF0FA", alpha=0.55, zorder=0)
    ax.axhline(0.0, color="#555555", linestyle="-", linewidth=0.65, alpha=0.7, zorder=1)
    ax.axvline(10, color=PAL_GREEN, linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)

    ax.plot(steps, z, color=PAL_NAVY, linewidth=1.45, zorder=3, label="Step-validity logit $z_t$")
    ax.scatter(
        steps[is_speaker_select],
        z[is_speaker_select],
        s=22,
        color=PAL_NAVY,
        marker="^",
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
        label="Orchestrator speaker selection",
    )
    ax.scatter(
        steps[is_expert],
        z[is_expert],
        s=20,
        color=PAL_SLATE,
        marker="o",
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
        label="Expert execution turn",
    )
    ax.scatter(
        [10],
        [z[10]],
        s=80,
        color=PAL_GREEN,
        marker="*",
        edgecolors="#111111",
        linewidths=0.55,
        zorder=6,
        label="True earliest error ($t^\\star{=}10$)",
    )
    ax.scatter(
        [18],
        [z[18]],
        s=80,
        color=PAL_AMBER,
        marker="*",
        edgecolors="#111111",
        linewidths=0.55,
        zorder=6,
        label="Predicted error ($\\hat{t}{=}18$)",
    )

    ax.annotate(
        "True error $t^\\star{=}10$: PDF extraction\n($z_{10}{=}-0.08$, drop $+5.85$)",
        xy=(10, z[10]),
        xytext=(2.3, -2.55),
        fontsize=7.0,
        color=PAL_GREEN,
        arrowprops=dict(arrowstyle="->", color=PAL_GREEN, lw=0.85, shrinkA=2, shrinkB=4),
    )
    ax.annotate(
        "Immediate rebound\n($z_{11}{=}+4.50$)",
        xy=(11, z[11]),
        xytext=(10.6, 5.55),
        fontsize=6.9,
        color=PAL_NAVY,
        arrowprops=dict(arrowstyle="->", color=PAL_NAVY, lw=0.8, shrinkA=2, shrinkB=4),
    )
    ax.annotate(
        "Late hijack $\\hat{t}{=}18$\nVerification Expert\n($z_{18}{=}-3.52$, drop $+7.05$)",
        xy=(18, z[18]),
        xytext=(11.9, -4.05),
        fontsize=7.0,
        color=PAL_RED,
        arrowprops=dict(arrowstyle="->", color=PAL_RED, lw=0.85, shrinkA=2, shrinkB=4),
    )

    ax.set_xlabel("Trajectory step index $t$", fontsize=8.1)
    ax.set_ylabel("Step-validity logit $z_t$", fontsize=8.1)
    ax.set_xticks(np.arange(0, 21, 2))
    ax.set_xlim(-0.6, 20.8)
    ax.set_ylim(-4.65, 7.15)
    _clean_axes(ax)
    # Legend cleanly above plot area -> zero overlap with curve or callouts!
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
        facecolor="white",
        edgecolor=PAL_LEGEND_EDGE,
        framealpha=0.94,
        ncol=3,
        columnspacing=0.9,
        borderpad=0.32,
        handlelength=1.35,
    )
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "te_cap_sawtooth.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_terminal_hijack_and_masking() -> None:
    """Two-panel figure: (a) interior terminal hijack rates and (b) post-hoc masking trade-off."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(0.96 * TEXTWIDTH_IN, 2.55), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    # Panel (a): Interior terminal hijack rate (>= T-2) on interior-GT traces
    cats = ["WW-HC\n(n=47)", "TE-M1\n(n=83)", "WW-AG\n(n=92)", "TE-Cap\n(n=81)"]
    single_mil = [29.79, 32.53, 47.83, 7.41]
    sibling_mil = [8.51, 19.28]

    x1 = np.arange(len(cats))
    w1 = 0.28
    # Center single bars on WW-AG/TE-Cap, add subtle gap between paired bars on WW-HC/TE-M1
    pos_s = np.array([x1[0] - w1 / 2 - 0.02, x1[1] - w1 / 2 - 0.02, x1[2], x1[3]])
    pos_c = np.array([x1[0] + w1 / 2 + 0.02, x1[1] + w1 / 2 + 0.02])

    b_s = ax1.bar(
        pos_s,
        single_mil,
        width=w1,
        color=PAL_RED,
        edgecolor="#111111",
        linewidth=0.6,
        label="Single-trajectory MIL",
        zorder=3,
    )
    b_c = ax1.bar(
        pos_c,
        sibling_mil,
        width=w1,
        color=PAL_NAVY,
        edgecolor="#111111",
        linewidth=0.6,
        label="Shared-prefix sibling contrast",
        zorder=3,
    )

    for bar in b_s:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.1,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#1A1A1A",
        )
    for bar in b_c:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0 + 0.03,
            h + 1.1,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=PAL_NAVY,
        )

    ax1.set_title("(a) Terminal hijack on interior errors", fontsize=8.2, pad=22)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=7.3)
    ax1.set_ylabel("Hijack rate (%)", fontsize=8.0)
    ax1.set_ylim(0, 56.0)
    ax1.set_yticks([0, 15, 30, 45])
    _clean_axes(ax1)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=True,
        facecolor="white",
        edgecolor=PAL_LEGEND_EDGE,
        framealpha=0.94,
        ncol=2,
        columnspacing=0.7,
        borderpad=0.25,
        handlelength=1.15,
        fontsize=6.7,
    )

    # Panel (b): Post-hoc terminal masking (t < T-2) counterfactual
    splits_b = ["WW-HC\n(n=58)", "TE-M1\n(n=90)", "WW-AG\n(n=126)", "TE-Cap\n(n=85)"]
    raw_t1 = [25.86, 14.44, 25.40, 22.35]
    mask_t1 = [22.41, 15.56, 28.57, 24.71]
    rec_labels = ["+5 / -7", "+3 / -2", "+17 / -13", "+2 / 0"]

    x2 = np.arange(len(splits_b))
    w2 = 0.29
    br = ax2.bar(
        x2 - w2 / 2 - 0.015,
        raw_t1,
        width=w2,
        color=PAL_SLATE,
        edgecolor="#111111",
        linewidth=0.6,
        label="Unmasked logit drop",
        zorder=3,
    )
    bm = ax2.bar(
        x2 + w2 / 2 + 0.015,
        mask_t1,
        width=w2,
        color=PAL_PURPLE,
        edgecolor="#111111",
        linewidth=0.6,
        label="Post-hoc masked ($t < T{-}2$)",
        zorder=3,
    )

    for idx, (b_raw, b_msk, tag) in enumerate(zip(br, bm, rec_labels)):
        hr = b_raw.get_height()
        hm = b_msk.get_height()
        ax2.text(
            b_raw.get_x() + b_raw.get_width() / 2.0 - 0.02,
            hr + 0.7,
            f"{hr:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color="#333333",
        )
        ax2.text(
            b_msk.get_x() + b_msk.get_width() / 2.0 + 0.02,
            hm + 0.7,
            f"{hm:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color=PAL_PURPLE,
        )
        top_y = max(hr, hm) + 3.8
        ax2.text(
            x2[idx],
            top_y,
            f"({tag})",
            ha="center",
            va="bottom",
            fontsize=6.4,
            color=PAL_RED if idx == 0 else "#444444",
        )

    ax2.set_title("(b) Post-hoc terminal masking ($t < T{-}2$)", fontsize=8.2, pad=22)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(splits_b, fontsize=7.3)
    ax2.set_ylabel("Overall Top-1 accuracy (%)", fontsize=8.0)
    ax2.set_ylim(0, 38.0)
    ax2.set_yticks([0, 10, 20, 30])
    _clean_axes(ax2)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=True,
        facecolor="white",
        edgecolor=PAL_LEGEND_EDGE,
        framealpha=0.94,
        ncol=2,
        columnspacing=0.7,
        borderpad=0.25,
        handlelength=1.15,
        fontsize=6.7,
    )

    fig.tight_layout(pad=0.45, w_pad=1.2)
    fig.savefig(OUT_DIR / "terminal_hijack_and_masking.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_observability_collapse()
    make_fig2_te_cap_sawtooth()
    make_fig3_terminal_hijack_and_masking()
    print("Generated 3 refined figures in", OUT_DIR)
