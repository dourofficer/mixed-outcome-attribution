"""Generate all three Gallery figures for notes/writing_guide/ following consolidated visual standards.

Rules enforced across all figures:
- Consolidated colorblind-safe palette aligned with notes/tutorial/cpstyle.tex.
- Regular (non-bold) serif typography everywhere (including Computer Modern math text).
- Exact two-decimal percentage formatting on accuracy metrics.
- Narrow flush grouped bars (w=0.24), compact frameless square-celled heatmap without redundant colorbar, 300 dpi vector PDFs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

# Consolidated publication palette
NAVY = "#1A387A"
NAVY_DARK = "#102552"
GREEN = "#1F802E"
RED = "#B83227"
AMBER = "#D97706"
PURPLE = "#6B3FA0"
SLATE = "#6C757D"
SLATE_LIGHT = "#9AA3AD"
SLATE_EDGE = "#5C646D"
GRID_GRAY = "#BDC3C7"
INK = "#1A1A1F"

NAVY_CMAP = LinearSegmentedColormap.from_list(
    "guide_navy",
    ["#EAF0FA", "#CBDDF5", "#89ABD9", "#446CB0", NAVY],
)


def apply_base_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.weight": "normal",
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.5,
        "axes.titleweight": "normal",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def logit_drop_pred(z: np.ndarray) -> int:
    d = np.empty_like(z)
    d[0] = -z[0]
    if len(z) > 1:
        d[1:] = z[:-1] - z[1:]
    return int(np.argmax(d)) + 1


def make_line_exemplar(out_dir: Path) -> None:
    apply_base_style()
    root = Path(__file__).resolve().parents[2]
    cand_path = (
        root
        / "assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/figure_candidates.json"
    )
    data = json.loads(cand_path.read_text(encoding="utf-8"))
    tid = "traceelephant_m1_gaia_gaia_task_145_gpt_4o_lsmpmqqjeuel"
    rec = next(c for c in data["top10_overall"] if c["id"] == tid)

    T = int(rec["n_valid_steps"])
    gt_pos = int(rec["gt_valid_pos"]) + 1
    steps = np.arange(1, T + 1)

    panels = [
        ("Mean Pooling MIL", np.array(rec["mean_mil"]["valid_logits"], dtype=float), SLATE),
        ("Soft-Min MIL", np.array(rec["softmin_mil"]["valid_logits"], dtype=float), RED),
        ("Bottom-$k$ Mean MIL (Ours)", np.array(rec["botk_mean_mil"]["valid_logits"], dtype=float), NAVY),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.02), sharey=True, dpi=300)

    for idx_p, (ax, (title, z, color)) in enumerate(zip(axes, panels)):
        pred = logit_drop_pred(z)

        ax.axhline(0.0, color=GRID_GRAY, linewidth=0.65, linestyle=":", zorder=1)
        ax.axvline(gt_pos, color=GREEN, linewidth=1.15, linestyle="--", zorder=2)
        ax.axvspan(gt_pos - 0.45, gt_pos + 0.45, color="#EAF7EC", alpha=0.85, zorder=0)

        ax.plot(steps, z, color=color, linewidth=1.45, marker="o", markersize=2.7, zorder=3)
        ax.scatter(
            [pred], [z[pred - 1]],
            s=80, marker="*",
            color=GREEN if pred == gt_pos else AMBER,
            edgecolor="black", linewidth=0.55, zorder=5,
        )

        ax.text(
            gt_pos - 0.6, 8.6, f"$t^*={gt_pos}$",
            color=GREEN, fontsize=7.4, ha="right", va="top",
        )

        if idx_p == 0:
            ax.annotate(
                f"Pred. $\\hat{{t}}={pred}$\n(diluted)",
                xy=(pred, z[pred - 1]),
                xytext=(1.3, -9.8),
                fontsize=7.0, color="#495057",
                arrowprops=dict(arrowstyle="->", color="#495057", lw=0.85),
            )
        elif idx_p == 1:
            ax.annotate(
                f"Pred. $\\hat{{t}}={pred}$",
                xy=(pred, z[pred - 1]),
                xytext=(1.3, -6.5),
                fontsize=7.0, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.85),
            )
            ax.annotate(
                "Min at $t=21$\n(terminal)",
                xy=(21, z[20]),
                xytext=(14.5, -10.6),
                fontsize=6.6, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8),
            )
        else:
            ax.annotate(
                f"Pred. $\\hat{{t}}={pred}=t^*$\n(exact match)",
                xy=(pred, z[pred - 1]),
                xytext=(1.5, -9.5),
                fontsize=7.0, color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85),
            )

        ax.set_title(title, pad=4)
        ax.set_xlabel("Step $t$")
        ax.set_xticks([1, 5, 10, 14, 18, 21])
        ax.set_xlim(0.4, T + 0.7)
        ax.set_ylim(-11.5, 9.2)
        ax.grid(axis="y", linestyle=":", color=GRID_GRAY, alpha=0.45)

    axes[0].set_ylabel("Step-validity logit $z_t$")

    out_pdf = out_dir / "mil_pooling_comparison.pdf"
    fig.tight_layout(pad=0.35, w_pad=0.65)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_pdf)


def make_bar_exemplar(out_dir: Path) -> None:
    apply_base_style()
    fig, ax = plt.subplots(figsize=(3.30, 2.02), dpi=300)

    benches = ["WW-HC", "TE-M1"]
    acc_no = [27.59, 22.22]
    acc_wi = [31.03, 27.78]
    deltas = ["+3.45", "+5.56"]

    x = np.arange(len(benches))
    w = 0.24

    bars_no = ax.bar(
        x - w / 2, acc_no, width=w, color=SLATE_LIGHT, edgecolor=SLATE_EDGE,
        linewidth=0.65, label="w/o $\\mathcal{L}_{\\mathrm{prefix}}$ ($\\lambda{=}0$)", zorder=3,
    )
    bars_wi = ax.bar(
        x + w / 2, acc_wi, width=w, color=NAVY, edgecolor=NAVY_DARK,
        linewidth=0.65, label="w/ $\\mathcal{L}_{\\mathrm{prefix}}$ ($\\lambda{=}0.25$)", zorder=3,
    )

    for b, v in zip(bars_no, acc_no):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.2f}",
            ha="center", va="bottom", fontsize=6.7, color="#495057",
        )
    for b, v, d in zip(bars_wi, acc_wi, deltas):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.2f}\n({d})",
            ha="center", va="bottom", fontsize=6.7, color=NAVY,
            linespacing=1.10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(benches, fontsize=8.0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0.0, 44.5)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.grid(axis="y", linestyle=":", color=GRID_GRAY, alpha=0.50, zorder=0)
    ax.legend(
        loc="upper right", frameon=True, framealpha=0.94,
        edgecolor="#DEE2E6", fontsize=7.0, handlelength=1.15,
        borderpad=0.3, labelspacing=0.25,
    )

    out_pdf = out_dir / "sibling_contrast_ablation.pdf"
    fig.tight_layout(pad=0.3)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_pdf)


def make_heatmap_exemplar(out_dir: Path) -> None:
    apply_base_style()
    fig, ax = plt.subplots(figsize=(3.10, 2.35), dpi=300)

    methods = [
        "Warm-Start",
        "OAT$^\\dagger$",
        "SOAP$^\\dagger$",
        "Ours",
    ]
    metrics = ["Top-1", "Top-3", "Top-1", "Top-3"]
    data = np.array([
        [10.34, 15.52, 15.56, 25.56],
        [ 8.62, 21.84,  8.89, 22.59],
        [25.86, 36.21, 20.00, 33.33],
        [29.31, 48.28, 23.89, 33.89],
    ])

    vmin, vmax = 5.0, 52.0
    ax.imshow(data, cmap=NAVY_CMAP, vmin=vmin, vmax=vmax, aspect="equal")

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_yticks(np.arange(len(methods)))
    ax.set_xticklabels(metrics, fontsize=7.2, color=INK)
    ax.set_yticklabels(methods, fontsize=7.5, color=INK)
    ax.xaxis.tick_top()

    # Flush square cells with zero gaps and no outer frame
    ax.tick_params(which="major", top=False, bottom=False, left=False, pad=4)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Grouped benchmark headers matching Figure 3 and Table 7 naming
    trans = ax.get_xaxis_transform()
    for x0, x1, label in [(-0.42, 1.42, "WW-HC"), (1.58, 3.42, "TE-M1")]:
        ax.plot([x0, x1], [1.135, 1.135], color=SLATE_EDGE, linewidth=0.7,
                transform=trans, clip_on=False)
        ax.text((x0 + x1) / 2, 1.175, label, ha="center", va="bottom",
                fontsize=7.8, color=INK, transform=trans, clip_on=False)

    # Contrast-adaptive regular-weight 2-decimal labels (~60% switch threshold)
    threshold = 35.0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_color = "white" if val >= threshold else INK
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color=txt_color, fontsize=7.0,
            )

    out_pdf = out_dir / "heatmap_exemplar.pdf"
    fig.tight_layout(pad=0.25)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_pdf)


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_line_exemplar(out_dir)
    make_bar_exemplar(out_dir)
    make_heatmap_exemplar(out_dir)


if __name__ == "__main__":
    main()
