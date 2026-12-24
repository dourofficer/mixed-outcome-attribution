"""Generate compact single-panel bar chart for matched OOD Top-1 ablation of shared-prefix sibling contrast."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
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

    fig, ax = plt.subplots(figsize=(3.30, 2.02), dpi=300)

    benches = ["WW-HC", "TE-M1"]
    acc_no = [27.59, 22.22]
    acc_wi = [31.03, 27.78]
    deltas = ["+3.45", "+5.56"]

    x = np.arange(len(benches))
    w = 0.24

    bars_no = ax.bar(
        x - w / 2, acc_no, width=w, color="#9AA3AD", edgecolor="#5C646D",
        linewidth=0.65, label="w/o $\\mathcal{L}_{\\mathrm{prefix}}$ ($\\lambda{=}0$)", zorder=3,
    )
    bars_wi = ax.bar(
        x + w / 2, acc_wi, width=w, color="#1A387A", edgecolor="#102552",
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
            ha="center", va="bottom", fontsize=6.7, color="#1A387A",
            linespacing=1.10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(benches, fontsize=8.0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0.0, 44.5)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.grid(axis="y", linestyle=":", color="#BDC3C7", alpha=0.50, zorder=0)
    ax.legend(
        loc="upper right", frameon=True, framealpha=0.94,
        edgecolor="#DEE2E6", fontsize=7.0, handlelength=1.15,
        borderpad=0.3, labelspacing=0.25,
    )

    out_dir = Path(__file__).resolve().parent / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "sibling_contrast_ablation.pdf"
    fig.tight_layout(pad=0.3)
    fig.savefig(out_pdf, bbox_inches="tight")
    print("Saved:", out_pdf)


if __name__ == "__main__":
    main()
