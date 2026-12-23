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
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(3.35, 2.05), dpi=300)

    benches = ["WW-HC", "TE-M1"]
    acc_no = [0.276, 0.222]
    acc_wi = [0.310, 0.278]
    deltas = ["+3.4 pts", "+5.6 pts"]

    x = np.arange(len(benches))
    w = 0.34

    bars_no = ax.bar(
        x - w / 2, acc_no, width=w, color="#9aa3ad", edgecolor="#5c646d",
        linewidth=0.65, label="w/o $\\mathcal{L}_{\\mathrm{prefix}}$ ($\\lambda{=}0$)", zorder=3,
    )
    bars_wi = ax.bar(
        x + w / 2, acc_wi, width=w, color="#1a387a", edgecolor="#102552",
        linewidth=0.65, label="w/ $\\mathcal{L}_{\\mathrm{prefix}}$ ($\\lambda{=}0.25$)", zorder=3,
    )

    for b, v in zip(bars_no, acc_no):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
            ha="center", va="bottom", fontsize=7.2, color="#495057",
        )
    for b, v, d in zip(bars_wi, acc_wi, deltas):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}\n({d})",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1a387a",
            linespacing=1.08,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(benches, fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Top-1 Accuracy")
    ax.set_ylim(0.0, 0.445)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    ax.legend(
        loc="upper right", frameon=True, framealpha=0.94,
        edgecolor="#dee2e6", fontsize=7.0, handlelength=1.2,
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
