"""Generate compact 3-panel illustrative figure comparing Mean, Soft-Min, and Bottom-k Mean MIL on TE-M1."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def logit_drop_pred(z: np.ndarray) -> int:
    d = np.empty_like(z)
    d[0] = -z[0]
    if len(z) > 1:
        d[1:] = z[:-1] - z[1:]
    return int(np.argmax(d)) + 1  # 1-indexed


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    cand_path = (
        root
        / "assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/figure_candidates.json"
    )
    data = json.loads(cand_path.read_text(encoding="utf-8"))
    tid = "traceelephant_m1_gaia_gaia_task_145_gpt_4o_lsmpmqqjeuel"
    rec = next(c for c in data["top10_overall"] if c["id"] == tid)

    T = int(rec["n_valid_steps"])  # 21
    gt_pos = int(rec["gt_valid_pos"]) + 1  # 14 (1-indexed)
    steps = np.arange(1, T + 1)

    panels = [
        ("Mean Pooling MIL", np.array(rec["mean_mil"]["valid_logits"], dtype=float), "#6C757D"),
        ("Soft-Min MIL", np.array(rec["softmin_mil"]["valid_logits"], dtype=float), "#B83227"),
        ("Bottom-$k$ Mean MIL (Ours)", np.array(rec["botk_mean_mil"]["valid_logits"], dtype=float), "#1A387A"),
    ]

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

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.02), sharey=True, dpi=300)

    for idx_p, (ax, (title, z, color)) in enumerate(zip(axes, panels)):
        pred = logit_drop_pred(z)

        ax.axhline(0.0, color="#BDC3C7", linewidth=0.65, linestyle=":", zorder=1)
        ax.axvline(gt_pos, color="#1F802E", linewidth=1.15, linestyle="--", zorder=2)
        ax.axvspan(gt_pos - 0.45, gt_pos + 0.45, color="#EAF7EC", alpha=0.85, zorder=0)

        ax.plot(steps, z, color=color, linewidth=1.45, marker="o", markersize=2.7, zorder=3)
        ax.scatter(
            [pred], [z[pred - 1]],
            s=80, marker="*",
            color="#1F802E" if pred == gt_pos else "#D97706",
            edgecolor="black", linewidth=0.55, zorder=5,
        )

        # Ground-truth label placed cleanly in top margin
        ax.text(
            gt_pos - 0.6, 8.6, f"$t^*={gt_pos}$",
            color="#1F802E", fontsize=7.4, ha="right", va="top",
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
                fontsize=7.0, color="#B83227",
                arrowprops=dict(arrowstyle="->", color="#B83227", lw=0.85),
            )
            ax.annotate(
                "Min at $t=21$\n(terminal)",
                xy=(21, z[20]),
                xytext=(14.5, -10.6),
                fontsize=6.6, color="#B83227",
                arrowprops=dict(arrowstyle="->", color="#B83227", lw=0.8),
            )
        else:
            ax.annotate(
                f"Pred. $\\hat{{t}}={pred}=t^*$\n(exact match)",
                xy=(pred, z[pred - 1]),
                xytext=(1.5, -9.5),
                fontsize=7.0, color="#1A387A",
                arrowprops=dict(arrowstyle="->", color="#1A387A", lw=0.85),
            )

        ax.set_title(title, pad=4)
        ax.set_xlabel("Step $t$")
        ax.set_xticks([1, 5, 10, 14, 18, 21])
        ax.set_xlim(0.4, T + 0.7)
        ax.set_ylim(-11.5, 9.2)
        ax.grid(axis="y", linestyle=":", color="#BDC3C7", alpha=0.45)

    axes[0].set_ylabel("Step-validity logit $z_t$")

    out_dir = Path(__file__).resolve().parent / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "mil_pooling_comparison.pdf"
    fig.tight_layout(pad=0.35, w_pad=0.65)
    fig.savefig(out_pdf, bbox_inches="tight")
    print("Saved:", out_pdf)


if __name__ == "__main__":
    main()
