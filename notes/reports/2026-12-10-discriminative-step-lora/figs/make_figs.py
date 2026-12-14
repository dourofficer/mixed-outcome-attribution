"""Generate publication-grade vector figures for the MIL failure-attribution mini-report."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

OUT_DIR = Path(__file__).resolve().parent

# Palette aligned with cpstyle.tex / SOAP
C_BLUE = "#1A387A"
C_BLUE_LT = "#EBF1FC"
C_TEAL = "#0D736B"
C_TEAL_LT = "#EAF7F5"
C_RED = "#B3291F"
C_RED_LT = "#FCECEB"
C_AMBER = "#B88005"
C_AMBER_LT = "#FFF7DC"
C_GRAY = "#4A5568"
C_GRAY_LT = "#F4F5F7"
C_BORDER = "#CBD5E0"
C_INK = "#1A202C"


def make_downstream_contamination_fig() -> None:
    """Figure 1: Real OlympiadBench example showing downstream contamination & transition readouts."""
    fig = plt.figure(figsize=(10.5, 4.15))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.32, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.38)

    # ---- Left panel: Structured trajectory card (real trace: processbench__olympiadbench__olympiadbench-484) ----
    ax_txt = fig.add_subplot(gs[:, 0])
    ax_txt.set_xlim(0, 10)
    ax_txt.set_ylim(0, 10)
    ax_txt.axis("off")

    # Outer card
    outer = patches.FancyBboxPatch(
        (0.08, 0.12), 9.84, 9.76, boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#FAFAFC", edgecolor=C_BORDER, linewidth=1.0,
    )
    ax_txt.add_patch(outer)

    # Header bar
    hdr = patches.FancyBboxPatch(
        (0.24, 8.62), 9.52, 1.08, boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=C_BLUE_LT, edgecolor=C_BLUE, linewidth=0.9,
    )
    ax_txt.add_patch(hdr)
    ax_txt.text(
        0.42, 9.42, "Task (OlympiadBench #484, failed trajectory, y = 0)",
        fontsize=8.3, fontweight="bold", color=C_BLUE, va="center",
    )
    ax_txt.text(
        0.42, 8.92,
        r"Let $T=3$. In $\triangle ABC$, $AB = AC - 2 = T$ and $\angle A = 60^\circ$. Compute $BC^2$.  (Gold: $AC=5 \Rightarrow BC^2 = 19$)",
        fontsize=7.6, color=C_INK, va="center",
    )

    steps_data = [
        ("Step 1", r"Given $T=3$, $AB = AC - 2 = T$, so $AB = 3$ and $\angle A = 60^\circ$. Find $BC^2$.",
         "valid prefix", C_TEAL_LT, C_TEAL, C_TEAL, 7.12, 1.20),
        ("Step 2", r"$\triangle ABC$ is isosceles with $AB = AC = 3$, making it equilateral ($\angle A = 60^\circ$).",
         r"decisive error $t^\star$ ($AC = 5 \neq 3$)", C_RED_LT, C_RED, C_RED, 5.48, 1.38),
        ("Step 3", r"Since $\triangle ABC$ is equilateral, all sides are equal: $BC = AB = AC = 3$.",
         "contaminated", "#FFF5EB", "#C05621", "#C05621", 3.92, 1.24),
        ("Step 4", r"Calculate $BC^2$: simply square the side length, $BC^2 = (3)^2 = 9$.",
         "contaminated", "#FFF5EB", "#C05621", "#C05621", 2.40, 1.24),
        ("Step 5", r"Therefore, the value of $BC^2$ is [9].  (Final answer: 9, wrong)",
         r"naive $-z_t$ argmax!", "#FDE8E8", C_RED, C_RED, 0.88, 1.24),
    ]

    for title, body, tag, bg, ec, tc, y0, h in steps_data:
        lw = 1.4 if title == "Step 2" else 0.9
        ls = "--" if title in ("Step 3", "Step 4", "Step 5") else "-"
        box = patches.FancyBboxPatch(
            (0.68, y0), 8.98, h, boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=bg, edgecolor=ec, linewidth=lw, linestyle=ls,
        )
        ax_txt.add_patch(box)
        ax_txt.text(0.86, y0 + h - 0.30, title, fontsize=8.0, fontweight="bold", color=tc, va="center")
        # Tag pill on right
        ax_txt.text(
            9.50, y0 + h - 0.30, tag, fontsize=7.1, fontweight="bold", color=tc,
            va="center", ha="right",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=ec, linewidth=0.7),
        )
        ax_txt.text(0.86, y0 + 0.34, body, fontsize=7.45, color=C_INK, va="center")

    # Vertical contamination bracket on the left of Steps 3-5
    ax_txt.plot([0.44, 0.44], [1.05, 5.10], color="#C05621", linewidth=1.6, linestyle="--")
    ax_txt.annotate(
        "", xy=(0.44, 0.98), xytext=(0.44, 5.45),
        arrowprops=dict(arrowstyle="-|>", color="#C05621", lw=1.4, linestyle="--"),
    )
    ax_txt.text(
        0.26, 3.10, "downstream contamination", fontsize=7.2, fontweight="bold",
        color="#C05621", rotation=90, va="center", ha="center",
    )

    ax_txt.text(
        5.0, 0.38,
        "Steps 3–5 are locally valid deductions from Step 2's corrupted state, yielding an obviously wrong answer.",
        fontsize=6.95, style="italic", color=C_GRAY, ha="center", va="center",
    )

    # ---- Right panels: Actual Soft-Min MIL (M3) scores on this exact trace ----
    steps = np.array([1, 2, 3, 4, 5])
    z = np.array([3.07, -3.96, -4.68, -4.84, -6.45])
    p = 1.0 / (1.0 + np.exp(-z))
    neg_z = -z
    p_prev = np.concatenate([[1.0], p[:-1]])
    prob_drop = p_prev - p
    log_p = -np.logaddexp(0.0, -z)
    log_1mp = -np.logaddexp(0.0, z)
    q = np.exp(log_1mp + np.concatenate([[0.0], np.cumsum(log_p[:-1])]))

    # Top-right: Raw negative validity -z_t (suffers from downstream contamination)
    ax_top = fig.add_subplot(gs[0, 1])
    ax_top.axvspan(1.68, 2.32, color=C_RED_LT, alpha=0.85, zorder=0)
    ax_top.plot(steps, neg_z, color=C_GRAY, marker="o", linewidth=1.8, markersize=5.5, label=r"Raw $-z_t$ (naive)")
    ax_top.scatter([5], [neg_z[4]], color=C_RED, s=78, zorder=5, marker="X", label=r"$\arg\max\,(-z_t) = 5$ (wrong)")
    ax_top.axhline(0.0, color=C_BORDER, linestyle=":", linewidth=1.0)
    for x, val in zip(steps, neg_z):
        dy = 0.72 if x != 5 else -1.45
        ax_top.text(x, val + dy, f"{val:+.2f}", fontsize=7.3, ha="center", color=C_INK, fontweight="bold" if x in (2, 5) else "normal")
    ax_top.set_title(r"(a) Naive Per-Step Score ($-z_t$): Late-Step Shortcutting", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)
    ax_top.set_ylabel(r"$-z_t$ (blame)", fontsize=8.0, color=C_INK)
    ax_top.set_xticks(steps)
    ax_top.set_xticklabels([f"S{i}" for i in steps], fontsize=7.8)
    ax_top.set_ylim(-4.6, 8.6)
    ax_top.tick_params(axis="y", labelsize=7.5)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white", edgecolor=C_BORDER)
    ax_top.text(2.0, -3.9, r"$t^\star=2$", fontsize=7.5, fontweight="bold", color=C_RED, ha="center")

    # Bottom-right: Transition-aware readouts (prob_drop & first_error_post)
    ax_bot = fig.add_subplot(gs[1, 1])
    ax_bot.axvspan(1.64, 2.36, color=C_TEAL_LT, alpha=0.85, zorder=0)
    w = 0.32
    ax_bot.bar(steps - w / 2, prob_drop, width=w, color=C_BLUE, alpha=0.90, label=r"$\mathrm{prob\_drop}\ (p_{t-1}-p_t)$")
    ax_bot.bar(steps + w / 2, q, width=w, color=C_TEAL, alpha=0.85, label=r"$\mathrm{first\_error\_post}\ (q_t)$")
    ax_bot.text(2 - 0.24, prob_drop[1] + 0.04, f"{prob_drop[1]:.2f}", fontsize=7.0, ha="center", fontweight="bold", color=C_BLUE)
    ax_bot.text(2 + 0.24, q[1] + 0.04, f"{q[1]:.2f}", fontsize=7.0, ha="center", fontweight="bold", color=C_TEAL)
    ax_bot.text(5.0, 0.09, "0.01 / 0.00", fontsize=6.9, ha="center", color=C_GRAY)
    ax_bot.set_title(r"(b) Transition-Aware Readouts: Snap to Earliest Error $t^\star$", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)
    ax_bot.set_ylabel("Attribution score", fontsize=8.0, color=C_INK)
    ax_bot.set_xlabel("Step index (Soft-Min MIL, M3)", fontsize=8.0, color=C_INK)
    ax_bot.set_xticks(steps)
    ax_bot.set_xticklabels([f"S{i}" for i in steps], fontsize=7.8)
    ax_bot.set_ylim(0.0, 1.15)
    ax_bot.tick_params(axis="y", labelsize=7.5)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", edgecolor=C_BORDER)

    fig.subplots_adjust(left=0.015, right=0.985, top=0.92, bottom=0.11)
    out_path = OUT_DIR / "downstream_contamination.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Wrote", out_path)


def _box(ax, x, y, w, h, title, subtitle="", bg="#FFFFFF", ec=C_BLUE, tc=C_BLUE, lw=1.1, title_fs=8.1, sub_fs=7.2):
    patch = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=bg, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.68, title, fontsize=title_fs, fontweight="bold", color=tc, ha="center", va="center")
        ax.text(x + w / 2, y + h * 0.30, subtitle, fontsize=sub_fs, color=C_INK, ha="center", va="center")
    else:
        ax.text(x + w / 2, y + h / 2, title, fontsize=title_fs, fontweight="bold", color=tc, ha="center", va="center")


def _arrow(ax, x0, y0, x1, y1, color=C_GRAY, lw=1.3, label="", lx=None, ly=None):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=1, shrinkB=1),
    )
    if label:
        ax.text(lx if lx is not None else (x0 + x1) / 2, ly if ly is not None else (y0 + y1) / 2 + 0.16,
                label, fontsize=7.0, color=color, ha="center", va="center", fontweight="bold")


def make_method_pipeline_fig() -> None:
    """Figure 2: Architectural & algorithmic schematic of Soft-Min MIL training and inference."""
    fig, ax = plt.subplots(figsize=(10.5, 4.15))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # ---- Top Band: Training ----
    band_tr = patches.FancyBboxPatch(
        (0.10, 2.55), 12.0, 2.52, boxstyle="round,pad=0.04,rounding_size=0.18",
        facecolor="#F8FAFD", edgecolor="#B8C9E8", linewidth=1.0,
    )
    ax.add_patch(band_tr)
    ax.text(
        0.30, 4.86, "Training: Outcome-Only Soft-Min MIL  (Binary Trajectory Outcomes y ∈ {0, 1}, Zero Step Labels)",
        fontsize=8.5, fontweight="bold", color=C_BLUE, va="center",
    )

    # 1. Mixed-outcome input pair
    _box(
        ax, 0.28, 3.88, 2.08, 0.80,
        r"Passing trace $(\tau^+, y{=}1)$", r"same task $x_i$ (mixed batch)",
        bg=C_TEAL_LT, ec=C_TEAL, tc=C_TEAL, title_fs=7.7, sub_fs=6.8,
    )
    _box(
        ax, 0.28, 2.94, 2.08, 0.80,
        r"Failing trace $(\tau^-, y{=}0)$", r"same task $x_i$ (mixed batch)",
        bg=C_RED_LT, ec=C_RED, tc=C_RED, title_fs=7.7, sub_fs=6.8,
    )

    # 2. Causal Backbone + LoRA
    _box(
        ax, 2.84, 3.06, 2.38, 1.54,
        "Causal LLM + LoRA",
        "Qwen3.5-9B (no lm_head)\n" + r"end-of-step states $h_{1:T}$" + "\n" + r"$h_t = f_\theta(x, s_1, \dots, s_t)$",
        bg=C_BLUE_LT, ec=C_BLUE, tc=C_BLUE, title_fs=8.0, sub_fs=7.0,
    )
    _arrow(ax, 2.40, 4.26, 2.82, 4.04, color=C_TEAL)
    _arrow(ax, 2.40, 3.34, 2.82, 3.56, color=C_RED)

    # 3. StepValueHead
    _box(
        ax, 5.66, 3.12, 1.88, 1.42,
        "StepValueHead",
        r"$\mathrm{LN}(h_t) \to z_t \in \mathbb{R}$" + "\n" + r"init $b_0 = +2.2$" + "\n" + r"$p_t = \sigma(z_t)$",
        bg="white", ec=C_BLUE, tc=C_BLUE, title_fs=7.9, sub_fs=7.0,
    )
    _arrow(ax, 5.26, 3.83, 5.64, 3.83, color=C_BLUE, label=r"$h_{1:T}$", ly=4.07)

    # 4. Length-Invariant Soft-Min MIL Pooler
    _box(
        ax, 7.98, 3.06, 2.28, 1.54,
        "Soft-Min MIL Pooling",
        r"$S_{\min}(z;\kappa) = -\frac{1}{\kappa}\log\left(\frac{1}{T}\sum_t e^{-\kappa z_t}\right)$" + "\n" + r"length-invariant ($\kappa = 1$)",
        bg=C_AMBER_LT, ec=C_AMBER, tc=C_AMBER, title_fs=7.9, sub_fs=6.9,
    )
    _arrow(ax, 7.58, 3.83, 7.96, 3.83, color=C_BLUE, label=r"$z_{1:T}$", ly=4.07)

    # 5. Bag BCE Loss
    _box(
        ax, 10.64, 3.06, 1.30, 1.54,
        r"Bag BCE $\mathcal{L}_{\mathrm{MIL}}$",
        r"$\mathrm{BCE}(\sigma(S_{\min}), y)$" + "\n" + r"$\nabla_{z_t} \propto \alpha_t$",
        bg=C_RED_LT, ec=C_RED, tc=C_RED, title_fs=7.8, sub_fs=6.9,
    )
    _arrow(ax, 10.30, 3.83, 10.62, 3.83, color=C_AMBER)

    # Clean orthogonal dashed gradient feedback path below training boxes
    ax.plot([11.29, 11.29, 4.03], [3.02, 2.81, 2.81], color=C_RED, lw=1.15, linestyle="--")
    ax.annotate(
        "", xy=(4.03, 3.04), xytext=(4.03, 2.80),
        arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.15, linestyle="--"),
    )
    ax.text(
        7.66, 2.67,
        r"End-to-end backprop via soft-min weights $\alpha_t = \mathrm{softmax}(-\kappa z)_t$ (push $y{=}1$ up; push weakest step of $y{=}0$ down)",
        fontsize=6.85, style="italic", color=C_RED, ha="center", va="center",
    )

    # ---- Bottom Band: Inference ----
    band_te = patches.FancyBboxPatch(
        (0.10, 0.14), 12.0, 2.18, boxstyle="round,pad=0.04,rounding_size=0.18",
        facecolor="#F6FAF9", edgecolor="#A7D7D2", linewidth=1.0,
    )
    ax.add_patch(band_te)
    ax.text(
        0.30, 2.11, "Inference: Single-Pass Earliest-Error Failure Attribution  (Single Failed Trace, y = 0)",
        fontsize=8.5, fontweight="bold", color=C_TEAL, va="center",
    )

    # 1. Single failed trajectory
    _box(
        ax, 0.28, 0.42, 2.08, 1.38,
        r"Failed trace $(x, \tau)$",
        r"$\tau = (s_1, \dots, s_T)$" + "\n" + "single forward pass",
        bg="white", ec=C_TEAL, tc=C_TEAL, title_fs=8.0, sub_fs=7.1,
    )

    # 2. Trained backbone + head
    _box(
        ax, 2.84, 0.42, 2.74, 1.38,
        "Trained LoRA + StepValueHead",
        r"produces validity profile $p_t = \sigma(z_t)$" + "\n" + r"e.g. $[0.96,\ \mathbf{0.02},\ 0.01,\ 0.01,\ 0.00]$",
        bg=C_BLUE_LT, ec=C_BLUE, tc=C_BLUE, title_fs=7.9, sub_fs=7.0,
    )
    _arrow(ax, 2.40, 1.11, 2.82, 1.11, color=C_TEAL)

    # 3. Transition-aware readout
    _box(
        ax, 5.96, 0.34, 3.90, 1.54,
        "Transition-Aware Readout (Counters Contamination)",
        r"Primary (prob_drop):  $r_t = p_{t-1} - p_t$   ($p_0 := 1$)" + "\n" +
        r"Survival posterior:   $\log q_t = \log(1-p_t) + \sum_{u<t}\log p_u$" + "\n" +
        r"(suppresses contaminated steps $u > t^\star$ where $p_{u-1}\!\approx\!p_u\!\approx\!0$)",
        bg=C_TEAL_LT, ec=C_TEAL, tc=C_TEAL, title_fs=7.45, sub_fs=6.85,
    )
    _arrow(ax, 5.62, 1.11, 5.94, 1.11, color=C_BLUE, label=r"$p_{1:T}$", ly=1.35)

    # 4. Prediction
    _box(
        ax, 10.32, 0.46, 1.62, 1.30,
        "Earliest Error",
        r"$\hat{t} = \arg\max_t r_t$" + "\n" + "threshold-free",
        bg=C_AMBER_LT, ec=C_AMBER, tc=C_AMBER, title_fs=8.0, sub_fs=7.0,
    )
    _arrow(ax, 9.90, 1.11, 10.30, 1.11, color=C_TEAL, label=r"$r_{1:T}$", ly=1.35)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    out_path = OUT_DIR / "method_pipeline.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Wrote", out_path)


if __name__ == "__main__":
    make_downstream_contamination_fig()
    make_method_pipeline_fig()
