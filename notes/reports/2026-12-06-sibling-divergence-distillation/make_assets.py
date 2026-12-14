"""Generate tables (generated/*.tex) and figures (figures/*.pdf) for the sibling-contrastive distillation report.

Reads strictly from assets/experiments/ JSON files (no hardcoded results except verified val/p0 diagnostic cache).
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
GEN = HERE / "generated"
FIG = HERE / "figures"
GEN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

C002 = ROOT / "assets/experiments/c002_single_survival_scorer"
C003 = ROOT / "assets/experiments/c003_sibling_divergence_distillation"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
    }
)


def _j(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _pm(m: dict, bold: bool = False) -> str:
    s = f"{m['mean']:.3f}$\\pm${m['std']:.3f}"
    return f"\\textbf{{{s}}}" if bold else s


def _f(x: float, bold: bool = False, signed: bool = False) -> str:
    s = f"{x:+.2f}" if signed else f"{x:.3f}"
    return f"\\textbf{{{s}}}" if bold else s


def compute_val_mixed_vs_p0_teacher() -> dict[str, dict[str, dict[str, float]]]:
    """Compute single_direct val Step@1 and offset on mixed vs always-fail (p_hat=0) tasks."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, emb_p, val_all_p in [
        ("prm800k", ROOT / "assets/experiments/c001_outcome_only_pilot/step_embeddings/prm800k_L27.npz",
                    C003 / "fixed_budget_distill/pseudolabels/prm800k/val_all_single_direct.jsonl"),
        ("actprm",  C003 / "actprm_prep/actprm_L27.npz",
                    C003 / "fixed_budget_distill/pseudolabels/actprm/val_all_single_direct.jsonl"),
    ]:
        z = np.load(emb_p, allow_pickle=False)
        rows = {json.loads(l)["id"]: json.loads(l) for l in val_all_p.open(encoding="utf-8") if l.strip()}
        val_idx = np.where(z["split"] == "val")[0]
        has_pos: dict[str, bool] = collections.defaultdict(bool)
        for i in val_idx:
            if z["outcome_y"][i] == 1:
                has_pos[str(z["task_id"][i])] = True
        out[name] = {}
        for grp in ("mixed", "p0"):
            hits, offs = [], []
            for i in val_idx:
                sid = str(z["ids"][i])
                if z["outcome_y"][i] != 0 or z["first_error_step"][i] < 0 or sid not in rows:
                    continue
                is_mix = has_pos[str(z["task_id"][i])]
                if (grp == "mixed" and not is_mix) or (grp == "p0" and is_mix):
                    continue
                lp = np.asarray(rows[sid]["logprobs"], dtype=np.float64)
                pred = int(np.argmax(lp))
                fe = int(z["first_error_step"][i])
                hits.append(float(pred == fe))
                offs.append(float(pred - fe))
            out[name][grp] = {"n": len(hits), "step1": float(np.mean(hits)), "offset": float(np.mean(offs))}
    return out


def make_table_stage1_direct(emb_div: dict, cmp_val: dict, act_cmp: dict) -> None:
    lines = []

    def add_block(ds_label: str, n: int, rows: list[tuple[str, dict, bool]]):
        for idx, (mlabel, m, is_best) in enumerate(rows):
            dcol = f"{ds_label} ({n})" if idx == 0 else ""
            a, e = m["all"], m["early"]
            lines.append(
                f"{dcol} & {mlabel} & {_f(a['step1'], is_best)} & {_f(e['step1'], is_best)} & "
                f"{_f(a['step1_pm1'])} & {_f(a['auroc_1st'], is_best)} & {_f(a['offset'], signed=True)} \\\\"
            )

    # PRM800K
    ed_p = emb_div["prm800k"]["methods"]
    cp = cmp_val["prm800k"]
    add_block(
        "PRM800K",
        cp["n_direct"],
        [
            ("Embedding divergence (best same-task)", ed_p["delta_closest__changepoint"]["overall"], False),
            ("Single-trace direct ($K=1$)", cp["single_direct"], False),
            ("Sibling direct, 1 sibling ($K>1$)", cp["sibling1_direct"], True),
            ("Sibling direct, 3-sibling ensemble", cp["sibling_ens_logprob_direct"], False),
        ],
    )
    lines.append("\\midrule")

    # ActPRM
    av = act_cmp["val"]
    add_block(
        "ActPRM",
        act_cmp["counts"]["val_mixed_labeled"],
        [
            ("Embedding divergence (changepoint)", act_cmp["emb_sibling_div_val"]["state_changepoint"], False),
            ("Single-trace direct ($K=1$)", av["single_direct"], False),
            ("Sibling direct, 1 sibling ($K>1$)", av["sibling1_direct"], True),
        ],
    )
    lines.append("\\midrule")

    # VersaPRM
    ed_v = emb_div["versaprm"]["methods"]
    cv = cmp_val["versaprm"]
    add_block(
        "VersaPRM",
        cv["n_direct"],
        [
            ("Embedding divergence (best same-task)", ed_v["state_closest__neg_sim"]["overall"], False),
            ("Single-trace direct ($K=1$)", cv["single_direct"], False),
            ("Sibling direct, 1 sibling ($K>1$)", cv["sibling1_direct"], True),
            ("Sibling direct, 3-sibling ensemble", cv["sibling_ens_prob_direct"], False),
        ],
    )
    lines.append("\\bottomrule")
    (GEN / "table_stage1_direct.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_table_stage1_reasoning(sfix: dict) -> None:
    lines = []
    for ds_idx, (ds_key, ds_label) in enumerate([("prm800k", "PRM800K"), ("actprm", "ActPRM")]):
        if ds_idx > 0:
            lines.append("\\midrule")
        r = sfix[ds_key]["reasoning"]
        rows = [
            ("Single-trace reasoning ($K=1$, 2{,}048 tok)", r["ref_single_reasoning"], ds_key == "prm800k"),
            ("Sibling reasoning, numbered before fail (v1)", r["ref_sibling1_reasoning_v1"], False),
            ("Fix 1: unnumbered prose after fail", r["fix1_unnumbered_after"], False),
            ("Fix 2: sibling last step after fail", r["fix2_sibling_laststep"], False),
            ("Fix 3 (Stage 1 only): independent, 1{,}280 tok", r["fix3_stage1_1280"], False),
            ("Fix 3 (Two-stage): 1{,}280 + 768 tok check", r["fix3_two_stage_check"], ds_key == "actprm"),
        ]
        for i, (label, m, best) in enumerate(rows):
            dcol = f"{ds_label} (120)" if i == 0 else ""
            a, e = m["all"], m["early"]
            tok = m.get("total_thinking_tokens_mean", m["thinking_tokens_mean"])
            closed = 100.0 * m["thinking_closed_rate"]
            lines.append(
                f"{dcol} & {label} & {_f(a['step1'], best)} & {_f(e['step1'], best)} & "
                f"{_f(a['auroc_1st'], best)} & {_f(a['offset'], signed=True)} & {closed:.0f}\\% / {tok:.0f} \\\\"
            )
    lines.append("\\bottomrule")
    (GEN / "table_stage1_reasoning.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_table_stage2_main(
    dist_test: dict, act_dist: dict, act_cmp: dict, c002_lock: dict, c002_judge: dict
) -> None:
    lines = []

    def row_dist(ds_col: str, label: str, r: dict, bold_all: bool = False, bold_early: bool = False) -> str:
        a, e = r["all"], r["early"]
        m_mix = r["mixed_tasks"]["step1"]["mean"]
        m_p0 = r["hard_p0_tasks"]["step1"]["mean"]
        return (
            f"{ds_col} & {label} & {_pm(a['step1'], bold_all)} & {_pm(e['step1'], bold_early)} & "
            f"{_f(a['auroc_1st']['mean'], bold_all)} & {_f(a['offset']['mean'], signed=True)} & "
            f"{m_mix:.3f} & {m_p0:.3f} \\\\"
        )

    # --- PRM800K ---
    pr = dist_test["datasets"]["prm800k"]["runs"]
    d3_p = c002_lock["models"]["prm800k_L27"]["factv2_g0.2_bal"]
    jg_p = c002_judge["prm800k"]["direct"]
    lines.append(
        f"PRM800K & Outcome-only survival (label-free pick) & {_pm(d3_p['posterior/all/step1'])} & "
        f"{_pm(d3_p['posterior/early/step1'])} & {_f(d3_p['posterior/all/auroc_1st']['mean'])} & "
        f"{_f(d3_p['posterior/all/offset']['mean'], signed=True)} & -- & -- \\\\"
    )
    lines.append(
        f"(2{{,}}013; & Zero-shot direct LLM judge & {_f(jg_p['all']['step1'])} & {_f(jg_p['early']['step1'])} & "
        f"{_f(jg_p['all']['auroc_1st'])} & {_f(jg_p['all']['offset'], signed=True)} & -- & -- \\\\"
    )
    lines.append(row_dist("human)", "$K=1$ distilled, StepBiTransformer (soft)", pr["k1_single__StepBiTransformer__T1_soft"]))
    lines.append(row_dist("", "$K=1$ distilled, StepBiTransformer (soft+cw)", pr["k1_single__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_dist("", "Sibling distilled, StepMLP (soft)", pr["sibling1__StepMLP__T1_soft"]))
    lines.append(row_dist("", "Sibling distilled, StepBiTransformer (soft+cw)", pr["sibling1__StepBiTransformer__T1_soft_cw"], True, True))
    lines.append(row_dist("", "\\emph{Oracle (step labels, mixed train)}", pr["oracle_mixed__StepBiTransformer"]))
    lines.append(row_dist("", "\\emph{Oracle (step labels, all train)}", pr["oracle_all__StepBiTransformer"]))
    lines.append("\\midrule")

    # --- ActPRM ---
    ar = act_dist["runs"]
    jg_a = act_cmp["test_direct_judge_ref"]
    lines.append(row_dist("ActPRM", "Outcome-only value probe (label-free pick)", ar["d003_c001_value_reldrop"]))
    lines.append(row_dist("(1{,}716;", "Outcome-only survival baseline", ar["d003_factv2_g0.2_bal"]))
    lines.append(
        f"auto) & Zero-shot direct LLM judge & {_f(jg_a['all']['step1'])} & {_f(jg_a['early']['step1'])} & "
        f"{_f(jg_a['all']['auroc_1st'])} & {_f(jg_a['all']['offset'], signed=True)} & -- & -- \\\\"
    )
    lines.append(row_dist("", "$K=1$ distilled, StepBiTransformer (soft)", ar["k1_single__StepBiTransformer__T1_soft"]))
    lines.append(row_dist("", "$K=1$ distilled, StepBiTransformer (soft+cw)", ar["k1_single__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_dist("", "Sibling distilled, StepMLP (soft)", ar["sibling1__StepMLP__T1_soft"]))
    lines.append(row_dist("", "Sibling distilled, StepBiTransformer (soft+cw)", ar["sibling1__StepBiTransformer__T1_soft_cw"], True, True))
    lines.append(row_dist("", "\\emph{Oracle (step labels, mixed train)}", ar["oracle_mixed__StepBiTransformer"]))
    lines.append(row_dist("", "\\emph{Oracle (step labels, all train)}", ar["oracle_all__StepBiTransformer"]))
    lines.append("\\midrule")

    # --- VersaPRM ---
    vr = dist_test["datasets"]["versaprm"]["runs"]
    d3_v = c002_lock["models"]["versaprm_L27"]["c001_value_reldrop"]
    jg_v = c002_judge["versaprm"]["direct"]
    lines.append(
        f"VersaPRM & Outcome-only value probe (label-free pick) & {_pm(d3_v['reldrop/all/step1'], True)} & "
        f"{_pm(d3_v['reldrop/early/step1'])} & {_f(d3_v['reldrop/all/auroc_1st']['mean'], True)} & "
        f"{_f(d3_v['reldrop/all/offset']['mean'], signed=True)} & -- & -- \\\\"
    )
    lines.append(
        f"(942; & Zero-shot direct LLM judge & {_f(jg_v['all']['step1'])} & {_f(jg_v['early']['step1'], True)} & "
        f"{_f(jg_v['all']['auroc_1st'])} & {_f(jg_v['all']['offset'], signed=True)} & -- & -- \\\\"
    )
    lines.append(row_dist("auto)", "$K=1$ distilled, StepBiTransformer (soft)", vr["k1_single__StepBiTransformer__T1_soft"]))
    lines.append(row_dist("", "Sibling distilled, StepBiTransformer (soft)", vr["sibling1__StepBiTransformer__T1_soft"]))
    lines.append(row_dist("", "Sibling distilled, StepBiTransformer (soft+cw)", vr["sibling1__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_dist("", "\\emph{Oracle (step labels, mixed train)}", vr["oracle_mixed__StepBiTransformer"]))
    lines.append(row_dist("", "\\emph{Oracle (step labels, all train)}", vr["oracle_all__StepBiTransformer"]))

    lines.append("\\bottomrule")
    (GEN / "table_stage2_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_table_fixed_budget(fb: dict) -> None:
    lines = []

    def row_fb(ds_col: str, label: str, r: dict, bold: bool = False) -> str:
        a, e = r["all"], r["early"]
        m_mix = r["mixed_tasks"]["step1"]["mean"]
        m_p0 = r["hard_p0_tasks"]["step1"]["mean"]
        return (
            f"{ds_col} & {label} & {r['n_train']:,} & {_pm(a['step1'], bold)} & {_pm(e['step1'], bold)} & "
            f"{_f(a['auroc_1st']['mean'], bold)} & {_f(a['offset']['mean'], signed=True)} & {m_mix:.3f} & {m_p0:.3f} \\\\"
        )

    pr = fb["prm800k"]["runs"]
    lines.append(row_fb("PRM800K", "$K=1$ on mixed fails only", pr["k1_single_mixed__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("(8{,}301", "$K=1$ on all fails ($\\hat{p}\\ge 0$)", pr["k1_single_all__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("rollouts)", "Hybrid: sibling (mixed) + $K=1$ ($\\hat{p}=0$), $w=1$", pr["hybrid_all_w1__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("", "Hybrid: sibling (mixed) + $K=1$ ($\\hat{p}=0$), $w=2$", pr["hybrid_all_w2__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("", "Sibling on mixed fails only", pr["sibling1_mixed__StepBiTransformer__T1_soft_cw"], True))
    lines.append("\\cmidrule(lr){2-9}")
    lines.append(row_fb("PRM800K", "$K=1$: 1{,}500 tasks $\\times$ 1 rollout (locked)", pr["budget1500_k1_1500x1__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("(1{,}500", "$K=1$: 1{,}500 tasks $\\times$ 1 rollout (best arch)", pr["budget1500_k1_1500x1__StepBiTransformer__T1_soft"]))
    lines.append(row_fb("rollouts)", "Hybrid: 263 tasks $\\times$ all rollouts ($w=1$)", pr["budget1500_hybrid_w1__StepBiTransformer__T1_soft_cw"], True))
    lines.append("\\midrule")

    ar = fb["actprm"]["runs"]
    lines.append(row_fb("ActPRM", "$K=1$ on mixed fails only (12k$\\times$2)", ar["k1_single_mixed__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("(24{,}000", "$K=1$ on all fails (12k$\\times$2)", ar["k1_single_12kx2_all__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("rollouts)", "$K=1$: 24k tasks $\\times$ 1 rollout (locked)", ar["k1_single_24kx1__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("", "$K=1$: 24k tasks $\\times$ 1 rollout (best: StepMLP)", ar["k1_single_24kx1__StepMLP__T1_soft"]))
    lines.append(row_fb("", "Hybrid 12k$\\times$2 ($w=1$)", ar["hybrid_12kx2_w1__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("", "Hybrid 12k$\\times$2 ($w=4$)", ar["hybrid_12kx2_w4__StepBiTransformer__T1_soft_cw"]))
    lines.append(row_fb("", "Sibling on mixed fails only (12k$\\times$2)", ar["sibling1_mixed__StepBiTransformer__T1_soft_cw"], True))

    lines.append("\\bottomrule")
    (GEN / "table_fixed_budget.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_fig1_stage1(cmp_val: dict, act_cmp: dict, sfix: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=300)

    # Panel (a): Reasoning anchoring & recovery on PRM800K and ActPRM (n=120)
    ax = axes[0]
    labels = ["Single\nreasoning\n(K=1)", "Sibling v1\n(before,\nnumbered)", "Fix 1\n(prose\nafter)", "Fix 2\n(last step\nafter)", "Fix 3\n(two-stage\n2048 tok)"]
    keys = ["ref_single_reasoning", "ref_sibling1_reasoning_v1", "fix1_unnumbered_after", "fix2_sibling_laststep", "fix3_two_stage_check"]
    x = np.arange(len(labels))
    w = 0.35
    p_vals = [sfix["prm800k"]["reasoning"][k]["all"]["step1"] for k in keys]
    a_vals = [sfix["actprm"]["reasoning"][k]["all"]["step1"] for k in keys]
    b1 = ax.bar(x - w / 2, p_vals, w, label="PRM800K (n=120)", color="#1f4e79")
    b2 = ax.bar(x + w / 2, a_vals, w, label="ActPRM (n=120)", color="#2e8b57")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(0.45, 0.80)
    ax.set_ylabel("Validation Step@1")
    ax.set_title("(a) Reasoning mode: anchoring drop & recovery")
    ax.legend(frameon=False, loc="lower right")

    # Panel (b): Direct vs Reasoning prompt-ordering inversion (delta vs K=1 single)
    ax = axes[1]
    conds = ["Direct:\nsibling BEFORE", "Direct:\nsibling AFTER", "Reasoning:\nsibling BEFORE", "Reasoning:\ntwo-stage AFTER"]
    x2 = np.arange(len(conds))
    dp = [
        sfix["prm800k"]["direct"]["ref_sibling1_direct_v1"]["all"]["step1"] - sfix["prm800k"]["direct"]["ref_single_direct"]["all"]["step1"],
        sfix["prm800k"]["direct"]["fix1_unnumbered_after"]["all"]["step1"] - sfix["prm800k"]["direct"]["ref_single_direct"]["all"]["step1"],
        sfix["prm800k"]["reasoning"]["ref_sibling1_reasoning_v1"]["all"]["step1"] - sfix["prm800k"]["reasoning"]["ref_single_reasoning"]["all"]["step1"],
        sfix["prm800k"]["reasoning"]["fix3_two_stage_check"]["all"]["step1"] - sfix["prm800k"]["reasoning"]["ref_single_reasoning"]["all"]["step1"],
    ]
    da = [
        sfix["actprm"]["direct"]["ref_sibling1_direct_v1"]["all"]["step1"] - sfix["actprm"]["direct"]["ref_single_direct"]["all"]["step1"],
        sfix["actprm"]["direct"]["fix1_unnumbered_after"]["all"]["step1"] - sfix["actprm"]["direct"]["ref_single_direct"]["all"]["step1"],
        sfix["actprm"]["reasoning"]["ref_sibling1_reasoning_v1"]["all"]["step1"] - sfix["actprm"]["reasoning"]["ref_single_reasoning"]["all"]["step1"],
        sfix["actprm"]["reasoning"]["fix3_two_stage_check"]["all"]["step1"] - sfix["actprm"]["reasoning"]["ref_single_reasoning"]["all"]["step1"],
    ]
    b1 = ax.bar(x2 - w / 2, [100 * v for v in dp], w, label="PRM800K", color="#1f4e79")
    b2 = ax.bar(x2 + w / 2, [100 * v for v in da], w, label="ActPRM", color="#2e8b57")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.4 if h >= 0 else -0.5
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}", ha="center", va=va, fontsize=6.6)
    ax.set_xticks(x2)
    ax.set_xticklabels(conds, fontsize=7.0)
    ax.set_ylim(-16.0, 9.5)
    ax.set_ylabel(r"$\Delta$ Step@1 vs. $K{=}1$ (pts)")
    ax.set_title("(b) Causal-attention ordering inversion")
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG / "fig1_stage1_audit.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_stage2(dist_test: dict, act_dist: dict, act_cmp: dict, c002_lock: dict, c002_judge: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), dpi=300, sharey=False)

    panels = [
        (
            "PRM800K (all, n=2,013)",
            [
                ("Outcome\nonly", c002_lock["models"]["prm800k_L27"]["factv2_g0.2_bal"]["posterior/all/step1"]["mean"], c002_lock["models"]["prm800k_L27"]["factv2_g0.2_bal"]["posterior/all/step1"]["std"], "#8c8c8c"),
                ("Zero-shot\ndirect", c002_judge["prm800k"]["direct"]["all"]["step1"], 0.0, "#b07aa1"),
                ("K=1\ndistill", dist_test["datasets"]["prm800k"]["runs"]["k1_single__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"], dist_test["datasets"]["prm800k"]["runs"]["k1_single__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"], "#4e79a7"),
                ("Sibling\ndistill", dist_test["datasets"]["prm800k"]["runs"]["sibling1__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"], dist_test["datasets"]["prm800k"]["runs"]["sibling1__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"], "#e15759"),
                ("Oracle\nmixed", dist_test["datasets"]["prm800k"]["runs"]["oracle_mixed__StepBiTransformer"]["all"]["step1"]["mean"], dist_test["datasets"]["prm800k"]["runs"]["oracle_mixed__StepBiTransformer"]["all"]["step1"]["std"], "#59a14f"),
            ],
            dist_test["datasets"]["prm800k"]["runs"]["oracle_all__StepBiTransformer"]["all"]["step1"]["mean"],
        ),
        (
            "ActPRM (all, n=1,716)",
            [
                ("Outcome\nonly", act_dist["runs"]["d003_c001_value_reldrop"]["all"]["step1"]["mean"], act_dist["runs"]["d003_c001_value_reldrop"]["all"]["step1"]["std"], "#8c8c8c"),
                ("Zero-shot\ndirect", act_cmp["test_direct_judge_ref"]["all"]["step1"], 0.0, "#b07aa1"),
                ("K=1\ndistill", act_dist["runs"]["k1_single__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"], act_dist["runs"]["k1_single__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"], "#4e79a7"),
                ("Sibling\ndistill", act_dist["runs"]["sibling1__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"], act_dist["runs"]["sibling1__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"], "#e15759"),
                ("Oracle\nmixed", act_dist["runs"]["oracle_mixed__StepBiTransformer"]["all"]["step1"]["mean"], act_dist["runs"]["oracle_mixed__StepBiTransformer"]["all"]["step1"]["std"], "#59a14f"),
            ],
            act_dist["runs"]["oracle_all__StepBiTransformer"]["all"]["step1"]["mean"],
        ),
        (
            "VersaPRM (early, n=670)",
            [
                ("Outcome\nonly", c002_lock["models"]["versaprm_L27"]["c001_value_reldrop"]["reldrop/early/step1"]["mean"], c002_lock["models"]["versaprm_L27"]["c001_value_reldrop"]["reldrop/early/step1"]["std"], "#8c8c8c"),
                ("Zero-shot\ndirect", c002_judge["versaprm"]["direct"]["early"]["step1"], 0.0, "#b07aa1"),
                ("K=1\ndistill", dist_test["datasets"]["versaprm"]["runs"]["k1_single__StepBiTransformer__T1_soft"]["early"]["step1"]["mean"], dist_test["datasets"]["versaprm"]["runs"]["k1_single__StepBiTransformer__T1_soft"]["early"]["step1"]["std"], "#4e79a7"),
                ("Sibling\ndistill", dist_test["datasets"]["versaprm"]["runs"]["sibling1__StepBiTransformer__T1_soft"]["early"]["step1"]["mean"], dist_test["datasets"]["versaprm"]["runs"]["sibling1__StepBiTransformer__T1_soft"]["early"]["step1"]["std"], "#e15759"),
                ("Oracle\nmixed", dist_test["datasets"]["versaprm"]["runs"]["oracle_mixed__StepBiTransformer"]["early"]["step1"]["mean"], dist_test["datasets"]["versaprm"]["runs"]["oracle_mixed__StepBiTransformer"]["early"]["step1"]["std"], "#59a14f"),
            ],
            dist_test["datasets"]["versaprm"]["runs"]["oracle_all__StepBiTransformer"]["early"]["step1"]["mean"],
        ),
    ]

    for ax, (title, items, oracle_all) in zip(axes, panels):
        xs = np.arange(len(items))
        vals = [it[1] for it in items]
        errs = [it[2] for it in items]
        cols = [it[3] for it in items]
        bars = ax.bar(xs, vals, yerr=errs, capsize=2.5, color=cols, width=0.62, edgecolor="#222222", linewidth=0.4)
        ax.axhline(oracle_all, color="#2e7d32", linestyle=":", linewidth=1.0, label=f"Oracle all ({oracle_all:.3f})")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([it[0] for it in items], fontsize=6.8)
        ax.set_ylim(0.0, 0.56)
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper left", fontsize=6.6)
    axes[0].set_ylabel("Locked 10-seed test Step@1")

    fig.tight_layout()
    fig.savefig(FIG / "fig2_stage2_distill.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_fixed_budget(fb: dict, cmp_val: dict, act_cmp: dict, val_diag: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=300)

    # Panel (a): Fixed rollout-budget comparison (PRM800K full, ActPRM 24k)
    ax = axes[0]
    groups = ["PRM800K\n(8,301 rollouts)", "ActPRM\n(24,000 rollouts)"]
    x = np.arange(len(groups))
    w = 0.24
    k1_all = [
        fb["prm800k"]["runs"]["k1_single_all__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"],
        fb["actprm"]["runs"]["k1_single_24kx1__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"],
    ]
    k1_err = [
        fb["prm800k"]["runs"]["k1_single_all__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"],
        fb["actprm"]["runs"]["k1_single_24kx1__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"],
    ]
    hyb = [
        fb["prm800k"]["runs"]["hybrid_all_w2__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"],
        fb["actprm"]["runs"]["hybrid_12kx2_w4__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"],
    ]
    hyb_err = [
        fb["prm800k"]["runs"]["hybrid_all_w2__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"],
        fb["actprm"]["runs"]["hybrid_12kx2_w4__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"],
    ]
    sib = [
        fb["prm800k"]["runs"]["sibling1_mixed__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"],
        fb["actprm"]["runs"]["sibling1_mixed__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["mean"],
    ]
    sib_err = [
        fb["prm800k"]["runs"]["sibling1_mixed__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"],
        fb["actprm"]["runs"]["sibling1_mixed__StepBiTransformer__T1_soft_cw"]["all"]["step1"]["std"],
    ]

    b1 = ax.bar(x - w, k1_all, w, yerr=k1_err, capsize=2.5, label=r"$K{=}1$ all / $24\mathrm{k}\times 1$", color="#4e79a7")
    b2 = ax.bar(x, hyb, w, yerr=hyb_err, capsize=2.5, label=r"Hybrid (mix + $\hat{p}{=}0$)", color="#f28e2b")
    b3 = ax.bar(x + w, sib, w, yerr=sib_err, capsize=2.5, label="Sibling mixed only", color="#e15759")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0.28, 0.48)
    ax.set_ylabel("Locked 10-seed test Step@1")
    ax.set_title("(a) Equal rollout budget ($N \\cdot K$)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Panel (b): Double benefit mechanism on validation teacher Step@1
    ax = axes[1]
    ds_labels = ["PRM800K val", "ActPRM val"]
    x2 = np.arange(len(ds_labels))
    p0_single = [val_diag["prm800k"]["p0"]["step1"], val_diag["actprm"]["p0"]["step1"]]
    mix_single = [val_diag["prm800k"]["mixed"]["step1"], val_diag["actprm"]["mixed"]["step1"]]
    mix_sib = [cmp_val["prm800k"]["sibling1_direct"]["all"]["step1"], act_cmp["val"]["sibling1_direct"]["all"]["step1"]]

    b1 = ax.bar(x2 - w, p0_single, w, label=r"Single direct ($\hat{p}{=}0$)", color="#8c8c8c")
    b2 = ax.bar(x2, mix_single, w, label="Single direct (mixed)", color="#4e79a7")
    b3 = ax.bar(x2 + w, mix_sib, w, label="Sibling direct (mixed)", color="#e15759")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(ds_labels)
    ax.set_ylim(0.24, 0.50)
    ax.set_ylabel("Validation teacher Step@1")
    ax.set_title("(b) Why $K>1$ wins twice (filter + contrast)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG / "fig3_fixed_budget.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    emb_div = _j(C003 / "emb_sibling_div/emb_sibling_div_val.json")
    cmp_val = _j(C003 / "comparator_audit/comparator_audit_val.json")
    dist_test = _j(C003 / "distill_student/distill_test.json")
    act_cmp = _j(C003 / "actprm_comparator/actprm_comparator.json")
    act_dist = _j(C003 / "actprm_distill/actprm_distill.json")
    sfix = _j(C003 / "sibling_reasoning_fix/sibling_reasoning_fix.json")
    fb = _j(C003 / "fixed_budget_distill/fixed_budget_distill.json")
    c002_lock = _j(C002 / "locked_test/locked_test.json")
    c002_judge = _j(C002 / "judge_baseline/judge_baseline.json")

    val_diag = compute_val_mixed_vs_p0_teacher()

    make_table_stage1_direct(emb_div, cmp_val, act_cmp)
    make_table_stage1_reasoning(sfix)
    make_table_stage2_main(dist_test, act_dist, act_cmp, c002_lock, c002_judge)
    make_table_fixed_budget(fb)

    make_fig1_stage1(cmp_val, act_cmp, sfix)
    make_fig2_stage2(dist_test, act_dist, act_cmp, c002_lock, c002_judge)
    make_fig3_fixed_budget(fb, cmp_val, act_cmp, val_diag)
    print("Generated all tables and figures cleanly in", HERE)


if __name__ == "__main__":
    main()
