"""Evaluate reproduced DeltaBench (arXiv:2502.19361) PRM and Critic baselines.

Inputs:
    --config    resolved config YAML
    --out       output directory containing scores/<method>/shard*.jsonl
    --methods   optional subset of methods to evaluate
    --smoke     smoke mode flag

Outputs:
    results.json   official paper protocol (Table 2, Table 3, Table 8) + untruncated & reflection metrics
    summary.md     side-by-side Paper vs. Reproduced tables
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

from src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.data_loader import (
    load_deltabench_official,
)

# Published numbers from arXiv:2502.19361v3 Table 2, Table 3, and Table 8
PAPER_TABLE2: dict[str, dict[str, float]] = {
    "qwen25_math_prm_7b": {"rec": 30.30, "prec": 34.96, "f1": 29.22, "math": 29.64, "code": 23.76, "pcb": 31.09, "gen": 34.19, "hr1": 49.15, "hr3": 69.14, "hr5": 83.14},
    "qwen25_math_prm_72b": {"rec": 28.16, "prec": 29.37, "f1": 26.38, "math": 24.16, "code": 22.02, "pcb": 31.14, "gen": 35.83, "hr1": 41.13, "hr3": 62.70, "hr5": 75.73},
    "rlhflow_llama31_8b_prm_deepseek": {"rec": 11.70, "prec": 15.59, "f1": 12.02, "math": 12.28, "code": 10.95, "pcb": 16.76, "gen": 12.59, "hr1": 12.63, "hr3": 48.62, "hr5": 69.78},
    "rlhflow_llama31_8b_prm_mistral": {"rec": 9.64, "prec": 11.21, "f1": 9.45, "math": 9.40, "code": 10.72, "pcb": 13.43, "gen": 12.40, "hr1": 8.99, "hr3": 42.97, "hr5": 65.33},
    "skywork_o1_prm_1_5b": {"rec": 3.32, "prec": 3.84, "f1": 3.07, "math": 1.30, "code": 6.66, "pcb": 5.43, "gen": 7.87, "hr1": 31.90, "hr3": 53.82, "hr5": 69.23},
    "skywork_o1_prm_7b": {"rec": 2.49, "prec": 2.22, "f1": 2.17, "math": 0.78, "code": 6.28, "pcb": 6.02, "gen": 3.11, "hr1": 31.58, "hr3": 52.59, "hr5": 69.16},
    "qwen25_7b_instruct": {"rec": 21.99, "prec": 19.61, "f1": 18.63, "math": 11.61, "code": 25.92, "pcb": 29.85, "gen": 15.18},
    "llama31_8b_instruct": {"rec": 25.71, "prec": 28.01, "f1": 24.91, "math": 18.12, "code": 32.17, "pcb": 27.30, "gen": 29.93},
    "qwen25_14b_instruct": {"rec": 26.64, "prec": 27.27, "f1": 24.73, "math": 21.51, "code": 29.05, "pcb": 29.98, "gen": 20.59},
    "qwen25_32b_instruct": {"rec": 30.12, "prec": 28.63, "f1": 26.73, "math": 22.34, "code": 31.37, "pcb": 33.78, "gen": 24.37},
    "deepseek_r1_distill_qwen_14b": {"rec": 12.81, "prec": 14.54, "f1": 12.55, "math": 9.40, "code": 18.36, "pcb": 10.44, "gen": 12.01},
    "deepseek_r1_distill_qwen_32b": {"rec": 17.19, "prec": 18.65, "f1": 16.28, "math": 13.02, "code": 23.55, "pcb": 15.05, "gen": 11.56},
}


def parse_official_critic_output(critic: str) -> dict[str, Any]:
    """Exact port of LivingFutureLab/DeltaBench evaluation.py parse_output (0-indexed section outputs)."""
    text = str(critic or "")
    # Strip <think>...</think> if reasoning model emitted one before Conclusion:
    if "</think>" in text:
        after = text.split("</think>")[-1].strip()
        if "Conclusion:" in after or "Error Section Number:" in after:
            text = after

    if "Conclusion:" not in text and "Error Section Number:" not in text:
        return {"parsing_success": 0, "judge": -1, "pred_0idx": []}

    result = text.split("Error Section Number:")[0].split("Conclusion:")[-1].strip()
    has_errors = "yes" in result.lower()
    if has_errors:
        model_judges = text.split("Error Section Number:")[1:]
        nums_0idx: list[int] = []
        for cur in model_judges:
            head = cur.split("Explanation:")[0].strip()
            m = re.search(r"\d+", head)
            if m:
                val = int(m.group()) - 1
                if val >= 0:
                    nums_0idx.append(val)
        return {"parsing_success": 1, "judge": 1, "pred_0idx": nums_0idx}
    return {"parsing_success": 1, "judge": 0, "pred_0idx": []}


def _set_f1(pred_set: set[int], gold_set: set[int]) -> tuple[float, float, float]:
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate_prm_method(records: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute official paper metrics (Table 2 Z-score, Table 3 HitRate@k, Table 8 5% q) + untruncated metrics."""
    sub = [r for r in records if r["id"] in by_id]
    all_r = np.concatenate([np.asarray(by_id[r["id"]]["section_probs"], dtype=np.float64) for r in sub])
    mu, sd = float(np.mean(all_r)), float(np.std(all_r))
    thr_z = mu - sd
    thr_q5 = float(np.quantile(all_r, 0.05))

    def _run_set(threshold: float | None, target_key: str, filter_max_e: bool, per_trace_z: bool = False) -> dict[str, Any]:
        precs, recs, f1s = [], [], []
        by_dom: dict[str, list[float]] = {}
        for r in sub:
            E = set(r[target_key])
            if not E:
                continue
            sr = np.asarray(by_id[r["id"]]["section_probs"], dtype=np.float64)
            t = float(np.mean(sr) - np.std(sr)) if per_trace_z else float(threshold)
            preds = [i for i, v in enumerate(sr) if v < t]
            if filter_max_e:
                mx = max(E)
                preds = [i for i in preds if i <= mx]
            p, rc, f1 = _set_f1(set(preds), E)
            precs.append(p); recs.append(rc); f1s.append(f1)
            by_dom.setdefault(r["domain"], []).append(f1)
        return {
            "n": len(f1s),
            "threshold": None if per_trace_z else float(threshold),
            "rec": 100.0 * float(np.mean(recs)),
            "prec": 100.0 * float(np.mean(precs)),
            "f1": 100.0 * float(np.mean(f1s)),
            "math": 100.0 * float(np.mean(by_dom.get("math", [0.0]))),
            "code": 100.0 * float(np.mean(by_dom.get("code", [0.0]))),
            "pcb": 100.0 * float(np.mean(by_dom.get("Physics&Chemistry&Biology", [0.0]))),
            "gen": 100.0 * float(np.mean(by_dom.get("general", [0.0]))),
        }

    # HitRate@k (Eq. 1): official (truncated <= max(E)) and untruncated (full)
    hr_trunc = {1: [], 3: [], 5: []}
    hr_full = {1: [], 3: [], 5: []}
    aucs_err, sec1_err, biases_err = [], [], []
    refl_sec1 = {0: [], 1: [], 2: []}

    for r in sub:
        sr = np.asarray(by_id[r["id"]]["section_probs"], dtype=np.float64)
        E_u = set(r["target_union"])
        if E_u:
            mx = max(E_u)
            for k in (1, 3, 5):
                o_t = np.argsort(sr[: mx + 1])
                hr_trunc[k].append(len(set(int(x) for x in o_t[:k]) & E_u) / min(k, len(E_u)))
                o_f = np.argsort(sr)
                hr_full[k].append(len(set(int(x) for x in o_f[:k]) & E_u) / min(k, len(E_u)))
        E_e = set(r["error_sections"])
        if E_e:
            k_star = min(E_e)
            top1 = int(np.argmin(sr))
            sec1_err.append(int(top1 == k_star))
            if len(sr) > 1:
                biases_err.append(top1 / (len(sr) - 1) - k_star / (len(sr) - 1))
            y = [1 if i in E_e else 0 for i in range(len(sr))]
            if 0 < sum(y) < len(sr):
                aucs_err.append(float(roc_auc_score(y, -sr)))
            nr = min(2, len(r["reflection_sections"]))
            refl_sec1[nr].append(int(top1 == k_star))

    return {
        "kind": "prm_section",
        "n_scored": len(sub),
        "reward_mean": mu,
        "reward_std": sd,
        "official_table2": _run_set(thr_z, "target_union", filter_max_e=True),
        "official_table8_q5": _run_set(thr_q5, "target_union", filter_max_e=True),
        "official_table3_hr": {f"hr{k}": 100.0 * float(np.mean(hr_trunc[k])) for k in (1, 3, 5)},
        "untruncated_union_global_z": _run_set(thr_z, "target_union", filter_max_e=False),
        "untruncated_err_per_trace_z": _run_set(None, "error_sections", filter_max_e=False, per_trace_z=True),
        "untruncated_hr": {f"hr{k}": 100.0 * float(np.mean(hr_full[k])) for k in (1, 3, 5)},
        "untruncated_err_ranking": {
            "sec_at_1": 100.0 * float(np.mean(sec1_err)) if sec1_err else 0.0,
            "sec_auroc": 100.0 * float(np.mean(aucs_err)) if aucs_err else 0.0,
            "pos_bias": float(np.mean(biases_err)) if biases_err else 0.0,
            "sec1_nrefl0": 100.0 * float(np.mean(refl_sec1[0])) if refl_sec1[0] else 0.0,
            "sec1_nrefl1": 100.0 * float(np.mean(refl_sec1[1])) if refl_sec1[1] else 0.0,
            "sec1_nrefl2p": 100.0 * float(np.mean(refl_sec1[2])) if refl_sec1[2] else 0.0,
        },
    }


def evaluate_critic_method(records: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact official DeltaBench evaluation.py metrics + untruncated metrics for LLM critics."""
    sub = [r for r in records if r["id"] in by_id]

    def _run_critic(target_key: str, filter_max_e: bool) -> dict[str, Any]:
        precs, recs, f1s, parse_ok, judge_yes = [], [], [], [], []
        by_dom: dict[str, list[float]] = {}
        first_err_acc, any_err_acc = [], []
        for r in sub:
            E = set(r[target_key])
            if not E:
                continue
            parsed = parse_official_critic_output(by_id[r["id"]].get("raw_output", ""))
            parse_ok.append(parsed["parsing_success"])
            judge_yes.append(1 if parsed["judge"] == 1 else 0)
            preds = [x for x in parsed["pred_0idx"] if 0 <= x < r["num_sections"]]
            if filter_max_e:
                mx = max(E)
                preds = [x for x in preds if x <= mx]
            p_set = set(preds)
            p, rc, f1 = _set_f1(p_set, E)
            precs.append(p); recs.append(rc); f1s.append(f1)
            by_dom.setdefault(r["domain"], []).append(f1)
            first_err_acc.append(int(min(E) in p_set))
            any_err_acc.append(int(len(p_set & E) > 0))
        return {
            "n": len(f1s),
            "parse_rate": 100.0 * float(np.mean(parse_ok)) if parse_ok else 0.0,
            "judge_yes_rate": 100.0 * float(np.mean(judge_yes)) if judge_yes else 0.0,
            "rec": 100.0 * float(np.mean(recs)),
            "prec": 100.0 * float(np.mean(precs)),
            "f1": 100.0 * float(np.mean(f1s)),
            "math": 100.0 * float(np.mean(by_dom.get("math", [0.0]))),
            "code": 100.0 * float(np.mean(by_dom.get("code", [0.0]))),
            "pcb": 100.0 * float(np.mean(by_dom.get("Physics&Chemistry&Biology", [0.0]))),
            "gen": 100.0 * float(np.mean(by_dom.get("general", [0.0]))),
            "first_err_acc": 100.0 * float(np.mean(first_err_acc)),
            "any_err_acc": 100.0 * float(np.mean(any_err_acc)),
        }

    return {
        "kind": "llm_critic",
        "n_scored": len(sub),
        "official_table2": _run_critic("target_union", filter_max_e=True),
        "untruncated_union": _run_critic("target_union", filter_max_e=False),
        "untruncated_err": _run_critic("error_sections", filter_max_e=False),
    }


def _load_shards(method_dir: Path) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for p in sorted(method_dir.glob("shard*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    by_id[str(row["id"])] = row
    return by_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    csv_path = cfg["params"].get("official_csv", "data/deltabench/Deltabench_v1.csv")
    records = load_deltabench_official(csv_path)

    out_dir = Path(args.out)
    scores_root = out_dir / "scores"
    methods = list(args.methods) if args.methods else (sorted(p.name for p in scores_root.iterdir() if p.is_dir()) if scores_root.exists() else [])

    results: dict[str, Any] = {"smoke": bool(args.smoke), "methods": {}}
    prm_lines = [
        "## PRM Baselines — Exact Official Protocol (`arXiv:2502.19361` Table 2 & Table 3)",
        "",
        "| Model | n | Repro F1 (Paper F1) | Repro Rec / Prec | Math / Code / PCB / Gen F1 | Repro HR@1/3/5 (Paper HR@1/3/5) | Untrunc F1 | Untrunc Sec@1 / Bias |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    critic_lines = [
        "## Open-Weight LLM Critic Baselines — Exact Official Protocol (`arXiv:2502.19361` Table 2)",
        "",
        "| Model | n | Parse% | Repro F1 (Paper F1) | Repro Rec / Prec | Math / Code / PCB / Gen F1 | Untrunc Union F1 | Untrunc Err F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m in methods:
        mdir = scores_root / m
        if not mdir.exists():
            continue
        by_id = _load_shards(mdir)
        if not by_id:
            continue
        sample_kind = next(iter(by_id.values())).get("kind")
        ref = PAPER_TABLE2.get(m, {})
        if sample_kind == "prm_section":
            ev = evaluate_prm_method(records, by_id)
            results["methods"][m] = ev
            t2 = ev["official_table2"]
            t3 = ev["official_table3_hr"]
            ut = ev["untruncated_union_global_z"]
            rk = ev["untruncated_err_ranking"]
            pf1 = f"{ref['f1']:.2f}" if "f1" in ref else "—"
            phr = f"{ref['hr1']:.2f}/{ref['hr3']:.2f}/{ref['hr5']:.2f}" if "hr1" in ref else "—"
            prm_lines.append(
                f"| `{m}` | {ev['n_scored']} | **{t2['f1']:.2f}** ({pf1}) | {t2['rec']:.2f} / {t2['prec']:.2f} | "
                f"{t2['math']:.2f} / {t2['code']:.2f} / {t2['pcb']:.2f} / {t2['gen']:.2f} | "
                f"{t3['hr1']:.2f}/{t3['hr3']:.2f}/{t3['hr5']:.2f} ({phr}) | {ut['f1']:.2f} | {rk['sec_at_1']:.1f}% / {rk['pos_bias']:+.2f} |"
            )
        elif sample_kind == "llm_critic":
            ev = evaluate_critic_method(records, by_id)
            results["methods"][m] = ev
            t2 = ev["official_table2"]
            ut = ev["untruncated_union"]
            ue = ev["untruncated_err"]
            pf1 = f"{ref['f1']:.2f}" if "f1" in ref else "—"
            critic_lines.append(
                f"| `{m}` | {ev['n_scored']} | {t2['parse_rate']:.1f}% | **{t2['f1']:.2f}** ({pf1}) | "
                f"{t2['rec']:.2f} / {t2['prec']:.2f} | {t2['math']:.2f} / {t2['code']:.2f} / {t2['pcb']:.2f} / {t2['gen']:.2f} | "
                f"{ut['f1']:.2f} | {ue['f1']:.2f} |"
            )

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    md = ["# DeltaBench (`arXiv:2502.19361`) Baseline Reproduction Summary", "", *prm_lines, "", *critic_lines, ""]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out_dir / 'results.json'} and {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
