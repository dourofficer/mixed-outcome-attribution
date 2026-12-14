"""Do diagnostics from validation outcomes rank trained representation-based scorers as validation step labels do?

Inputs
    --config   config.resolved.yaml; params.sources names validation summaries containing val_terminal_nll and
               label_free diagnostics, params.targets the Step@1 subset each dataset is judged by
Outputs
    <out>/label_free_selection.json   candidates, Spearman correlations against target/all_step1/early_auroc/all_auroc,
                                      and per-dataset and one-setting picks for every rule and pool

Pools evaluated:
    posterior           all survival settings (including c001_terminal_survival) under the first-error posterior readout
    hazard              all survival settings under the marginal hazard readout
    all_methods         every setting under its native primary readout (posterior for survival, reldrop for value probe)

Reads summaries only; trains nothing and reads no test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.experiments.c002_single_survival_scorer.label_free_selection.select import RULES, correlations, evaluate_rules
from src.utils.run_config import load


def _make_cand(ds: str, pool: str, source: str, setting: str, readout: str, subset: str, s: dict) -> dict:
    return {
        "dataset": ds,
        "pool": pool,
        "source": source,
        "setting": setting,
        "readout": readout,
        "target": s[f"{readout}/{subset}/step1"]["mean"],
        "target_std": s[f"{readout}/{subset}/step1"]["std"],
        "all_step1": s[f"{readout}/all/step1"]["mean"],
        "early_auroc": s[f"{readout}/early/auroc_1st"]["mean"],
        "all_auroc": s[f"{readout}/all/auroc_1st"]["mean"],
        "val_terminal_nll": s["val_terminal_nll"]["mean"],
        "terminal_auroc": s["label_free/terminal_auroc"]["mean"],
        "mean_prefix_auroc": s["label_free/mean_prefix_auroc"]["mean"],
        "uniform_first": s["label_free/uniform_first"]["mean"],
        "first": s[f"label_free/{readout}_first"]["mean"],
        "last": s[f"label_free/{readout}_last"]["mean"],
    }


def load_candidates(sources: dict[str, str], targets: dict[str, str]) -> list[dict]:
    cands: list[dict] = []
    for source, path in sources.items():
        for ds, settings in json.loads(Path(path).read_text()).items():
            subset = targets.get(ds, next(iter(targets.values())))
            for setting, s in settings.items():
                if "label_free/terminal_auroc" not in s or "val_terminal_nll" not in s:
                    continue
                if "posterior/all/step1" in s:
                    cands.append(_make_cand(ds, "posterior", source, setting, "posterior", subset, s))
                    cands.append(_make_cand(ds, "all_methods", source, setting, "posterior", subset, s))
                if "hazard/all/step1" in s:
                    cands.append(_make_cand(ds, "hazard", source, setting, "hazard", subset, s))
                if "reldrop/all/step1" in s:
                    cands.append(_make_cand(ds, "all_methods", source, setting, "reldrop", subset, s))
    return cands


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config.resolved.yaml of this run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    params = load(args.config)["params"]
    sources = params["smoke_sources"] if args.smoke else params["sources"]
    auroc_margin = float(params.get("auroc_margin", 0.02))
    cands = load_candidates(sources, params["targets"])
    result = {
        "targets": params["targets"],
        "auroc_margin": auroc_margin,
        "correlations": correlations(cands, auroc_margin=auroc_margin),
        "rules": evaluate_rules(cands, auroc_margin=auroc_margin),
        "candidates": cands,
    }
    (args.out / "label_free_selection.json").write_text(json.dumps(result, indent=1) + "\n")

    for ds, by_pool in result["correlations"].items():
        for pool_name, by_metric in by_pool.items():
            for metric, corr in by_metric.items():
                print(f"spearman {ds:14s} {pool_name:11s} {metric:11s} " + "  ".join(f"{r} {corr[r]:+.2f}" for r in RULES))
    for pool_name, by_rule in result["rules"].items():
        for rule, picks in by_rule.items():
            for kind in ("per_dataset", "one_setting"):
                row = "  ".join(
                    f"{ds}: {p['setting']}({p['readout']}) {p['target']:.3f} (best {p['best_target']:.3f}, rk {p['rank_by_target']}/{p['n_candidates']})"
                    for ds, p in picks[kind].items()
                )
                print(f"{pool_name:11s} {rule:22s} {kind:11s} {row}")
    print(f"candidates: {len(cands)} -> {args.out / 'label_free_selection.json'}", flush=True)


if __name__ == "__main__":
    main()
