"""StepFinder training, checkpoint selection, and canonical OOD evaluation runner.

Inputs
    --config    resolved YAML config
    --out       output directory (assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/stepfinder[/smoke])
    --smoke     optional smoke mode (subset of items, 3 epochs, 1 seed)

Outputs
    results.json    complete 3-seed mean +/- std Top-1, Top-3, Top-5, Within-1, MRR, AUROC
                    across WW-HC (n=58) and TE-M1 (GAIA n=74, AB n=16, Pooled n=90)
                    under both L0_raw and L4_keep_te, plus leakage audit & dataset stats
    summary.md      concise human-readable table of results
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader

from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.datasets import (
    DEFAULT_EVAL_DIR,
    DEFAULT_RECAST_DIR,
    DEFAULT_TRACERTRAJ_DIR,
    DEFAULT_WWPRO_PATH,
    EVAL_SPLITS,
    EvalLeakageFilter,
    load_raw_eval_splits,
    load_training_dataset,
    normalize_question,
    prepare_eval_records,
)
from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.encode import (
    AGENT_DIM,
    CONTENT_DIM,
    DEFAULT_EMBED_MODEL,
    MAX_LENGTH,
    Qwen3StepFinderEncoder,
    extract_or_load_features,
)
from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.model import (
    SequenceDataset,
    StepFinder,
    compute_loss,
    sequence_collate_fn,
)
from src.utils.magentic_align import _binary_auroc_1d


@dataclass(frozen=True)
class StepFinderHParams:
    name: str
    lr: float = 1e-3
    weight_decay: float = 1e-5
    alpha: float = 0.1
    beta: float = 0.9
    gamma: float = 0.4
    lambda_temporal: float = 0.9
    scales: tuple[int, ...] = (1, 2)
    dropout: float = 0.5
    content_dim: int = CONTENT_DIM
    agent_dim: int = AGENT_DIM
    hidden_dim: int = 64
    num_heads: int = 2
    head_dim: int = 32
    batch_size: int = 16
    epochs: int = 50
    patience: int = 10
    grad_clip: float = 1.0


PRESETS: dict[str, StepFinderHParams] = {
    # Exact ReCast Appendix F.3 & original StepFinder CLI defaults
    "recast_f3": StepFinderHParams(
        name="recast_f3",
        lr=1e-3,
        weight_decay=1e-5,
        alpha=0.1,
        beta=0.9,
        gamma=0.4,
        lambda_temporal=0.9,
        scales=(1, 2),
        dropout=0.5,
        batch_size=16,
        epochs=50,
        patience=10,
    ),
    # StepFinder KDD'26 Table 1 Hand-Crafted preset
    "stepfinder_hc": StepFinderHParams(
        name="stepfinder_hc",
        lr=1e-5,
        weight_decay=1e-5,
        alpha=0.3,
        beta=0.1,
        gamma=0.75,
        lambda_temporal=0.02,
        scales=(1, 2),
        dropout=0.5,
        batch_size=16,
        epochs=50,
        patience=10,
    ),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def holdout_by_question(
    samples: list[dict[str, Any]],
    *,
    val_frac: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Task-grouped validation split so no question straddles train/val."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        key = normalize_question(s.get("question") or "") or str(s["id"])
        groups.setdefault(key, []).append(s)
    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, round(val_frac * len(keys))) if len(keys) > 1 else 0
    val_keys = set(keys[:n_val])
    train = [x for k in keys if k not in val_keys for x in groups[k]]
    val = [x for k in keys if k in val_keys for x in groups[k]]
    return train, val


@torch.inference_mode()
def score_single_trajectory(
    model: StepFinder,
    sample: dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    """Score one trajectory alone (batch_size=1) so Eq. 9 position bias uses exact length T."""
    L = int(sample["num_steps"])
    if L == 0:
        return np.zeros(0, dtype=np.float32)
    batch = sequence_collate_fn([sample])
    logits, _ = model(
        batch["content_seq"].to(device),
        batch["agent_seq"].to(device),
        batch["mask"].to(device),
    )
    return logits[0, :L].detach().float().cpu().numpy()


def evaluate_samples(
    model: StepFinder,
    samples: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate StepFinder on samples, mapping candidate rankings back to original raw step indices."""
    model.eval()
    n = t1 = t3 = t5 = w1 = 0
    mrrs: list[float] = []
    aucs: list[float] = []
    per_trace: list[dict[str, Any]] = []

    for s in samples:
        gts = set(int(x) for x in (s.get("gold_orig_indices") or []))
        if not gts:
            continue
        n += 1
        scores = score_single_trajectory(model, s, device)
        orig_idxs = [int(x) for x in s["orig_step_indices"]]
        if len(scores) == 0 or len(orig_idxs) == 0:
            mrrs.append(0.0)
            per_trace.append({"id": s["id"], "top5_orig": [], "gold_orig": sorted(gts), "hit1": 0, "hit3": 0, "hit5": 0})
            continue
        rank_pos = np.argsort(-scores, kind="stable")
        order = [orig_idxs[int(k)] for k in rank_pos]
        h1 = int(order[0] in gts)
        h3 = int(any(p in gts for p in order[:3]))
        h5 = int(any(p in gts for p in order[:5]))
        hw1 = int(any(abs(order[0] - g) <= 1 for g in gts))
        t1 += h1
        t3 += h3
        t5 += h5
        w1 += hw1

        rr = 0.0
        for rank0, step_orig in enumerate(order):
            if step_orig in gts:
                rr = 1.0 / float(rank0 + 1)
                break
        mrrs.append(rr)

        y = np.array([1 if oi in gts else 0 for oi in orig_idxs], dtype=np.int64)
        auc = _binary_auroc_1d(y, scores.astype(np.float64))
        if auc is not None:
            aucs.append(auc)

        per_trace.append(
            {
                "id": s["id"],
                "top5_orig": order[:5],
                "gold_orig": sorted(gts),
                "hit1": h1,
                "hit3": h3,
                "hit5": h5,
                "rr": rr,
            }
        )

    metrics = {
        "n": int(n),
        "top1": t1 / max(1, n),
        "top3": t3 / max(1, n),
        "top5": t5 / max(1, n),
        "w1": w1 / max(1, n),
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "step_auroc": float(np.mean(aucs)) if aucs else 0.5,
    }
    return metrics, per_trace


def fit_stepfinder(
    train_samples: list[dict[str, Any]],
    hp: StepFinderHParams,
    *,
    seed: int,
    device: torch.device,
    val_frac: float = 0.10,
) -> tuple[StepFinder, dict[str, Any]]:
    """Train one StepFinder seed with task-grouped validation checkpoint selection."""
    set_seed(seed)
    trainable = [s for s in train_samples if s.get("trainable") and s.get("num_steps", 0) >= 2]
    tr_set, va_set = holdout_by_question(trainable, val_frac=val_frac, seed=seed)

    model = StepFinder(
        content_dim=hp.content_dim,
        agent_dim=hp.agent_dim,
        hidden_dim=hp.hidden_dim,
        num_heads=hp.num_heads,
        head_dim=hp.head_dim,
        alpha=hp.alpha,
        beta=hp.beta,
        gamma=hp.gamma,
        scales=list(hp.scales),
        dropout=hp.dropout,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
    tr_loader = DataLoader(
        SequenceDataset(tr_set),
        batch_size=hp.batch_size,
        shuffle=True,
        collate_fn=sequence_collate_fn,
        num_workers=0,
    )

    best_val_top1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stagnant = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, hp.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            mask = batch["mask"].to(device)
            content = batch["content_seq"].to(device)
            agent = batch["agent_seq"].to(device)
            targets = batch["mistake_labels"].to(device)
            logits, temporal_loss = model(content, agent, mask)
            loss = compute_loss(
                logits, targets, mask, temporal_loss, lambda_temporal=hp.lambda_temporal
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp.grad_clip)
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        if va_set:
            val_metrics, _ = evaluate_samples(model, va_set, device)
            val_top1 = float(val_metrics["top1"])
            history.append({"epoch": epoch, "loss": avg_loss, "val_top1": val_top1, "val_top3": float(val_metrics["top3"])})
            if val_top1 > best_val_top1:
                best_val_top1 = val_top1
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stagnant = 0
            else:
                stagnant += 1
            if stagnant >= hp.patience:
                break
        else:
            history.append({"epoch": epoch, "loss": avg_loss})
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    info = {
        "seed": seed,
        "n_train": len(tr_set),
        "n_val": len(va_set),
        "best_epoch": best_epoch,
        "best_val_top1": float(best_val_top1),
        "epochs_run": len(history),
        "final_loss": float(history[-1]["loss"]) if history else 0.0,
    }
    return model, info


def aggregate_seed_metrics(per_seed: list[dict[str, float]]) -> dict[str, Any]:
    keys = ("top1", "top3", "top5", "w1", "mrr", "step_auroc")
    agg: dict[str, Any] = {"n": int(per_seed[0]["n"]) if per_seed else 0, "n_seeds": len(per_seed)}
    for k in keys:
        vals = np.array([float(d[k]) for d in per_seed], dtype=np.float64)
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std_pop": float(np.std(vals, ddof=0)),
            "std_sample": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": [float(v) for v in vals],
        }
    return agg


def _fmt_pm(d: dict[str, Any]) -> str:
    return f"{d['mean'] * 100:.2f} ± {d['std_pop'] * 100:.2f}"


def write_summary_md(results: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# StepFinder (Zhu et al., KDD 2026) Baseline Reproduction Summary",
        "",
        f"- Backbone: `{results['embed_model']}` (last-token pooling, `content_dim=128`, `agent_dim=32`, `max_length=8192`)",
        f"- Seeds: `{results['seeds']}` (std reported as population std `ddof=0` matching ReCast Table 1; sample std `ddof=1` also saved in `results.json`)",
        "- Zero evaluation leakage verified against all 58 `WW-HC` and 90 `TE-M1` (`74` GAIA + `16` AB) tasks (exact + `task_id` + 35-char prefix + substring + token Jaccard `>= 0.5`).",
        "",
        "## Results (Top-1 / Top-3 / Top-5 Accuracy, %)",
        "",
        "| Run (Dataset × Preset) | Level | WW-HC (n=58) T1 / T3 / T5 | TE-M1 Pooled (n=90) T1 / T3 / T5 | TE-GAIA (n=74) T1 | TE-AB (n=16) T1 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run_key, run_val in results["runs"].items():
        for lv in results["eval_levels"]:
            ev = run_val["eval"][lv]["aggregate"]
            ww = ev["who_and_when_hc"]
            te = ev["traceelephant_m1_pooled"]
            tg = ev["traceelephant_m1_gaia"]
            ta = ev["traceelephant_m1_ab"]
            lines.append(
                f"| `{run_key}` | `{lv}` | "
                f"{_fmt_pm(ww['top1'])} / {_fmt_pm(ww['top3'])} / {_fmt_pm(ww['top5'])} | "
                f"{_fmt_pm(te['top1'])} / {_fmt_pm(te['top3'])} / {_fmt_pm(te['top5'])} | "
                f"{_fmt_pm(tg['top1'])} | {_fmt_pm(ta['top1'])} |"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    params = cfg.get("params", cfg)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "feature_cache"
    ckpt_dir = out_dir / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    embed_model = Path(params.get("embed_model", str(DEFAULT_EMBED_MODEL)))
    eval_dir = Path(params.get("eval_dir", str(DEFAULT_EVAL_DIR)))
    wwpro_path = Path(params.get("wwpro_path", str(DEFAULT_WWPRO_PATH)))
    recast_dir = Path(params.get("recast_dir", str(DEFAULT_RECAST_DIR)))
    tracertraj_dir = Path(params.get("tracertraj_dir", str(DEFAULT_TRACERTRAJ_DIR)))

    seeds = [int(s) for s in params.get("seeds", [6, 20, 42])]
    eval_levels = list(params.get("eval_levels", ["L0_raw", "L4_keep_te"]))
    run_specs = list(params.get("runs", []))
    val_frac = float(params.get("val_frac", 0.10))
    l0_agent_normalize = str(params.get("l0_agent_normalize", "standardize"))

    if args.smoke:
        seeds = [seeds[0]]
        run_specs = [run_specs[0]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[stepfinder] device={device}, smoke={args.smoke}, seeds={seeds}, runs={run_specs}", flush=True)

    raw_eval = load_raw_eval_splits(eval_dir)
    leak_filter = EvalLeakageFilter(raw_eval)

    # Prepare eval records per level
    eval_records: dict[str, dict[str, list[Any]]] = {}
    for lv in eval_levels:
        eval_records[lv] = {}
        for sp in EVAL_SPLITS:
            rows = raw_eval[sp][:6] if args.smoke else raw_eval[sp]
            recs, _, _ = prepare_eval_records(
                sp, rows, level_name=lv, l0_agent_normalize=l0_agent_normalize
            )
            eval_records[lv][sp] = recs

    # Prepare unique training datasets referenced by run_specs
    needed_datasets = list(dict.fromkeys(str(rs["train_dataset"]) for rs in run_specs))
    train_records_map: dict[str, list[Any]] = {}
    train_stats_map: dict[str, dict[str, Any]] = {}
    for ds_name in needed_datasets:
        recs, stats = load_training_dataset(
            ds_name,
            leak_filter,
            wwpro_path=wwpro_path,
            recast_dir=recast_dir,
            tracertraj_dir=tracertraj_dir,
        )
        # Double-verify zero leakage on loaded training records
        leaked = sum(1 for r in recs if leak_filter.overlaps(r.question, r.id))
        if leaked > 0:
            raise RuntimeError(f"Leakage check failed for {ds_name}: {leaked} overlapping records!")
        if args.smoke:
            recs = recs[:24]
        train_records_map[ds_name] = recs
        train_stats_map[ds_name] = {**stats, "verified_eval_overlap": 0, "n_used": len(recs)}
        print(f"[stepfinder:data] {ds_name}: kept={len(recs)}, stats={stats}", flush=True)

    # Lazy-load Qwen3-Embedding-0.6B only if any cache is missing
    encoder: Qwen3StepFinderEncoder | None = None

    def get_encoder() -> Qwen3StepFinderEncoder:
        nonlocal encoder
        if encoder is None:
            print(f"[stepfinder:embed] loading {embed_model} on {device}...", flush=True)
            encoder = Qwen3StepFinderEncoder(
                model_path=embed_model,
                device=str(device),
                max_length=MAX_LENGTH,
                max_batch_size=int(params.get("embed_batch_size", 32)),
                max_batch_tokens=int(params.get("embed_max_tokens", 24576)),
            )
        return encoder

    def ensure_cached(records, cache_file: Path, desc: str):
        try:
            return extract_or_load_features(
                records, encoder=None, model_path=embed_model, cache_path=cache_file, desc=desc
            )
        except RuntimeError:
            return extract_or_load_features(
                records, encoder=get_encoder(), model_path=embed_model, cache_path=cache_file, desc=desc
            )

    eval_features: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for lv in eval_levels:
        eval_features[lv] = {}
        for sp in EVAL_SPLITS:
            cf = cache_dir / f"eval_{lv}_{sp}.pt"
            eval_features[lv][sp] = ensure_cached(eval_records[lv][sp], cf, desc=f"eval:{lv}:{sp}")

    train_features_map: dict[str, list[dict[str, Any]]] = {}
    for ds_name in needed_datasets:
        cf = cache_dir / f"train_{ds_name}.pt"
        train_features_map[ds_name] = ensure_cached(train_records_map[ds_name], cf, desc=f"train:{ds_name}")

    # Free embedding model VRAM before training BiLSTM
    if encoder is not None:
        del encoder
        encoder = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out_dir / ".embed.done").write_text(f"{time.time() - t0:.1f}s\n", encoding="utf-8")

    # Train & evaluate all runs across seeds
    results: dict[str, Any] = {
        "embed_model": str(embed_model),
        "seeds": seeds,
        "eval_levels": eval_levels,
        "l0_agent_normalize": l0_agent_normalize,
        "smoke": bool(args.smoke),
        "eval_counts": {sp: len(eval_features[eval_levels[0]][sp]) for sp in EVAL_SPLITS},
        "train_datasets": train_stats_map,
        "runs": {},
    }

    for rs in run_specs:
        ds_name = str(rs["train_dataset"])
        preset_name = str(rs["preset"])
        run_key = f"{ds_name}__{preset_name}"
        base_hp = PRESETS[preset_name]
        hp = StepFinderHParams(
            **{
                **asdict(base_hp),
                "epochs": 3 if args.smoke else base_hp.epochs,
                "patience": 2 if args.smoke else base_hp.patience,
            }
        )

        print(f"\n=== [stepfinder] RUN {run_key} (n_train_pool={len(train_features_map[ds_name])}) ===", flush=True)
        seed_train_infos: list[dict[str, Any]] = []
        per_level_seed_metrics: dict[str, dict[str, list[dict[str, float]]]] = {
            lv: {
                "who_and_when_hc": [],
                "traceelephant_m1_gaia": [],
                "traceelephant_m1_ab": [],
                "traceelephant_m1_pooled": [],
            }
            for lv in eval_levels
        }
        per_level_seed_preds: dict[str, dict[str, Any]] = {lv: {} for lv in eval_levels}

        for seed in seeds:
            model, info = fit_stepfinder(
                train_features_map[ds_name],
                hp,
                seed=seed,
                device=device,
                val_frac=val_frac,
            )
            seed_train_infos.append(info)
            ckpt_path = ckpt_dir / f"{run_key}_seed{seed}.pt"
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "hparams": asdict(hp),
                    "train_info": info,
                    "train_dataset": ds_name,
                },
                ckpt_path,
            )

            for lv in eval_levels:
                m_ww, p_ww = evaluate_samples(model, eval_features[lv]["who_and_when_hc"], device)
                m_tg, p_tg = evaluate_samples(model, eval_features[lv]["traceelephant_m1_gaia"], device)
                m_ta, p_ta = evaluate_samples(model, eval_features[lv]["traceelephant_m1_ab"], device)
                m_tp, _ = evaluate_samples(
                    model,
                    eval_features[lv]["traceelephant_m1_gaia"] + eval_features[lv]["traceelephant_m1_ab"],
                    device,
                )
                per_level_seed_metrics[lv]["who_and_when_hc"].append(m_ww)
                per_level_seed_metrics[lv]["traceelephant_m1_gaia"].append(m_tg)
                per_level_seed_metrics[lv]["traceelephant_m1_ab"].append(m_ta)
                per_level_seed_metrics[lv]["traceelephant_m1_pooled"].append(m_tp)
                per_level_seed_preds[lv][f"seed{seed}"] = {
                    "who_and_when_hc": p_ww,
                    "traceelephant_m1_gaia": p_tg,
                    "traceelephant_m1_ab": p_ta,
                }
                print(
                    f"  [{run_key} | seed={seed} | {lv}] "
                    f"WW-HC T1/T3/T5={m_ww['top1']:.3f}/{m_ww['top3']:.3f}/{m_ww['top5']:.3f} | "
                    f"TE-M1 T1/T3/T5={m_tp['top1']:.3f}/{m_tp['top3']:.3f}/{m_tp['top5']:.3f} "
                    f"(GAIA={m_tg['top1']:.3f}, AB={m_ta['top1']:.3f}) "
                    f"[ep={info['best_epoch']}/{info['epochs_run']} valT1={info['best_val_top1']:.3f}]",
                    flush=True,
                )

        run_eval_out: dict[str, Any] = {}
        for lv in eval_levels:
            run_eval_out[lv] = {
                "per_seed": per_level_seed_metrics[lv],
                "aggregate": {
                    sp_key: aggregate_seed_metrics(m_list)
                    for sp_key, m_list in per_level_seed_metrics[lv].items()
                },
            }

        # Save per-run trace predictions separately so results.json stays crisp and readable
        preds_path = out_dir / f"preds_{run_key}.json"
        preds_path.write_text(json.dumps(per_level_seed_preds, indent=2), encoding="utf-8")

        results["runs"][run_key] = {
            "train_dataset": ds_name,
            "preset": preset_name,
            "hparams": asdict(hp),
            "train_infos": seed_train_infos,
            "preds_file": str(preds_path),
            "eval": run_eval_out,
        }

    results["elapsed_sec"] = round(time.time() - t0, 2)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_summary_md(results, out_dir / "summary.md")
    (out_dir / ".train_eval.done").write_text(f"{results['elapsed_sec']}s\n", encoding="utf-8")
    print(f"\n[stepfinder] DONE in {results['elapsed_sec']}s -> {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
