"""Gate 2b: single-trace student distillation from sibling vs K=1 pseudo-labels on frozen Layer-27 embeddings.

Inputs
    --config   config.resolved.yaml: datasets, cached Layer-27 embeddings, paths to Gate 2a train pseudo-labels
               and Gate 1b val pseudo-labels (used strictly for label-free early stopping & selection)
Outputs
    <out>/distill_val.json     validation sweep over architectures, temperatures, confidence weighting, and teacher modes
    <out>/distill_test.json    locked ten-seed test evaluation on ALL failed test traces (plus early, mixed, and p_hat=0)
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.outcome_core import EmbeddingDataset, StepTransformer, eval_scores_all_and_early, set_seed
from src.utils.step_mlp_scorers import StepLocalHazard
from src.utils.run_config import load


def _agg_stratified(runs: list[dict[str, dict[str, float]]]) -> dict:
    """Aggregate per-seed metrics across all present subsets (all, early, mixed_tasks, hard_p0_tasks)."""
    out: dict = {}
    for subset in runs[0]:
        out[subset] = {"n": int(runs[0][subset]["n"])}
        for k in ("step1", "step1_pm1", "mrr", "auroc_1st", "auroc_all", "offset"):
            vals = [float(r[subset][k]) for r in runs if k in r[subset]]
            if vals:
                out[subset][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def _log_softmax_np(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) / max(temp, 1e-6)
    m = float(np.max(z))
    return z - (m + float(np.log(np.sum(np.exp(z - m)))))


def _teacher_probs(raw_lp: np.ndarray, temp: float, hard: bool) -> tuple[np.ndarray, float]:
    """Convert raw teacher step logprobs to target distribution q and normalized confidence weight in [0, 1]."""
    T = len(raw_lp)
    log_q = _log_softmax_np(raw_lp, temp=temp)
    q = np.exp(log_q)
    # Normalized inverse entropy confidence: 1 - H(q) / log(T)
    if T <= 1:
        conf = 1.0
    else:
        ent = -float(np.sum(q * np.log(np.maximum(q, 1e-12))))
        conf = max(0.05, 1.0 - ent / float(np.log(T)))
    if hard:
        oh = np.zeros(T, dtype=np.float64)
        oh[int(np.argmax(raw_lp))] = 1.0
        return oh, conf
    return q, conf


def load_teacher_map(path: Path, teacher_kind: str) -> dict[str, np.ndarray]:
    """Load id -> step logprob array from a single_*.jsonl or sibling_*.jsonl file."""
    out: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if teacher_kind == "single":
                out[r["id"]] = np.asarray(r["logprobs"], dtype=np.float64)
            elif teacher_kind == "sibling1":
                if "sibling_logprobs" in r:
                    out[r["id"]] = np.asarray(r["sibling_logprobs"][0], dtype=np.float64)
                else:
                    out[r["id"]] = np.asarray(r["logprobs"], dtype=np.float64)
            elif teacher_kind == "sibling_ens_logprob":
                arrs = [_log_softmax_np(np.asarray(lp, dtype=np.float64), 1.0) for lp in r["sibling_logprobs"]]
                out[r["id"]] = np.mean(arrs, axis=0)
            elif teacher_kind == "sibling_ens_prob":
                arrs = [np.exp(_log_softmax_np(np.asarray(lp, dtype=np.float64), 1.0)) for lp in r["sibling_logprobs"]]
                out[r["id"]] = np.log(np.maximum(np.mean(arrs, axis=0), 1e-12))
            else:
                raise ValueError(f"unknown teacher_kind: {teacher_kind}")
    return out


def build_student(arch: str, d_in: int, device: torch.device) -> nn.Module:
    if arch == "StepMLP":
        return StepLocalHazard(d_in, diff_only=False, d_hid=256, dropout=0.2).to(device)
    if arch == "StepBiTransformer":
        return StepTransformer(d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=False, out_dim=1).to(device)
    if arch == "StepCausalTransformer":
        return StepTransformer(d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=True, out_dim=1).to(device)
    raise ValueError(f"unknown arch: {arch}")


def student_logits(model: nn.Module, arch: str, x: torch.Tensor, smask: torch.Tensor) -> torch.Tensor:
    if arch == "StepMLP":
        return model(x, smask)  # [B, T]
    return model(x, smask)[:, 1:, 0]  # [B, T]


def masked_soft_ce(logits: torch.Tensor, target_q: torch.Tensor, smask: torch.Tensor) -> torch.Tensor:
    """Per-trace cross-entropy H(q, softmax(logits)) over valid steps."""
    masked = logits.masked_fill(~smask, -1e9)
    log_p = F.log_softmax(masked, dim=-1)
    ce = -(target_q * log_p * smask.float()).sum(dim=-1)
    return ce


def train_one_student(
    ds: EmbeddingDataset,
    train_indices: np.ndarray,
    train_targets: list[np.ndarray],
    train_weights: np.ndarray,
    val_indices: np.ndarray,
    val_targets: list[np.ndarray],
    eval_indices: np.ndarray,
    arch: str,
    seed: int,
    epochs: int = 40,
    lr: float = 3e-4,
    batch_size: int = 64,
) -> tuple[float, list[np.ndarray]]:
    """Train one single-trace student, early-stopping strictly on val teacher soft CE (no step labels)."""
    set_seed(seed)
    model = build_student(arch, ds.d_in, ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    def make_q_tensor(indices_pos: np.ndarray, targets_list: list[np.ndarray], max_T: int) -> torch.Tensor:
        q = torch.zeros((len(indices_pos), max_T), dtype=torch.float32, device=ds.device)
        for row, p in enumerate(indices_pos):
            t = targets_list[p]
            q[row, : len(t)] = torch.as_tensor(t, dtype=torch.float32, device=ds.device)
        return q

    best_val = float("inf")
    best_state = None
    bad = 0
    order = np.arange(len(train_indices))

    for _ep in range(epochs):
        model.train()
        rng.shuffle(order)
        for a in range(0, len(order), batch_size):
            pos = order[a : a + batch_size]
            bi = train_indices[pos]
            x, smask, _ = ds.make_padded_batch(bi)
            logits = student_logits(model, arch, x, smask)
            q = make_q_tensor(pos, train_targets, smask.shape[1])
            w = torch.as_tensor(train_weights[pos], dtype=torch.float32, device=ds.device)
            ce = masked_soft_ce(logits, q, smask)
            loss = (ce * w).sum() / w.sum().clamp(min=1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vsum, vn = 0.0, 0
        with torch.no_grad():
            for a in range(0, len(val_indices), 128):
                pos = np.arange(a, min(a + 128, len(val_indices)))
                bi = val_indices[pos]
                x, smask, _ = ds.make_padded_batch(bi)
                logits = student_logits(model, arch, x, smask)
                q = make_q_tensor(pos, val_targets, smask.shape[1])
                ce = masked_soft_ce(logits, q, smask)
                vsum += float(ce.sum().item())
                vn += len(pos)
        vloss = vsum / max(vn, 1)
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 7:
                break

    model.load_state_dict(best_state)
    model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for a in range(0, len(eval_indices), 128):
            bi = eval_indices[a : a + 128]
            x, smask, lens = ds.make_padded_batch(bi)
            logits = student_logits(model, arch, x, smask).cpu().numpy()
            for b, L in enumerate(lens.cpu().numpy()):
                scores.append(logits[b, :L].astype(np.float64))
    return best_val, scores


def _eval_split_stratified(ds: EmbeddingDataset, eval_idx: np.ndarray, scores: list[np.ndarray]) -> dict:
    """Evaluate on all failed traces, early errors, mixed-task test failures, and always-fail (p_hat=0) test failures."""
    fe = ds.first_error_step[eval_idx]
    lens = ds.lengths[eval_idx]
    ems = [ds.step_is_error[ds.offsets[i] : ds.offsets[i + 1]] for i in eval_idx]
    base = eval_scores_all_and_early(scores, fe, lens, ems)

    # Compute task pass rate within this split to separate mixed (p_hat > 0) vs hard/always-fail (p_hat == 0)
    split_name = str(ds.split[eval_idx[0]])
    sp_idx = ds.get_indices(split_name)
    task_has_pass: dict[str, bool] = collections.defaultdict(bool)
    for i in sp_idx:
        if ds.outcome_y[i] == 1:
            task_has_pass[str(ds.task_id[i])] = True

    mixed_pos = [k for k, i in enumerate(eval_idx) if task_has_pass[str(ds.task_id[i])]]
    hard_pos = [k for k, i in enumerate(eval_idx) if not task_has_pass[str(ds.task_id[i])]]
    out = dict(base)
    if mixed_pos:
        out["mixed_tasks"] = eval_scores_all_and_early(
            [scores[k] for k in mixed_pos], fe[mixed_pos], lens[mixed_pos], [ems[k] for k in mixed_pos]
        )["all"]
    if hard_pos:
        out["hard_p0_tasks"] = eval_scores_all_and_early(
            [scores[k] for k in hard_pos], fe[hard_pos], lens[hard_pos], [ems[k] for k in hard_pos]
        )["all"]
    return out


def _prepare_pseudo_targets(
    ds: EmbeddingDataset,
    split_name: str,
    teacher_map: dict[str, np.ndarray],
    temp: float,
    hard: bool,
    conf_weight: bool,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    idx_list, q_list, w_list = [], [], []
    for i in ds.get_indices(split_name):
        tid = str(ds.ids[i])
        if tid in teacher_map:
            lp = teacher_map[tid]
            if len(lp) != int(ds.lengths[i]):
                raise ValueError(f"{tid}: pseudo-label len {len(lp)} != {ds.lengths[i]}")
            q, conf = _teacher_probs(lp, temp=temp, hard=hard)
            idx_list.append(int(i))
            q_list.append(q)
            w_list.append(conf if conf_weight else 1.0)
    return np.asarray(idx_list, dtype=np.int64), q_list, np.asarray(w_list, dtype=np.float64)


def _prepare_oracle_targets(ds: EmbeddingDataset, split_name: str, subset_ids: set[str] | None) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    idx_list, q_list, w_list = [], [], []
    for i in ds.get_indices(split_name):
        if ds.outcome_y[i] != 0 or ds.first_error_step[i] < 0:
            continue
        if subset_ids is not None and str(ds.ids[i]) not in subset_ids:
            continue
        L = int(ds.lengths[i])
        oh = np.zeros(L, dtype=np.float64)
        oh[int(ds.first_error_step[i])] = 1.0
        idx_list.append(int(i))
        q_list.append(oh)
        w_list.append(1.0)
    return np.asarray(idx_list, dtype=np.int64), q_list, np.asarray(w_list, dtype=np.float64)


def run_stage(cfg: dict, out: Path, stage: str, smoke: bool) -> None:
    params = cfg["params"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mode = params["teacher_mode"]  # "direct" or "reasoning"
    train_root = Path(params["train_pseudolabels_dir"])
    val_root = Path(params["val_pseudolabels_dir"])
    seeds = [0, 1] if smoke else [int(s) for s in params[f"{stage}_seeds"]]
    epochs = 5 if smoke else int(params["epochs"])

    # Teacher file resolution
    if mode == "direct":
        all_specs = {
            "k1_single": ("k1_single", "single_direct.jsonl", "single"),
            "sibling1": ("sibling1", "sibling_direct.jsonl", "sibling1"),
            "sibling_ens_lp": ("sibling_ens_lp", "sibling_direct.jsonl", "sibling_ens_logprob"),
            "sibling_ens_p": ("sibling_ens_p", "sibling_direct.jsonl", "sibling_ens_prob"),
        }
    else:
        all_specs = {
            "k1_single": ("k1_single", "single_reasoning.jsonl", "single"),
            "sibling1": ("sibling1", "sibling1_reasoning.jsonl", "sibling1"),
        }
    wanted_teachers = params.get("teacher_kinds", list(all_specs.keys()))
    teacher_specs = [all_specs[k] for k in wanted_teachers]

    summary: dict = {"stage": stage, "teacher_mode": mode, "seeds": seeds, "datasets": {}}

    for emb in params["embeddings"]:
        ep = Path(emb)
        name = ep.stem.split("_")[0]
        ds = EmbeddingDataset(ep, device)
        eval_split = "val" if stage == "val" else "test"
        eval_idx = np.array(
            [i for i in ds.get_indices(eval_split) if ds.outcome_y[i] == 0 and ds.first_error_step[i] >= 0],
            dtype=np.int64,
        )
        ds_res: dict = {"n_eval": int(len(eval_idx)), "runs": {}}

        if stage == "val":
            grid = params["val_grid"]
        else:
            # Locked recipes from config (or fixed single recipe across both datasets)
            grid = params["test_recipes"]

        for tlabel, fname, tkind in teacher_specs:
            tr_map = load_teacher_map(train_root / name / fname, tkind)
            va_map = load_teacher_map(val_root / name / fname, tkind)
            for g in grid:
                arch = g["arch"]
                temp = float(g["temp"])
                hard = bool(g["hard"])
                cw = bool(g["conf_weight"])
                tag = f"{tlabel}__{arch}__T{temp:g}_{'hard' if hard else 'soft'}{'_cw' if cw else ''}"

                tr_idx, tr_q, tr_w = _prepare_pseudo_targets(ds, "train_mc", tr_map, temp=temp, hard=hard, conf_weight=cw)
                va_idx, va_q, _ = _prepare_pseudo_targets(ds, "val", va_map, temp=1.0, hard=False, conf_weight=False)
                if len(tr_idx) == 0 or len(va_idx) == 0:
                    raise RuntimeError(f"{name}/{tag}: empty train ({len(tr_idx)}) or val ({len(va_idx)})")

                seed_metrics = []
                val_losses = []
                for sd in seeds:
                    vloss, sc = train_one_student(ds, tr_idx, tr_q, tr_w, va_idx, va_q, eval_idx, arch=arch, seed=sd, epochs=epochs)
                    val_losses.append(vloss)
                    seed_metrics.append(_eval_split_stratified(ds, eval_idx, sc))

                agg = _agg_stratified(seed_metrics)
                agg["val_distill_ce_mean"] = float(np.mean(val_losses))
                agg["n_train"] = int(len(tr_idx))
                ds_res["runs"][tag] = agg
                a = agg["all"]
                e = agg["early"]
                print(
                    f"[{stage}] {name:8s} {tag:46s} "
                    f"all={a['step1']['mean']:.3f}±{a['step1']['std']:.3f} "
                    f"early={e['step1']['mean']:.3f}±{e['step1']['std']:.3f} "
                    f"auroc={a['auroc_1st']['mean']:.3f} off={a['offset']['mean']:+.2f}",
                    flush=True,
                )

        # Also run oracle upper bounds on locked test (true step labels on mixed-only train_mc and on ALL train_mc)
        if stage == "test":
            first_tr_map = load_teacher_map(train_root / name / teacher_specs[0][1], teacher_specs[0][2])
            mixed_id_set = set(first_tr_map.keys())
            for arch in sorted({g["arch"] for g in grid}):
                for otag, sub_ids in [(f"oracle_mixed__{arch}", mixed_id_set), (f"oracle_all__{arch}", None)]:
                    tr_idx, tr_q, tr_w = _prepare_oracle_targets(ds, "train_mc", sub_ids)
                    va_idx, va_q, _ = _prepare_oracle_targets(ds, "val", None)
                    seed_metrics = []
                    for sd in seeds:
                        _, sc = train_one_student(ds, tr_idx, tr_q, tr_w, va_idx, va_q, eval_idx, arch=arch, seed=sd, epochs=epochs)
                        seed_metrics.append(_eval_split_stratified(ds, eval_idx, sc))
                    agg = _agg_stratified(seed_metrics)
                    agg["n_train"] = int(len(tr_idx))
                    ds_res["runs"][otag] = agg
                    a = agg["all"]
                    e = agg["early"]
                    print(
                        f"[{stage}] {name:8s} {otag:46s} "
                        f"all={a['step1']['mean']:.3f}±{a['step1']['std']:.3f} "
                        f"early={e['step1']['mean']:.3f}±{e['step1']['std']:.3f} "
                        f"auroc={a['auroc_1st']['mean']:.3f} off={a['offset']['mean']:+.2f}",
                        flush=True,
                    )

        summary["datasets"][name] = ds_res

    out.mkdir(parents=True, exist_ok=True)
    out_file = out / f"distill_{stage}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    run_stage(cfg, args.out, args.stage, args.smoke)


if __name__ == "__main__":
    main()
