"""SOAP uncentered SVD reference fit and full hyperparameter sweep on WW-HC & TE-M1.

Faithfully matches `../soap/soap/inference.py`, `../soap/main/sweep.py`, and
`papers/do2026_soap.pdf` Appendix A.3:
  - Uncentered SVD on all failed training step representations (`n_components=20`)
  - Base spectral score S(v) = 1 / (mean_{c in [c_begin, c_end)} <v, V_c>^2 + 1e-12)
  - All 11 Qwen3.5-9B positions (10 single layers + `ens-mid3` z-averaged with train stats)
  - All 210 contiguous bands `[c_begin, c_end)` (`0 <= c_begin < c_end <= 20`)
  - Attention-guided hub-normalized backprop rescoring over all 4 attention bands
    (`0-2`, `2-4`, `4-6`, `6-8`), `gamma in {0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0}`,
    and `w in {1, 2, 3, 4, 5, all}` (top-w applied before dropping unscored turns).
  - Evaluates Top-1, Top-3, Top-5, Within-1, MRR, and Agent@1 mapped back to raw original
    step indices via `omap` on both `L0_raw` and `L4_keep_te`.
  - Reports BOTH:
      1. Canonical SOAP 2-stage selection (Stage 1 base -> Stage 2 rescoring):
         (a) per-benchmark test-selected (`WW-HC` and `TE-M1` independently)
         (b) single shared hyperparameter maximizing macro-avg `(WW-HC + TE-M1) / 2`
      2. Full joint sweep across all 2,310 base x 145 unique rescore configs (334,950 total):
         (a) per-benchmark test-selected
         (b) single shared hyperparameter across both benchmarks

Inputs
    --config        resolved config YAML (`config.resolved.yaml`)
    --out           artifact directory containing `eval_cache/` and `train_cache/`
    --device        'cuda' or 'cpu' (auto-falls back to cpu if cuda unavailable)

Outputs
    <out>/svd_basis.safetensors
    <out>/results.json
    <out>/.sweep.done
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file

EPS = 1e-12
Z_EPS = 1e-8
ENSEMBLE_POSITION = "ens-mid3"
TIE_DP = 12

ATTN_BANDS: tuple[tuple[str, int, int], ...] = (
    ("0-2", 0, 2),
    ("2-4", 2, 4),
    ("4-6", 4, 6),
    ("6-8", 6, 8),
)
GAMMAS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
WS: tuple[int | str, ...] = (1, 2, 3, 4, 5, "all")


def standardize_role(role: str) -> str:
    if "orchestrator" in role.lower():
        return "Orchestrator"
    return role


def band_bounds(n: int = 20) -> list[tuple[int, int]]:
    return [(a, b) for a in range(n) for b in range(a + 1, n + 1)]


def member_positions(positions: list[str]) -> list[str]:
    acts = sorted(
        (p for p in positions if p.startswith("act/") and not p.endswith("_normed")),
        key=lambda s: int(s.split("/")[1]),
    )
    p = len(acts)
    return acts[p // 3 : p - p // 3]


def fit_svd(R_train: torch.Tensor, n_components: int = 20) -> torch.Tensor:
    """Uncentered compact SVD matching ../soap/soap/inference.py."""
    _, _, Vh = torch.linalg.svd(R_train.float(), full_matrices=False)
    return Vh[:n_components].T.contiguous()


def score_base(R: torch.Tensor, V: torch.Tensor, c_begin: int, c_end: int) -> torch.Tensor:
    pi = (R.float() @ V[:, c_begin:c_end]).square().mean(dim=1)
    return 1.0 / (pi + EPS)


def compute_all_band_base_scores(
    R: torch.Tensor,
    V: torch.Tensor,
    bands: list[tuple[int, int]],
) -> torch.Tensor:
    """Compute base scores for all `B` bands at once without cumsum cancellation: (B, N_steps) float32."""
    proj_sq = (R.float() @ V.float()).square()  # (N, K)
    rows = [1.0 / (proj_sq[:, cb:ce].mean(dim=1) + EPS) for cb, ce in bands]
    return torch.stack(rows, dim=0).contiguous()  # (B, N)


def build_dependency_matrix_for_traj(
    kept_steps: list[int],
    attn_per_step: dict[int, tuple[torch.Tensor, torch.Tensor]],
    lo: int,
    hi: int,
    w: int | str,
) -> torch.Tensor:
    """Exact match to build_dependency_matrices in ../soap/soap/inference.py."""
    T = len(kept_steps)
    W = torch.zeros((T, T), dtype=torch.float32)
    step_to_local = {s: i for i, s in enumerate(kept_steps)}
    for t_local, step_idx in enumerate(kept_steps):
        item = attn_per_step.get(step_idx)
        if item is None:
            continue
        raw_attn, ctx_ids = item
        mass = raw_attn[lo:hi].float().mean(dim=0)
        ctx_w = mass / (mass.sum() + EPS)
        n_ctx = int(ctx_w.shape[0])
        if n_ctx == 0:
            continue
        if w == "all" or (isinstance(w, int) and w >= n_ctx):
            kept_w, kept_ids = ctx_w, ctx_ids
        else:
            vals, idx = torch.topk(ctx_w, int(w))
            kept_w = vals / (vals.sum() + EPS)
            kept_ids = ctx_ids[idx]

        locals_: list[int] = []
        weights_: list[torch.Tensor] = []
        for j, ci in enumerate(kept_ids.tolist()):
            loc = step_to_local.get(int(ci))
            if loc is not None:
                locals_.append(loc)
                weights_.append(kept_w[j])
        if not locals_:
            continue
        aligned = torch.stack(weights_)
        if aligned.numel() != kept_w.numel():
            aligned = aligned / (aligned.sum() + EPS)
        W[t_local, torch.tensor(locals_, dtype=torch.long)] = aligned
    return W


def backprop_operator(W: torch.Tensor) -> torch.Tensor:
    """Linear operator M such that (M @ s) == (W^T @ s) / (W^T @ 1 + EPS)."""
    Wt = W.float().T
    den = Wt.sum(dim=1, keepdim=True) + EPS
    return (Wt / den).contiguous()


def rescore_backprop_1d(base_scores: torch.Tensor, W: torch.Tensor, gamma: float) -> torch.Tensor:
    if gamma == 0.0:
        return base_scores.clone()
    Wt = W.to(base_scores).T
    num = Wt @ base_scores
    den = Wt.sum(dim=1)
    return base_scores + float(gamma) * (num / (den + EPS))


@dataclass
class EvalTraj:
    traj_id: str
    split: str
    kept_steps: list[int]
    orig_steps: list[int]
    roles_std_lower: list[str]
    gt_steps: set[int]
    gt_agent_lower: str
    attn_per_step: dict[int, tuple[torch.Tensor, torch.Tensor]]


@dataclass
class EvalSplitData:
    name: str
    trajs: list[EvalTraj]
    traj_ranges: list[tuple[int, int]]
    R_by_pos: dict[str, torch.Tensor]  # pos -> (N_total_steps, D) fp16


def load_eval_split(eval_cache_dir: Path, level: str, split: str, rep_positions: list[str]) -> EvalSplitData:
    sp_dir = eval_cache_dir / level / split
    manifest = json.loads((sp_dir / "manifest.json").read_text(encoding="utf-8"))
    reps_dir = sp_dir / "reps"
    attn_dir = sp_dir / "attn"

    buckets: dict[str, list[torch.Tensor]] = {pos: [] for pos in rep_positions}
    trajs: list[EvalTraj] = []
    traj_ranges: list[tuple[int, int]] = []
    row = 0

    for entry in manifest:
        idx = int(entry["idx"])
        omap = entry["omap"]
        agents = entry["agents"]
        gt_steps = set(int(x) for x in (entry["target_steps"] or []))
        gt_agent_lower = standardize_role(str(entry["mistake_agent"] or "")).lower()

        with safe_open(reps_dir / f"{idx:04d}.safetensors", framework="pt", device="cpu") as f:
            kept_steps = json.loads(f.metadata()["kept_steps"])
            for s in kept_steps:
                for pos in rep_positions:
                    buckets[pos].append(f.get_tensor(f"{s}.mean.{pos}"))

        attn_per_step: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        with safe_open(attn_dir / f"{idx:04d}.safetensors", framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for s in kept_steps:
                rk = f"{s}.raw_attn"
                ck = f"{s}.ctx_indices"
                if rk in keys and ck in keys:
                    attn_per_step[s] = (f.get_tensor(rk), f.get_tensor(ck))

        orig_steps = [int(omap[s]) for s in kept_steps]
        roles_std_lower = [standardize_role(str(agents[s])).lower() for s in kept_steps]
        trajs.append(EvalTraj(
            traj_id=str(entry["id"]),
            split=split,
            kept_steps=kept_steps,
            orig_steps=orig_steps,
            roles_std_lower=roles_std_lower,
            gt_steps=gt_steps,
            gt_agent_lower=gt_agent_lower,
            attn_per_step=attn_per_step,
        ))
        n = len(kept_steps)
        traj_ranges.append((row, row + n))
        row += n

    R_by_pos = {pos: torch.stack(buckets[pos], dim=0).contiguous() for pos in rep_positions}
    return EvalSplitData(name=split, trajs=trajs, traj_ranges=traj_ranges, R_by_pos=R_by_pos)


def concat_eval_splits(name: str, splits: list[EvalSplitData], rep_positions: list[str]) -> EvalSplitData:
    trajs: list[EvalTraj] = []
    traj_ranges: list[tuple[int, int]] = []
    offset = 0
    for sp in splits:
        trajs.extend(sp.trajs)
        for st, en in sp.traj_ranges:
            traj_ranges.append((st + offset, en + offset))
        offset += sp.R_by_pos[rep_positions[0]].shape[0]
    R_by_pos = {
        pos: torch.cat([sp.R_by_pos[pos] for sp in splits], dim=0).contiguous()
        for pos in rep_positions
    }
    return EvalSplitData(name=name, trajs=trajs, traj_ranges=traj_ranges, R_by_pos=R_by_pos)


def evaluate_score_matrix(
    scores_2d: np.ndarray,
    split_data: EvalSplitData,
) -> dict[str, np.ndarray]:
    """Evaluate a batch of score vectors `scores_2d` of shape (C, N_total_steps).

    Descending rank within each trajectory, earliest step breaks ties (stable sort).
    Evaluates against raw original step indices `traj.orig_steps` and `traj.gt_steps`.
    Returns dict of 1D arrays of shape (C,) for top1, top3, top5, w1, mrr, agent1, agent3, agent5.
    """
    C = scores_2d.shape[0]
    t1 = np.zeros(C, dtype=np.float64)
    t3 = np.zeros(C, dtype=np.float64)
    t5 = np.zeros(C, dtype=np.float64)
    w1 = np.zeros(C, dtype=np.float64)
    mrr = np.zeros(C, dtype=np.float64)
    a1 = np.zeros(C, dtype=np.float64)
    a3 = np.zeros(C, dtype=np.float64)
    a5 = np.zeros(C, dtype=np.float64)

    n_valid = 0
    for traj, (start, end) in zip(split_data.trajs, split_data.traj_ranges):
        if not traj.gt_steps:
            continue
        n_valid += 1
        T = end - start
        if T == 0:
            continue
        seg = scores_2d[:, start:end]  # (C, T)
        # Stable descending argsort -> ties break to earliest local step index
        order = np.argsort(-seg, axis=1, kind="stable")  # (C, T)
        orig_arr = np.asarray(traj.orig_steps, dtype=np.int64)
        ranked_orig = orig_arr[order]  # (C, T)

        is_gt = np.isin(ranked_orig, list(traj.gt_steps))  # (C, T)
        t1 += is_gt[:, 0]
        t3 += np.any(is_gt[:, : min(3, T)], axis=1)
        t5 += np.any(is_gt[:, : min(5, T)], axis=1)

        # Within-1 of any GT step
        top1_orig = ranked_orig[:, 0]
        w1_hit = np.zeros(C, dtype=bool)
        for g in traj.gt_steps:
            w1_hit |= np.abs(top1_orig - g) <= 1
        w1 += w1_hit

        # MRR: 1 / (1 + earliest rank where is_gt is True), 0 if GT was stripped
        has_gt = np.any(is_gt, axis=1)
        first_rank = np.argmax(is_gt, axis=1) + 1
        mrr += np.where(has_gt, 1.0 / first_rank, 0.0)

        # Agent@k
        if traj.gt_agent_lower:
            role_match = np.asarray([r == traj.gt_agent_lower for r in traj.roles_std_lower], dtype=bool)
            ranked_role_match = role_match[order]
            a1 += ranked_role_match[:, 0]
            a3 += np.any(ranked_role_match[:, : min(3, T)], axis=1)
            a5 += np.any(ranked_role_match[:, : min(5, T)], axis=1)

    denom = float(max(1, n_valid))
    return {
        "n": n_valid,
        "top1": t1 / denom,
        "top3": t3 / denom,
        "top5": t5 / denom,
        "w1": w1 / denom,
        "mrr": mrr / denom,
        "agent1": a1 / denom,
        "agent3": a3 / denom,
        "agent5": a5 / denom,
    }


def _extract_metric_row(m: dict[str, Any], idx: int) -> dict[str, float | int]:
    return {
        "n": int(m["n"]),
        "top1": float(m["top1"][idx]),
        "top3": float(m["top3"][idx]),
        "top5": float(m["top5"][idx]),
        "w1": float(m["w1"][idx]),
        "mrr": float(m["mrr"][idx]),
        "agent1": float(m["agent1"][idx]),
        "agent3": float(m["agent3"][idx]),
        "agent5": float(m["agent5"][idx]),
    }


def fit_or_load_svd(
    out_dir: Path,
    rep_positions: list[str],
    n_components: int,
    bands: list[tuple[int, int]],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    """Fit uncentered SVD on all train_cache shards (and compute train z-stats for ens-mid3)."""
    svd_path = out_dir / "svd_basis.safetensors"
    ens_members = member_positions(rep_positions)

    if svd_path.exists():
        print(f"[soap-sweep] loading cached SVD basis from {svd_path}", flush=True)
        V_by_pos: dict[str, torch.Tensor] = {}
        ens_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        with safe_open(svd_path, framework="pt", device="cpu") as f:
            meta = json.loads(f.metadata().get("info", "{}"))
            for pos in rep_positions:
                V_by_pos[pos] = f.get_tensor(f"V.{pos}")
            for pos in ens_members:
                ens_stats[pos] = (f.get_tensor(f"mu.{pos}"), f.get_tensor(f"sd.{pos}"))
        return V_by_pos, ens_stats, meta

    train_dir = out_dir / "train_cache"
    manifest = json.loads((train_dir / "manifest.json").read_text(encoding="utf-8"))
    shard_paths = sorted(train_dir.glob("shard_*.safetensors"))
    assert len(shard_paths) == int(manifest["n_shards"]), (
        f"Expected {manifest['n_shards']} train shards, found {len(shard_paths)}"
    )

    t0 = time.perf_counter()
    V_by_pos = {}
    ens_stats = {}
    tensors_to_save: dict[str, torch.Tensor] = {}
    n_train_steps = 0

    for pos in rep_positions:
        chunks: list[torch.Tensor] = []
        for sp in shard_paths:
            with safe_open(sp, framework="pt", device="cpu") as f:
                chunks.append(f.get_tensor(pos))
        R_tr = torch.cat(chunks, dim=0)  # (N_train_steps, D) fp16
        n_train_steps = int(R_tr.shape[0])
        p_t0 = time.perf_counter()
        V = fit_svd(R_tr.to(device), n_components=n_components).cpu()
        V_by_pos[pos] = V
        tensors_to_save[f"V.{pos}"] = V
        if pos in ens_members:
            # Exact train-split mean and population std of base scores for every band
            s_tr = compute_all_band_base_scores(R_tr.to(device), V.to(device), bands)  # (B, N)
            mu = s_tr.mean(dim=1).cpu()
            sd = s_tr.std(dim=1, unbiased=False).cpu()
            ens_stats[pos] = (mu, sd)
            tensors_to_save[f"mu.{pos}"] = mu
            tensors_to_save[f"sd.{pos}"] = sd
            del s_tr
        del R_tr, chunks
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[soap-sweep] SVD {pos}: R=({n_train_steps}, {V.shape[0]}), "
            f"V={tuple(V.shape)} in {time.perf_counter() - p_t0:.2f}s",
            flush=True,
        )

    meta = {
        "n_train_trajs": int(manifest["n_failed_trajs"]),
        "n_train_steps": n_train_steps,
        "n_components": n_components,
        "ens_members": ens_members,
        "svd_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    save_file(tensors_to_save, svd_path, metadata={"info": json.dumps(meta)})
    return V_by_pos, ens_stats, meta


def build_base_score_matrix(
    split_data: EvalSplitData,
    rep_positions: list[str],
    V_by_pos: dict[str, torch.Tensor],
    ens_stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
    bands: list[tuple[int, int]],
    device: torch.device,
) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    """Compute base scores for all 11 positions x 210 bands -> shape (2310, N_steps) float32."""
    ens_members = member_positions(rep_positions)
    blocks: list[np.ndarray] = []
    configs: list[tuple[str, int, int]] = []
    member_scores: dict[str, torch.Tensor] = {}

    for pos in rep_positions:
        R = split_data.R_by_pos[pos].to(device)
        V = V_by_pos[pos].to(device)
        sc = compute_all_band_base_scores(R, V, bands).cpu()  # (B, N)
        blocks.append(sc.numpy())
        for cb, ce in bands:
            configs.append((pos, cb, ce))
        if pos in ens_members:
            member_scores[pos] = sc

    # ens-mid3: z-averaged base score over middle-third positions using train stats
    zs = []
    for pos in ens_members:
        mu, sd = ens_stats[pos]
        zs.append((member_scores[pos] - mu[:, None]) / (sd[:, None] + Z_EPS))
    ens_sc = torch.stack(zs, dim=0).mean(dim=0).numpy()  # (B, N)
    blocks.append(ens_sc)
    for cb, ce in bands:
        configs.append((ENSEMBLE_POSITION, cb, ce))

    return np.concatenate(blocks, axis=0), configs


def precompute_backprop_operators(
    split_data: EvalSplitData,
) -> dict[tuple[str, int | str], list[np.ndarray]]:
    """Precompute hub-normalized backprop linear operators M for every (layer_range, w)."""
    ops: dict[tuple[str, int | str], list[np.ndarray]] = {}
    for band_name, lo, hi in ATTN_BANDS:
        for w in WS:
            mats = []
            for traj in split_data.trajs:
                W = build_dependency_matrix_for_traj(traj.kept_steps, traj.attn_per_step, lo, hi, w)
                mats.append(backprop_operator(W).numpy())
            ops[(band_name, w)] = mats
    return ops


def apply_backprop_batch(
    base_scores_2d: np.ndarray,
    split_data: EvalSplitData,
    op_mats: list[np.ndarray],
) -> np.ndarray:
    """Compute B = (W^T s)/(W^T 1 + eps) for a batch of base score vectors (C, N_steps)."""
    B = np.zeros_like(base_scores_2d, dtype=np.float32)
    for (start, end), M in zip(split_data.traj_ranges, op_mats):
        if end > start:
            # (C, T) @ (T, T)^T == (M @ s^T)^T
            B[:, start:end] = base_scores_2d[:, start:end] @ M.T
    return B


def _select_best_index(keys: list[tuple], n: int) -> int:
    best_i = 0
    best_k = keys[0]
    for i in range(1, n):
        if keys[i] >= best_k:
            best_i = i
            best_k = keys[i]
    return best_i


def _single_key(m: dict[str, Any], i: int, cfg_key: tuple) -> tuple:
    return (
        round(float(m["top1"][i]), TIE_DP),
        round(float(m["agent1"][i]), TIE_DP),
        round(float(m["top3"][i]), TIE_DP),
        round(float(m["top5"][i]), TIE_DP),
        round(float(m["mrr"][i]), TIE_DP),
        cfg_key,
    )


def _shared_key(m_ww: dict[str, Any], m_te: dict[str, Any], i: int, cfg_key: tuple) -> tuple:
    return (
        round(0.5 * (float(m_ww["top1"][i]) + float(m_te["top1"][i])), TIE_DP),
        round(0.5 * (float(m_ww["agent1"][i]) + float(m_te["agent1"][i])), TIE_DP),
        round(0.5 * (float(m_ww["top3"][i]) + float(m_te["top3"][i])), TIE_DP),
        round(0.5 * (float(m_ww["top5"][i]) + float(m_te["top5"][i])), TIE_DP),
        round(0.5 * (float(m_ww["mrr"][i]) + float(m_te["mrr"][i])), TIE_DP),
        cfg_key,
    )


def _rescore_stage2_for_base(
    base_idx: int,
    base_ww: np.ndarray,
    base_te: np.ndarray,
    base_tg: np.ndarray,
    base_ta: np.ndarray,
    ww: EvalSplitData,
    te: EvalSplitData,
    tg: EvalSplitData,
    ta: EvalSplitData,
    ops_ww: dict[tuple[str, int | str], list[np.ndarray]],
    ops_te: dict[tuple[str, int | str], list[np.ndarray]],
    ops_tg: dict[tuple[str, int | str], list[np.ndarray]],
    ops_ta: dict[tuple[str, int | str], list[np.ndarray]],
) -> tuple[list[tuple[str, float, str]], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run all 4 x 7 x 6 = 168 Stage-2 rescoring configs for one frozen base config."""
    s_ww = base_ww[base_idx : base_idx + 1]
    s_te = base_te[base_idx : base_idx + 1]
    s_tg = base_tg[base_idx : base_idx + 1]
    s_ta = base_ta[base_idx : base_idx + 1]

    rescore_cfgs: list[tuple[str, float, str]] = []
    rows_ww, rows_te, rows_tg, rows_ta = [], [], [], []

    for band_name, _lo, _hi in ATTN_BANDS:
        for w in WS:
            b_ww = apply_backprop_batch(s_ww, ww, ops_ww[(band_name, w)])
            b_te = apply_backprop_batch(s_te, te, ops_te[(band_name, w)])
            b_tg = apply_backprop_batch(s_tg, tg, ops_tg[(band_name, w)])
            b_ta = apply_backprop_batch(s_ta, ta, ops_ta[(band_name, w)])
            for gamma in GAMMAS:
                rescore_cfgs.append((band_name, float(gamma), str(w)))
                if gamma == 0.0:
                    rows_ww.append(s_ww[0])
                    rows_te.append(s_te[0])
                    rows_tg.append(s_tg[0])
                    rows_ta.append(s_ta[0])
                else:
                    rows_ww.append(s_ww[0] + float(gamma) * b_ww[0])
                    rows_te.append(s_te[0] + float(gamma) * b_te[0])
                    rows_tg.append(s_tg[0] + float(gamma) * b_tg[0])
                    rows_ta.append(s_ta[0] + float(gamma) * b_ta[0])

    m_ww = evaluate_score_matrix(np.stack(rows_ww, axis=0), ww)
    m_te = evaluate_score_matrix(np.stack(rows_te, axis=0), te)
    m_tg = evaluate_score_matrix(np.stack(rows_tg, axis=0), tg)
    m_ta = evaluate_score_matrix(np.stack(rows_ta, axis=0), ta)
    return rescore_cfgs, m_ww, m_te, m_tg, m_ta


def run_level_sweep(
    *,
    level: str,
    eval_cache_dir: Path,
    rep_positions: list[str],
    V_by_pos: dict[str, torch.Tensor],
    ens_stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
    bands: list[tuple[int, int]],
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ww = load_eval_split(eval_cache_dir, level, "who_and_when_hc", rep_positions)
    tg = load_eval_split(eval_cache_dir, level, "traceelephant_m1_gaia", rep_positions)
    ta = load_eval_split(eval_cache_dir, level, "traceelephant_m1_ab", rep_positions)
    te = concat_eval_splits("traceelephant_m1_pooled", [tg, ta], rep_positions)

    base_ww, base_cfgs = build_base_score_matrix(ww, rep_positions, V_by_pos, ens_stats, bands, device)
    base_tg, _ = build_base_score_matrix(tg, rep_positions, V_by_pos, ens_stats, bands, device)
    base_ta, _ = build_base_score_matrix(ta, rep_positions, V_by_pos, ens_stats, bands, device)
    base_te = np.concatenate([base_tg, base_ta], axis=1)

    bm_ww = evaluate_score_matrix(base_ww, ww)
    bm_te = evaluate_score_matrix(base_te, te)
    bm_tg = evaluate_score_matrix(base_tg, tg)
    bm_ta = evaluate_score_matrix(base_ta, ta)

    n_base = len(base_cfgs)
    ops_ww = precompute_backprop_operators(ww)
    ops_tg = precompute_backprop_operators(tg)
    ops_ta = precompute_backprop_operators(ta)
    ops_te = {k: ops_tg[k] + ops_ta[k] for k in ops_tg}

    # ── 1. Canonical SOAP 2-stage selection ─────────────────────────────────
    # (a) Per-benchmark WW-HC
    ww_b_idx = _select_best_index([_single_key(bm_ww, i, base_cfgs[i]) for i in range(n_base)], n_base)
    rcfgs, r_ww, r_te, r_tg, r_ta = _rescore_stage2_for_base(
        ww_b_idx, base_ww, base_te, base_tg, base_ta, ww, te, tg, ta, ops_ww, ops_te, ops_tg, ops_ta
    )
    ww_r_idx = _select_best_index([_single_key(r_ww, i, rcfgs[i]) for i in range(len(rcfgs))], len(rcfgs))
    # Verify gamma=0 identity
    g0_idx = next(i for i, c in enumerate(rcfgs) if c[1] == 0.0)
    assert abs(float(r_ww["top1"][g0_idx]) - float(bm_ww["top1"][ww_b_idx])) < 1e-12

    # (b) Per-benchmark TE-M1
    te_b_idx = _select_best_index([_single_key(bm_te, i, base_cfgs[i]) for i in range(n_base)], n_base)
    rcfgs_te, rt_ww, rt_te, rt_tg, rt_ta = _rescore_stage2_for_base(
        te_b_idx, base_ww, base_te, base_tg, base_ta, ww, te, tg, ta, ops_ww, ops_te, ops_tg, ops_ta
    )
    te_r_idx = _select_best_index([_single_key(rt_te, i, rcfgs_te[i]) for i in range(len(rcfgs_te))], len(rcfgs_te))

    # (c) Single shared hyperparameter across WW-HC and TE-M1 (2-stage)
    sh_b_idx = _select_best_index([_shared_key(bm_ww, bm_te, i, base_cfgs[i]) for i in range(n_base)], n_base)
    rcfgs_sh, rs_ww, rs_te, rs_tg, rs_ta = _rescore_stage2_for_base(
        sh_b_idx, base_ww, base_te, base_tg, base_ta, ww, te, tg, ta, ops_ww, ops_te, ops_tg, ops_ta
    )
    sh_r_idx = _select_best_index(
        [_shared_key(rs_ww, rs_te, i, rcfgs_sh[i]) for i in range(len(rcfgs_sh))], len(rcfgs_sh)
    )

    def _pack_hp(b_cfg: tuple[str, int, int], r_cfg: tuple[str, float, str]) -> dict[str, Any]:
        return {
            "position": b_cfg[0],
            "c_begin": int(b_cfg[1]),
            "c_end": int(b_cfg[2]),
            "layer_range": r_cfg[0] if r_cfg[1] > 0.0 else "-",
            "gamma": float(r_cfg[1]),
            "w": r_cfg[2] if r_cfg[1] > 0.0 else "-",
        }

    # ── 2. Full joint sweep across ALL 2,310 base x (1 + 24*6 = 145) rescore ─
    joint_best_ww: tuple[tuple, dict[str, Any]] | None = None
    joint_best_te: tuple[tuple, dict[str, Any]] | None = None
    joint_best_sh: tuple[tuple, dict[str, Any]] | None = None

    # First check gamma=0 (all 2,310 base configs)
    for i in range(n_base):
        hp = _pack_hp(base_cfgs[i], ("-", 0.0, "-"))
        k_ww = _single_key(bm_ww, i, (base_cfgs[i], ("-", 0.0, "-")))
        if joint_best_ww is None or k_ww >= joint_best_ww[0]:
            joint_best_ww = (k_ww, {
                "hparams": hp,
                "base_ww_hc": _extract_metric_row(bm_ww, i),
                "ww_hc": _extract_metric_row(bm_ww, i),
                "te_m1": _extract_metric_row(bm_te, i),
                "te_gaia": _extract_metric_row(bm_tg, i),
                "te_ab": _extract_metric_row(bm_ta, i),
            })
        k_te = _single_key(bm_te, i, (base_cfgs[i], ("-", 0.0, "-")))
        if joint_best_te is None or k_te >= joint_best_te[0]:
            joint_best_te = (k_te, {
                "hparams": hp,
                "base_te_m1": _extract_metric_row(bm_te, i),
                "ww_hc": _extract_metric_row(bm_ww, i),
                "te_m1": _extract_metric_row(bm_te, i),
                "te_gaia": _extract_metric_row(bm_tg, i),
                "te_ab": _extract_metric_row(bm_ta, i),
            })
        k_sh = _shared_key(bm_ww, bm_te, i, (base_cfgs[i], ("-", 0.0, "-")))
        if joint_best_sh is None or k_sh >= joint_best_sh[0]:
            joint_best_sh = (k_sh, {
                "hparams": hp,
                "base_ww_hc": _extract_metric_row(bm_ww, i),
                "base_te_m1": _extract_metric_row(bm_te, i),
                "ww_hc": _extract_metric_row(bm_ww, i),
                "te_m1": _extract_metric_row(bm_te, i),
                "te_gaia": _extract_metric_row(bm_tg, i),
                "te_ab": _extract_metric_row(bm_ta, i),
            })

    nonzero_gammas = [g for g in GAMMAS if g > 0.0]
    for band_name, _lo, _hi in ATTN_BANDS:
        for w in WS:
            b_ww_all = apply_backprop_batch(base_ww, ww, ops_ww[(band_name, w)])
            b_tg_all = apply_backprop_batch(base_tg, tg, ops_tg[(band_name, w)])
            b_ta_all = apply_backprop_batch(base_ta, ta, ops_ta[(band_name, w)])
            b_te_all = np.concatenate([b_tg_all, b_ta_all], axis=1)
            for gamma in nonzero_gammas:
                m_ww = evaluate_score_matrix(base_ww + float(gamma) * b_ww_all, ww)
                m_te = evaluate_score_matrix(base_te + float(gamma) * b_te_all, te)

                # Fast shortlist check before full tie-break
                best_ww_t1 = float(np.max(m_ww["top1"]))
                if round(best_ww_t1, TIE_DP) >= joint_best_ww[0][0]:
                    cand_idxs = np.where(np.round(m_ww["top1"], TIE_DP) >= joint_best_ww[0][0])[0]
                    for i in cand_idxs.tolist():
                        rcfg = (band_name, float(gamma), str(w))
                        k_ww = _single_key(m_ww, i, (base_cfgs[i], rcfg))
                        if k_ww >= joint_best_ww[0]:
                            m_tg_i = evaluate_score_matrix(base_tg[i : i + 1] + float(gamma) * b_tg_all[i : i + 1], tg)
                            m_ta_i = evaluate_score_matrix(base_ta[i : i + 1] + float(gamma) * b_ta_all[i : i + 1], ta)
                            joint_best_ww = (k_ww, {
                                "hparams": _pack_hp(base_cfgs[i], rcfg),
                                "base_ww_hc": _extract_metric_row(bm_ww, i),
                                "ww_hc": _extract_metric_row(m_ww, i),
                                "te_m1": _extract_metric_row(m_te, i),
                                "te_gaia": _extract_metric_row(m_tg_i, 0),
                                "te_ab": _extract_metric_row(m_ta_i, 0),
                            })

                best_te_t1 = float(np.max(m_te["top1"]))
                if round(best_te_t1, TIE_DP) >= joint_best_te[0][0]:
                    cand_idxs = np.where(np.round(m_te["top1"], TIE_DP) >= joint_best_te[0][0])[0]
                    for i in cand_idxs.tolist():
                        rcfg = (band_name, float(gamma), str(w))
                        k_te = _single_key(m_te, i, (base_cfgs[i], rcfg))
                        if k_te >= joint_best_te[0]:
                            m_tg_i = evaluate_score_matrix(base_tg[i : i + 1] + float(gamma) * b_tg_all[i : i + 1], tg)
                            m_ta_i = evaluate_score_matrix(base_ta[i : i + 1] + float(gamma) * b_ta_all[i : i + 1], ta)
                            joint_best_te = (k_te, {
                                "hparams": _pack_hp(base_cfgs[i], rcfg),
                                "base_te_m1": _extract_metric_row(bm_te, i),
                                "ww_hc": _extract_metric_row(m_ww, i),
                                "te_m1": _extract_metric_row(m_te, i),
                                "te_gaia": _extract_metric_row(m_tg_i, 0),
                                "te_ab": _extract_metric_row(m_ta_i, 0),
                            })

                sh_t1 = 0.5 * (m_ww["top1"] + m_te["top1"])
                if round(float(np.max(sh_t1)), TIE_DP) >= joint_best_sh[0][0]:
                    cand_idxs = np.where(np.round(sh_t1, TIE_DP) >= joint_best_sh[0][0])[0]
                    for i in cand_idxs.tolist():
                        rcfg = (band_name, float(gamma), str(w))
                        k_sh = _shared_key(m_ww, m_te, i, (base_cfgs[i], rcfg))
                        if k_sh >= joint_best_sh[0]:
                            m_tg_i = evaluate_score_matrix(base_tg[i : i + 1] + float(gamma) * b_tg_all[i : i + 1], tg)
                            m_ta_i = evaluate_score_matrix(base_ta[i : i + 1] + float(gamma) * b_ta_all[i : i + 1], ta)
                            joint_best_sh = (k_sh, {
                                "hparams": _pack_hp(base_cfgs[i], rcfg),
                                "base_ww_hc": _extract_metric_row(bm_ww, i),
                                "base_te_m1": _extract_metric_row(bm_te, i),
                                "ww_hc": _extract_metric_row(m_ww, i),
                                "te_m1": _extract_metric_row(m_te, i),
                                "te_gaia": _extract_metric_row(m_tg_i, 0),
                                "te_ab": _extract_metric_row(m_ta_i, 0),
                            })

    elapsed = time.perf_counter() - t0
    print(f"[soap-sweep] level={level} complete in {elapsed:.1f}s", flush=True)

    return {
        "level": level,
        "elapsed_s": round(elapsed, 2),
        "grid_size": {
            "n_positions": len(rep_positions) + 1,
            "n_bands": len(bands),
            "n_base_configs": n_base,
            "n_rescore_configs_stage2": len(rcfgs),
            "n_joint_configs": n_base * (1 + len(ATTN_BANDS) * len(WS) * len(nonzero_gammas)),
        },
        "canonical_2stage": {
            "per_benchmark": {
                "ww_hc": {
                    "hparams": _pack_hp(base_cfgs[ww_b_idx], rcfgs[ww_r_idx]),
                    "base": _extract_metric_row(bm_ww, ww_b_idx),
                    "soap": _extract_metric_row(r_ww, ww_r_idx),
                    "cross_te_m1": _extract_metric_row(r_te, ww_r_idx),
                },
                "te_m1": {
                    "hparams": _pack_hp(base_cfgs[te_b_idx], rcfgs_te[te_r_idx]),
                    "base": _extract_metric_row(bm_te, te_b_idx),
                    "soap": _extract_metric_row(rt_te, te_r_idx),
                    "te_gaia": _extract_metric_row(rt_tg, te_r_idx),
                    "te_ab": _extract_metric_row(rt_ta, te_r_idx),
                    "cross_ww_hc": _extract_metric_row(rt_ww, te_r_idx),
                },
            },
            "shared": {
                "hparams": _pack_hp(base_cfgs[sh_b_idx], rcfgs_sh[sh_r_idx]),
                "base_ww_hc": _extract_metric_row(bm_ww, sh_b_idx),
                "base_te_m1": _extract_metric_row(bm_te, sh_b_idx),
                "ww_hc": _extract_metric_row(rs_ww, sh_r_idx),
                "te_m1": _extract_metric_row(rs_te, sh_r_idx),
                "te_gaia": _extract_metric_row(rs_tg, sh_r_idx),
                "te_ab": _extract_metric_row(rs_ta, sh_r_idx),
                "macro_avg_top1": 0.5 * (float(rs_ww["top1"][sh_r_idx]) + float(rs_te["top1"][sh_r_idx])),
            },
        },
        "joint_sweep": {
            "per_benchmark": {
                "ww_hc": joint_best_ww[1],
                "te_m1": joint_best_te[1],
            },
            "shared": {
                **joint_best_sh[1],
                "macro_avg_top1": 0.5 * (
                    float(joint_best_sh[1]["ww_hc"]["top1"]) + float(joint_best_sh[1]["te_m1"]["top1"])
                ),
            },
        },
    }


def _fmt_metrics(m: dict[str, Any]) -> str:
    return (
        f"T1={m['top1']*100:5.2f}%  T3={m['top3']*100:5.2f}%  T5={m['top5']*100:5.2f}%  "
        f"W1={m['w1']*100:5.2f}%  Ag1={m['agent1']*100:5.2f}%  MRR={m['mrr']*100:5.2f}% (n={m['n']})"
    )


def _fmt_hp(hp: dict[str, Any]) -> str:
    return f"pos={hp['position']} band=[{hp['c_begin']},{hp['c_end']}) attn={hp['layer_range']} gamma={hp['gamma']} w={hp['w']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    params = cfg["params"]
    n_components = int(params.get("n_components", 20))
    model_path = str(cfg["setup"]["model"]["content"]["model_path"])

    train_manifest = json.loads((args.out / "train_cache" / "manifest.json").read_text(encoding="utf-8"))
    rep_positions = list(train_manifest["rep_positions"])
    bands = band_bounds(n_components)

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"[soap-sweep] device={device}, n_components={n_components}, rep_positions={rep_positions}", flush=True)

    V_by_pos, ens_stats, svd_meta = fit_or_load_svd(args.out, rep_positions, n_components, bands, device)

    results: dict[str, Any] = {
        "backbone": "Qwen3.5-9B",
        "model_path": model_path,
        "svd_reference": svd_meta,
        "levels": {},
    }

    for level in ("L0_raw", "L4_keep_te"):
        lv_res = run_level_sweep(
            level=level,
            eval_cache_dir=args.out / "eval_cache",
            rep_positions=rep_positions,
            V_by_pos=V_by_pos,
            ens_stats=ens_stats,
            bands=bands,
            device=device,
        )
        results["levels"][level] = lv_res

        c2 = lv_res["canonical_2stage"]
        jt = lv_res["joint_sweep"]
        print(f"\n================ {level} ================", flush=True)
        print(f"[2-stage per-bench WW-HC] {_fmt_metrics(c2['per_benchmark']['ww_hc']['soap'])} | {_fmt_hp(c2['per_benchmark']['ww_hc']['hparams'])}")
        print(f"  (base gamma=0)          {_fmt_metrics(c2['per_benchmark']['ww_hc']['base'])}")
        print(f"[2-stage per-bench TE-M1] {_fmt_metrics(c2['per_benchmark']['te_m1']['soap'])} | {_fmt_hp(c2['per_benchmark']['te_m1']['hparams'])}")
        print(f"  (base gamma=0)          {_fmt_metrics(c2['per_benchmark']['te_m1']['base'])}")
        print(f"[2-stage SHARED]          {_fmt_hp(c2['shared']['hparams'])}")
        print(f"  WW-HC:                  {_fmt_metrics(c2['shared']['ww_hc'])}")
        print(f"  TE-M1:                  {_fmt_metrics(c2['shared']['te_m1'])}")
        print(f"[joint per-bench WW-HC]   {_fmt_metrics(jt['per_benchmark']['ww_hc']['ww_hc'])} | {_fmt_hp(jt['per_benchmark']['ww_hc']['hparams'])}")
        print(f"[joint per-bench TE-M1]   {_fmt_metrics(jt['per_benchmark']['te_m1']['te_m1'])} | {_fmt_hp(jt['per_benchmark']['te_m1']['hparams'])}")
        print(f"[joint SHARED]            {_fmt_hp(jt['shared']['hparams'])}")
        print(f"  WW-HC:                  {_fmt_metrics(jt['shared']['ww_hc'])}")
        print(f"  TE-M1:                  {_fmt_metrics(jt['shared']['te_m1'])}", flush=True)

    out_json = args.out / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.out / ".sweep.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z\n"), encoding="utf-8")
    print(f"\n[soap-sweep] wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
