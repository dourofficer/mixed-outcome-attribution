"""Gate 1a: zero-LLM embedding sibling divergence on mixed-task validation failures.

Inputs
    --config   config.resolved.yaml: dataset setups and params.embeddings (cached Layer-27 .npz files)
Outputs
    <out>/emb_sibling_div_val.json   per-dataset validation Step@1, Step@1+-1, MRR, AUROC and offset
                                     for same-task sibling divergence (step & transition similarity,
                                     neg_sim / drop / change-point readouts) vs global passing reference
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.run_config import load


def _l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def changepoint_scores(support: np.ndarray) -> np.ndarray:
    """Two-regime change-point score: earliest shift from high support (u < t) to low support (u >= t).

    Given a per-step support curve s_1..s_T (higher = more supported by passing siblings), center by its
    trajectory mean so c_u = s_u - mean(s). Then S(t) = sum_{u < t} c_u - sum_{u >= t} c_u = 2 * sum_{u < t} c_u
    peaks at the earliest step where support drops below the trace average and stays low.
    """
    s = np.asarray(support, dtype=np.float64)
    T = len(s)
    if T <= 1:
        return np.zeros(T, dtype=np.float64)
    c = s - float(np.mean(s))
    # S(t) = sum_{u < t} c_u - sum_{u >= t} c_u
    prefix = np.concatenate([[0.0], np.cumsum(c[:-1])])
    suffix = np.cumsum(c[::-1])[::-1]
    return prefix - suffix


def drop_scores(support: np.ndarray) -> np.ndarray:
    """Sharpest step-to-step drop in sibling support (s_{t-1} - s_t, with s_0 = max(s))."""
    s = np.asarray(support, dtype=np.float64)
    T = len(s)
    if T <= 1:
        return np.zeros(T, dtype=np.float64)
    prev = np.concatenate([[float(np.max(s))], s[:-1]])
    return prev - s


def aligned_sibling_support(fail_emb: np.ndarray, sib_embs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Compute per-step support curves for one failed trace against passing siblings on the same task."""
    f = _l2_norm(fail_emb.astype(np.float32))
    # 1. Pool all passing sibling steps on this task: max cosine sim at each failed step
    all_pos = _l2_norm(np.concatenate(sib_embs, axis=0).astype(np.float32))
    sim_all = f @ all_pos.T  # [T_f, sum T_p]
    max_sim = sim_all.max(axis=1).astype(np.float64)

    # 2. Pick the single closest passing sibling by mean max-step similarity, then align monotonically
    best_sib_sim = None
    best_mean = -1e9
    for se in sib_embs:
        p = _l2_norm(se.astype(np.float32))
        mat = f @ p.T  # [T_f, T_p]
        m = float(mat.max(axis=1).mean())
        if m > best_mean:
            best_mean = m
            best_sib_sim = mat
    closest_max = best_sib_sim.max(axis=1).astype(np.float64)

    # 3. Position-matched similarity against closest passing sibling (proportional step index)
    Tf, Tp = best_sib_sim.shape
    pos_idx = np.clip(np.round(np.linspace(0, Tp - 1, Tf)).astype(int), 0, Tp - 1)
    pos_sim = best_sib_sim[np.arange(Tf), pos_idx].astype(np.float64)

    return {
        "pool_max": max_sim,
        "closest_max": closest_max,
        "closest_pos": pos_sim,
    }


def step_deltas(prompt_emb: np.ndarray, step_emb: np.ndarray) -> np.ndarray:
    """Per-step representation transitions h_t - h_{t-1}, with h_0 = prompt_emb."""
    prev = np.vstack([prompt_emb[None, :], step_emb[:-1]])
    return step_emb - prev


def run_dataset(emb_path: Path, split: str, smoke: bool, seed: int) -> dict:
    z = np.load(emb_path, allow_pickle=False)
    splits = z["split"]
    task_ids = z["task_id"]
    outcome_y = z["outcome_y"]
    first_err = z["first_error_step"]
    lengths = z["lengths"]
    offsets = z["offsets"]
    step_is_err = z["step_is_error"]
    prompt_emb = z["prompt_emb"].astype(np.float32)
    step_emb = z["step_emb"].astype(np.float32)

    # Standardize on train_mc (matching outcome_core.py, no leakage)
    tr_idx = np.where(splits == "train_mc")[0]
    tr_step_idx = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in tr_idx])
    mean = step_emb[tr_step_idx].mean(axis=0, keepdims=True)
    std = np.maximum(step_emb[tr_step_idx].std(axis=0, keepdims=True), 1e-3)
    prompt_emb = (prompt_emb - mean) / std
    step_emb = (step_emb - mean) / std

    # Build a global passing step bank from train_mc passing traces (for global OOD control)
    rng = np.random.default_rng(seed)
    tr_pass = [i for i in tr_idx if outcome_y[i] == 1]
    bank_steps = np.concatenate([step_emb[offsets[i] : offsets[i + 1]] for i in tr_pass], axis=0)
    if len(bank_steps) > 4000:
        bank_steps = bank_steps[rng.choice(len(bank_steps), size=4000, replace=False)]
    bank_steps = _l2_norm(bank_steps)

    # Group split traces by task
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i in np.where(splits == split)[0]:
        by_task[str(task_ids[i])].append(int(i))

    eval_items = []
    for tid in sorted(by_task):
        idxs = by_task[tid]
        pos = [i for i in idxs if outcome_y[i] == 1]
        neg = [i for i in idxs if outcome_y[i] == 0 and first_err[i] >= 0]
        if not pos or not neg:
            continue
        for ni in neg:
            eval_items.append((ni, pos))
    if smoke:
        eval_items = eval_items[:40]

    methods: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    fes, lens, ems, n_pos_list = [], [], [], []
    for ni, pos_idxs in eval_items:
        f_steps = step_emb[offsets[ni] : offsets[ni + 1]]
        f_deltas = step_deltas(prompt_emb[ni], f_steps)
        p_steps_list = [step_emb[offsets[pi] : offsets[pi + 1]] for pi in pos_idxs]
        p_deltas_list = [step_deltas(prompt_emb[pi], step_emb[offsets[pi] : offsets[pi + 1]]) for pi in pos_idxs]

        # Same-task sibling support on states and on transitions
        sup_state = aligned_sibling_support(f_steps, p_steps_list)
        sup_delta = aligned_sibling_support(f_deltas, p_deltas_list)

        for tag, sup in [
            ("state_pool", sup_state["pool_max"]),
            ("state_closest", sup_state["closest_max"]),
            ("state_pos", sup_state["closest_pos"]),
            ("delta_pool", sup_delta["pool_max"]),
            ("delta_closest", sup_delta["closest_max"]),
        ]:
            methods[f"{tag}__neg_sim"].append(-sup)
            methods[f"{tag}__drop"].append(drop_scores(sup))
            methods[f"{tag}__changepoint"].append(changepoint_scores(sup))

        # Global passing-bank control (no same-task siblings)
        g_sim = (_l2_norm(f_steps) @ bank_steps.T).max(axis=1).astype(np.float64)
        methods["global_pass__neg_sim"].append(-g_sim)
        methods["global_pass__drop"].append(drop_scores(g_sim))
        methods["global_pass__changepoint"].append(changepoint_scores(g_sim))

        fes.append(int(first_err[ni]))
        lens.append(int(lengths[ni]))
        ems.append(step_is_err[offsets[ni] : offsets[ni + 1]].copy())
        n_pos_list.append(len(pos_idxs))

    fe_arr = np.array(fes, dtype=np.int64)
    len_arr = np.array(lens, dtype=np.int64)
    npos_arr = np.array(n_pos_list, dtype=np.int64)

    results = {}
    for mname, sc_list in sorted(methods.items()):
        res = eval_scores_all_and_early(sc_list, fe_arr, len_arr, ems)
        # Stratify by sibling count m_i = 1 vs m_i >= 3
        strat = {}
        for label, mask in [("m_eq_1", npos_arr == 1), ("m_ge_3", npos_arr >= 3)]:
            idx = np.where(mask)[0]
            if len(idx) > 0:
                strat[label] = eval_scores_all_and_early(
                    [sc_list[k] for k in idx], fe_arr[idx], len_arr[idx], [ems[k] for k in idx]
                )
        results[mname] = {"overall": res, "by_n_pos": strat}

    return {
        "n_eval_mixed_fail": len(eval_items),
        "n_m_eq_1": int((npos_arr == 1).sum()),
        "n_m_ge_3": int((npos_arr >= 3).sum()),
        "methods": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    params = cfg["params"]
    summary = {}
    for emb in params["embeddings"]:
        ep = Path(emb)
        name = ep.stem.split("_")[0]
        res = run_dataset(ep, params["eval_split"], args.smoke, int(params["seed"]))
        summary[name] = res
        print(f"=== {name} ({params['eval_split']}, n={res['n_eval_mixed_fail']}) ===")
        for mname, mres in res["methods"].items():
            a = mres["overall"]["all"]
            e = mres["overall"]["early"]
            print(
                f"  {mname:28s} all={a['step1']:.3f} early={e['step1']:.3f} "
                f"auroc={a['auroc_1st']:.3f} off={a['offset']:+.2f}"
            )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "emb_sibling_div_val.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
