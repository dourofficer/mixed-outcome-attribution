"""ActPRM locked 10-seed evaluation: sibling vs K=1 distillation beside D003 outcome-only scorers and step-label oracles.

Inputs
    --config   config.resolved.yaml: actprm_L27.npz, actprm_comparator train/val pseudo-labels
Outputs
    <out>/actprm_distill.json   10-seed locked test metrics (all, early, mixed_tasks, hard_p0_tasks) plus
                                validation label-free diagnostics (gated_min_edge_excess) for D003 baselines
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

from src.utils.outcome_core import EmbeddingDataset, StepTransformer, binary_auroc, build_subset_indices, eval_scores_all_and_early, set_seed
from src.utils.prefix_survival import label_free_diagnostics, score_traces, train_prefix_survival
from src.utils.run_config import load
from src.utils.step_mlp_scorers import StepLocalHazard, train_m1_stepmlp


def _log_softmax_np(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) / max(temp, 1e-6)
    m = float(np.max(z))
    return z - (m + float(np.log(np.sum(np.exp(z - m)))))


def _teacher_probs(raw_lp: np.ndarray, temp: float = 1.0) -> tuple[np.ndarray, float]:
    T = len(raw_lp)
    q = np.exp(_log_softmax_np(raw_lp, temp=temp))
    if T <= 1:
        return q, 1.0
    ent = -float(np.sum(q * np.log(np.maximum(q, 1e-12))))
    return q, max(0.05, 1.0 - ent / float(np.log(T)))


def _agg_stratified(runs: list[dict]) -> dict:
    out: dict = {}
    for subset in runs[0]:
        out[subset] = {"n": int(runs[0][subset]["n"])}
        for k in ("step1", "step1_pm1", "mrr", "auroc_1st", "auroc_all", "offset"):
            vals = [float(r[subset][k]) for r in runs if k in r[subset]]
            if vals:
                out[subset][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def _eval_stratified(ds: EmbeddingDataset, eval_idx: np.ndarray, scores: list[np.ndarray]) -> dict:
    fe = ds.first_error_step[eval_idx]
    lens = ds.lengths[eval_idx]
    ems = [ds.step_is_error[ds.offsets[i] : ds.offsets[i + 1]] for i in eval_idx]
    base = eval_scores_all_and_early(scores, fe, lens, ems)

    split_name = str(ds.split[eval_idx[0]])
    sp_idx = ds.get_indices(split_name)
    task_has_pass: dict[str, bool] = collections.defaultdict(bool)
    for i in sp_idx:
        if ds.outcome_y[i] == 1:
            task_has_pass[str(ds.task_id[i])] = True

    mix_pos = [k for k, i in enumerate(eval_idx) if task_has_pass[str(ds.task_id[i])]]
    hard_pos = [k for k, i in enumerate(eval_idx) if not task_has_pass[str(ds.task_id[i])]]
    out = dict(base)
    if mix_pos:
        out["mixed_tasks"] = eval_scores_all_and_early(
            [scores[k] for k in mix_pos], fe[mix_pos], lens[mix_pos], [ems[k] for k in mix_pos]
        )["all"]
    if hard_pos:
        out["hard_p0_tasks"] = eval_scores_all_and_early(
            [scores[k] for k in hard_pos], fe[hard_pos], lens[hard_pos], [ems[k] for k in hard_pos]
        )["all"]
    return out


def _build_student(arch: str, d_in: int, device: torch.device) -> nn.Module:
    if arch == "StepMLP":
        return StepLocalHazard(d_in, diff_only=False, d_hid=256, dropout=0.2).to(device)
    if arch == "StepBiTransformer":
        return StepTransformer(d_in, d_model=256, nhead=4, num_layers=2, dropout=0.2, causal=False, out_dim=1).to(device)
    raise ValueError(arch)


def _student_logits(model: nn.Module, arch: str, x: torch.Tensor, smask: torch.Tensor) -> torch.Tensor:
    return model(x, smask) if arch == "StepMLP" else model(x, smask)[:, 1:, 0]


def _train_student(
    ds: EmbeddingDataset,
    train_idx: np.ndarray,
    train_q: list[np.ndarray],
    train_w: np.ndarray,
    val_idx: np.ndarray,
    val_q: list[np.ndarray],
    eval_idx: np.ndarray,
    arch: str,
    seed: int,
    epochs: int,
) -> list[np.ndarray]:
    set_seed(seed)
    model = _build_student(arch, ds.d_in, ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    def make_q(pos: np.ndarray, q_list: list[np.ndarray], max_T: int) -> torch.Tensor:
        q = torch.zeros((len(pos), max_T), dtype=torch.float32, device=ds.device)
        for row, p in enumerate(pos):
            t = q_list[p]
            q[row, : len(t)] = torch.as_tensor(t, dtype=torch.float32, device=ds.device)
        return q

    best_val, best_state, bad = float("inf"), None, 0
    order = np.arange(len(train_idx))
    for _ep in range(epochs):
        model.train()
        rng.shuffle(order)
        for a in range(0, len(order), 64):
            pos = order[a : a + 64]
            bi = train_idx[pos]
            x, smask, _ = ds.make_padded_batch(bi)
            logits = _student_logits(model, arch, x, smask).masked_fill(~smask, -1e9)
            log_p = F.log_softmax(logits, dim=-1)
            q = make_q(pos, train_q, smask.shape[1])
            w = torch.as_tensor(train_w[pos], dtype=torch.float32, device=ds.device)
            ce = -(q * log_p * smask.float()).sum(dim=-1)
            loss = (ce * w).sum() / w.sum().clamp(min=1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vsum, vn = 0.0, 0
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                pos = np.arange(a, min(a + 128, len(val_idx)))
                bi = val_idx[pos]
                x, smask, _ = ds.make_padded_batch(bi)
                logits = _student_logits(model, arch, x, smask).masked_fill(~smask, -1e9)
                log_p = F.log_softmax(logits, dim=-1)
                q = make_q(pos, val_q, smask.shape[1])
                vsum += float((-(q * log_p * smask.float()).sum(dim=-1)).sum().item())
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
    scores = []
    with torch.no_grad():
        for a in range(0, len(eval_idx), 128):
            bi = eval_idx[a : a + 128]
            x, smask, lens = ds.make_padded_batch(bi)
            logits = _student_logits(model, arch, x, smask).cpu().numpy()
            for b, L in enumerate(lens.cpu().numpy()):
                scores.append(logits[b, :L].astype(np.float64))
    return scores


def _load_jsonl_lps(path: Path) -> dict[str, np.ndarray]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = np.asarray(r["logprobs"], dtype=np.float64)
    return out


def _train_value_probe_reldrop(ds: EmbeddingDataset, task_groups: dict[str, list[int]], val_idx: np.ndarray, eval_idx: np.ndarray, seed: int, epochs: int) -> tuple[list[np.ndarray], dict[str, float]]:
    """Exact C001/D003 per-step value probe (relative drop readout) + label-free val diagnostics."""
    set_seed(seed)
    model = nn.Sequential(
        nn.Linear(ds.d_in, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, 1),
    ).to(ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    from src.utils.outcome_core import iter_task_batches

    best_val, best_state, bad = float("inf"), None, 0
    for _ep in range(epochs):
        model.train()
        for batch_i, _ in iter_task_batches(task_groups, max_traces_per_batch=64, rng=rng):
            x, smask, _ = ds.make_padded_batch(batch_i)
            logits = model(x).squeeze(-1)
            y = torch.as_tensor(ds.outcome_y[batch_i], dtype=torch.float32, device=ds.device)
            y_exp = y[:, None].expand_as(logits[:, 1:])
            sbce = F.binary_cross_entropy_with_logits(logits[:, 1:], y_exp, reduction="none")
            tbce = (sbce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
            v0_bce = F.binary_cross_entropy_with_logits(logits[:, 0], y, reduction="mean")
            loss = tbce.mean() + 0.25 * v0_bce
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        vsum, vn = 0.0, 0
        with torch.no_grad():
            for a in range(0, len(val_idx), 128):
                bi = val_idx[a : a + 128]
                x, smask, _ = ds.make_padded_batch(bi)
                logits = model(x).squeeze(-1)
                y = torch.as_tensor(ds.outcome_y[bi], dtype=torch.float32, device=ds.device)
                sbce = F.binary_cross_entropy_with_logits(logits[:, 1:], y[:, None].expand_as(logits[:, 1:]), reduction="none")
                tbce = (sbce * smask.float()).sum(dim=1) / smask.float().sum(dim=1).clamp(min=1)
                vsum += float(tbce.sum().item())
                vn += len(bi)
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

    def score_idx(idxs: np.ndarray):
        reldrops, vals = [], []
        with torch.no_grad():
            for a in range(0, len(idxs), 128):
                bi = idxs[a : a + 128]
                x, _, lens = ds.make_padded_batch(bi)
                p = torch.sigmoid(model(x).squeeze(-1)).double().cpu().numpy()
                for b, L in enumerate(lens.cpu().numpy()):
                    v = p[b, : L + 1]
                    rd = (v[:-1] - v[1:]) / np.maximum(v[:-1], 0.05)
                    reldrops.append(rd)
                    vals.append(v[1:])
        return reldrops, vals

    val_rd, val_v = score_idx(val_idx)
    diag = label_free_diagnostics({"reldrop": val_rd, "value": val_v}, ds.outcome_y[val_idx], readouts=("reldrop",))
    ev_rd, _ = score_idx(eval_idx)
    return ev_rd, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    params = cfg["params"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ds = EmbeddingDataset(Path(params["embedding"]), device)
    cmp_dir = Path(params["comparator_dir"])
    seeds = [0, 1] if args.smoke else [int(s) for s in params["test_seeds"]]
    epochs = 5 if args.smoke else int(params["epochs"])

    val_all_idx = ds.get_indices("val")
    test_eval_idx = np.array(
        [i for i in ds.get_indices("test") if ds.outcome_y[i] == 0 and ds.first_error_step[i] >= 0], dtype=np.int64
    )
    train_groups: dict[str, list[int]] = collections.defaultdict(list)
    for i in ds.get_indices("train_mc"):
        train_groups[str(ds.task_id[i])].append(int(i))
    train_groups = dict(train_groups)

    results: dict = {"seeds": seeds, "n_test_eval": int(len(test_eval_idx)), "runs": {}, "d003_val_diagnostics": {}}

    # ---- 1. D003 Outcome-Only Baselines ----
    val_diags_v, runs_v = [], []
    for sd in seeds:
        sc, diag = _train_value_probe_reldrop(ds, train_groups, val_all_idx, test_eval_idx, seed=sd, epochs=epochs)
        runs_v.append(_eval_stratified(ds, test_eval_idx, sc))
        val_diags_v.append(diag)
    results["runs"]["d003_c001_value_reldrop"] = _agg_stratified(runs_v)
    results["d003_val_diagnostics"]["c001_value_reldrop"] = {
        k: float(np.mean([d[k] for d in val_diags_v])) for k in val_diags_v[0]
    }
    a = results["runs"]["d003_c001_value_reldrop"]["all"]["step1"]
    e = results["runs"]["d003_c001_value_reldrop"]["early"]["step1"]
    print(f"[test] d003_c001_value_reldrop                      all={a['mean']:.3f}±{a['std']:.3f} early={e['mean']:.3f}±{e['std']:.3f}", flush=True)

    val_diags_f, runs_f = [], []
    for sd in seeds:
        model, _ = train_prefix_survival(
            ds,
            train_groups,
            val_all_idx,
            factorised=True,
            gamma=0.2,
            use_prior=True,
            pair="none",
            seed=sd,
            epochs=epochs,
            anchor_prompt=True,
            balance_outcomes=True,
            lam_sparse=0.05,
        )
        v_sc = score_traces(model, ds, val_all_idx)
        val_diags_f.append(label_free_diagnostics(v_sc, ds.outcome_y[val_all_idx], readouts=("posterior",)))
        t_sc = score_traces(model, ds, test_eval_idx)
        runs_f.append(_eval_stratified(ds, test_eval_idx, t_sc["posterior"]))
    results["runs"]["d003_factv2_g0.2_bal"] = _agg_stratified(runs_f)
    results["d003_val_diagnostics"]["factv2_g0.2_bal"] = {
        k: float(np.mean([d[k] for d in val_diags_f])) for k in val_diags_f[0]
    }
    a = results["runs"]["d003_factv2_g0.2_bal"]["all"]["step1"]
    e = results["runs"]["d003_factv2_g0.2_bal"]["early"]["step1"]
    print(f"[test] d003_factv2_g0.2_bal                         all={a['mean']:.3f}±{a['std']:.3f} early={e['mean']:.3f}±{e['std']:.3f}", flush=True)

    # Label-free gated_min_edge_excess pick between the two D003 scorers
    def edge_excess(d: dict, rkey: str) -> float:
        u = d["uniform_first"]
        return max(0.0, d[f"{rkey}_first"] - u) + max(0.0, d[f"{rkey}_last"] - u)

    cands_d003 = [
        ("c001_value_reldrop", results["d003_val_diagnostics"]["c001_value_reldrop"]["terminal_auroc"], edge_excess(results["d003_val_diagnostics"]["c001_value_reldrop"], "reldrop")),
        ("factv2_g0.2_bal", results["d003_val_diagnostics"]["factv2_g0.2_bal"]["terminal_auroc"], edge_excess(results["d003_val_diagnostics"]["factv2_g0.2_bal"], "posterior")),
    ]
    best_auc = max(c[1] for c in cands_d003)
    passing = [c for c in cands_d003 if c[1] >= best_auc - 0.02]
    pick = min(passing, key=lambda c: c[2])[0]
    results["d003_gated_min_edge_excess_pick"] = {"pick": pick, "candidates": [{"name": c[0], "terminal_auroc": c[1], "edge_excess": c[2]} for c in cands_d003]}
    print(f"[val]  d003 gated_min_edge_excess pick: {pick} ({cands_d003})", flush=True)

    # ---- 2. Distilled Students (k1_single vs sibling1) ----
    for tlabel, fname in [("k1_single", "single_direct.jsonl"), ("sibling1", "sibling1_direct.jsonl")]:
        tr_map = _load_jsonl_lps(cmp_dir / "train" / fname)
        va_map = _load_jsonl_lps(cmp_dir / "val" / fname)
        for rec in params["test_recipes"]:
            arch, cw = rec["arch"], bool(rec["conf_weight"])
            tag = f"{tlabel}__{arch}__T1_soft{'_cw' if cw else ''}"
            tr_idx, tr_q, tr_w = [], [], []
            for i in ds.get_indices("train_mc"):
                tid = str(ds.ids[i])
                if tid in tr_map:
                    q, conf = _teacher_probs(tr_map[tid], temp=1.0)
                    tr_idx.append(int(i))
                    tr_q.append(q)
                    tr_w.append(conf if cw else 1.0)
            va_idx, va_q = [], []
            for i in val_all_idx:
                tid = str(ds.ids[i])
                if tid in va_map:
                    q, _ = _teacher_probs(va_map[tid], temp=1.0)
                    va_idx.append(int(i))
                    va_q.append(q)
            tr_idx_a, tr_w_a, va_idx_a = np.array(tr_idx, dtype=np.int64), np.array(tr_w, dtype=np.float64), np.array(va_idx, dtype=np.int64)
            seed_runs = []
            for sd in seeds:
                sc = _train_student(ds, tr_idx_a, tr_q, tr_w_a, va_idx_a, va_q, test_eval_idx, arch=arch, seed=sd, epochs=epochs)
                seed_runs.append(_eval_stratified(ds, test_eval_idx, sc))
            agg = _agg_stratified(seed_runs)
            agg["n_train"] = int(len(tr_idx_a))
            results["runs"][tag] = agg
            a, e, auc, off = agg["all"]["step1"], agg["early"]["step1"], agg["all"]["auroc_1st"], agg["all"]["offset"]
            print(f"[test] {tag:44s} all={a['mean']:.3f}±{a['std']:.3f} early={e['mean']:.3f}±{e['std']:.3f} auc={auc['mean']:.3f} off={off['mean']:+.2f}", flush=True)

    # ---- 3. Step-Label Oracles ----
    mixed_ids = set(_load_jsonl_lps(cmp_dir / "train" / "single_direct.jsonl").keys())
    for arch in ("StepMLP", "StepBiTransformer"):
        for otag, sub in [(f"oracle_mixed__{arch}", mixed_ids), (f"oracle_all__{arch}", None)]:
            tr_idx, tr_q = [], []
            for i in ds.get_indices("train_mc"):
                if ds.outcome_y[i] != 0 or ds.first_error_step[i] < 0:
                    continue
                if sub is not None and str(ds.ids[i]) not in sub:
                    continue
                oh = np.zeros(int(ds.lengths[i]), dtype=np.float64)
                oh[int(ds.first_error_step[i])] = 1.0
                tr_idx.append(int(i))
                tr_q.append(oh)
            va_idx, va_q = [], []
            for i in val_all_idx:
                if ds.outcome_y[i] == 0 and ds.first_error_step[i] >= 0:
                    oh = np.zeros(int(ds.lengths[i]), dtype=np.float64)
                    oh[int(ds.first_error_step[i])] = 1.0
                    va_idx.append(int(i))
                    va_q.append(oh)
            tr_idx_a = np.array(tr_idx, dtype=np.int64)
            va_idx_a = np.array(va_idx, dtype=np.int64)
            tr_w_a = np.ones(len(tr_idx_a), dtype=np.float64)
            seed_runs = []
            for sd in seeds:
                sc = _train_student(ds, tr_idx_a, tr_q, tr_w_a, va_idx_a, va_q, test_eval_idx, arch=arch, seed=sd, epochs=epochs)
                seed_runs.append(_eval_stratified(ds, test_eval_idx, sc))
            agg = _agg_stratified(seed_runs)
            agg["n_train"] = int(len(tr_idx_a))
            results["runs"][otag] = agg
            a, e, auc, off = agg["all"]["step1"], agg["early"]["step1"], agg["all"]["auroc_1st"], agg["all"]["offset"]
            print(f"[test] {otag:44s} all={a['mean']:.3f}±{a['std']:.3f} early={e['mean']:.3f}±{e['std']:.3f} auc={auc['mean']:.3f} off={off['mean']:+.2f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "actprm_distill.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
