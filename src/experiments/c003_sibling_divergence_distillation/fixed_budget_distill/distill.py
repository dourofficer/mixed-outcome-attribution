"""Locked 10-seed fair fixed-budget distillation comparison on PRM800K and ActPRM.

Compares matched-budget k1_single (all fails + true K=1 rollout budgets) vs hybrid (sibling1 on mixed tasks
+ k1_single on p_hat=0 tasks) vs mixed-only baselines on the exact same locked test sets.

Inputs
    --config    config.resolved.yaml
    --out       output directory containing actprm_k1_extra_L27.npz and pseudolabels/
Outputs
    <out>/fixed_budget_distill.json   10-seed locked test metrics (all, early, mixed_tasks, hard_p0_tasks)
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
from src.utils.run_config import load
from src.utils.step_mlp_scorers import StepLocalHazard


class CombinedEmbeddingDataset:
    """EmbeddingDataset with optional appended extra K=1 npz standardized using base train_mc statistics."""

    def __init__(self, base_npz: Path, device: torch.device, extra_npz: Path | None = None):
        z = np.load(base_npz, allow_pickle=False)
        self.device = device
        self.ids = z["ids"]
        self.task_id = z["task_id"]
        self.split = z["split"]
        self.lengths = z["lengths"].astype(np.int32)
        self.offsets = z["offsets"].astype(np.int64)
        self.outcome_y = z["outcome_y"].astype(np.int64)
        self.first_error_step = z["first_error_step"].astype(np.int64)
        self.step_is_error = z["step_is_error"].astype(np.int8)

        p_raw = z["prompt_emb"].astype(np.float32)
        s_raw = z["step_emb"].astype(np.float32)
        tr_idx = np.where(self.split == "train_mc")[0]
        step_tr_idx = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in tr_idx])
        mean = s_raw[step_tr_idx].mean(axis=0, keepdims=True)
        std = np.maximum(s_raw[step_tr_idx].std(axis=0, keepdims=True), 1e-3)

        p_norm = (p_raw - mean) / std
        s_norm = (s_raw - mean) / std

        if extra_npz is not None:
            ze = np.load(extra_npz, allow_pickle=False)
            pe_norm = (ze["prompt_emb"].astype(np.float32) - mean) / std
            se_norm = (ze["step_emb"].astype(np.float32) - mean) / std
            off_shift = int(self.offsets[-1])
            e_off = ze["offsets"].astype(np.int64) + off_shift

            self.ids = np.concatenate([self.ids, ze["ids"]])
            self.task_id = np.concatenate([self.task_id, ze["task_id"]])
            self.split = np.concatenate([self.split, ze["split"]])
            self.lengths = np.concatenate([self.lengths, ze["lengths"].astype(np.int32)])
            self.offsets = np.concatenate([self.offsets[:-1], e_off])
            self.outcome_y = np.concatenate([self.outcome_y, ze["outcome_y"].astype(np.int64)])
            self.first_error_step = np.concatenate([self.first_error_step, ze["first_error_step"].astype(np.int64)])
            self.step_is_error = np.concatenate([self.step_is_error, ze["step_is_error"].astype(np.int8)])
            p_norm = np.concatenate([p_norm, pe_norm], axis=0)
            s_norm = np.concatenate([s_norm, se_norm], axis=0)

        self.d_in = int(p_norm.shape[1])
        self.prompt_emb = torch.from_numpy(p_norm).to(device=device, dtype=torch.float16)
        self.step_emb = torch.from_numpy(s_norm).to(device=device, dtype=torch.float16)
        self.id_to_idx = {str(s): i for i, s in enumerate(self.ids)}

    def get_indices(self, split_name: str) -> np.ndarray:
        return np.where(self.split == split_name)[0]

    def make_padded_batch(self, indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(indices)
        lens = self.lengths[indices]
        max_T = int(lens.max())
        x = torch.zeros((B, max_T + 1, self.d_in), dtype=torch.float32, device=self.device)
        smask = torch.zeros((B, max_T), dtype=torch.bool, device=self.device)
        idx_t = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        x[:, 0, :] = self.prompt_emb[idx_t].float()
        for b, i in enumerate(indices):
            off0 = int(self.offsets[i])
            L = int(self.lengths[i])
            x[b, 1 : 1 + L, :] = self.step_emb[off0 : off0 + L].float()
            smask[b, :L] = True
        return x, smask, torch.as_tensor(lens, dtype=torch.long, device=self.device)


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


def _load_lps(path: Path, sibling: bool = False) -> dict[str, np.ndarray]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if sibling and "sibling_logprobs" in r:
                out[r["id"]] = np.asarray(r["sibling_logprobs"][0], dtype=np.float64)
            else:
                out[r["id"]] = np.asarray(r["logprobs"], dtype=np.float64)
    return out


def _agg_stratified(runs: list[dict]) -> dict:
    out: dict = {}
    for subset in runs[0]:
        out[subset] = {"n": int(runs[0][subset]["n"])}
        for k in ("step1", "step1_pm1", "mrr", "auroc_1st", "auroc_all", "offset"):
            vals = [float(r[subset][k]) for r in runs if k in r[subset]]
            if vals:
                out[subset][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def _eval_stratified(ds: CombinedEmbeddingDataset, eval_idx: np.ndarray, scores: list[np.ndarray]) -> dict:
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
    ds: CombinedEmbeddingDataset,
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


def _build_targets_from_map(
    ds: CombinedEmbeddingDataset,
    id_to_lp: dict[str, np.ndarray],
    conf_weight: bool,
    extra_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    idxs, qs, ws = [], [], []
    for sid in sorted(id_to_lp):
        if sid not in ds.id_to_idx:
            continue
        i = ds.id_to_idx[sid]
        lp = id_to_lp[sid]
        if len(lp) != int(ds.lengths[i]):
            raise ValueError(f"{sid}: len mismatch")
        q, conf = _teacher_probs(lp, temp=1.0)
        w = (conf if conf_weight else 1.0) * (extra_weights.get(sid, 1.0) if extra_weights else 1.0)
        idxs.append(i)
        qs.append(q)
        ws.append(w)
    return np.asarray(idxs, dtype=np.int64), qs, np.asarray(ws, dtype=np.float64)


def run_prm800k(cfg: dict, out: Path, device: torch.device, seeds: list[int], epochs: int, smoke: bool) -> dict:
    params = cfg["params"]
    pc = params["prm800k"]
    ds = CombinedEmbeddingDataset(Path(pc["embedding"]), device)
    test_eval_idx = np.array(
        [i for i in ds.get_indices("test") if ds.outcome_y[i] == 0 and ds.first_error_step[i] >= 0], dtype=np.int64
    )

    tr_all_s = _load_lps(out / "pseudolabels" / "prm800k" / "train_all_single_direct.jsonl", sibling=False)
    va_all_s = _load_lps(out / "pseudolabels" / "prm800k" / "val_all_single_direct.jsonl", sibling=False)
    tr_mix_s = _load_lps(Path(pc["mixed_train_single"]), sibling=False)
    tr_mix_sib = _load_lps(Path(pc["mixed_train_sibling"]), sibling=True)
    va_mix_s = _load_lps(Path(pc["mixed_val_single"]), sibling=False)
    va_mix_sib = _load_lps(Path(pc["mixed_val_sibling"]), sibling=True)

    tr_hybrid = dict(tr_all_s)
    tr_hybrid.update(tr_mix_sib)
    va_hybrid = dict(va_all_s)
    va_hybrid.update(va_mix_sib)
    mix_tr_ids = set(tr_mix_sib.keys())

    # Sub-budget fixed 1,500 rollouts on PRM800K: 1500x1 vs ~270 tasks x all rollouts (=1500 rollouts)
    rng = np.random.default_rng(int(params["budget_seed"]))
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i in ds.get_indices("train_mc"):
        by_task[str(ds.task_id[i])].append(int(i))
    all_tasks = sorted(by_task)

    # 1500x1: 1 random rollout per task across all 1,500 tasks -> keep failed ones present in tr_all_s
    k1_1500_ids = set()
    for tid in all_tasks:
        pick_i = int(rng.choice(sorted(by_task[tid])))
        sid = str(ds.ids[pick_i])
        if ds.outcome_y[pick_i] == 0 and sid in tr_all_s:
            k1_1500_ids.add(sid)

    # ~270 tasks x all rollouts summing to 1,500 total rollouts
    shuf_tasks = list(all_tasks)
    rng.shuffle(shuf_tasks)
    b1500_k_ids = set()
    b1500_rollouts = 0
    b1500_tasks = 0
    for tid in shuf_tasks:
        t_idxs = by_task[tid]
        if b1500_rollouts + len(t_idxs) > 1500 and b1500_rollouts > 0:
            break
        b1500_rollouts += len(t_idxs)
        b1500_tasks += 1
        for i in t_idxs:
            sid = str(ds.ids[i])
            if ds.outcome_y[i] == 0 and sid in tr_all_s:
                b1500_k_ids.add(sid)

    regimes = [
        ("k1_single_mixed", tr_mix_s, va_mix_s, None),
        ("sibling1_mixed", tr_mix_sib, va_mix_sib, None),
        ("k1_single_all", tr_all_s, va_all_s, None),
        ("hybrid_all_w1", tr_hybrid, va_hybrid, None),
        ("hybrid_all_w2", tr_hybrid, va_hybrid, {k: 2.0 for k in mix_tr_ids}),
        ("budget1500_k1_1500x1", {k: tr_all_s[k] for k in k1_1500_ids}, va_all_s, None),
        ("budget1500_hybrid_w1", {k: tr_hybrid[k] for k in b1500_k_ids}, va_hybrid, None),
        ("budget1500_hybrid_w2", {k: tr_hybrid[k] for k in b1500_k_ids}, va_hybrid, {k: 2.0 for k in b1500_k_ids & mix_tr_ids}),
    ]
    if smoke:
        regimes = [r for r in regimes if r[1] and r[2]]

    res: dict = {
        "n_test_eval": int(len(test_eval_idx)),
        "budget1500_meta": {
            "k1_rollouts": len(all_tasks),
            "k1_fails": len(k1_1500_ids),
            "k_multi_tasks": b1500_tasks,
            "k_multi_rollouts": b1500_rollouts,
            "k_multi_fails": len(b1500_k_ids),
            "k_multi_mixed_fails": len(b1500_k_ids & mix_tr_ids),
        },
        "runs": {},
    }

    for rname, tr_map, va_map, extra_w in regimes:
        if not tr_map or not va_map:
            continue
        for rec in params["recipes"]:
            arch, cw = rec["arch"], bool(rec["conf_weight"])
            tag = f"{rname}__{arch}__T1_soft{'_cw' if cw else ''}"
            tr_idx, tr_q, tr_w = _build_targets_from_map(ds, tr_map, conf_weight=cw, extra_weights=extra_w)
            va_idx, va_q, _ = _build_targets_from_map(ds, va_map, conf_weight=False, extra_weights=None)
            seed_runs = []
            for sd in seeds:
                sc = _train_student(ds, tr_idx, tr_q, tr_w, va_idx, va_q, test_eval_idx, arch=arch, seed=sd, epochs=epochs)
                seed_runs.append(_eval_stratified(ds, test_eval_idx, sc))
            agg = _agg_stratified(seed_runs)
            agg["n_train"] = int(len(tr_idx))
            agg["n_mixed_in_train"] = int(len(set(tr_map.keys()) & mix_tr_ids))
            res["runs"][tag] = agg
            a, e, auc, off = agg["all"]["step1"], agg["early"]["step1"], agg["all"]["auroc_1st"], agg["all"]["offset"]
            print(
                f"[PRM800K] {tag:56s} n={len(tr_idx):5d} all={a['mean']:.3f}±{a['std']:.3f} "
                f"early={e['mean']:.3f}±{e['std']:.3f} auc={auc['mean']:.3f} off={off['mean']:+.2f}",
                flush=True,
            )
    return res


def run_actprm(cfg: dict, out: Path, device: torch.device, seeds: list[int], epochs: int, smoke: bool) -> dict:
    params = cfg["params"]
    ac = params["actprm"]
    ds = CombinedEmbeddingDataset(Path(ac["embedding"]), device, extra_npz=out / "actprm_k1_extra_L27.npz")
    test_eval_idx = np.array(
        [i for i in ds.get_indices("test") if ds.outcome_y[i] == 0 and ds.first_error_step[i] >= 0], dtype=np.int64
    )

    tr_all_s = _load_lps(out / "pseudolabels" / "actprm" / "train_all_single_direct.jsonl", sibling=False)
    va_all_s = _load_lps(out / "pseudolabels" / "actprm" / "val_all_single_direct.jsonl", sibling=False)
    tr_k1_extra = _load_lps(out / "pseudolabels" / "actprm" / "k1_extra_single_direct.jsonl", sibling=False)
    tr_mix_s = _load_lps(Path(ac["mixed_train_single"]), sibling=False)
    tr_mix_sib = _load_lps(Path(ac["mixed_train_sibling"]), sibling=True)
    va_mix_s = _load_lps(Path(ac["mixed_val_single"]), sibling=False)
    va_mix_sib = _load_lps(Path(ac["mixed_val_sibling"]), sibling=True)

    tr_hybrid = dict(tr_all_s)
    tr_hybrid.update(tr_mix_sib)
    va_hybrid = dict(va_all_s)
    va_hybrid.update(va_mix_sib)
    mix_tr_ids = set(tr_mix_sib.keys())

    # True fixed 24,000-rollout K=1 dataset: 1 random rollout per task from the 12,000 original train_mc tasks
    # + 1 rollout per task from the 12,000 extra disjoint tasks (= 24,000 tasks x K=1 = 24,000 rollouts).
    rng = np.random.default_rng(int(params["budget_seed"]))
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i in ds.get_indices("train_mc"):
        by_task[str(ds.task_id[i])].append(int(i))
    tr_24kx1: dict[str, np.ndarray] = dict(tr_k1_extra)
    orig_k1_fails = 0
    for tid in sorted(by_task):
        pick_i = int(rng.choice(sorted(by_task[tid])))
        sid = str(ds.ids[pick_i])
        if ds.outcome_y[pick_i] == 0 and sid in tr_all_s:
            tr_24kx1[sid] = tr_all_s[sid]
            orig_k1_fails += 1

    regimes = [
        ("k1_single_mixed", tr_mix_s, va_mix_s, None),
        ("sibling1_mixed", tr_mix_sib, va_mix_sib, None),
        ("k1_single_12kx2_all", tr_all_s, va_all_s, None),
        ("k1_single_24kx1", tr_24kx1, va_all_s, None),
        ("hybrid_12kx2_w1", tr_hybrid, va_hybrid, None),
        ("hybrid_12kx2_w2", tr_hybrid, va_hybrid, {k: 2.0 for k in mix_tr_ids}),
        ("hybrid_12kx2_w4", tr_hybrid, va_hybrid, {k: 4.0 for k in mix_tr_ids}),
    ]

    res: dict = {
        "n_test_eval": int(len(test_eval_idx)),
        "budget24k_meta": {
            "orig_12k_k1_fails": orig_k1_fails,
            "extra_12k_k1_fails": len(tr_k1_extra),
            "total_24kx1_fails": len(tr_24kx1),
            "total_12kx2_fails": len(tr_all_s),
            "mixed_12kx2_fails": len(mix_tr_ids),
        },
        "runs": {},
    }

    for rname, tr_map, va_map, extra_w in regimes:
        if not tr_map or not va_map:
            continue
        for rec in params["recipes"]:
            arch, cw = rec["arch"], bool(rec["conf_weight"])
            tag = f"{rname}__{arch}__T1_soft{'_cw' if cw else ''}"
            tr_idx, tr_q, tr_w = _build_targets_from_map(ds, tr_map, conf_weight=cw, extra_weights=extra_w)
            va_idx, va_q, _ = _build_targets_from_map(ds, va_map, conf_weight=False, extra_weights=None)
            seed_runs = []
            for sd in seeds:
                sc = _train_student(ds, tr_idx, tr_q, tr_w, va_idx, va_q, test_eval_idx, arch=arch, seed=sd, epochs=epochs)
                seed_runs.append(_eval_stratified(ds, test_eval_idx, sc))
            agg = _agg_stratified(seed_runs)
            agg["n_train"] = int(len(tr_idx))
            agg["n_mixed_in_train"] = int(len(set(tr_map.keys()) & mix_tr_ids))
            res["runs"][tag] = agg
            a, e, auc, off = agg["all"]["step1"], agg["early"]["step1"], agg["all"]["auroc_1st"], agg["all"]["offset"]
            print(
                f"[ActPRM ] {tag:56s} n={len(tr_idx):5d} all={a['mean']:.3f}±{a['std']:.3f} "
                f"early={e['mean']:.3f}±{e['std']:.3f} auc={auc['mean']:.3f} off={off['mean']:+.2f}",
                flush=True,
            )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    params = cfg["params"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [0, 1] if args.smoke else [int(s) for s in params["test_seeds"]]
    epochs = 5 if args.smoke else int(params["epochs"])

    out_summary = {
        "seeds": seeds,
        "prm800k": run_prm800k(cfg, args.out, device, seeds, epochs, args.smoke),
        "actprm": run_actprm(cfg, args.out, device, seeds, epochs, args.smoke),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fixed_budget_distill.json").write_text(json.dumps(out_summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
