"""Official OAT (Yeh et al., 2026) baseline reproduction for C009 Exp 16 (WW-HC & TE-M1).

Inputs
    --config     resolved YAML config (setup.model, setup.dataset, params)
    --out        output directory under assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/oat/
    --backbone   backbone key in params.backbones (default: qwen35_27b)
    --smoke      fast end-to-end verification on a small subset

Outputs
    hidden_<backbone>/*.pt   cached frozen last-layer mean-pooled [1 + M, H] hidden states
    seed_<seed>/             per-seed OATModel checkpoint & evaluation metrics JSON
    results.json             3-seed mean +/- std Top-1/Top-3/Top-5/Within-1/MRR/AUROC on WW-HC & TE-M1
                             for L0_raw and L4_keep_te (standard OAT + CORAL diagnostic)
    summary.md               compact markdown results table
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torchcde
import yaml
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.agentic_v2 import AgenticEncodedTrace, format_and_encode_agentic_v2
from src.utils.magentic_align import _binary_auroc_1d, transform_split_m1_v04
from src.utils.mil_train_eval import patch_triton_hopper_workaround
from src.utils.step_value_lora import get_backbone

# Import exact official OAT modules from third_party/OAT
_OAT_ROOT = Path(__file__).resolve().parents[5] / "third_party" / "OAT"
if str(_OAT_ROOT) not in sys.path:
    sys.path.insert(0, str(_OAT_ROOT))

import config as oat_config  # noqa: E402
from data_pipeline import (  # noqa: E402
    apply_coral_alignment,
    compute_normalization_stats,
    get_time_points,
    normalize_trajectories,
)
from models.oat import OATModel  # noqa: E402


EVAL_SPLITS = ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab")
LEVEL_SPECS = (
    ("L0_raw", "L0_raw", False),
    ("L4_keep_te", "L4_m1_v04", False),
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _get_setup_by_id(cfg: dict[str, Any], kind: str, target_id: str) -> dict[str, Any]:
    node = cfg["setup"][kind]
    if isinstance(node, list):
        for item in node:
            if item.get("id") == target_id:
                return item["content"]
        raise KeyError(f"Setup {kind}/{target_id} not found")
    if node.get("id") == target_id:
        return node["content"]
    raise KeyError(f"Setup {kind}/{target_id} not found")


def build_enc_kwargs(cfg: dict[str, Any], *, is_eval: bool, smoke: bool) -> dict[str, Any]:
    """Build exact canonical C009 agentic_v2 encoding kwargs matching eval_canonical.py."""
    m9 = _get_setup_by_id(cfg, "model", "qwen35_9b_lora_longctx_v1")
    params = cfg["params"]
    trunc = m9["step_truncation"]
    if smoke:
        max_len = int(params.get("smoke_max_seq_len", 4096))
    else:
        max_len = int(params.get("eval_max_seq_len", m9["eval_max_seq_len"])) if is_eval else int(
            params.get("train_max_seq_len", m9["max_seq_len"])
        )
    return dict(
        max_seq_len=max_len,
        obs_max_tokens=int(trunc["obs_max_tokens"]),
        reason_max_tokens=int(trunc["reason_max_tokens"]),
        head_ratio=float(trunc["head_ratio"]),
        drop_leading_user_step=bool(params.get("drop_leading_user_step", True)),
        drop_final_answer_turn=bool(params.get("drop_final_answer_turn", False)),
        use_canonical_agents=bool(params.get("use_canonical_agents", True)),
        strip_terminate=bool(params.get("strip_terminate", True)),
        append_eos=False,
    )


def pool_query_and_candidate_steps(
    h_seq: torch.Tensor,
    enc: AgenticEncodedTrace,
    omap: Sequence[int] | None = None,
) -> tuple[torch.Tensor, list[int], list[int]]:
    """Mean-pool final-layer hidden states for query (index 0) and scoreable candidate steps (1..M).

    Args:
        h_seq:  [L, H] float/bf16 hidden states for a single trajectory.
        enc:    AgenticEncodedTrace produced by format_and_encode_agentic_v2.
        omap:   optional alignment map (omap[aligned_idx] = raw_step_idx).

    Returns:
        hidden_states:     [1 + M, H] float16 tensor on CPU
        aligned_step_idxs: length-M list of step indices in the aligned trajectory
        raw_step_idxs:     length-M list of original raw step indices (omap[aligned_idx])
    """
    seq_len = int(h_seq.shape[0])
    h_f = h_seq.float()
    p_end = max(1, min(int(enc.prompt_len), seq_len))
    q_vec = h_f[:p_end].mean(dim=0)

    vecs: list[torch.Tensor] = [q_vec]
    aligned_idxs: list[int] = []
    raw_idxs: list[int] = []
    last_vec = q_vec

    for (s, e), orig_i, is_sc in zip(enc.step_spans, enc.orig_step_indices, enc.scoreable_mask):
        if not bool(is_sc):
            continue
        s_c = min(max(0, int(s)), seq_len - 1)
        e_c = min(max(s_c, int(e)), seq_len)
        if e_c > s_c:
            v = h_f[s_c:e_c].mean(dim=0)
            last_vec = v
        else:
            v = last_vec
        vecs.append(v)
        ai = int(orig_i)
        aligned_idxs.append(ai)
        raw_idxs.append(int(omap[ai]) if omap is not None else ai)

    return torch.stack(vecs, dim=0).to(dtype=torch.float16).cpu(), aligned_idxs, raw_idxs


@torch.inference_mode()
def extract_split_records(
    model: torch.nn.Module,
    tok,
    rows: list[dict[str, Any]],
    omaps: list[list[int]] | None,
    enc_kw: dict[str, Any],
    device: torch.device,
    *,
    desc: str,
) -> list[dict[str, Any]]:
    """Extract [1 + M, H] mean-pooled final-layer hidden states at bs=1 (zero padding noise, minimal VRAM)."""
    backbone = get_backbone(model)
    records: list[dict[str, Any]] = []
    iterator = tqdm(enumerate(rows), total=len(rows), desc=desc, mininterval=5.0)
    for i, r in iterator:
        enc = format_and_encode_agentic_v2(r["prompt"], r["steps"], tok, **enc_kw)
        ids = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
        attn = torch.ones_like(ids)
        out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        omap = omaps[i] if omaps is not None else None
        hs, aligned_idxs, raw_idxs = pool_query_and_candidate_steps(hidden[0], enc, omap=omap)
        records.append(
            {
                "id": str(r["id"]),
                "hidden_states": hs,
                "aligned_step_indices": aligned_idxs,
                "raw_step_indices": raw_idxs,
                "n_tokens": len(enc.input_ids),
                "truncated": bool(enc.truncated),
            }
        )
    return records


def load_or_extract_all_hidden(
    cfg: dict[str, Any],
    *,
    model_path: str,
    cache_dir: Path,
    pass_rows: list[dict[str, Any]],
    eval_raw: dict[str, list[dict[str, Any]]],
    smoke: bool,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[dict[str, Any]]]]]:
    """Load cached hidden states or extract missing shards with frozen backbone (resume-safe)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_size = int(cfg["params"].get("extract_shard_size", 250))

    # Build expected shard plans for passing train/val traces
    n_pass = len(pass_rows)
    n_shards = max(1, (n_pass + shard_size - 1) // shard_size)
    pass_shard_paths = [cache_dir / f"cur5_pass_shard_{s:02d}.pt" for s in range(n_shards)]

    # Build expected cache paths for eval splits x alignment levels
    eval_paths: dict[tuple[str, str], Path] = {}
    for lv_name, _lv_arg, _fix_te in LEVEL_SPECS:
        for sp in EVAL_SPLITS:
            eval_paths[(lv_name, sp)] = cache_dir / f"eval_{lv_name}_{sp}.pt"

    need_pass_shards = [s for s, p in enumerate(pass_shard_paths) if not p.exists()]
    need_eval_keys = [k for k, p in eval_paths.items() if not p.exists()]

    if need_pass_shards or need_eval_keys:
        t0 = time.time()
        patch_triton_hopper_workaround()
        tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True, local_files_only=True)
        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "trust_remote_code": True,
            "local_files_only": True,
        }
        if device.type == "cuda":
            try:
                import flash_attn  # noqa: F401
                load_kwargs["attn_implementation"] = "flash_attention_2"
            except ImportError:
                pass
        print(f"[oat] Loading frozen backbone {model_path} with {load_kwargs}", flush=True)
        model_llm = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        if hasattr(model_llm, "lm_head"):
            del model_llm.lm_head
        if hasattr(model_llm, "config"):
            model_llm.config.use_cache = False
        model_llm.to(device).eval()
        if device.type == "cuda":
            alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
            print(f"[oat] Backbone loaded on {device} ({alloc_gb:.2f} GB VRAM allocated)", flush=True)

        train_enc_kw = build_enc_kwargs(cfg, is_eval=False, smoke=smoke)
        eval_enc_kw = build_enc_kwargs(cfg, is_eval=True, smoke=smoke)

        for s in need_pass_shards:
            lo = s * shard_size
            hi = min(n_pass, (s + 1) * shard_size)
            recs = extract_split_records(
                model_llm,
                tok,
                pass_rows[lo:hi],
                None,
                train_enc_kw,
                device,
                desc=f"extract:cur5_pass[{s+1}/{n_shards}]",
            )
            _atomic_torch_save(recs, pass_shard_paths[s])
            print(
                f"[oat] Saved shard {s+1}/{n_shards} ({len(recs)} traces) -> {pass_shard_paths[s].name}",
                flush=True,
            )

        for lv_name, lv_arg, fix_te in LEVEL_SPECS:
            for sp in EVAL_SPLITS:
                if (lv_name, sp) not in need_eval_keys:
                    continue
                t_rows, omaps = transform_split_m1_v04(sp, eval_raw[sp], level=lv_arg, fix_te_role=fix_te)
                recs = extract_split_records(
                    model_llm,
                    tok,
                    t_rows,
                    omaps,
                    eval_enc_kw,
                    device,
                    desc=f"extract:{lv_name}:{sp}",
                )
                _atomic_torch_save(recs, eval_paths[(lv_name, sp)])
                print(
                    f"[oat] Saved eval {lv_name}/{sp} ({len(recs)} traces) -> {eval_paths[(lv_name, sp)].name}",
                    flush=True,
                )

        del model_llm
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[oat] Feature extraction complete in {(time.time() - t0)/60.0:.2f} min", flush=True)

    # Load all cached shards
    pass_records: list[dict[str, Any]] = []
    for p in pass_shard_paths:
        pass_records.extend(torch.load(p, map_location="cpu", weights_only=False))
    if len(pass_records) != n_pass:
        raise RuntimeError(f"Cached pass records mismatch: {len(pass_records)} vs expected {n_pass}")

    eval_records: dict[str, dict[str, list[dict[str, Any]]]] = {lv_name: {} for lv_name, _, _ in LEVEL_SPECS}
    for lv_name, _, _ in LEVEL_SPECS:
        for sp in EVAL_SPLITS:
            recs = torch.load(eval_paths[(lv_name, sp)], map_location="cpu", weights_only=False)
            if len(recs) != len(eval_raw[sp]):
                raise RuntimeError(f"Cached eval {lv_name}/{sp} mismatch: {len(recs)} vs {len(eval_raw[sp])}")
            eval_records[lv_name][sp] = recs

    return pass_records, eval_records


def fit_seed_pca_and_standardize(
    pass_records: list[dict[str, Any]],
    eval_records: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    latent_dim: int,
    val_frac: float,
    seed: int,
    coral_eps: float,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, list[dict[str, Any]]]],
    dict[str, dict[str, list[dict[str, Any]]]],
    dict[str, Any],
]:
    """Split passing traces 80/20 for `seed`, fit PCA strictly on train, standardize, and project eval splits."""
    valid_pass = [r for r in pass_records if int(r["hidden_states"].shape[0]) >= 2]
    idx_all = np.arange(len(valid_pass))
    tr_idx, va_idx = train_test_split(idx_all, test_size=val_frac, random_state=seed, shuffle=True)

    train_raw = [valid_pass[int(i)] for i in tr_idx]
    val_raw = [valid_pass[int(i)] for i in va_idx]

    X_train = np.concatenate([r["hidden_states"].float().numpy() for r in train_raw], axis=0)
    eff_dim = min(int(latent_dim), int(X_train.shape[0]) - 1, int(X_train.shape[1]))
    pca = PCA(n_components=eff_dim, random_state=seed)
    pca.fit(X_train)
    explained_var = float(np.sum(pca.explained_variance_ratio_))

    def _project(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in recs:
            z = pca.transform(r["hidden_states"].float().numpy()).astype(np.float32)
            out.append(
                {
                    "id": r["id"],
                    "latent_states": torch.from_numpy(z),
                    "raw_step_indices": list(r["raw_step_indices"]),
                    "aligned_step_indices": list(r["aligned_step_indices"]),
                }
            )
        return out

    train_trajs = _project(train_raw)
    val_trajs = _project(val_raw)
    mean, std = compute_normalization_stats(train_trajs)
    normalize_trajectories(train_trajs, mean, std)
    normalize_trajectories(val_trajs, mean, std)

    eval_proj_raw: dict[str, dict[str, list[dict[str, Any]]]] = {}
    eval_proj_coral: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for lv_name, splits_map in eval_records.items():
        eval_proj_raw[lv_name] = {}
        eval_proj_coral[lv_name] = {}
        for sp, recs in splits_map.items():
            proj = _project(recs)
            normalize_trajectories(proj, mean, std)
            eval_proj_raw[lv_name][sp] = proj
            # Unlabeled CORAL alignment diagnostic (matching third_party/OAT/run_pipeline.py cmd_ood)
            c_copy = [{**tr, "latent_states": tr["latent_states"].clone()} for tr in proj]
            apply_coral_alignment(c_copy, train_trajs, eps=coral_eps)
            eval_proj_coral[lv_name][sp] = c_copy

    meta = {
        "n_train": len(train_trajs),
        "n_val": len(val_trajs),
        "latent_dim": eff_dim,
        "pca_explained_variance": explained_var,
    }
    return train_trajs, val_trajs, eval_proj_raw, eval_proj_coral, meta


def precompute_euler_cde_trajs(trajs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Precompute parameter-free Hermite cubic spline derivatives once per trajectory.

    Matches `OATModel._build_control` + `OATModel._question_h0_step_errors` with `interpolation="cubic"`
    and `solver="euler"` identically: since `z_obs` and `t_full` are fixed across epochs, evaluating
    `CubicSpline(hermite_cubic_coefficients_with_backward_differences(x_resp)).derivative(t_resp[k])`
    once avoids redundant linear-system solves and enables exact batched Euler integration.
    """
    out: list[dict[str, Any]] = []
    for tr in trajs:
        z_obs = tr["latent_states"].float()
        t_len = int(z_obs.shape[0])
        if t_len < 2:
            continue
        m_steps = t_len - 1
        t_full = get_time_points(t_len)
        dt = float((t_full[1] - t_full[0]).clamp(min=1e-6).item())
        if m_steps >= 3:
            t_resp = t_full[1:]
            x_resp = torch.cat([t_resp.unsqueeze(-1), z_obs[1:]], dim=-1).unsqueeze(0)
            coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(x_resp)
            spline = torchcde.CubicSpline(coeffs)
            # h_resp[:-1] uses h_resp[0 .. m_steps-2], which integrates over t_resp[0 .. m_steps-3]
            dx_dt = torch.stack([spline.derivative(t_resp[k]).squeeze(0) for k in range(m_steps - 2)], dim=0)
        else:
            dx_dt = torch.zeros((0, z_obs.shape[1] + 1), dtype=torch.float32)
        out.append(
            {
                "z_q": z_obs[0],
                "z_steps": z_obs[1:],
                "dt": dt,
                "dx_dt": dx_dt,
                "m_steps": m_steps,
            }
        )
    return out


def batched_oat_euler_loss(
    model: OATModel,
    batch_items: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Exact batched forward loss equivalent to mean(OATModel.forward(z, t)['loss'] for z in batch).

    Verified by unit test against sequential `third_party/OAT/models/oat.py` `OATModel.forward`
    for both loss and all parameter gradients to float32 machine precision.
    """
    assert model.interpolation == "cubic" and model.solver == "euler" and model.h1_bridge_solver == "euler"
    bs = len(batch_items)
    d = model.latent_dim
    max_m = max(int(it["m_steps"]) for it in batch_items)

    z_q = torch.stack([it["z_q"] for it in batch_items], dim=0).to(device)
    dt = torch.tensor([[it["dt"]] for it in batch_items], dtype=torch.float32, device=device)
    z_steps = torch.zeros((bs, max_m, d), dtype=torch.float32, device=device)
    step_mask = torch.zeros((bs, max_m), dtype=torch.float32, device=device)
    n_euler = max(0, max_m - 2)
    dx_dt = torch.zeros((bs, n_euler, d + 1), dtype=torch.float32, device=device)

    for i, it in enumerate(batch_items):
        m = int(it["m_steps"])
        z_steps[i, :m] = it["z_steps"]
        step_mask[i, :m] = 1.0
        if m >= 3:
            dx_dt[i, : m - 2] = it["dx_dt"]

    h0 = model.question_h0_init(z_q)
    h1 = h0 + dt * model.h1_bridge_func(None, h0)
    err_0 = (z_steps[:, 0] - model.readout(h1)).pow(2).sum(dim=-1)

    if max_m == 1:
        all_err = err_0.unsqueeze(1)
    else:
        h_list: list[torch.Tensor] = [h1]
        h_cur = h1
        for k in range(n_euler):
            d_k = dx_dt[:, k]
            gated = model.control_gate(d_k) * d_k
            vf = model.func(None, h_cur)
            dh = torch.bmm(vf, gated.unsqueeze(-1)).squeeze(-1)
            h_cur = h_cur + dt * dh
            h_list.append(h_cur)
        h_later = torch.stack(h_list, dim=1)  # [B, max_m - 1, H]
        pred_later = model.readout(h_later)
        err_later = (z_steps[:, 1:] - pred_later).pow(2).sum(dim=-1)
        all_err = torch.cat([err_0.unsqueeze(1), err_later], dim=1)

    per_traj = (all_err * step_mask).sum(dim=1) / step_mask.sum(dim=1).clamp(min=1.0)
    if model.h0_norm_reg > 0.0:
        per_traj = per_traj + model.h0_norm_reg * h0.pow(2).mean(dim=-1)
    return per_traj.mean(), float(per_traj.sum().item())


def train_official_oat_one_seed(
    train_trajs: list[dict[str, Any]],
    val_trajs: list[dict[str, Any]],
    *,
    latent_dim: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
) -> tuple[OATModel, dict[str, Any]]:
    """Train exact official OATModel (third_party/OAT/models/oat.py) with early stopping on 20% passing val."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = OATModel(
        latent_dim=latent_dim,
        hidden_dim=oat_config.OAT_HIDDEN,
        depth=oat_config.OAT_DEPTH,
        interpolation=oat_config.OAT_INTERPOLATION,
        solver=oat_config.OAT_SOLVER,
        adjoint=oat_config.OAT_ADJOINT,
        control_gate_hidden=oat_config.OAT_CONTROL_GATE_HIDDEN,
        control_gate_depth=oat_config.OAT_CONTROL_GATE_DEPTH,
        control_gate_eps=oat_config.OAT_CONTROL_GATE_EPS,
        h0_norm_reg=oat_config.OAT_H0_NORM_REG,
        h1_bridge_hidden=oat_config.OAT_H1_BRIDGE_HIDDEN,
        h1_bridge_depth=oat_config.OAT_H1_BRIDGE_DEPTH,
        h1_bridge_solver=oat_config.OAT_H1_BRIDGE_SOLVER,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history: list[dict[str, Any]] = []
    t0 = time.time()

    train_pre = precompute_euler_cde_trajs(train_trajs)
    val_pre = precompute_euler_cde_trajs(val_trajs)

    rng = np.random.default_rng(seed)
    for epoch in range(1, max_epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(train_pre))
        tr_loss_sum = 0.0
        tr_cnt = 0
        for start in range(0, len(perm), batch_size):
            batch_items = [train_pre[int(idx)] for idx in perm[start : start + batch_size]]
            if not batch_items:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, sum_val = batched_oat_euler_loss(model, batch_items, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr_loss_sum += sum_val
            tr_cnt += len(batch_items)

        model.eval()
        va_loss_sum = 0.0
        va_cnt = 0
        with torch.no_grad():
            for start in range(0, len(val_pre), max(64, batch_size)):
                batch_items = val_pre[start : start + max(64, batch_size)]
                if not batch_items:
                    continue
                _, sum_val = batched_oat_euler_loss(model, batch_items, device)
                va_loss_sum += sum_val
                va_cnt += len(batch_items)
        tr_loss = tr_loss_sum / max(1, tr_cnt)
        va_loss = va_loss_sum / max(1, va_cnt)
        ep_sec = time.time() - t_ep
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "sec": round(ep_sec, 2)})

        improved = va_loss < best_val
        if improved:
            best_val = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if epoch == 1 or epoch % 25 == 0 or wait >= patience:
            print(
                f"[OAT seed={seed}] ep {epoch:03d}/{max_epochs} ({ep_sec:.2f}s) | "
                f"train={tr_loss:.4f} val={va_loss:.4f} wait={wait}/{patience}{' *BEST*' if improved else ''}",
                flush=True,
            )
        if wait >= patience:
            break

    model.load_state_dict(best_state)
    return model, {
        "seed": seed,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "history_tail": history[-10:],
    }


def score_step_rankings(
    raw_rows: Sequence[dict[str, Any]],
    scored_items: Sequence[tuple[list[int], np.ndarray]],
    *,
    target_key: str = "target_steps",
) -> dict[str, float]:
    """Compute exact Top-1/Top-3/Top-5/Within-1/MRR/AUROC from (raw_step_indices, anomaly_scores) pairs.

    Matches `score_readouts_orig` in `src/utils/magentic_align.py` (stable descending sort, mapped back
    to original raw step indices).
    """
    t1 = t3 = t5 = w1 = n = 0
    mrr_sum = 0.0
    aucs: list[float] = []

    for rr, (raw_idxs, sc) in zip(raw_rows, scored_items):
        gts = set(int(x) for x in (rr.get(target_key) or []))
        if not gts:
            continue
        n += 1
        if len(raw_idxs) == 0 or len(sc) == 0:
            continue
        if len(raw_idxs) != len(sc):
            raise RuntimeError(f"Score length mismatch for {rr['id']}: {len(sc)} vs {len(raw_idxs)}")
        sc_arr = np.asarray(sc, dtype=np.float64)
        # Guard against NaN/Inf scores
        sc_arr = np.nan_to_num(sc_arr, nan=-1e9, posinf=1e9, neginf=-1e9)
        order = [int(raw_idxs[k]) for k in np.argsort(-sc_arr, kind="stable")]

        t1 += int(order[0] in gts)
        t3 += int(any(p in gts for p in order[:3]))
        t5 += int(any(p in gts for p in order[:5]))
        w1 += int(any(abs(order[0] - g) <= 1 for g in gts))

        first_rank = None
        for rk, p in enumerate(order, start=1):
            if p in gts:
                first_rank = rk
                break
        if first_rank is not None:
            mrr_sum += 1.0 / float(first_rank)

        y = np.array([1 if int(ri) in gts else 0 for ri in raw_idxs], dtype=np.int64)
        a = _binary_auroc_1d(y, sc_arr)
        if a is not None:
            aucs.append(a)

    return {
        "n": int(n),
        "top1": float(t1) / max(1, n),
        "top3": float(t3) / max(1, n),
        "top5": float(t5) / max(1, n),
        "w1": float(w1) / max(1, n),
        "mrr": float(mrr_sum) / max(1, n),
        "auroc": float(np.mean(aucs)) if aucs else 0.5,
    }


@torch.no_grad()
def evaluate_oat_model_on_splits(
    model: OATModel,
    eval_raw: dict[str, list[dict[str, Any]]],
    eval_proj_by_level: dict[str, dict[str, list[dict[str, Any]]]],
    device: torch.device,
) -> dict[str, dict[str, dict[str, float]]]:
    """Score WW-HC (n=58), TE-M1 GAIA (n=74), TE-M1 AB (n=16), and pooled TE-M1 (n=90) per alignment level."""
    model.eval()
    out: dict[str, dict[str, dict[str, float]]] = {}

    for lv_name, splits_map in eval_proj_by_level.items():
        lv_res: dict[str, dict[str, float]] = {}
        scored_by_sp: dict[str, list[tuple[list[int], np.ndarray]]] = {}
        for sp in EVAL_SPLITS:
            trajs = splits_map[sp]
            scored_items: list[tuple[list[int], np.ndarray]] = []
            for tr in trajs:
                z = tr["latent_states"].to(device)
                t = get_time_points(int(z.shape[0]), device=device)
                raw_scores = model.anomaly_scores(z, t)
                # Index 0 is query h_0 (error=0); indices 1..M are squared reconstruction errors e_t
                step_scores = raw_scores[1:].detach().cpu().numpy().astype(np.float64)
                scored_items.append((list(tr["raw_step_indices"]), step_scores))
            scored_by_sp[sp] = scored_items
            lv_res[sp] = score_step_rankings(eval_raw[sp], scored_items, target_key="target_steps")

        # Pooled TE-M1 = GAIA (74) + AB (16) = 90
        lv_res["traceelephant_m1_pooled"] = score_step_rankings(
            eval_raw["traceelephant_m1_gaia"] + eval_raw["traceelephant_m1_ab"],
            scored_by_sp["traceelephant_m1_gaia"] + scored_by_sp["traceelephant_m1_ab"],
            target_key="target_steps",
        )
        out[lv_name] = lv_res
    return out


def aggregate_seed_evals(seed_evals: list[dict[str, Any]], variant_key: str) -> dict[str, Any]:
    """Compute 3-seed mean +/- population std (ddof=0) across alignment levels and splits."""
    agg: dict[str, Any] = {}
    first = seed_evals[0][variant_key]
    for lv_name, sp_map in first.items():
        agg[lv_name] = {}
        for sp_name, metrics in sp_map.items():
            agg[lv_name][sp_name] = {"n": int(metrics["n"])}
            for m in ("top1", "top3", "top5", "w1", "mrr", "auroc"):
                vals = [float(se[variant_key][lv_name][sp_name][m]) for se in seed_evals]
                agg[lv_name][sp_name][m] = float(np.mean(vals))
                agg[lv_name][sp_name][f"{m}_std"] = float(np.std(vals, ddof=0))
    return agg


def format_summary_md(results: dict[str, Any]) -> str:
    lines = [
        f"# C009 Exp 16: Official OAT Baseline ({results['backbone_id']})",
        "",
        f"- **Backbone:** `{results['model_path']}` (frozen last-layer mean-pooled)",
        f"- **Train/Val:** `{results['n_pass_total']}` passing traces from `cur5_max_clean_balanced.jsonl` "
        f"(per-seed 80/20 split, PCA-{results['latent_dim']} fit strictly on 80% train; "
        f"mean explained var `{results['pca_explained_variance_mean']*100:.2f}%`)",
        f"- **Seeds:** `{results['seeds_list']}` (mean ± population std)",
        f"- **Total runtime:** `{results['total_elapsed_min']:.2f}` min",
        "",
    ]
    for variant_label, vkey in (("Standard OAT (ReCast Appendix F.3 protocol)", "oat"), ("OAT + CORAL (OOD alignment diagnostic)", "oat_coral")):
        lines.append(f"## {variant_label}")
        lines.append("")
        lines.append("| Level | Split | `n` | Top-1 | Top-3 | Top-5 | Within-1 | MRR | AUROC |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        agg = results["aggregate"][vkey]
        for lv_name in ("L0_raw", "L4_keep_te"):
            for sp_name in ("who_and_when_hc", "traceelephant_m1_pooled", "traceelephant_m1_gaia", "traceelephant_m1_ab"):
                d = agg[lv_name][sp_name]
                lines.append(
                    f"| `{lv_name}` | `{sp_name}` | {d['n']} | "
                    f"**{d['top1']:.3f}** ± {d['top1_std']:.3f} | "
                    f"**{d['top3']:.3f}** ± {d['top3_std']:.3f} | "
                    f"**{d['top5']:.3f}** ± {d['top5_std']:.3f} | "
                    f"{d['w1']:.3f} ± {d['w1_std']:.3f} | "
                    f"{d['mrr']:.3f} ± {d['mrr_std']:.3f} | "
                    f"{d['auroc']:.3f} ± {d['auroc_std']:.3f} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backbone", type=str, default="qwen35_27b")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    params = cfg["params"]
    args.out.mkdir(parents=True, exist_ok=True)

    backbone_spec = params["backbones"][args.backbone]
    model_setup = _get_setup_by_id(cfg, "model", str(backbone_spec["model_setup_id"]))
    model_path = str(model_setup["model_path"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load passing traces from cur5_max_clean_balanced.jsonl (outcome_y == 1 only!)
    train_path = Path(params["train_file"])
    all_train = _load_jsonl(train_path)
    pass_rows = sorted(
        [r for r in all_train if int(r["outcome_y"]) == 1],
        key=lambda r: str(r["id"]),
    )

    eval_dir = Path(params["eval_dir"])
    eval_raw = {sp: _load_jsonl(eval_dir / f"{sp}.jsonl") for sp in EVAL_SPLITS}

    if args.smoke:
        pass_rows = pass_rows[: int(params.get("smoke_pass_n", 40))]
        eval_raw = {sp: rows[: int(params.get("smoke_eval_n", 6))] for sp, rows in eval_raw.items()}

    print(
        f"[oat] backbone={args.backbone} ({model_path}) | device={device} | smoke={args.smoke} | "
        f"pass={len(pass_rows)} | "
        + ", ".join(f"{k}={len(v)}" for k, v in eval_raw.items()),
        flush=True,
    )

    # Stage 1: Extract or load cached frozen final-layer mean-pooled hidden states
    cache_dir = args.out / f"hidden_{args.backbone}"
    pass_records, eval_records = load_or_extract_all_hidden(
        cfg,
        model_path=model_path,
        cache_dir=cache_dir,
        pass_rows=pass_rows,
        eval_raw=eval_raw,
        smoke=args.smoke,
        device=device,
    )

    # Stage 2: Per-seed 80/20 split, train-only PCA-64, official OATModel training & eval
    seeds_list = [int(params["seeds"][0])] if args.smoke else [int(s) for s in params["seeds"]]
    max_epochs = int(params.get("smoke_epochs", 3)) if args.smoke else int(params["max_epochs"])
    patience = int(params["patience"])
    latent_dim = int(params["latent_dim"])
    val_frac = float(params.get("val_frac", 0.2))
    lr = float(params["lr"])
    wd = float(params["weight_decay"])
    batch_size = int(params["batch_size"])
    coral_eps = float(params.get("coral_eps", 1e-4))

    seed_runs: list[dict[str, Any]] = []
    for seed in seeds_list:
        seed_dir = args.out / f"seed_{seed}"
        seed_json = seed_dir / "seed_results.json"
        if seed_json.exists():
            print(f"[oat] Resuming completed seed={seed} from {seed_json}", flush=True)
            seed_runs.append(json.loads(seed_json.read_text(encoding="utf-8")))
            continue

        seed_dir.mkdir(parents=True, exist_ok=True)
        train_trajs, val_trajs, eval_proj_raw, eval_proj_coral, pca_meta = fit_seed_pca_and_standardize(
            pass_records,
            eval_records,
            latent_dim=latent_dim,
            val_frac=val_frac,
            seed=seed,
            coral_eps=coral_eps,
        )
        print(
            f"[oat seed={seed}] split train={pca_meta['n_train']} val={pca_meta['n_val']} | "
            f"PCA-{pca_meta['latent_dim']} explained_var={pca_meta['pca_explained_variance']*100:.2f}%",
            flush=True,
        )

        oat_model, train_meta = train_official_oat_one_seed(
            train_trajs,
            val_trajs,
            latent_dim=int(pca_meta["latent_dim"]),
            lr=lr,
            weight_decay=wd,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
            device=device,
        )
        _atomic_torch_save(oat_model.state_dict(), seed_dir / "oat_model.pt")

        eval_oat = evaluate_oat_model_on_splits(oat_model, eval_raw, eval_proj_raw, device)
        eval_coral = evaluate_oat_model_on_splits(oat_model, eval_raw, eval_proj_coral, device)

        s_out = {
            "seed": seed,
            "pca_meta": pca_meta,
            "train_meta": train_meta,
            "oat": eval_oat,
            "oat_coral": eval_coral,
        }
        seed_json.write_text(json.dumps(s_out, indent=2) + "\n", encoding="utf-8")
        seed_runs.append(s_out)

        ww0 = eval_oat["L0_raw"]["who_and_when_hc"]
        te0 = eval_oat["L0_raw"]["traceelephant_m1_pooled"]
        ww4 = eval_oat["L4_keep_te"]["who_and_when_hc"]
        te4 = eval_oat["L4_keep_te"]["traceelephant_m1_pooled"]
        print(
            f"[oat seed={seed} DONE] "
            f"L0 WW={ww0['top1']:.3f}/{ww0['top3']:.3f}/{ww0['top5']:.3f} TE={te0['top1']:.3f}/{te0['top3']:.3f}/{te0['top5']:.3f} | "
            f"L4 WW={ww4['top1']:.3f}/{ww4['top3']:.3f}/{ww4['top5']:.3f} TE={te4['top1']:.3f}/{te4['top3']:.3f}/{te4['top5']:.3f}",
            flush=True,
        )

    results = {
        "smoke": args.smoke,
        "backbone_id": args.backbone,
        "model_path": model_path,
        "train_file": str(train_path),
        "n_pass_total": len(pass_records),
        "val_frac": val_frac,
        "latent_dim": int(seed_runs[0]["pca_meta"]["latent_dim"]),
        "pca_explained_variance_mean": float(np.mean([sr["pca_meta"]["pca_explained_variance"] for sr in seed_runs])),
        "seeds_list": seeds_list,
        "hyperparams": {
            "lr": lr,
            "weight_decay": wd,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "coral_eps": coral_eps,
            "oat_hidden": oat_config.OAT_HIDDEN,
            "oat_depth": oat_config.OAT_DEPTH,
            "oat_interpolation": oat_config.OAT_INTERPOLATION,
            "oat_solver": oat_config.OAT_SOLVER,
            "oat_control_gate_hidden": oat_config.OAT_CONTROL_GATE_HIDDEN,
            "oat_control_gate_depth": oat_config.OAT_CONTROL_GATE_DEPTH,
            "oat_h1_bridge_hidden": oat_config.OAT_H1_BRIDGE_HIDDEN,
            "oat_h1_bridge_depth": oat_config.OAT_H1_BRIDGE_DEPTH,
        },
        "total_elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "aggregate": {
            "oat": aggregate_seed_evals(seed_runs, "oat"),
            "oat_coral": aggregate_seed_evals(seed_runs, "oat_coral"),
        },
        "seeds": seed_runs,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary_md = format_summary_md(results)
    (args.out / "summary.md").write_text(summary_md + "\n", encoding="utf-8")
    print("\n" + summary_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
