"""C005 A0: Official OAT (Yeh et al., NeurIPS 2026) baseline on 10,000 clean ActPRM passing traces.

Imports the exact authors' OATModel (Question-conditioned Gated Neural CDE), PCA-64, normalization,
and CORAL OOD alignment directly from third_party/OAT/.

Data (exact mirror of R1_step_supervised):
  - Train : 10,000 clean passing traces (Block A passes + Block B passes from actprm_clean_mixed_10k_v1)
  - Val   : 1,095 clean passing traces from actprm_clean_val (early stopping only; zero failed traces)
  - Test  : failed traces on actprm_clean_test (846), locked actprm_test (1,722),
            prm800k_test (2,013; raw & +CORAL), processbench_test (2,221; raw & +CORAL)

Representations:
  - Frozen Qwen/Qwen3.5-9B last-layer hidden states, mean-pooled per span (query h_Q + steps h_1..h_T),
    matching OAT Section 5.1 & Appendix G.2 (mean pooling outperformed last token by +0.184 AUROC).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.utils.gen_ab_lora import EncodedTrace, format_and_encode_trace
from src.utils.outcome_core import eval_scores_all_and_early
from src.utils.step_value_lora import get_backbone, pack_encoded_batches

# Import exact official OAT modules from third_party/OAT
_OAT_ROOT = Path(__file__).resolve().parents[4] / "third_party" / "OAT"
if str(_OAT_ROOT) not in sys.path:
    sys.path.insert(0, str(_OAT_ROOT))

import config as oat_config  # noqa: E402
from data_pipeline import (  # noqa: E402
    apply_coral_alignment,
    apply_pca,
    compute_normalization_stats,
    fit_pca,
    get_time_points,
    normalize_trajectories,
)
from models.oat import OATModel  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_oat_splits(cfg: dict, *, smoke: bool, smoke_train_n: int, smoke_eval_n: int) -> dict[str, list[dict]]:
    """Build exact 10k passing train split, natural clean val passing split, and all failed test splits."""
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    rows_10k = _load_jsonl(Path(by_id["actprm_clean_mixed_10k_v1"]["splits_file"]))

    train_pass = sorted(
        [r for r in rows_10k if r.get("split") == "train_mc" and int(r["outcome_y"]) == 1],
        key=lambda r: str(r["id"]),
    )
    val_pass = sorted(
        [r for r in rows_10k if r.get("split") == "val" and int(r["outcome_y"]) == 1],
        key=lambda r: str(r["id"]),
    )
    if smoke:
        train_pass = train_pass[:smoke_train_n]
        val_pass = val_pass[: max(8, smoke_eval_n)]

    eval_ds = load_clean_gate2_eval_datasets(cfg, smoke=smoke, smoke_eval_n=smoke_eval_n)

    def _failed_labeled(rows: list[dict], is_pb: bool = False) -> list[dict]:
        if is_pb:
            return [r for r in rows if bool(r.get("has_error")) and int(r["first_error_step"]) >= 0]
        return [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]

    return {
        "train_pass": train_pass,
        "val_pass": val_pass,
        "actprm_clean_test": _failed_labeled(eval_ds["actprm_clean_test"], is_pb=False),
        "actprm_test": _failed_labeled(eval_ds["actprm_test"], is_pb=False),
        "prm800k_test": _failed_labeled(eval_ds["prm800k_test"], is_pb=False),
        "processbench_test": _failed_labeled(eval_ds["processbench_test"], is_pb=True),
    }


@torch.inference_mode()
def extract_mean_pooled_hidden_split(
    model: torch.nn.Module,
    tok,
    rows: list[dict],
    device: torch.device,
    *,
    max_seq_len: int,
    max_tokens: int = 8192,
    max_bs: int = 16,
    desc: str = "extract",
) -> dict[str, torch.Tensor]:
    """Extract [1 + T, H] float16 mean-pooled last-layer hidden states (index 0 = query, 1..T = steps)."""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    encs: list[EncodedTrace] = [
        format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False)
        for r in rows
    ]
    batches = pack_encoded_batches(encs, max_tokens=max_tokens, max_bs=max_bs)
    backbone = get_backbone(model)
    out_by_id: dict[str, torch.Tensor] = {}

    for b_idx in tqdm(batches, desc=desc):
        b_encs = [encs[i] for i in b_idx]
        max_len = max(len(e.input_ids) for e in b_encs)
        bs = len(b_encs)
        ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for i, e in enumerate(b_encs):
            seq_len = len(e.input_ids)
            ids[i, :seq_len] = torch.tensor(e.input_ids, dtype=torch.long, device=device)
            attn[i, :seq_len] = 1

        hidden = backbone(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state

        for i, (orig_i, e) in enumerate(zip(b_idx, b_encs)):
            seq_len = len(e.input_ids)
            h_seq = hidden[i, :seq_len].float()
            p_end = max(1, min(e.prompt_len, seq_len))
            vecs: list[torch.Tensor] = [h_seq[:p_end].mean(dim=0)]
            last_vec = vecs[0]
            for s, end in e.step_spans:
                s_c = min(max(0, s), seq_len - 1)
                e_c = min(max(s_c, end), seq_len)
                if e_c > s_c:
                    v = h_seq[s_c:e_c].mean(dim=0)
                    last_vec = v
                else:
                    v = last_vec
                vecs.append(v)
            out_by_id[str(rows[orig_i]["id"])] = torch.stack(vecs, dim=0).to(dtype=torch.float16).cpu()
    return out_by_id


def _build_oat_traj_list(rows: list[dict], hs_by_id: dict[str, torch.Tensor]) -> list[dict]:
    out: list[dict] = []
    for r in rows:
        hs = hs_by_id[str(r["id"])].float()
        out.append(
            {
                "id": str(r["id"]),
                "hidden_states": hs,
                "first_error_step": int(r.get("first_error_step", -1)),
                "num_steps": len(r["steps"]),
            }
        )
    return out


def _eval_oat_model_on_split(model: OATModel, trajs: list[dict], device: torch.device) -> dict:
    """Evaluate official OATModel anomaly_scores on failed traces (scores[1:] -> steps 0..T-1)."""
    model.eval()
    scores_list: list[np.ndarray] = []
    fe_list: list[int] = []
    len_list: list[int] = []
    em_list: list[np.ndarray] = []
    with torch.no_grad():
        for traj in trajs:
            z = traj["latent_states"].to(device)
            t = get_time_points(z.shape[0], device=device)
            raw_scores = model.anomaly_scores(z, t)
            step_scores = raw_scores[1:].detach().cpu().numpy().astype(np.float64)
            T = int(traj["num_steps"])
            fe = int(traj["first_error_step"])
            if len(step_scores) != T:
                raise RuntimeError(f"Score length mismatch for {traj['id']}: {len(step_scores)} vs T={T}")
            scores_list.append(step_scores)
            fe_list.append(fe)
            len_list.append(T)
            em = np.zeros(T, dtype=np.int64)
            em[fe] = 1
            em_list.append(em)
    res = eval_scores_all_and_early(
        scores_list,
        np.asarray(fe_list, dtype=np.int64),
        np.asarray(len_list, dtype=np.int64),
        em_list,
    )
    return {"n_failed": len(trajs), **res}


def train_official_oat_one_seed(
    train_trajs: list[dict],
    val_trajs: list[dict],
    *,
    latent_dim: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
) -> tuple[OATModel, dict]:
    """Train exact official OATModel on successful trajectories with early stopping on val_pass."""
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
    history: list[dict] = []
    t0 = time.time()

    # Pre-stage latent tensors on device (64-dim float32 for 10k trajs is only ~25 MB VRAM!)
    train_gpu = [tr["latent_states"].to(device) for tr in train_trajs if tr["latent_states"].shape[0] >= 2]
    val_gpu = [tr["latent_states"].to(device) for tr in val_trajs if tr["latent_states"].shape[0] >= 2]
    time_cache: dict[int, torch.Tensor] = {}

    def _get_t(length: int) -> torch.Tensor:
        t = time_cache.get(length)
        if t is None:
            t = get_time_points(length, device=device)
            time_cache[length] = t
        return t

    for epoch in range(1, max_epochs + 1):
        t_ep = time.time()
        model.train()
        perm = np.random.permutation(len(train_gpu))
        tr_loss_sum = 0.0
        tr_cnt = 0
        for start in range(0, len(perm), batch_size):
            optimizer.zero_grad(set_to_none=True)
            batch_loss = torch.zeros((), dtype=torch.float32, device=device)
            valid = 0
            for idx in perm[start : start + batch_size]:
                z = train_gpu[int(idx)]
                out = model(z, _get_t(int(z.shape[0])))
                batch_loss = batch_loss + out["loss"]
                valid += 1
            if valid > 0:
                (batch_loss / valid).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                tr_loss_sum += float(batch_loss.item())
                tr_cnt += valid

        model.eval()
        va_loss_sum = 0.0
        with torch.no_grad():
            for z in val_gpu:
                va_loss_sum += float(model(z, _get_t(int(z.shape[0])))["loss"].item())
        tr_loss = tr_loss_sum / max(1, tr_cnt)
        va_loss = va_loss_sum / max(1, len(val_gpu))
        ep_sec = time.time() - t_ep
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "sec": round(ep_sec, 1)})
        improved = va_loss < best_val - 1e-5
        if improved:
            best_val = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        print(
            f"[OAT seed={seed}] ep {epoch:02d}/{max_epochs} ({ep_sec:.1f}s) | "
            f"train={tr_loss:.4f} val={va_loss:.4f}{' *BEST*' if improved else ''}",
            flush=True,
        )
        if wait >= patience:
            break

    model.load_state_dict(best_state)
    return model, {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "history": history,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out / "hidden"
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    splits = load_oat_splits(
        cfg,
        smoke=args.smoke,
        smoke_train_n=int(params["smoke_train_n"]),
        smoke_eval_n=int(params["smoke_eval_n"]),
    )
    print(
        "[a0_oat] splits: "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items()),
        flush=True,
    )

    # Stage 1: Extract or load cached frozen Qwen3.5-9B last-layer mean-pooled step representations
    hs_by_split: dict[str, dict[str, torch.Tensor]] = {}
    missing_splits = [k for k in splits if not (cache_dir / f"{k}.pt").exists()]
    if missing_splits:
        tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
        load_kwargs: dict = {"dtype": torch.bfloat16}
        if device.type == "cuda":
            try:
                import flash_attn  # noqa: F401
                load_kwargs["attn_implementation"] = "flash_attention_2"
            except ImportError:
                pass
        t_ext = time.time()
        model_llm = AutoModelForCausalLM.from_pretrained(ms["model_path"], **load_kwargs)
        if hasattr(model_llm, "lm_head"):
            del model_llm.lm_head
        model_llm.to(device).eval()
        for sname in missing_splits:
            hs = extract_mean_pooled_hidden_split(
                model_llm,
                tok,
                splits[sname],
                device,
                max_seq_len=int(ms["max_seq_len"]),
                max_tokens=int(params.get("max_eval_tokens", 8192)),
                max_bs=int(params.get("max_eval_bs", 16)),
                desc=f"extract:{sname}",
            )
            torch.save(hs, cache_dir / f"{sname}.pt")
            hs_by_split[sname] = hs
        del model_llm
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[a0_oat] hidden extraction done in {(time.time()-t_ext)/60:.1f}m", flush=True)

    for sname in splits:
        if sname not in hs_by_split:
            hs_by_split[sname] = torch.load(cache_dir / f"{sname}.pt", map_location="cpu", weights_only=True)

    # Stage 2: Exact official OAT PCA-64 + standardization (fit strictly on train_pass)
    latent_dim = int(params["latent_dim"])
    train_trajs = _build_oat_traj_list(splits["train_pass"], hs_by_split["train_pass"])
    val_trajs = _build_oat_traj_list(splits["val_pass"], hs_by_split["val_pass"])
    test_names = ("actprm_clean_test", "actprm_test", "prm800k_test", "processbench_test")
    test_trajs_raw = {k: _build_oat_traj_list(splits[k], hs_by_split[k]) for k in test_names}

    # In smoke mode, latent_dim cannot exceed total available training vectors
    total_tr_vecs = sum(int(t["hidden_states"].shape[0]) for t in train_trajs)
    eff_latent_dim = min(latent_dim, total_tr_vecs - 1)
    pca = fit_pca(train_trajs, n_components=eff_latent_dim)
    explained_var = float(np.sum(pca.explained_variance_ratio_))
    print(f"[a0_oat] PCA dim={eff_latent_dim} explained variance = {explained_var*100:.2f}%", flush=True)

    apply_pca(train_trajs, pca)
    apply_pca(val_trajs, pca)
    mean, std = compute_normalization_stats(train_trajs)
    normalize_trajectories(train_trajs, mean, std)
    normalize_trajectories(val_trajs, mean, std)

    test_trajs_coral: dict[str, list[dict]] = {}
    for k in test_names:
        apply_pca(test_trajs_raw[k], pca)
        normalize_trajectories(test_trajs_raw[k], mean, std)
        # Build deep copy for official OOD CORAL alignment (unlabeled target embeddings only)
        if k in ("prm800k_test", "processbench_test"):
            c_copy = [
                {**tr, "latent_states": tr["latent_states"].clone()}
                for tr in test_trajs_raw[k]
            ]
            apply_coral_alignment(c_copy, train_trajs, eps=float(params["coral_eps"]))
            test_trajs_coral[k] = c_copy

    # Stage 3: Multi-seed official OATModel training & evaluation
    n_seeds = 1 if args.smoke else int(params["n_seeds"])
    max_epochs = int(params["smoke_epochs"]) if args.smoke else int(params["max_epochs"])
    patience = int(params["patience"])
    base_seed = int(params["seed"])
    lr = float(params["lr"])
    wd = float(params["weight_decay"])
    batch_size = int(params["batch_size"])

    seed_runs: list[dict] = []
    for s_idx in range(n_seeds):
        seed = base_seed + s_idx
        oat_model, train_meta = train_official_oat_one_seed(
            train_trajs,
            val_trajs,
            latent_dim=eff_latent_dim,
            lr=lr,
            weight_decay=wd,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
            device=device,
        )
        torch.save(oat_model.state_dict(), args.out / f"oat_seed{seed}.pt")
        evals: dict[str, dict] = {}
        for k in test_names:
            evals[k] = _eval_oat_model_on_split(oat_model, test_trajs_raw[k], device)
        for k, c_trajs in test_trajs_coral.items():
            evals[f"{k}_coral"] = _eval_oat_model_on_split(oat_model, c_trajs, device)
        seed_runs.append({"train_meta": train_meta, "evals": evals})

    # Aggregate mean +/- std across seeds
    eval_keys = list(seed_runs[0]["evals"].keys())
    agg: dict[str, dict] = {}
    for ek in eval_keys:
        agg[ek] = {"n_failed": seed_runs[0]["evals"][ek]["n_failed"]}
        for sub in ("all", "early"):
            agg[ek][sub] = {}
            for m in ("step1", "step1_pm1", "mrr", "auroc_1st", "offset"):
                vals = [float(sr["evals"][ek][sub][m]) for sr in seed_runs]
                agg[ek][sub][m] = float(np.mean(vals))
                agg[ek][sub][f"{m}_std"] = float(np.std(vals))

    results = {
        "smoke": args.smoke,
        "n_train_pass": len(train_trajs),
        "n_val_pass": len(val_trajs),
        "latent_dim": eff_latent_dim,
        "pca_explained_variance": explained_var,
        "n_seeds": n_seeds,
        "aggregate": agg,
        "seeds": seed_runs,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    lines = [
        f"# C005 A0: Official OAT Success-Only Baseline (`{len(train_trajs)}` Clean Passing Traces, `{n_seeds}` seed(s))",
        "",
        f"PCA-{eff_latent_dim} explained variance: `{explained_var*100:.2f}%` | Backbone: frozen `Qwen/Qwen3.5-9B` last-layer mean-pooled",
        "",
        "| Eval Split | `n_failed` | Step@1 (`all`) | Step@1 (`early`) | Step@1±1 | MRR | AUROC-1st | Offset |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ek in eval_keys:
        a = agg[ek]["all"]
        e = agg[ek]["early"]
        lines.append(
            f"| `{ek}` | {agg[ek]['n_failed']} | "
            f"**{a['step1']:.3f}** ± {a['step1_std']:.3f} | "
            f"{e['step1']:.3f} ± {e['step1_std']:.3f} | "
            f"{a['step1_pm1']:.3f} | {a['mrr']:.3f} | "
            f"**{a['auroc_1st']:.3f}** ± {a['auroc_1st_std']:.3f} | {a['offset']:+.2f} |"
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
