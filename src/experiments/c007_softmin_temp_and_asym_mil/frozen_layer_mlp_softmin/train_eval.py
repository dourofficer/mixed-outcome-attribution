"""Train and evaluate frozen-activation layer-wise Soft-Min MIL probes & step oracles on Qwen3.5-9B.

Inputs
    --config   resolved config.resolved.yaml
    --out      output directory containing embeddings/layer_<LL>/<split>.pt
    --smoke    run minimal epochs/seeds

Outputs
    <out>/per_layer/layer_<LL>.json   per-layer 3-seed metrics across all 3 heads and 5 splits
    <out>/scores/<arm>/end/<split>_shard0.jsonl   seed-0 step-logit scores for downstream readout analysis
    <out>/results.json                unified multi-layer JSON with C005 LoRA & Oracle anchors
    <out>/summary.md                  Markdown comparison table (LoRA vs 10 frozen layers vs step oracles)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.utils.mil_objectives import softmin_lse_pool
from src.utils.mil_train_eval import (
    ALL_EVAL_SPLITS,
    build_block_ab_splits,
    load_clean_eval_datasets,
    summarize_eval_diagnostics,
)
from src.utils.outcome_core import binary_auroc
from src.utils.step_value_lora import StepValueHead, prefix_valid_step_bce

C005_LORA_ANCHORS: list[dict[str, Any]] = [
    {
        "label": "**Soft-Min MIL LoRA (k=1.0, Mixed)** *(C005)*",
        "supervision": "Outcome-only (Soft-Min)",
        "params": "43.3M",
        "val_auc": 0.9448,
        "actprm_s1": 0.557,
        "actprm_auc": 0.823,
        "prm_s1": 0.518,
        "prm_auc": 0.835,
        "pb_s1": 0.686,
        "pb_auc": 0.893,
        "pb_f1": 0.738,
        "ac_clean_s1": 0.553,
    },
    {
        "label": "LoRA Step-Supervised Oracle (`r1_bce_nonfirst`) *(C005)*",
        "supervision": "Step labels (BCE)",
        "params": "43.3M",
        "val_auc": 0.9498,
        "actprm_s1": 0.618,
        "actprm_auc": 0.858,
        "prm_s1": 0.577,
        "prm_auc": 0.869,
        "pb_s1": 0.714,
        "pb_auc": 0.916,
        "pb_f1": 0.785,
        "ac_clean_s1": 0.615,
    },
    {
        "label": "LoRA Step-Supervised Oracle (`r1_softmax_1oft`) *(C005)*",
        "supervision": "Step labels (1-of-T)",
        "params": "43.3M",
        "val_auc": 0.9370,
        "actprm_s1": 0.637,
        "actprm_auc": 0.857,
        "prm_s1": 0.565,
        "prm_auc": 0.858,
        "pb_s1": 0.723,
        "pb_auc": 0.915,
        "pb_f1": 0.742,
        "ac_clean_s1": 0.634,
    },
]

HEAD_SPECS: tuple[tuple[str, str, str], ...] = (
    ("frozen_linear_softmin", "linear", "softmin"),
    ("frozen_mlp_softmin", "mlp", "softmin"),
    ("frozen_mlp_step_oracle", "mlp", "step_bce"),
)


class FrozenStepMLP(nn.Module):
    """2-layer per-step MLP on [h_t, h_t - h_{t-1}] (matches C005 frozen_emb_heads architecture)."""

    def __init__(self, hidden_size: int, d_hid: int = 256, dropout: float = 0.2, init_bias: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_size, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, 1),
        )
        nn.init.constant_(self.net[-1].bias, float(init_bias))

    def forward_flat(self, feat_flat: torch.Tensor) -> torch.Tensor:
        return self.net(feat_flat).squeeze(-1)


def _layer_type_label(layer_1idx: int) -> str:
    return "full_attn" if (layer_1idx % 4 == 0) else "linear_attn"


def _compute_train_norm(embs_train: dict[str, dict[str, Any]], train_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    total_sum = None
    total_sq = None
    count = 0
    for rid in train_ids:
        x = embs_train[rid]["h_steps"].float()
        if total_sum is None:
            total_sum = x.sum(dim=0)
            total_sq = (x * x).sum(dim=0)
        else:
            total_sum += x.sum(dim=0)
            total_sq += (x * x).sum(dim=0)
        count += int(x.shape[0])
    assert total_sum is not None and total_sq is not None and count > 0
    mean = total_sum / float(count)
    var = (total_sq / float(count) - mean * mean).clamp(min=1e-6)
    return mean, torch.sqrt(var)


def _pack_split_tensors(
    rows: list[dict[str, Any]],
    embs: dict[str, dict[str, Any]],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Pack a split into contiguous GPU tensors for fast vectorized batch forward passes."""
    h_list: list[torch.Tensor] = []
    dh_list: list[torch.Tensor] = []
    vm_list: list[torch.Tensor] = []
    lengths: list[int] = []
    ys: list[int] = []
    fes: list[int] = []
    ids: list[str] = []
    tok_lens_list: list[list[int]] = []

    for r in rows:
        rid = str(r["id"])
        e = embs[rid]
        h0 = (e["h0"].float() - mean) / std
        hs = (e["h_steps"].float() - mean) / std
        prev = torch.cat([h0.unsqueeze(0), hs[:-1]], dim=0)
        h_list.append(hs)
        dh_list.append(hs - prev)
        vm_list.append(torch.tensor(e["step_valid"], dtype=torch.bool))
        lengths.append(int(hs.shape[0]))
        ys.append(int(r["outcome_y"]))
        fes.append(int(r.get("first_error_step", -1)))
        ids.append(rid)
        tok_lens_list.append([int(x) for x in e.get("step_tok_lens", [0] * int(hs.shape[0]))])

    h_cat = torch.cat(h_list, dim=0).to(device=device, dtype=torch.float32)
    mlp_cat = torch.cat([h_cat, torch.cat(dh_list, dim=0).to(device=device, dtype=torch.float32)], dim=-1)
    vm_cat = torch.cat(vm_list, dim=0).to(device=device)
    offsets = [0]
    for ln in lengths:
        offsets.append(offsets[-1] + ln)

    return {
        "h_cat": h_cat,
        "mlp_cat": mlp_cat,
        "vm_cat": vm_cat,
        "lengths": lengths,
        "offsets": offsets,
        "ys": ys,
        "fes": fes,
        "ids": ids,
        "tok_lens": tok_lens_list,
    }


def _forward_packed(model: nn.Module, kind: str, packed: dict[str, Any], indices: list[int]) -> list[torch.Tensor]:
    offsets = packed["offsets"]
    lengths = packed["lengths"]
    src = packed["h_cat"] if kind == "linear" else packed["mlp_cat"]
    if len(indices) == len(lengths) and indices == list(range(len(lengths))):
        feat = src
        sub_lens = lengths
    else:
        chunks = [src[offsets[i] : offsets[i + 1]] for i in indices]
        feat = torch.cat(chunks, dim=0)
        sub_lens = [lengths[i] for i in indices]
    logits = model(feat) if kind == "linear" else model.forward_flat(feat)
    return list(torch.split(logits, sub_lens))


def _eval_val_objective(
    model: nn.Module,
    kind: str,
    loss_mode: str,
    va_packed: dict[str, Any],
    kappa: float,
) -> tuple[float, float]:
    model.eval()
    n_val = len(va_packed["lengths"])
    offsets = va_packed["offsets"]
    vm_cat = va_packed["vm_cat"]
    ys = va_packed["ys"]
    fes = va_packed["fes"]
    bag_logits: list[float] = []
    step_losses: list[float] = []
    with torch.inference_mode():
        z_list = _forward_packed(model, kind, va_packed, list(range(n_val)))
        for i, z in enumerate(z_list):
            vm = vm_cat[offsets[i] : offsets[i + 1]]
            b = softmin_lse_pool(z, kappa=kappa, valid_mask=vm)
            bag_logits.append(float(b.item()))
            if loss_mode == "step_bce":
                sl, n_sup = prefix_valid_step_bce(z, fes[i], valid_mask=vm)
                step_losses.append(float(sl.item()) / float(max(1, n_sup)))
    val_auc = float(binary_auroc(np.asarray(ys, dtype=np.int64), np.asarray(bag_logits, dtype=np.float64)))
    val_metric = -float(np.mean(step_losses)) if loss_mode == "step_bce" else val_auc
    return val_auc, val_metric


def train_one_head(
    *,
    kind: str,
    loss_mode: str,
    tr_packed: dict[str, Any],
    va_packed: dict[str, Any],
    hidden_size: int,
    seed: int,
    params: dict[str, Any],
    device: torch.device,
    smoke: bool,
) -> tuple[nn.Module, dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    init_bias = float(params.get("init_bias", 0.0))
    kappa = float(params.get("kappa", 1.0))
    if kind == "linear":
        model: nn.Module = StepValueHead(hidden_size=hidden_size, init_bias=init_bias).to(device)
        lr = float(params["lr_linear"])
    else:
        model = FrozenStepMLP(
            hidden_size=hidden_size,
            d_hid=int(params["mlp_hidden"]),
            dropout=float(params["mlp_dropout"]),
            init_bias=init_bias,
        ).to(device)
        lr = float(params["lr_mlp"])

    n_tr = len(tr_packed["lengths"])
    offsets = tr_packed["offsets"]
    vm_cat = tr_packed["vm_cat"]
    ys = tr_packed["ys"]
    fes = tr_packed["fes"]

    epochs = 2 if smoke else int(params["epochs"])
    patience = int(params["patience"])
    batch_size = int(params["batch_size"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(params["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    best_sel = -float("inf")
    best_auc = 0.0
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(n_tr))
        random.shuffle(order)
        for start in range(0, n_tr, batch_size):
            b_idx = order[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            z_list = _forward_packed(model, kind, tr_packed, b_idx)
            losses = []
            for idx_i, z in zip(b_idx, z_list):
                vm = vm_cat[offsets[idx_i] : offsets[idx_i + 1]]
                if loss_mode == "softmin":
                    bag = softmin_lse_pool(z, kappa=kappa, valid_mask=vm)
                    y_t = torch.as_tensor(float(ys[idx_i]), dtype=torch.float32, device=device)
                    losses.append(nn.functional.binary_cross_entropy_with_logits(bag, y_t))
                elif loss_mode == "step_bce":
                    sl, n_sup = prefix_valid_step_bce(z, fes[idx_i], valid_mask=vm)
                    losses.append(sl / float(max(1, n_sup)))
                else:
                    raise ValueError(f"Unknown loss_mode: {loss_mode}")
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(params.get("max_grad_norm", 1.0)))
            opt.step()
        sched.step()

        val_auc, sel_score = _eval_val_objective(model, kind, loss_mode, va_packed, kappa=kappa)
        if sel_score > best_sel + 1e-5:
            best_sel = sel_score
            best_auc = val_auc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {"best_epoch": best_ep, "val_auroc": best_auc, "n_params": sum(p.numel() for p in model.parameters())}


def score_and_evaluate(
    *,
    model: nn.Module,
    kind: str,
    eval_packed: dict[str, dict[str, Any]],
    eval_datasets: dict[str, list[dict[str, Any]]],
    kappa: float,
    save_scores_dir: Path | None = None,
) -> dict[str, Any]:
    """Score all 5 locked eval splits and compute full Step@1, AUROC-1st, PB F1, and FP diagnostics."""
    model.eval()
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    with torch.inference_mode():
        for sname in ALL_EVAL_SPLITS:
            pk = eval_packed[sname]
            n_items = len(pk["lengths"])
            offsets = pk["offsets"]
            vm_cat = pk["vm_cat"]
            z_list = _forward_packed(model, kind, pk, list(range(n_items)))
            recs: list[dict[str, Any]] = []
            for i, z in enumerate(z_list):
                vm = vm_cat[offsets[i] : offsets[i + 1]]
                bag = softmin_lse_pool(z, kappa=kappa, valid_mask=vm)
                recs.append(
                    {
                        "id": pk["ids"][i],
                        "validity_logits": [float(v) for v in z.detach().cpu().tolist()],
                        "bag_logit": float(bag.item()),
                        "step_valid": [bool(v) for v in vm.detach().cpu().tolist()],
                        "step_tok_lens": pk["tok_lens"][i],
                    }
                )
            records_by_split[sname] = recs

            if save_scores_dir is not None:
                end_dir = save_scores_dir / "end"
                end_dir.mkdir(parents=True, exist_ok=True)
                out_jsonl = end_dir / f"{sname}_shard0.jsonl"
                with out_jsonl.open("w", encoding="utf-8") as f:
                    for rec in recs:
                        f.write(json.dumps(rec) + "\n")
                (end_dir / ".scored").write_text("done\n")

    scored_by_split: dict[str, dict[str, dict[str, Any]]] = {
        sname: {r["id"]: r for r in recs} for sname, recs in records_by_split.items()
    }
    diag = summarize_eval_diagnostics(eval_datasets, scored_by_split)

    split_metrics: dict[str, Any] = {}
    for sname in ("actprm_clean_test", "actprm_test", "prm800k_test"):
        ro = diag[sname]["readouts"]
        split_metrics[sname] = {
            rname: {
                "step1": float(ro[rname]["step1"]),
                "auroc_1st": float(ro[rname]["auroc_1st"]),
                "early_step1": float(ro[rname]["step1_early"]),
            }
            for rname in ("prob_drop", "neg_logit", "first_error_post", "logit_drop")
        }
    pb = diag["processbench_test"]
    split_metrics["processbench_test"] = {
        rname: {
            "step1": float(pb["loc_step1_by_readout"][rname]),
            "auroc_1st": float(pb["loc_auroc_by_readout"][rname]),
            "f1": float(pb["f1_youden"] if rname == "prob_drop" else pb["f1_youden_neg_logit"]),
        }
        for rname in ("prob_drop", "neg_logit", "first_error_post", "logit_drop")
    }

    return {
        "val_auroc": float(diag["val_outcome_auroc"]),
        "pb_tau": float(diag["actprm_clean_val"]["thr_youden"]),
        "splits": split_metrics,
        "fp_diag": diag["actprm_clean_test"]["fp_diagnostics"],
        "slice_diag": diag["actprm_clean_test"]["slices_prob_drop"],
    }


def _agg_seeds(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    def _mean_std(vals: list[float]) -> dict[str, float]:
        arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
        if arr.size == 0:
            return {"mean": float("nan"), "std": float("nan")}
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}

    out: dict[str, Any] = {
        "val_auroc": _mean_std([r["val_auroc"] for r in seed_results]),
        "pos_fp": _mean_std([r["fp_diag"]["pos_step_fp_rate_micro"] for r in seed_results]),
        "pos_min_z": _mean_std([r["fp_diag"]["pos_min_z_mean"] for r in seed_results]),
        "splits": {},
    }
    for sname in ("actprm_clean_test", "actprm_test", "prm800k_test", "processbench_test"):
        out["splits"][sname] = {}
        for rname in ("prob_drop", "neg_logit", "first_error_post", "logit_drop"):
            d: dict[str, Any] = {
                "step1": _mean_std([r["splits"][sname][rname]["step1"] for r in seed_results]),
                "auroc_1st": _mean_std([r["splits"][sname][rname]["auroc_1st"] for r in seed_results]),
            }
            if sname == "processbench_test":
                d["f1"] = _mean_std([r["splits"][sname][rname]["f1"] for r in seed_results])
            out["splits"][sname][rname] = d
    return out


def _fmt_ms(d: dict[str, float], show_std: bool = True) -> str:
    m, s = d["mean"], d["std"]
    if not math.isfinite(m):
        return "—"
    if show_std and math.isfinite(s) and s > 0:
        return f"{m:.3f}±{s:.3f}"
    return f"{m:.3f}"


def write_summary_md(results: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = [
        "# C007 Frozen-Activation Layer Ablation vs. LoRA & Oracles (`Qwen3.5-9B`, Soft-Min MIL $\\kappa=1.0$, Mixed)",
        "",
        "## Primary Table (`prob_drop` readout, mean ± std over seeds)",
        "",
        "| Model / Layer | Layer Type | Supervision | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0\\|y=1)` |",
        "| --- | --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |",
    ]
    for anc in C005_LORA_ANCHORS:
        lines.append(
            f"| {anc['label']} | all 32 | {anc['supervision']} | {anc['val_auc']:.4f} | "
            f"{anc['actprm_s1']:.3f} / {anc['actprm_auc']:.3f} | "
            f"{anc['prm_s1']:.3f} / {anc['prm_auc']:.3f} | "
            f"{anc['pb_s1']:.3f} / {anc['pb_auc']:.3f} ({anc['pb_f1']:.3f}) | "
            f"{anc['ac_clean_s1']:.3f} | — |"
        )

    layers = sorted(int(k) for k in results["layers"].keys())
    for head_name, sup_label in (
        ("frozen_mlp_softmin", "Outcome-only (Soft-Min MLP)"),
        ("frozen_linear_softmin", "Outcome-only (Soft-Min Linear)"),
        ("frozen_mlp_step_oracle", "Step labels (Frozen MLP Oracle)"),
    ):
        for l_idx in layers:
            agg = results["layers"][str(l_idx)][head_name]["agg"]
            ap = agg["splits"]["actprm_test"]["prob_drop"]
            prm = agg["splits"]["prm800k_test"]["prob_drop"]
            pb = agg["splits"]["processbench_test"]["prob_drop"]
            ac = agg["splits"]["actprm_clean_test"]["prob_drop"]
            lines.append(
                f"| `{head_name}` L{l_idx:02d} | {_layer_type_label(l_idx)} | {sup_label} | "
                f"{agg['val_auroc']['mean']:.4f} | "
                f"{_fmt_ms(ap['step1'])} / {ap['auroc_1st']['mean']:.3f} | "
                f"{_fmt_ms(prm['step1'])} / {prm['auroc_1st']['mean']:.3f} | "
                f"{_fmt_ms(pb['step1'])} / {pb['auroc_1st']['mean']:.3f} ({pb['f1']['mean']:.3f}) | "
                f"{ac['step1']['mean']:.3f} | {agg['pos_fp']['mean']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## Secondary Readouts (`-z_t` and `first_error_post` Step@1, `frozen_mlp_softmin`)",
            "",
            "| Layer | Layer Type | `-z_t` (AP / PRM / PB) | `prob_drop` (AP / PRM / PB) | `first_error_post` (AP / PRM / PB) | `pos_min_z` |",
            "| --- | --- | :---: | :---: | :---: | ---: |",
        ]
    )
    for l_idx in layers:
        agg = results["layers"][str(l_idx)]["frozen_mlp_softmin"]["agg"]
        def _trip(rname: str) -> str:
            return (
                f"{agg['splits']['actprm_test'][rname]['step1']['mean']:.3f}/"
                f"{agg['splits']['prm800k_test'][rname]['step1']['mean']:.3f}/"
                f"{agg['splits']['processbench_test'][rname]['step1']['mean']:.3f}"
            )
        lines.append(
            f"| L{l_idx:02d} | {_layer_type_label(l_idx)} | {_trip('neg_logit')} | {_trip('prob_drop')} | {_trip('first_error_post')} | {agg['pos_min_z']['mean']:+.2f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    layers_1idx = [int(x) for x in params["layers"]]
    seeds = [int(s) for s in (params["smoke_seeds"] if args.smoke else params["seeds"])]
    save_score_layers = set(int(x) for x in params.get("save_score_layers", [16, 24, 28, 32]))
    kappa = float(params.get("kappa", 1.0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_root = args.out / "embeddings"
    per_layer_dir = args.out / "per_layer"
    per_layer_dir.mkdir(parents=True, exist_ok=True)

    by_ds = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    rows_5k = [json.loads(ln) for ln in Path(by_ds["actprm_clean_mixed_5k_v1"]["splits_file"]).open(encoding="utf-8") if ln.strip()]
    rows_10k = [json.loads(ln) for ln in Path(by_ds["actprm_clean_mixed_10k_v1"]["splits_file"]).open(encoding="utf-8") if ln.strip()]
    train_splits = build_block_ab_splits(rows_5k, rows_10k)
    mixed_pairs = train_splits["block_a_pairs"]
    if args.smoke:
        mixed_pairs = mixed_pairs[: int(params.get("smoke_train_pairs", 8))]
    train_rows = [r for pair in mixed_pairs for r in pair]
    train_ids = [str(r["id"]) for r in train_rows]
    eval_datasets = load_clean_eval_datasets(
        cfg,
        smoke=args.smoke,
        smoke_eval_n=int(params.get("smoke_eval_traces", 16)),
    )

    all_layer_results: dict[str, Any] = {}
    t_all = time.time()

    for l_idx in layers_1idx:
        layer_json = per_layer_dir / f"layer_{l_idx:02d}.json"
        if layer_json.exists() and not args.smoke:
            print(f"[train_eval] L{l_idx:02d}: loading cached {layer_json}", flush=True)
            all_layer_results[str(l_idx)] = json.loads(layer_json.read_text())
            continue

        tl = time.time()
        ldir = emb_root / f"layer_{l_idx:02d}"
        embs_train = torch.load(ldir / "actprm_clean_train.pt", map_location="cpu", weights_only=True)
        mean, std = _compute_train_norm(embs_train, train_ids)
        hidden_size = int(mean.numel())
        tr_packed = _pack_split_tensors(train_rows, embs_train, mean, std, device)
        del embs_train

        eval_packed: dict[str, dict[str, Any]] = {}
        for sname in ALL_EVAL_SPLITS:
            embs_ev = torch.load(ldir / f"{sname}.pt", map_location="cpu", weights_only=True)
            eval_packed[sname] = _pack_split_tensors(eval_datasets[sname], embs_ev, mean, std, device)
            del embs_ev

        layer_out: dict[str, Any] = {"layer": l_idx, "layer_type": _layer_type_label(l_idx)}
        for head_name, kind, loss_mode in HEAD_SPECS:
            seed_runs: list[dict[str, Any]] = []
            for s_i, seed in enumerate(seeds):
                model, tr_meta = train_one_head(
                    kind=kind,
                    loss_mode=loss_mode,
                    tr_packed=tr_packed,
                    va_packed=eval_packed["actprm_clean_val"],
                    hidden_size=hidden_size,
                    seed=seed,
                    params=params,
                    device=device,
                    smoke=args.smoke,
                )
                save_dir = None
                if s_i == 0 and (l_idx in save_score_layers) and head_name in ("frozen_mlp_softmin", "frozen_mlp_step_oracle"):
                    save_dir = args.out / "scores" / f"layer_{l_idx:02d}_{head_name}"
                ev = score_and_evaluate(
                    model=model,
                    kind=kind,
                    eval_packed=eval_packed,
                    eval_datasets=eval_datasets,
                    kappa=kappa,
                    save_scores_dir=save_dir,
                )
                ev["seed"] = seed
                ev["train_meta"] = tr_meta
                seed_runs.append(ev)
            agg = _agg_seeds(seed_runs)
            layer_out[head_name] = {"seeds": seed_runs, "agg": agg}
            ap_s1 = agg["splits"]["actprm_test"]["prob_drop"]["step1"]["mean"]
            prm_s1 = agg["splits"]["prm800k_test"]["prob_drop"]["step1"]["mean"]
            pb_s1 = agg["splits"]["processbench_test"]["prob_drop"]["step1"]["mean"]
            print(
                f"[L{l_idx:02d} {_layer_type_label(l_idx)}] {head_name:24s} | "
                f"val_auc={agg['val_auroc']['mean']:.4f} | prob_drop(AP/PRM/PB)={ap_s1:.3f}/{prm_s1:.3f}/{pb_s1:.3f} | "
                f"pos_fp={agg['pos_fp']['mean']:.3f}",
                flush=True,
            )

        layer_json.write_text(json.dumps(layer_out, indent=2), encoding="utf-8")
        all_layer_results[str(l_idx)] = layer_out
        del tr_packed, eval_packed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[train_eval] L{l_idx:02d} done in {time.time() - tl:.1f}s", flush=True)

    # Identify best frozen_mlp_softmin layer by ActPRM Clean Val AUROC and ensure its scores are saved if not already
    results_payload = {
        "layers": all_layer_results,
        "c005_anchors": C005_LORA_ANCHORS,
        "seeds": seeds,
        "kappa": kappa,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (args.out / "results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    write_summary_md(results_payload, args.out / "summary.md")
    print(f"[frozen_layer_mlp_softmin] ALL DONE in {time.time() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
