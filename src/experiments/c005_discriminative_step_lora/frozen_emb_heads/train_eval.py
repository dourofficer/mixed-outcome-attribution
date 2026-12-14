"""Train & evaluate 5-seed frozen Qwen3.5-9B classifier-head baselines (linear & 2-layer MLP).

Inputs
    --config   config.resolved.yaml
    --out      output directory containing embeddings/<split>_shard*.pt
    --smoke    run minimal epochs/seeds

Outputs
    <out>/results.json   per-seed & mean/std metrics across PRM800K, ProcessBench, and ActPRM
    <out>/summary.md     human-readable comparison table
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.utils.prefix_survival import outcome_class_weights
from src.utils.step_value_lora import (
    StepValueHead,
    evaluate_validity_scores,
    load_c005_eval_datasets,
    prefix_valid_step_bce,
    survival_nll_from_validity_logits,
)


class FrozenStepMLP(nn.Module):
    """2-layer per-step MLP on [h_t, h_t - h_{t-1}] (no cross-step attention, matching StepLocalHazard)."""

    def __init__(self, hidden_size: int, d_hid: int = 256, dropout: float = 0.2, init_bias: float = 2.2) -> None:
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

    def forward(self, h0: torch.Tensor, h_steps: torch.Tensor) -> torch.Tensor:
        """Map prompt state [H] and step states [T, H] -> validity logits [T]."""
        prev = torch.cat([h0.unsqueeze(0), h_steps[:-1]], dim=0)
        feat = torch.cat([h_steps, h_steps - prev], dim=-1).float()
        return self.net(feat).squeeze(-1)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_emb_split(emb_dir: Path, split_name: str, expected_ids: set[str]) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    for p in sorted(emb_dir.glob(f"{split_name}_shard*.pt")):
        part = torch.load(p, map_location="cpu", weights_only=True)
        by_id.update(part)
    missing = expected_ids - set(by_id.keys())
    if missing:
        raise RuntimeError(f"embeddings/{split_name}: missing {len(missing)}/{len(expected_ids)} traces")
    return by_id


def _compute_norm_stats(train_embs: dict[str, dict], train_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Channel-wise mean and std computed strictly on PRM800K train step embeddings."""
    total_sum = None
    total_sq = None
    count = 0
    for rid in train_ids:
        x = train_embs[rid]["h_steps"].float()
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
    std = torch.sqrt(var)
    return mean, std


def _forward_head(model: nn.Module, kind: str, h0: torch.Tensor, h_steps: torch.Tensor) -> torch.Tensor:
    if kind == "linear":
        return model(h_steps)
    return model(h0, h_steps)


def train_one_head(
    *,
    arm_name: str,
    kind: str,
    loss_mode: str,
    train_rows: list[dict],
    val_rows: list[dict],
    embs_train: dict[str, dict],
    embs_val: dict[str, dict],
    mean: torch.Tensor,
    std: torch.Tensor,
    w_pos: float,
    w_neg: float,
    seed: int,
    params: dict,
    device: torch.device,
    smoke: bool,
) -> tuple[nn.Module, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    hidden_size = int(mean.numel())
    init_bias = float(params["init_bias"])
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

    mean_d = mean.to(device)
    std_d = std.to(device)

    # Pre-move normalized tensors to GPU for blazing-fast multi-seed training (~2s/epoch)
    def _prep(rows: list[dict], embs: dict[str, dict]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]]:
        out = []
        for r in rows:
            e = embs[str(r["id"])]
            h0 = (e["h0"].to(device=device, dtype=torch.float32) - mean_d) / std_d
            hs = (e["h_steps"].to(device=device, dtype=torch.float32) - mean_d) / std_d
            vm = torch.tensor(e["step_valid"], dtype=torch.bool, device=device)
            out.append((h0, hs, vm, int(r["outcome_y"]), int(r["first_error_step"])))
        return out

    tr_data = _prep(train_rows, embs_train)
    va_data = _prep(val_rows, embs_val)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(params["weight_decay"]))
    epochs = 2 if smoke else int(params["epochs"])
    patience = int(params["patience"])
    batch_size = int(params["batch_size"])

    best_val = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(tr_data)))
        random.shuffle(order)
        for a in range(0, len(order), batch_size):
            batch_idx = order[a : a + batch_size]
            opt.zero_grad(set_to_none=True)
            losses = []
            for idx in batch_idx:
                h0, hs, vm, y, fe = tr_data[idx]
                z = _forward_head(model, kind, h0, hs)
                if loss_mode == "survival":
                    nll, _ = survival_nll_from_validity_logits(z, float(y), valid_mask=vm)
                    w = w_pos if y == 1 else w_neg
                    losses.append(nll * float(w))
                else:
                    nll, n_sup = prefix_valid_step_bce(z, fe, valid_mask=vm)
                    if n_sup > 0:
                        losses.append(nll)
            if losses:
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for h0, hs, vm, y, fe in va_data:
                z = _forward_head(model, kind, h0, hs)
                if loss_mode == "survival":
                    nll, _ = survival_nll_from_validity_logits(z, float(y), valid_mask=vm)
                    w = w_pos if y == 1 else w_neg
                    val_losses.append(float((nll * float(w)).item()))
                else:
                    nll, n_sup = prefix_valid_step_bce(z, fe, valid_mask=vm)
                    if n_sup > 0:
                        val_losses.append(float(nll.item()))
        v_metric = float(np.mean(val_losses)) if val_losses else float("inf")
        if v_metric < best_val - 1e-5:
            best_val = v_metric
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {
        "arm": arm_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


@torch.no_grad()
def score_all_eval(
    model: nn.Module,
    kind: str,
    datasets: dict[str, list[dict]],
    embs_by_split: dict[str, dict[str, dict]],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> dict[str, dict[str, dict]]:
    mean_d = mean.to(device)
    std_d = std.to(device)
    scored: dict[str, dict[str, dict]] = {}
    for sname, rows in datasets.items():
        embs = embs_by_split[sname]
        sp_out: dict[str, dict] = {}
        for r in rows:
            rid = str(r["id"])
            e = embs[rid]
            h0 = (e["h0"].to(device=device, dtype=torch.float32) - mean_d) / std_d
            hs = (e["h_steps"].to(device=device, dtype=torch.float32) - mean_d) / std_d
            z = _forward_head(model, kind, h0, hs).detach().cpu().numpy().tolist()
            sp_out[rid] = {"id": rid, "validity_logits": z, "step_tok_lens": e["step_tok_lens"]}
        scored[sname] = sp_out
    return scored


def _agg_seed_metrics(seed_results: list[dict]) -> dict[str, dict[str, float]]:
    def _extract(d: dict) -> dict[str, float]:
        return {
            "val_auroc": float(d["val"]["val_outcome_auroc_surv"]),
            "prm_step1": float(d["prm800k_test"]["first_error_post"]["overall"]["all"]["step1"]),
            "prm_early": float(d["prm800k_test"]["first_error_post"]["overall"]["early"]["step1"]),
            "prm_auroc1": float(d["prm800k_test"]["first_error_post"]["overall"]["all"]["auroc_1st"]),
            "prm_offset": float(d["prm800k_test"]["first_error_post"]["overall"]["all"]["offset"]),
            "prm_phat0": float(d["prm800k_test"]["first_error_post"]["strata"]["p_hat_0"]["all"]["step1"])
            if "p_hat_0" in d["prm800k_test"]["first_error_post"]["strata"]
            else float("nan"),
            "prm_mixed": float(d["prm800k_test"]["first_error_post"]["strata"]["mixed"]["all"]["step1"])
            if "mixed" in d["prm800k_test"]["first_error_post"]["strata"]
            else float("nan"),
            "pb_loc": float(d["processbench_test"]["localization"]["first_error_post"]["overall"]["step1"]),
            "pb_f1_youden": float(d["processbench_test"]["f1_surv_youden"]["macro_f1"]["f1"]),
            "pb_f1_rawf1": float(d["processbench_test"]["f1_surv_rawf1"]["macro_f1"]["f1"]),
            "act_step1": float(d["actprm_test"]["first_error_post"]["overall"]["all"]["step1"]),
            "act_early": float(d["actprm_test"]["first_error_post"]["overall"]["early"]["step1"]),
        }

    rows = [_extract(sr) for sr in seed_results]
    out: dict[str, dict[str, float]] = {}
    for k in rows[0]:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    prm_rows = _load_jsonl(Path(by_id["prm800k_auto_outcome_1500x8_v1"]["splits_file"]))
    train_rows = sorted([r for r in prm_rows if r["split"] == "train_mc"], key=lambda r: str(r["id"]))
    if args.smoke:
        n_tr = int(params["smoke_train_traces"])
        pos = [r for r in train_rows if int(r["outcome_y"]) == 1][: n_tr // 2]
        neg = [r for r in train_rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0][: n_tr // 2]
        train_rows = pos + neg

    datasets = load_c005_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))
    emb_dir = args.out / "embeddings"
    embs_train = _load_emb_split(emb_dir, "prm800k_train", {str(r["id"]) for r in train_rows})
    embs_eval = {
        name: _load_emb_split(emb_dir, name, {str(r["id"]) for r in rows}) for name, rows in datasets.items()
    }

    mean, std = _compute_norm_stats(embs_train, [str(r["id"]) for r in train_rows])
    y_arr = np.array([int(r["outcome_y"]) for r in train_rows], dtype=np.int64)
    w_pos, w_neg = outcome_class_weights(y_arr)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    seeds = [0, 1] if args.smoke else [int(s) for s in params["seeds"]]
    arms_spec = [
        ("frozen_linear_surv", "linear", "survival"),
        ("frozen_mlp_surv", "mlp", "survival"),
        ("frozen_mlp_step_oracle", "mlp", "step_bce"),
    ]

    results: dict = {"smoke": args.smoke, "seeds": seeds, "arms": {}}
    for arm_name, kind, loss_mode in arms_spec:
        per_seed = []
        meta_list = []
        for s in seeds:
            model, meta = train_one_head(
                arm_name=arm_name,
                kind=kind,
                loss_mode=loss_mode,
                train_rows=train_rows,
                val_rows=datasets["prm800k_val"],
                embs_train=embs_train,
                embs_val=embs_eval["prm800k_val"],
                mean=mean,
                std=std,
                w_pos=float(w_pos),
                w_neg=float(w_neg),
                seed=s,
                params=params,
                device=device,
                smoke=args.smoke,
            )
            scored = score_all_eval(model, kind, datasets, embs_eval, mean, std, device)
            ev = evaluate_validity_scores(
                datasets,
                scored,
                cal_split="prm800k_val",
                w_pos=float(w_pos) if loss_mode == "survival" else 1.0,
                w_neg=float(w_neg) if loss_mode == "survival" else 1.0,
            )
            per_seed.append(ev)
            meta_list.append(meta)
        agg = _agg_seed_metrics(per_seed)
        results["arms"][arm_name] = {
            "n_params": meta_list[0]["n_params"],
            "train_meta": meta_list,
            "aggregate": agg,
            "per_seed": per_seed,
        }
        print(
            f"[{arm_name:22s}] ({meta_list[0]['n_params']:,} params) | "
            f"val_auc={agg['val_auroc']['mean']:.3f} | "
            f"PRM={agg['prm_step1']['mean']:.3f}±{agg['prm_step1']['std']:.3f} | "
            f"PB_loc={agg['pb_loc']['mean']:.3f}±{agg['pb_loc']['std']:.3f} | "
            f"PB_F1(Y)={agg['pb_f1_youden']['mean']:.3f}±{agg['pb_f1_youden']['std']:.3f} | "
            f"ActPRM={agg['act_step1']['mean']:.3f}±{agg['act_step1']['std']:.3f}",
            flush=True,
        )

    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    lines = [
        "# C005 Gate-1b: Frozen Qwen3.5-9B Embedding Classifier-Head Baselines",
        "",
        f"Seeds: `{seeds}` (mean ± std). Primary locked readout: `first_error_post`.",
        "",
        "| Arm | Params | Val AUROC | PRM800K Step@1 (early) | PRM800K AUROC-1st | PB OOD Loc | PB Macro F1 (Youden / raw-F1) | ActPRM OOD Step@1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, d in results["arms"].items():
        a = d["aggregate"]
        lines.append(
            f"| `{arm_name}` | {d['n_params']:,} | {a['val_auroc']['mean']:.3f} | "
            f"**{a['prm_step1']['mean']:.3f}±{a['prm_step1']['std']:.3f}** ({a['prm_early']['mean']:.3f}) | "
            f"{a['prm_auroc1']['mean']:.3f} | {a['pb_loc']['mean']:.3f}±{a['pb_loc']['std']:.3f} | "
            f"{a['pb_f1_youden']['mean']:.3f}±{a['pb_f1_youden']['std']:.3f} / {a['pb_f1_rawf1']['mean']:.3f} | "
            f"{a['act_step1']['mean']:.3f}±{a['act_step1']['std']:.3f} |"
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
