"""Score one GPU shard of all eval splits (including actprm_val) for one Gate-2 arm."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import inject_lora
from src.utils.step_value_lora import (
    StepValueHead,
    load_c005_eval_datasets,
    score_step_value_ckpt_shard,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    datasets = load_c005_eval_datasets(
        cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]), include_actprm_val=True
    )

    tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], dtype=torch.bfloat16)
    hidden_size = int(getattr(model.config, "hidden_size", None) or model.config.text_config.hidden_size)
    if hasattr(model, "lm_head"):
        del model.lm_head
    lora_cfg = ms["lora"]
    inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
        adapter_names=("step",),
    )
    model.to(device)
    head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"])).to(device)

    score_step_value_ckpt_shard(
        model=model,
        head=head,
        tok=tok,
        ckpt_path=args.out / "checkpoints" / args.arm / "ckpt_best.pt",
        datasets=datasets,
        out_scores_dir=args.out / "scores" / args.arm,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        max_seq_len=int(ms["max_seq_len"]),
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
