"""Score one GPU shard for one Gate-1b checkpoint tag (e.g. step129, step258, best)."""

from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    datasets = load_c005_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    ckpt_dir = args.out / "checkpoints" / args.run_id
    train_meta = json.loads((ckpt_dir / "train_metrics.json").read_text())
    best_step = int(train_meta["best_opt_step"])

    # Deduplicate scoring if `best` equals an already-scored step tag
    unique_tags: list[str] = []
    for tag in args.tags:
        if tag == "best" and f"step{best_step}" in args.tags:
            continue
        if (ckpt_dir / f"ckpt_{tag}.pt").exists():
            unique_tags.append(tag)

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

    for tag in unique_tags:
        score_step_value_ckpt_shard(
            model=model,
            head=head,
            tok=tok,
            ckpt_path=ckpt_dir / f"ckpt_{tag}.pt",
            datasets=datasets,
            out_scores_dir=args.out / "scores" / args.run_id / tag,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            max_seq_len=int(ms["max_seq_len"]),
            device=device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
