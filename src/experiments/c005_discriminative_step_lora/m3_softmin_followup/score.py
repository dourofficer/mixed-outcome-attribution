"""Score an M3 follow-up checkpoint (m3_softmin_disjoint / m3_softmin_match) across all 5 eval splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.m3_softmin_followup.train import (
    BASE_MIL_ARM,
    FOLLOWUP_ARMS,
)
from src.experiments.c005_discriminative_step_lora.mil_pooling_baselines.score import (
    score_mil_ckpt_shard,
)
from src.utils.gen_ab_lora import inject_lora
from src.utils.step_value_lora import StepValueHead


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=FOLLOWUP_ARMS, required=True)
    ap.add_argument("--tag", choices=("end", "best_auroc"), required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    ckpt_name = "ckpt_end.pt" if args.tag == "end" else "ckpt_best_auroc.pt"
    ckpt_path = args.out / "checkpoints" / args.arm / ckpt_name
    out_dir = args.out / "scores" / args.arm / args.tag
    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    load_kwargs: dict = {"dtype": torch.bfloat16}
    if device.type == "cuda":
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], **load_kwargs)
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

    score_mil_ckpt_shard(
        arm=BASE_MIL_ARM,
        model=model,
        head=head,
        tok=tok,
        ckpt_path=ckpt_path,
        datasets=datasets,
        out_scores_dir=out_dir,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        max_seq_len=int(ms["max_seq_len"]),
        kappa=float(params["softmin_kappa"]),
        device=device,
        max_eval_tokens=int(params.get("max_eval_tokens", 8192)),
        max_eval_bs=int(params.get("max_eval_bs", 16)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
