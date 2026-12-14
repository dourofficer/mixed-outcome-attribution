"""Score a Clean Gate-2 checkpoint across PRM800K, ProcessBench, locked ActPRM, and clean ActPRM val/test."""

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


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_clean_gate2_eval_datasets(cfg: dict, *, smoke: bool, smoke_eval_n: int) -> dict[str, list[dict]]:
    datasets = load_c005_eval_datasets(cfg, smoke=smoke, smoke_eval_n=smoke_eval_n, include_actprm_val=False)
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    clean_rows = _load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
    clean_val = sorted([r for r in clean_rows if r["split"] == "val"], key=lambda r: str(r["id"]))
    clean_test = sorted([r for r in clean_rows if r["split"] == "test"], key=lambda r: str(r["id"]))
    if smoke:
        pos_v = [r for r in clean_val if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
        neg_v = [r for r in clean_val if int(r["outcome_y"]) == 0][: smoke_eval_n // 2]
        clean_val = pos_v + neg_v
        pos_t = [r for r in clean_test if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
        neg_t = [r for r in clean_test if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0][
            : smoke_eval_n // 2
        ]
        clean_test = pos_t + neg_t
    datasets["actprm_clean_val"] = clean_val
    datasets["actprm_clean_test"] = clean_test
    return datasets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", required=True)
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

    score_step_value_ckpt_shard(
        model=model,
        head=head,
        tok=tok,
        ckpt_path=ckpt_path,
        datasets=datasets,
        out_scores_dir=out_dir,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        max_seq_len=int(ms["max_seq_len"]),
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
