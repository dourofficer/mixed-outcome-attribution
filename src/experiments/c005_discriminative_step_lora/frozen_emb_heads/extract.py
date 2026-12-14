"""Extract frozen Qwen3.5-9B bf16 prompt-end and step-end embeddings for C005 splits.

Inputs
    --config      config.resolved.yaml
    --out         output directory
    --shard-idx   GPU shard index in [0, num_shards)
    --num-shards  total shards
    --smoke       run on small subset

Outputs
    <out>/embeddings/<split>_shard<idx>.pt   dict[id -> {h0: fp16[H], h_steps: fp16[T,H], step_valid, step_tok_lens}]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.gen_ab_lora import format_and_encode_trace
from src.utils.step_value_lora import extract_trace_step_hidden, load_c005_eval_datasets


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_all_splits(cfg: dict, smoke: bool) -> dict[str, list[dict]]:
    params = cfg["params"]
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    prm_rows = _load_jsonl(Path(by_id["prm800k_auto_outcome_1500x8_v1"]["splits_file"]))
    train_rows = sorted([r for r in prm_rows if r["split"] == "train_mc"], key=lambda r: str(r["id"]))
    if smoke:
        n_tr = int(params["smoke_train_traces"])
        pos = [r for r in train_rows if int(r["outcome_y"]) == 1][: n_tr // 2]
        neg = [r for r in train_rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0][: n_tr // 2]
        train_rows = pos + neg
    datasets = load_c005_eval_datasets(cfg, smoke=smoke, smoke_eval_n=int(params["smoke_eval_traces"]))
    return {"prm800k_train": train_rows, **datasets}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ms = cfg["setup"]["model"]["content"]
    max_seq_len = int(ms["max_seq_len"])

    splits = load_all_splits(cfg, smoke=args.smoke)
    emb_dir = args.out / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    # Check if all shards for this rank are already present
    pending = [
        name for name in splits if not (emb_dir / f"{name}_shard{args.shard_idx}.pt").exists()
    ]
    if not pending:
        print(f"[shard {args.shard_idx}] all embedding shards already present, skipping", flush=True)
        return 0

    tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], dtype=torch.bfloat16)
    if hasattr(model, "lm_head"):
        del model.lm_head
    model.eval().to(device)

    for name in pending:
        rows = splits[name]
        shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]
        t0 = time.time()
        payload: dict[str, dict] = {}
        with torch.no_grad():
            for r in tqdm(shard_rows, desc=f"emb {name} s{args.shard_idx}", disable=(args.shard_idx != 0)):
                enc = format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False)
                h0, h_steps, s_valid = extract_trace_step_hidden(model, enc, device)
                payload[str(r["id"])] = {
                    "h0": h0.detach().to(dtype=torch.float16, device="cpu"),
                    "h_steps": h_steps.detach().to(dtype=torch.float16, device="cpu"),
                    "step_valid": list(s_valid),
                    "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
                }
        out_path = emb_dir / f"{name}_shard{args.shard_idx}.pt"
        tmp_path = out_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(out_path)
        print(
            f"[shard {args.shard_idx}] {name}: saved {len(payload)} traces in {(time.time()-t0)/60:.1f}m",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
