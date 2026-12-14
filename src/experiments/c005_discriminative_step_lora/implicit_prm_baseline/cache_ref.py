"""Precompute and cache frozen base Qwen3.5-9B reference step log-probs for train + all eval splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.train import (
    build_clean_mixed_pairs,
)
from src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.core import (
    score_batch_step_logprobs,
)
from src.utils.gen_ab_lora import format_and_encode_trace
from src.utils.step_value_lora import pack_encoded_batches


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collect_all_unique_traces(cfg: dict, *, smoke: bool) -> list[dict]:
    """Collect deduplicated traces across Block A train_mc + all 5 eval splits in deterministic ID order."""
    params = cfg["params"]
    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    clean_rows = _load_jsonl(Path(by_id["actprm_clean_mixed_5k_v1"]["splits_file"]))
    train_rows = [r for r in clean_rows if r["split"] == "train_mc"]
    train_pairs = build_clean_mixed_pairs(train_rows)
    if smoke:
        train_pairs = train_pairs[: int(params["smoke_train_pairs"])]

    eval_datasets = load_clean_gate2_eval_datasets(
        cfg, smoke=smoke, smoke_eval_n=int(params["smoke_eval_traces"])
    )

    unique: dict[str, dict] = {}
    for p, n in train_pairs:
        unique.setdefault(str(p["id"]), p)
        unique.setdefault(str(n["id"]), n)
    for rows in eval_datasets.values():
        for r in rows:
            unique.setdefault(str(r["id"]), r)
    return [unique[k] for k in sorted(unique.keys())]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    max_seq_len = int(ms["max_seq_len"])

    cache_dir = args.out / "ref_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"ref_shard{args.shard_idx}.jsonl"

    all_rows = collect_all_unique_traces(cfg, smoke=args.smoke)
    shard_rows = [r for i, r in enumerate(all_rows) if (i % args.num_shards) == args.shard_idx]

    done: set[str] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(str(json.loads(line)["id"]))
                except json.JSONDecodeError:
                    continue
    todo = [r for r in shard_rows if str(r["id"]) not in done]
    if not todo:
        print(f"[cache_ref shard {args.shard_idx}] already complete ({len(done)}/{len(shard_rows)})", flush=True)
        return 0

    tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    load_kwargs: dict = {"dtype": torch.bfloat16}
    if device.type == "cuda":
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], **load_kwargs)
    model.to(device)
    model.eval()

    encs = [
        format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False)
        for r in todo
    ]
    batches = pack_encoded_batches(
        encs,
        max_tokens=int(params.get("max_eval_tokens", 8192)),
        max_bs=int(params.get("max_eval_bs", 16)),
    )
    chunk_size = int(params.get("eval_lm_chunk_size", 512))
    written = 0
    with out_path.open("a", encoding="utf-8") as fout:
        for b_num, b_idx in enumerate(batches, 1):
            b_res = score_batch_step_logprobs(
                model,
                [encs[i] for i in b_idx],
                device,
                pad_token_id=pad_id,
                chunk_size=chunk_size,
            )
            for idx_in_todo, (step_logps, step_lens) in zip(b_idx, b_res):
                r = todo[idx_in_todo]
                rec = {
                    "id": str(r["id"]),
                    "ref_step_logps": step_logps,
                    "ref_total_logp": float(sum(step_logps)),
                    "step_tok_lens": step_lens,
                }
                fout.write(json.dumps(rec) + "\n")
                written += 1
            if (b_num % 50 == 0) or (b_num == len(batches)):
                fout.flush()
                print(
                    f"[cache_ref shard {args.shard_idx}] {len(done) + written}/{len(shard_rows)} traces "
                    f"({(time.time() - t0)/60.0:.1f}m)",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
