"""Score one trained C005 discriminative step-validity LoRA arm across all 4 eval splits.

Inputs
    --config      config.resolved.yaml
    --out         output directory
    --arm         arm name (pooled_survival, within_task_hybrid, divergence_aligned)
    --shard-idx   shard index in [0, num_shards)
    --num-shards  total shards
    --smoke       use smoke eval subset

Outputs
    <out>/scores/<arm>/<split>_shard<idx>.jsonl   per-trace validity logits z_t and step_tok_lens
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

from src.utils.gen_ab_lora import format_and_encode_trace, inject_lora, set_active_adapter
from src.utils.step_value_lora import (
    StepValueHead,
    extract_trace_step_hidden,
    load_c005_eval_datasets,
    load_step_value_ckpt,
)


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(str(json.loads(line)["id"]))
            except json.JSONDecodeError:
                continue
    return done


def _get_hidden_size(model: torch.nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size") and cfg.hidden_size is not None:
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError(f"Could not determine hidden_size from config {type(cfg).__name__}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ms = cfg["setup"]["model"]["content"]
    params = cfg["params"]
    max_seq_len = int(ms["max_seq_len"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(ms["model_path"])
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], dtype=torch.bfloat16)
    hidden_size = _get_hidden_size(model)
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
    head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"]))

    ckpt_path = args.out / "checkpoints" / args.arm / "ckpt_best.pt"
    load_step_value_ckpt(model, head, "step", ckpt_path)
    set_active_adapter(model, "step", trainable=False)
    model.to(device).eval()
    head.to(device).eval()

    datasets = load_c005_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))
    scores_dir = args.out / "scores" / args.arm
    scores_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with torch.no_grad():
        for split_name, rows in datasets.items():
            shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]
            out_path = scores_dir / f"{split_name}_shard{args.shard_idx}.jsonl"
            done = _done_ids(out_path)
            todo = [r for r in shard_rows if str(r["id"]) not in done]
            bar = tqdm(
                total=len(shard_rows),
                initial=len(shard_rows) - len(todo),
                desc=f"{args.arm}/{split_name}[s{args.shard_idx}]",
            )
            with out_path.open("a", encoding="utf-8") as f:
                for rec in todo:
                    enc = format_and_encode_trace(
                        rec["prompt"], rec["steps"], tok, max_seq_len=max_seq_len, append_eos=False
                    )
                    _, s_hid, _ = extract_trace_step_hidden(model, enc, device)
                    z = head(s_hid).detach().cpu().tolist()
                    step_tok_lens = [int(e - s) for s, e in enc.step_spans]
                    row = {
                        "id": str(rec["id"]),
                        "split": split_name,
                        "num_steps": len(rec["steps"]),
                        "validity_logits": z,
                        "step_tok_lens": step_tok_lens,
                        "truncated": bool(enc.truncated),
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    bar.update(1)
            bar.close()

    print(
        f"[{args.arm} shard {args.shard_idx}/{args.num_shards}] scoring done in {(time.time()-t0)/60.0:.2f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
