"""Score a saved C006 v2 M3 checkpoint (ep0, ep1, ep2) across all 4 OOD agentic benchmarks (sharded by GPU).

Inputs
    config          resolved YAML config
    out             experiment output directory containing checkpoints/ckpt_<tag>.pt
    tag             checkpoint tag (ep0, ep1, ep2)
    shard_idx       GPU shard index
    num_shards      total GPU shards

Outputs
    scores/<tag>/shard_<idx>.jsonl  per-trace validity_logits, bag_logit, scoreable_mask, step_tok_lens
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.agentic_m3 import (
    aggregate_softmin_lse,
    format_and_encode_agentic_trace,
    load_agentic_m3_ckpt,
)
from src.utils.gen_ab_lora import inject_lora, set_active_adapter
from src.utils.step_value_lora import StepValueHead, extract_trace_step_hidden


EVAL_SPLITS = (
    "who_and_when_hc",
    "traceelephant_m1_gaia",
    "traceelephant_m1_ab",
    "mp_bench_m1_gaia",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _get_hidden_size(model: torch.nn.Module) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise AttributeError("Cannot determine hidden_size from model config")


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    by_ds = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    eval_dir = Path(params["smoke_eval_dir"] if args.smoke else by_ds["agentic_eval_benchmarks_v1"]["output_dir"])

    score_dir = args.out / "scores" / args.tag
    score_dir.mkdir(parents=True, exist_ok=True)
    shard_path = score_dir / f"shard_{args.shard_idx}.jsonl"
    done_marker = score_dir / f".shard_{args.shard_idx}.done"
    if done_marker.exists() and shard_path.exists():
        print(f"[score {args.tag} shard {args.shard_idx}] already done, skipping.", flush=True)
        return 0

    all_items: list[tuple[str, dict[str, Any]]] = []
    for sname in EVAL_SPLITS:
        rows = _load_jsonl(eval_dir / f"{sname}.jsonl")
        if args.smoke:
            rows = rows[: int(params["smoke_eval_per_split"])]
        for r in rows:
            all_items.append((sname, r))

    my_items = all_items[args.shard_idx :: args.num_shards]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if device.type == "cuda":
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], **load_kwargs)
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
    set_active_adapter(model, "step", trainable=False)
    head = StepValueHead(hidden_size=hidden_size, init_bias=float(params["init_bias"]))

    ckpt_path = args.out / "checkpoints" / f"ckpt_{args.tag}.pt"
    load_agentic_m3_ckpt(model, head, adapter_name="step", path=ckpt_path)
    model.to(device).eval()
    head.to(device).eval()

    trunc_cfg = ms["step_truncation"]
    eval_max_seq_len = int(params["smoke_eval_max_seq_len"] if args.smoke else ms["eval_max_seq_len"])
    kappa = float(params["softmin_kappa"])

    t0 = time.time()
    out_rows: list[dict[str, Any]] = []
    for sname, rec in tqdm(my_items, desc=f"score {args.tag} [{args.shard_idx}/{args.num_shards}]", disable=False):
        enc = format_and_encode_agentic_trace(
            rec["prompt"],
            rec["steps"],
            tok,
            max_seq_len=eval_max_seq_len,
            obs_max_tokens=int(trunc_cfg["obs_max_tokens"]),
            reason_max_tokens=int(trunc_cfg["reason_max_tokens"]),
            head_ratio=float(trunc_cfg["head_ratio"]),
            obs_agents=trunc_cfg["obs_agents"],
            dynamic_shrink_to_fit=bool(trunc_cfg["dynamic_shrink_to_fit"]),
            append_eos=False,
        )
        _, step_hidden, step_valid = extract_trace_step_hidden(model, enc, device)
        z = head(step_hidden)
        sc_mask = rec["scoreable_mask"]
        valid_bool = [bool(sv and sm) for sv, sm in zip(step_valid, sc_mask)]
        vmask = torch.tensor(valid_bool, dtype=torch.bool, device=device)
        if not bool(vmask.any().item()):
            vmask = torch.tensor(step_valid, dtype=torch.bool, device=device)
        bag_logit = aggregate_softmin_lse(z, valid_mask=vmask, kappa=kappa)
        if len(enc.input_ids) > 16000 and device.type == "cuda":
            torch.cuda.empty_cache()

        out_rows.append(
            {
                "split": sname,
                "id": str(rec["id"]),
                "validity_logits": [float(v) for v in z.detach().cpu().tolist()],
                "bag_logit": float(bag_logit.detach().cpu().item()),
                "step_valid": list(step_valid),
                "scoreable_mask": list(sc_mask),
                "seq_len": len(enc.input_ids),
                "truncated": bool(enc.truncated),
                "step_tok_lens": [int(e - s) for s, e in enc.step_spans],
            }
        )

    peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    with shard_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")
    done_marker.write_text(f"{len(out_rows)} traces in {time.time()-t0:.1f}s (peak {peak_gb:.1f}GB)\n", encoding="utf-8")
    print(
        f"[score {args.tag} shard {args.shard_idx}] wrote {len(out_rows)} rows in {time.time()-t0:.1f}s (peak {peak_gb:.1f}GB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
