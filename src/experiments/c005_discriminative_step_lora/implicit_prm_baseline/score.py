"""Score an Implicit PRM checkpoint across all 5 evaluation splits using cached reference log-probs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.core import (
    IMPLICIT_PRM_ARMS,
    load_ref_cache,
    score_batch_step_logprobs,
)
from src.utils.gen_ab_lora import format_and_encode_trace, inject_lora, load_lora_adapter, set_active_adapter
from src.utils.step_value_lora import pack_encoded_batches


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=IMPLICIT_PRM_ARMS, required=True)
    ap.add_argument("--tag", choices=("end", "best_auroc"), required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    beta = float(params["beta"])
    max_seq_len = int(ms["max_seq_len"])
    ckpt_name = "ckpt_end.pt" if args.tag == "end" else "ckpt_best_auroc.pt"
    ckpt_path = args.out / "checkpoints" / args.arm / ckpt_name
    out_scores_dir = args.out / "scores" / args.arm / args.tag
    out_scores_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_clean_gate2_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))
    expected_ids = {str(r["id"]) for rows in datasets.values() for r in rows}
    ref_cache = load_ref_cache(args.out / "ref_cache", expected_ids=expected_ids)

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
    lora_cfg = ms["lora"]
    inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
        adapter_names=("prm",),
    )
    load_lora_adapter(model, "prm", ckpt_path)
    set_active_adapter(model, "prm", trainable=False)
    model.to(device)
    model.eval()

    max_eval_tokens = int(params.get("max_eval_tokens", 8192))
    max_eval_bs = int(params.get("max_eval_bs", 16))
    eval_chunk_size = int(params.get("eval_lm_chunk_size", 512))

    for split_name, rows in datasets.items():
        shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]
        out_path = out_scores_dir / f"{split_name}_shard{args.shard_idx}.jsonl"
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
            continue
        encs = [
            format_and_encode_trace(r["prompt"], r["steps"], tok, max_seq_len=max_seq_len, append_eos=False)
            for r in todo
        ]
        batches = pack_encoded_batches(encs, max_tokens=max_eval_tokens, max_bs=max_eval_bs)
        with out_path.open("a", encoding="utf-8") as fout:
            for b_idx in batches:
                b_res = score_batch_step_logprobs(
                    model,
                    [encs[i] for i in b_idx],
                    device,
                    pad_token_id=pad_id,
                    chunk_size=eval_chunk_size,
                )
                for idx_in_todo, (pol_logps, step_lens) in zip(b_idx, b_res):
                    rid = str(todo[idx_in_todo]["id"])
                    ref_rec = ref_cache[rid]
                    traj_r = beta * float(sum(pol_logps) - float(ref_rec["ref_total_logp"]))
                    rec_out = {
                        "id": rid,
                        "pol_step_logps": pol_logps,
                        "ref_step_logps": ref_rec["ref_step_logps"],
                        "step_tok_lens": step_lens,
                        "beta": beta,
                        "traj_reward": traj_r,
                    }
                    fout.write(json.dumps(rec_out) + "\n")
            fout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
