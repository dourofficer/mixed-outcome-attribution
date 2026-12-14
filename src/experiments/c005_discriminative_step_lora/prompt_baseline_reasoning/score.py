"""Score frozen Qwen3.5-9B reasoning-mode prompting baseline (enable_thinking=True) on C005 test splits.

Inputs
    --config      config.resolved.yaml
    --out         output directory
    --shard-idx   GPU shard index in [0, num_shards)
    --num-shards  total shards
    --smoke       run small subset (16 traces/split) + verify thinking tokens & throughput

Outputs
    <out>/scores/<split>_shard<idx>.jsonl   lp_none, lp_steps_neutral, n_think_tokens, closed_think, step_tok_lens
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.llm_judge import (
    candidate_logprobs_kv_clone,
    chat_ids,
    cut_thinking,
    format_single_message,
)
from src.utils.step_value_lora import load_c005_eval_datasets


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


def _truncate_prefix(ids: list[int], max_prompt_tokens: int) -> list[int]:
    if len(ids) <= max_prompt_tokens:
        return ids
    head = max_prompt_tokens // 2
    tail = max_prompt_tokens - head
    return ids[:head] + ids[-tail:]


def select_reasoning_eval_splits(cfg: dict, smoke: bool) -> dict[str, list[dict]]:
    """Select locked test splits for reasoning-mode evaluation (optional deterministic stratified cap)."""
    params = cfg["params"]
    ds = load_c005_eval_datasets(cfg, smoke=smoke, smoke_eval_n=int(params["smoke_eval_traces"]))
    # For PRM800K test & ActPRM test, localization only uses labeled failures (outcome_y==0, fe>=0).
    # For ProcessBench test, keep both erroneous and correct traces for official Macro F1.
    out: dict[str, list[dict]] = {}
    out["prm800k_test"] = [
        r for r in ds["prm800k_test"] if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0
    ]
    out["processbench_test"] = list(ds["processbench_test"])
    out["actprm_test"] = [
        r for r in ds["actprm_test"] if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0
    ]

    if not smoke:
        cap = int(params.get("max_traces_per_split", 0))
        if cap > 0:
            rng = random.Random(int(params["seed"]))
            for sname, rows in list(out.items()):
                if len(rows) <= cap:
                    continue
                if sname == "processbench_test":
                    # Stratified equal-per-subset cap preserving err/cor ratio per subset
                    chosen = []
                    per_sub = cap // 4
                    for sub in ("gsm8k", "math", "olympiadbench", "omnimath"):
                        s_err = [r for r in rows if r["subset"] == sub and r["has_error"]]
                        s_cor = [r for r in rows if r["subset"] == sub and not r["has_error"]]
                        rng.shuffle(s_err)
                        rng.shuffle(s_cor)
                        n_err = min(len(s_err), int(round(per_sub * len(s_err) / max(1, len(s_err) + len(s_cor)))))
                        n_cor = min(len(s_cor), per_sub - n_err)
                        chosen.extend(s_err[:n_err] + s_cor[:n_cor])
                    out[sname] = chosen
                else:
                    shuf = list(rows)
                    rng.shuffle(shuf)
                    out[sname] = shuf[:cap]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params = cfg["params"]
    ms = cfg["setup"]["model"]["content"]
    splits = select_reasoning_eval_splits(cfg, smoke=args.smoke)

    tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    think_end_ids = tok.encode("</think>", add_special_tokens=False)
    think_end_id = int(think_end_ids[-1])
    close_suffix_ids = tok.encode("</think>\n\n", add_special_tokens=False)
    stop_ids = {int(tok.eos_token_id)}
    if hasattr(tok, "convert_tokens_to_ids"):
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)

    digits = sorted({tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)})
    none_cand = tok.encode(str(ms["modes"]["direct_neutral"]["none_candidate"]), add_special_tokens=False)
    step_tmpl = str(ms["modes"]["direct_neutral"]["step_candidate"])

    max_prompt_tokens = int(params["max_prompt_tokens"])
    max_think_tokens = int(params["smoke_think_tokens"]) if args.smoke else int(params["max_think_tokens"])
    gen_batch_size = int(params["smoke_batch_size"]) if args.smoke else int(params["gen_batch_size"])
    seed = int(params["seed"]) + args.shard_idx

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], dtype=torch.bfloat16).to(device)
    model.eval()

    scores_dir = args.out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    eos_list = sorted(stop_ids | {think_end_id})

    for split_name, rows in splits.items():
        shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]
        out_path = scores_dir / f"{split_name}_shard{args.shard_idx}.jsonl"
        done = _done_ids(out_path)
        todo = [r for r in shard_rows if str(r["id"]) not in done]
        if not todo:
            print(f"[shard {args.shard_idx}] {split_name}: already done ({len(shard_rows)}/{len(shard_rows)})", flush=True)
            continue

        # Pre-tokenize prompts and sort by length to minimize left-padding waste
        prepared = []
        for r in todo:
            msg = format_single_message(ms["user_message"], r["prompt"], r["steps"])
            pre_ids = _truncate_prefix(
                chat_ids(tok, msg, enable_thinking=True, answer_prefix=""),
                max_prompt_tokens=max_prompt_tokens,
            )
            prepared.append((r, pre_ids))
        prepared.sort(key=lambda x: len(x[1]))

        t0 = time.time()
        total_think_toks = 0
        total_closed = 0
        pbar = tqdm(
            range(0, len(prepared), gen_batch_size),
            desc=f"think {split_name} s{args.shard_idx}",
            disable=(args.shard_idx != 0),
        )
        with out_path.open("a", encoding="utf-8") as fout:
            for start in pbar:
                batch = prepared[start : start + gen_batch_size]
                max_len = max(len(ids) for _, ids in batch)
                in_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
                for b, (_, ids) in enumerate(batch):
                    L = len(ids)
                    in_ids[b, max_len - L :] = torch.tensor(ids, dtype=torch.long, device=device)
                    attn[b, max_len - L :] = 1

                with torch.no_grad():
                    gen_out = model.generate(
                        input_ids=in_ids,
                        attention_mask=attn,
                        max_new_tokens=max_think_tokens,
                        do_sample=True,
                        temperature=float(params["temperature"]),
                        top_p=float(params["top_p"]),
                        top_k=int(params["top_k"]),
                        eos_token_id=eos_list,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )

                for b, (rec, pre_ids) in enumerate(batch):
                    new_ids = gen_out[b, max_len:].detach().cpu().tolist()
                    think_ids, closed = cut_thinking(new_ids, think_end_id=think_end_id, stop_ids=stop_ids)
                    total_think_toks += len(think_ids)
                    total_closed += int(closed)

                    full_prefix = pre_ids + think_ids + close_suffix_ids
                    step_cands = [
                        tok.encode(step_tmpl.format(k=k), add_special_tokens=False)
                        for k in range(1, len(rec["steps"]) + 1)
                    ]
                    all_cands = [none_cand] + step_cands
                    apply_nn = [False] + [True] * len(step_cands)
                    all_lps = candidate_logprobs_kv_clone(
                        model, full_prefix, all_cands, not_next=digits, apply_not_next=apply_nn
                    )
                    step_tok_lens = [len(tok.encode(s, add_special_tokens=False)) for s in rec["steps"]]
                    row_out = {
                        "id": str(rec["id"]),
                        "lp_none": float(all_lps[0]),
                        "lp_steps_neutral": [float(v) for v in all_lps[1:]],
                        "n_think_tokens": int(len(think_ids)),
                        "closed_think": bool(closed),
                        "step_tok_lens": step_tok_lens,
                    }
                    fout.write(json.dumps(row_out) + "\n")
                fout.flush()

        dt = time.time() - t0
        tok_s = total_think_toks / max(1e-6, dt)
        print(
            f"[shard {args.shard_idx}] {split_name}: {len(todo)} traces in {dt/60:.1f}m "
            f"(avg_think={total_think_toks/max(1,len(todo)):.0f} tok, closed={100*total_closed/max(1,len(todo)):.1f}%, {tok_s:.0f} tok/s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
