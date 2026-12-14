"""Score frozen Qwen3.5-9B zero-shot direct prompting judge on C005 eval splits.

Inputs
    --config      config.resolved.yaml (qwen35_9b_judge_v1 + prm800k/processbench/actprm setups)
    --out         output directory
    --shard-idx   GPU shard index in [0, num_shards)
    --num-shards  total shards
    --smoke       run small subset + verify hybrid-cache exactness against naive uncached forward

Outputs
    <out>/scores/<split>_shard<idx>.jsonl   per-trace neutral ("None" + "Step k") and error-known logprobs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.llm_judge import (
    candidate_logprobs,
    candidate_logprobs_kv_clone,
    chat_ids,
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


def _truncate_chat_prefix(
    tok,
    user_message: str,
    enable_thinking: bool,
    answer_prefix: str,
    max_seq_len: int,
) -> list[int]:
    """Tokenize chat prompt, truncating the middle of user_message only if it exceeds max_seq_len - 16."""
    ids = chat_ids(tok, user_message, enable_thinking=enable_thinking, answer_prefix=answer_prefix)
    limit = max(64, int(max_seq_len) - 16)
    if len(ids) <= limit:
        return ids
    # Preserve the problem start + the closing instruction and assistant header/prefix
    head_keep = limit // 2
    tail_keep = limit - head_keep
    return ids[:head_keep] + ids[-tail_keep:]


def score_trace_neutral(
    model,
    tok,
    rec: dict,
    ms: dict,
    digits: list[int],
    max_seq_len: int,
    verify_naive: bool = False,
) -> tuple[float, list[float]]:
    """Score log P("None") and log P("Step k") for k=1..T under the neutral prompt."""
    spec = ms["modes"]["direct_neutral"]
    msg = format_single_message(ms["user_message"], rec["prompt"], rec["steps"])
    pre_ids = _truncate_chat_prefix(
        tok, msg, bool(spec["enable_thinking"]), str(spec.get("answer_prefix", "")), max_seq_len
    )
    none_cand = tok.encode(str(spec["none_candidate"]), add_special_tokens=False)
    step_cands = [
        tok.encode(str(spec["step_candidate"]).format(k=k), add_special_tokens=False)
        for k in range(1, len(rec["steps"]) + 1)
    ]

    all_cands = [none_cand] + step_cands
    apply_nn = [False] + [True] * len(step_cands)
    all_lps = candidate_logprobs_kv_clone(model, pre_ids, all_cands, not_next=digits, apply_not_next=apply_nn)
    lp_none = float(all_lps[0])
    lp_steps = all_lps[1:]

    if verify_naive:
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ref_none = float(candidate_logprobs(model, pre_ids, [none_cand], pad_id, 8192, not_next=None)[0])
        # Unbatched (zero-padding) exact reference for hybrid GatedDeltaNet models
        ref_steps = np.array(
            [float(candidate_logprobs(model, pre_ids, [c], pad_id, 8192, not_next=digits)[0]) for c in step_cands[: min(3, len(step_cands))]],
            dtype=np.float64,
        )
        diff_none = abs(lp_none - ref_none)
        diff_steps = float(np.max(np.abs(lp_steps[: len(ref_steps)] - ref_steps)))
        if max(diff_none, diff_steps) > 0.25:
            raise AssertionError(
                f"Hybrid cache mismatch on neutral prompt: diff_none={diff_none:.4f}, diff_steps={diff_steps:.4f}"
            )
        print(
            f"[verify_naive] neutral cache check passed: diff_none={diff_none:.5f}, diff_steps={diff_steps:.5f}",
            flush=True,
        )

    return lp_none, lp_steps.tolist()


def score_trace_error_known(
    model,
    tok,
    rec: dict,
    ms: dict,
    digits: list[int],
    max_seq_len: int,
    verify_naive: bool = False,
) -> list[float]:
    """Score log P(" k" | prefix + "Step") under the error-known prompt (matches qwen3_8b_judge_v1)."""
    spec = ms["modes"]["direct_error_known"]
    msg = format_single_message(ms["error_known_user_message"], rec["prompt"], rec["steps"])
    pre_ids = _truncate_chat_prefix(
        tok, msg, bool(spec["enable_thinking"]), str(spec.get("answer_prefix", "")), max_seq_len
    )
    step_cands = [
        tok.encode(str(spec["step_candidate"]).format(k=k), add_special_tokens=False)
        for k in range(1, len(rec["steps"]) + 1)
    ]
    lp_steps = candidate_logprobs_kv_clone(model, pre_ids, step_cands, not_next=digits)

    if verify_naive:
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ref_steps = np.array(
            [float(candidate_logprobs(model, pre_ids, [c], pad_id, 8192, not_next=digits)[0]) for c in step_cands[: min(3, len(step_cands))]],
            dtype=np.float64,
        )
        diff_steps = float(np.max(np.abs(lp_steps[: len(ref_steps)] - ref_steps)))
        if diff_steps > 0.25:
            raise AssertionError(f"Hybrid cache mismatch on error_known prompt: diff_steps={diff_steps:.4f}")
        print(f"[verify_naive] error_known cache check passed: diff_steps={diff_steps:.5f}", flush=True)

    return lp_steps.tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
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
    model = AutoModelForCausalLM.from_pretrained(ms["model_path"], dtype=torch.bfloat16).to(device).eval()

    digits = sorted({i for d in "0123456789" for i in tok.encode(d, add_special_tokens=False)})
    datasets = load_c005_eval_datasets(cfg, smoke=args.smoke, smoke_eval_n=int(params["smoke_eval_traces"]))

    scores_dir = args.out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    verified_cache = not (args.smoke and args.shard_idx == 0)

    t0 = time.time()
    for split_name, rows in datasets.items():
        shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]
        out_path = scores_dir / f"{split_name}_shard{args.shard_idx}.jsonl"
        done = _done_ids(out_path)
        todo = [r for r in shard_rows if str(r["id"]) not in done]
        bar = tqdm(
            total=len(shard_rows),
            initial=len(shard_rows) - len(todo),
            desc=f"prompt/{split_name}[s{args.shard_idx}]",
        )
        with out_path.open("a", encoding="utf-8") as f:
            for rec in todo:
                verify_now = not verified_cache
                lp_none, lp_steps_neutral = score_trace_neutral(
                    model, tok, rec, ms, digits, max_seq_len, verify_naive=verify_now
                )
                is_failed = (
                    bool(rec.get("has_error", False))
                    if split_name == "processbench_test"
                    else (int(rec.get("outcome_y", 0)) == 0 and int(rec.get("first_error_step", -1)) >= 0)
                )
                lp_steps_err = (
                    score_trace_error_known(model, tok, rec, ms, digits, max_seq_len, verify_naive=verify_now)
                    if is_failed
                    else None
                )
                if verify_now:
                    verified_cache = True

                step_tok_lens = [len(tok.encode(str(s), add_special_tokens=False)) for s in rec["steps"]]
                row = {
                    "id": str(rec["id"]),
                    "split": split_name,
                    "num_steps": len(rec["steps"]),
                    "lp_none": lp_none,
                    "lp_steps_neutral": lp_steps_neutral,
                    "lp_steps_error_known": lp_steps_err,
                    "step_tok_lens": step_tok_lens,
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                bar.update(1)
        bar.close()

    print(
        f"[shard {args.shard_idx}/{args.num_shards}] prompt_baseline scoring complete in {(time.time() - t0)/60.0:.2f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
