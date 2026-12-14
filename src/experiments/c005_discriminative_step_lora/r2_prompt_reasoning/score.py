"""Score frozen Qwen3.5-9B reasoning-mode prompting baseline (R2: enable_thinking=True, 4096-token cap).

Evaluates failed-trace earliest-error localization across all 4 C005 benchmarks:
  - actprm_clean_test (846 failed traces; primary)
  - prm800k_test      (2,013 failed traces)
  - processbench_test (2,221 failed traces)
  - actprm_test_extra (878 remaining locked actprm_test failed traces not already in actprm_clean_test)

Uses frozen `setup/model/qwen35_9b_judge_v1.yaml` `error_known_user_message` with `enable_thinking=True`,
capped at `max_think_tokens` (4096), followed by exact prefix-cached candidate log-probability scoring
over `" 1".." T"` after `</think>\\n\\nStep` (matching `direct_error_known` with `not_next=digits`).
Resumable per trace ID across sharded GPUs.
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

from src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score import (
    load_clean_gate2_eval_datasets,
)
from src.utils.llm_judge import (
    candidate_logprobs_kv_clone,
    chat_ids,
    cut_thinking,
    format_single_message,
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


def _truncate_prefix(ids: list[int], max_prompt_tokens: int) -> list[int]:
    if len(ids) <= max_prompt_tokens:
        return ids
    head = max_prompt_tokens // 2
    tail = max_prompt_tokens - head
    return ids[:head] + ids[-tail:]


def select_r2_failed_splits(cfg: dict, *, smoke: bool) -> dict[str, list[dict]]:
    """Build deduplicated failed-trace evaluation splits in priority order.

    Returns 4 disjoint-for-scoring splits (`actprm_clean_test`, `prm800k_test`, `processbench_test`,
    `actprm_test_extra`) so the 844 traces shared between `actprm_clean_test` and locked `actprm_test`
    are generated and scored only once.
    """
    params = cfg["params"]
    ds = load_clean_gate2_eval_datasets(cfg, smoke=False, smoke_eval_n=int(params["smoke_eval_traces"]))

    def _failed(rows: list[dict], is_pb: bool = False) -> list[dict]:
        if is_pb:
            return [r for r in rows if bool(r.get("has_error")) and int(r["first_error_step"]) >= 0]
        return [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0]

    ac = _failed(ds["actprm_clean_test"], is_pb=False)
    al = _failed(ds["actprm_test"], is_pb=False)
    pr = _failed(ds["prm800k_test"], is_pb=False)
    pb = _failed(ds["processbench_test"], is_pb=True)

    ac_ids = {str(r["id"]) for r in ac}
    al_extra = [r for r in al if str(r["id"]) not in ac_ids]

    if smoke:
        cap = int(params["smoke_eval_traces"])
        ac = ac[:cap]
        pr = pr[:cap]
        pb = pb[:cap]
        al_extra = al_extra[: min(4, cap)]
    else:
        cap = int(params.get("max_traces_per_split", 0))
        if cap > 0:
            rng = random.Random(int(params["seed"]))

            def _sub(rows: list[dict], is_pb: bool = False) -> list[dict]:
                if len(rows) <= cap:
                    return rows
                if is_pb:
                    chosen = []
                    per_sub = cap // 4
                    for sub in ("gsm8k", "math", "olympiadbench", "omnimath"):
                        s_rows = [r for r in rows if r.get("subset") == sub]
                        rng.shuffle(s_rows)
                        chosen.extend(s_rows[:per_sub])
                    return chosen
                shuf = list(rows)
                rng.shuffle(shuf)
                return shuf[:cap]

            ac = _sub(ac)
            pr = _sub(pr)
            pb = _sub(pb, is_pb=True)
            ac_ids = {str(r["id"]) for r in ac}
            al_sub = _sub(al)
            al_extra = [r for r in al_sub if str(r["id"]) not in ac_ids]

    return {
        "actprm_clean_test": ac,
        "prm800k_test": pr,
        "processbench_test": pb,
        "actprm_test_extra": al_extra,
    }


def _load_model_for_inference(model_path: str, device: torch.device):
    load_kwargs: dict = {"dtype": torch.bfloat16}
    if device.type == "cuda":
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs).to(device)
    model.eval()
    return model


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
    splits = select_r2_failed_splits(cfg, smoke=args.smoke)

    tok = AutoTokenizer.from_pretrained(ms["model_path"], use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    think_end_ids = tok.encode("</think>", add_special_tokens=False)
    think_end_id = int(think_end_ids[-1])
    answer_prefix = str(ms["modes"]["direct_error_known"]["answer_prefix"])
    close_suffix_ids = tok.encode(f"</think>\n\n{answer_prefix}", add_special_tokens=False)
    step_tmpl = str(ms["modes"]["direct_error_known"]["step_candidate"])
    prompt_tmpl = str(ms["error_known_user_message"])

    stop_ids = {int(tok.eos_token_id)}
    if hasattr(tok, "convert_tokens_to_ids"):
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)

    digits = sorted({tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)})
    eos_list = sorted(stop_ids | {think_end_id})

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
    model = _load_model_for_inference(ms["model_path"], device)

    scores_dir = args.out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    for split_name, rows in splits.items():
        if not rows:
            continue
        shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]
        out_path = scores_dir / f"{split_name}_shard{args.shard_idx}.jsonl"
        done = _done_ids(out_path)
        todo = [r for r in shard_rows if str(r["id"]) not in done]
        if not todo:
            print(f"[shard {args.shard_idx}] {split_name}: already done ({len(shard_rows)}/{len(shard_rows)})", flush=True)
            continue

        # Sort by prompt length to minimize left-padding waste
        prepared = []
        for r in todo:
            msg = format_single_message(prompt_tmpl, r["prompt"], r["steps"])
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
            desc=f"r2 {split_name} s{args.shard_idx}",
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
                    apply_nn = [True] * len(step_cands)
                    step_lps = candidate_logprobs_kv_clone(
                        model, full_prefix, step_cands, not_next=digits, apply_not_next=apply_nn
                    )
                    step_tok_lens = [len(tok.encode(s, add_special_tokens=False)) for s in rec["steps"]]
                    row_out = {
                        "id": str(rec["id"]),
                        "lp_steps_error_known": [float(v) for v in step_lps],
                        "n_think_tokens": int(len(think_ids)),
                        "closed_think": bool(closed),
                        "step_tok_lens": step_tok_lens,
                    }
                    fout.write(json.dumps(row_out) + "\n")
                fout.flush()

        dt = time.time() - t0
        tok_s = total_think_toks / max(1e-6, dt)
        s_per_tr = dt / max(1, len(todo))
        print(
            f"[shard {args.shard_idx}] {split_name}: {len(todo)} traces in {dt/60:.1f}m "
            f"({s_per_tr:.2f}s/tr, avg_think={total_think_toks/max(1,len(todo)):.0f} tok, "
            f"closed={100*total_closed/max(1,len(todo)):.1f}%, {tok_s:.0f} tok/s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
