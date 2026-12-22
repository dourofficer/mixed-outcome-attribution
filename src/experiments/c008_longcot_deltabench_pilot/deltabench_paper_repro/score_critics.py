"""Score DeltaBench v1 with open-weight LLM Critics using exact LivingFutureLab/DeltaBench prompt & sampling.

Inputs:
    --config      resolved config YAML
    --out         output directory
    --method      critic model key (e.g. qwen25_7b_instruct, llama31_8b_instruct, ...)
    --shard-idx   data-parallel shard index (default 0)
    --num-shards  number of data-parallel shards (default 1)
    --smoke       run on 4 traces with shorter max_new_tokens

Outputs:
    <out>/scores/<method>/shard<shard_idx>.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.data_loader import (
    load_deltabench_official,
)
from src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.evaluate import (
    parse_official_critic_output,
)

# Exact critic_judge_prompt from LivingFutureLab/DeltaBench/utils/prompt.py
OFFICIAL_CRITIC_PROMPT = """\
I will provide you with a question and a robot’s answer, divided into several sections. Your task is to evaluate each section of the robot’s answer for any errors.

**Evaluation Criteria:**
- Evaluate each section independently. Assess each section based solely on the accuracy and logic within that section.
- Do not consider subjective elements such as redundancy or stylistic preferences as errors.
- Do not consider corrections or reflections made in later sections. Even if a later section acknowledges and fixes an earlier mistake, the original section must still be marked as erroneous.
- If a subsequent section contains an error caused by an earlier section's mistake, do not count it as a new error.

**Output Format:**
- If you think all sections of the robot's answer are correct, output in the following format:  
    Conclusion: no error
- If you think any section contains an error, output in the following format:  
    Conclusion: yes
    Error Section Number: [section number]
    Explanation: [explanation for the error in this section]
    Error Section Number: [section number]
    Explanation: [explanation for the error in this section]
    … (repeat for each erroneous section)  


**example:**
- Question: Two numbers, $x$ and $y$ are selected at random from the interval $(0,3)$.  What is the probability that a triangle with sides of length 1, $x$, and $y$ exists?
- Robot's Answer: 
section1:
So I've got this probability problem here. It says that two numbers, x and y, are selected at random from the interval (0,3), and I need to find the probability that a triangle with sides of length 1, x, and y exists. Okay, let's break this down.

section2:
First, I need to recall the triangle inequality theorem. It states that for any triangle with sides a, b, and c, the following must be true:
1. a + b > c
2. a + c > b
3. b + c > a

section3:
So, in this case, the sides are 1, x, and y. That means I need to satisfy all three inequalities:
1. 1 + x > y
2. 1 + y > x
3. x + y > 1
Alright, now, to find the probability, I need to find the ratio of the area where these inequalities hold to the total area from which x and y are selected.

section4:
Now, I need to find the area where all three inequalities are satisfied.
Let me consider each inequality one by one.
First inequality: 1 + x > y
This can be rewritten as y < 1 + x.
Second inequality: 1 + y > x
This can be rewritten as y > x - 1.
Third inequality: x + y > 1
This can be rewritten as y > 1 - x.
Now, since x and y are both positive (from (0,3)), 1 - x could be negative if x > 1. But since y is positive, y > 1 - x will always hold true when x < 1, and when x >=1, y > 1 - x is always true because y > 0 and 1 - x <=0. So, this inequality is always satisfied in the given range. Therefore, I don't need to worry about this inequality separately.

section5:
So, effectively, I only need to consider the first two inequalities:
1. y < 1 + x
2. y > x - 1
And, of course, x and y are between 0 and 3.

- judge result: 
Conclusion: yes
Error Section Number: 4
Explanation: The analysis of the inequality \\( x + y > 1 \\) is incorrect. The argument that "this inequality is always satisfied in the given range" is flawed. Specifically, for small values of \\( x \\) and \\( y \\), such as when both are close to zero, the inequality \\( x + y > 1 \\) does not always hold. The constraint \\( x + y > 1 \\) must still be explicitly considered in the probability calculation.

**Input:**
- Question: {{question}}
- Robot's Answer: {{model_output}}
- judge result: """


def build_critic_prompt(question: str, sections_content: str) -> str:
    return OFFICIAL_CRITIC_PROMPT.replace("{{question}}", question).replace("{{model_output}}", sections_content)


def _load_existing_ids(shard_path: Path) -> set[str]:
    if not shard_path.exists():
        return set()
    done: set[str] = set()
    with shard_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    done.add(str(json.loads(line)["id"]))
                except json.JSONDecodeError:
                    continue
    return done


def _locate_hf_snapshot_dir(repo_or_path: str) -> Path:
    p = Path(repo_or_path)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo_or_path, local_files_only=True))


def _pack_length_batches(
    items: list[tuple[dict[str, Any], list[int], bool]],
    max_batch_tokens: int,
    max_batch_size: int,
) -> list[list[tuple[dict[str, Any], list[int], bool]]]:
    """Sort by prompt length and pack batches under max_batch_tokens so padding stays minimal."""
    ordered = sorted(items, key=lambda x: len(x[1]))
    batches: list[list[tuple[dict[str, Any], list[int], bool]]] = []
    cur: list[tuple[dict[str, Any], list[int], bool]] = []
    cur_max = 0
    for it in ordered:
        L = len(it[1])
        cand_max = max(cur_max, L)
        if cur and (len(cur) >= max_batch_size or cand_max * (len(cur) + 1) > max_batch_tokens):
            batches.append(cur)
            cur = [it]
            cur_max = L
        else:
            cur.append(it)
            cur_max = cand_max
    if cur:
        batches.append(cur)
    return batches


@torch.inference_mode()
def run_critic(
    records: list[dict[str, Any]],
    spec: dict[str, Any],
    shard_path: Path,
    *,
    smoke: bool = False,
) -> None:
    done_ids = _load_existing_ids(shard_path)
    todo = [r for r in records if r["id"] not in done_ids]
    if not todo:
        return

    snap_dir = _locate_hf_snapshot_dir(spec["hf_id"])
    max_in = int(spec.get("max_input_tokens", 16384))
    max_new = 256 if smoke else int(spec.get("max_new_tokens", 1024))
    temp = float(spec.get("temperature", 1.0))
    top_p = float(spec.get("top_p", 0.8))
    max_batch_tokens = int(spec.get("max_batch_tokens", 28000))
    max_batch_size = int(spec.get("max_batch_size", 8))
    multi_gpu = bool(spec.get("multi_gpu", False))

    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "local_files_only": True}
    try:
        import flash_attn  # noqa: F401
        load_kwargs["attn_implementation"] = "flash_attention_2"
    except ImportError:
        pass

    if multi_gpu and torch.cuda.device_count() > 1:
        load_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(str(snap_dir), **load_kwargs).eval()
        input_device = model.get_input_embeddings().weight.device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForCausalLM.from_pretrained(str(snap_dir), **load_kwargs).to(device).eval()
        input_device = device

    # Pre-tokenize all todo prompts
    encoded: list[tuple[dict[str, Any], list[int], bool]] = []
    for rec in todo:
        user_msg = build_critic_prompt(rec["question"], rec["sections_content"])
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        trunc = len(ids) > max_in
        if trunc:
            # Keep prompt instructions at head + tail formatting prompt
            keep_tail = min(2048, max_in // 4)
            keep_head = max(512, max_in - keep_tail)
            ids = ids[:keep_head] + ids[-keep_tail:]
        encoded.append((rec, ids, trunc))

    batches = _pack_length_batches(encoded, max_batch_tokens=max_batch_tokens, max_batch_size=max_batch_size)
    pad_id = int(tokenizer.pad_token_id)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None

    def _gen_subbatch(sub: list[tuple[dict[str, Any], list[int], bool]]) -> list[tuple[dict[str, Any], bool, list[int]]]:
        max_l = max(len(x[1]) for x in sub)
        inp_rows, mask_rows = [], []
        for _, ids, _ in sub:
            pad_n = max_l - len(ids)
            inp_rows.append([pad_id] * pad_n + ids)
            mask_rows.append([0] * pad_n + [1] * len(ids))
        input_ids = torch.tensor(inp_rows, dtype=torch.long, device=input_device)
        attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=input_device)
        try:
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                do_sample=(temp > 0.0),
                temperature=temp if temp > 0.0 else None,
                top_p=top_p if temp > 0.0 else None,
                pad_token_id=pad_id,
                use_cache=True,
            )
            return [(rec, trunc, gen[bi, max_l:].tolist()) for bi, (rec, _, trunc) in enumerate(sub)]
        except torch.cuda.OutOfMemoryError:
            del input_ids, attention_mask
            torch.cuda.empty_cache()
            if len(sub) == 1:
                raise
            mid = len(sub) // 2
            return _gen_subbatch(sub[:mid]) + _gen_subbatch(sub[mid:])

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(total=len(todo), desc=f"Critic {spec['name']}")
    with shard_path.open("a", encoding="utf-8") as f:
        for batch in batches:
            for rec, trunc, new_ids in _gen_subbatch(batch):
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                parsed = parse_official_critic_output(text)
                f.write(
                    json.dumps(
                        {
                            "id": rec["id"],
                            "kind": "llm_critic",
                            "raw_output": text,
                            "parsing_success": parsed["parsing_success"],
                            "judge": parsed["judge"],
                            "pred_0idx": parsed["pred_0idx"],
                            "n_gen_tokens": len(new_ids),
                            "truncated_input": trunc,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            pbar.update(len(batch))
    pbar.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    specs = cfg["params"]["critic_models"]
    if args.method not in specs:
        raise ValueError(f"Unknown critic method {args.method}; valid={sorted(specs)}")
    spec = dict(specs[args.method])
    spec["name"] = args.method

    records = load_deltabench_official(cfg["params"].get("official_csv", "data/deltabench/Deltabench_v1.csv"))
    if args.smoke:
        records = records[: int(cfg["params"].get("smoke_critic_traces", 4))]
    shard_recs = [r for i, r in enumerate(records) if i % args.num_shards == args.shard_idx]
    shard_path = Path(args.out) / "scores" / args.method / f"shard{args.shard_idx}.jsonl"
    run_critic(shard_recs, spec, shard_path, smoke=args.smoke)


if __name__ == "__main__":
    main()
