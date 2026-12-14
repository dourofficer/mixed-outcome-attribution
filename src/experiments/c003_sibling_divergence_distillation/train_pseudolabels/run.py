"""Gate 2a: generate training-set step pseudo-labels on train_mc mixed-task failures.

Inputs
    --config    config.resolved.yaml: qwen3_8b_sibling_comparator_v1, datasets, params
    --stage     run (GPU, sharded across --dataset / --shard-idx / --num-shards) or merge (CPU)
Outputs
    <out>/<dataset>/single_<mode>.jsonl    per-trace step logprobs for (x_i, tau-_i) on train_mc mixed failures
    <out>/<dataset>/sibling_<mode>.jsonl   per-trace step logprobs for top-M same-task passing siblings
    <out>/manifest.json                    row counts and integrity verification (zero step labels used)
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.utils.llm_judge import (
    candidate_logprobs_kv,
    chat_ids,
    cut_thinking,
    format_sibling_message,
    format_single_message,
)
from src.utils.run_config import load


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def load_train_mixed_failures(
    emb_path: Path,
    splits_file: Path,
    split: str,
    max_siblings: int,
    max_pair_chars: int,
) -> list[dict]:
    """Load ALL mixed-task failures in `split` without reading any step labels."""
    z = np.load(emb_path, allow_pickle=False)
    splits = z["split"]
    ids = z["ids"]
    task_ids = z["task_id"]
    outcome_y = z["outcome_y"]
    lengths = z["lengths"]
    offsets = z["offsets"]
    step_emb = z["step_emb"].astype(np.float32)

    tr_idx = np.where(splits == "train_mc")[0]
    tr_step_idx = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in tr_idx])
    mean = step_emb[tr_step_idx].mean(axis=0, keepdims=True)
    std = np.maximum(step_emb[tr_step_idx].std(axis=0, keepdims=True), 1e-3)

    split_idx = np.where(splits == split)[0]
    want_ids = {str(ids[i]) for i in split_idx}

    text_by_id: dict[str, dict] = {}
    with splits_file.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in want_ids:
                text_by_id[r["id"]] = r

    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i in split_idx:
        by_task[str(task_ids[i])].append(int(i))

    items = []
    for tid in sorted(by_task):
        idxs = by_task[tid]
        pos_idxs = [i for i in idxs if outcome_y[i] == 1]
        neg_idxs = [i for i in idxs if outcome_y[i] == 0]
        if not pos_idxs or not neg_idxs:
            continue

        pos_vecs = {}
        pos_chars = {}
        for pi in pos_idxs:
            pid = str(ids[pi])
            se = (step_emb[offsets[pi] : offsets[pi + 1]] - mean) / std
            pos_vecs[pi] = _l2_norm(se)
            pos_chars[pi] = sum(len(s) for s in text_by_id[pid]["steps"])

        for ni in neg_idxs:
            nid = str(ids[ni])
            nr = text_by_id[nid]
            L = int(lengths[ni])
            if len(nr["steps"]) != L:
                raise ValueError(f"{nid}: step length mismatch")
            f_vec = _l2_norm((step_emb[offsets[ni] : offsets[ni + 1]] - mean) / std)
            f_chars = len(nr["prompt"]) + sum(len(s) for s in nr["steps"])
            ranked = []
            for pi in pos_idxs:
                sim = float((f_vec @ pos_vecs[pi].T).max(axis=1).mean())
                fits = (f_chars + pos_chars[pi]) <= max_pair_chars
                ranked.append((fits, sim, -pos_chars[pi], pi))
            ranked.sort(reverse=True)
            chosen = [pi for _, _, _, pi in ranked[:max_siblings]]
            items.append(
                {
                    "id": nid,
                    "task_id": tid,
                    "prompt": nr["prompt"],
                    "steps": nr["steps"],
                    "n_steps": L,
                    "n_pos_siblings": len(pos_idxs),
                    "siblings": [{"id": str(ids[pi]), "steps": text_by_id[str(ids[pi])]["steps"]} for pi in chosen],
                }
            )
    return items


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def stage_run(cfg: dict, out: Path, dataset_name: str, shard_idx: int, num_shards: int, smoke: bool) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ms = cfg["setup"]["model"]["content"]
    params = cfg["params"]
    mode = params["mode"]  # "direct" or "reasoning"

    match = [
        (Path(emb), Path(ds["content"]["splits_file"]))
        for emb, ds in zip(params["embeddings"], cfg["setup"]["dataset"])
        if Path(emb).stem.split("_")[0] == dataset_name
    ]
    if len(match) != 1:
        raise ValueError(f"dataset {dataset_name!r} not found in config")
    emb_path, splits_file = match[0]

    items = load_train_mixed_failures(
        emb_path,
        splits_file,
        params["train_split"],
        int(params["max_siblings"]),
        int(params["max_pair_chars"]),
    )
    if smoke:
        items = items[: int(params["smoke_traces"])]

    shard_items = [it for idx, it in enumerate(items) if idx % num_shards == shard_idx]
    ds_out = out / dataset_name / "shards"
    ds_out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(ms["path"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(
            ms["path"], dtype=torch.bfloat16, attn_implementation=ms["attn_implementation"]
        )
    except Exception as exc:
        print(f"{ms['attn_implementation']} failed ({exc}); falling back to sdpa", flush=True)
        model = AutoModelForCausalLM.from_pretrained(ms["path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda:0").eval()
    digits = [i for d in "0123456789" for i in tok.encode(d, add_special_tokens=False)]

    if mode == "direct":
        spec = ms["modes"]["direct"]
        # Single control
        p_single = ds_out / f"single_direct_s{shard_idx}.jsonl"
        fin = done_ids(p_single)
        todo = [it for it in shard_items if it["id"] not in fin]
        bar = tqdm(total=len(shard_items), initial=len(shard_items) - len(todo), desc=f"{dataset_name}/s{shard_idx}/single")
        with p_single.open("a", encoding="utf-8") as f:
            for it in todo:
                msg = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
                pre_ids = chat_ids(tok, msg, spec["enable_thinking"], spec.get("answer_prefix", ""))
                cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                lp = candidate_logprobs_kv(model, pre_ids, cands, not_next=digits)
                f.write(json.dumps({"id": it["id"], "task_id": it["task_id"], "n_steps": it["n_steps"], "logprobs": lp.tolist()}) + "\n")
                f.flush()
                bar.update(1)
        bar.close()

        # Sibling comparator (top-M passing siblings)
        p_sib = ds_out / f"sibling_direct_s{shard_idx}.jsonl"
        fin = done_ids(p_sib)
        todo = [it for it in shard_items if it["id"] not in fin]
        bar = tqdm(total=len(shard_items), initial=len(shard_items) - len(todo), desc=f"{dataset_name}/s{shard_idx}/sibling")
        with p_sib.open("a", encoding="utf-8") as f:
            for it in todo:
                cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                sib_lps = []
                for sib in it["siblings"]:
                    msg = format_sibling_message(ms["sibling_user_message"], it["prompt"], sib["steps"], it["steps"])
                    pre_ids = chat_ids(tok, msg, spec["enable_thinking"], spec.get("answer_prefix", ""))
                    lp = candidate_logprobs_kv(model, pre_ids, cands, not_next=digits)
                    sib_lps.append(lp.tolist())
                f.write(
                    json.dumps(
                        {
                            "id": it["id"],
                            "task_id": it["task_id"],
                            "n_steps": it["n_steps"],
                            "n_pos_siblings": it["n_pos_siblings"],
                            "sibling_logprobs": sib_lps,
                        }
                    )
                    + "\n"
                )
                f.flush()
                bar.update(1)
        bar.close()
    elif mode == "reasoning":
        spec = ms["modes"]["reasoning"]
        max_new = int(params["smoke_max_new_tokens"]) if smoke else int(params.get("max_new_tokens", spec["max_new_tokens"]))
        think_end = tok.convert_tokens_to_ids("</think>")
        stops = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), pad_id) if i is not None}
        answer_ids = tok.encode(spec["forced_answer"], add_special_tokens=False)
        bs = int(params["reasoning_batch"])

        for rkind in ["single_reasoning", "sibling1_reasoning"]:
            p_r = ds_out / f"{rkind}_s{shard_idx}.jsonl"
            fin = done_ids(p_r)
            todo = [it for it in shard_items if it["id"] not in fin]
            prepared = []
            for it in todo:
                if rkind == "single_reasoning":
                    msg = format_single_message(ms["single_user_message"], it["prompt"], it["steps"])
                else:
                    msg = format_sibling_message(ms["sibling_user_message"], it["prompt"], it["siblings"][0]["steps"], it["steps"])
                prepared.append((it, chat_ids(tok, msg, spec["enable_thinking"], "")))
            prepared.sort(key=lambda x: len(x[1]))

            samp = dict(spec["sampling"])
            torch.manual_seed(int(samp.pop("seed")) + shard_idx)
            bar = tqdm(total=len(shard_items), initial=len(shard_items) - len(todo), desc=f"{dataset_name}/s{shard_idx}/{rkind}")
            with p_r.open("a", encoding="utf-8") as f:
                for a in range(0, len(prepared), bs):
                    batch = prepared[a : a + bs]
                    width = max(len(pre) for _, pre in batch)
                    ids_t = torch.full((len(batch), width), pad_id, dtype=torch.long)
                    mask_t = torch.zeros((len(batch), width), dtype=torch.long)
                    for b, (_, pre) in enumerate(batch):
                        ids_t[b, width - len(pre) :] = torch.tensor(pre)
                        mask_t[b, width - len(pre) :] = 1
                    with torch.no_grad():
                        gen = model.generate(
                            input_ids=ids_t.to(model.device),
                            attention_mask=mask_t.to(model.device),
                            max_new_tokens=max_new,
                            pad_token_id=pad_id,
                            eos_token_id=sorted(stops | {think_end}),
                            **samp,
                        )
                    for b, (it, pre) in enumerate(batch):
                        thinking, closed = cut_thinking(gen[b, width:].tolist(), think_end, stops)
                        cands = [tok.encode(spec["candidate"].format(k=k), add_special_tokens=False) for k in range(1, it["n_steps"] + 1)]
                        lp = candidate_logprobs_kv(model, pre + thinking + answer_ids, cands, not_next=digits)
                        f.write(
                            json.dumps(
                                {
                                    "id": it["id"],
                                    "task_id": it["task_id"],
                                    "n_steps": it["n_steps"],
                                    "n_pos_siblings": it["n_pos_siblings"],
                                    "logprobs": lp.tolist(),
                                    "thinking_closed": closed,
                                    "thinking_tokens": len(thinking),
                                }
                            )
                            + "\n"
                        )
                    f.flush()
                    bar.update(len(batch))
            bar.close()
    else:
        raise ValueError(f"unknown mode: {mode}")


def stage_merge(cfg: dict, out: Path, smoke: bool) -> None:
    params = cfg["params"]
    mode = params["mode"]
    kinds = ["single_direct", "sibling_direct"] if mode == "direct" else ["single_reasoning", "sibling1_reasoning"]
    manifest = {"mode": mode, "datasets": {}}

    for emb, ds in zip(params["embeddings"], cfg["setup"]["dataset"]):
        name = Path(emb).stem.split("_")[0]
        items = load_train_mixed_failures(
            Path(emb),
            Path(ds["content"]["splits_file"]),
            params["train_split"],
            int(params["max_siblings"]),
            int(params["max_pair_chars"]),
        )
        if smoke:
            items = items[: int(params["smoke_traces"])]
        want_ids = [it["id"] for it in items]
        want_set = set(want_ids)
        ds_out = out / name
        manifest["datasets"][name] = {"expected": len(want_ids), "files": {}}

        for kind in kinds:
            rows = {}
            for sp in sorted((ds_out / "shards").glob(f"{kind}_s*.jsonl")):
                with sp.open(encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            rows[r["id"]] = r
            if set(rows) != want_set:
                missing = len(want_set - set(rows))
                raise RuntimeError(f"{name}/{kind}: got {len(rows)} rows, expected {len(want_set)} (missing {missing})")
            merged = ds_out / f"{kind}.jsonl"
            with merged.open("w", encoding="utf-8") as f:
                for wid in want_ids:
                    f.write(json.dumps(rows[wid]) + "\n")
            manifest["datasets"][name]["files"][kind] = len(rows)
            print(f"merged {merged}: {len(rows)} rows", flush=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["run", "merge"], required=True)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    if args.stage == "run":
        if not args.dataset:
            raise ValueError("--dataset is required for --stage run")
        stage_run(cfg, args.out, args.dataset, args.shard_idx, args.num_shards, args.smoke)
    else:
        stage_merge(cfg, args.out, args.smoke)


if __name__ == "__main__":
    main()
