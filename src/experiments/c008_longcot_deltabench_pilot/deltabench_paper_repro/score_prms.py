"""Score DeltaBench v1 sections with all 6 Table 2 PRMs from arXiv:2502.19361.

Inputs:
    --config      resolved config YAML
    --out         output directory
    --method      PRM key (qwen25_math_prm_7b, qwen25_math_prm_72b, skywork_o1_prm_1_5b,
                  skywork_o1_prm_7b, rlhflow_llama31_8b_prm_deepseek, rlhflow_llama31_8b_prm_mistral)
    --shard-idx   data-parallel shard index (default 0)
    --num-shards  number of data-parallel shards (default 1)
    --smoke       run on 4 traces (including the longest trace in DeltaBench for VRAM safety)

Outputs:
    <out>/scores/<method>/shard<shard_idx>.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors import safe_open
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2Model

from src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.data_loader import (
    load_deltabench_official,
)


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


def _probs_to_clamped_logits(probs: list[float], eps: float = 1e-6) -> list[float]:
    out: list[float] = []
    for p in probs:
        q = min(max(float(p), eps), 1.0 - eps)
        out.append(math.log(q / (1.0 - q)))
    return out


def _load_qwen_prm_score_head(model_dir: Path, hidden_size: int) -> nn.Sequential:
    """Load Qwen2.5-Math-PRM 2-layer MLP head (score.{0,2}.{weight,bias}) from safetensors."""
    needed = {"score.0.weight", "score.0.bias", "score.2.weight", "score.2.bias"}
    found: dict[str, torch.Tensor] = {}
    for st_path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            for k in needed - set(found):
                if k in keys:
                    found[k] = sf.get_tensor(k).float()
        if len(found) == len(needed):
            break
    if len(found) != len(needed):
        raise RuntimeError(f"Missing Qwen2.5-Math-PRM score head keys under {model_dir}: got {sorted(found)}")
    head = nn.Sequential(
        nn.Linear(hidden_size, hidden_size, dtype=torch.float32),
        nn.ReLU(),
        nn.Linear(hidden_size, 2, dtype=torch.float32),
    )
    head[0].weight.data.copy_(found["score.0.weight"])
    head[0].bias.data.copy_(found["score.0.bias"])
    head[2].weight.data.copy_(found["score.2.weight"])
    head[2].bias.data.copy_(found["score.2.bias"])
    return head


def _load_skywork_vhead(model_dir: Path, hidden_size: int) -> nn.Linear:
    """Load Skywork-o1-Open-PRM value head (v_head.summary.{weight,bias}) from safetensors or bin."""
    weight, bias = None, None
    key_pairs = (("v_head.summary.weight", "v_head.summary.bias"), ("score.weight", "score.bias"))
    for st_path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            for w_key, b_key in key_pairs:
                if w_key in keys:
                    weight = sf.get_tensor(w_key).float()
                    bias = sf.get_tensor(b_key).float() if b_key in keys else torch.zeros(1)
                    break
        if weight is not None:
            break
    if weight is None:
        for bin_path in sorted(model_dir.glob("pytorch_model*.bin")):
            sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
            for w_key, b_key in key_pairs:
                if w_key in sd:
                    weight = sd[w_key].float()
                    bias = sd[b_key].float() if b_key in sd else torch.zeros(1)
                    break
            del sd
            if weight is not None:
                break
    if weight is None:
        raise RuntimeError(f"Could not locate Skywork v_head weights under {model_dir}")
    head = nn.Linear(hidden_size, 1, dtype=torch.float32)
    head.weight.data.copy_(weight.view(1, hidden_size))
    head.bias.data.copy_(bias.view(1))
    return head


def find_rlhflow_prediction_positions(
    input_ids: list[int],
    header_ids: list[int],
    plus_id: int,
) -> list[int]:
    """Return token indices immediately before each assistant '+' token in a single-pass RLHFlow conversation."""
    n = len(input_ids)
    hlen = len(header_ids)
    positions: list[int] = []
    i = 0
    while i + hlen < n:
        if input_ids[i : i + hlen] == header_ids and input_ids[i + hlen] == plus_id:
            positions.append(i + hlen - 1)
            i += hlen + 1
        else:
            i += 1
    return positions


@torch.inference_mode()
def run_qwen_math_prm_section(
    records: list[dict[str, Any]],
    spec: dict[str, Any],
    shard_path: Path,
) -> None:
    """Section-level scoring for Qwen2.5-Math-PRM-{7B,72B} using native Qwen2Model + FlashAttention-2."""
    done_ids = _load_existing_ids(shard_path)
    todo = [r for r in records if r["id"] not in done_ids]
    if not todo:
        return

    snap_dir = _locate_hf_snapshot_dir(spec["hf_id"])
    max_len = int(spec.get("max_seq_len", 16384))
    sep_tok = str(spec.get("step_separator_token", "<extra_0>"))
    multi_gpu = bool(spec.get("multi_gpu", False))

    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), trust_remote_code=False, local_files_only=True)
    qcfg = Qwen2Config.from_pretrained(str(snap_dir), local_files_only=True)
    load_kwargs: dict[str, Any] = {"config": qcfg, "dtype": torch.bfloat16, "local_files_only": True}
    try:
        import flash_attn  # noqa: F401
        load_kwargs["attn_implementation"] = "flash_attention_2"
    except ImportError:
        pass

    if multi_gpu and torch.cuda.device_count() > 1:
        n_gpu = torch.cuda.device_count()
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {i: "75GiB" for i in range(n_gpu)}
        backbone = Qwen2Model.from_pretrained(str(snap_dir), **load_kwargs).eval()
        in_dev = backbone.embed_tokens.weight.device
        out_dev = backbone.norm.weight.device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = Qwen2Model.from_pretrained(str(snap_dir), **load_kwargs).to(device).eval()
        in_dev = out_dev = device

    score_head = _load_qwen_prm_score_head(snap_dir, int(qcfg.hidden_size)).to(out_dev).eval()
    sep_id = int(tokenizer.encode(sep_tok, add_special_tokens=False)[0])

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with shard_path.open("a", encoding="utf-8") as f:
        for rec in tqdm(todo, desc=f"PRM-sec {spec['name']}"):
            secs = rec["section_texts"]
            assistant_str = sep_tok.join(secs) + sep_tok
            messages = [
                {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
                {"role": "user", "content": rec["question"]},
                {"role": "assistant", "content": assistant_str},
            ]
            conv_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            ids = tokenizer.encode(conv_str, add_special_tokens=False)
            truncated = len(ids) > max_len
            if truncated:
                ids = ids[:max_len]
            input_ids = torch.tensor([ids], dtype=torch.long, device=in_dev)
            h = backbone(input_ids=input_ids, use_cache=False).last_hidden_state[0]  # [L, H]
            mask = torch.tensor([tok == sep_id for tok in ids], dtype=torch.bool, device=h.device)
            logits2 = score_head(h[mask].to(out_dev).float())
            probs = F.softmax(logits2, dim=-1)[:, 1].cpu().tolist()
            m = len(secs)
            if len(probs) < m:
                fill = probs[-1] if probs else 0.5
                probs = probs + [fill] * (m - len(probs))
            elif len(probs) > m:
                probs = probs[:m]
            z = _probs_to_clamped_logits(probs)
            if not all(math.isfinite(x) for x in z):
                raise RuntimeError(f"Non-finite logits in {spec['name']} for id={rec['id']}")
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "kind": "prm_section",
                        "section_probs": probs,
                        "section_logits": z,
                        "truncated": truncated,
                    }
                )
                + "\n"
            )
            f.flush()


@torch.inference_mode()
def run_skywork_prm_section(
    records: list[dict[str, Any]],
    spec: dict[str, Any],
    shard_path: Path,
) -> None:
    """Section-level scoring for Skywork-o1-Open-PRM-Qwen-2.5-{1.5B,7B}."""
    done_ids = _load_existing_ids(shard_path)
    todo = [r for r in records if r["id"] not in done_ids]
    if not todo:
        return

    snap_dir = _locate_hf_snapshot_dir(spec["hf_id"])
    max_len = int(spec.get("max_seq_len", 16384))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), trust_remote_code=False, local_files_only=True)
    qcfg = Qwen2Config.from_pretrained(str(snap_dir), local_files_only=True)
    load_kwargs: dict[str, Any] = {"config": qcfg, "dtype": torch.bfloat16, "local_files_only": True}
    try:
        import flash_attn  # noqa: F401
        load_kwargs["attn_implementation"] = "flash_attention_2"
    except ImportError:
        pass
    backbone = Qwen2Model.from_pretrained(str(snap_dir), **load_kwargs).to(device).eval()
    v_head = _load_skywork_vhead(snap_dir, int(qcfg.hidden_size)).to(device).eval()

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with shard_path.open("a", encoding="utf-8") as f:
        for rec in tqdm(todo, desc=f"PRM-sec {spec['name']}"):
            secs = rec["section_texts"]
            prefix_msgs = [
                {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
                {"role": "user", "content": rec["question"]},
            ]
            ids = tokenizer.encode(
                tokenizer.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True),
                add_special_tokens=False,
            )
            sec_end_pos: list[int] = []
            truncated = False
            for idx, st in enumerate(secs):
                chunk = st + ("\n" if idx + 1 < len(secs) else "")
                st_ids = tokenizer.encode(chunk, add_special_tokens=False)
                if not st_ids:
                    sec_end_pos.append(max(0, len(ids) - 1))
                    continue
                if len(ids) + len(st_ids) > max_len:
                    rem = max(0, max_len - len(ids))
                    if rem > 0:
                        ids.extend(st_ids[:rem])
                    sec_end_pos.append(max(0, len(ids) - 1))
                    truncated = True
                else:
                    ids.extend(st_ids)
                    sec_end_pos.append(len(ids) - 1)
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            h = backbone(input_ids=input_ids, use_cache=False).last_hidden_state[0]
            pos_t = torch.tensor(sec_end_pos, dtype=torch.long, device=device)
            raw_z = v_head(h[pos_t].float()).squeeze(-1).cpu().tolist()
            if not all(math.isfinite(x) for x in raw_z):
                raise RuntimeError(f"Non-finite logits in {spec['name']} for id={rec['id']}")
            probs = torch.sigmoid(torch.tensor(raw_z)).tolist()
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "kind": "prm_section",
                        "section_probs": probs,
                        "section_logits": raw_z,
                        "truncated": truncated,
                    }
                )
                + "\n"
            )
            f.flush()


@torch.inference_mode()
def run_rlhflow_prm_section(
    records: list[dict[str, Any]],
    spec: dict[str, Any],
    shard_path: Path,
) -> None:
    """Single-pass section-level scoring for RLHFlow/Llama3.1-8B-PRM-{Deepseek,Mistral}-Data."""
    done_ids = _load_existing_ids(shard_path)
    todo = [r for r in records if r["id"] not in done_ids]
    if not todo:
        return

    snap_dir = _locate_hf_snapshot_dir(spec["hf_id"])
    max_len = int(spec.get("max_seq_len", 16384))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True, local_files_only=True)
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "local_files_only": True}
    try:
        import flash_attn  # noqa: F401
        load_kwargs["attn_implementation"] = "flash_attention_2"
    except ImportError:
        pass
    model = AutoModelForCausalLM.from_pretrained(str(snap_dir), **load_kwargs).to(device).eval()

    plus_id = int(tokenizer.encode("+", add_special_tokens=False)[-1])
    minus_id = int(tokenizer.encode("-", add_special_tokens=False)[-1])
    header_ids = tokenizer.encode("<|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with shard_path.open("a", encoding="utf-8") as f:
        for rec in tqdm(todo, desc=f"PRM-sec {spec['name']}"):
            secs = rec["section_texts"]
            conv: list[dict[str, str]] = []
            for idx, st in enumerate(secs):
                user_text = (rec["question"] + " " + st) if idx == 0 else st
                conv.append({"role": "user", "content": user_text})
                conv.append({"role": "assistant", "content": "+"})
            conv_str = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
            ids = tokenizer.encode(conv_str, add_special_tokens=False)
            truncated = len(ids) > max_len
            if truncated:
                ids = ids[:max_len]
            pred_pos = find_rlhflow_prediction_positions(ids, header_ids, plus_id)
            if not truncated and len(pred_pos) != len(secs):
                raise RuntimeError(
                    f"RLHFlow alignment mismatch for id={rec['id']}: found {len(pred_pos)} != {len(secs)} sections"
                )
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            # Extract hidden states and project ONLY at pred_pos to avoid allocating [L, 128256] logits!
            h = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[0]
            pos_t = torch.tensor(pred_pos, dtype=torch.long, device=device)
            w_pm = model.lm_head.weight[[plus_id, minus_id]].float()  # [2, H]
            logits_pm = F.linear(h[pos_t].float(), w_pm)  # [K, 2]
            probs = F.softmax(logits_pm, dim=-1)[:, 0].cpu().tolist()
            m = len(secs)
            if len(probs) < m:
                fill = probs[-1] if probs else 0.5
                probs = probs + [fill] * (m - len(probs))
            elif len(probs) > m:
                probs = probs[:m]
            z = _probs_to_clamped_logits(probs)
            if not all(math.isfinite(x) for x in z):
                raise RuntimeError(f"Non-finite logits in {spec['name']} for id={rec['id']}")
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "kind": "prm_section",
                        "section_probs": probs,
                        "section_logits": z,
                        "truncated": truncated,
                    }
                )
                + "\n"
            )
            f.flush()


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
    specs = cfg["params"]["prm_models"]
    if args.method not in specs:
        raise ValueError(f"Unknown PRM method {args.method}; valid={sorted(specs)}")
    spec = dict(specs[args.method])
    spec["name"] = args.method

    records = load_deltabench_official(cfg["params"].get("official_csv", "data/deltabench/Deltabench_v1.csv"))
    if args.smoke:
        # Include 3 early traces + the single longest trace in DeltaBench (VRAM safety check!)
        longest = max(records, key=lambda r: len(r["sections_content"]))
        smoke_recs = list(records[:3])
        if longest["id"] not in {r["id"] for r in smoke_recs}:
            smoke_recs.append(longest)
        records = smoke_recs

    shard_recs = [r for i, r in enumerate(records) if i % args.num_shards == args.shard_idx]
    shard_path = Path(args.out) / "scores" / args.method / f"shard{args.shard_idx}.jsonl"

    family = spec["family"]
    if family == "qwen_math_prm":
        run_qwen_math_prm_section(shard_recs, spec, shard_path)
    elif family == "skywork_prm":
        run_skywork_prm_section(shard_recs, spec, shard_path)
    elif family == "rlhflow_prm":
        run_rlhflow_prm_section(shard_recs, spec, shard_path)
    else:
        raise ValueError(f"Unknown PRM family: {family}")


if __name__ == "__main__":
    main()
