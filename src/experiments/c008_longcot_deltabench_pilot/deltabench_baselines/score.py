"""Run and score DeltaBench baselines: heuristics, C005 zero-shot MIL, Qwen2.5-Math-PRM-7B, Skywork-o1-Open-PRM-7B, and Qwen3.5-{9B,27B} reasoning critics.

Inputs
    --config      path to resolved config.resolved.yaml
    --out         output directory (assets/experiments/c008_longcot_deltabench_pilot/deltabench_baselines[/smoke])
    --method      one of: heuristics, c005_softmin_zeroshot, qwen25_math_prm_7b, skywork_o1_prm_7b,
                          qwen35_9b_reasoning, qwen35_27b_reasoning
    --shard-idx   0-indexed shard id for multi-GPU parallelism
    --num-shards  total shards
    --smoke       use smoke DeltaBench pack (24 traces) and shortened max_new_tokens for critics

Outputs
    scores/<method>/shard<idx>.jsonl   resumable per-trace predictions / validity logits
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2Model
import yaml

from src.utils.deltabench_eval import (
    format_deltabench_critic_prompt,
    load_jsonl,
    parse_critic_section_output,
)
from src.utils.gen_ab_lora import format_and_encode_trace, inject_lora, load_lora_adapter, set_active_adapter
from src.utils.mil_train_eval import patch_triton_hopper_workaround
from src.utils.step_value_lora import StepValueHead, extract_batch_step_hidden, load_step_value_ckpt, pack_encoded_batches


VALID_METHODS = (
    "heuristics",
    "c005_softmin_zeroshot",
    "qwen25_math_prm_7b",
    "skywork_o1_prm_7b",
    "qwen35_9b_reasoning",
    "qwen35_27b_reasoning",
)


def _get_setup(cfg: dict[str, Any], kind: str, target_id: str | None = None) -> dict[str, Any]:
    node = cfg["setup"][kind]
    if isinstance(node, list):
        for entry in node:
            if target_id is None or entry.get("id") == target_id:
                return entry["content"]
        raise KeyError(f"Setup {kind}/{target_id} not found")
    return node["content"] if "content" in node else node


def _resolve_model_source(model_cfg: dict[str, Any]) -> str:
    mp = model_cfg.get("model_path")
    if mp and Path(str(mp)).exists():
        return str(mp)
    return str(model_cfg.get("model_id") or model_cfg.get("fallback_hf_id") or mp)


def _load_existing_ids(shard_path: Path) -> set[str]:
    done: set[str] = set()
    if shard_path.exists():
        with shard_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(str(json.loads(line)["id"]))
                    except Exception:
                        continue
    return done


def _probs_to_clamped_logits(probs: list[float], eps: float = 1e-6) -> list[float]:
    arr = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr)).tolist()


def run_heuristics(records: list[dict[str, Any]], shard_path: Path) -> None:
    """Deterministic position/length/random heuristics (CPU, no model)."""
    rng = np.random.default_rng(20261215)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with shard_path.open("w", encoding="utf-8") as f:
        for rec in tqdm(records, desc="Scoring heuristics"):
            m = int(rec["num_sections"])
            sec_char_lens = [float(len(s["content"])) for s in rec["sections"]]
            sec_para_counts = [float(e - s) for s, e in rec["section_step_ranges"]]
            first_scores = [1.0 if i == 0 else 0.0 for i in range(m)]
            last_scores = [1.0 if i == m - 1 else 0.0 for i in range(m)]
            rand_scores = rng.random(m).tolist()
            row = {
                "id": rec["id"],
                "kind": "heuristics",
                "section_scores": {
                    "first_section": first_scores,
                    "last_section": last_scores,
                    "section_char_len": sec_char_lens,
                    "section_para_count": sec_para_counts,
                    "random_uniform": rand_scores,
                },
            }
            f.write(json.dumps(row) + "\n")


@torch.no_grad()
def run_c005_softmin_zeroshot(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    shard_path: Path,
) -> None:
    """Score DeltaBench with frozen C005 Qwen3.5-9B LoRA Soft-Min MIL checkpoint (single forward pass)."""
    done_ids = _load_existing_ids(shard_path)
    todo = [r for r in records if r["id"] not in done_ids]
    if not todo:
        return

    model_cfg = _get_setup(cfg, "model", "qwen35_9b_lora_longcot_v1")
    params = cfg["params"]
    src = _resolve_model_source(model_cfg)
    ckpt_path = Path(params["c005_softmin_ckpt"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"C005 checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(src, use_fast=True, local_files_only=True)
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "local_files_only": True}
    if torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(src, **load_kwargs)
    if hasattr(model, "lm_head"):
        del model.lm_head
    lora_cfg = model_cfg["lora"]
    inject_lora(
        model,
        target_modules=lora_cfg["target_modules"],
        adapter_names=["mil"],
        r=int(lora_cfg["r"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=0.0,
    )
    set_active_adapter(model, "mil")

    hidden_size = int(
        getattr(model.config, "hidden_size", None)
        or getattr(getattr(model.config, "text_config", None), "hidden_size")
    )
    head = StepValueHead(hidden_size=hidden_size, init_bias=0.0)
    load_step_value_ckpt(model, head, "mil", ckpt_path)

    model.to(device).eval()
    head.to(device).eval()

    max_len = int(model_cfg.get("eval_max_seq_len", 16384))
    encoded = [
        format_and_encode_trace(r["prompt"], r["steps"], tokenizer, max_seq_len=max_len, append_eos=False)
        for r in tqdm(todo, desc="Tokenizing for C005 zero-shot")
    ]
    batches = pack_encoded_batches(
        encoded,
        max_tokens=int(params.get("eval_max_tokens", 24576)),
        max_bs=int(params.get("eval_max_bs", 8)),
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else int(tokenizer.eos_token_id or 0)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with shard_path.open("a", encoding="utf-8") as f:
        for batch_idxs in tqdm(batches, desc="Scoring C005 zero-shot"):
            batch_enc = [encoded[i] for i in batch_idxs]
            res = extract_batch_step_hidden(model, batch_enc, device, pad_token_id=pad_id)
            for bi, (_, step_h, step_valid) in zip(batch_idxs, res):
                z = head(step_h).float().cpu().tolist()
                rec = todo[bi]
                f.write(
                    json.dumps(
                        {
                            "id": rec["id"],
                            "kind": "step_logits",
                            "validity_logits": z,
                            "step_valid": [bool(v) for v in step_valid],
                            "truncated": bool(encoded[bi].truncated),
                        }
                    )
                    + "\n"
                )
            f.flush()


def _load_qwen_prm_score_head(model_dir: Path, hidden_size: int) -> nn.Sequential:
    """Load Qwen2.5-Math-PRM-7B 2-layer MLP head (`score.{0,2}.{weight,bias}`) from safetensors."""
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


@torch.no_grad()
def run_qwen25_math_prm(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    shard_path: Path,
) -> None:
    """Score DeltaBench paragraphs with Qwen/Qwen2.5-Math-PRM-7B using native Qwen2Model + score MLP head."""
    done_ids = _load_existing_ids(shard_path)
    todo = [r for r in records if r["id"] not in done_ids]
    if not todo:
        return

    model_cfg = _get_setup(cfg, "model", "qwen25_math_prm_7b_v1")
    src = _resolve_model_source(model_cfg)
    max_len = int(model_cfg.get("max_seq_len", 16384))
    sep_tok = str(model_cfg.get("step_separator_token", "<extra_0>"))
    snap_dir = _locate_hf_snapshot_dir(src)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), trust_remote_code=False, local_files_only=True)
    qcfg = Qwen2Config.from_pretrained(str(snap_dir), local_files_only=True)
    load_kwargs: dict[str, Any] = {"config": qcfg, "dtype": torch.bfloat16, "local_files_only": True}
    if torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    backbone = Qwen2Model.from_pretrained(str(snap_dir), **load_kwargs).to(device).eval()
    score_head = _load_qwen_prm_score_head(snap_dir, int(qcfg.hidden_size)).to(device).eval()

    sep_id = int(tokenizer.encode(sep_tok, add_special_tokens=False)[0])
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with shard_path.open("a", encoding="utf-8") as f:
        for rec in tqdm(todo, desc="Scoring Qwen2.5-Math-PRM-7B"):
            steps = rec["steps"]
            assistant_str = sep_tok.join(steps) + sep_tok
            messages = [
                {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
                {"role": "user", "content": rec["prompt"]},
                {"role": "assistant", "content": assistant_str},
            ]
            conv_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            ids = tokenizer.encode(conv_str, add_special_tokens=False)
            truncated = len(ids) > max_len
            if truncated:
                ids = ids[:max_len]
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            h = backbone(input_ids=input_ids, use_cache=False).last_hidden_state[0]  # [L, H]
            mask = input_ids[0] == sep_id
            step_logits_2 = score_head(h[mask].float())  # [K, 2]
            probs = F.softmax(step_logits_2, dim=-1)[:, 1].cpu().tolist()
            n_expected = len(steps)
            step_valid = [True] * min(len(probs), n_expected) + [False] * max(0, n_expected - len(probs))
            if len(probs) < n_expected:
                fill = probs[-1] if probs else 0.5
                probs = probs + [fill] * (n_expected - len(probs))
            elif len(probs) > n_expected:
                probs = probs[:n_expected]
            z = _probs_to_clamped_logits(probs)
            if not all(math.isfinite(x) for x in z):
                raise RuntimeError(f"Non-finite logits in Qwen2.5-Math-PRM-7B for id={rec['id']}")
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "kind": "step_logits",
                        "validity_logits": z,
                        "step_probs": probs,
                        "step_valid": step_valid,
                        "truncated": truncated,
                    }
                )
                + "\n"
            )
            f.flush()


def _load_skywork_vhead(model_dir: Path, hidden_size: int) -> nn.Linear:
    """Load Skywork-o1-Open-PRM value head (`v_head.summary.{weight,bias}`) from safetensors or pytorch_model.bin."""
    weight, bias = None, None
    key_pairs = (
        ("v_head.summary.weight", "v_head.summary.bias"),
        ("score.weight", "score.bias"),
    )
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
        raise RuntimeError(f"Could not locate Skywork PRM v_head weights under {model_dir}")
    head = nn.Linear(hidden_size, 1, dtype=torch.float32)
    head.weight.data.copy_(weight.view(1, hidden_size))
    head.bias.data.copy_(bias.view(1))
    return head


def _locate_hf_snapshot_dir(repo_or_path: str) -> Path:
    p = Path(repo_or_path)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo_or_path, local_files_only=True))


@torch.no_grad()
def run_skywork_o1_prm(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    shard_path: Path,
) -> None:
    """Score DeltaBench paragraphs with Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B (native Qwen2Model + v_head)."""
    done_ids = _load_existing_ids(shard_path)
    todo = [r for r in records if r["id"] not in done_ids]
    if not todo:
        return

    model_cfg = _get_setup(cfg, "model", "skywork_o1_prm_7b_v1")
    src = _resolve_model_source(model_cfg)
    max_len = int(model_cfg.get("max_seq_len", 16384))
    snap_dir = _locate_hf_snapshot_dir(src)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), trust_remote_code=False, local_files_only=True)
    qcfg = Qwen2Config.from_pretrained(str(snap_dir), local_files_only=True)
    load_kwargs: dict[str, Any] = {"config": qcfg, "dtype": torch.bfloat16, "local_files_only": True}
    if torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401
            load_kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
    backbone = Qwen2Model.from_pretrained(str(snap_dir), **load_kwargs).to(device).eval()
    v_head = _load_skywork_vhead(snap_dir, int(qcfg.hidden_size)).to(device).eval()

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with shard_path.open("a", encoding="utf-8") as f:
        for rec in tqdm(todo, desc="Scoring Skywork-o1-Open-PRM-7B"):
            steps = rec["steps"]
            # Match Skywork's Qwen2.5 chat format while tracking exact end-of-step token indices.
            prefix_msgs = [
                {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
                {"role": "user", "content": rec["prompt"]},
            ]
            prefix_ids = tokenizer.encode(
                tokenizer.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True),
                add_special_tokens=False,
            )
            ids = list(prefix_ids)
            step_end_positions: list[int] = []
            step_valid: list[bool] = []
            truncated = False
            for idx, st in enumerate(steps):
                chunk = st + ("\n\n" if idx + 1 < len(steps) else "")
                st_ids = tokenizer.encode(chunk, add_special_tokens=False)
                if not st_ids:
                    step_end_positions.append(max(0, len(ids) - 1))
                    step_valid.append(not truncated)
                    continue
                if len(ids) + len(st_ids) > max_len:
                    rem = max(0, max_len - len(ids))
                    if rem > 0:
                        ids.extend(st_ids[:rem])
                        step_end_positions.append(len(ids) - 1)
                        step_valid.append(True)
                    else:
                        step_end_positions.append(max(0, len(ids) - 1))
                        step_valid.append(False)
                    truncated = True
                else:
                    ids.extend(st_ids)
                    step_end_positions.append(len(ids) - 1)
                    step_valid.append(True)

            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            out = backbone(input_ids=input_ids, use_cache=False)
            h = out.last_hidden_state[0]  # [L, H]
            pos_t = torch.tensor(step_end_positions, dtype=torch.long, device=device)
            raw_z = v_head(h[pos_t].float()).squeeze(-1).cpu().tolist()
            if not all(math.isfinite(x) for x in raw_z):
                raise RuntimeError(f"Non-finite logits in Skywork-o1-Open-PRM-7B for id={rec['id']}")
            probs = torch.sigmoid(torch.tensor(raw_z)).tolist()
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "kind": "step_logits",
                        "validity_logits": raw_z,
                        "step_probs": probs,
                        "step_valid": step_valid,
                        "truncated": truncated,
                    }
                )
                + "\n"
            )
            f.flush()


@torch.no_grad()
def run_qwen35_reasoning_critic(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    model_setup_id: str,
    shard_path: Path,
    *,
    smoke: bool = False,
) -> None:
    """Run Qwen3.5-{9B,27B} in reasoning mode (enable_thinking=True) on DeltaBench section prompts."""
    done_ids = _load_existing_ids(shard_path)
    todo = [r for r in records if r["id"] not in done_ids]
    if not todo:
        return

    model_cfg = _get_setup(cfg, "model", model_setup_id)
    src = _resolve_model_source(model_cfg)
    max_in = int(model_cfg.get("max_input_tokens", 12288))
    max_new = 256 if smoke else int(model_cfg.get("max_new_tokens", 4096))
    temp = float(model_cfg.get("temperature", 0.6))
    top_p = float(model_cfg.get("top_p", 0.95))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(src, use_fast=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        src,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device).eval()

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with shard_path.open("a", encoding="utf-8") as f:
        for rec in tqdm(todo, desc=f"Critic {model_setup_id}"):
            user_msg = format_deltabench_critic_prompt(rec)
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            truncated = len(ids) > max_in
            if truncated:
                # Keep head + tail (so output format instructions at the end are preserved).
                keep_tail = 1024
                keep_head = max(256, max_in - keep_tail)
                ids = ids[:keep_head] + ids[-keep_tail:]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            attn = torch.ones_like(inp)
            gen = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new,
                do_sample=(temp > 0.0),
                temperature=temp if temp > 0.0 else None,
                top_p=top_p if temp > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_ids = gen[0, inp.shape[1] :].tolist()
            text = tokenizer.decode(new_ids, skip_special_tokens=True)
            pred_secs, pred_first = parse_critic_section_output(text, num_sections=int(rec["num_sections"]))
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "kind": "discrete_critic",
                        "pred_error_sections": pred_secs,
                        "pred_first_section": pred_first,
                        "n_gen_tokens": len(new_ids),
                        "closed_think": ("</think>" in text),
                        "truncated_input": truncated,
                        "raw_output": text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", required=True, choices=VALID_METHODS)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    patch_triton_hopper_workaround()
    db_cfg = _get_setup(cfg, "dataset", "deltabench_v1")
    eval_path = Path(db_cfg["eval_jsonl"])
    if args.smoke:
        smoke_eval = eval_path.parent / "smoke" / eval_path.name
        if smoke_eval.exists():
            eval_path = smoke_eval

    records = load_jsonl(eval_path)
    if args.smoke:
        max_n = int(cfg["params"].get("smoke_critic_traces", 8)) if "reasoning" in args.method else len(records)
        records = records[:max_n]

    shard_recs = [r for i, r in enumerate(records) if i % args.num_shards == args.shard_idx]
    shard_path = Path(args.out) / "scores" / args.method / f"shard{args.shard_idx}.jsonl"

    if args.method == "heuristics":
        run_heuristics(shard_recs, shard_path)
    elif args.method == "c005_softmin_zeroshot":
        run_c005_softmin_zeroshot(shard_recs, cfg, shard_path)
    elif args.method == "qwen25_math_prm_7b":
        run_qwen25_math_prm(shard_recs, cfg, shard_path)
    elif args.method == "skywork_o1_prm_7b":
        run_skywork_o1_prm(shard_recs, cfg, shard_path)
    elif args.method == "qwen35_9b_reasoning":
        run_qwen35_reasoning_critic(shard_recs, cfg, "qwen35_9b_reasoning_critic_v1", shard_path, smoke=args.smoke)
    elif args.method == "qwen35_27b_reasoning":
        run_qwen35_reasoning_critic(shard_recs, cfg, "qwen35_27b_reasoning_critic_v1", shard_path, smoke=args.smoke)


if __name__ == "__main__":
    main()
