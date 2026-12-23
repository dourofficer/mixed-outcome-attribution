"""Frozen Qwen3-Embedding-0.6B feature extractor for StepFinder with disk caching.

Inputs
    records         list of StepFinderRecord
    model_path      path to local Qwen3-Embedding-0.6B checkpoint
    cache_path      optional .pt cache file for resumable extraction

Outputs
    extract_or_load_features  returns list of StepFinder feature dicts with
                              content_features [T, 128], agent_features [T, 32],
                              mistake_labels [T], orig_step_indices, gold_orig_indices
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.stepfinder.datasets import (
    StepFinderRecord,
)

DEFAULT_EMBED_MODEL = Path("/export/home3/thanhdo/hub/Qwen/Qwen3-Embedding-0.6B")
MAX_LENGTH = 8192
CONTENT_DIM = 128
AGENT_DIM = 32


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Verbatim Qwen3-Embedding last-token pooling (handles left or right padding)."""
    left_padding = bool(attention_mask[:, -1].sum().item() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


class Qwen3StepFinderEncoder:
    """Frozen Qwen3-Embedding-0.6B encoder with length-sorted dynamic batching and string memo."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_EMBED_MODEL,
        *,
        device: str = "cuda",
        max_length: int = MAX_LENGTH,
        max_batch_size: int = 32,
        max_batch_tokens: int = 24576,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.max_length = int(max_length)
        self.max_batch_size = int(max_batch_size)
        self.max_batch_tokens = int(max_batch_tokens)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            dtype=dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self._cache: dict[tuple[str, int], np.ndarray] = {}
        self.n_truncated = 0

    def encode_many(self, texts: list[str], dim: int, desc: str = "embed") -> list[np.ndarray]:
        """Encode a list of strings to float32 vectors of width `dim`, deduplicated & cached."""
        out: list[np.ndarray | None] = [None] * len(texts)
        missing_map: dict[str, list[int]] = {}
        for i, t in enumerate(texts):
            if not t or not t.strip():
                out[i] = np.zeros(dim, dtype=np.float32)
                continue
            key = (t, dim)
            if key in self._cache:
                out[i] = self._cache[key]
            else:
                missing_map.setdefault(t, []).append(i)

        if missing_map:
            unique_texts = list(missing_map.keys())
            # Approximate char length sort to minimize padding waste in dynamic batches
            order = sorted(range(len(unique_texts)), key=lambda idx: len(unique_texts[idx]))
            batches: list[list[int]] = []
            cur_batch: list[int] = []
            cur_max_tok = 0
            for idx in order:
                # Conservative token estimate (~3 chars/token, capped at max_length)
                est_tok = min(self.max_length, max(8, len(unique_texts[idx]) // 3 + 16))
                next_max = max(cur_max_tok, est_tok)
                if cur_batch and (
                    len(cur_batch) >= self.max_batch_size
                    or next_max * (len(cur_batch) + 1) > self.max_batch_tokens
                ):
                    batches.append(cur_batch)
                    cur_batch = [idx]
                    cur_max_tok = est_tok
                else:
                    cur_batch.append(idx)
                    cur_max_tok = next_max
            if cur_batch:
                batches.append(cur_batch)

            pbar = tqdm(batches, desc=f"{desc} (dim={dim}, uniq={len(unique_texts)})", leave=False)
            with torch.inference_mode():
                for b_idxs in pbar:
                    b_texts = [unique_texts[k] for k in b_idxs]
                    inputs = self.tokenizer(
                        b_texts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    if int(inputs["input_ids"].shape[1]) >= self.max_length:
                        self.n_truncated += int((inputs["attention_mask"].sum(dim=1) >= self.max_length).sum().item())
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    model_out = self.model(**inputs)
                    pooled = last_token_pool(model_out.last_hidden_state, inputs["attention_mask"])
                    if pooled.shape[1] >= dim:
                        vecs = pooled[:, :dim].float().cpu().numpy().astype(np.float32)
                    else:
                        raw_np = pooled.float().cpu().numpy().astype(np.float32)
                        vecs = np.pad(raw_np, ((0, 0), (0, dim - raw_np.shape[1])), mode="constant")
                    for k, vec in zip(b_idxs, vecs):
                        txt = unique_texts[k]
                        self._cache[(txt, dim)] = vec
                        for orig_pos in missing_map[txt]:
                            out[orig_pos] = vec

        return [v if v is not None else np.zeros(dim, dtype=np.float32) for v in out]


def _records_signature(
    records: list[StepFinderRecord],
    model_path: str | Path,
    content_dim: int,
    agent_dim: int,
    max_length: int,
) -> str:
    h = hashlib.sha256()
    meta = {
        "model_path": str(Path(model_path).resolve()),
        "content_dim": content_dim,
        "agent_dim": agent_dim,
        "max_length": max_length,
        "n": len(records),
    }
    h.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
    for r in records:
        h.update(r.id.encode("utf-8"))
        h.update(str(len(r.step_contents)).encode("utf-8"))
        h.update(str(r.gold_candidate_idx).encode("utf-8"))
        if r.step_contents:
            h.update(r.step_contents[0][:64].encode("utf-8", errors="ignore"))
            h.update(r.step_agents[0].encode("utf-8", errors="ignore"))
    return h.hexdigest()[:16]


def extract_or_load_features(
    records: list[StepFinderRecord],
    *,
    encoder: Qwen3StepFinderEncoder | None,
    model_path: str | Path = DEFAULT_EMBED_MODEL,
    cache_path: Path | None = None,
    content_dim: int = CONTENT_DIM,
    agent_dim: int = AGENT_DIM,
    max_length: int = MAX_LENGTH,
    desc: str = "dataset",
) -> list[dict[str, Any]]:
    """Extract or load cached StepFinder feature payloads for a list of records."""
    sig = _records_signature(records, model_path, content_dim, agent_dim, max_length)
    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("signature") == sig and len(cached.get("samples", [])) == len(records):
            print(f"[stepfinder:cache] loaded {len(records)} cached samples from {cache_path}", flush=True)
            return cached["samples"]

    if encoder is None:
        raise RuntimeError(f"Cache miss at {cache_path} and no encoder supplied.")

    flat_contents: list[str] = []
    flat_agents: list[str] = []
    spans: list[tuple[int, int]] = []
    for r in records:
        s0 = len(flat_contents)
        flat_contents.extend(r.step_contents)
        flat_agents.extend(r.step_agents)
        spans.append((s0, len(flat_contents)))

    content_vecs = encoder.encode_many(flat_contents, content_dim, desc=f"{desc}:content")
    agent_vecs = encoder.encode_many(flat_agents, agent_dim, desc=f"{desc}:agent")

    samples: list[dict[str, Any]] = []
    for r, (s0, s1) in zip(records, spans):
        L = s1 - s0
        if L > 0:
            c_mat = np.stack(content_vecs[s0:s1], axis=0).astype(np.float32)
            a_mat = np.stack(agent_vecs[s0:s1], axis=0).astype(np.float32)
        else:
            c_mat = np.zeros((0, content_dim), dtype=np.float32)
            a_mat = np.zeros((0, agent_dim), dtype=np.float32)
        labels = np.zeros(L, dtype=np.int64)
        trainable = False
        if r.gold_candidate_idx is not None and 0 <= r.gold_candidate_idx < L:
            labels[r.gold_candidate_idx] = 1
            trainable = True
        samples.append(
            {
                "id": r.id,
                "source": r.source,
                "question": r.question,
                "content_features": c_mat,
                "agent_features": a_mat,
                "mistake_labels": labels,
                "trainable": trainable,
                "num_steps": L,
                "orig_step_indices": list(r.orig_step_indices),
                "gold_candidate_idx": r.gold_candidate_idx,
                "gold_orig_indices": list(r.gold_orig_indices),
            }
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".pt.tmp")
        torch.save({"signature": sig, "samples": samples}, tmp)
        tmp.replace(cache_path)
        print(f"[stepfinder:cache] saved {len(samples)} samples to {cache_path}", flush=True)
    return samples
