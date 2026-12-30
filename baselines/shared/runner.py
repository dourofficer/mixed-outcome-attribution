"""Resumable JSONL cache writer and concurrent streaming runner for generator method programs.

Inputs
    programs    list of (TraceRecord, generator_program) pairs
    backend     OpenAIBackend or DummyBackend exposing generate_with_usage()
    cache       TraceCacheWriter managing predictions.jsonl and _run_meta.json

Outputs
    run_streaming       executes programs concurrently on a thread pool with tqdm progress,
                        remaps local predicted steps back to orig_step_idx via orig_step_map,
                        records per-trace token/cost usage, and appends atomically to JSONL
    TraceCacheWriter    append-only resumable JSONL cache with crash-safe loading & dedupe
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generator

from tqdm import tqdm

from .backends import CallUsage

logger = logging.getLogger(__name__)

Program = Generator[list[list[dict[str, Any]]], list[str], dict[str, Any]]
OnDone = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], None]


def remap_local_step(local_step: int | None, orig_step_map: list[int]) -> int | None:
    """Map a local 0-based index in record['history'] back to the exact original trace index."""
    if local_step is None:
        return None
    try:
        idx = int(local_step)
    except (TypeError, ValueError):
        return None
    if 0 <= idx < len(orig_step_map):
        return int(orig_step_map[idx])
    return None


def remap_ranked_steps(
    local_primary: int | None,
    local_ranked: list[int] | None,
    orig_step_map: list[int],
) -> list[int]:
    """Deduplicate and map local ranked steps to original indices, keeping primary step first."""
    ordered: list[int] = []
    seen: set[int] = set()
    raw_list: list[Any] = []
    if local_primary is not None:
        raw_list.append(local_primary)
    if local_ranked:
        raw_list.extend(local_ranked)
    for item in raw_list:
        mapped = remap_local_step(item, orig_step_map)
        if mapped is not None and mapped not in seen:
            seen.add(mapped)
            ordered.append(mapped)
    return ordered


class TraceCacheWriter:
    """Resumable per-trace JSONL cache (`predictions.jsonl`) with crash-safe reload."""

    def __init__(self, run_dir: str | Path, *, overwrite: bool = False) -> None:
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.dir / "predictions.jsonl"
        self.meta_path = self.dir / "_run_meta.json"
        self._lock = threading.Lock()
        if overwrite and self.jsonl_path.exists():
            self.jsonl_path.unlink()

    def load_existing(self) -> dict[str, dict[str, Any]]:
        """Read valid completed trace rows from predictions.jsonl (latest entry per id wins)."""
        existing: dict[str, dict[str, Any]] = {}
        if not self.jsonl_path.is_file():
            return existing
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    logger.warning(
                        "Ignoring truncated/corrupt JSONL line %d in %s (safe resume)",
                        line_no,
                        self.jsonl_path,
                    )
                    continue
                if isinstance(obj, dict) and "id" in obj:
                    existing[str(obj["id"])] = obj
        return existing

    def done_ids(self) -> set[str]:
        return set(self.load_existing().keys())

    def append(self, doc: dict[str, Any]) -> None:
        """Append one completed trace record and flush immediately for crash safety."""
        payload = json.dumps(doc, ensure_ascii=False) + "\n"
        with self._lock:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())

    def write_meta(self, meta: dict[str, Any]) -> None:
        """Atomically write run metadata snapshot."""
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.meta_path)


def run_streaming(
    programs: list[tuple[dict[str, Any], Program]],
    backend: Any,
    on_done: OnDone,
    *,
    max_workers: int = 8,
    desc: str = "Running",
    show_progress: bool = True,
) -> dict[str, int]:
    """Drive each trajectory program independently on a thread pool.

    Backend errors (after retries are exhausted) are caught per trajectory so that
    in-flight failures never abort the batch and failed traces are NOT written to cache
    (allowing clean resume on rerun).
    """
    stats = {"succeeded": 0, "failed": 0}
    stats_lock = threading.Lock()
    done_lock = threading.Lock()
    pbar = tqdm(total=len(programs), desc=desc, disable=not show_progress)

    def _accumulate_usage(usages: list[CallUsage], total: dict[str, Any]) -> None:
        for u in usages:
            total["calls"] += 1
            total["prompt_tokens"] += u.prompt_tokens
            total["completion_tokens"] += u.completion_tokens
            total["total_tokens"] += u.total_tokens
            total["retries"] += u.retries
            total["latency_s"] += u.latency_s

    def drive(record: dict[str, Any], gen: Program) -> None:
        trace_usage: dict[str, Any] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "retries": 0,
            "latency_s": 0.0,
        }
        t0 = time.perf_counter()
        try:
            try:
                prompts = next(gen)
            except StopIteration as si:
                trace_usage["wall_s"] = round(time.perf_counter() - t0, 4)
                trace_usage["latency_s"] = round(trace_usage["latency_s"], 4)
                with done_lock:
                    on_done(record, si.value, trace_usage)
                with stats_lock:
                    stats["succeeded"] += 1
                return

            while True:
                if hasattr(backend, "generate_with_usage"):
                    pairs = backend.generate_with_usage(prompts)
                    outputs = [txt for txt, _ in pairs]
                    _accumulate_usage([u for _, u in pairs], trace_usage)
                else:
                    outputs = backend.generate(prompts)
                    trace_usage["calls"] += len(prompts)
                try:
                    prompts = gen.send(outputs)
                except StopIteration as si:
                    trace_usage["wall_s"] = round(time.perf_counter() - t0, 4)
                    trace_usage["latency_s"] = round(trace_usage["latency_s"], 4)
                    with done_lock:
                        on_done(record, si.value, trace_usage)
                    with stats_lock:
                        stats["succeeded"] += 1
                    return
        except Exception as exc:  # noqa: BLE001 — per-trajectory isolation for resume
            logger.error(
                "Trajectory %s failed (%s: %s) — skipped without writing (rerun to resume)",
                record.get("id"),
                type(exc).__name__,
                exc,
            )
            with stats_lock:
                stats["failed"] += 1
        finally:
            pbar.update(1)

    workers = max(1, min(int(max_workers), max(1, len(programs))))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(drive, rec, gen) for rec, gen in programs]
        for fut in futures:
            fut.result()

    pbar.close()
    return stats


def build_prediction_doc(
    record: dict[str, Any],
    pred: dict[str, Any],
    trace_usage: dict[str, Any],
    *,
    method: str,
    model_name: str,
    backend_type: str,
    include_gt: bool,
    trace_format: str,
    pricing_per_1m: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical JSONL record with exact orig_step_idx remapping and cost accounting."""
    orig_map = list(record["orig_step_map"])
    local_step = pred.get("predicted_step")
    orig_step = remap_local_step(local_step, orig_map)
    local_ranked = pred.get("ranked_steps")
    orig_ranked = remap_ranked_steps(local_step, local_ranked, orig_map)

    pricing = pricing_per_1m or {}
    in_p = float(pricing.get("input", 0.0) or 0.0)
    out_p = float(pricing.get("output", 0.0) or 0.0)
    est_cost = (
        trace_usage.get("prompt_tokens", 0) * in_p + trace_usage.get("completion_tokens", 0) * out_p
    ) / 1_000_000.0
    usage_doc = {**trace_usage, "estimated_cost_usd": round(est_cost, 6)}

    extra_fields = {
        k: v
        for k, v in pred.items()
        if k not in ("predicted_agent", "predicted_step", "ranked_steps", "raw", "calls")
    }

    return {
        "id": record["id"],
        "split": record["split"],
        "source_group": record.get("source_group"),
        "filename": record.get("filename"),
        "question_id": record.get("question_id"),
        "recast_excluded": bool(record.get("recast_excluded", False)),
        "method": method,
        "model": model_name,
        "backend": backend_type,
        "trace_format": trace_format,
        "gt_in_prompt": bool(include_gt),
        "predicted_agent": pred.get("predicted_agent"),
        "predicted_step": orig_step,
        "predicted_step_local": local_step,
        "ranked_steps": orig_ranked,
        "ranked_steps_local": local_ranked if local_ranked is not None else ([local_step] if local_step is not None else []),
        "gold_agent": record.get("gold_agent"),
        "gold_step": record.get("gold_step"),
        "gold_step_raw_id": record.get("gold_step_raw_id"),
        "raw_num_steps": record.get("raw_num_steps"),
        "kept_num_steps": len(orig_map),
        "usage": usage_doc,
        "raw": pred.get("raw"),
        "calls": pred.get("calls", []),
        "extra": extra_fields,
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
