"""Single orchestrator CLI for running all 6 prompting baselines across full Who&When and TraceElephant.

Usage
-----
    python -m baselines.run_all --config baselines/configs/gpt-5.6-luna_with_gt.yaml --data-root /path/to/data
    python -m baselines.run_all --config baselines/configs/deepseek-v4-flash_no_gt.yaml --data-root /path/to/data
    python -m baselines.run_all --config baselines/configs/smoke_dummy.yaml --data-root /path/to/data --limit 3
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Support running both as `python -m baselines.run_all` and `python baselines/run_all.py`.
_REPO_PARENT = str(Path(__file__).resolve().parents[1])
if _REPO_PARENT not in sys.path:
    sys.path.insert(0, _REPO_PARENT)

import yaml

from baselines.chief.methods import chief_program
from baselines.chief.rag import build_retriever
from baselines.errorprobe.methods import errorprobe_bt_program, errorprobe_program
from baselines.prompting.methods import all_at_once_program, binary_search_program, step_by_step_program
from baselines.raffles.methods import raffles_program
from baselines.sdbl.methods import DEFAULT_SCOPE_SIZE, sdbl_program, sdbl_ssd_program
from baselines.shared.backends import build_backend
from baselines.shared.datasets import ALL_SPLITS, TRACE_FORMATS, load_split
from baselines.shared.evaluator import evaluate_predictions, format_markdown_table
from baselines.shared.runner import TraceCacheWriter, build_prediction_doc, run_streaming

DEFAULT_METHODS: tuple[str, ...] = (
    "all_at_once",
    "step_by_step",
    "chief",
    "errorprobe",
    "raffles",
    "sdbl",
)

ALL_METHOD_REGISTRY: dict[str, Any] = {
    "all_at_once": all_at_once_program,
    "step_by_step": step_by_step_program,
    "binary_search": binary_search_program,
    "chief": chief_program,
    "errorprobe": errorprobe_program,
    "errorprobe_bt": errorprobe_bt_program,
    "raffles": raffles_program,
    "sdbl": sdbl_program,
    "sdbl_ssd": sdbl_ssd_program,
}


def _parse_kv_yaml(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        k, sep, v = pair.partition("=")
        if not sep:
            raise SystemExit(f"Expected KEY=VALUE, got {pair!r}")
        out[k.strip()] = yaml.safe_load(v)
    return out


def _parse_kv_str(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs:
        k, sep, v = pair.partition("=")
        if not sep:
            raise SystemExit(f"Expected KEY=VALUE, got {pair!r}")
        out[k.strip()] = v.strip()
    return out


def _load_yaml_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"Config file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config must be a YAML mapping: {p}")
    return data


def _sanitize_dirname(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(name)).strip("_") or "model"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run prompting failure-attribution baselines on Who&When and TraceElephant."
    )
    p.add_argument("--config", default=None, help="Optional YAML config file (CLI flags override config).")
    p.add_argument(
        "--data-root",
        default=None,
        help="Root directory containing Who&When and TraceElephant data (default: ./data/attribution or config).",
    )
    p.add_argument(
        "--output-root",
        default=None,
        help="Root directory for resumable JSONL caches and summaries (default: baselines/outputs or config).",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        choices=list(ALL_SPLITS),
        default=None,
        help="Benchmark splits to run (default: ww_hc ww_ag te_m1 te_cap).",
    )
    p.add_argument(
        "--methods",
        nargs="+",
        choices=list(ALL_METHOD_REGISTRY.keys()),
        default=None,
        help="Methods to run (default: all_at_once step_by_step chief errorprobe raffles sdbl).",
    )
    p.add_argument(
        "--trace-format",
        choices=list(TRACE_FORMATS),
        default=None,
        help="Trace presentation mode: 'unified' (default) or 'raw_output_only'.",
    )
    gt_group = p.add_mutually_exclusive_group()
    gt_group.add_argument("--with-gt", dest="include_gt", action="store_true", default=None,
                          help="Include ground-truth answer in prompts across all methods.")
    gt_group.add_argument("--no-gt", dest="include_gt", action="store_false", default=None,
                          help="Omit ground-truth answer from prompts across all methods.")

    p.add_argument("--backend", choices=["openai", "dummy"], default=None, help="LLM backend.")
    p.add_argument("--model", default=None, help="API model ID (e.g. gpt-5.6-luna, deepseek-v4-flash).")
    p.add_argument("--model-name", default=None, help="Short folder/display name for outputs (default: --model).")
    p.add_argument("--api-base-url", default=None, help="OpenAI-compatible base URL override.")
    p.add_argument("--api-base-url-env", default=None, help="Env var holding base URL (falls back to OPENAI_BASE_URL).")
    p.add_argument("--api-key-env", default=None, help="Env var holding API key (falls back to OPENAI_API_KEY).")
    p.add_argument("--api-param", action="append", default=[], metavar="KEY=VALUE",
                   help="Extra request param passed verbatim to chat.completions.create (repeatable).")
    p.add_argument("--api-header", action="append", default=[], metavar="KEY=VALUE",
                   help="Extra HTTP header sent with API requests (repeatable).")
    p.add_argument("--concurrency", type=int, default=None, help="Max concurrent in-flight API calls.")
    p.add_argument("--max-retries", type=int, default=None, help="Max retries on 429/5xx/timeout errors.")
    p.add_argument("--timeout", type=float, default=None, help="Per-request API timeout in seconds.")

    # Method & loader options
    p.add_argument("--ocr-cache", default=None, help="Optional JSON file mapping TE-M1 screenshots to OCR text.")
    p.add_argument("--max-obs-chars", type=int, default=None,
                   help="Head+tail cap for TE environment observations in unified mode (0 = unlimited).")
    p.add_argument("--step-mode", choices=["early_stop", "batch"], default=None,
                   help="Execution mode for step_by_step (default: early_stop).")
    p.add_argument("--chief-rag-mode", choices=["lexical", "faiss", "off"], default=None,
                   help="Stage-1 RAG mode for CHIEF (default: lexical).")
    p.add_argument("--chief-rag-root", default=None, help="Optional custom KB/FAISS dir for CHIEF RAG.")
    p.add_argument("--chief-step-hint", choices=["on", "off"], default=None,
                   help="Whether CHIEF appends the 0-based indexing hint sentence (default: on).")
    p.add_argument("--raffles-max-iters", type=int, default=None, help="RAFFLES refinement budget K (default: 2).")
    p.add_argument("--raffles-threshold", type=int, default=None, help="RAFFLES early-stop threshold (default: 350).")
    p.add_argument("--sdbl-strategy", choices=["easd", "ssd"], default=None,
                   help="SDBL Stage-1 strategy: 'easd' (default) or 'ssd'.")
    p.add_argument("--sdbl-scope-size", type=int, default=None, help="SDBL Stage-1 max scope size N (default: 5).")
    p.add_argument("--sdbl-chunk-steps", type=int, default=None, help="SDBL EASD chunk size in steps (default: 40).")

    p.add_argument("--limit", type=int, default=None, help="Optional cap on traces per split (great for dry runs).")
    p.add_argument("--overwrite", action="store_true", help="Discard existing predictions.jsonl and rerun.")
    p.add_argument("--quiet", action="store_true", help="Suppress tqdm progress bars.")
    return p


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _load_yaml_config(args.config)

    def pick(cli_val: Any, cfg_key: str, default: Any) -> Any:
        if cli_val is not None:
            return cli_val
        if cfg_key in cfg and cfg[cfg_key] is not None:
            return cfg[cfg_key]
        return default

    api_params = dict(cfg.get("api_params") or cfg.get("params") or {})
    api_params.update(_parse_kv_yaml(args.api_param))

    api_headers = dict(cfg.get("api_headers") or cfg.get("headers") or {})
    api_headers.update(_parse_kv_str(args.api_header))

    model = pick(args.model, "model", "dummy")
    model_name = pick(args.model_name, "model_name", _sanitize_dirname(model))
    include_gt = pick(args.include_gt, "include_gt", False)

    return {
        "data_root": str(pick(args.data_root, "data_root", "data/attribution")),
        "output_root": str(pick(args.output_root, "output_root", "baselines/outputs")),
        "splits": list(pick(args.splits, "splits", list(ALL_SPLITS))),
        "methods": list(pick(args.methods, "methods", list(DEFAULT_METHODS))),
        "trace_format": str(pick(args.trace_format, "trace_format", "unified")),
        "include_gt": bool(include_gt),
        "backend": str(pick(args.backend, "backend", "openai")),
        "model": str(model),
        "model_name": str(model_name),
        "api_base_url": pick(args.api_base_url, "api_base_url", None),
        "api_base_url_env": pick(args.api_base_url_env, "api_base_url_env", None),
        "api_key_env": str(pick(args.api_key_env, "api_key_env", "OPENAI_API_KEY")),
        "api_params": api_params,
        "api_headers": api_headers,
        "pricing_per_1m": dict(cfg.get("pricing_per_1m") or {}),
        "concurrency": int(pick(args.concurrency, "concurrency", 8)),
        "max_retries": int(pick(args.max_retries, "max_retries", 6)),
        "timeout": float(pick(args.timeout, "timeout", 300.0)),
        "ocr_cache": pick(args.ocr_cache, "ocr_cache", None),
        "max_obs_chars": int(pick(args.max_obs_chars, "max_obs_chars", 12000)),
        "step_mode": str(pick(args.step_mode, "step_mode", "early_stop")),
        "chief_rag_mode": str(pick(args.chief_rag_mode, "chief_rag_mode", "lexical")),
        "chief_rag_root": pick(args.chief_rag_root, "chief_rag_root", None),
        "chief_step_hint": str(pick(args.chief_step_hint, "chief_step_hint", "on")) == "on",
        "raffles_max_iters": int(pick(args.raffles_max_iters, "raffles_max_iters", 2)),
        "raffles_threshold": int(pick(args.raffles_threshold, "raffles_threshold", 350)),
        "sdbl_strategy": str(pick(args.sdbl_strategy, "sdbl_strategy", "easd")),
        "sdbl_scope_size": int(pick(args.sdbl_scope_size, "sdbl_scope_size", DEFAULT_SCOPE_SIZE)),
        "sdbl_chunk_steps": int(pick(args.sdbl_chunk_steps, "sdbl_chunk_steps", 40)),
        "limit": pick(args.limit, "limit", None),
        "overwrite": bool(args.overwrite),
        "quiet": bool(args.quiet),
    }


def run_benchmark(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Execute all configured (split, method) combinations with per-trace JSONL resume."""
    gt_tag = "with_gt" if settings["include_gt"] else "no_gt"
    out_root = Path(settings["output_root"])

    backend = build_backend(
        settings["backend"],
        model=settings["model"],
        base_url=settings["api_base_url"],
        base_url_env=settings["api_base_url_env"],
        api_key_env=settings["api_key_env"],
        headers=settings["api_headers"],
        params=settings["api_params"],
        concurrency=settings["concurrency"],
        max_retries=settings["max_retries"],
        timeout=settings["timeout"],
        pricing_per_1m=settings["pricing_per_1m"],
    )

    chief_retriever = None
    if "chief" in settings["methods"]:
        chief_retriever = build_retriever(
            rag_mode=settings["chief_rag_mode"],
            rag_root=settings["chief_rag_root"],
        )

    summary_rows: list[dict[str, Any]] = []

    for split in settings["splits"]:
        records = load_split(
            split,
            settings["data_root"],
            trace_format=settings["trace_format"],
            ocr_cache_path=settings["ocr_cache"],
            max_obs_chars=settings["max_obs_chars"],
            limit=settings["limit"],
        )
        expected_ids = [r["id"] for r in records]
        print(
            f"\n=== Split: {split} | n={len(records)} | format={settings['trace_format']} | gt={gt_tag} ==="
        )

        for method in settings["methods"]:
            run_dir = out_root / settings["trace_format"] / gt_tag / settings["model_name"] / split / method
            cache = TraceCacheWriter(run_dir, overwrite=settings["overwrite"])
            existing = cache.load_existing()
            remaining = [r for r in records if r["id"] not in existing]

            print(
                f"  [{method}] {len(existing)} cached, {len(remaining)} remaining -> {cache.jsonl_path}"
            )

            t0 = time.perf_counter()
            run_stats = {"succeeded": 0, "failed": 0}
            if remaining:
                program_fn = ALL_METHOD_REGISTRY[method]

                def _make_program(rec: dict[str, Any]):
                    if method == "chief":
                        return program_fn(
                            rec,
                            retriever=chief_retriever,
                            include_gt=settings["include_gt"],
                            include_step_hint=settings["chief_step_hint"],
                        )
                    if method == "raffles":
                        return program_fn(
                            rec,
                            max_iters=settings["raffles_max_iters"],
                            threshold=settings["raffles_threshold"],
                            include_gt=settings["include_gt"],
                        )
                    if method == "sdbl":
                        return program_fn(
                            rec,
                            strategy=settings["sdbl_strategy"],
                            scope_size=settings["sdbl_scope_size"],
                            chunk_steps=settings["sdbl_chunk_steps"],
                            include_gt=settings["include_gt"],
                        )
                    if method == "sdbl_ssd":
                        return program_fn(
                            rec,
                            scope_size=settings["sdbl_scope_size"],
                            include_gt=settings["include_gt"],
                        )
                    if method == "step_by_step":
                        return program_fn(
                            rec,
                            step_mode=settings["step_mode"],
                            include_gt=settings["include_gt"],
                        )
                    return program_fn(rec, include_gt=settings["include_gt"])

                programs = [(rec, _make_program(rec)) for rec in remaining]

                def _on_done(rec: dict[str, Any], pred: dict[str, Any], trace_usage: dict[str, Any]) -> None:
                    doc = build_prediction_doc(
                        rec,
                        pred,
                        trace_usage,
                        method=method,
                        model_name=settings["model_name"],
                        backend_type=settings["backend"],
                        include_gt=settings["include_gt"],
                        trace_format=settings["trace_format"],
                        pricing_per_1m=settings["pricing_per_1m"],
                    )
                    cache.append(doc)

                run_stats = run_streaming(
                    programs,
                    backend,
                    _on_done,
                    max_workers=settings["concurrency"],
                    desc=f"{split}/{method}",
                    show_progress=not settings["quiet"],
                )

            elapsed = time.perf_counter() - t0
            final_preds = cache.load_existing()
            metrics = evaluate_predictions(final_preds, expected_ids=expected_ids)

            cache.write_meta(
                {
                    "model": settings["model_name"],
                    "model_arg": settings["model"],
                    "backend": settings["backend"],
                    "request_params": backend.request_params,
                    "split": split,
                    "method": method,
                    "trace_format": settings["trace_format"],
                    "gt_in_prompt": settings["include_gt"],
                    "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "elapsed_s": round(elapsed, 3),
                    "last_run_stats": run_stats,
                    "metrics": metrics,
                }
            )

            row = {
                "model": settings["model_name"],
                "split": split,
                "method": method,
                "trace_format": settings["trace_format"],
                "gt_in_prompt": settings["include_gt"],
                **metrics,
            }
            summary_rows.append(row)

            # Also emit ReCast WW-AG n=124 subset row automatically when running full WW-AG.
            if split == "ww_ag":
                recast_ids = [r["id"] for r in records if not r.get("recast_excluded", False)]
                if len(recast_ids) < len(expected_ids):
                    rc_metrics = evaluate_predictions(final_preds, expected_ids=recast_ids)
                    summary_rows.append(
                        {
                            "model": settings["model_name"],
                            "split": "ww_ag_recast124",
                            "method": method,
                            "trace_format": settings["trace_format"],
                            "gt_in_prompt": settings["include_gt"],
                            **rc_metrics,
                        }
                    )

    if summary_rows:
        print("\n=== Run Summary ===")
        print(format_markdown_table(summary_rows))
    return summary_rows


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = resolve_settings(args)
    run_benchmark(settings)


if __name__ == "__main__":
    main()
