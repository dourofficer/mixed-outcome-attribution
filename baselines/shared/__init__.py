"""Shared infrastructure for self-contained prompting baselines."""

from .backends import BackendUsage, DummyBackend, OpenAIBackend, build_backend
from .common import (
    extract_json_object,
    normalize_agent_name,
    normalize_step_value,
    standardize_role,
    strip_markdown,
    strip_think,
    truncate_head_tail,
)
from .datasets import (
    ALL_SPLITS,
    RECAST_WW_AG_EXCLUDED,
    TRACE_FORMATS,
    TraceRecord,
    load_split,
)
from .evaluator import evaluate_predictions, format_markdown_table
from .runner import TraceCacheWriter, run_streaming

__all__ = [
    "ALL_SPLITS",
    "BackendUsage",
    "DummyBackend",
    "OpenAIBackend",
    "RECAST_WW_AG_EXCLUDED",
    "TRACE_FORMATS",
    "TraceCacheWriter",
    "TraceRecord",
    "build_backend",
    "evaluate_predictions",
    "extract_json_object",
    "format_markdown_table",
    "load_split",
    "normalize_agent_name",
    "normalize_step_value",
    "run_streaming",
    "standardize_role",
    "strip_markdown",
    "strip_think",
    "truncate_head_tail",
]
