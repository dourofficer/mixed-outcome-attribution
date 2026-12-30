"""Shared text-cleaning, role-normalization, and JSON parsing helpers.

Inputs
    raw LLM text, agent role strings, numeric step strings, long observations

Outputs
    strip_think          removes <think>...</think> reasoning blocks safely
    strip_markdown       removes cosmetic markdown symbols (*, `, #) for regex parsers
    standardize_role     collapses Orchestrator variants for evaluation parity
    normalize_agent_name lowercase whitespace-normalized agent name
    normalize_step_value coerces integer/float/numeric strings to int or None
    extract_json_object  extracts a JSON dict from fenced or raw model output
    truncate_head_tail   deterministic head+tail character truncation for long tool outputs
"""
from __future__ import annotations

import json
import re
from typing import Any

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_DANGLING_CLOSE = re.compile(r"^.*?</think>", re.DOTALL | re.IGNORECASE)
_DANGLING_OPEN = re.compile(r"<think>(?!.*</think>).*\Z", re.DOTALL | re.IGNORECASE)
_BARE_THINK_TAGS = re.compile(r"</?think>", re.IGNORECASE)
_MARKDOWN_RE = re.compile(r"[*`#]")
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def strip_think(text: str | None) -> str:
    """Remove reasoning blocks so downstream regex/JSON parsers see only the final answer."""
    if text is None:
        return ""
    out = _THINK_BLOCK.sub("", str(text))
    if "</think>" in out.lower():
        out = _DANGLING_CLOSE.sub("", out)
    out = _DANGLING_OPEN.sub("", out)
    out = _BARE_THINK_TAGS.sub("", out)
    return out.strip()


def strip_markdown(text: str) -> str:
    """Strip cosmetic markdown decorators (*, `, #) without changing content tokens."""
    return _MARKDOWN_RE.sub("", text)


def standardize_role(role: str) -> str:
    """Collapse all Orchestrator variants to 'Orchestrator' for evaluation parity."""
    raw = str(role or "").strip()
    if "orchestrator" in raw.lower():
        return "Orchestrator"
    return raw


def normalize_agent_name(name: Any) -> str | None:
    """Normalize an agent name for case- and whitespace-insensitive comparison."""
    if name is None:
        return None
    s = standardize_role(str(name))
    s = s.split("(", 1)[0]
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s or None


def normalize_step_value(value: Any) -> int | None:
    """Coerce an integer, float, or numeric string (e.g. '3', '3.0', 'Step 3') to int."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except (TypeError, ValueError):
        m = re.search(r"\b(\d+)\b", s)
        return int(m.group(1)) if m else None


def extract_json_object(raw: str) -> dict[str, Any]:
    """Extract the primary JSON dict from fenced ```json blocks or outermost braces.

    Raises ValueError if no valid JSON object can be decoded.
    """
    text = strip_think(raw)
    candidates: list[str] = []
    for m in _JSON_FENCE.finditer(text):
        candidates.append(m.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # Lenient fallback for unescaped LaTeX backslashes or raw newlines inside strings.
            repaired = re.sub(r'\\(?![\\/"bfnrtu])', r"\\\\", cand)
            try:
                obj = json.loads(repaired, strict=False)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("No valid JSON object found in model response")


def truncate_head_tail(text: str, max_chars: int, head_ratio: float = 0.6) -> str:
    """Keep head and tail of overly long observations without losing error tracebacks."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker_reserve = 48
    if max_chars <= marker_reserve + 16:
        return text[:max_chars]
    budget = max_chars - marker_reserve
    head_len = max(1, int(budget * head_ratio))
    tail_len = max(1, budget - head_len)
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n... [truncated {omitted} chars] ...\n{text[-tail_len:]}"
