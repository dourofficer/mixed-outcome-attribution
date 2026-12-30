"""Unified evaluator and Markdown/JSON table aggregator for all prompting baselines.

Inputs
    predictions     dict[trace_id, prediction_doc] loaded from predictions.jsonl
    expected_ids    optional ordered list of expected trace IDs for exact denominator accounting

Outputs
    evaluate_predictions    computes Agent@1, Step@1, Step@3, Step@5, Within-1, parse stats,
                            and token/cost totals (always scored on exact orig_step_idx!)
    format_markdown_table   renders a clean publication-style Markdown summary table
"""
from __future__ import annotations

from typing import Any, Iterable

from .common import normalize_agent_name, normalize_step_value


def agent_hit(pred_agent: Any, gold_agent: Any) -> bool:
    """Standard Who&When / TraceElephant Agent@1 match (normalized equality or gold substring)."""
    p = normalize_agent_name(pred_agent)
    g = normalize_agent_name(gold_agent)
    if not p or not g:
        return False
    return p == g or g in p


def step_hit(pred_step: Any, gold_step: Any) -> bool:
    """Exact original-step-index integer match."""
    p = normalize_step_value(pred_step)
    g = normalize_step_value(gold_step)
    if p is None or g is None:
        return False
    return p == g


def within_k_hit(pred_step: Any, gold_step: Any, radius: int = 1) -> bool:
    """True when |pred_step - gold_step| <= radius on exact original step indices."""
    p = normalize_step_value(pred_step)
    g = normalize_step_value(gold_step)
    if p is None or g is None:
        return False
    return abs(p - g) <= radius


def topk_step_hit(doc: dict[str, Any], gold_step: Any, k: int) -> bool:
    """True if gold_step appears in the top-K predicted original step indices."""
    g = normalize_step_value(gold_step)
    if g is None:
        return False
    ranked = doc.get("ranked_steps")
    if isinstance(ranked, list) and ranked:
        cands = [normalize_step_value(x) for x in ranked[:k]]
    else:
        p = normalize_step_value(doc.get("predicted_step"))
        cands = [p] if p is not None else []
    return any(c is not None and c == g for c in cands)


def evaluate_predictions(
    preds: dict[str, dict[str, Any]],
    expected_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Score a prediction dictionary over expected_ids (missing traces count as wrong)."""
    ids = list(expected_ids) if expected_ids is not None else sorted(preds.keys())
    n_expected = len(ids)
    n_present = 0
    n_parsed = 0
    n_no_pred = 0
    n_fmt_fail = 0

    a1 = s1 = s3 = s5 = w1 = 0
    total_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    est_cost_usd = 0.0

    for tid in ids:
        doc = preds.get(str(tid))
        if doc is None:
            continue
        n_present += 1
        p_step = normalize_step_value(doc.get("predicted_step"))
        if p_step is not None:
            n_parsed += 1
        elif doc.get("raw") is None:
            n_no_pred += 1
        else:
            n_fmt_fail += 1

        g_agent = doc.get("gold_agent")
        g_step = doc.get("gold_step")

        a1 += int(agent_hit(doc.get("predicted_agent"), g_agent))
        s1 += int(step_hit(p_step, g_step))
        s3 += int(topk_step_hit(doc, g_step, 3))
        s5 += int(topk_step_hit(doc, g_step, 5))
        w1 += int(within_k_hit(p_step, g_step, radius=1))

        usage = doc.get("usage") or {}
        total_calls += int(usage.get("calls", 0) or 0)
        prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        total_tokens += int(usage.get("total_tokens", 0) or 0)
        est_cost_usd += float(usage.get("estimated_cost_usd", 0.0) or 0.0)

    denom = n_expected if n_expected > 0 else 1
    return {
        "n_expected": n_expected,
        "n_completed": n_present,
        "complete": n_present == n_expected and n_expected > 0,
        "n_parsed": n_parsed,
        "n_no_pred": n_no_pred,
        "n_fmt_fail": n_fmt_fail,
        "agent_at_1": a1 / denom if n_expected else 0.0,
        "step_at_1": s1 / denom if n_expected else 0.0,
        "step_at_3": s3 / denom if n_expected else 0.0,
        "step_at_5": s5 / denom if n_expected else 0.0,
        "within_1": w1 / denom if n_expected else 0.0,
        "calls": total_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(est_cost_usd, 6),
    }


def _pct(val: float) -> str:
    return f"{100.0 * val:.2f}%"


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Format evaluated summary rows into a clean single-line-per-row GitHub Markdown table."""
    header = (
        "| Model | Split | Method | Format | GT | Done | Agent@1 | Step@1 | Step@3 | Step@5 | Within-1 | Calls | Tokens | Est. USD |"
    )
    sep = (
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header, sep]
    for r in rows:
        done_str = f"{r['n_completed']}/{r['n_expected']}"
        gt_str = "with-gt" if r.get("gt_in_prompt") else "no-gt"
        cost_str = f"${r.get('estimated_cost_usd', 0.0):.4f}"
        lines.append(
            f"| {r['model']} | {r['split']} | {r['method']} | {r.get('trace_format', 'unified')} | {gt_str} "
            f"| {done_str} | {_pct(r['agent_at_1'])} | {_pct(r['step_at_1'])} | {_pct(r['step_at_3'])} "
            f"| {_pct(r['step_at_5'])} | {_pct(r['within_1'])} | {r.get('calls', 0)} | {r.get('total_tokens', 0)} | {cost_str} |"
        )
    return "\n".join(lines)
