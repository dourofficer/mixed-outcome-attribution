"""OpenAI-compatible API backend (with retries, rate-limit backoff, token/cost tracking) and DummyBackend.

Inputs
    model           API model identifier (e.g. 'gpt-5.6-luna', 'deepseek-v4-flash')
    base_url        optional OpenAI-compatible endpoint URL
    api_key_env     primary env var for API key (falls back to OPENAI_API_KEY)
    base_url_env    optional env var for base URL (falls back to OPENAI_BASE_URL)
    params          verbatim request kwargs sent to chat.completions.create
    concurrency     global bounded semaphore limiting concurrent in-flight API calls
    max_retries     exponential backoff + jitter retries on 429 / 5xx / timeout / connection errors
    pricing_per_1m  optional {'input': float, 'output': float} USD per 1M tokens for cost accounting

Outputs
    OpenAIBackend   thread-safe chat completions backend returning GenerationResult or text list
    DummyBackend    deterministic offline backend for smoke & unit testing (zero network calls)
    BackendUsage    thread-safe token & cost accumulator
"""
from __future__ import annotations

import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
_RETRYABLE_NAMES = ("timeout", "connection", "ratelimit", "internalserver", "apiconnection", "serviceunavailable")


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is not None:
        return int(status) in _RETRYABLE_STATUS
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(k in type(exc).__name__.lower() for k in _RETRYABLE_NAMES)


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers and isinstance(headers, dict):
        ra = headers.get("retry-after") or headers.get("Retry-After")
        if ra is not None:
            try:
                return max(0.0, float(ra))
            except (TypeError, ValueError):
                return None
    return None


@dataclass
class CallUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_s": round(self.latency_s, 4),
            "retries": self.retries,
        }


class BackendUsage:
    """Thread-safe aggregate token, call, retry, and USD cost tracker."""

    def __init__(self, pricing_per_1m: dict[str, float] | None = None) -> None:
        self._lock = threading.Lock()
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.retries: int = 0
        self.total_latency_s: float = 0.0
        pricing = pricing_per_1m or {}
        self.input_price_per_1m = float(pricing.get("input", 0.0) or 0.0)
        self.output_price_per_1m = float(pricing.get("output", 0.0) or 0.0)

    def add(self, usage: CallUsage) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += usage.prompt_tokens
            self.completion_tokens += usage.completion_tokens
            self.total_tokens += usage.total_tokens
            self.retries += usage.retries
            self.total_latency_s += usage.latency_s

    def estimate_cost_usd(self, prompt_tokens: int | None = None, completion_tokens: int | None = None) -> float:
        pt = self.prompt_tokens if prompt_tokens is None else prompt_tokens
        ct = self.completion_tokens if completion_tokens is None else completion_tokens
        return (pt * self.input_price_per_1m + ct * self.output_price_per_1m) / 1_000_000.0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "retries": self.retries,
                "total_latency_s": round(self.total_latency_s, 3),
                "estimated_cost_usd": round(self.estimate_cost_usd(self.prompt_tokens, self.completion_tokens), 6),
                "pricing_per_1m": {
                    "input": self.input_price_per_1m,
                    "output": self.output_price_per_1m,
                },
            }


class OpenAIBackend:
    """Thread-safe OpenAI-compatible chat-completions backend."""

    prefers_streaming = True

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        base_url_env: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        concurrency: int = 8,
        max_retries: int = 6,
        timeout: float = 300.0,
        pricing_per_1m: dict[str, float] | None = None,
        client: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.params = dict(params or {})
        self.max_retries = int(max_retries)
        self.concurrency = max(1, int(concurrency))
        self._sem = threading.BoundedSemaphore(self.concurrency)
        self._sleep = sleep_fn
        self.usage = BackendUsage(pricing_per_1m=pricing_per_1m)

        resolved_base_url = base_url
        if not resolved_base_url and base_url_env:
            resolved_base_url = os.environ.get(base_url_env)
        if not resolved_base_url:
            resolved_base_url = os.environ.get("OPENAI_BASE_URL") or None
        self.base_url = resolved_base_url

        if client is None:
            api_key = os.environ.get(api_key_env) or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    f"API key environment variable {api_key_env!r} (or fallback 'OPENAI_API_KEY') "
                    f"is not set for model {model!r}."
                )
            import openai  # deferred so offline/dummy tests need no openai import

            client = openai.OpenAI(
                api_key=api_key,
                base_url=resolved_base_url,
                default_headers=dict(headers or {}),
                timeout=timeout,
                max_retries=0,
            )
        self.client = client

    @property
    def request_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {"model": self.model, **self.params}
        if self.base_url:
            out["base_url"] = self.base_url
        return out

    def generate_with_usage(self, message_lists: list[list[dict[str, Any]]]) -> list[tuple[str, CallUsage]]:
        if not message_lists:
            return []
        if len(message_lists) == 1:
            return [self._one(message_lists[0])]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(message_lists))) as ex:
            return list(ex.map(self._one, message_lists))

    def generate(self, message_lists: list[list[dict[str, Any]]]) -> list[str]:
        return [text for text, _ in self.generate_with_usage(message_lists)]

    def _one(self, messages: list[dict[str, Any]]) -> tuple[str, CallUsage]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                with self._sem:
                    resp = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        **self.params,
                    )
                latency = time.perf_counter() - t0
                content = resp.choices[0].message.content or ""
                u = getattr(resp, "usage", None)
                pt = int(getattr(u, "prompt_tokens", 0) or 0)
                ct = int(getattr(u, "completion_tokens", 0) or 0)
                tt = int(getattr(u, "total_tokens", pt + ct) or (pt + ct))
                cu = CallUsage(
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=tt,
                    latency_s=latency,
                    retries=attempt,
                )
                self.usage.add(cu)
                return content, cu
            except Exception as exc:  # noqa: BLE001
                if not _is_retryable(exc) or attempt == self.max_retries:
                    raise
                last_exc = exc
                retry_after = _retry_after_seconds(exc)
                delay = retry_after if retry_after is not None else min((2.0**attempt) + random.uniform(0.0, 1.0), 60.0)
                self._sleep(delay)
        raise last_exc  # pragma: no cover


def _smart_dummy_responder(messages: list[dict[str, Any]]) -> str:
    """Context-aware deterministic responder that outputs valid parses for all 6 methods."""
    user_text = "\n".join(str(m.get("content") or "") for m in messages)
    low = user_text.lower()

    # Extract a valid agent name and step index visible in the prompt when possible.
    step_matches = re.findall(r"(?:Step|Turn)\s+(\d+)\s*(?:-|\[|:)", user_text)
    step_idx = int(step_matches[-1]) if step_matches else 0
    if len(step_matches) >= 2:
        step_idx = int(step_matches[min(1, len(step_matches) - 1)])

    agent_match = re.search(r"(?:Step\s+\d+\s*-\s*|Turn\s+\d+:\s*\n\s*Agent:\s*)([A-Za-z0-9_]+)", user_text)
    if not agent_match:
        agent_match = re.search(r"'role':\s*'([^']+)'", user_text)
    agent_name = agent_match.group(1).split("(")[0].strip() if agent_match else "Orchestrator"

    # CHIEF Stage 1 (subtasks)
    if "decompose the reasoning into semantic subtasks" in low:
        return (
            "The Subtask Name: SubtaskOne\n"
            f"Step Range: 0-{max(0, step_idx)}\n"
            "The Oracle: Solve task accurately.\n"
            "Evidence: Agent performed initial actions.\n"
            "Loop Info:\n"
            "{\n"
            "  is_loop_related: false,\n"
            "  loop_role: none,\n"
            "  loop_group_id: null,\n"
            "  reversibility: partial,\n"
            "  loop_risk_score: 0.2\n"
            "}"
        )

    # CHIEF Stage 2 (subtask edges)
    if "construct causal edges only for consecutive subtask pairs" in low:
        return (
            "From: S1\n"
            "To: S2\n"
            "Type: data_dependency\n"
            "Strength: 0.85\n"
            "Explanation: Downstream relies on upstream output.\n"
            "Data_Transfer:\n"
            "{\n"
            "  upstream_output:\n"
            '  - data_item: "query_result"\n'
            '    data_type: "text"\n'
            f"    producer_steps: [{step_idx}]\n"
            f'    producer_agents: ["{agent_name}"]\n'
            "  downstream_usage:\n"
            '  - data_item: "query_result"\n'
            f"    consumer_steps: [{step_idx}]\n"
            f'    consumer_agents: ["{agent_name}"]\n'
            '    usage_type: "reference"\n'
            '    correctness: "misused"\n'
            "  consistency_score: 0.40\n"
            "}\n"
            "Failure Modes:\n"
            "- type: data_issue\n"
            "  description: Incorrect reasoning in step.\n"
            "  severity: 0.80\n"
            "  if_from_wrong: Corrupts final answer.\n"
            "  likely_effect_on_to: Propagates error."
        )

    # CHIEF Stage 3 (agents per subtask)
    if "summarize each agent's behavior into action / observation / thought / result" in low:
        return (
            "The Subtask Name: SubtaskOne\n"
            "Agents:\n"
            f"- Agent: {agent_name}\n"
            "  -- Action: Executed step\n"
            "  -- Observation: Observed output\n"
            "  -- Thought: Planned next move\n"
            "  -- Result: Produced erroneous intermediate result\n"
            "Data_Flow: []"
        )

    # CHIEF Stage 4 (agent edges)
    if "construct causal edges between agents inside this subtask only" in low:
        return (
            "The Subtask Name: SubtaskOne\n"
            "Agents_edges:\n"
            f"- From_agent: {agent_name}\n"
            f"  To_agent: {agent_name}\n"
            "  agent_dependency_type: decision_dependency\n"
            "  agent_strength: 0.80\n"
            f"  agent_explanation: Step {step_idx} affected downstream execution.\n"
            "  agent_failure_modes:\n"
            "    - type: irrecoverability_issue\n"
            "      description: Unrecovered mistake.\n"
            "      severity: 0.85\n"
            "      if_from_agent_wrong: Fails task.\n"
            "      likely_effect_on_to_agent: Wrong answer."
        )

    # CHIEF Stage 5 (candidate error set)
    if "candidate error subtasks:" in low and "candidate error steps:" in low:
        cand2 = max(0, step_idx - 1)
        return (
            "Candidate Error Subtasks: [S1]\n"
            f"Candidate Error Agents: [{agent_name}]\n"
            "Candidate Error Steps:\n"
            f"- step_id: {step_idx}\n"
            f"  agent_in_step: [{agent_name}]\n"
            "  loop_issue:\n"
            "    is_in_loop: false\n"
            "    loop_role: none\n"
            "    loop_group_id: null\n"
            "  data_issue:\n"
            "    has_issue: true\n"
            '    data_item: "answer"\n'
            f"    source_step: {cand2}\n"
            "    consistency_score: 0.30\n"
            "    explanation: Misinterpreted evidence.\n"
            "  irrecoverability_issue:\n"
            "    is_irrecoverable: true\n"
            "    reason: Derailed final output.\n"
            "  impact:\n"
            f"    affected_steps: [{step_idx}]\n"
            "    impact_score: 0.90\n"
            "  information:\n"
            "    input: previous context\n"
            "    output: flawed decision\n"
            "  confidence: 0.88\n"
            f"- step_id: {cand2}\n"
            f"  agent_in_step: [{agent_name}]\n"
            "  loop_issue:\n"
            "    is_in_loop: false\n"
            "    loop_role: none\n"
            "    loop_group_id: null\n"
            "  data_issue:\n"
            "    has_issue: false\n"
            '    data_item: "none"\n'
            "    source_step: null\n"
            "    consistency_score: 0.90\n"
            "    explanation: Minor issue.\n"
            "  irrecoverability_issue:\n"
            "    is_irrecoverable: false\n"
            "    reason: Recoverable.\n"
            "  impact:\n"
            f"    affected_steps: [{step_idx}]\n"
            "    impact_score: 0.40\n"
            "  information:\n"
            "    input: init\n"
            "    output: plan\n"
            "  confidence: 0.45"
        )

    # SDBL Stage 1 (EASD scope delineation)
    if "scope delineation" in low and '"candidate_steps"' in low:
        cands = sorted(set([step_idx, 0]))
        items = ", ".join(
            f'{{"step_number": {s}, "agent_name": "{agent_name}", "paradigm": "execution_error", '
            f'"suspicion_score": {0.9 if s == step_idx else 0.5}, "reason": "Suspected error at step {s}."}}'
            for s in cands
        )
        return f'```json\n{{"candidate_steps": [{items}]}}\n```'

    # SDBL Stage 1 (SSD stepwise scope screening)
    if '"in_scope"' in low and '"suspicion_score"' in low:
        return (
            '```json\n'
            '{"in_scope": true, "paradigm": "execution_error", "suspicion_score": 0.85, '
            '"reason": "Step shows a potential failure signal."}\n'
            '```'
        )

    # SDBL Stage 2 (within-scope localization)
    if "within the delineated failure scope" in low and '"step_number"' in low:
        return (
            "```json\n"
            "{\n"
            f'  "agent_name": "{agent_name}",\n'
            f'  "step_number": {step_idx},\n'
            '  "reason": "Decisive root-cause mistake inside delineated scope."\n'
            "}\n"
            "```"
        )

    # RAFFLES Judge
    if '"mistake_not_corrected"' in low:
        return (
            "```json\n"
            "{\n"
            f'  "agent_name": "{agent_name}",\n'
            f'  "step_number": {step_idx},\n'
            '  "mistake_reason": "Agent made a decisive error at this step.",\n'
            '  "first_mistake": "This is the first error directly linked to failure.",\n'
            '  "mistake_not_corrected": "No subsequent agent corrected this mistake."\n'
            "}\n"
            "```"
        )

    # RAFFLES Evaluator
    if "rigorous and meticulous logic verifier" in low:
        return '```json\n{"reason": "Argument is logically consistent with the trace.", "confidence": 92}\n```'

    # ErrorProbe Analyzer
    if '"error_start_turn"' in low and '"error_family"' in low:
        return (
            "```json\n"
            "{\n"
            '  "error_start_turn": 0,\n'
            '  "error_end_turn": 0,\n'
            '  "error_family": "fail_task_spec",\n'
            f'  "error_agent": "{agent_name}",\n'
            '  "error_reason": "Dummy analyzer detected error.",\n'
            '  "confidence": 0.85\n'
            "}\n"
            "```"
        )

    # ErrorProbe Verifier
    if '"verification_confidence"' in low and '"impact_if_fixed"' in low:
        return (
            "```json\n"
            "{\n"
            '  "verified": true,\n'
            '  "verification_confidence": 0.8,\n'
            '  "impact_if_fixed": 0.9,\n'
            '  "evidence_count": 2,\n'
            '  "suggested_fix": {"type": "hint", "fix_text": "Verify intermediate outputs."},\n'
            '  "verification_notes": "Confirmed by dummy verifier."\n'
            "}\n"
            "```"
        )

    # ErrorProbe Backward Tracing
    if '"is_relevant"' in low:
        return '{"is_relevant": true, "score": 0.8, "reason": "Relevant turn."}'
    if '"is_potential_cause"' in low:
        return (
            '{"is_potential_cause": true, "error_type": "logic_error", "confidence": 0.82, '
            '"reasoning": "Dummy root cause.", "observations": ["Observed failure"]}'
        )
    if '"mistake_agent"' in low and '"mistake_step"' in low:
        return (
            f'{{"mistake_agent": "{agent_name}", "mistake_step": {step_idx}, '
            '"mistake_type": "logic_error", "mistake_reason": "Synthesized dummy root cause.", "confidence": 0.85}'
        )

    # Who&When Binary Search
    if "'upper half' or 'lower half'" in low:
        return "upper half"

    # Who&When Step-by-Step
    if "respond only in the format: 1. yes/no." in low:
        return "1. Yes.\n2. Reason: Dummy step-by-step detected an error."

    # Default: Who&When All-at-Once & CHIEF Stage 6
    return (
        f"Agent Name: {agent_name}\n"
        f"Step Number: {step_idx}\n"
        "Reason for Mistake: Dummy deterministic attribution."
    )


class DummyBackend:
    """Deterministic offline backend for tests and keyless smoke verification."""

    prefers_streaming = True

    def __init__(
        self,
        responder: Callable[[list[dict[str, Any]]], str] | None = None,
        script: list[str] | None = None,
        pricing_per_1m: dict[str, float] | None = None,
    ) -> None:
        if responder is not None and script is not None:
            raise ValueError("Pass either responder or script, not both.")
        self._responder = responder or _smart_dummy_responder
        self._script = list(script) if script is not None else None
        self._lock = threading.Lock()
        self.request_params: dict[str, Any] = {"backend": "dummy"}
        self.calls: list[list[dict[str, Any]]] = []
        self.usage = BackendUsage(pricing_per_1m=pricing_per_1m)

    def generate_with_usage(self, message_lists: list[list[dict[str, Any]]]) -> list[tuple[str, CallUsage]]:
        out: list[tuple[str, CallUsage]] = []
        for messages in message_lists:
            t0 = time.perf_counter()
            with self._lock:
                self.calls.append(messages)
                if self._script is not None:
                    if not self._script:
                        raise RuntimeError("DummyBackend script exhausted")
                    text = self._script.pop(0)
                else:
                    text = self._responder(messages)
            pt = sum(max(1, len(str(m.get("content") or "")) // 4) for m in messages)
            ct = max(1, len(text) // 4)
            cu = CallUsage(
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=pt + ct,
                latency_s=time.perf_counter() - t0,
                retries=0,
            )
            self.usage.add(cu)
            out.append((text, cu))
        return out

    def generate(self, message_lists: list[list[dict[str, Any]]]) -> list[str]:
        return [text for text, _ in self.generate_with_usage(message_lists)]


def build_backend(
    backend_type: str,
    *,
    model: str = "dummy",
    base_url: str | None = None,
    base_url_env: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    concurrency: int = 8,
    max_retries: int = 6,
    timeout: float = 300.0,
    pricing_per_1m: dict[str, float] | None = None,
) -> OpenAIBackend | DummyBackend:
    """Factory creating either OpenAIBackend or DummyBackend."""
    if backend_type == "dummy":
        return DummyBackend(pricing_per_1m=pricing_per_1m)
    if backend_type == "openai":
        return OpenAIBackend(
            model=model,
            base_url=base_url,
            base_url_env=base_url_env,
            api_key_env=api_key_env,
            headers=headers,
            params=params,
            concurrency=concurrency,
            max_retries=max_retries,
            timeout=timeout,
            pricing_per_1m=pricing_per_1m,
        )
    raise ValueError(f"Unsupported backend {backend_type!r} (expected 'openai' or 'dummy')")
