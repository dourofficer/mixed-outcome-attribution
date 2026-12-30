"""Unit tests for OpenAI retry/backoff, token/cost logging, JSONL resume, and evaluator metrics."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from baselines.shared.backends import OpenAIBackend
from baselines.shared.evaluator import evaluate_predictions
from baselines.shared.runner import TraceCacheWriter, build_prediction_doc


class _FakeRateLimitError(Exception):
    status_code = 429


class _FakeBadRequestError(Exception):
    status_code = 400


class _MockCompletions:
    def __init__(self, fail_times: int, exc_cls: type[Exception]) -> None:
        self.fail_times = fail_times
        self.exc_cls = exc_cls
        self.attempts = 0

    def create(self, **kwargs):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise self.exc_cls("transient error")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Agent Name: WebSurfer\nStep Number: 2"))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )


def test_openai_backend_retries_429_and_tracks_tokens_and_cost() -> None:
    comp = _MockCompletions(fail_times=2, exc_cls=_FakeRateLimitError)
    client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    sleeps: list[float] = []
    backend = OpenAIBackend(
        model="gpt-5.6-luna",
        params={"max_completion_tokens": 1024},
        max_retries=4,
        pricing_per_1m={"input": 2.0, "output": 8.0},
        client=client,
        sleep_fn=sleeps.append,
    )
    res = backend.generate_with_usage([[{"role": "user", "content": "hi"}]])
    assert len(res) == 1
    text, usage = res[0]
    assert "WebSurfer" in text
    assert comp.attempts == 3
    assert len(sleeps) == 2
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 50
    assert usage.retries == 2
    snap = backend.usage.snapshot()
    assert snap["calls"] == 1
    assert snap["total_tokens"] == 150
    # 100 * $2/1M + 50 * $8/1M = $0.0006
    assert abs(snap["estimated_cost_usd"] - 0.0006) < 1e-9


def test_openai_backend_does_not_retry_400() -> None:
    comp = _MockCompletions(fail_times=5, exc_cls=_FakeBadRequestError)
    client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    backend = OpenAIBackend(model="gpt-5.6-luna", max_retries=3, client=client, sleep_fn=lambda _: None)
    with pytest.raises(_FakeBadRequestError):
        backend.generate([[{"role": "user", "content": "hi"}]])
    assert comp.attempts == 1


def test_jsonl_cache_resume_and_corrupt_tail_recovery(tmp_path: Path) -> None:
    cache = TraceCacheWriter(tmp_path / "run")
    rec = {
        "id": "t1",
        "split": "ww_hc",
        "orig_step_map": [0, 1, 3, 4],  # local 2 -> orig 3
        "raw_num_steps": 5,
        "gold_step": 3,
        "gold_step_raw_id": 3,
        "gold_agent": "WebSurfer",
    }
    doc = build_prediction_doc(
        rec,
        {"predicted_agent": "WebSurfer", "predicted_step": 2, "ranked_steps": [2, 1], "raw": "ok", "calls": []},
        {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "retries": 0, "latency_s": 0.1},
        method="sdbl",
        model_name="dummy",
        backend_type="dummy",
        include_gt=False,
        trace_format="unified",
    )
    assert doc["predicted_step"] == 3
    assert doc["ranked_steps"] == [3, 1]
    cache.append(doc)

    # Simulate a crash leaving a truncated trailing line in predictions.jsonl.
    with cache.jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write('{"id": "t2", "broken": ')

    reloaded = cache.load_existing()
    assert list(reloaded.keys()) == ["t1"]
    assert reloaded["t1"]["predicted_step"] == 3


def test_evaluator_metrics_all_five() -> None:
    preds = {
        "a": {
            "id": "a",
            "predicted_agent": "MagenticOneOrchestrator (thought)",
            "gold_agent": "Orchestrator",
            "predicted_step": 5,
            "ranked_steps": [5, 2, 1],
            "gold_step": 5,
            "raw": "ok",
            "usage": {"calls": 1, "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "estimated_cost_usd": 0.01},
        },
        "b": {
            "id": "b",
            "predicted_agent": "WebSurfer",
            "gold_agent": "Coder",
            "predicted_step": 4,
            "ranked_steps": [4, 6, 3, 9, 10],
            "gold_step": 3,  # off by 1 -> Within-1 hit, Step@3 hit!
            "raw": "ok",
            "usage": {"calls": 2, "prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240, "estimated_cost_usd": 0.02},
        },
        "c": {
            "id": "c",
            "predicted_agent": "Coder",
            "gold_agent": "Coder",
            "predicted_step": 0,
            "ranked_steps": [0, 1, 2, 3, 8],
            "gold_step": 8,  # Step@5 hit only!
            "raw": "ok",
            "usage": {"calls": 1, "prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60, "estimated_cost_usd": 0.005},
        },
    }
    m = evaluate_predictions(preds, expected_ids=["a", "b", "c", "missing"])
    assert m["n_expected"] == 4
    assert m["n_completed"] == 3
    assert m["complete"] is False
    assert m["agent_at_1"] == pytest.approx(2 / 4)
    assert m["step_at_1"] == pytest.approx(1 / 4)
    assert m["step_at_3"] == pytest.approx(2 / 4)
    assert m["step_at_5"] == pytest.approx(3 / 4)
    assert m["within_1"] == pytest.approx(2 / 4)
    assert m["calls"] == 4
    assert m["total_tokens"] == 420
    assert m["estimated_cost_usd"] == pytest.approx(0.035)
