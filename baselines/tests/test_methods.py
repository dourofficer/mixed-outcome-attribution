"""Unit tests for all 6 prompting baselines (prompts, GT toggle, parsers, RAG, SDBL EASD/SSD)."""
from __future__ import annotations

from baselines.chief.methods import chief_program
from baselines.chief.rag import build_retriever
from baselines.errorprobe.methods import errorprobe_program
from baselines.prompting.methods import all_at_once_program, step_by_step_program
from baselines.raffles.methods import raffles_program
from baselines.sdbl.methods import sdbl_program
from baselines.shared.backends import DummyBackend


def _sample_record() -> dict:
    return {
        "id": "trace_1",
        "split": "ww_hc",
        "question": "What is 2 + 2?",
        "ground_truth": "4",
        "gold_agent": "Coder",
        "gold_step": 1,
        "orig_step_map": [0, 1, 2],
        "history": [
            {"role": "Orchestrator", "content": "Ask Coder to compute 2 + 2."},
            {"role": "Coder", "content": "I computed 2 + 2 = 5."},
            {"role": "Orchestrator", "content": "Final answer: 5."},
        ],
    }


def _drive(gen, backend: DummyBackend) -> dict:
    try:
        prompts = next(gen)
        while True:
            outputs = backend.generate(prompts)
            prompts = gen.send(outputs)
    except StopIteration as si:
        return si.value


def test_all_six_methods_gt_toggle() -> None:
    rec = _sample_record()
    retriever = build_retriever("lexical")

    makers = [
        ("all_at_once", lambda gt: all_at_once_program(rec, include_gt=gt)),
        ("step_by_step", lambda gt: step_by_step_program(rec, step_mode="early_stop", include_gt=gt)),
        ("chief", lambda gt: chief_program(rec, retriever=retriever, include_gt=gt)),
        ("errorprobe", lambda gt: errorprobe_program(rec, include_gt=gt)),
        ("raffles", lambda gt: raffles_program(rec, max_iters=1, include_gt=gt)),
        ("sdbl", lambda gt: sdbl_program(rec, strategy="easd", scope_size=2, include_gt=gt)),
    ]

    for name, fn in makers:
        b_with = DummyBackend()
        pred_with = _drive(fn(True), b_with)
        assert pred_with["predicted_step"] is not None, f"{name} failed with_gt"
        all_text_with = "\n".join(m["content"] for call in b_with.calls for m in call)
        assert "4" in all_text_with and ("Answer for the problem is: 4" in all_text_with or "correct answer for the problem is: 4" in all_text_with), (
            f"{name} did not inject GT line when include_gt=True"
        )

        b_no = DummyBackend()
        pred_no = _drive(fn(False), b_no)
        assert pred_no["predicted_step"] is not None, f"{name} failed no_gt"
        all_text_no = "\n".join(m["content"] for call in b_no.calls for m in call)
        assert "Answer for the problem is:" not in all_text_no and "correct answer for the problem is:" not in all_text_no, (
            f"{name} leaked GT line when include_gt=False"
        )


def test_chief_lexical_rag_and_ranked_steps() -> None:
    retriever = build_retriever("lexical")
    assert retriever is not None
    txt = retriever.retrieve_text("Find the oldest Blu-Ray in a spreadsheet", top_k=2)
    assert txt is not None and "[RAG Example 1]" in txt

    rec = _sample_record()
    backend = DummyBackend()
    pred = _drive(chief_program(rec, retriever=retriever, include_gt=True), backend)
    assert len(backend.calls) == 6
    assert pred["rag_in_prompt"] is True
    assert pred["predicted_step"] is not None
    assert len(pred["ranked_steps"]) >= 1


def test_sdbl_easd_and_ssd_and_think_strip() -> None:
    rec = _sample_record()

    # Scripted EASD with <think> blocks
    easd_backend = DummyBackend(
        script=[
            '<think>Analyzing loop and execution errors...</think>\n```json\n{"candidate_steps": ['
            '{"step_number": 1, "agent_name": "Coder", "paradigm": "execution_error", "suspicion_score": 0.95, "reason": "Wrong sum"},'
            '{"step_number": 2, "agent_name": "Orchestrator", "paradigm": "execution_error", "suspicion_score": 0.4, "reason": "Repeated wrong sum"}'
            "]}\n```",
            '<think>Step 1 is clearly the earliest decisive error.</think>\n```json\n'
            '{"agent_name": "Coder", "step_number": 1, "reason": "2+2=5 is wrong."}\n```',
        ]
    )
    pred_easd = _drive(sdbl_program(rec, strategy="easd", scope_size=2, include_gt=False), easd_backend)
    assert pred_easd["predicted_agent"] == "Coder"
    assert pred_easd["predicted_step"] == 1
    assert pred_easd["ranked_steps"] == [1, 2]
    assert pred_easd["in_scope"] is True
    assert pred_easd["stage2_fallback"] is False

    # Scripted SSD (step 0 not in scope, step 1 in scope, step 2 in scope -> reaches scope_size=2 -> Stage 2)
    ssd_backend = DummyBackend(
        script=[
            '{"in_scope": false, "paradigm": "none", "suspicion_score": 0.1, "reason": "Normal delegation."}',
            '{"in_scope": true, "paradigm": "execution_error", "suspicion_score": 0.9, "reason": "Arithmetic error."}',
            '{"in_scope": true, "paradigm": "execution_error", "suspicion_score": 0.5, "reason": "Accepted wrong sum."}',
            '{"agent_name": "Coder", "step_number": 1, "reason": "Decisive mistake at step 1."}',
        ]
    )
    pred_ssd = _drive(sdbl_program(rec, strategy="ssd", scope_size=2, include_gt=False), ssd_backend)
    assert pred_ssd["predicted_step"] == 1
    assert pred_ssd["predicted_agent"] == "Coder"
    assert pred_ssd["scope_steps"] == [1, 2]
    assert len(ssd_backend.calls) == 4


def test_errorprobe_window_offset_remapping() -> None:
    # 20-step trace -> ErrorProbe analyzes last 15 turns (indices 5..19), so local turn 2 -> absolute step 7!
    rec = _sample_record()
    rec["history"] = [{"role": "WebSurfer", "content": f"Step {i}"} for i in range(20)]
    rec["orig_step_map"] = list(range(20))
    backend = DummyBackend(
        script=[
            '```json\n{"error_start_turn": 2, "error_end_turn": 4, "error_family": "step_repetition", "error_agent": "WebSurfer", "error_reason": "Loop", "confidence": 0.9}\n```',
            '```json\n{"verified": true, "verification_confidence": 0.8, "impact_if_fixed": 0.7, "evidence_count": 1, "suggested_fix": {"type": "hint", "fix_text": "stop"}, "verification_notes": "ok"}\n```',
        ]
    )
    pred = _drive(errorprobe_program(rec, include_gt=False), backend)
    assert pred["predicted_step"] == 7
    assert pred["ranked_steps"] == [7, 8, 9]
