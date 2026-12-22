"""Property-based unit tests for C008 data_curation_openr1_math."""

from __future__ import annotations

from src.experiments.c008_longcot_deltabench_pilot.data_curation_openr1_math.curate import (
    ContaminationIndex,
    classify_openr1_generation,
    curate_openr1_pairs,
)


class _DummyTokenizer:
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = True):
        # Word-level tokenization with exact character offsets for fast CPU testing.
        ids, offsets = [], []
        i = 0
        n = len(text)
        while i < n:
            while i < n and text[i].isspace():
                i += 1
            if i >= n:
                break
            j = i
            while j < n and not text[j].isspace():
                j += 1
            ids.append((hash(text[i:j]) % 10000) + 10)
            offsets.append((i, j))
            i = j
        return {"input_ids": ids, "offset_mapping": offsets}


def test_contamination_index_exact_and_ngram() -> None:
    q = "Find all positive integers n such that the greatest common divisor of n squared plus one and n plus five is prime."
    idx = ContaminationIndex([q], ngram_n=8)
    assert idx.check(q.upper() + "  ") == "exact"
    assert idx.check("Problem 3. " + q + " Show your work.") == "ngram"
    assert idx.check("Compute the derivative of sin(x) at x = 0.") is None


def test_classify_openr1_generation_rejects_false_negatives_and_truncations() -> None:
    assert classify_openr1_generation(mv_flag=True, llama_flag=None, finish_reason="stop", is_complete=True) == 1
    assert classify_openr1_generation(mv_flag=False, llama_flag=False, finish_reason="stop", is_complete=True) == 0
    assert classify_openr1_generation(mv_flag=False, llama_flag=None, finish_reason="stop", is_complete=True) == 0
    # False negative where llama says True must be dropped!
    assert classify_openr1_generation(mv_flag=False, llama_flag=True, finish_reason="stop", is_complete=True) is None
    # Truncated generation must be dropped!
    assert classify_openr1_generation(mv_flag=False, llama_flag=False, finish_reason="length", is_complete=False) is None
    assert classify_openr1_generation(mv_flag=True, llama_flag=None, finish_reason="length", is_complete=True) is None


def test_curate_openr1_pairs_filters_contam_and_preserves_mixed_balance() -> None:
    bench_q = "Find the number of happy pairs of positive integers less than one hundred with square gcd."
    contam = ContaminationIndex([bench_q], ngram_n=8)
    rows = [
        # Contaminated row -> must be skipped
        {
            "uuid": "u_bad",
            "source": "olympiads",
            "problem": bench_q,
            "generations": ["Step 1.\n\nStep 2.", "Step 1.\n\nWrong 2."],
            "correctness_math_verify": [True, False],
            "correctness_llama": [None, False],
            "finish_reasons": ["stop", "stop"],
            "is_reasoning_complete": [True, True],
        },
        # Row whose only False has llama=True -> no valid fail -> skipped
        {
            "uuid": "u_fn",
            "source": "olympiads",
            "problem": "Compute 2 + 2.",
            "generations": ["Step 1.\n\nAnswer 4.", "Step 1.\n\nAlso 4."],
            "correctness_math_verify": [True, False],
            "correctness_llama": [None, True],
            "finish_reasons": ["stop", "stop"],
            "is_reasoning_complete": [True, True],
        },
        # Clean mixed row -> kept
        {
            "uuid": "u_good",
            "source": "olympiads",
            "problem": "Compute 3 * 7.",
            "generations": ["Step 1.\n\n3 * 7 = 21.", "Step 1.\n\n3 * 7 = 22."],
            "correctness_math_verify": [True, False],
            "correctness_llama": [None, False],
            "finish_reasons": ["stop", "stop"],
            "is_reasoning_complete": [True, True],
        },
    ]
    pairs, stats = curate_openr1_pairs(
        rows,
        contam_index=contam,
        tokenizer=_DummyTokenizer(),
        max_tokens=512,
        target_pairs=10,
        seed=42,
    )
    assert len(pairs) == 1
    assert pairs[0]["task_id"] == "u_good"
    assert pairs[0]["pass_trace"]["outcome_y"] == 1
    assert pairs[0]["fail_trace"]["outcome_y"] == 0
    assert stats["counts"]["skip_contam_exact"] == 1
    assert stats["counts"]["gen_reject_llama_disagree"] == 1
