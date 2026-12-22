"""Unit tests for C008 v2 clean curation hygiene, anti-equiv guards, and exact-source/length matching."""

from __future__ import annotations

from src.experiments.c008_longcot_deltabench_pilot.data_curation_openr1_math_v2.curate import (
    ContaminationIndex,
    extract_clean_think_steps,
    has_missing_image_ref,
    has_repetition_collapse,
    is_ambiguous_equiv,
    is_clean_single_math_ans,
    is_extra_mcq_prompt,
    is_multipart_prompt,
    match_disjoint_pairs_exact,
    safe_for_sympy,
)


def test_degree_radian_percent_and_dummy_var_equiv() -> None:
    assert is_ambiguous_equiv("135^\\circ", "\\dfrac{3\\pi}{4}")
    assert is_ambiguous_equiv("\\frac{\\pi}{2}", "90^\\circ")
    assert is_ambiguous_equiv("120^\\circ", "\\frac{2\\pi}{3}")
    assert is_ambiguous_equiv("83", "83.3\\%")
    assert is_ambiguous_equiv("x = \\ln{2}", "\\ln 2")
    assert is_ambiguous_equiv("y = 2.4x + 6.8", "y = 14 + 2.4(x - 3)")
    assert is_ambiguous_equiv("a_n = \\frac{2^n - 1}{2^{n-1}}", "2 - \\left(\\frac{1}{2}\\right)^{n-1}")
    assert is_ambiguous_equiv("(x, x, 2x+1)", "(k, k, 2k+1)")
    assert is_ambiguous_equiv("45, 3", "(45, 3)")
    assert not is_ambiguous_equiv("42", "21")
    assert not is_ambiguous_equiv("\\frac{8}{11}", "\\frac{4}{15}")
    assert not is_ambiguous_equiv("-56", "-98")


def test_clean_single_math_ans_and_power_tower_guard() -> None:
    assert safe_for_sympy("2^{10}")
    assert not safe_for_sympy("9^{9^{9^9}}")
    assert not safe_for_sympy("2^{2005}")
    assert is_clean_single_math_ans("\\frac{27\\pi}{40}", numeric_only=True)
    assert is_clean_single_math_ans("[-2, 5]", numeric_only=False)
    assert not is_clean_single_math_ans("[-2, 5]", numeric_only=True)
    assert not is_clean_single_math_ans("D")
    assert not is_clean_single_math_ans("Yes")
    assert not is_clean_single_math_ans("1.5\\,^2")
    assert not is_clean_single_math_ans("8.9772\\mathrm{}^{2}")
    assert not is_clean_single_math_ans("36, 21")
    assert not is_clean_single_math_ans("\\frac{3}{4} \\text{ m/s}")


def test_prompt_filters_and_think_extraction() -> None:
    assert is_multipart_prompt("Given f(x).\n(1) Find a.\n(2) Find b.")
    assert is_multipart_prompt("Solve a) first and b) second.")
    assert is_multipart_prompt("(Ⅰ) Prove...\n(Ⅱ) Find...")
    assert not is_multipart_prompt("Compute the exact value of (1+2)^3.")
    assert is_extra_mcq_prompt("What is 2+2?\nA 1\nB 2\nC 3\nD 4")
    assert has_missing_image_ref("As shown in the figure, AB = 5.")

    good = (
        "<think>\nStep one with enough characters to clear minimum length threshold carefully.\n\n"
        "Step two checks arithmetic carefully and writes out the full derivation step.\n\n"
        "Wait, let me verify this step again to be completely sure of the computation.\n\n"
        "**Final Answer**\n\\boxed{42}\n</think>\n\nThe final answer is \\boxed{42}."
    )
    res = extract_clean_think_steps(good, min_steps=4, numeric_only=True)
    assert res is not None
    steps, ans = res
    assert len(steps) == 4 and ans == "42"
    assert all("<think>" not in s and "</think>" not in s for s in steps)

    # Disagreement between inner and post boxed must be rejected
    bad_mismatch = good.replace("The final answer is \\boxed{42}.", "The final answer is \\boxed{43}.")
    assert extract_clean_think_steps(bad_mismatch, min_steps=4, numeric_only=True) is None

    # Multiple post boxed must be rejected
    bad_multibox = good + " Also \\boxed{10}."
    assert extract_clean_think_steps(bad_multibox, min_steps=4, numeric_only=True) is None


def test_repetition_collapse_and_exact_matching() -> None:
    rep_steps = ["Repeat this exact same paragraph line."] * 4
    assert has_repetition_collapse("\n\n".join(rep_steps), rep_steps)

    fails = [
        {"corpus": "synthetic1", "source": "olympiads", "num_tokens": 2000, "num_steps": 40, "id": "f1"},
        {"corpus": "synthetic1", "source": "olympiads", "num_tokens": 5000, "num_steps": 90, "id": "f2"},
        {"corpus": "synthetic1", "source": "orca_math", "num_tokens": 2000, "num_steps": 40, "id": "f3"},
    ]
    passes = [
        {"corpus": "synthetic1", "source": "olympiads", "num_tokens": 2050, "num_steps": 42, "id": "p1"},
        {"corpus": "synthetic1", "source": "olympiads", "num_tokens": 5100, "num_steps": 88, "id": "p2"},
        {"corpus": "synthetic1", "source": "olympiads", "num_tokens": 2010, "num_steps": 40, "id": "p3"},
    ]
    pairs = match_disjoint_pairs_exact(fails, passes, max_tok_diff=250, max_step_diff=12, seed=42)
    # f3 (orca_math) must NOT match an olympiads pass!
    assert len(pairs) == 2
    for p, f in pairs:
        assert p["corpus"] == f["corpus"] and p["source"] == f["source"]
        assert abs(p["num_tokens"] - f["num_tokens"]) <= 250
        assert abs(p["num_steps"] - f["num_steps"]) <= 12


def test_contamination_index_exact_and_ngram() -> None:
    idx = ContaminationIndex(["Find the exact number of positive integers k less than 2025 such that k divides 10000."])
    assert idx.check("Find the exact number of positive integers k less than 2025 such that k divides 10000.") == "exact"
    assert idx.check("Problem 5: Find the exact number of positive integers k less than 2025 such that k divides 10000 now.") == "ngram"
    assert idx.check("Compute the integral of sin(x) from 0 to pi.") is None
