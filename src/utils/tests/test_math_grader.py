"""Unit tests for the upgraded automatic math grader and ActPRM task filters."""

from src.utils.math_grader import (
    answers_match_v2,
    extract_boxed,
    is_mcq_or_boolean_task,
    is_parseable_gold_expr,
    is_ungradeable_gold,
)


def test_symbolic_and_latex_equivalence() -> None:
    assert answers_match_v2(r"\frac{2\sqrt{3}}{3}", r"\frac{2}{\sqrt{3}}")
    assert answers_match_v2(r"\sqrt{\frac{3}{4}}", r"\frac{\sqrt{3}}{2}")
    assert answers_match_v2("3(n-1)(n-2)", "3n^2 - 9n + 6")
    assert answers_match_v2("(5x - 4y)(x + 2y)", "(x+2y)(5x-4y)")
    assert answers_match_v2("50", "x=50")
    assert answers_match_v2("1", "a=1")
    assert answers_match_v2(r"\frac{2^n - 1}{2^{n-1}}", r"a_n= \frac{2^n-1}{2^{n-1}}")
    assert answers_match_v2("133", r"\$133")
    assert answers_match_v2("-50", r"-50 \text{ meters}")
    assert answers_match_v2(r"25\%", r"\frac{1}{4}")
    assert answers_match_v2(r"45^\circ", "45")
    assert answers_match_v2(r"3\frac{1}{4}", r"\frac{13}{4}")
    assert answers_match_v2(r"(-\infty, -1) \cup (11, \infty)", r"(-\infty, -1) \text{ and } (11, +\infty)")
    assert answers_match_v2("(3, -1), (1, 5), (5, 1), (-1, 3)", "(3, -1), (5, 1), (1, 5), (-1, 3)")
    assert answers_match_v2(r"\{2, 1\}", r"\{1, 2\}")
    # Genuine mismatches stay False
    assert not answers_match_v2("4.57", "5.00")
    assert not answers_match_v2("5", r"\frac{20}{9}")
    assert not answers_match_v2("127", "7, 127")
    assert not answers_match_v2(r"\frac{-8 + \sqrt{73}}{3}", r"\frac{-8 - \sqrt{73}}{3}")


def test_mcq_boolean_and_ungradeable_filters() -> None:
    assert is_mcq_or_boolean_task("Pick one:\nA. 1\nB. 2\nC. 3\nD. 4", "B") is not None
    assert is_mcq_or_boolean_task("Find x.", r"\text{B: }(1,2)") is not None
    assert is_mcq_or_boolean_task("Is it true?", r"\text{Yes}") is not None
    assert is_mcq_or_boolean_task("Is it true?", "False") is not None
    assert is_mcq_or_boolean_task("Find the value of x.", "42") is None
    assert is_mcq_or_boolean_task("Find a in terms of x.", "x+1") is None

    assert is_ungradeable_gold(r"\text{There are 3 purchasing schemes, with 45 basketballs and 55 soccer balls.}") is not None
    assert is_ungradeable_gold(r"\begin{array}{l} 1 \\ 2 \end{array}") is not None
    assert is_ungradeable_gold(r"\frac{\sqrt{3}}{2}") is None

    assert is_parseable_gold_expr(r"\frac{\sqrt{3}}{2}")
    assert is_parseable_gold_expr(r"(-\infty, -4] \cup [1, +\infty)")
    assert is_parseable_gold_expr("(3, -1), (5, 1)")
    assert not is_parseable_gold_expr("All elderly people")


def test_extract_boxed() -> None:
    assert extract_boxed(r"Thus the answer is \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert extract_boxed("No boxed answer here.") is None
