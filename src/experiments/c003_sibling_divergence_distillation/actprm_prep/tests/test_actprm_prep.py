"""Unit tests for ActPRM automatic boxed-answer extraction and LaTeX matching."""

from __future__ import annotations

from src.experiments.c003_sibling_divergence_distillation.actprm_prep.splits import (
    answers_match,
    extract_boxed,
)


def test_extract_boxed_nested_braces():
    txt = r"First try \boxed{1}. Final answer is \boxed{\frac{-8 + \sqrt{73}}{3}}."
    assert extract_boxed(txt) == r"\frac{-8 + \sqrt{73}}{3}"


def test_answers_match_actprm_normalizations():
    assert answers_match(r"(-\infty, -4] \cup [1, \infty)", r"(-\infty, -4] \cup [1, +\infty)")
    assert answers_match("B", r"\text{B}")
    assert answers_match("360", r"360 \text{ degrees}")
    assert answers_match(r"x^2 - \frac{y^2}{2} = 1", r"x^{2}-\frac{y^{2}}{2}=1")
    assert answers_match(r"\frac{2}{4}", "0.5")
    assert not answers_match("4.57", "5.00")
    assert not answers_match(None, "2")
