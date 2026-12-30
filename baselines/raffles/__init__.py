"""RAFFLES (EACL 2026) iterative Judge-Evaluator failure attribution baseline."""

from .methods import MAX_ITERS, METHOD, METHODS, THRESHOLD, raffles_program
from .prompts import (
    CRITERIA,
    build_evaluator_prompt,
    build_judge_prompt,
    parse_evaluator,
    parse_judge,
    rule_check,
)

__all__ = [
    "CRITERIA",
    "MAX_ITERS",
    "METHOD",
    "METHODS",
    "THRESHOLD",
    "build_evaluator_prompt",
    "build_judge_prompt",
    "parse_evaluator",
    "parse_judge",
    "raffles_program",
    "rule_check",
]
