"""Tests for C007 symmetric_bottomk_mil arm registry."""

from __future__ import annotations

from src.experiments.c007_softmin_temp_and_asym_mil.symmetric_bottomk_mil.arms import ARMS, ARMS_BY_NAME


def test_arm_registry_complete() -> None:
    assert len(ARMS) == 6
    assert len(ARMS_BY_NAME) == 6
    assert all(a.curation == "mixed" for a in ARMS)
    assert {(a.objective, a.topk) for a in ARMS} == {
        ("sym_botk_mean", 2),
        ("sym_botk_mean", 3),
        ("sym_botk_mean", 5),
        ("sym_botk_softmin", 2),
        ("sym_botk_softmin", 3),
        ("sym_botk_softmin", 5),
    }
