"""Unit tests for distill_student soft cross-entropy, teacher confidence, and masking."""

from __future__ import annotations

import numpy as np
import torch

from src.experiments.c003_sibling_divergence_distillation.distill_student.run import (
    _teacher_probs,
    masked_soft_ce,
)


def test_teacher_probs_confidence_monotonic_in_peakedness():
    peaked = np.array([0.0, -5.0, -5.0, -5.0])
    flat = np.array([-1.0, -1.0, -1.0, -1.0])
    q_p, c_p = _teacher_probs(peaked, temp=1.0, hard=False)
    q_f, c_f = _teacher_probs(flat, temp=1.0, hard=False)
    np.testing.assert_allclose(q_p.sum(), 1.0, atol=1e-9)
    np.testing.assert_allclose(q_f.sum(), 1.0, atol=1e-9)
    assert c_p > 0.8 and c_f <= 0.06


def test_masked_soft_ce_ignores_padded_positions():
    logits1 = torch.tensor([[1.0, 2.0, -1.0, 999.0]])
    logits2 = torch.tensor([[1.0, 2.0, -1.0, -999.0]])
    q = torch.tensor([[0.2, 0.7, 0.1, 0.0]])
    mask = torch.tensor([[True, True, True, False]])
    ce1 = masked_soft_ce(logits1, q, mask)
    ce2 = masked_soft_ce(logits2, q, mask)
    torch.testing.assert_close(ce1, ce2, atol=1e-6, rtol=1e-6)
