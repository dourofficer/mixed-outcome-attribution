"""Unit tests for Exp 10 (mil_4knob_push): input alignment, step logit regularizers, prob_drop_med0, and cur6 config."""

from __future__ import annotations

import numpy as np
import torch

from src.experiments.c009_agentic_mil_v2.mil_4knob_push.eval_input_align import (
    is_filler_step,
    normalize_ws_content,
    strict_canonical_role,
    transform_rows,
)
from src.utils.agentic_mil_engine import (
    _step_reg_loss,
    compute_agentic_readouts_v2,
)


def test_input_align_preserves_original_indices_and_roles() -> None:
    row = {
        "id": "ww_hc_demo",
        "prompt": "Find 2023 stats.",
        "steps": [
            {"index": 0, "agent": "human", "canonical_agent": "user", "content": "Find 2023 stats."},
            {"index": 1, "agent": "Orchestrator (thought)", "canonical_agent": "Orchestrator (thought)", "content": "Plan"},
            {"index": 2, "agent": "Orchestrator (-> WebSurfer)", "canonical_agent": "Orchestrator (-> WebSurfer)", "content": "Search"},
            {"index": 3, "agent": "Orchestrator (thought)", "canonical_agent": "Orchestrator (thought)", "content": "Next speaker WebSurfer"},
            {
                "index": 4,
                "agent": "WebSurfer",
                "canonical_agent": "WebSurfer",
                "content": "I typed 'foo' into '0 characters out of 2000'.  Here is a screenshot of [Bar](https://bar.com)",
            },
            {"index": 5, "agent": "Assistant", "canonical_agent": "Assistant", "content": "Code"},
            {"index": 6, "agent": "Orchestrator (termination condition)", "canonical_agent": "Orchestrator (termination condition)", "content": "Max rounds"},
        ],
        "scoreable_mask": [False, True, True, True, True, True, True],
        "target_steps": [4],
    }
    assert is_filler_step(row["steps"][3])
    assert is_filler_step(row["steps"][6])
    assert not is_filler_step(row["steps"][4])
    assert strict_canonical_role("Assistant") == "Coder"
    assert strict_canonical_role("Orchestrator (-> WebSurfer)") == "Orchestrator"

    out_rows, omaps = transform_rows([row], split="who_and_when_hc", level="L3_norm_format")
    assert omaps[0] == [0, 1, 2, 4, 5]
    assert out_rows[0]["target_steps"] == [3]  # orig 4 -> new 3
    assert out_rows[0]["steps"][3]["agent"] == "WebSurfer"
    assert "The web browser is open to the page" in out_rows[0]["steps"][3]["content"]
    assert "into the browser search bar." in out_rows[0]["steps"][3]["content"]
    assert out_rows[0]["steps"][4]["agent"] == "Coder"

    te_txt = normalize_ws_content("WebSurfer", "ToolCalls: [search]\nToolLogs: result")
    assert te_txt.startswith("Action:") and "The web browser is open to the page:" in te_txt


def test_step_reg_loss_and_prob_drop_med0() -> None:
    z = torch.tensor([0.0, 2.0, 4.0, 2.0], requires_grad=True)
    m = torch.tensor([False, True, True, True])
    # Passing trace: both L2 and within-pass variance are non-zero & differentiable
    loss_pos = _step_reg_loss(z, m, is_pass=True, logit_l2_weight=1e-2, pass_var_weight=0.1)
    # Mean(z^2) over [2,4,2] = (4+16+4)/3 = 8.0; var([2,4,2], unbiased=False) = 8/9
    expected = 1e-2 * 8.0 + 0.1 * (8.0 / 9.0)
    assert abs(float(loss_pos.item()) - expected) < 1e-5
    loss_pos.backward()
    assert z.grad is not None and float(z.grad[0].item()) == 0.0

    # Failing trace: pass_var_weight MUST NOT penalize variance on y=0!
    z2 = torch.tensor([0.0, 2.0, -3.0, -2.0], requires_grad=True)
    loss_neg = _step_reg_loss(z2, m, is_pass=False, logit_l2_weight=1e-2, pass_var_weight=0.5)
    expected_neg = 1e-2 * ((4.0 + 9.0 + 4.0) / 3.0)
    assert abs(float(loss_neg.item()) - expected_neg) < 1e-5

    # prob_drop_med0 removes Step-0 (1.0 - p[0]) false alarm when z[0] is modest
    ro = compute_agentic_readouts_v2([0.0, 0.5, 2.0, 2.0, 0.4], [False, True, True, True, True])
    assert "prob_drop_med0" in ro
    # Original prob_drop fires at step 1 (1.0 - sigmoid(0.5) = 0.378 > sigmoid(2.0)-sigmoid(0.4) = 0.282)
    assert int(np.argmax(ro["prob_drop"][1:])) == 0
    # prob_drop_med0 fires at the real drop step 4 (index 3 in [1:])!
    assert int(np.argmax(ro["prob_drop_med0"][1:])) == 3
