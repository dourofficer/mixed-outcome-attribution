"""Unit tests for C009 schema alignment, action/tool-output parsing, and aligned encoding."""

from __future__ import annotations

from src.utils.agentic_v2 import (
    canonicalize_agent,
    format_and_encode_agentic_v2,
    split_action_and_tool_output,
    strip_termination_boilerplate,
)


class _DummyTokenizer:
    eos_token_id = 999999

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [1 + (abs(hash(tok)) % 50000) for tok in text.split()]


def test_canonicalize_agent_harmonizes_orchestrator_and_user() -> None:
    assert canonicalize_agent("MagenticOneOrchestrator") == "Orchestrator"
    assert canonicalize_agent("Orchestrator") == "Orchestrator"
    assert canonicalize_agent("human") == "user"
    assert canonicalize_agent("user") == "user"
    assert canonicalize_agent("Orchestrator (thought)") == "Orchestrator (thought)"
    assert canonicalize_agent("WebSurfer") == "WebSurfer"


def test_strip_termination_boilerplate() -> None:
    assert strip_termination_boilerplate("## ANSWER\n42\n\nTERMINATE") == "## ANSWER\n42"
    assert strip_termination_boilerplate("Done. terminate.") == "Done."
    assert strip_termination_boilerplate("TERMINATE") == "TERMINATE"


def test_split_action_and_tool_output_all_schemas() -> None:
    # 1. trajectories-v2 / MP-Bench WebSurfer
    ws_v2 = "I clicked 'Catalogue'.\n\nThe web browser is open to the page [Catalogue](https://ex.com).\nViewport body text..."
    sp1 = split_action_and_tool_output("WebSurfer", ws_v2)
    assert sp1.has_tool_output
    assert sp1.tool_output_kind == "browser_viewport"
    assert ws_v2[: sp1.action_char_end] == "I clicked 'Catalogue'."
    assert "[Catalogue]" in ws_v2[: sp1.action_plus_status_char_end]
    assert sp1.action_char_end < sp1.action_plus_status_char_end < len(ws_v2)

    # 2. Who&When HC WebSurfer
    ws_ww = "I typed 'martial arts' into search.\n\nHere is a screenshot of [Search](https://bing.com).\nMore text..."
    sp2 = split_action_and_tool_output("WebSurfer", ws_ww)
    assert sp2.has_tool_output
    assert ws_ww[: sp2.action_char_end] == "I typed 'martial arts' into search."

    # 3. TraceElephant ToolCalls + ToolLogs
    ws_te = 'ToolCalls: [{"name": "web_search", "query": "abc"}]\nToolLogs: [{"result": "long webpage..."}]'
    sp3 = split_action_and_tool_output("WebSurfer", ws_te)
    assert sp3.has_tool_output
    assert sp3.tool_output_kind == "tool_logs"
    assert ws_te[: sp3.action_char_end].startswith("ToolCalls:")
    assert "ToolLogs:" not in ws_te[: sp3.action_char_end]

    # 4. FileSurfer viewport split
    fs = "Path: /tmp/a.csv\nViewport position: page 1 of 5.\n=======================\ncol1,col2\n1,2"
    sp4 = split_action_and_tool_output("FileSurfer", fs)
    assert sp4.has_tool_output
    assert sp4.tool_output_kind == "file_viewport"
    assert "col1,col2" not in fs[: sp4.action_char_end]

    # 5. ComputerTerminal stdout split
    ct = "The script ran, then exited with an error (POSIX exit code: 1)\nIts output was:\nTraceback: ZeroDivisionError\nline 2"
    sp5 = split_action_and_tool_output("ComputerTerminal", ct)
    assert sp5.has_tool_output
    assert sp5.tool_output_kind == "terminal_stdout"
    assert "exit code: 1" in ct[: sp5.action_char_end]
    assert "ZeroDivisionError" in ct[: sp5.action_plus_status_char_end]

    # 6. Pure Orchestrator step
    orch = "Let's ask WebSurfer to search for the official census page."
    sp6 = split_action_and_tool_output("MagenticOneOrchestrator", orch)
    assert not sp6.has_tool_output
    assert sp6.action_char_end == len(orch)


def test_format_and_encode_agentic_v2_aligns_step0_and_preserves_action_spans() -> None:
    tok = _DummyTokenizer()
    steps_with_user = [
        {"index": 0, "agent": "user", "content": "Find X."},
        {"index": 1, "agent": "MagenticOneOrchestrator", "content": "Plan: search X."},
        {
            "index": 2,
            "agent": "WebSurfer",
            "content": "I typed 'X' into search.\n\nThe web browser is open to [X](https://x.com).\n" + " ".join(["word"] * 600),
        },
    ]
    steps_without_user = steps_with_user[1:]

    enc1 = format_and_encode_agentic_v2("Find X.", steps_with_user, tok, max_seq_len=512, obs_max_tokens=80)
    enc2 = format_and_encode_agentic_v2("Find X.", steps_without_user, tok, max_seq_len=512, obs_max_tokens=80)

    # Identical token sequence whether or not leading user step was present!
    assert enc1.input_ids == enc2.input_ids
    assert enc1.step_spans == enc2.step_spans
    assert enc1.action_spans == enc2.action_spans
    assert enc1.orig_step_indices == [1, 2]
    assert enc2.orig_step_indices == [0, 1]
    assert enc1.scoreable_mask == [True, True]

    # Action span is strictly inside step span and shorter than full WebSurfer step!
    for (s, e), (a_s, a_e), (st_s, st_e) in zip(enc1.step_spans, enc1.action_spans, enc1.action_status_spans):
        assert s <= a_s < a_e <= e
        assert s <= st_s < st_e <= e
        assert a_e <= st_e
    assert (enc1.action_spans[1][1] - enc1.action_spans[1][0]) < (enc1.step_spans[1][1] - enc1.step_spans[1][0])


def test_drop_final_answer_turn_removes_trailing_orchestrator_symmetrically() -> None:
    tok = _DummyTokenizer()
    steps = [
        {"index": 0, "agent": "user", "content": "Find X."},
        {"index": 1, "agent": "MagenticOneOrchestrator", "content": "Plan: search X."},
        {"index": 2, "agent": "WebSurfer", "content": "I searched X.\n\nThe web browser is open to [X](https://x.com).\nBody"},
        {"index": 3, "agent": "MagenticOneOrchestrator", "content": "## ANSWER\nX\n\n## REASON\nFound it."},
    ]
    enc_keep = format_and_encode_agentic_v2("Find X.", steps, tok, max_seq_len=512, drop_final_answer_turn=False)
    enc_drop = format_and_encode_agentic_v2("Find X.", steps, tok, max_seq_len=512, drop_final_answer_turn=True)
    assert enc_keep.orig_step_indices == [1, 2, 3]
    assert enc_drop.orig_step_indices == [1, 2]
    assert len(enc_drop.step_spans) == 2
    assert len(enc_drop.input_ids) < len(enc_keep.input_ids)
