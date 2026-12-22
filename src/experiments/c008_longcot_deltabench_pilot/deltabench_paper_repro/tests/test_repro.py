"""Unit tests for DeltaBench paper reproduction (arXiv:2502.19361) protocol & helpers."""

from src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.evaluate import (
    evaluate_critic_method,
    evaluate_prm_method,
    parse_official_critic_output,
)
from src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.score_critics import (
    build_critic_prompt,
)
from src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.score_prms import (
    find_rlhflow_prediction_positions,
)


def test_parse_official_critic_output_yes_and_no():
    txt_yes = (
        "Conclusion: yes\n"
        "Error Section Number: 4\n"
        "Explanation: Wrong sign.\n"
        "Error Section Number: 7\n"
        "Explanation: Bad sum."
    )
    out = parse_official_critic_output(txt_yes)
    assert out["parsing_success"] == 1
    assert out["judge"] == 1
    assert out["pred_0idx"] == [3, 6]

    txt_think = "<think>Let me check section 2...</think>\nConclusion: no error"
    out_no = parse_official_critic_output(txt_think)
    assert out_no["parsing_success"] == 1
    assert out_no["judge"] == 0
    assert out_no["pred_0idx"] == []


def test_evaluate_prm_official_max_e_truncation_and_hitrate():
    # Two traces; trace 0 has target E={1}, lowest reward at index 3 (after max(E)=1) -> truncated HR@1=100%, untruncated=0%
    records = [
        {"id": "a", "domain": "math", "num_sections": 4, "error_sections": [1], "target_union": [1], "reflection_sections": []},
        {"id": "b", "domain": "code", "num_sections": 4, "error_sections": [2], "target_union": [2], "reflection_sections": [1]},
    ]
    by_id = {
        "a": {"kind": "prm_section", "section_probs": [0.95, 0.20, 0.90, 0.05]},
        "b": {"kind": "prm_section", "section_probs": [0.95, 0.90, 0.10, 0.92]},
    }
    ev = evaluate_prm_method(records, by_id)
    assert abs(ev["official_table3_hr"]["hr1"] - 100.0) < 1e-6
    assert abs(ev["untruncated_hr"]["hr1"] - 50.0) < 1e-6
    # Official table2 filters out index 3 (> max(E)=1) on trace a -> 100% precision & recall
    assert abs(ev["official_table2"]["f1"] - 100.0) < 1e-6
    assert ev["untruncated_union_global_z"]["f1"] < ev["official_table2"]["f1"]


def test_evaluate_critic_official_truncation():
    records = [
        {"id": "x", "domain": "math", "num_sections": 5, "error_sections": [1], "target_union": [1], "reflection_sections": []},
    ]
    by_id = {
        "x": {
            "kind": "llm_critic",
            "raw_output": "Conclusion: yes\nError Section Number: 2\nExplanation: err\nError Section Number: 5\nExplanation: late fp",
        }
    }
    ev = evaluate_critic_method(records, by_id)
    assert abs(ev["official_table2"]["f1"] - 100.0) < 1e-6
    assert abs(ev["untruncated_union"]["f1"] - (200.0 / 3.0)) < 1e-6


def test_rlhflow_prediction_positions_and_prompt():
    header = [10, 11, 12]
    plus_id = 99
    ids = [1, 2, 10, 11, 12, 99, 5, 6, 10, 11, 12, 99, 7]
    assert find_rlhflow_prediction_positions(ids, header, plus_id) == [4, 10]
    p = build_critic_prompt("What is 2+2?", "section1: 5")
    assert "What is 2+2?" in p and "section1: 5" in p
