"""Symmetric Updated-Ledger JSON exposure for Orchestrator routing/progress turns (ZERO 'Next speaker' filler).

Inputs
    cur8_debiased_counterfactual.jsonl   base cur8 training set
    frac                                 fraction of tasks (grouped by task_id so mixed siblings match!) to format

Outputs
    cur8_debiased_ledger25.jsonl         exact same traces, step count, scoreable_mask, and outcome_y, with interior
                                         Orchestrator routing turns on 25% of tasks formatted as AutoGen v0.2
                                         'Updated Ledger: {...}' JSON so WW-HC's 758 JSON ledgers are in-distribution
                                         instead of OOD +4.95 high-logit boilerplate
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from src.utils.agentic_v2 import split_action_and_tool_output


def format_orchestrator_as_ledger_json(content: str, *, next_agent: str) -> str:
    """Wrap an interior Orchestrator instruction/progress turn into AutoGen v0.2 Updated Ledger JSON."""
    txt = str(content or "").strip()
    if not txt or txt.startswith("Updated Ledger:") or txt.startswith("We are working to address") or "## ANSWER" in txt[:120]:
        return txt

    # If trajectories-v2 already encoded {"instruction_or_question": {"answer": ..., "reason": ...}}, extract cleanly
    inst_ans = txt
    inst_rsn = "Proceeding with the next step of the plan."
    if txt.startswith("{"):
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict) and isinstance(obj.get("instruction_or_question"), dict):
                inst_ans = str(obj["instruction_or_question"].get("answer") or txt).strip()
                inst_rsn = str(obj["instruction_or_question"].get("reason") or inst_rsn).strip()
        except Exception:
            pass

    ledger = {
        "is_request_satisfied": {
            "reason": "The user request has not yet been fully answered with verified evidence.",
            "answer": False,
        },
        "is_in_loop": {
            "reason": "Continuing task execution with the next action.",
            "answer": False,
        },
        "is_progress_being_made": {
            "reason": inst_rsn[:240],
            "answer": True,
        },
        "next_speaker": {
            "reason": f"{next_agent} is the appropriate agent for the next step.",
            "answer": next_agent,
        },
        "instruction_or_question": {
            "reason": inst_rsn[:240],
            "answer": inst_ans,
        },
    }
    return "Updated Ledger:\n" + json.dumps(ledger, indent=2, ensure_ascii=False)


def _task_selected(task_id: str, frac: float, seed: int) -> bool:
    h = hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "big") / float(1 << 64)
    return u < frac


def apply_symmetric_ledger_exposure(
    rows: list[dict[str, Any]],
    *,
    frac: float = 0.25,
    seed: int = 20261220,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Symmetrically expose frac of tasks (both pass & fail equally) to AutoGen v0.2 Updated Ledger JSON."""
    out: list[dict[str, Any]] = []
    n_traces_mod = 0
    n_steps_mod = 0
    for r in rows:
        if not _task_selected(str(r["task_id"]), frac, seed):
            out.append(r)
            continue
        nr = dict(r)
        steps = [dict(st) for st in r["steps"]]
        mod_any = False
        # Format interior Orchestrator routing steps (index 2 .. len-2), preserving initial plan & final answer
        for i in range(2, max(2, len(steps) - 1)):
            st = steps[i]
            ag = str(st.get("canonical_agent") or st.get("agent") or "")
            if "orchestrator" not in ag.lower():
                continue
            nxt_ag = str(steps[i + 1].get("canonical_agent") or steps[i + 1].get("agent") or "WebSurfer")
            old_txt = str(st.get("content") or "")
            new_txt = format_orchestrator_as_ledger_json(old_txt, next_agent=nxt_ag)
            if new_txt != old_txt:
                sp = split_action_and_tool_output("Orchestrator", new_txt)
                st["content"] = new_txt
                st["action_char_end"] = int(sp.action_char_end)
                st["action_plus_status_char_end"] = int(sp.action_plus_status_char_end)
                st["has_tool_output"] = bool(sp.has_tool_output)
                st["tool_output_kind"] = str(sp.tool_output_kind)
                mod_any = True
                n_steps_mod += 1
        if mod_any:
            n_traces_mod += 1
        nr["steps"] = steps
        out.append(nr)
    return out, {"n_traces_modified": n_traces_mod, "n_steps_modified": n_steps_mod}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in-jsonl",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/cur8_debiased_counterfactual.jsonl"),
    )
    ap.add_argument(
        "--out-jsonl",
        type=Path,
        default=Path("assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/cur8_debiased_ledger25.jsonl"),
    )
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.in_jsonl.open(encoding="utf-8") if l.strip()]
    out, stats = apply_symmetric_ledger_exposure(rows, frac=args.frac, seed=args.seed)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"n_total": len(out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
