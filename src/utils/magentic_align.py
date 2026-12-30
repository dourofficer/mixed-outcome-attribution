"""Canonical Magentic-One v0.4 framework-version alignment across all three OOD benchmarks
(Who&When HC, TraceElephant M1 GAIA+AB, MP-Bench M1 GAIA).

Inputs
    split_name      benchmark split name ('who_and_when_hc', 'traceelephant_m1_gaia',
                    'traceelephant_m1_ab', 'mp_bench_m1_gaia')
    raw_rows        list of raw OOD benchmark records (each with 'steps', 'scoreable_mask', targets)
    level           'L0_raw' (untouched) or 'L4_m1_v04' (canonical Magentic-One v0.4 alignment)
                    or diagnostic sub-ablation levels for WW-HC / TE-M1

Outputs
    transform_split_m1_v04   returns (aligned_rows, orig_maps) where orig_maps[k][new_i] = orig_i
                             with zero label/oracle usage and exact index preservation
    score_readouts_orig      computes Top-1/Top-3/Top-5/Within-1 for neg_logit, prob_drop,
                             prob_drop_med0, and logit_drop mapped back to raw step indices
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np


HARNESS_FOOTER_RE = re.compile(
    r"(?m)^[ \t]*(?:SCENARIO\.PY\s+COMPLETE|SCENARIO\.PY\s+RUNTIME:|RUN\.SH\s+COMPLETE)[^\n]*!#!#[^\n]*",
    re.IGNORECASE,
)
PYTHON_WARN_RE = re.compile(
    r"(?m)^[ \t]*/usr/local/lib/python[^\n]*autogen_magentic_one[^\n]*UserWarning:[^\n]*(?:\n[ \t]*response\s*=\s*await[^\n]*)?",
    re.IGNORECASE,
)


def is_wwhc_filler(step: dict[str, Any]) -> bool:
    """Deterministic AutoGen v0.2 speaker-routing / termination filler steps absent in v0.4."""
    txt = str(step.get("content") or "").strip()
    ag = str(step.get("agent") or "").strip().lower()
    return (txt.startswith("Next speaker ") and len(txt) < 80) or ("termination condition" in ag)


def canonical_m1_role(agent: str) -> str:
    """Canonical Magentic-One v0.4 role names matching trajectories-v2."""
    raw = str(agent or "Agent").strip()
    low = raw.lower()
    if low in ("user", "human"):
        return "user"
    if "orchestrator" in low or "verification_expert" in low:
        return "Orchestrator"
    if "websurfer" in low or "web_surfer" in low:
        return "WebSurfer"
    if "filesurfer" in low or "file_surfer" in low:
        return "FileSurfer"
    if low == "assistant" or "coder" in low:
        return "Coder"
    if "terminal" in low or "executor" in low:
        return "ComputerTerminal"
    return raw


def strip_harness_footers(text: str) -> str:
    s = str(text or "")
    if "!#!#" not in s:
        return s.strip()
    return HARNESS_FOOTER_RE.sub("", s).strip()


def strip_python_warnings(text: str) -> str:
    s = str(text or "")
    if "UserWarning:" not in s:
        return s.strip()
    return PYTHON_WARN_RE.sub("", s).strip()


def normalize_wwhc_ws_l3(role: str, text: str) -> str:
    """Exact L3 WebSurfer AutoGen v0.2 -> v0.4 viewport/search-bar normalization."""
    txt = str(text or "")
    if role == "WebSurfer":
        txt = re.sub(r"into '0 characters out of \d+'\.?\s*", "into the browser search bar.\n\n", txt)
        txt = re.sub(r"\s*Here is a screenshot of\s*", "\n\nThe web browser is open to the page ", txt)
    return txt


def _render_toolcall(fn_name: str, args_obj: dict[str, Any]) -> str:
    rsn = str(args_obj.get("reasoning") or "").strip()
    suffix = f" ({rsn})" if rsn else ""
    fn = fn_name.lower()
    if fn == "web_search":
        return f"I typed '{str(args_obj.get('query') or '').strip()}' into the browser search bar.{suffix}"
    if fn == "click":
        return f"I clicked element {args_obj.get('target_id', '')}.{suffix}"
    if fn == "scroll_down":
        return f"I scrolled down one page in the browser.{suffix}"
    if fn == "scroll_up":
        return f"I scrolled up one page in the browser.{suffix}"
    if fn == "visit_url":
        return f"I visited the URL '{str(args_obj.get('url') or '').strip()}'.{suffix}"
    if fn == "input_text":
        txt = str(args_obj.get("text") or args_obj.get("input_text") or "").strip()
        return f"I typed '{txt}' into input field {args_obj.get('input_field_id', '')}.{suffix}"
    if fn == "open_path":
        return f"I opened the file '{str(args_obj.get('path') or '').strip()}'.{suffix}"
    if fn == "summarize_page":
        return f"I summarized the current webpage.{suffix}"
    if fn == "answer_question":
        return f"I answered the question '{str(args_obj.get('question') or '').strip()}' from the current page.{suffix}"
    if fn == "find_on_page_ctrl_f":
        return f"I searched the page for '{str(args_obj.get('search_string') or '').strip()}'.{suffix}"
    if fn == "history_back":
        return f"I went back one page in the browser.{suffix}"
    if fn == "hover":
        return f"I hovered over element {args_obj.get('target_id', '')}.{suffix}"
    return f"I executed {fn_name}({json.dumps(args_obj, ensure_ascii=False)})."


def normalize_te_toolcalls(text: str) -> str:
    """Losslessly deduplicate & render TE-M1 verbatim-duplicated ToolCalls/ToolLogs JSON into v0.4 prose."""
    txt = str(text or "").strip()
    if "ToolCalls:" not in txt:
        return txt
    m_tc = re.search(r"ToolCalls:\s*(\[.*?\])(?:\s*ToolLogs:|$)", txt, flags=re.S)
    if not m_tc:
        return txt
    try:
        calls = json.loads(m_tc.group(1))
    except Exception:
        return txt
    if not isinstance(calls, list) or not calls:
        return txt
    rendered: list[str] = []
    for c in calls:
        fb = (c or {}).get("function") if isinstance(c, dict) else None
        if not isinstance(fb, dict):
            continue
        raw_args = fb.get("arguments") or "{}"
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        rendered.append(_render_toolcall(str(fb.get("name") or ""), args_obj))
    if not rendered:
        return txt
    prefix = txt[: m_tc.start()].strip()
    return "\n".join(([prefix] if prefix else []) + rendered)


def unwrap_te_instruction_json(text: str) -> tuple[str, bool]:
    """Unwrap TraceElephant raw progress-ledger JSON {'instruction_or_question': {'answer': ..., 'reason': ...}}
    into v0.4 Orchestrator natural instruction prose. Returns (new_text, was_unwrapped)."""
    txt = str(text or "").strip()
    if not txt.startswith("{") or "instruction_or_question" not in txt[:160]:
        return txt, False
    try:
        obj = json.loads(txt)
    except Exception:
        return txt, False
    if not isinstance(obj, dict):
        return txt, False
    iq = obj.get("instruction_or_question")
    if not isinstance(iq, dict):
        return txt, False
    ans = str(iq.get("answer") or "").strip()
    if not ans:
        return txt, False
    return ans, True


def normalize_mpbench_text(role: str, text: str) -> str:
    """Strip AutoGenBench harness footers & warnings and normalize FINAL ANSWER: -> ## ANSWER."""
    t = strip_python_warnings(strip_harness_footers(text))
    if role == "Orchestrator" and t.startswith("FINAL ANSWER:"):
        t = "## ANSWER " + t[len("FINAL ANSWER:") :].lstrip()
    return t


def transform_split_m1_v04(
    split_name: str,
    raw_rows: list[dict[str, Any]],
    *,
    level: str = "L4_m1_v04",
    fix_te_role: bool = True,
    strip_wwhc_warnings: bool = False,
    strip_wwhc_footers: bool = True,
    strip_wwhc_init_plan: bool = False,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Apply canonical Magentic-One v0.4 framework-version alignment while preserving original step indices.

    Levels:
      - L0_raw:    untouched benchmark trajectories
      - L4_m1_v04: exact L3 on WW-HC (pre-strip Next speaker/termination + canonical roles + L3 WebSurfer
                   regex; optional warning/footer/init_plan toggles), ToolCalls/ToolLogs + ledger JSON
                   unwrapping on TE-M1 (with fix_te_role restoring Orchestrator on unwrapped ledger turns),
                   and harness-footer strip + Assistant->Coder + FINAL ANSWER->## ANSWER on MP-Bench.
    """
    out_rows: list[dict[str, Any]] = []
    orig_maps: list[list[int]] = []
    for r in raw_rows:
        kept_steps: list[dict[str, Any]] = []
        kept_mask: list[bool] = []
        omap: list[int] = []
        for i, (st, m) in enumerate(zip(r["steps"], r["scoreable_mask"])):
            if level != "L0_raw" and split_name == "who_and_when_hc" and bool(m) and is_wwhc_filler(st):
                continue
            nst = dict(st)
            if level != "L0_raw":
                crole = canonical_m1_role(nst.get("agent") or nst.get("canonical_agent") or "Agent")
                body = str(nst.get("content") or "")
                if split_name == "who_and_when_hc":
                    if strip_wwhc_footers:
                        body = strip_harness_footers(body)
                    if strip_wwhc_warnings:
                        body = strip_python_warnings(body)
                    if strip_wwhc_init_plan and crole == "Orchestrator" and body.startswith("Initial plan:"):
                        body = body[len("Initial plan:") :].lstrip()
                    body = normalize_wwhc_ws_l3(crole, body)
                elif split_name.startswith("traceelephant"):
                    body = strip_python_warnings(strip_harness_footers(body))
                    body = normalize_te_toolcalls(body)
                    body, unwrapped = unwrap_te_instruction_json(body)
                    if unwrapped and fix_te_role:
                        crole = "Orchestrator"
                elif split_name == "mp_bench_m1_gaia":
                    body = normalize_mpbench_text(crole, body)
                nst["agent"] = crole
                nst["canonical_agent"] = crole
                nst["content"] = body
            nst["index"] = len(kept_steps)
            kept_steps.append(nst)
            kept_mask.append(bool(m))
            omap.append(i)
        nr = dict(r)
        nr["steps"] = kept_steps
        nr["scoreable_mask"] = kept_mask
        nr["n_steps"] = len(kept_steps)
        nr["n_scoreable"] = sum(1 for x in kept_mask if x)
        inv = {orig_i: new_i for new_i, orig_i in enumerate(omap)}
        for tk in ("target_steps", "target_steps_maj2", "target_steps_union"):
            if tk in r and isinstance(r[tk], list):
                nr[tk] = [inv[t] for t in r[tk] if t in inv]
        out_rows.append(nr)
        orig_maps.append(omap)
    return out_rows, orig_maps


def score_readouts_orig(
    raw_rows: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
    orig_maps: list[list[int]],
    *,
    target_key: str = "target_steps",
) -> dict[str, dict[str, float]]:
    """Compute exact Top-1/Top-3/Top-5/Within-1 for the 4 simple MIL readouts mapped back to raw indices."""
    out: dict[str, dict[str, float]] = {}
    for rn in ("neg_logit", "prob_drop", "prob_drop_med0", "logit_drop"):
        t1 = t3 = t5 = w1 = n = 0
        for rr, sr, omap in zip(raw_rows, scored_rows, orig_maps):
            gts = set(int(x) for x in (rr.get(target_key) or []))
            if not gts:
                continue
            n += 1
            z = sr["step_logits"]
            idx = [j for j, m in enumerate(sr["scoreable_mask"]) if m]
            if not idx:
                continue
            zv = np.array([float(z[j]) for j in idx], dtype=float)
            pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
            if rn == "neg_logit":
                sc = -zv
            elif rn == "prob_drop":
                sc = np.empty_like(pv)
                sc[0] = 1.0 - pv[0]
                if len(pv) > 1:
                    sc[1:] = pv[:-1] - pv[1:]
            elif rn == "prob_drop_med0":
                sc = np.empty_like(pv)
                sc[0] = float(np.median(pv)) - pv[0]
                if len(pv) > 1:
                    sc[1:] = pv[:-1] - pv[1:]
            else:
                sc = np.empty_like(zv)
                sc[0] = -zv[0]
                if len(zv) > 1:
                    sc[1:] = zv[:-1] - zv[1:]
            order = [omap[idx[k]] for k in np.argsort(-sc, kind="stable")]
            t1 += int(order[0] in gts)
            t3 += int(any(p in gts for p in order[:3]))
            t5 += int(any(p in gts for p in order[:5]))
            w1 += int(any(abs(order[0] - g) <= 1 for g in gts))
        out[rn] = {
            "n": n,
            "top1": t1 / max(1, n),
            "top3": t3 / max(1, n),
            "top5": t5 / max(1, n),
            "w1": w1 / max(1, n),
        }
    return out


def _binary_auroc_1d(y: np.ndarray, scores: np.ndarray) -> float | None:
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos = float(np.sum(ranks[y == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _average_precision_1d(y: np.ndarray, scores: np.ndarray) -> float | None:
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    prec = tp / np.arange(1, len(y_ord) + 1, dtype=np.float64)
    return float(np.sum(prec[y_ord == 1]) / n_pos)


def score_mpbench_rigorous(
    raw_rows: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
    orig_maps: list[list[int]],
) -> dict[str, dict[str, float]]:
    """Un-gameable MP-Bench multi-step & interior evaluation metrics alongside legacy maj>=2 Top-1:
      - step_auroc / map_ap / r_precision: whole-trace ranking against target_steps_maj2 (n=88)
      - interior_step_auroc / interior_top1: strictly excluding steps[-1] (n=84, rand AUROC=0.500, Top-1=0.171)
      - first_error_t1 / first_error_t5: exact match on min(target_steps_maj2) (only 4.5% last-step)
      - per_ann_rprec_f1: mean set-overlap F1 at K=|ann_i| across independent human perspectives
      - pred_last_rate: fraction of Top-1 predictions landing on steps[-1] (vs 0.864 last-step GT rate)
    """
    out: dict[str, dict[str, float]] = {}
    for rn in ("neg_logit", "prob_drop", "prob_drop_med0", "logit_drop"):
        aucs: list[float] = []
        aps: list[float] = []
        rprecs: list[float] = []
        int_aucs: list[float] = []
        int_t1s: list[float] = []
        fe_t1s: list[float] = []
        fe_t5s: list[float] = []
        ann_f1s: list[float] = []
        pred_lasts: list[float] = []
        maj2_t1s: list[float] = []
        for rr, sr, omap in zip(raw_rows, scored_rows, orig_maps):
            gts = set(int(x) for x in (rr.get("target_steps_maj2") or []))
            if not gts:
                continue
            z = sr["step_logits"]
            idx = [j for j, m in enumerate(sr["scoreable_mask"]) if m]
            if not idx:
                continue
            zv = np.array([float(z[j]) for j in idx], dtype=np.float64)
            pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
            if rn == "neg_logit":
                sc = -zv
            elif rn == "prob_drop":
                sc = np.empty_like(pv)
                sc[0] = 1.0 - pv[0]
                if len(pv) > 1:
                    sc[1:] = pv[:-1] - pv[1:]
            elif rn == "prob_drop_med0":
                sc = np.empty_like(pv)
                sc[0] = float(np.median(pv)) - pv[0]
                if len(pv) > 1:
                    sc[1:] = pv[:-1] - pv[1:]
            else:
                sc = np.empty_like(zv)
                sc[0] = -zv[0]
                if len(zv) > 1:
                    sc[1:] = zv[:-1] - zv[1:]
            orig_steps = [omap[j] for j in idx]
            last_orig = orig_steps[-1]
            y = np.array([1 if s in gts else 0 for s in orig_steps], dtype=np.int64)
            order = [orig_steps[k] for k in np.argsort(-sc, kind="stable")]
            maj2_t1s.append(1.0 if order[0] in gts else 0.0)
            pred_lasts.append(1.0 if order[0] == last_orig else 0.0)
            a = _binary_auroc_1d(y, sc)
            if a is not None:
                aucs.append(a)
            ap = _average_precision_1d(y, sc)
            if ap is not None:
                aps.append(ap)
            k_gt = len(gts)
            rprecs.append(sum(1 for p in order[:k_gt] if p in gts) / float(k_gt))
            first_gt = min(gts)
            fe_t1s.append(1.0 if order[0] == first_gt else 0.0)
            fe_t5s.append(1.0 if first_gt in order[:5] else 0.0)

            # Interior-only (strictly excluding last step)
            if len(orig_steps) > 1:
                y_int = y[:-1]
                sc_int = sc[:-1]
                if np.any(y_int == 1):
                    ia = _binary_auroc_1d(y_int, sc_int)
                    if ia is not None:
                        int_aucs.append(ia)
                    top_int = orig_steps[int(np.argmax(sc_int))]
                    int_t1s.append(1.0 if top_int in gts else 0.0)

            # Per-annotator perspective F1 at K=|ann| (R-Precision per perspective)
            per_ann = rr.get("per_annotator_steps") or []
            if per_ann:
                f1_list = []
                for ann_steps in per_ann:
                    aset = set(int(x) for x in ann_steps)
                    if not aset:
                        continue
                    hits = sum(1 for p in order[: len(aset)] if p in aset)
                    f1_list.append(hits / float(len(aset)))
                if f1_list:
                    ann_f1s.append(float(np.mean(f1_list)))

        out[rn] = {
            "n_maj2": len(maj2_t1s),
            "maj2_top1": float(np.mean(maj2_t1s)) if maj2_t1s else 0.0,
            "pred_last_rate": float(np.mean(pred_lasts)) if pred_lasts else 0.0,
            "step_auroc": float(np.mean(aucs)) if aucs else 0.5,
            "map_ap": float(np.mean(aps)) if aps else 0.0,
            "r_precision": float(np.mean(rprecs)) if rprecs else 0.0,
            "n_interior": len(int_t1s),
            "interior_step_auroc": float(np.mean(int_aucs)) if int_aucs else 0.5,
            "interior_top1": float(np.mean(int_t1s)) if int_t1s else 0.0,
            "first_error_t1": float(np.mean(fe_t1s)) if fe_t1s else 0.0,
            "first_error_t5": float(np.mean(fe_t5s)) if fe_t5s else 0.0,
            "per_ann_f1": float(np.mean(ann_f1s)) if ann_f1s else 0.0,
        }
    return out
