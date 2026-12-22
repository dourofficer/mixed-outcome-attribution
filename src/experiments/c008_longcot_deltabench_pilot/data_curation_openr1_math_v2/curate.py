"""Curate ultra-clean, 100% Certified-Gold OpenR1-Math-220k think-only Long-CoT train & pure Mixed val splits (v2).

Inputs
    config.resolved.yaml             resolved C008 v2 config naming `deltabench_v1`,
                                     `openr1_math_cert_12k_v2`, and `qwen35_9b_lora_longcot_12k_v2`
    data/deltabench/Deltabench_v1.csv        DeltaBench v1 raw CSV (for zero-leakage exact + 13-gram dedup)
    data/openr1_math_220k_all/all/*.parquet  all 20 shards of open-r1/OpenR1-Math-220k (`all`)

Outputs
    openr1_math_cert_12k_train.jsonl  3,200 balanced ultra-clean think-only traces (1,600 certified-gold pairs)
    openr1_math_cert_12k_val.jsonl    800 pure Mixed certified-gold OpenR1-Math val traces (400 pairs)
    curation_summary.json / summary.md full yield, source/length symmetry, and anti-shortcut audit report
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import AutoTokenizer

from src.utils.deltabench_eval import parse_deltabench_csv, save_jsonl
from src.utils.gen_ab_lora import format_prompt_prefix
from src.utils.math_grader import (
    _split_top_level,
    answers_match_v2,
    is_mcq_or_boolean_task,
    is_parseable_gold_expr,
    is_ungradeable_gold,
    norm_latex_v2,
    parse_latex_to_sympy,
)
from src.utils.outcome_core import binary_auroc


# ==================== Fast Linear-Time Prompt & Answer Hygiene ====================

_AB_A_RE = re.compile(r"(?:^|\n|\s)a\)\s")
_AB_B_RE = re.compile(r"(?:^|\n|\s)b\)\s")
_MCQ_A_RE = re.compile(r"(?:^|\n|\s)(?:\(?A\)?[.):]|\$\\?(?:textbf|text|mathrm)\{\(?A\)?\}|(?<=\n)A\s+\S)")
_MCQ_B_RE = re.compile(r"(?:^|\n|\s)(?:\(?B\)?[.):]|\$\\?(?:textbf|text|mathrm)\{\(?B\)?\}|(?<=\n)B\s+\S)")
_MCQ_C_RE = re.compile(r"(?:^|\n|\s)(?:\(?C\)?[.):]|\$\\?(?:textbf|text|mathrm)\{\(?C\)?\}|(?<=\n)C\s+\S)")
_IMG_RE = re.compile(
    r"\b(?:shown in the figure|in the figure|figure below|diagram below|in the image|"
    r"in the diagram|shown below|as shown in fig|picture below|as shown\b|attached figure|"
    r"see figure|following figure)\b",
    re.I,
)
_SINGLE_LETTER_RE = re.compile(r"^\(?([A-Za-z])\)?\.?$")
_BOOL_ANS_RE = re.compile(r"^(?:yes|no|true|false|both|neither|none|impossible|exists|doesnotexist)$", re.I)
_OCR_CORRUPT_RE = re.compile(
    r"\\,\s*\^|\{\s*,|,\s*\}|\^\{\s*\}|\\(?:mathrm|text|sqrt)\{\s*\}|~|\b(?:for|all|if|otherwise|when|where)\b",
    re.I,
)
_RATE_UNIT_RE = re.compile(r"(?:m/s|km/h|ft/s|mph|cm/s|m/min|km/min)", re.I)
_BAD_SUBSTRS = ("\\begin{", "\\rightarrow", "\\to", "\\equiv", "\\pmod", "\\bmod", ";", "!", "--")
_FUNC_BARE_ARG_RE = re.compile(r"\\(ln|log|sin|cos|tan|cot|sec|csc)\s+([0-9]+(?:\.[0-9]+)?|[a-zA-Z])(?![a-zA-Z0-9])")
_BACKTRACK_RE = re.compile(
    r"\b(?:wait|alternatively|hold on|let me (?:recheck|double[- ]check|verify|reconsider)|"
    r"actually,|oops|mistake|scratch that|that's wrong|not right|let's try another)\b",
    re.I,
)


def normalize_question(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\\(left|right|text|mathrm|mathbf|displaystyle)\b", " ", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_word_ngrams(norm_text: str, n: int = 13) -> set[str]:
    words = norm_text.split()
    if len(words) < n:
        return {norm_text} if norm_text else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


class ContaminationIndex:
    """Exact + 13-gram contamination detector."""

    def __init__(self, questions: Sequence[str], ngram_n: int = 13) -> None:
        self.ngram_n = int(ngram_n)
        self.exact_hashes: set[str] = set()
        self.ngram_set: set[str] = set()
        for q in questions:
            self.add(q)

    def add(self, question: str) -> None:
        norm = normalize_question(question)
        if not norm:
            return
        self.exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        if len(norm.split()) >= self.ngram_n:
            self.ngram_set.update(extract_word_ngrams(norm, self.ngram_n))

    def check(self, question: str) -> str | None:
        norm = normalize_question(question)
        if not norm:
            return "empty"
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self.exact_hashes:
            return "exact"
        if len(norm.split()) >= self.ngram_n:
            for ng in extract_word_ngrams(norm, self.ngram_n):
                if ng in self.ngram_set:
                    return "ngram"
        return None


def is_multipart_prompt(p: str) -> bool:
    if ("（1）" in p and "（2）" in p) or ("(1)" in p and "(2)" in p):
        return True
    if ("(a)" in p and "(b)" in p) or ("(i)" in p and "(ii)" in p) or ("(I)" in p and "(II)" in p):
        return True
    if ("Ⅰ" in p and "Ⅱ" in p) or ("\\item" in p):
        return True
    if _AB_A_RE.search(p) and _AB_B_RE.search(p):
        return True
    return False


def is_extra_mcq_prompt(p: str) -> bool:
    return bool(_MCQ_A_RE.search(p) and _MCQ_B_RE.search(p) and _MCQ_C_RE.search(p))


def has_missing_image_ref(p: str) -> bool:
    return bool(_IMG_RE.search(p))


def safe_for_sympy(s: str) -> bool:
    """Prevent SymPy parse_expr hangs on nested power towers (e.g. 9^(9^9))."""
    if not s or len(s) > 70:
        return False
    if s.count("^") > 2 or "**" in s:
        return False
    for m in re.finditer(r"\^\s*\{?\s*([0-9]+)", s):
        if int(m.group(1)) > 12:
            return False
    return True


def _prep_func_args(s: str) -> str:
    """Normalize bare LaTeX function args ('\\ln 2' -> '\\ln{2}') and protect multi-char exponents ('2^{n-1}' -> '2^(n-1)')."""
    out = _FUNC_BARE_ARG_RE.sub(r"\\\1{\2}", str(s or ""))
    out = re.sub(r"\^\{([^{}]*[+\-][^{}]*)\}", r"^(\1)", out)
    return out


def extract_all_boxed(text: str) -> list[str]:
    """Extract all balanced \\boxed{...} contents in left-to-right order."""
    res: list[str] = []
    pos = 0
    while True:
        idx = text.find("\\boxed{", pos)
        if idx < 0:
            break
        i = idx + len("\\boxed{")
        depth = 1
        out: list[str] = []
        while i < len(text) and depth > 0:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            out.append(c)
            i += 1
        if depth == 0:
            res.append("".join(out).strip())
            pos = i + 1
        else:
            break
    return res


def is_clean_single_math_ans(raw: str, *, numeric_only: bool = False) -> bool:
    """True iff `raw` is a clean, non-corrupted single math value/expression (or scalar numeric if numeric_only)."""
    s = _prep_func_args(str(raw or "").strip())
    if not safe_for_sympy(s):
        return False
    sl = s.lower()
    if any(b in sl for b in _BAD_SUBSTRS):
        return False
    if _OCR_CORRUPT_RE.search(s) or _RATE_UNIT_RE.search(s):
        return False
    n = norm_latex_v2(s)
    if not n or not safe_for_sympy(n):
        return False
    if _SINGLE_LETTER_RE.fullmatch(n) or _BOOL_ANS_RE.fullmatch(n):
        return False
    parts = _split_top_level(n.replace("\\cup", ","), ",")
    if len(parts) != 1:
        return False
    expr = parse_latex_to_sympy(n)
    if expr is not None:
        if numeric_only:
            return len(expr.free_symbols) == 0
        return len(expr.free_symbols) <= 2
    if numeric_only:
        return False
    return is_parseable_gold_expr(s)


def is_ambiguous_equiv(raw_a: str, raw_b: str) -> bool:
    """Return True if two math answers are equivalent or borderline-equivalent (deg/rad, rounding, percent, var rename, symbolic)."""
    sa_raw, sb_raw = _prep_func_args(raw_a), _prep_func_args(raw_b)
    if not safe_for_sympy(sa_raw) or not safe_for_sympy(sb_raw):
        return True
    if answers_match_v2(sa_raw, sb_raw):
        return True
    na, nb = norm_latex_v2(sa_raw), norm_latex_v2(sb_raw)
    if not na or not nb:
        return True
    if na.strip("()[]{}") == nb.strip("()[]{}"):
        return True
    if answers_match_v2(na.strip("()[]{}"), nb.strip("()[]{}")):
        return True

    ea, eb = parse_latex_to_sympy(na), parse_latex_to_sympy(nb)
    if ea is not None and eb is not None:
        # Symbolic equivalence (including single dummy-variable rename like 2x+1 vs 2k+1 or algebraic forms)
        if len(ea.free_symbols) == 1 and len(eb.free_symbols) == 1:
            sa, sb = next(iter(ea.free_symbols)), next(iter(eb.free_symbols))
            eb_use = eb.subs(sb, sa) if sa != sb else eb
            try:
                if (ea - eb_use).expand() == 0:
                    return True
            except Exception:
                pass
            # Numerical probing at 3 irrational points for algebraic/exponential forms (e.g. (2^n-1)/2^(n-1) vs 2-(1/2)^(n-1))
            matched = 0
            for pt in (1.3719, 2.7183, 3.14159):
                try:
                    va = complex(ea.evalf(15, subs={sa: pt}))
                    vb = complex(eb_use.evalf(15, subs={sa: pt}))
                    if math.isfinite(va.real) and math.isfinite(vb.real) and abs(va - vb) <= 1e-4 * max(1.0, abs(vb)):
                        matched += 1
                except Exception:
                    break
            if matched == 3:
                return True
        if not ea.free_symbols and not eb.free_symbols:
            try:
                va = complex(ea.evalf(15))
                vb = complex(eb.evalf(15))
                if not (math.isfinite(va.real) and math.isfinite(vb.real)):
                    return True
                if abs(va.imag) > 1e-6 or abs(vb.imag) > 1e-6:
                    return abs(va - vb) <= 1e-3 * max(1.0, abs(vb))
                a, b = va.real, vb.real
                if abs(a - b) <= 2e-2 * max(1.0, abs(b)):
                    return True
                if abs(a * math.pi / 180.0 - b) <= 2e-3 * max(1.0, abs(b)):
                    return True
                if abs(b * math.pi / 180.0 - a) <= 2e-3 * max(1.0, abs(a)):
                    return True
                if b != 0 and (
                    abs(a / 100.0 - b) <= 2e-2 * abs(b) or abs(a * 100.0 - b) <= 2e-2 * abs(b)
                ):
                    return True
            except Exception:
                return True

    # Tuple dummy-variable rename equivalence (e.g. (x, x, 2x+1) vs (k, k, 2k+1))
    if na.startswith("(") and na.endswith(")") and nb.startswith("(") and nb.endswith(")"):
        pa, pb = _split_top_level(na[1:-1], ","), _split_top_level(nb[1:-1], ",")
        if len(pa) == len(pb) and len(pa) >= 2:
            eas = [parse_latex_to_sympy(x) for x in pa]
            ebs = [parse_latex_to_sympy(x) for x in pb]
            if all(e is not None for e in eas) and all(e is not None for e in ebs):
                syms_a = set().union(*(e.free_symbols for e in eas))
                syms_b = set().union(*(e.free_symbols for e in ebs))
                if len(syms_a) == 1 and len(syms_b) == 1 and syms_a != syms_b:
                    sa, sb = next(iter(syms_a)), next(iter(syms_b))
                    try:
                        if all((x - y.subs(sb, sa)).expand() == 0 for x, y in zip(eas, ebs)):
                            return True
                    except Exception:
                        pass
    return False


def has_repetition_collapse(text: str, steps: Sequence[str]) -> bool:
    """Detect degenerate repetition loops (consecutive identical paragraphs or repeated 80-char chunks)."""
    consec = 1
    for i in range(1, len(steps)):
        if steps[i] == steps[i - 1] and len(steps[i]) >= 15:
            consec += 1
            if consec >= 4:
                return True
        else:
            consec = 1
    if len(text) >= 800:
        counts: Counter[str] = Counter()
        for pos in range(0, len(text) - 80, 40):
            chunk = text[pos : pos + 80]
            if len(chunk.strip()) >= 40:
                counts[chunk] += 1
                if counts[chunk] >= 6:
                    return True
    return False


def extract_clean_think_steps(
    generation: str,
    *,
    min_steps: int = 4,
    max_chars: int = 54000,
    numeric_only: bool = False,
) -> tuple[list[str], str] | None:
    """Extract inner <think>...</think> paragraphs and verify single post-</think> \\boxed{} agrees with inner \\boxed{}."""
    if not generation or "<think>" not in generation or "</think>" not in generation:
        return None
    pre_raw, post = generation.split("</think>", 1)
    think_idx = pre_raw.find("<think>")
    pre = pre_raw[think_idx + len("<think>") :].replace("<think>", "").replace("</think>", "").strip()
    if len(pre) < 200 or len(pre) > max_chars:
        return None
    boxes_post = extract_all_boxed(post)
    if len(boxes_post) != 1:
        return None
    boxes_pre = extract_all_boxed(pre)
    if not boxes_pre:
        return None
    ans_post, ans_pre = boxes_post[0], boxes_pre[-1]
    if not is_clean_single_math_ans(ans_post, numeric_only=numeric_only):
        return None
    if not is_clean_single_math_ans(ans_pre, numeric_only=numeric_only):
        return None
    if not answers_match_v2(_prep_func_args(ans_post), _prep_func_args(ans_pre)):
        return None
    steps = [p.strip() for p in pre.split("\n\n") if p.strip()]
    if len(steps) < min_steps:
        return None
    if has_repetition_collapse(pre, steps):
        return None
    return steps, ans_post


# ==================== Parallel Certified-Gold OpenR1 Scanner ====================

def _scan_openr1_shard(args: tuple[str, int, int]) -> dict[str, Any]:
    pf, min_steps, max_chars = args
    tbl = pq.read_table(
        pf,
        columns=[
            "problem",
            "answer",
            "source",
            "generations",
            "correctness_math_verify",
            "correctness_llama",
            "finish_reasons",
            "is_reasoning_complete",
        ],
    )
    mixed: list[dict[str, Any]] = []
    disj_fail: list[dict[str, Any]] = []
    disj_pass: list[dict[str, Any]] = []
    stats = Counter()

    for r in tbl.to_pylist():
        stats["rows"] += 1
        prob = str(r.get("problem") or "").strip()
        gold = str(r.get("answer") or "").strip()
        src = str(r.get("source") or "unknown")
        if not prob or not gold:
            stats["skip_empty"] += 1
            continue
        if (
            is_mcq_or_boolean_task(prob, gold)
            or is_ungradeable_gold(gold)
            or is_multipart_prompt(prob)
            or is_extra_mcq_prompt(prob)
            or has_missing_image_ref(prob)
        ):
            stats["skip_prompt_or_gold_type"] += 1
            continue
        if not is_clean_single_math_ans(gold, numeric_only=False):
            stats["skip_unclean_gold"] += 1
            continue

        gens = r.get("generations") or []
        cmv = r.get("correctness_math_verify") or []
        cll = r.get("correctness_llama") or []
        frs = r.get("finish_reasons") or []
        irc = r.get("is_reasoning_complete") or []
        n = min(len(gens), len(cmv))
        # Gold Certification: at least one rollout must pass math_verify!
        if not any(m is True for m in cmv):
            stats["skip_no_certified_gold"] += 1
            continue

        disguised_mcq = False
        cp: list[tuple[int, list[str], str]] = []
        cf: list[tuple[int, list[str], str]] = []
        for gi in range(n):
            g = gens[gi] or ""
            if (gi < len(frs) and frs[gi] == "length") or (gi < len(irc) and irc[gi] is False):
                continue
            if "</think>" in g:
                post_chk = g.split("</think>", 1)[1]
                bp_chk = extract_all_boxed(post_chk)
                if bp_chk and _SINGLE_LETTER_RE.fullmatch(norm_latex_v2(bp_chk[-1])):
                    disguised_mcq = True
                    break
            extracted = extract_clean_think_steps(g, min_steps=min_steps, max_chars=max_chars, numeric_only=False)
            if extracted is None:
                continue
            steps, ans_post = extracted
            mv = cmv[gi]
            ll = cll[gi] if gi < len(cll) else None
            if mv is True and ll is not False and answers_match_v2(_prep_func_args(ans_post), _prep_func_args(gold)):
                cp.append((gi, steps, ans_post))
            elif mv is False and ll is not True and (not is_ambiguous_equiv(ans_post, gold)):
                cf.append((gi, steps, ans_post))

        if disguised_mcq:
            stats["skip_disguised_mcq"] += 1
            continue

        norm_q = normalize_question(prob)
        qh = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
        task_id = f"openr1_{qh[:16]}"

        if cp and cf:
            chosen = None
            for p_cand in cp:
                for f_cand in cf:
                    if not is_ambiguous_equiv(p_cand[2], f_cand[2]):
                        chosen = (p_cand, f_cand)
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                p_c, f_c = chosen
                mixed.append(
                    {
                        "task_id": task_id,
                        "qh": qh,
                        "corpus": "openr1",
                        "source": src,
                        "prompt": prob,
                        "gold": gold,
                        "pass": {"gen_index": p_c[0], "steps": p_c[1], "boxed_answer": p_c[2]},
                        "fail": {"gen_index": f_c[0], "steps": f_c[1], "boxed_answer": f_c[2]},
                    }
                )
                stats["cand_mixed"] += 1
                continue
        if cf:
            f_c = cf[0]
            disj_fail.append(
                {
                    "task_id": task_id,
                    "qh": qh,
                    "corpus": "openr1",
                    "source": src,
                    "prompt": prob,
                    "gold": gold,
                    "gen_index": f_c[0],
                    "steps": f_c[1],
                    "boxed_answer": f_c[2],
                }
            )
            stats["cand_disj_fail"] += 1
        elif cp:
            p_c = cp[0]
            disj_pass.append(
                {
                    "task_id": task_id,
                    "qh": qh,
                    "corpus": "openr1",
                    "source": src,
                    "prompt": prob,
                    "gold": gold,
                    "gen_index": p_c[0],
                    "steps": p_c[1],
                    "boxed_answer": p_c[2],
                }
            )
            stats["cand_disj_pass"] += 1

    return {"stats": dict(stats), "mixed": mixed, "disj_fail": disj_fail, "disj_pass": disj_pass}


# ==================== Exact-Source & Exact-Length Disjoint Matching ====================

def match_disjoint_pairs_exact(
    fails: Sequence[dict[str, Any]],
    passes: Sequence[dict[str, Any]],
    *,
    max_tok_diff: int = 350,
    max_step_diff: int = 15,
    seed: int = 20261215,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Match each fail to a unique pass from the EXACT same (corpus, source) minimizing token & step difference."""
    rng = random.Random(int(seed))
    f_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    p_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for f in fails:
        f_by_key[(f["corpus"], f["source"])].append(f)
    for p in passes:
        p_by_key[(p["corpus"], p["source"])].append(p)

    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for key in sorted(f_by_key):
        f_list = list(f_by_key[key])
        p_list = list(p_by_key.get(key, []))
        if not p_list:
            continue
        rng.shuffle(f_list)
        rng.shuffle(p_list)
        p_list.sort(key=lambda x: x["num_tokens"])
        p_toks = [x["num_tokens"] for x in p_list]
        used = [False] * len(p_list)

        f_list.sort(key=lambda x: x["num_tokens"], reverse=True)
        for f in f_list:
            ft = f["num_tokens"]
            fs = f["num_steps"]
            lo = bisect.bisect_left(p_toks, ft - max_tok_diff)
            hi = bisect.bisect_right(p_toks, ft + max_tok_diff)
            best_idx = -1
            best_cost = 10**9
            for j in range(lo, hi):
                if used[j]:
                    continue
                ds = abs(p_list[j]["num_steps"] - fs)
                if ds > max_step_diff:
                    continue
                dt = abs(p_toks[j] - ft)
                cost = dt + 15 * ds
                if cost < best_cost:
                    best_cost = cost
                    best_idx = j
            if best_idx >= 0:
                used[best_idx] = True
                matched.append((p_list[best_idx], f))
    return matched


def load_tokenizer_offline_safe(model_cfg: dict[str, Any]):
    candidates = [model_cfg.get("model_path"), model_cfg.get("fallback_hf_id", "Qwen/Qwen3.5-9B")]
    last_err: Exception | None = None
    for cand in candidates:
        if not cand:
            continue
        try:
            return AutoTokenizer.from_pretrained(str(cand), use_fast=True, local_files_only=True)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not load local tokenizer from {candidates}: {last_err}")


def batch_token_lengths(tokenizer, items: Sequence[tuple[str, Sequence[str]]], batch_size: int = 256) -> list[int]:
    lens: list[int] = []
    for i in tqdm(range(0, len(items), batch_size), desc="Tokenizing candidates", leave=False):
        chunk = items[i : i + batch_size]
        texts = [format_prompt_prefix(prob) + "\n\n".join(steps) for prob, steps in chunk]
        enc = tokenizer(texts, add_special_tokens=False, return_length=True)
        lens.extend(int(L) + 1 for L in enc["length"])
    return lens


def _pcts(vals: Sequence[int | float]) -> dict[str, float]:
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    return {
        "min": float(s[0]),
        "p25": float(s[min(n - 1, int(n * 0.25))]),
        "p50": float(s[min(n - 1, int(n * 0.50))]),
        "p75": float(s[min(n - 1, int(n * 0.75))]),
        "p90": float(s[min(n - 1, int(n * 0.90))]),
        "p95": float(s[min(n - 1, int(n * 0.95))]),
        "max": float(s[-1]),
        "mean": float(statistics.mean(s)),
    }


def _audit_split_shortcuts(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    y = np.array([int(r["outcome_y"]) for r in records], dtype=np.int64)
    toks = np.array([float(r["num_tokens"]) for r in records], dtype=np.float64)
    steps = np.array([float(r["num_steps"]) for r in records], dtype=np.float64)
    p_lens = np.array([float(len(r["prompt"])) for r in records], dtype=np.float64)
    bt_cnts = np.array([float(len(_BACKTRACK_RE.findall("\n\n".join(r["steps"])))) for r in records], dtype=np.float64)
    return {
        "n_traces": len(records),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "auroc_num_tokens_shortcut": round(float(binary_auroc(y, toks)), 4),
        "auroc_num_steps_shortcut": round(float(binary_auroc(y, steps)), 4),
        "auroc_prompt_chars_shortcut": round(float(binary_auroc(y, p_lens)), 4),
        "auroc_backtrack_cues_shortcut": round(float(binary_auroc(y, bt_cnts)), 4),
        "pos_backtrack_cues_median": float(np.median(bt_cnts[y == 1])) if np.any(y == 1) else 0.0,
        "neg_backtrack_cues_median": float(np.median(bt_cnts[y == 0])) if np.any(y == 0) else 0.0,
        "pos_tokens": _pcts(toks[y == 1].tolist()),
        "neg_tokens": _pcts(toks[y == 0].tolist()),
        "pos_steps": _pcts(steps[y == 1].tolist()),
        "neg_steps": _pcts(steps[y == 0].tolist()),
        "pos_sources": dict(Counter(f"{r['corpus']}:{r['source']}" for r in records if r["outcome_y"] == 1)),
        "neg_sources": dict(Counter(f"{r['corpus']}:{r['source']}" for r in records if r["outcome_y"] == 0)),
        "pair_types": dict(Counter(r["pair_type"] for r in records if r["outcome_y"] == 1)),
    }


def _make_smoke_data(n_mixed: int = 12, n_disj: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    mixed, df, dp = [], [], []
    for i in range(n_mixed):
        a, b = 10 + i, 20 + i
        s = a + b
        q = f"Compute the exact value of ({a} + {b})^2."
        p_steps = [
            f"Let's carefully compute {a} + {b}.",
            f"First, {a} + {b} = {s}.",
            f"Wait, let me double-check: {a} + {b} is indeed {s}.",
            f"Squaring {s} gives {s * s}.",
            f"**Final Answer**\n\\boxed{{{s * s}}}",
        ]
        f_steps = [
            f"Let's compute {a} + {b}.",
            f"We get {a} + {b} = {s + 2}.",
            f"Wait, let me proceed with {s + 2}.",
            f"Squaring {s + 2} gives {(s + 2) ** 2}.",
            f"**Final Answer**\n\\boxed{{{(s + 2) ** 2}}}",
        ]
        qh = hashlib.sha256(normalize_question(q).encode()).hexdigest()
        mixed.append(
            {
                "task_id": f"openr1_{qh[:16]}",
                "qh": qh,
                "corpus": "openr1",
                "source": "olympiads",
                "prompt": q,
                "gold": str(s * s),
                "pass": {"gen_index": 0, "steps": p_steps, "boxed_answer": str(s * s)},
                "fail": {"gen_index": 1, "steps": f_steps, "boxed_answer": str((s + 2) ** 2)},
            }
        )
    for i in range(n_disj):
        a, b = 50 + i, 70 + i
        qf = f"Find the product of {a} and {b} plus 1."
        qp = f"Find the product of {a + 100} and {b + 100} plus 1."
        qhf = hashlib.sha256(normalize_question(qf).encode()).hexdigest()
        qhp = hashlib.sha256(normalize_question(qp).encode()).hexdigest()
        df.append(
            {
                "task_id": f"openr1_{qhf[:16]}",
                "qh": qhf,
                "corpus": "openr1",
                "source": "olympiads",
                "prompt": qf,
                "gold": str(a * b + 1),
                "gen_index": 0,
                "steps": [
                    f"Let's multiply {a} and {b}.",
                    f"We compute {a} * {b} = {a * b + 10}.",
                    f"Wait, adding 1 gives {a * b + 11}.",
                    f"**Final Answer**\n\\boxed{{{a * b + 11}}}",
                ],
                "boxed_answer": str(a * b + 11),
            }
        )
        dp.append(
            {
                "task_id": f"openr1_{qhp[:16]}",
                "qh": qhp,
                "corpus": "openr1",
                "source": "olympiads",
                "prompt": qp,
                "gold": str((a + 100) * (b + 100) + 1),
                "gen_index": 0,
                "steps": [
                    f"Let's multiply {a + 100} and {b + 100}.",
                    f"We compute {(a + 100) * (b + 100)}.",
                    f"Wait, let me verify: adding 1 gives {(a + 100) * (b + 100) + 1}.",
                    f"**Final Answer**\n\\boxed{{{(a + 100) * (b + 100) + 1}}}",
                ],
                "boxed_answer": str((a + 100) * (b + 100) + 1),
            }
        )
    return mixed, df, dp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _get_setup(kind: str, target_id: str | None = None) -> dict[str, Any]:
        node = cfg["setup"][kind]
        if isinstance(node, list):
            for entry in node:
                if target_id is None or entry.get("id") == target_id:
                    return entry["content"]
            raise KeyError(f"Setup {kind}/{target_id} not found")
        return node["content"] if "content" in node else node

    db_cfg = _get_setup("dataset", "deltabench_v1")
    ds_cfg = _get_setup("dataset", "openr1_math_cert_12k_v2")
    model_cfg = _get_setup("model")
    params = cfg["params"]

    train_out = out_dir / "openr1_math_cert_12k_train.jsonl"
    val_out = out_dir / "openr1_math_cert_12k_val.jsonl"
    summary_json = out_dir / "curation_summary.json"
    summary_md = out_dir / "summary.md"
    done_marker = out_dir / ".curate_v2.done"

    if done_marker.exists() and train_out.exists() and val_out.exists() and summary_json.exists():
        print("[data_curation_openr1_math_v2] Outputs already on disk; skipping.")
        return

    tokenizer = load_tokenizer_offline_safe(model_cfg)
    raw_db_records = parse_deltabench_csv(db_cfg["raw_csv"])
    db_contam = ContaminationIndex([r["prompt"] for r in raw_db_records], ngram_n=int(params.get("dedup_ngram_n", 13)))

    min_tokens = 16 if args.smoke else int(ds_cfg.get("min_tokens", 128))
    max_tokens = int(ds_cfg.get("max_tokens", 12288))
    min_steps = int(ds_cfg.get("min_steps", 4))
    max_tok_diff = int(ds_cfg.get("disjoint_max_tok_diff", 350))
    max_step_diff = int(ds_cfg.get("disjoint_max_step_diff", 15))
    seed = int(ds_cfg.get("seed", 20261215))
    n_train_pairs = int(params.get("smoke_train_pairs", 10)) if args.smoke else int(ds_cfg["num_train_pairs"])
    n_val_pairs = int(params.get("smoke_val_pairs", 4)) if args.smoke else int(ds_cfg["num_val_pairs"])
    n_workers = min(4, int(params.get("num_workers", 4)))

    scan_stats = Counter()
    if args.smoke:
        o1_mixed_raw, o1_df_raw, o1_dp_raw = _make_smoke_data(n_mixed=n_val_pairs + n_train_pairs // 2 + 2, n_disj=n_train_pairs)
    else:
        o1_files = sorted(str(p) for p in Path(ds_cfg["openr1_parquet_dir"]).glob("*.parquet"))
        if not o1_files:
            raise FileNotFoundError(f"No OpenR1 parquets under {ds_cfg['openr1_parquet_dir']}")
        o1_mixed_raw, o1_df_raw, o1_dp_raw = [], [], []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res in tqdm(
                ex.map(_scan_openr1_shard, [(f, min_steps, max_tokens * 5) for f in o1_files]),
                total=len(o1_files),
                desc=f"Scanning OpenR1-Math-220k (20 shards, {n_workers} workers)",
            ):
                scan_stats.update(res["stats"])
                o1_mixed_raw.extend(res["mixed"])
                o1_df_raw.extend(res["disj_fail"])
                o1_dp_raw.extend(res["disj_pass"])

    # Deduplicate against DeltaBench + exact-hash uniqueness
    contam_drops = Counter()
    seen_qh: set[str] = set()

    def filter_dedup_list(items: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
        kept = []
        for it in items:
            qh = it["qh"]
            if qh in seen_qh:
                contam_drops[f"{tag}_dup_qh"] += 1
                continue
            hit = db_contam.check(it["prompt"])
            if hit is not None:
                contam_drops[f"{tag}_deltabench_{hit}"] += 1
                continue
            seen_qh.add(qh)
            kept.append(it)
        return kept

    o1_mixed = filter_dedup_list(o1_mixed_raw, "o1_mixed")
    o1_df = filter_dedup_list(o1_df_raw, "o1_df")
    o1_dp = filter_dedup_list(o1_dp_raw, "o1_dp")

    # Tokenize OpenR1 mixed candidates; if pass > max_tokens but fail <= max_tokens, salvage fail into o1_df!
    o1_mixed_ok: list[dict[str, Any]] = []
    if o1_mixed:
        p_lens = batch_token_lengths(tokenizer, [(x["prompt"], x["pass"]["steps"]) for x in o1_mixed])
        f_lens = batch_token_lengths(tokenizer, [(x["prompt"], x["fail"]["steps"]) for x in o1_mixed])
        for x, pl, fl in zip(o1_mixed, p_lens, f_lens):
            p_ok = min_tokens <= pl <= max_tokens
            f_ok = min_tokens <= fl <= max_tokens
            if p_ok and f_ok:
                x["pass"]["num_tokens"] = pl
                x["pass"]["num_steps"] = len(x["pass"]["steps"])
                x["fail"]["num_tokens"] = fl
                x["fail"]["num_steps"] = len(x["fail"]["steps"])
                o1_mixed_ok.append(x)
            elif f_ok:
                o1_df.append(
                    {
                        "task_id": x["task_id"],
                        "qh": x["qh"],
                        "corpus": x["corpus"],
                        "source": x["source"],
                        "prompt": x["prompt"],
                        "gold": x["gold"],
                        "gen_index": x["fail"]["gen_index"],
                        "steps": x["fail"]["steps"],
                        "boxed_answer": x["fail"]["boxed_answer"],
                        "num_tokens": fl,
                        "num_steps": len(x["fail"]["steps"]),
                    }
                )
    o1_mixed = o1_mixed_ok

    if len(o1_mixed) < n_val_pairs:
        raise RuntimeError(f"Only {len(o1_mixed)} clean OpenR1 mixed pairs available, need >= {n_val_pairs} for val")

    rng = random.Random(seed)
    rng.shuffle(o1_mixed)
    val_mixed = o1_mixed[:n_val_pairs]
    train_mixed = o1_mixed[n_val_pairs:]

    # Strict 13-gram val overlap guard
    val_contam = ContaminationIndex([x["prompt"] for x in val_mixed], ngram_n=int(params.get("dedup_ngram_n", 13)))

    def drop_val_overlap(items: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
        out = []
        for it in items:
            if val_contam.check(it["prompt"]) is not None:
                contam_drops[f"{tag}_val_overlap"] += 1
                continue
            out.append(it)
        return out

    train_mixed = drop_val_overlap(train_mixed, "train_mixed")
    o1_df = drop_val_overlap(o1_df, "o1_df")
    o1_dp = drop_val_overlap(o1_dp, "o1_dp")

    def tokenize_filter_single(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        need_tok = [x for x in items if "num_tokens" not in x]
        already = [x for x in items if "num_tokens" in x and min_tokens <= x["num_tokens"] <= max_tokens]
        if need_tok:
            lens = batch_token_lengths(tokenizer, [(x["prompt"], x["steps"]) for x in need_tok])
            for x, L in zip(need_tok, lens):
                if min_tokens <= L <= max_tokens:
                    x["num_tokens"] = L
                    x["num_steps"] = len(x["steps"])
                    already.append(x)
        return already

    o1_df = tokenize_filter_single(o1_df)

    # Cap pass pool per source (20x fail count) before tokenizing so tokenization stays lightweight
    need = Counter(x["source"] for x in o1_df)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in o1_dp:
        if need.get(p["source"], 0) > 0:
            by_src[p["source"]].append(p)
    o1_dp_sub = []
    for src, plist in sorted(by_src.items()):
        rng.shuffle(plist)
        o1_dp_sub.extend(plist[: max(300, need[src] * 20)])
    o1_dp = tokenize_filter_single(o1_dp_sub)

    o1_disj_pairs = match_disjoint_pairs_exact(
        o1_df, o1_dp, max_tok_diff=max_tok_diff, max_step_diff=max_step_diff, seed=seed
    )

    def pack_mixed_pair(pair_id: str, split: str, m: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        base = {
            "pair_id": pair_id,
            "pair_type": "mixed",
            "split": split,
            "corpus": m["corpus"],
            "source": m["source"],
            "task_id": m["task_id"],
            "prompt": m["prompt"],
            "gold_answer": m["gold"],
        }
        p_rec = {
            **base,
            "id": f"{pair_id}__y1",
            "outcome_y": 1,
            "gen_index": m["pass"]["gen_index"],
            "steps": m["pass"]["steps"],
            "num_steps": m["pass"]["num_steps"],
            "num_tokens": m["pass"]["num_tokens"],
            "boxed_answer": m["pass"]["boxed_answer"],
        }
        f_rec = {
            **base,
            "id": f"{pair_id}__y0",
            "outcome_y": 0,
            "gen_index": m["fail"]["gen_index"],
            "steps": m["fail"]["steps"],
            "num_steps": m["fail"]["num_steps"],
            "num_tokens": m["fail"]["num_tokens"],
            "boxed_answer": m["fail"]["boxed_answer"],
        }
        return p_rec, f_rec

    def pack_disjoint_pair(pair_id: str, split: str, p: dict[str, Any], f: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        p_rec = {
            "id": f"{pair_id}__y1",
            "pair_id": pair_id,
            "pair_type": "disjoint",
            "split": split,
            "corpus": p["corpus"],
            "source": p["source"],
            "task_id": p["task_id"],
            "prompt": p["prompt"],
            "gold_answer": p["gold"],
            "outcome_y": 1,
            "gen_index": p["gen_index"],
            "steps": p["steps"],
            "num_steps": p["num_steps"],
            "num_tokens": p["num_tokens"],
            "boxed_answer": p["boxed_answer"],
        }
        f_rec = {
            "id": f"{pair_id}__y0",
            "pair_id": pair_id,
            "pair_type": "disjoint",
            "split": split,
            "corpus": f["corpus"],
            "source": f["source"],
            "task_id": f["task_id"],
            "prompt": f["prompt"],
            "gold_answer": f["gold"],
            "outcome_y": 0,
            "gen_index": f["gen_index"],
            "steps": f["steps"],
            "num_steps": f["num_steps"],
            "num_tokens": f["num_tokens"],
            "boxed_answer": f["boxed_answer"],
        }
        return p_rec, f_rec

    rng.shuffle(o1_disj_pairs)
    train_pair_tuples: list[tuple[dict[str, Any], dict[str, Any]]] = []
    idx = 0
    for m in train_mixed:
        if len(train_pair_tuples) >= n_train_pairs:
            break
        train_pair_tuples.append(pack_mixed_pair(f"tr_{idx:05d}", "train", m))
        idx += 1
    for p, f in o1_disj_pairs:
        if len(train_pair_tuples) >= n_train_pairs:
            break
        train_pair_tuples.append(pack_disjoint_pair(f"tr_{idx:05d}", "train", p, f))
        idx += 1

    if len(train_pair_tuples) < n_train_pairs:
        raise RuntimeError(
            f"Only assembled {len(train_pair_tuples)} certified-gold train pairs "
            f"(mixed={len(train_mixed)}, o1_disj={len(o1_disj_pairs)}), needed {n_train_pairs}."
        )

    rng.shuffle(train_pair_tuples)
    val_pair_tuples = [pack_mixed_pair(f"va_{i:04d}", "val", m) for i, m in enumerate(val_mixed)]

    train_recs = [rec for pair in train_pair_tuples for rec in pair]
    val_recs = [rec for pair in val_pair_tuples for rec in pair]

    assert len(train_recs) == 2 * n_train_pairs
    assert len(val_recs) == 2 * n_val_pairs
    assert len({r["id"] for r in train_recs}) == len(train_recs)
    assert len({r["id"] for r in val_recs}) == len(val_recs)
    assert len({r["pair_id"] for r in train_recs}) == n_train_pairs
    assert len({r["pair_id"] for r in val_recs}) == n_val_pairs
    assert not ({r["task_id"] for r in train_recs} & {r["task_id"] for r in val_recs})

    save_jsonl(train_recs, train_out)
    save_jsonl(val_recs, val_out)

    train_audit = _audit_split_shortcuts(train_recs)
    val_audit = _audit_split_shortcuts(val_recs)
    assert train_audit["pos_sources"] == train_audit["neg_sources"], "Source mismatch between y=1 and y=0 in train!"
    assert val_audit["pos_sources"] == val_audit["neg_sources"], "Source mismatch between y=1 and y=0 in val!"

    report = {
        "smoke": bool(args.smoke),
        "trace_mode": "think_only",
        "gold_certified_only": True,
        "pool_yields": {
            "openr1_mixed_after_len": len(o1_mixed),
            "openr1_train_mixed_avail": len(train_mixed),
            "openr1_disj_fail_after_len": len(o1_df),
            "openr1_disj_matched": len(o1_disj_pairs),
        },
        "scan_stats": dict(scan_stats),
        "contam_and_dedup_drops": dict(contam_drops),
        "train": train_audit,
        "val": val_audit,
    }
    summary_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# C008 Data Curation v2 Summary (`OpenR1-Math-220k` 100% Certified-Gold Clean Think-Only 12k Long-CoT)",
        "",
        f"- Mode: `{'SMOKE' if args.smoke else 'FULL'}` | Trace format: `think_only` (0 `<think>`/`</think>` tags, no post-`</think>` summary, `<= {max_tokens}` tok)",
        f"- Gold certification: `100%` of train & val problems have `any(correctness_math_verify == True)` on `OpenR1-Math-220k` (zero uncertified broken-gold pools)",
        f"- Train: `{train_audit['n_traces']}` traces (`{n_train_pairs}` pairs: `{train_audit['pair_types']}`)",
        f"- Val: `{val_audit['n_traces']}` traces (`{n_val_pairs}` pure Mixed OpenR1-Math pairs, zero task or 13-gram overlap with train)",
        f"- Train `y=1` tokens: p50={train_audit['pos_tokens']['p50']:.0f}, p90={train_audit['pos_tokens']['p90']:.0f}, mean={train_audit['pos_tokens']['mean']:.1f} | steps p50={train_audit['pos_steps']['p50']:.0f}, mean={train_audit['pos_steps']['mean']:.1f}",
        f"- Train `y=0` tokens: p50={train_audit['neg_tokens']['p50']:.0f}, p90={train_audit['neg_tokens']['p90']:.0f}, mean={train_audit['neg_tokens']['mean']:.1f} | steps p50={train_audit['neg_steps']['p50']:.0f}, mean={train_audit['neg_steps']['mean']:.1f}",
        f"- Anti-shortcut AUROCs (train, ideal = 0.500): tokens={train_audit['auroc_num_tokens_shortcut']:.4f}, steps={train_audit['auroc_num_steps_shortcut']:.4f}, prompt_chars={train_audit['auroc_prompt_chars_shortcut']:.4f}, backtrack_cues={train_audit['auroc_backtrack_cues_shortcut']:.4f}",
        f"- Backtracking cues median (train): `y=1`={train_audit['pos_backtrack_cues_median']:.0f} vs `y=0`={train_audit['neg_backtrack_cues_median']:.0f}",
        f"- Source symmetry (`pos_sources == neg_sources`): exact match (`{train_audit['pos_sources']}`)",
        f"- Pool yields available: OpenR1 mixed={len(o1_mixed)}, OpenR1 disj matched={len(o1_disj_pairs)}",
        f"- Contamination / dedup drops: `{dict(contam_drops)}`",
    ]
    summary_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    done_marker.write_text("ok\n", encoding="utf-8")
    print(summary_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
