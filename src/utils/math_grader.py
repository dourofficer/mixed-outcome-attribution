"""Upgraded automatic math answer grader and task-type filter for clean ActPRM processing.

Uses only prompt, steps, and metadata.gold_answer (zero step labels).
"""

from __future__ import annotations

import math
import re
from typing import Iterable

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

# Known mathematical constants/functions preserved as sympy objects; single letters become symbols.
_SYMPY_LOCALS: dict[str, object] = {
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "I": sp.I,
    "oo": sp.oo,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "ln": sp.log,
    "log": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "factorial": sp.factorial,
}

_MCQ_GOLD_RE = re.compile(
    r"^(?:\(?[A-E]\)?(?:\s*[:.\)]\s*.*)?|\\text\{\(?[A-E]\)?\s*[:.\)]?.*\}|[A-E]\s*,\s*[A-E](?:\s*,\s*[A-E])*)$",
    re.IGNORECASE,
)
_MCQ_SINGLE_LETTER_RE = re.compile(r"^\(?([A-E])\)?\.?$", re.IGNORECASE)
_MCQ_PREFIX_RE = re.compile(r"^\(?[A-E]\)?\s*[:\)]\s+\S", re.IGNORECASE)
_MCQ_PROMPT_RE = re.compile(
    r"(?:^|\n)\s*(?:\(?A\)?[.):]|\*\*A\*\*)\s+.+(?:\n|\s+)(?:\(?B\)?[.):]|\*\*B\*\*)\s+.+(?:\n|\s+)(?:\(?C\)?[.):]|\*\*C\*\*)\s+",
    re.MULTILINE,
)
_BOOL_GOLD_RE = re.compile(
    r"^(?:yes|no|true|false|both|neither|correct|incorrect|always|never|sometimes|possible|impossible|exists|does\s+not\s+exist)$",
    re.IGNORECASE,
)
_UNIT_WORDS = (
    "meters", "meter", "metres", "metre", "cm", "mm", "km", "miles", "mile", "feet", "foot", "ft",
    "inches", "inch", "in", "yards", "yard", "seconds", "second", "sec", "minutes", "minute", "min",
    "hours", "hour", "hrs", "hr", "days", "day", "years", "year", "dollars", "dollar", "cents", "cent",
    "yuan", "grams", "gram", "kg", "lbs", "pounds", "pound", "liters", "liter", "litres", "litre",
    "degrees", "degree", "deg", "radians", "radian", "rad", "units", "unit", "squareunits", "cubicunits",
    "students", "people", "ways", "times", "balls", "apples", "books", "points", "solutions",
)
_UNIT_TAIL_RE = re.compile(
    r"(?:\\text\{([^}]*)\}|\\mathrm\{([^}]*)\}|\\operatorname\{([^}]*)\})\s*$",
    re.IGNORECASE,
)
_PROSE_WORD_RE = re.compile(r"[a-zA-Z]{3,}")
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")


def extract_boxed(text: str) -> str | None:
    """Extract content of the last \\boxed{...} with balanced brace matching."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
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
    return "".join(out).strip() if depth == 0 else None


def extract_boxed_from_steps(steps: Iterable[str], last_n: int = 2) -> str | None:
    step_list = list(steps)
    return extract_boxed("\n".join(step_list[-last_n:]))


def _strip_outer_wrappers(s: str) -> str:
    s = s.strip()
    # Unwrap outer $...$, \(...\), \[...\], \boxed{...}
    for _ in range(4):
        prev = s
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            s = s[2:-2].strip()
        elif s.startswith("$") and s.endswith("$") and len(s) > 2:
            s = s[1:-1].strip()
        elif s.startswith("\\(") and s.endswith("\\)") and len(s) > 4:
            s = s[2:-2].strip()
        elif s.startswith("\\[") and s.endswith("\\]") and len(s) > 4:
            s = s[2:-2].strip()
        m = re.fullmatch(r"\\boxed\{(.+)\}", s, flags=re.DOTALL)
        if m:
            s = m.group(1).strip()
        if s == prev:
            break
    return s


def _unwrap_text_cmd(s: str) -> str:
    for cmd in ("\\text", "\\textrm", "\\mathrm", "\\textbf", "\\mathbf", "\\mbox", "\\operatorname"):
        s = re.sub(re.escape(cmd) + r"\{([^{}]*)\}", r"\1", s)
    return s


def is_mcq_or_boolean_task(prompt: str, gold_answer: str) -> str | None:
    """Return rejection reason if task is multiple-choice or yes/no/true/false, else None."""
    g = _strip_outer_wrappers(str(gold_answer or "")).strip()
    g_plain = _unwrap_text_cmd(g).strip().rstrip(".")
    if _BOOL_GOLD_RE.fullmatch(g_plain):
        return "boolean_answer"
    if _MCQ_SINGLE_LETTER_RE.fullmatch(g_plain):
        # Single letter A-E: MCQ if prompt has options or if uppercase A-E option letter
        if _MCQ_PROMPT_RE.search(prompt) or g_plain.strip("().") in ("A", "B", "C", "D", "E"):
            return "mcq_answer"
    if _MCQ_PREFIX_RE.match(g_plain):
        return "mcq_prefix_answer"
    if _MCQ_PROMPT_RE.search(prompt):
        return "mcq_prompt"
    return None


def is_ungradeable_gold(gold_answer: str, max_chars: int = 120) -> str | None:
    """Return rejection reason if gold_answer is a long text proof, multi-part array, or ungradeable prose."""
    raw = str(gold_answer or "").strip()
    if not raw:
        return "empty_gold"
    if len(raw) > max_chars:
        return "long_gold"
    if any(tok in raw for tok in ("\\begin{array}", "\\begin{tabular}", "\\begin{align", "\\begin{cases}", "\\\\")):
        if "\\begin{pmatrix}" not in raw and "\\begin{bmatrix}" not in raw:
            return "multiline_or_array_gold"
    # Strip LaTeX commands and check remaining English prose word count
    no_cmd = _LATEX_CMD_RE.sub(" ", raw)
    words = [
        w for w in _PROSE_WORD_RE.findall(no_cmd)
        if w.lower() not in {"and", "or", "for", "all", "sin", "cos", "tan", "cot", "sec", "csc", "log", "exp", "mod", "inf", "sup", "max", "min", "gcd", "lcm", "deg", "rad", "pi"}
        and w.lower() not in _UNIT_WORDS
    ]
    if len(words) >= 4:
        return "prose_proof_gold"
    return None


def _strip_leading_lhs(s: str) -> str:
    """Strip simple variable assignment prefixes like 'x = 50', 'a_n = ...', "f'(x_0) = 6"."""
    if "=" not in s:
        return s
    # Only strip when there is a single '=' (not an equation answer like 'y = 2x + 1' where RHS has x unless LHS is a bare symbol/indexed symbol)
    parts = s.split("=")
    if len(parts) != 2:
        return s
    lhs, rhs = parts[0].strip(), parts[1].strip()
    if not rhs:
        return s
    # Strip if LHS is short identifier/expression like x, a, a_n, f'(x_0), \overrightarrow{OR}\cdot\overrightarrow{OM}
    # and RHS does not look like a relation
    if len(lhs) <= 45 and not re.search(r"[<>]", rhs):
        # Keep equation answers like y = 2x + 1 ONLY when both LHS and RHS are variables? Actually stripping 'y=' on both pred and gold makes both '2x+1' consistently!
        if re.fullmatch(r"[a-zA-Z\\_{}'()\s^0-9]+", lhs):
            return rhs
    return s


def norm_latex_v2(s: str | None) -> str:
    """Canonical normalization for math answers (LaTeX + spacing + units + outer wrappers)."""
    if not s:
        return ""
    s = _strip_outer_wrappers(str(s))
    s = s.replace("\n", " ").strip()
    # Strip trailing currency or unit \text{...}
    s = re.sub(r"^\\\$\s*", "", s)
    s = re.sub(r"^\$\s*", "", s)
    m_unit = _UNIT_TAIL_RE.search(s)
    if m_unit:
        txt = (m_unit.group(1) or m_unit.group(2) or m_unit.group(3) or "").strip().lower().replace(" ", "")
        if txt in _UNIT_WORDS:
            s = s[: m_unit.start()].strip()
    s = _strip_leading_lhs(s)
    # Standardize LaTeX commands
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\bigl", "").replace("\\bigr", "").replace("\\Bigl", "").replace("\\Bigr", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\leqslant", "\\le").replace("\\leq", "\\le")
    s = s.replace("\\geqslant", "\\ge").replace("\\geq", "\\ge")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\div", "/")
    s = s.replace("+\\infty", "\\infty")
    s = s.replace("\\$", "")
    s = s.replace("\\%", "%")
    s = re.sub(r"\^\{\\circ\}|\^\\circ", "", s)
    s = _unwrap_text_cmd(s)
    # Remove trailing plain unit words if preceded by a digit/brace
    for u in _UNIT_WORDS:
        s = re.sub(rf"(?<=[0-9}}\)])\s*{re.escape(u)}\.?$", "", s, flags=re.IGNORECASE)
    # Remove thousands commas inside integers like 1,000 -> 1000 (not tuples like (1, 2))
    if "(" not in s and "[" not in s and "{" not in s:
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Standardize 'and'/'or' between intervals to \cup where appropriate
    s = re.sub(r"\s+(?:and|or)\s+", ",", s, flags=re.IGNORECASE)
    s = re.sub(r"\^\{([0-9a-zA-Z\-+]+)\}", r"^\1", s)
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\quad", "").replace("\\qquad", "")
    s = s.replace(" ", "")
    s = s.rstrip(".")
    return s


def _latex_to_python_expr(s: str) -> str | None:
    """Convert normalized LaTeX math expression into a sympy-parseable string."""
    if not s or len(s) > 120:
        return None
    cur = s
    # Handle percentage like 25% -> (25/100)
    cur = re.sub(r"([0-9]+(?:\.[0-9]+)?)%", r"((\1)/100)", cur)
    # Handle mixed numbers like 3\frac{1}{4} -> (3+((1)/(4)))
    cur = re.sub(r"(\d+)\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1+((\2)/(\3)))", cur)
    # Iteratively expand innermost \sqrt[n]{...}, \sqrt{...}, and \frac{...}{...} (handles arbitrary nesting)
    frac_pat = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    sqrt_pat = re.compile(r"\\sqrt\{([^{}]+)\}")
    nth_sqrt_pat = re.compile(r"\\sqrt\[([^{}\]]+)\]\{([^{}]+)\}")
    for _ in range(8):
        prev = cur
        cur = nth_sqrt_pat.sub(r"((\2)**(1/(\1)))", cur)
        cur = sqrt_pat.sub(r"sqrt(\1)", cur)
        cur = frac_pat.sub(r"((\1)/(\2))", cur)
        if cur == prev:
            break
    # Handle shorthand \frac12 -> ((1)/(2)) and \sqrt2 -> sqrt(2)
    cur = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"((\1)/(\2))", cur)
    cur = re.sub(r"\\sqrt([0-9a-zA-Z])", r"sqrt(\1)", cur)
    # Replace standard LaTeX symbols/functions
    replacements = [
        ("\\pi", "pi"),
        ("\\infty", "oo"),
        ("\\sin", "sin"),
        ("\\cos", "cos"),
        ("\\tan", "tan"),
        ("\\cot", "cot"),
        ("\\sec", "sec"),
        ("\\csc", "csc"),
        ("\\arcsin", "asin"),
        ("\\arccos", "acos"),
        ("\\arctan", "atan"),
        ("\\ln", "ln"),
        ("\\log", "log"),
        ("\\exp", "exp"),
        ("\\{", "("),
        ("\\}", ")"),
        ("{", "("),
        ("}", ")"),
    ]
    for old, new in replacements:
        cur = cur.replace(old, new)
    # Reject leftover backslashes (unsupported LaTeX commands like \cup, \in, \pm, etc.)
    if "\\" in cur:
        return None
    # Reject inequalities/equations/commas (handled at outer level)
    if any(ch in cur for ch in ("<", ">", "=", ",", ";", ":", "[", "]")):
        return None
    # Replace |expr| with Abs(expr) only for simple non-nested pairs
    if "|" in cur:
        if cur.count("|") % 2 != 0:
            return None
        cur = re.sub(r"\|([^|]+)\|", r"Abs(\1)", cur)
    # Guard against huge exponents or factorials that could hang sympy evaluation/expansion
    if "!" in cur:
        return None
    for m_exp in re.finditer(r"(?:\^|\*\*)\s*\(?\s*([0-9]+)", cur):
        if int(m_exp.group(1)) > 20:
            return None
    if cur.count("(") > 16 or cur.count("^") + cur.count("**") > 6:
        return None
    return cur


def parse_latex_to_sympy(s: str) -> sp.Expr | None:
    """Safely parse a normalized LaTeX string into a SymPy expression."""
    py = _latex_to_python_expr(s)
    if not py:
        return None
    # Only allow safe mathematical characters
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/^().]+", py):
        return None
    # Reject multi-letter identifiers that are not known math constants/functions (prevents prose parsing as symbols)
    for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", py):
        if len(tok) > 1 and tok not in _SYMPY_LOCALS and not re.fullmatch(r"[a-zA-Z]_[0-9a-zA-Z]+", tok):
            if len(tok) >= 4:
                return None
    try:
        expr = parse_expr(py, local_dict=_SYMPY_LOCALS, transformations=_TRANSFORMS, evaluate=True)
        if isinstance(expr, sp.Basic):
            if expr.count_ops() > 80:
                return None
            return expr
        return None
    except Exception:
        return None


def _sympy_equal(ea: sp.Expr, eb: sp.Expr, tol: float = 1e-6) -> bool:
    try:
        if ea == eb:
            return True
        diff = ea - eb
        if diff == 0:
            return True
        # Fast numeric check if free of symbols
        syms = sorted(diff.free_symbols, key=lambda x: x.name)
        if not syms:
            try:
                va = complex(ea.evalf(15))
                vb = complex(eb.evalf(15))
                if math.isfinite(va.real) and math.isfinite(va.imag) and math.isfinite(vb.real) and math.isfinite(vb.imag):
                    return abs(va - vb) <= tol * max(1.0, abs(vb))
            except Exception:
                pass
            return False
        # Fast algebraic expand ONLY on small expressions
        if diff.count_ops() <= 25:
            if sp.expand(diff) == 0:
                return True
        # Fast numerical probing at 3 deterministic irrational-like points (avoids slow sp.simplify hangs)
        probes = (1.3719, 2.7183, 0.61803)
        matched = 0
        for p_idx, base in enumerate(probes):
            subs = {s: base + 0.173 * (i + 1) + 0.031 * p_idx for i, s in enumerate(syms)}
            try:
                va = complex(ea.evalf(15, subs=subs))
                vb = complex(eb.evalf(15, subs=subs))
                if not (math.isfinite(va.real) and math.isfinite(va.imag) and math.isfinite(vb.real) and math.isfinite(vb.imag)):
                    return False
                if abs(va - vb) > tol * max(1.0, abs(vb)):
                    return False
                matched += 1
            except Exception:
                return False
        return matched == len(probes)
    except Exception:
        return False


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p for p in parts if p]


def _match_single(a: str, b: str) -> bool:
    if a == b:
        return True
    # Tuple / ordered pair: (x1, x2) vs (y1, y2)
    if a.startswith("(") and a.endswith(")") and b.startswith("(") and b.endswith(")"):
        pa = _split_top_level(a[1:-1], ",")
        pb = _split_top_level(b[1:-1], ",")
        if len(pa) > 1 and len(pa) == len(pb):
            return all(_match_single(x, y) for x, y in zip(pa, pb))
    # Set: \{x1, x2\} vs \{y1, y2\}
    if a.startswith("\\{") and a.endswith("\\}") and b.startswith("\\{") and b.endswith("\\}"):
        pa = _split_top_level(a[2:-2], ",")
        pb = _split_top_level(b[2:-2], ",")
        if len(pa) == len(pb) and len(pa) <= 8:
            used = [False] * len(pb)
            for x in pa:
                hit = False
                for j, y in enumerate(pb):
                    if not used[j] and _match_single(x, y):
                        used[j] = True
                        hit = True
                        break
                if not hit:
                    return False
            return True
    ea, eb = parse_latex_to_sympy(a), parse_latex_to_sympy(b)
    if ea is not None and eb is not None:
        return _sympy_equal(ea, eb)
    return False


def answers_match_v2(pred: str | None, gold: str | None) -> bool:
    """Upgraded symbolic + LaTeX answer equivalence check."""
    a, b = norm_latex_v2(pred), norm_latex_v2(gold)
    if not a or not b:
        return False
    if a == b:
        return True
    # Normalize union separator '\cup' vs ',' for multi-interval answers
    a_u = a.replace("\\cup", ",")
    b_u = b.replace("\\cup", ",")
    if a_u == b_u:
        return True
    # Top-level comma-separated multi-item answers (unordered match, e.g., roots or tuple lists)
    pa = _split_top_level(a_u, ",")
    pb = _split_top_level(b_u, ",")
    if len(pa) > 1 and len(pa) == len(pb) and len(pa) <= 8:
        used = [False] * len(pb)
        ok = True
        for x in pa:
            hit = False
            for j, y in enumerate(pb):
                if not used[j] and _match_single(x, y):
                    used[j] = True
                    hit = True
                    break
            if not hit:
                ok = False
                break
        if ok:
            return True
    return _match_single(a, b)


def is_parseable_gold_expr(gold_answer: str) -> bool:
    """Check whether gold_answer is a clean parseable math value/expression/tuple/interval."""
    g = norm_latex_v2(gold_answer)
    if not g:
        return False
    # Handle union/comma list of intervals or expressions
    parts = _split_top_level(g.replace("\\cup", ","), ",")
    if not parts or len(parts) > 6:
        return False
    for p in parts:
        # Interval like (-\infty, -4] or [1, 5)
        if len(p) >= 5 and p[0] in "([" and p[-1] in ")]" and "," in p[1:-1]:
            sub = _split_top_level(p[1:-1], ",")
            if len(sub) == 2 and all(parse_latex_to_sympy(s) is not None for s in sub):
                continue
            if len(sub) <= 4 and p[0] == "(" and p[-1] == ")" and all(parse_latex_to_sympy(s) is not None for s in sub):
                continue
            return False
        # Set like \{1, 2\}
        if p.startswith("\\{") and p.endswith("\\}"):
            sub = _split_top_level(p[2:-2], ",")
            if sub and len(sub) <= 6 and all(parse_latex_to_sympy(s) is not None for s in sub):
                continue
            return False
        if parse_latex_to_sympy(p) is None:
            return False
    return True
