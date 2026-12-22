"""Deterministic 4-bucket predictability ceiling-slice classifier for Who&When HC (n=58) and TraceElephant M1 (n=90).

Inputs
    attr_root       Path to data/attribution/ holding raw Who&When HC JSONs and TraceElephant M1 metadata.
    eval_ids        Mapping or list of canonical trace IDs (ww_hc_*, traceelephant_m1_gaia_*, traceelephant_m1_ab_*).

Outputs
    load_ceiling_buckets(attr_root)     dict[trace_id, dict(bucket, reason, split)]
    summarize_by_bucket(records, buckets) per-bucket Top-1 / Top-5 / within-1 accuracy breakdown
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


BUCKET_ORDER = (
    "explicit_tool_fail",
    "visible_reasoning_code",
    "hindsight_early_search",
    "visual_ocr_external",
)


def classify_failure_bucket(reason: str, step_text: str = "", prompt: str = "") -> str:
    """Classify a benchmark ground-truth mistake reason into 1 of 4 predictability ceiling buckets."""
    rl = (reason or "").lower()
    sl = (step_text or "").lower()
    pl = (prompt or "").lower()

    # 1. Visual / OCR / audio / video / CAPTCHA / external web/PDF load blocks (severely bounded for text-only MIL)
    if any(
        k in rl
        for k in (
            "ocr",
            "screenshot",
            "image",
            "picture",
            "photo",
            "visual",
            "audio",
            "transcrib",
            "transcription",
            "video",
            "youtube",
            "color",
            "colour",
            "logo",
            "vogue cover",
            "captcha",
            "cloudflare",
            "paywall",
            "403",
            "access denied",
            "rate limit",
            "did not load",
            "not loading",
            "fails to load",
            "failed to load",
            "not displaying properly",
            "did not take effect",
            "does not respond to the action",
            "is empty",
            "instacart's website issues",
        )
    ):
        return "visual_ocr_external"
    if any(k in pl for k in (".png", ".jpg", ".jpeg", ".mp3", ".mp4", "youtube.com")) and any(
        k in sl for k in ("screenshot", ".png", ".jpg", "youtube", "audio", "video")
    ):
        return "visual_ocr_external"

    # 2. Explicit tool / file / package / page-access failure visible in tool output or action status
    if any(
        k in rl
        for k in (
            "404",
            "file not found",
            "installation",
            "module failed",
            "encountered errors",
            "error while processing",
            "failed to open",
            "failed to access",
            "inability to reliably access",
            "unable to access",
            "couldn't select specific dates",
            "did not actually enter",
            "stuck in a loop",
            "repeatedly scrolling",
            "repeatedly instructs",
        )
    ):
        return "explicit_tool_fail"

    # 3. Visible reasoning, code/script bug, calculation, premature guess/replan, wrong entity/date/filter, omission
    if any(
        k in rl
        for k in (
            "code",
            "script",
            "python",
            "calculat",
            "caculation",
            "count",
            "math",
            "equation",
            "density",
            "reasoning",
            "translation",
            "translating",
            "decomposition",
            "integrat",
            "omitted",
            "omitting",
            "excluded",
            "included",
            "including",
            "misread",
            "misinterpret",
            "mistakenly",
            "incorrectly identified",
            "wrongly",
            "made up",
            "guess",
            "hallucinat",
            "assumed",
            "assuming",
            "replan",
            "premature",
            "directly reaches a conclusion",
            "directly gave",
            "directly draw a conclusion",
            "directly decide",
            "finalized the answer",
            "without verifying",
            "not verify",
            "does not verify",
            "not confirm",
            "did not give it a chance",
            "has not yet been fully completed",
            "contacting the offices",
            "comparing annual returns",
            "wrong year",
            "wrong direction",
            "factual errors",
            "current roster",
            "as of august 2023",
            "release 102",
            "wrong pitcher",
            "sorting",
            "converge",
            "unit position",
            "isbn",
            "awnings",
            "gift",
            "villagers",
            "common knowledge",
            "latin root",
            "movie list was complete",
            "only one scientist",
            "instructions",
            "instrcution",
            "instruction",
            "reviewed it, but still gave",
            "prioritizing",
        )
    ):
        return "visible_reasoning_code"

    # 4. Hindsight early search / navigation / query / source choice (looks plausible locally at early step)
    return "hindsight_early_search"


def load_ceiling_buckets(attr_root: Path | str = Path("data/attribution")) -> dict[str, dict[str, str]]:
    """Load deterministic 4-bucket labels for all Who&When HC (58) and TraceElephant M1 (90) traces."""
    root = Path(attr_root)
    out: dict[str, dict[str, str]] = {}

    ww_dir = root / "who_and_when/Who&When/Hand-Crafted"
    if ww_dir.exists():
        for fp in sorted(ww_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
            d = json.loads(fp.read_text(encoding="utf-8"))
            rid = f"ww_hc_{fp.stem}"
            ms = int(d["mistake_step"])
            hist = d.get("history") or []
            st = hist[ms] if 0 <= ms < len(hist) else {}
            reason = str(d.get("mistake_reason") or "")
            bucket = classify_failure_bucket(reason, str(st.get("content") or ""), str(d.get("question") or ""))
            out[rid] = {"bucket": bucket, "reason": reason, "split": "who_and_when_hc"}

    te_root = root / "traceelephant/extracted/data"
    for subdir, sname in [
        ("magentic-runs-gaia", "traceelephant_m1_gaia"),
        ("magentic-runs-assistant-bench", "traceelephant_m1_ab"),
    ]:
        sdir = te_root / subdir
        if not sdir.exists():
            continue
        for rdir in sorted([p for p in sdir.iterdir() if p.is_dir()]):
            meta_p = rdir / "trace_metadata.json"
            if not meta_p.exists():
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            m = re.search(r"\d+", str(meta.get("mistake_step") or ""))
            if not m:
                continue
            rid = f"{sname}_{rdir.name}"
            reason = str(meta.get("mistake_reason") or meta.get("explanation") or meta.get("reason") or "")
            bucket = classify_failure_bucket(reason, "", str(meta.get("task_instruction") or ""))
            out[rid] = {"bucket": bucket, "reason": reason, "split": sname}

    return out


def summarize_by_bucket(
    per_trace_results: list[dict[str, Any]],
    buckets: dict[str, dict[str, str]],
) -> dict[str, dict[str, Any]]:
    """Aggregate exact Top-1, Top-5, and within-1 hit rates per predictability ceiling bucket."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in per_trace_results:
        rid = str(rec["id"])
        b = buckets.get(rid, {}).get("bucket", "unclassified")
        grouped[b].append(rec)

    summary: dict[str, dict[str, Any]] = {}
    for b in list(BUCKET_ORDER) + [k for k in sorted(grouped) if k not in BUCKET_ORDER]:
        items = grouped.get(b, [])
        if not items:
            continue
        n = len(items)
        summary[b] = {
            "n": n,
            "top1": float(sum(int(x["hit_top1"]) for x in items) / n),
            "top1_hits": int(sum(int(x["hit_top1"]) for x in items)),
            "top5": float(sum(int(x["hit_top5"]) for x in items) / n),
            "top5_hits": int(sum(int(x["hit_top5"]) for x in items)),
            "within_1": float(sum(int(x["hit_within1"]) for x in items) / n),
        }
    return summary
