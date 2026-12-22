"""Curate clean, deduplicated OpenR1-Math-220k Mixed 10k Long-CoT split and DeltaBench v1 eval JSONL.

Inputs
    config.resolved.yaml  resolved C008 config naming `deltabench_v1`, `openr1_math_mixed_10k_v1`,
                          and `qwen35_9b_lora_longcot_v1`
    data/deltabench/Deltabench_v1.csv  downloaded DeltaBench v1 raw CSV
    data/openr1_math_220k/             optional local parquet cache of `open-r1/OpenR1-Math-220k` (`default` config)

Outputs
    deltabench_v1_eval.jsonl           standardized DeltaBench v1 evaluation pack (1,236 rows; 24 in smoke)
    openr1_math_mixed_10k_train.jsonl  10,000 balanced mixed-outcome traces (5,000 pass/fail pairs)
    openr1_math_mixed_1k_val.jsonl     1,000 balanced mixed-outcome val traces (500 pass/fail pairs)
    curation_summary.json / summary.md exact filtering, contamination, token-length, and paragraph-count stats
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
from typing import Any, Iterable, Sequence

import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import AutoTokenizer

from src.utils.deltabench_eval import parse_deltabench_csv, save_jsonl
from src.utils.gen_ab_lora import format_and_encode_trace


def normalize_question(text: str) -> str:
    """Normalize problem text for exact and n-gram contamination matching."""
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
    """Exact + 13-gram contamination detector against benchmark questions."""

    def __init__(self, benchmark_questions: Sequence[str], ngram_n: int = 13) -> None:
        self.ngram_n = int(ngram_n)
        self.exact_hashes: set[str] = set()
        self.ngram_set: set[str] = set()
        for q in benchmark_questions:
            norm = normalize_question(q)
            if not norm:
                continue
            self.exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            if len(norm.split()) >= self.ngram_n:
                self.ngram_set.update(extract_word_ngrams(norm, self.ngram_n))

    def check(self, question: str) -> str | None:
        """Return 'exact', 'ngram', or None if clean."""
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


def split_longcot_steps(text: str) -> list[str]:
    """Split a Long-CoT generation on `\\n\\n` into non-empty paragraphs (matching C005)."""
    return [p.strip() for p in str(text or "").split("\n\n") if p.strip()]


def load_tokenizer_offline_safe(model_cfg: dict[str, Any]):
    """Load Qwen3.5-9B tokenizer from configured path or local HuggingFace cache."""
    candidates = [
        model_cfg.get("model_path"),
        model_cfg.get("fallback_hf_id", "Qwen/Qwen3.5-9B"),
    ]
    last_err: Exception | None = None
    for cand in candidates:
        if not cand:
            continue
        p = Path(str(cand))
        try:
            if p.exists():
                return AutoTokenizer.from_pretrained(str(p), use_fast=True, local_files_only=True)
            return AutoTokenizer.from_pretrained(str(cand), use_fast=True, local_files_only=True)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not load local tokenizer from {candidates}: {last_err}")


def classify_openr1_generation(
    *,
    mv_flag: Any,
    llama_flag: Any,
    finish_reason: Any,
    is_complete: Any,
) -> int | None:
    """Apply strict outcome hygiene to a single OpenR1-Math-220k generation.

    Returns:
        1  for clean pass  (`math_verify == True` and not truncated by length)
        0  for clean fail  (`math_verify == False` AND `llama != True` AND not truncated)
        None to reject (false-negative llama disagreement, missing label, or length truncation)
    """
    if finish_reason == "length":
        return None
    if is_complete is False:
        return None
    if mv_flag is True:
        return 1
    if mv_flag is False and llama_flag is not True:
        return 0
    return None


def curate_openr1_pairs(
    row_iter: Iterable[dict[str, Any]],
    *,
    contam_index: ContaminationIndex,
    tokenizer,
    max_tokens: int,
    target_pairs: int,
    min_steps: int = 2,
    seed: int = 20261215,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream OpenR1-Math rows and collect clean, deduplicated mixed pass/fail pairs."""
    rng = random.Random(int(seed))
    stats = Counter()
    sources = Counter()
    pairs: list[dict[str, Any]] = []
    seen_q_hashes: set[str] = set()
    pbar = tqdm(total=target_pairs, desc="Curating OpenR1-Math clean mixed pairs")

    for row in row_iter:
        stats["rows_scanned"] += 1
        problem = str(row.get("problem", "")).strip()
        if not problem:
            stats["skip_empty_problem"] += 1
            continue

        norm_q = normalize_question(problem)
        qh = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
        if qh in seen_q_hashes:
            stats["skip_duplicate_problem"] += 1
            continue

        contam = contam_index.check(problem)
        if contam is not None:
            stats[f"skip_contam_{contam}"] += 1
            continue

        gens = row.get("generations") or []
        cmv = row.get("correctness_math_verify") or []
        cll = row.get("correctness_llama") or []
        frs = row.get("finish_reasons") or []
        irc = row.get("is_reasoning_complete") or []

        n_cand = min(len(gens), len(cmv))
        if n_cand < 2:
            stats["skip_lt2_gens"] += 1
            continue

        # Fast pre-check: classify flags first so we never tokenize non-mixed rows (~85% speedup).
        pass_cands: list[tuple[int, list[str]]] = []
        fail_cands: list[tuple[int, list[str]]] = []
        had_llama_disagree = False
        had_trunc = False

        for gi in range(n_cand):
            mv_f = cmv[gi]
            ll_f = cll[gi] if gi < len(cll) else None
            fr_f = frs[gi] if gi < len(frs) else None
            ic_f = irc[gi] if gi < len(irc) else None

            if mv_f is False and ll_f is True:
                had_llama_disagree = True
                stats["gen_reject_llama_disagree"] += 1
                continue
            if fr_f == "length" or ic_f is False:
                had_trunc = True
                stats["gen_reject_truncated"] += 1
                continue

            y = classify_openr1_generation(
                mv_flag=mv_f,
                llama_flag=ll_f,
                finish_reason=fr_f,
                is_complete=ic_f,
            )
            if y is None:
                stats["gen_reject_other"] += 1
                continue

            steps = split_longcot_steps(gens[gi])
            if len(steps) < min_steps:
                stats["gen_reject_short_steps"] += 1
                continue
            if y == 1:
                pass_cands.append((gi, steps))
            else:
                fail_cands.append((gi, steps))

        if not pass_cands or not fail_cands:
            if had_llama_disagree:
                stats["row_no_pair_with_llama_disagree"] += 1
            elif had_trunc:
                stats["row_no_pair_with_trunc"] += 1
            else:
                stats["row_no_mixed_pair"] += 1
            continue

        # Only tokenize candidates on genuine mixed-outcome rows (fast encode without offset_mapping).
        clean_pass: list[tuple[int, list[str], int]] = []
        clean_fail: list[tuple[int, list[str], int]] = []
        prefix_str = f"Problem:\n{problem}\n\nSolution:\n"
        for y_target, cands, bucket in ((1, pass_cands, clean_pass), (0, fail_cands, clean_fail)):
            for gi, steps in cands:
                full_text = prefix_str + "\n\n".join(steps)
                # Fast character upper-bound guard before tokenizer (8192 tok ~ 28k-36k chars; generous 64k cutoff).
                if len(full_text) > max_tokens * 8:
                    stats["gen_reject_over_max_tokens"] += 1
                    continue
                if hasattr(tokenizer, "encode"):
                    tok_len = len(tokenizer.encode(full_text, add_special_tokens=False)) + 1
                else:
                    tok_len = len(tokenizer(full_text, add_special_tokens=False)["input_ids"]) + 1
                if tok_len > max_tokens:
                    stats["gen_reject_over_max_tokens"] += 1
                    continue
                bucket.append((gi, steps, tok_len))

        if not clean_pass or not clean_fail:
            stats["row_no_mixed_pair_after_len"] += 1
            continue

        seen_q_hashes.add(qh)
        p_choice = rng.choice(clean_pass)
        f_choice = rng.choice(clean_fail)
        task_id = str(row.get("uuid") or f"openr1_{qh[:16]}")
        src = str(row.get("source") or "unknown")
        sources[src] += 1

        pairs.append(
            {
                "task_id": task_id,
                "source": src,
                "prompt": problem,
                "answer": str(row.get("answer") or ""),
                "pass_trace": {
                    "id": f"{task_id}__g{p_choice[0]}_y1",
                    "task_id": task_id,
                    "source": src,
                    "prompt": problem,
                    "steps": p_choice[1],
                    "num_steps": len(p_choice[1]),
                    "num_tokens": p_choice[2],
                    "outcome_y": 1,
                    "gen_index": p_choice[0],
                },
                "fail_trace": {
                    "id": f"{task_id}__g{f_choice[0]}_y0",
                    "task_id": task_id,
                    "source": src,
                    "prompt": problem,
                    "steps": f_choice[1],
                    "num_steps": len(f_choice[1]),
                    "num_tokens": f_choice[2],
                    "outcome_y": 0,
                    "gen_index": f_choice[0],
                },
            }
        )
        stats["pairs_kept"] += 1
        pbar.update(1)
        if len(pairs) >= target_pairs:
            break

    pbar.close()
    summary = {"counts": dict(stats), "sources": dict(sources.most_common())}
    return pairs, summary


def iter_local_parquet_rows(parquet_dir: Path) -> Iterable[dict[str, Any]]:
    files = sorted(parquet_dir.glob("*.parquet"))
    if not files:
        files = sorted(parquet_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {parquet_dir}")
    for pf in files:
        table = pq.read_table(pf)
        for row in table.to_pylist():
            yield row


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


def _make_smoke_openr1_rows(n_rows: int = 40) -> list[dict[str, Any]]:
    """Deterministic synthetic Long-CoT rows for offline SMOKE=1 verification."""
    rows = []
    for i in range(n_rows):
        a = 10 + i
        b = 20 + 2 * i
        q = f"Compute the exact sum of {a} and {b}, and square the result."
        s = a + b
        pass_text = (
            f"<think>\nLet's carefully compute {a} + {b}.\n\n"
            f"First, {a} + {b} = {s}. Wait, let me double-check: {a} + {b} is indeed {s}.\n\n"
            f"Now we square {s}: {s}^2 = {s * s}.\n</think>\n\n"
            f"The sum is {s}, and its square is \\boxed{{{s * s}}}."
        )
        fail_text = (
            f"<think>\nLet's compute {a} + {b}.\n\n"
            f"We get {a} + {b} = {s + 1}. Wait, let me proceed with {s + 1}.\n\n"
            f"Squaring {s + 1} gives {(s + 1) ** 2}.\n</think>\n\n"
            f"Therefore the answer is \\boxed{{{(s + 1) ** 2}}}."
        )
        rows.append(
            {
                "uuid": f"smoke_{i:04d}",
                "source": "smoke_synthetic",
                "problem": q,
                "answer": str(s * s),
                "generations": [pass_text, fail_text],
                "correctness_math_verify": [True, False],
                "correctness_llama": [None, False],
                "finish_reasons": ["stop", "stop"],
                "is_reasoning_complete": [True, True],
            }
        )
    return rows


def build_stratified_smoke_deltabench(records: Sequence[dict[str, Any]], per_domain: int = 6) -> list[dict[str, Any]]:
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r["first_error_section"] >= 0:
            by_dom.setdefault(r["domain"], []).append(r)
    out: list[dict[str, Any]] = []
    for dom in sorted(by_dom):
        out.extend(by_dom[dom][:per_domain])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to config.resolved.yaml")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--parquet-dir", default="data/openr1_math_220k", help="Local parquet cache directory")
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
            raise KeyError(f"Setup {kind}/{target_id} not found in resolved config")
        return node["content"] if "content" in node else node

    db_cfg = _get_setup("dataset", "deltabench_v1")
    o1_cfg = _get_setup("dataset", "openr1_math_mixed_10k_v1")
    model_cfg = _get_setup("model")
    params = cfg["params"]

    tokenizer = load_tokenizer_offline_safe(model_cfg)

    # ---------- Stage 1: DeltaBench eval pack ----------
    db_done = out_dir / ".deltabench.done"
    db_out = out_dir / "deltabench_v1_eval.jsonl"
    raw_db_records = parse_deltabench_csv(db_cfg["raw_csv"])
    if not db_done.exists() or not db_out.exists():
        db_target = build_stratified_smoke_deltabench(raw_db_records, per_domain=int(params.get("smoke_db_per_domain", 6))) if args.smoke else raw_db_records
        for rec in tqdm(db_target, desc="Tokenizing DeltaBench v1"):
            enc = format_and_encode_trace(
                prompt=rec["prompt"],
                steps=rec["steps"],
                tokenizer=tokenizer,
                max_seq_len=int(model_cfg.get("eval_max_seq_len", 16384)),
                append_eos=True,
            )
            rec["num_tokens"] = len(enc.input_ids)
            rec["truncated_at_eval_max"] = bool(enc.truncated)
        save_jsonl(db_target, db_out)
        db_done.write_text("ok\n", encoding="utf-8")
    else:
        db_target = [json.loads(l) for l in db_out.open("r", encoding="utf-8") if l.strip()]

    # ---------- Stage 2: OpenR1-Math-220k clean mixed pairs ----------
    o1_done = out_dir / ".openr1.done"
    train_out = out_dir / "openr1_math_mixed_10k_train.jsonl"
    val_out = out_dir / "openr1_math_mixed_1k_val.jsonl"
    summary_json = out_dir / "curation_summary.json"
    summary_md = out_dir / "summary.md"

    n_train_pairs = int(params["smoke_train_pairs"]) if args.smoke else int(o1_cfg["num_train_pairs"])
    n_val_pairs = int(params["smoke_val_pairs"]) if args.smoke else int(o1_cfg["num_val_pairs"])
    total_pairs_needed = n_train_pairs + n_val_pairs
    max_tokens = int(o1_cfg["max_tokens"])
    seed = int(o1_cfg["seed"])

    if not o1_done.exists() or not train_out.exists() or not val_out.exists():
        # Always index ALL 1,236 raw DeltaBench questions for zero-leakage deduplication.
        contam = ContaminationIndex([r["prompt"] for r in raw_db_records], ngram_n=int(params.get("dedup_ngram_n", 13)))
        pq_dir = Path(args.parquet_dir)
        has_local_pq = pq_dir.exists() and any(pq_dir.rglob("*.parquet"))
        if args.smoke and not has_local_pq:
            row_iter: Iterable[dict[str, Any]] = _make_smoke_openr1_rows(max(total_pairs_needed * 2, 32))
            data_source_used = "smoke_synthetic_offline"
        else:
            row_iter = iter_local_parquet_rows(pq_dir)
            data_source_used = str(pq_dir)

        pairs, o1_stats = curate_openr1_pairs(
            row_iter,
            contam_index=contam,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            target_pairs=total_pairs_needed,
            min_steps=int(params.get("min_steps", 2)),
            seed=seed,
        )
        if len(pairs) < total_pairs_needed:
            raise RuntimeError(
                f"Only collected {len(pairs)} clean mixed pairs, needed {total_pairs_needed}. "
                f"Check parquet shards under {pq_dir}."
            )

        rng = random.Random(seed)
        rng.shuffle(pairs)
        train_pairs = pairs[:n_train_pairs]
        val_pairs = pairs[n_train_pairs : n_train_pairs + n_val_pairs]

        def flatten_pairs(ps: Sequence[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
            flat = []
            for p in ps:
                for key in ("pass_trace", "fail_trace"):
                    rec = dict(p[key])
                    rec["split"] = split_name
                    flat.append(rec)
            return flat

        train_recs = flatten_pairs(train_pairs, "train")
        val_recs = flatten_pairs(val_pairs, "val")
        save_jsonl(train_recs, train_out)
        save_jsonl(val_recs, val_out)

        pass_steps = [r["num_steps"] for r in train_recs if r["outcome_y"] == 1]
        fail_steps = [r["num_steps"] for r in train_recs if r["outcome_y"] == 0]
        pass_toks = [r["num_tokens"] for r in train_recs if r["outcome_y"] == 1]
        fail_toks = [r["num_tokens"] for r in train_recs if r["outcome_y"] == 0]
        db_toks = [r["num_tokens"] for r in db_target]
        db_steps = [r["num_steps"] for r in db_target]
        db_secs = [r["num_sections"] for r in db_target]

        report = {
            "smoke": bool(args.smoke),
            "data_source_used": data_source_used,
            "deltabench": {
                "n_traces": len(db_target),
                "n_error_traces": sum(1 for r in db_target if r["first_error_section"] >= 0),
                "n_clean_step_traces": sum(1 for r in db_target if r["first_error_step"] >= 0),
                "n_truncated_at_eval_max": sum(1 for r in db_target if r.get("truncated_at_eval_max")),
                "domains": dict(Counter(r["domain"] for r in db_target)),
                "num_sections": _pcts(db_secs),
                "num_steps": _pcts(db_steps),
                "num_tokens": _pcts(db_toks),
            },
            "openr1_math": {
                "n_train_pairs": len(train_pairs),
                "n_train_traces": len(train_recs),
                "n_val_pairs": len(val_pairs),
                "n_val_traces": len(val_recs),
                "max_tokens": max_tokens,
                "pass_num_steps": _pcts(pass_steps),
                "fail_num_steps": _pcts(fail_steps),
                "pass_num_tokens": _pcts(pass_toks),
                "fail_num_tokens": _pcts(fail_toks),
                "curation_stats": o1_stats,
            },
        }
        summary_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

        md_lines = [
            "# C008 Data Curation Summary (`OpenR1-Math-220k` Mixed + `DeltaBench v1`)",
            "",
            f"- Mode: `{'SMOKE' if args.smoke else 'FULL'}` | Source: `{data_source_used}`",
            f"- DeltaBench eval pack: `{len(db_target)}` traces (`{report['deltabench']['n_error_traces']}` w/ error section, `{report['deltabench']['n_clean_step_traces']}` w/ clean error_step, `{report['deltabench']['n_truncated_at_eval_max']}` truncated at eval_max_seq_len)",
            f"- DeltaBench lengths: sections p50={report['deltabench']['num_sections']['p50']:.0f}, steps p50={report['deltabench']['num_steps']['p50']:.0f}, tokens p50={report['deltabench']['num_tokens']['p50']:.0f} / p95={report['deltabench']['num_tokens']['p95']:.0f} / max={report['deltabench']['num_tokens']['max']:.0f}",
            f"- OpenR1-Math train: `{len(train_pairs)}` mixed pairs (`{len(train_recs)}` traces) | val: `{len(val_pairs)}` pairs (`{len(val_recs)}` traces)",
            f"- OpenR1-Math train `y=1` steps: p50={report['openr1_math']['pass_num_steps']['p50']:.0f}, p90={report['openr1_math']['pass_num_steps']['p90']:.0f}, mean={report['openr1_math']['pass_num_steps']['mean']:.1f} | tokens p50={report['openr1_math']['pass_num_tokens']['p50']:.0f}, p90={report['openr1_math']['pass_num_tokens']['p90']:.0f}",
            f"- OpenR1-Math train `y=0` steps: p50={report['openr1_math']['fail_num_steps']['p50']:.0f}, p90={report['openr1_math']['fail_num_steps']['p90']:.0f}, mean={report['openr1_math']['fail_num_steps']['mean']:.1f} | tokens p50={report['openr1_math']['fail_num_tokens']['p50']:.0f}, p90={report['openr1_math']['fail_num_tokens']['p90']:.0f}",
            f"- Contamination drops: exact={o1_stats['counts'].get('skip_contam_exact', 0)}, ngram={o1_stats['counts'].get('skip_contam_ngram', 0)}",
            f"- Grader hygiene drops: llama_disagree={o1_stats['counts'].get('gen_reject_llama_disagree', 0)}, truncated={o1_stats['counts'].get('gen_reject_truncated', 0)}, over_max_tokens={o1_stats['counts'].get('gen_reject_over_max_tokens', 0)}",
        ]
        summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        o1_done.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
