"""Curate Option A non-GAIA training split and normalize 4 Magentic-One OOD test suites (C006).

Inputs
    raw_parquet     local path to nguyenthanhdo/trajectories-v1.2 train parquet
    attr_dir        path to attribution benchmarks dir (data/attribution)
    config          resolved YAML config with Option A curation parameters

Outputs
    train_trajectories_optA.jsonl   curated Option A train split (~1,840 traces, 0% GAIA)
    eval/who_and_when_hc.jsonl      58 Who&When Hand-Crafted trajectories
    eval/traceelephant_m1_gaia.jsonl 74 TraceElephant Magentic-One GAIA trajectories
    eval/traceelephant_m1_ab.jsonl  16 TraceElephant Magentic-One AssistantBench trajectories
    eval/mp_bench_m1_gaia.jsonl     100 scorable MP-Bench MAST MagenticOne_GAIA trajectories
    manifest.json, summary.md       exact counts, leakage verification, and step-length stats
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml


_AGENT_DELIMITER = re.compile(r"^-{10} (.+?) -{10}$")
_UUID_RE = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", re.I)


def norm_question(text: str) -> str:
    """Normalize question text for conservative leakage checking."""
    return re.sub(r"\s+", " ", str(text or "").strip().lower())[:160]


def is_timeout_row(row: dict[str, Any]) -> bool:
    """Return True if a trajectories-v1.2 rollout hit the max-rounds limit."""
    term = str(row.get("termination_reason") or row.get("stop_reason") or "").lower()
    return ("max round" in term) or (int(row.get("n_rounds") or 0) >= 20)


def is_scoreable_agent(agent: str) -> bool:
    """Exclude raw user/human task prompt turns from MIL pooling and error ranking."""
    return str(agent or "").strip().lower() not in ("user", "human")


def parse_mp_console_log(content: str) -> list[dict[str, Any]]:
    """Parse MAST/AutoGen console_log.txt into turns matching MP-Bench step indices."""
    marker = "SCENARIO.PY STARTING !#!#"
    pos = content.find(marker)
    if pos != -1:
        content = content[pos + len(marker) :]
    turns: list[dict[str, Any]] = []
    cur_agent: str | None = None
    cur_lines: list[str] = []
    for line in content.splitlines():
        m = _AGENT_DELIMITER.match(line.strip())
        if m:
            if cur_agent is not None:
                turns.append({"index": len(turns), "agent": cur_agent, "content": "\n".join(cur_lines).strip()})
            cur_agent = m.group(1).strip()
            cur_lines = []
        elif cur_agent is not None:
            cur_lines.append(line)
    if cur_agent is not None:
        turns.append({"index": len(turns), "agent": cur_agent, "content": "\n".join(cur_lines).strip()})
    return turns


def _stratified_subsample(rows: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    """Subsample k rows deterministically, balanced proportionally across sources."""
    if k >= len(rows):
        return list(rows)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r["source"])].append(r)
    for src in sorted(by_src):
        by_src[src].sort(key=lambda x: str(x["trajectory_id"]))
        rng.shuffle(by_src[src])

    total = len(rows)
    picked: list[dict[str, Any]] = []
    remainders: list[tuple[float, str]] = []
    counts: dict[str, int] = {}
    for src in sorted(by_src):
        exact = float(k) * float(len(by_src[src])) / float(total)
        base = min(len(by_src[src]), int(exact))
        counts[src] = base
        remainders.append((exact - base, src))
    rem = k - sum(counts.values())
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, src in remainders:
        if rem <= 0:
            break
        if counts[src] < len(by_src[src]):
            counts[src] += 1
            rem -= 1
    for src in sorted(by_src):
        picked.extend(by_src[src][: counts[src]])
    return picked


def curate_train_option_a(
    raw_rows: list[dict[str, Any]],
    *,
    drop_sources: set[str],
    web_coding_sources: set[str],
    math_sources: set[str],
    max_web_timeout_fails: int = 115,
    math_target_ratio: float = 0.10,
    seed: int = 20261213,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Curate Option A non-GAIA training split from trajectories-v1.2 rows."""
    rng = random.Random(int(seed))

    clean: list[dict[str, Any]] = []
    dropped_counts = Counter()
    for r in raw_rows:
        src = str(r.get("source") or "")
        if src in drop_sources:
            dropped_counts["dropped_source"] += 1
            continue
        if bool(r.get("has_rollout_error")):
            dropped_counts["rollout_error"] += 1
            continue
        if not bool(r.get("judge_parse_ok")):
            dropped_counts["judge_parse_fail"] += 1
            continue
        is_pass = bool(r.get("correct"))
        if (not is_pass) and (not bool(r.get("is_clean_fail"))):
            dropped_counts["unclean_fail"] += 1
            continue
        msgs = r.get("messages") or []
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        if not any(is_scoreable_agent(str(m.get("source") or "")) for m in msgs):
            dropped_counts["no_agent_msgs"] += 1
            continue
        clean.append(r)

    wc_rows = [r for r in clean if str(r["source"]) in web_coding_sources]
    math_rows = [r for r in clean if str(r["source"]) in math_sources]

    wc_pass = [r for r in wc_rows if bool(r["correct"])]
    wc_fail_nto = [r for r in wc_rows if (not bool(r["correct"])) and (not is_timeout_row(r))]
    wc_fail_to = [r for r in wc_rows if (not bool(r["correct"])) and is_timeout_row(r)]

    # Cap web/coding timeout fails, prioritizing mixed-clean tasks first so mixed pairs stay intact.
    wc_fail_to_mix = [r for r in wc_fail_to if bool(r.get("task_is_mixed_clean"))]
    wc_fail_to_disj = [r for r in wc_fail_to if not bool(r.get("task_is_mixed_clean"))]
    if len(wc_fail_to_mix) >= max_web_timeout_fails:
        kept_wc_to = _stratified_subsample(wc_fail_to_mix, max_web_timeout_fails, rng)
    else:
        kept_wc_to = list(wc_fail_to_mix) + _stratified_subsample(
            wc_fail_to_disj, max_web_timeout_fails - len(wc_fail_to_mix), rng
        )
    kept_wc = wc_pass + wc_fail_nto + kept_wc_to

    # Math target count: math / (wc + math) == math_target_ratio
    math_target = int(round(len(kept_wc) * math_target_ratio / (1.0 - math_target_ratio)))
    math_fails = [r for r in math_rows if not bool(r["correct"])]
    math_pass_mix = [r for r in math_rows if bool(r["correct"]) and bool(r.get("task_is_mixed_clean"))]
    math_pass_disj = [r for r in math_rows if bool(r["correct"]) and (not bool(r.get("task_is_mixed_clean")))]

    n_math_pass_needed = max(0, math_target - len(math_fails))
    # First pick 1 passing rollout per mixed math task so every mixed math task stays paired,
    # then fill remaining slots from other mixed passes and finally disjoint passes.
    by_task_mp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in math_pass_mix:
        by_task_mp[str(r["task_id"])].append(r)
    first_per_task: list[dict[str, Any]] = []
    extra_mix: list[dict[str, Any]] = []
    for tid in sorted(by_task_mp):
        grp = sorted(by_task_mp[tid], key=lambda x: str(x["trajectory_id"]))
        rng.shuffle(grp)
        first_per_task.append(grp[0])
        extra_mix.extend(grp[1:])
    rng.shuffle(first_per_task)
    rng.shuffle(extra_mix)
    math_pass_disj_sorted = sorted(math_pass_disj, key=lambda x: str(x["trajectory_id"]))
    rng.shuffle(math_pass_disj_sorted)

    pass_priority = first_per_task + extra_mix + math_pass_disj_sorted
    kept_math = math_fails + pass_priority[:n_math_pass_needed]

    selected = kept_wc + kept_math
    selected.sort(key=lambda x: str(x["trajectory_id"]))

    records: list[dict[str, Any]] = []
    for r in selected:
        msgs = r.get("messages") or []
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        steps: list[dict[str, Any]] = []
        scoreable_mask: list[bool] = []
        for idx, m in enumerate(msgs):
            ag = str(m.get("source") or "Agent")
            steps.append(
                {
                    "index": idx,
                    "agent": ag,
                    "content": str(m.get("content") or ""),
                }
            )
            scoreable_mask.append(is_scoreable_agent(ag))

        q_parts = [str(r.get("question") or "").strip()]
        instr = str(r.get("instructions") or "").strip()
        if instr and instr not in q_parts[0]:
            q_parts.append(instr)
        start_url = str(r.get("start_url") or "").strip()
        if start_url:
            q_parts.append(f"Start URL: {start_url}")

        records.append(
            {
                "id": str(r["trajectory_id"]),
                "task_id": str(r["task_id"]),
                "source": str(r["source"]),
                "group": str(r.get("group") or ""),
                "prompt": "\n\n".join(p for p in q_parts if p),
                "question_raw": str(r.get("question") or ""),
                "steps": steps,
                "scoreable_mask": scoreable_mask,
                "outcome_y": 1 if bool(r["correct"]) else 0,
                "is_timeout": is_timeout_row(r),
                "task_is_mixed_clean": bool(r.get("task_is_mixed_clean")),
                "n_steps": len(steps),
                "n_scoreable": int(sum(scoreable_mask)),
            }
        )

    stats = {
        "dropped_counts": dict(dropped_counts),
        "n_total": len(records),
        "n_pass": sum(r["outcome_y"] == 1 for r in records),
        "n_fail": sum(r["outcome_y"] == 0 for r in records),
        "n_web_coding": len(kept_wc),
        "n_math": len(kept_math),
        "math_ratio": round(len(kept_math) / max(1, len(records)), 4),
        "n_fail_timeout": sum((r["outcome_y"] == 0 and r["is_timeout"]) for r in records),
        "n_fail_non_timeout": sum((r["outcome_y"] == 0 and not r["is_timeout"]) for r in records),
        "n_unique_tasks": len({r["task_id"] for r in records}),
        "by_source": {
            s: {
                "total": sum(r["source"] == s for r in records),
                "pass": sum(r["source"] == s and r["outcome_y"] == 1 for r in records),
                "fail": sum(r["source"] == s and r["outcome_y"] == 0 for r in records),
                "fail_timeout": sum(r["source"] == s and r["outcome_y"] == 0 and r["is_timeout"] for r in records),
            }
            for s in sorted({r["source"] for r in records})
        },
    }
    return records, stats


def load_who_and_when_hc(attr_dir: Path) -> list[dict[str, Any]]:
    ww_dir = attr_dir / "who_and_when" / "Who&When" / "Hand-Crafted"
    records: list[dict[str, Any]] = []
    for fp in sorted(ww_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
        d = json.loads(fp.read_text(encoding="utf-8"))
        hist = d.get("history") or []
        ms = int(d["mistake_step"])
        steps: list[dict[str, Any]] = []
        scoreable_mask: list[bool] = []
        for idx, m in enumerate(hist):
            ag = str(m.get("role") or m.get("name") or "Agent")
            steps.append({"index": idx, "agent": ag, "content": str(m.get("content") or "")})
            scoreable_mask.append(is_scoreable_agent(ag))
        if not (0 <= ms < len(steps)):
            raise ValueError(f"Who&When {fp.name}: mistake_step={ms} out of bounds for len={len(steps)}")
        if not scoreable_mask[ms]:
            raise ValueError(f"Who&When {fp.name}: mistake_step={ms} fell on non-scoreable step {steps[ms]['agent']}")
        records.append(
            {
                "id": f"ww_hc_{fp.stem}",
                "task_id": str(d.get("question_ID") or fp.stem),
                "source": "who_and_when_hc",
                "prompt": str(d.get("question") or ""),
                "question_raw": str(d.get("question") or ""),
                "steps": steps,
                "scoreable_mask": scoreable_mask,
                "outcome_y": 0,
                "target_steps": [ms],
                "mistake_agent": str(d.get("mistake_agent") or ""),
                "n_steps": len(steps),
                "n_scoreable": int(sum(scoreable_mask)),
            }
        )
    return records


def load_traceelephant_subset(attr_dir: Path, subdir: str, split_name: str) -> tuple[list[dict[str, Any]], list[str]]:
    sdir = attr_dir / "traceelephant" / "extracted" / "data" / subdir
    records: list[dict[str, Any]] = []
    skipped: list[str] = []
    for rdir in sorted([p for p in sdir.iterdir() if p.is_dir()]):
        meta = json.loads((rdir / "trace_metadata.json").read_text(encoding="utf-8"))
        raw_steps = json.loads((rdir / "step_records.json").read_text(encoding="utf-8"))
        m = re.search(r"\d+", str(meta.get("mistake_step") or ""))
        if not m:
            skipped.append(f"{rdir.name} (mistake_step={meta.get('mistake_step')!r})")
            continue
        ms_1based = int(m.group(0))
        sids = [int(st["step_id"]) for st in raw_steps]
        if ms_1based not in sids:
            raise ValueError(f"TraceElephant {rdir.name}: step_id {ms_1based} not found in {sids[:5]}..{sids[-5:]}")
        target_0based = sids.index(ms_1based)

        steps: list[dict[str, Any]] = []
        scoreable_mask: list[bool] = []
        for idx, st in enumerate(raw_steps):
            ag = str(st.get("agent_name") or "Agent")
            out = st.get("output") or {}
            msg = (out.get("choices") or [{}])[0].get("message") or {}
            parts: list[str] = []
            if msg.get("content"):
                parts.append(str(msg["content"]))
            if msg.get("tool_calls"):
                parts.append("ToolCalls: " + json.dumps(msg["tool_calls"], ensure_ascii=False))
            if st.get("tool_logs"):
                parts.append("ToolLogs: " + json.dumps(st["tool_logs"], ensure_ascii=False))
            steps.append({"index": int(st["step_id"]), "agent": ag, "content": "\n".join(parts).strip()})
            scoreable_mask.append(is_scoreable_agent(ag))

        if not scoreable_mask[target_0based]:
            raise ValueError(f"TraceElephant {rdir.name}: target {target_0based} is non-scoreable")

        records.append(
            {
                "id": f"{split_name}_{rdir.name}",
                "task_id": str(meta.get("task_id") or rdir.name),
                "source": split_name,
                "prompt": str(meta.get("task_instruction") or ""),
                "question_raw": str(meta.get("task_instruction") or ""),
                "steps": steps,
                "scoreable_mask": scoreable_mask,
                "outcome_y": 0,
                "target_steps": [target_0based],
                "mistake_agent": str(meta.get("mistake_agent") or ""),
                "n_steps": len(steps),
                "n_scoreable": int(sum(scoreable_mask)),
            }
        )
    return records, skipped


def load_mp_bench_m1_gaia(attr_dir: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    mp_root = attr_dir / "mp_bench"
    idx_data = json.loads((mp_root / "sources" / "index.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    skipped_zero = 0
    n_maj2 = 0

    for src_hash in sorted(idx_data.keys()):
        entry = idx_data[src_hash]
        log_source = str(entry.get("log_source") or "")
        # Strictly MAST MagenticOne_GAIA only (excludes Who&When Hand-Crafted and Algorithm-Generated)
        if "MagenticOne" not in log_source or "MAST" not in log_source:
            continue
        src_dir = mp_root / "sources" / src_hash
        console_path = src_dir / "console_log.txt"
        prompt_path = src_dir / "prompt.txt"
        turns = parse_mp_console_log(console_path.read_text(encoding="utf-8", errors="replace"))
        prompt_text = prompt_path.read_text(encoding="utf-8", errors="replace").strip() if prompt_path.exists() else ""
        if not prompt_text and turns:
            prompt_text = turns[0]["content"]

        scoreable_mask = [is_scoreable_agent(t["agent"]) for t in turns]
        step_votes: Counter[int] = Counter()
        per_ann_steps: list[list[int]] = []
        for ref in entry.get("refs") or []:
            af = mp_root / "adobe_multi-agent-eval-bench" / ref
            if not af.exists():
                continue
            ann_obj = json.loads(af.read_text(encoding="utf-8"))
            seen_this_ann: set[int] = set()
            for a in ann_obj.get("annotation") or []:
                if str(a.get("fail_annotation", "1")) == "1" and str(a.get("step", "")).isdigit():
                    s_idx = int(a["step"])
                    if not (0 <= s_idx < len(turns)):
                        raise ValueError(f"MP-Bench {src_hash} ({ref}): step {s_idx} OOB for len={len(turns)}")
                    if not scoreable_mask[s_idx]:
                        raise ValueError(f"MP-Bench {src_hash} ({ref}): step {s_idx} is non-scoreable")
                    seen_this_ann.add(s_idx)
            for s_idx in seen_this_ann:
                step_votes[s_idx] += 1
            per_ann_steps.append(sorted(seen_this_ann))

        union_steps = sorted(s for s, cnt in step_votes.items() if cnt >= 1)
        maj2_steps = sorted(s for s, cnt in step_votes.items() if cnt >= 2)
        if not union_steps:
            skipped_zero += 1
            continue
        if maj2_steps:
            n_maj2 += 1

        m_uuid = _UUID_RE.search(log_source)
        gaia_uuid = m_uuid.group(1) if m_uuid else src_hash
        file_stem = Path((entry.get("refs") or [f"{src_hash}.json"])[0]).stem
        records.append(
            {
                "id": f"mp_m1_{file_stem}_{src_hash[:8]}",
                "task_id": gaia_uuid,
                "mp_bench_file_id": file_stem,
                "source": "mp_bench_m1_gaia",
                "prompt": prompt_text,
                "question_raw": prompt_text,
                "steps": turns,
                "scoreable_mask": scoreable_mask,
                "outcome_y": 0,
                "target_steps": maj2_steps,  # Primary: majority >= 2/3 experts (n=88 non-empty)
                "target_steps_maj2": maj2_steps,
                "target_steps_union": union_steps,  # Secondary: union >= 1/3 experts (n=100)
                "per_annotator_steps": per_ann_steps,
                "n_steps": len(turns),
                "n_scoreable": int(sum(scoreable_mask)),
            }
        )
    return records, {"skipped_zero_annotations": skipped_zero, "n_union": len(records), "n_maj2": n_maj2}


def assert_zero_leakage(train_records: list[dict[str, Any]], eval_splits: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """Assert 0 GAIA rows in train and 0 task-ID / question overlap with any eval split."""
    gaia_in_train = [r["id"] for r in train_records if r["source"] == "gaia"]
    if gaia_in_train:
        raise AssertionError(f"Leakage error: {len(gaia_in_train)} GAIA rows in train!")

    train_uuids: set[str] = set()
    train_qs: set[str] = set()
    for r in train_records:
        tid = str(r["task_id"])
        train_uuids.add(tid)
        train_uuids.add(tid.split("/")[-1])
        m = _UUID_RE.search(tid)
        if m:
            train_uuids.add(m.group(1).lower())
        q = norm_question(r.get("question_raw") or r.get("prompt") or "")
        if q:
            train_qs.add(q)

    overlaps: dict[str, int] = {}
    for sname, rows in eval_splits.items():
        ov = 0
        for r in rows:
            tid = str(r["task_id"])
            q = norm_question(r.get("question_raw") or r.get("prompt") or "")
            tid_hit = (tid in train_uuids) or (tid.lower() in train_uuids)
            q_hit = bool(q and q in train_qs)
            if tid_hit or q_hit:
                ov += 1
        overlaps[sname] = ov
        if ov > 0:
            raise AssertionError(f"Leakage detected: {ov} overlapping tasks between train and {sname}!")
    return overlaps


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare C006 Option A agentic train and OOD eval splits.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-parquet", type=Path, required=True)
    parser.add_argument("--attr-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_entry = cfg["setup"]["dataset"][0]
    ds_cfg = ds_entry.get("content", ds_entry)
    filt = ds_cfg["filter"]
    seed = int(ds_cfg.get("seed", 20261213))

    tbl = pq.read_table(args.raw_parquet)
    raw_rows = tbl.to_pylist()
    train_records, train_stats = curate_train_option_a(
        raw_rows,
        drop_sources=set(filt["drop_sources"]),
        web_coding_sources=set(filt["web_coding_sources"]),
        math_sources=set(filt["math_sources"]),
        max_web_timeout_fails=int(filt["max_web_timeout_fails"]),
        math_target_ratio=float(filt["math_target_ratio"]),
        seed=seed,
    )

    ww_hc = load_who_and_when_hc(args.attr_dir)
    te_gaia, te_gaia_skip = load_traceelephant_subset(args.attr_dir, "magentic-runs-gaia", "traceelephant_m1_gaia")
    te_ab, te_ab_skip = load_traceelephant_subset(args.attr_dir, "magentic-runs-assistant-bench", "traceelephant_m1_ab")
    mp_m1, mp_stats = load_mp_bench_m1_gaia(args.attr_dir)

    eval_splits = {
        "who_and_when_hc": ww_hc,
        "traceelephant_m1_gaia": te_gaia,
        "traceelephant_m1_ab": te_ab,
        "mp_bench_m1_gaia": mp_m1,
    }
    overlaps = assert_zero_leakage(train_records, eval_splits)

    if args.smoke:
        # Preserve class balance in smoke subset
        p_tr = [r for r in train_records if r["outcome_y"] == 1][:16]
        f_tr = [r for r in train_records if r["outcome_y"] == 0][:16]
        train_records = p_tr + f_tr
        eval_splits = {k: v[:8] for k, v in eval_splits.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.out / "train_trajectories_optA.jsonl", train_records)
    for sname, rows in eval_splits.items():
        _write_jsonl(args.out / "eval" / f"{sname}.jsonl", rows)

    eval_summary = {}
    for sname, rows in eval_splits.items():
        n_sc = [r["n_scoreable"] for r in rows]
        item = {
            "n_traces": len(rows),
            "median_scoreable_steps": float(np.median(n_sc)) if n_sc else 0.0,
            "max_scoreable_steps": int(np.max(n_sc)) if n_sc else 0,
            "leakage_overlap_with_train": overlaps[sname],
        }
        if sname == "mp_bench_m1_gaia":
            item["n_maj2"] = sum(len(r["target_steps_maj2"]) > 0 for r in rows)
            item["n_union"] = sum(len(r["target_steps_union"]) > 0 for r in rows)
            item["skipped_zero_annotations"] = mp_stats["skipped_zero_annotations"]
        elif sname == "traceelephant_m1_ab":
            item["skipped"] = te_ab_skip
        elif sname == "traceelephant_m1_gaia":
            item["skipped"] = te_gaia_skip
        eval_summary[sname] = item

    manifest = {
        "smoke": bool(args.smoke),
        "seed": seed,
        "train": train_stats,
        "eval": eval_summary,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = [
        "# C006 `prep_agentic_data` Summary",
        "",
        f"- **Smoke:** `{args.smoke}`",
        f"- **Train Option A (`train_trajectories_optA.jsonl`):** `{len(train_records)}` traces (`{train_stats['n_pass']}` pass / `{train_stats['n_fail']}` fail; `{train_stats['n_web_coding']}` web/coding + `{train_stats['n_math']}` math = `{train_stats['math_ratio']*100:.1f}%` math; `{train_stats['n_fail_timeout']}` timeout fails / `{train_stats['n_fail_non_timeout']}` non-timeout fails; `0` GAIA).",
        "",
        "| Source | Total | Pass | Fail | Fail (Timeout) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for s, st in train_stats["by_source"].items():
        lines.append(f"| `{s}` | {st['total']} | {st['pass']} | {st['fail']} | {st['fail_timeout']} |")
    lines += [
        "",
        "## OOD Evaluation Splits (Verified `0` Leakage)",
        "",
        "| Split | Traces | Med Scoreable Steps | Max Steps | Overlap w/ Train |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for sname, st in eval_summary.items():
        extra = ""
        if sname == "mp_bench_m1_gaia":
            extra = f" (maj>=2: {st['n_maj2']}, union: {st['n_union']})"
        lines.append(
            f"| `{sname}` | {st['n_traces']}{extra} | {st['median_scoreable_steps']:.1f} | {st['max_scoreable_steps']} | {st['leakage_overlap_with_train']} |"
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
