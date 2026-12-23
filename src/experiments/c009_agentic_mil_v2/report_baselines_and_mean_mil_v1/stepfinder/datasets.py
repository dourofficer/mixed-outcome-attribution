"""Zero-leakage step-labeled training and canonical evaluation dataset loaders for StepFinder.

Inputs
    eval_dir        path to canonical C009 OOD eval jsonl files
                    (who_and_when_hc.jsonl, traceelephant_m1_gaia.jsonl, traceelephant_m1_ab.jsonl)
    wwpro_path      path to Who&When Pro text.jsonl (for leak-filtered Magentic-One training split)
    recast_dir      path to third_party/ReCast/data/train_labeled/captain-runs-gaia-ds-v4-flash
    tracertraj_dir  path to TracerTraj extracted agentracer-data-v1.0.0 directory

Outputs
    load_eval_splits       loads raw WW-HC (n=58) and TE-M1 (GAIA n=74, AB n=16) and applies
                           L0_raw or L4_keep_te (magentic_align.transform_split_m1_v04)
    EvalLeakageFilter      strict multi-tier task overlap checker (task_id, exact, 35-char prefix,
                           substring, token Jaccard >= 0.5) guaranteeing zero eval leakage
    load_training_dataset  returns clean step-labeled training trajectories in unified StepFinder schema
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.magentic_align import canonical_m1_role, transform_split_m1_v04

DEFAULT_EVAL_DIR = Path("assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval")
DEFAULT_WWPRO_PATH = Path("../failure-attribution-research/data/attribution/who_and_when_pro/data/text.jsonl")
DEFAULT_RECAST_DIR = Path("third_party/ReCast/data/train_labeled/captain-runs-gaia-ds-v4-flash")
DEFAULT_TRACERTRAJ_DIR = Path("../failure-attribution-research/data/attribution/tracertraj/extracted/agentracer-data-v1.0.0")

EVAL_SPLITS = ("who_and_when_hc", "traceelephant_m1_gaia", "traceelephant_m1_ab")


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def question_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalize_question(text)))


def standardize_role(role: str) -> str:
    """Match StepFinder / attribscope role standardization (collapse Orchestrator variants)."""
    r = str(role or "").strip()
    if "orchestrator" in r.lower():
        return "Orchestrator"
    return r


class EvalLeakageFilter:
    """Strict multi-tier overlap detector against WW-HC (n=58) and TE-M1 (n=90)."""

    def __init__(self, eval_rows_by_split: dict[str, list[dict[str, Any]]]) -> None:
        self.task_ids: set[str] = set()
        self.exact_qs: set[str] = set()
        self.entries: list[tuple[str, set[str]]] = []
        for rows in eval_rows_by_split.values():
            for r in rows:
                tid = str(r.get("task_id") or "").strip()
                if tid:
                    self.task_ids.add(tid)
                for qk in ("prompt", "question_raw"):
                    q = normalize_question(r.get(qk) or "")
                    if q and q not in self.exact_qs:
                        self.exact_qs.add(q)
                        self.entries.append((q, question_tokens(q)))

    def overlaps(self, question: str, task_id: str = "") -> bool:
        tid = str(task_id or "").strip()
        if tid and tid in self.task_ids:
            return True
        q = normalize_question(question)
        if not q:
            return False
        if q in self.exact_qs:
            return True
        qtoks = question_tokens(q)
        for eq, etoks in self.entries:
            if len(q) >= 30 and len(eq) >= 30:
                if q[:35] == eq[:35] or q in eq or eq in q:
                    return True
            if qtoks and etoks:
                union_len = len(qtoks | etoks)
                if union_len > 0 and (len(qtoks & etoks) / union_len) >= 0.5:
                    return True
        return False


@dataclass
class StepFinderRecord:
    """Unified trajectory record for StepFinder feature extraction & scoring."""

    id: str
    source: str
    question: str
    step_contents: list[str]
    step_agents: list[str]
    orig_step_indices: list[int]
    gold_candidate_idx: int | None
    gold_orig_indices: list[int]


def load_raw_eval_splits(eval_dir: Path = DEFAULT_EVAL_DIR) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for sp in EVAL_SPLITS:
        path = eval_dir / f"{sp}.jsonl"
        out[sp] = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return out


def prepare_eval_records(
    split_name: str,
    raw_rows: list[dict[str, Any]],
    *,
    level_name: str,
    l0_agent_normalize: str = "standardize",
) -> tuple[list[StepFinderRecord], list[dict[str, Any]], list[list[int]]]:
    """Build StepFinder candidate-step records for an eval split under L0_raw or L4_keep_te.

    Only scoreable candidate steps (`scoreable_mask[j] == True`) are passed to StepFinder,
    and `orig_step_indices[k]` preserves the exact raw index in `raw_rows[i]["steps"]` so
    evaluation maps rankings back to original indices identically to `score_readouts_orig`.
    """
    if level_name == "L0_raw":
        t_rows, omaps = transform_split_m1_v04(split_name, raw_rows, level="L0_raw", fix_te_role=False)
    elif level_name == "L4_keep_te":
        t_rows, omaps = transform_split_m1_v04(split_name, raw_rows, level="L4_m1_v04", fix_te_role=False)
    elif level_name == "L4_fix_te":
        t_rows, omaps = transform_split_m1_v04(split_name, raw_rows, level="L4_m1_v04", fix_te_role=True)
    else:
        raise ValueError(f"Unsupported level_name: {level_name!r}")

    records: list[StepFinderRecord] = []
    for raw_r, t_r, omap in zip(raw_rows, t_rows, omaps):
        contents: list[str] = []
        agents: list[str] = []
        orig_idxs: list[int] = []
        for j, (st, m) in enumerate(zip(t_r["steps"], t_r["scoreable_mask"])):
            if not m:
                continue
            contents.append(str(st.get("content") or ""))
            ag = str(st.get("agent") or st.get("canonical_agent") or "Agent")
            if level_name == "L0_raw":
                if l0_agent_normalize == "standardize":
                    ag = standardize_role(ag)
                elif l0_agent_normalize == "canonical":
                    ag = canonical_m1_role(ag)
            agents.append(ag)
            orig_idxs.append(int(omap[j]))

        gold_orig = [int(x) for x in (raw_r.get("target_steps") or [])]
        gold_cand: int | None = None
        for k, oi in enumerate(orig_idxs):
            if oi in gold_orig:
                gold_cand = k
                break

        records.append(
            StepFinderRecord(
                id=str(raw_r["id"]),
                source=f"{split_name}:{level_name}",
                question=str(raw_r.get("prompt") or raw_r.get("question_raw") or ""),
                step_contents=contents,
                step_agents=agents,
                orig_step_indices=orig_idxs,
                gold_candidate_idx=gold_cand,
                gold_orig_indices=gold_orig,
            )
        )
    return records, t_rows, omaps


def _load_wwpro_m1_clean(
    leak_filter: EvalLeakageFilter,
    wwpro_path: Path = DEFAULT_WWPRO_PATH,
) -> tuple[list[StepFinderRecord], dict[str, int]]:
    """Load leak-filtered Who&When Pro Magentic-One v0.4 trajectories (candidate agent turns)."""
    records: list[StepFinderRecord] = []
    stats = {"total_m1": 0, "dropped_overlap": 0, "dropped_invalid": 0, "kept": 0}
    with wwpro_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("framework") != "magentic-one":
                continue
            stats["total_m1"] += 1
            task = json.loads(r["task"]) if isinstance(r["task"], str) else r["task"]
            q = str(task.get("query") if isinstance(task, dict) else task or "")
            if leak_filter.overlaps(q, str(r.get("id") or "")):
                stats["dropped_overlap"] += 1
                continue
            traj = json.loads(r["trajectory"]) if isinstance(r["trajectory"], str) else r["trajectory"]
            gt = json.loads(r["ground_truth"]) if isinstance(r["ground_truth"], str) else r["ground_truth"]
            step_spec = str(gt.get("step") or "")
            if "." not in step_spec:
                stats["dropped_invalid"] += 1
                continue
            parts = step_spec.split(".")
            if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
                stats["dropped_invalid"] += 1
                continue
            target_rnd, target_pos = int(parts[0]), int(parts[1])

            contents: list[str] = []
            agents: list[str] = []
            orig_idxs: list[int] = []
            gold_cand: int | None = None
            for i, st in enumerate(traj):
                if not isinstance(st, dict) or st.get("kind") != "agent":
                    continue
                body = str(st.get("output") or st.get("content") or "")
                role = canonical_m1_role(str(st.get("role") or st.get("agent") or "Agent"))
                if st.get("round") == target_rnd and st.get("position") == target_pos:
                    gold_cand = len(contents)
                contents.append(body)
                agents.append(role)
                orig_idxs.append(i)

            if gold_cand is None or len(contents) < 2:
                stats["dropped_invalid"] += 1
                continue
            stats["kept"] += 1
            records.append(
                StepFinderRecord(
                    id=str(r["id"]),
                    source=f"wwpro_m1:{r.get('benchmark', 'unknown')}",
                    question=q,
                    step_contents=contents,
                    step_agents=agents,
                    orig_step_indices=orig_idxs,
                    gold_candidate_idx=gold_cand,
                    gold_orig_indices=[orig_idxs[gold_cand]],
                )
            )
    return records, stats


def _load_recast_clean(
    leak_filter: EvalLeakageFilter,
    recast_dir: Path = DEFAULT_RECAST_DIR,
) -> tuple[list[StepFinderRecord], dict[str, int]]:
    """Load leak-filtered ReCast train_labeled trajectories (CaptainAgent GAIA)."""
    records: list[StepFinderRecord] = []
    stats = {"total": 0, "dropped_overlap": 0, "dropped_invalid": 0, "kept": 0}
    for trace_dir in sorted(recast_dir.glob("trace_*")):
        mp = trace_dir / "trace_metadata.json"
        sp = trace_dir / "step_records.json"
        if not mp.exists() or not sp.exists():
            continue
        stats["total"] += 1
        meta = json.loads(mp.read_text(encoding="utf-8"))
        q = str(meta.get("task_instruction") or "")
        tid = str(meta.get("task_id") or "")
        if leak_filter.overlaps(q, tid):
            stats["dropped_overlap"] += 1
            continue
        try:
            target_step_id = int(meta.get("mistake_step"))
        except (TypeError, ValueError):
            stats["dropped_invalid"] += 1
            continue
        steps = json.loads(sp.read_text(encoding="utf-8"))
        contents: list[str] = []
        agents: list[str] = []
        orig_idxs: list[int] = []
        gold_cand: int | None = None
        for i, st in enumerate(steps):
            out = st.get("output")
            if isinstance(out, dict):
                body = str(out.get("content") or json.dumps(out, ensure_ascii=False))
            else:
                body = str(out or "")
            ag = standardize_role(str(st.get("agent_name") or "Agent"))
            if st.get("step_id") == target_step_id:
                gold_cand = len(contents)
            contents.append(body)
            agents.append(ag)
            orig_idxs.append(i)
        if gold_cand is None or len(contents) < 2:
            stats["dropped_invalid"] += 1
            continue
        stats["kept"] += 1
        records.append(
            StepFinderRecord(
                id=str(meta.get("run_id") or trace_dir.name),
                source="recast_train_labeled",
                question=q,
                step_contents=contents,
                step_agents=agents,
                orig_step_indices=orig_idxs,
                gold_candidate_idx=gold_cand,
                gold_orig_indices=[orig_idxs[gold_cand]],
            )
        )
    return records, stats


def _load_tracertraj_clean(
    leak_filter: EvalLeakageFilter,
    tracertraj_dir: Path = DEFAULT_TRACERTRAJ_DIR,
    subsets: tuple[str, ...] = ("agentic", "coding"),
) -> tuple[list[StepFinderRecord], dict[str, int]]:
    """Load leak-filtered TracerTraj (agentracer-data-v1.0.0) trajectories."""
    records: list[StepFinderRecord] = []
    stats = {"total": 0, "dropped_overlap": 0, "dropped_invalid": 0, "kept": 0}
    for sub in subsets:
        path = tracertraj_dir / sub / "train.jsonl"
        with path.open(encoding="utf-8") as f:
            for row_i, line in enumerate(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                stats["total"] += 1
                q = str(r.get("question") or "")
                tid = str(r.get("question_ID") or "")
                if leak_filter.overlaps(q, tid):
                    stats["dropped_overlap"] += 1
                    continue
                hist = r.get("history") or []
                try:
                    ms = int(r.get("mistake_step"))
                except (TypeError, ValueError):
                    stats["dropped_invalid"] += 1
                    continue
                if len(hist) < 2:
                    stats["dropped_invalid"] += 1
                    continue

                # Determine candidate index: match explicit 'step' field if present, else 0-indexed.
                gold_cand: int | None = None
                has_step_field = any(isinstance(st, dict) and "step" in st for st in hist)
                if has_step_field:
                    for idx, st in enumerate(hist):
                        if isinstance(st, dict) and st.get("step") == ms:
                            gold_cand = idx
                            break
                elif 0 <= ms < len(hist):
                    gold_cand = ms
                if gold_cand is None:
                    stats["dropped_invalid"] += 1
                    continue

                contents = [str(st.get("content") or "") for st in hist]
                agents = [
                    standardize_role(str(st.get("name") or st.get("role") or "assistant"))
                    for st in hist
                ]
                orig_idxs = list(range(len(hist)))
                stats["kept"] += 1
                records.append(
                    StepFinderRecord(
                        id=f"tracertraj_{sub}_{row_i}_{tid}",
                        source=f"tracertraj:{sub}",
                        question=q,
                        step_contents=contents,
                        step_agents=agents,
                        orig_step_indices=orig_idxs,
                        gold_candidate_idx=gold_cand,
                        gold_orig_indices=[gold_cand],
                    )
                )
    return records, stats


def load_training_dataset(
    name: str,
    leak_filter: EvalLeakageFilter,
    *,
    wwpro_path: Path = DEFAULT_WWPRO_PATH,
    recast_dir: Path = DEFAULT_RECAST_DIR,
    tracertraj_dir: Path = DEFAULT_TRACERTRAJ_DIR,
) -> tuple[list[StepFinderRecord], dict[str, Any]]:
    """Load a named zero-leakage training corpus."""
    if name == "wwpro_m1_clean":
        recs, st = _load_wwpro_m1_clean(leak_filter, wwpro_path=wwpro_path)
        return recs, {"wwpro_m1": st, "total_kept": len(recs)}
    if name == "recast_clean":
        recs, st = _load_recast_clean(leak_filter, recast_dir=recast_dir)
        return recs, {"recast": st, "total_kept": len(recs)}
    if name == "wwpro_m1_plus_recast_clean":
        r1, s1 = _load_wwpro_m1_clean(leak_filter, wwpro_path=wwpro_path)
        r2, s2 = _load_recast_clean(leak_filter, recast_dir=recast_dir)
        recs = r1 + r2
        return recs, {"wwpro_m1": s1, "recast": s2, "total_kept": len(recs)}
    if name == "tracertraj_clean":
        recs, st = _load_tracertraj_clean(leak_filter, tracertraj_dir=tracertraj_dir)
        return recs, {"tracertraj": st, "total_kept": len(recs)}
    if name == "pooled_clean":
        r1, s1 = _load_wwpro_m1_clean(leak_filter, wwpro_path=wwpro_path)
        r2, s2 = _load_recast_clean(leak_filter, recast_dir=recast_dir)
        r3, s3 = _load_tracertraj_clean(leak_filter, tracertraj_dir=tracertraj_dir)
        recs = r1 + r2 + r3
        return recs, {"wwpro_m1": s1, "recast": s2, "tracertraj": s3, "total_kept": len(recs)}
    raise ValueError(f"Unknown training dataset: {name!r}")
