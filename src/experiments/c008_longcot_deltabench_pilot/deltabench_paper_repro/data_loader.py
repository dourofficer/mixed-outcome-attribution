"""Load DeltaBench v1 directly from data/deltabench/Deltabench_v1.csv with exact official fields.

Inputs:
    csv_path: Path to data/deltabench/Deltabench_v1.csv (1,236 rows).

Outputs:
    List of normalized record dicts matching LivingFutureLab/DeltaBench Deltabench_v1.jsonl:
    id, question, domain (task_l1), sections (list of dicts with content),
    sections_content (str formatted as 'section1: ...'), error_sections (0-indexed),
    unuseful_sections (0-indexed), target_union (0-indexed error U unuseful),
    reflection_sections (0-indexed), num_sections.
"""

from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path
from typing import Any

csv.field_size_limit(sys.maxsize)


def _parse_int_list_1idx(raw: Any, num_sections: int) -> list[int]:
    if raw is None or raw == "":
        return []
    vals = ast.literal_eval(raw) if isinstance(raw, str) else raw
    out = sorted({int(x) - 1 for x in vals if str(x).strip().lstrip("-").isdigit() and 1 <= int(x) <= num_sections})
    return out


def load_deltabench_official(csv_path: str | Path = "data/deltabench/Deltabench_v1.csv") -> list[dict[str, Any]]:
    """Read all 1,236 DeltaBench records with exact official section texts and target sets."""
    records: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            secs_raw = ast.literal_eval(row["sections"])
            section_texts = [str(s.get("content", "")).strip() for s in secs_raw]
            m = len(section_texts)
            err = _parse_int_list_1idx(row.get("reason_error_section_numbers", "[]"), m)
            unuse = _parse_int_list_1idx(row.get("reason_unuseful_section_numbers", "[]"), m)
            refl = _parse_int_list_1idx(row.get("reflection_section_numbers", "[]"), m)
            union = sorted(set(err) | set(unuse))
            sec_content = str(row.get("sections_content", "") or "")
            if not sec_content.strip():
                sec_content = "\n\n".join(f"section{i + 1}: {txt}" for i, txt in enumerate(section_texts))
            records.append(
                {
                    "id": str(row["id"]),
                    "question": str(row["question"]),
                    "domain": str(row.get("task_l1", "unknown")),
                    "origin": str(row.get("origin", "unknown")),
                    "num_sections": m,
                    "section_texts": section_texts,
                    "sections_content": sec_content,
                    "error_sections": err,
                    "unuseful_sections": unuse,
                    "target_union": union,
                    "reflection_sections": refl,
                }
            )
    return records
