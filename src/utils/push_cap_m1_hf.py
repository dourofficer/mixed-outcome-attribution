"""Package and upload standardized C010 CaptainAgent + Magentic-One dataset versions to Hugging Face (`nguyenthanhdo/cap-m1`).

Inputs
    --repo-id           target Hugging Face dataset repository (default: nguyenthanhdo/cap-m1)
    --staging-dir       local staging folder on disk/scratch for Parquet shards & README.md
    --private           create repo as private if set (default: False, matching trajectories-v3-clean; 0 eval/GAIA/AB rows)
    --dry-run           build local Parquet staging directory and verify schemas/counts without uploading

Outputs
    Multi-config Hugging Face dataset at `nguyenthanhdo/cap-m1` containing:
      - `default` / `v26_joint_5k4`: 5,400 train (2,400 Cap + 3,000 M1, BCB=2.6%, 100% mixed) + 1,104 dual-view validation
      - `v26_captain_2k4`:           2,400 Captain train + 516 dual-view validation (StandardizeV2.6)
      - `v26_m1_3k`:                 3,000 M1 train + 588 dual-view validation (StandardizeV2.6)
      - `v26_joint_6k`:              6,000 train (3,000 Cap + 3,000 M1, 50/50 split) + 1,104 dual-view validation
      - `v25_captain_4k`:            4,000 Captain train + 880 dual-view validation (StandardizeV2.5, Select-next-speaker omitted)
      - `v24_m1_4k`:                 4,000 M1 train + 880 dual-view validation (StandardizeV2.4, full Updated Ledger JSON)
      - `v24_captain_4k`:            4,000 Captain train + 880 dual-view validation (StandardizeV2.4)
      - `v32_raw_captain`:           unrendered upstream trajectories-v3.2-captain (train 2,056 / pool 4,864 / validation 290)
      - `v32_raw_m1`:                unrendered upstream trajectories-v3.2-m1 (train 2,504 / pool 5,112 / validation 296)
      - `audits/*.json`, `summary.json`, and `README.md` Dataset Card
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

from huggingface_hub import HfApi
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
SYN_ROOT = REPO.parent / "multi-step-synthetic"

STEP_TYPE = pa.struct(
    [
        ("index", pa.int64()),
        ("agent", pa.string()),
        ("content", pa.string()),
    ]
)

STANDARDIZED_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("raw_id", pa.string()),
        ("system", pa.string()),
        ("view", pa.string()),
        ("task_id", pa.string()),
        ("source", pa.string()),
        ("bucket", pa.string()),
        ("gen_era", pa.string()),
        ("serp_bucket", pa.string()),
        ("base_table", pa.string()),
        ("outcome_y", pa.int64()),
        ("k", pa.int64()),
        ("prompt", pa.string()),
        ("n_steps", pa.int64()),
        ("last_step_chars", pa.int64()),
        ("steps", pa.list_(STEP_TYPE)),
    ]
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def _normalize_standardized_row(r: dict[str, Any], *, default_system: str) -> dict[str, Any]:
    steps_raw = r.get("steps") or []
    steps_norm = [
        {
            "index": int(i),
            "agent": str(s.get("agent") or s.get("source") or "Agent"),
            "content": str(s.get("content") or ""),
        }
        for i, s in enumerate(steps_raw)
    ]
    sys_val = str(r.get("system") or default_system).lower()
    if "cap" in sys_val:
        sys_val = "captain"
    elif "m1" in sys_val or "magentic" in sys_val:
        sys_val = "m1"
    rid = str(r.get("id") or "")
    raw_id = str(r.get("raw_id") or rid.split("::")[0] if "::" in rid else rid)
    last_chars = len(steps_norm[-1]["content"]) if steps_norm else 0
    return {
        "id": rid,
        "raw_id": raw_id,
        "system": sys_val,
        "view": str(r.get("view") or ""),
        "task_id": str(r.get("task_id") or ""),
        "source": str(r.get("source") or ""),
        "bucket": str(r.get("bucket") or ""),
        "gen_era": str(r.get("gen_era") or "v3.1"),
        "serp_bucket": str(r.get("serp_bucket") or r.get("serp_engine") or "no_serp"),
        "base_table": str(r.get("base_table") or ""),
        "outcome_y": int(r.get("outcome_y", 0)),
        "k": int(r.get("k", 0) or 0),
        "prompt": str(r.get("prompt") or r.get("question_raw") or ""),
        "n_steps": len(steps_norm),
        "last_step_chars": int(r.get("last_step_chars") or last_chars),
        "steps": steps_norm,
    }


def _write_standardized_parquet(rows: Sequence[dict[str, Any]], out_path: Path, *, default_system: str) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    norm_rows = [_normalize_standardized_row(r, default_system=default_system) for r in rows]
    # Guard against accidental official eval benchmark rows (which have gt_orig / gt_local and no task_id/source)
    for nr, raw in zip(norm_rows, rows):
        if "gt_orig" in raw or "mistake_step" in raw:
            raise ValueError(f"Refusing to export official eval benchmark record: {nr['id']}")
        if nr["source"] in ("gaia", "assistantbench"):
            raise ValueError(f"Refusing to export quarantined GAIA/AssistantBench record: {nr['id']}")
    table = pa.Table.from_pylist(norm_rows, schema=STANDARDIZED_SCHEMA)
    pq.write_table(table, out_path, compression="zstd")
    n_pass = sum(1 for x in norm_rows if x["outcome_y"] == 1)
    n_tasks = len({(x["system"], x["task_id"]) for x in norm_rows})
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    return {
        "rows": len(norm_rows),
        "n_pass": n_pass,
        "n_fail": len(norm_rows) - n_pass,
        "unique_tasks": n_tasks,
        "size_mb": size_mb,
    }


def _build_readme(summary: dict[str, dict[str, Any]]) -> str:
    yaml_lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "- text-classification",
        "- text-generation",
        "language:",
        "- en",
        "tags:",
        "- multi-agent",
        "- failure-attribution",
        "- multiple-instance-learning",
        "- captain-agent",
        "- magentic-one",
        "- qwen3.5",
        "configs:",
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        "    path: v26_joint_5k4/train-00000-of-00001.parquet",
        "  - split: validation",
        "    path: v26_joint_5k4/validation-00000-of-00001.parquet",
    ]
    std_cfgs = [
        "v26_joint_5k4",
        "v26_captain_2k4",
        "v26_m1_3k",
        "v26_joint_6k",
        "v25_captain_4k",
        "v24_m1_4k",
        "v24_captain_4k",
    ]
    for cfg in std_cfgs:
        yaml_lines.extend(
            [
                f"- config_name: {cfg}",
                "  data_files:",
                "  - split: train",
                f"    path: {cfg}/train-00000-of-00001.parquet",
                "  - split: validation",
                f"    path: {cfg}/validation-00000-of-00001.parquet",
            ]
        )
    for rcfg in ("v32_raw_captain", "v32_raw_m1"):
        yaml_lines.extend(
            [
                f"- config_name: {rcfg}",
                "  data_files:",
                "  - split: train",
                f"    path: {rcfg}/train-00000-of-00001.parquet",
                "  - split: pool",
                f"    path: {rcfg}/pool-00000-of-00001.parquet",
                "  - split: validation",
                f"    path: {rcfg}/validation-00000-of-00001.parquet",
            ]
        )
    yaml_lines.append("---")

    table_rows = []
    descriptions = {
        "v26_joint_5k4": "**Recommended (`default`)** — `StandardizeV2.6` Joint `2,400` Captain + `3,000` M1 (`100%` mixed tasks, `BCB = 2.6%`, `musique = 10.0%`, defect-purged `v3.2`)",
        "v26_captain_2k4": "`StandardizeV2.6` CaptainAgent-only `2,400` (`50/50` `ww_ag_view_merged` & `te_cap_view_v25`, `BCB = 5.8%`, `0` proxy/speaker-select/FN defects)",
        "v26_m1_3k": "`StandardizeV2.6` Magentic-One-only `3,000` (`50/50` `ww_hc_view` & `te_m1_view_v24`, `BCB = 0.0%`, `94%` WebSurfer/FileSurfer/research)",
        "v26_joint_6k": "`StandardizeV2.6` 50/50 Joint `3,000` Captain + `3,000` M1 (`6,000` rows, `BCB = 12.3%`, `100%` mixed tasks)",
        "v25_captain_4k": "`StandardizeV2.5` CaptainAgent `4,000` (`v3.1`, AutoGen `\"Select next speaker:\"` routing turns omitted from `te_cap_view`)",
        "v24_m1_4k": "`StandardizeV2.4` Magentic-One `4,000` (`v3.1`, full `Updated Ledger` JSON preserved in `ww_hc_view` & `te_m1_view_v24`)",
        "v24_captain_4k": "`StandardizeV2.4` CaptainAgent `4,000` (`v3.1`, pre-speaker-selection omission baseline)",
    }
    for cfg in std_cfgs:
        tr = summary[cfg]["train"]
        va = summary[cfg]["validation"]
        table_rows.append(
            f"| `{cfg}` | `{tr['rows']}` (`{tr['n_pass']}P / {tr['n_fail']}F`) | `{tr['unique_tasks']}` | `{va['rows']}` | `{round(tr['size_mb'] + va['size_mb'], 1)} MB` | {descriptions[cfg]} |"
        )

    body = [
        "",
        "# nguyenthanhdo/cap-m1 — Multi-Agent Mixed-Outcome Attribution Datasets (CaptainAgent & Magentic-One)",
        "",
        "Versioned, zero-leakage multi-agent trajectory datasets for **outcome-only step-level failure attribution** across **CaptainAgent** (AutoGen group-chat) and **Magentic-One** (`WebSurfer`, `FileSurfer`, `Coder`, `ComputerTerminal`, `Orchestrator`), generated with `Qwen/Qwen3.5-27B` and standardized across Campaign C010 (`StandardizeV2.4` → `StandardizeV2.5` → `StandardizeV2.6`).",
        "",
        "- **Strictly binary outcome supervision (`outcome_y ∈ {0, 1}`):** `0` step-level labels.",
        "- **Strictly zero evaluation leakage:** `0` task or normalized-question overlap with GAIA, AssistantBench, Who&When (`WW-HC`, `WW-AG`), or TraceElephant (`TE-M1`, `TE-Cap`). All official benchmark test files and `gaia_ab_tagged` rollouts are excluded.",
        "- **Dual-view benchmark alignment:** Each task is deterministically assigned to its benchmark-aligned view (`ww_ag_view_merged` or `te_cap_view_v25` for CaptainAgent; `ww_hc_view` or `te_m1_view_v24` for Magentic-One, with `100%` cached RapidOCR on browser screenshots and full JSON progress ledgers).",
        "",
        "## Standardized Dataset Versions",
        "",
        "| Config | Train Rows (`Pass / Fail`) | Train Tasks | Val Rows (Dual-View) | Parquet Size | Description |",
        "| --- | :---: | :---: | :---: | :---: | --- |",
        *table_rows,
        "",
        "### Upstream Unrendered `v3.2` Clean Pools",
        "",
        "- `v32_raw_captain`: `train` (`2,056` exact 1:1 rows), `pool` (`4,864` clean 100%-mixed rows), `validation` (`290` rows).",
        "- `v32_raw_m1`: `train` (`2,504` exact 1:1 rows), `pool` (`5,112` clean 100%-mixed rows w/ `100%` RapidOCR + embedded `m1_ledgers` & `m1_ws_calls`), `validation` (`296` rows).",
        "",
        "## Version Lineage (`V2.4 → V2.5 → V2.6`)",
        "",
        "1. **`StandardizeV2.4` (`v24_m1_4k`, `v24_captain_4k`):** Lossless path/base64/wrapper hygiene, symmetric SERP brand canonicalization, inline `[Computer_terminal]` merging on `ww_ag_view_merged`, and full `Updated Ledger:\\n{JSON}` preservation on both `ww_hc_view` and `te_m1_view_v24`.",
        "2. **`StandardizeV2.5` (`v25_captain_4k`):** Strips AutoGen GroupChatManager `\"Select next speaker: <Agent>\"` routing turns from `te_cap_view` (matching `WW-AG` transcript convention and eliminating role-routing sawtooth).",
        "3. **`StandardizeV2.6` (`v26_joint_5k4` [`default`], `v26_captain_2k4`, `v26_m1_3k`, `v26_joint_6k`):** Built from `trajectories-v3.2` (`v4_fresh` + `v3.1_clean`, 15 task sources including `frames`, `dsqa`, `webwalkerqa`, `taskcraft`, `fanoutqa`, `hotpotqa`, `2wikimultihopqa`, `qasper_pdf`, `kramabench`, `databench_xlsx`, `scibench`, `dabench`). Purges 4 spotcheck-identified defects: (a) outer-proxy `n_gc == 0` non-group-chat Captain rollouts, (b) aborted `Select next speaker: <Answer>` turns, (c) deterministic-grader false-negative `FAIL` collisions against gold answers, and (d) cross-system `train ∩ val` task overlaps for leak-free joint `Captain + M1` training. Every `(system, gen_era, source, serp_bucket)` cell is exact `1:1` pass/fail (`AUROC = 0.5000`, `len_only_auroc = 0.4976`).",
        "",
        "## Quick Usage",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        "# Load recommended Joint 5.4K StandardizeV2.6 dataset (2.4K Captain + 3.0K M1)",
        "ds = load_dataset('nguyenthanhdo/cap-m1')  # or name='v26_joint_5k4'",
        "print(ds['train'][0].keys())",
        "",
        "# Load system-specific or historical versions",
        "ds_cap = load_dataset('nguyenthanhdo/cap-m1', 'v26_captain_2k4')",
        "ds_m1  = load_dataset('nguyenthanhdo/cap-m1', 'v26_m1_3k')",
        "ds_v25 = load_dataset('nguyenthanhdo/cap-m1', 'v25_captain_4k')",
        "```",
        "",
        "## Standardized Schema",
        "",
        "- `id` (`string`): unique view-qualified trajectory ID (`<raw_id>::<view>`).",
        "- `raw_id` (`string`): upstream rollout identifier.",
        "- `system` (`string`): `'captain'` or `'m1'`.",
        "- `view` (`string`): `'ww_ag_view_merged'`, `'te_cap_view_v25'`, `'ww_hc_view'`, or `'te_m1_view_v24'`.",
        "- `task_id` (`string`): `<source>/<task_uid>`.",
        "- `source`, `bucket`, `gen_era`, `serp_bucket`, `base_table` (`string`): task domain & stratification metadata.",
        "- `outcome_y` (`int64`): binary trajectory outcome (`1` = pass, `0` = fail).",
        "- `k` (`int64`): rollout index within task.",
        "- `prompt` (`string`): cleaned user task prompt (used for prompt prior $z_0$).",
        "- `n_steps`, `last_step_chars` (`int64`): step count and final-step character length.",
        "- `steps` (`list<struct<index: int64, agent: string, content: string>>`): chronologically ordered agent steps.",
        "",
    ]
    return "\n".join(yaml_lines + body)


def build_and_push_cap_m1_hf(
    *,
    repo_id: str = "nguyenthanhdo/cap-m1",
    staging_dir: Path,
    private: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    p_v24 = REPO / "assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepared_4k_v24"
    p_v25 = REPO / "assets/experiments/c010_agentic_mil_full/p234_method_design/prepared_4k_v25"
    p_v26_6k = REPO / "assets/experiments/c010_agentic_mil_full/prepared_6k_v26"
    p_v26_5k4 = REPO / "assets/experiments/c010_agentic_mil_full/prepared_5k4_v26"

    v26_val_cap = _read_jsonl(p_v26_5k4 / "captain/val_clean_ww_ag_view.jsonl") + _read_jsonl(
        p_v26_5k4 / "captain/val_clean_te_cap_view.jsonl"
    )
    v26_val_m1 = _read_jsonl(p_v26_5k4 / "m1/val_clean_ww_hc_view.jsonl") + _read_jsonl(
        p_v26_5k4 / "m1/val_clean_te_m1_view_v24.jsonl"
    )
    v26_val_joint = v26_val_cap + v26_val_m1

    v25_val_cap = _read_jsonl(p_v25 / "captain/val_clean_ww_ag_view.jsonl") + _read_jsonl(
        p_v25 / "captain/val_clean_te_cap_view.jsonl"
    )
    v24_val_m1 = _read_jsonl(p_v24 / "m1/val_clean_ww_hc_view.jsonl") + _read_jsonl(
        p_v24 / "m1/val_clean_te_m1_view_v22.jsonl"
    )
    v24_val_cap = _read_jsonl(p_v24 / "captain/val_clean_ww_ag_view.jsonl") + _read_jsonl(
        p_v24 / "captain/val_clean_te_cap_view.jsonl"
    )

    specs: list[tuple[str, str, list[dict[str, Any]], list[dict[str, Any]]]] = [
        ("v26_joint_5k4", "joint", _read_jsonl(p_v26_5k4 / "joint/train_5k4_v26.jsonl"), v26_val_joint),
        ("v26_captain_2k4", "captain", _read_jsonl(p_v26_5k4 / "captain/train_v26.jsonl"), v26_val_cap),
        ("v26_m1_3k", "m1", _read_jsonl(p_v26_5k4 / "m1/train_v26.jsonl"), v26_val_m1),
        ("v26_joint_6k", "joint", _read_jsonl(p_v26_6k / "joint/train_6k_v26.jsonl"), v26_val_joint),
        ("v25_captain_4k", "captain", _read_jsonl(p_v25 / "captain/clean_hybrid_75_25_fixed_dual.jsonl"), v25_val_cap),
        ("v24_m1_4k", "m1", _read_jsonl(p_v24 / "m1/clean_hybrid_75_25_fixed_dual.jsonl"), v24_val_m1),
        ("v24_captain_4k", "captain", _read_jsonl(p_v24 / "captain/clean_hybrid_75_25_fixed_dual.jsonl"), v24_val_cap),
    ]

    summary: dict[str, dict[str, Any]] = {}
    for cfg_name, sys_default, tr_rows, va_rows in specs:
        tr_st = _write_standardized_parquet(
            tr_rows, staging_dir / cfg_name / "train-00000-of-00001.parquet", default_system=sys_default
        )
        va_st = _write_standardized_parquet(
            va_rows, staging_dir / cfg_name / "validation-00000-of-00001.parquet", default_system=sys_default
        )
        summary[cfg_name] = {"train": tr_st, "validation": va_st}

    # Copy upstream unrendered v3.2 clean Parquet snapshots (excluding gaia_ab_tagged!)
    for rcfg, src_dir in [
        ("v32_raw_captain", SYN_ROOT / "trajectories-v3.2-captain"),
        ("v32_raw_m1", SYN_ROOT / "trajectories-v3.2-m1"),
    ]:
        (staging_dir / rcfg).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "train.parquet", staging_dir / rcfg / "train-00000-of-00001.parquet")
        shutil.copy2(src_dir / "train_pool_clean.parquet", staging_dir / rcfg / "pool-00000-of-00001.parquet")
        shutil.copy2(src_dir / "val_mixed_clean.parquet", staging_dir / rcfg / "validation-00000-of-00001.parquet")
        summary[rcfg] = {
            "train_mb": round((staging_dir / rcfg / "train-00000-of-00001.parquet").stat().st_size / 1e6, 2),
            "pool_mb": round((staging_dir / rcfg / "pool-00000-of-00001.parquet").stat().st_size / 1e6, 2),
            "val_mb": round((staging_dir / rcfg / "validation-00000-of-00001.parquet").stat().st_size / 1e6, 2),
        }

    # Copy audit & manifest JSONs
    aud_dir = staging_dir / "audits"
    aud_dir.mkdir(parents=True, exist_ok=True)
    for dst_name, src_p in [
        ("v24_upgrade_audit.json", p_v24 / "v24_upgrade_audit.json"),
        ("v25_upgrade_audit.json", p_v25 / "v25_upgrade_audit.json"),
        ("v26_6k_curation_audit.json", p_v26_6k / "v26_curation_audit.json"),
        ("v26_5k4_curation_audit.json", p_v26_5k4 / "v26_curation_audit.json"),
        ("v32_captain_manifest.json", SYN_ROOT / "trajectories-v3.2-captain/manifest.json"),
        ("v32_captain_audit.json", SYN_ROOT / "trajectories-v3.2-captain/audit.json"),
        ("v32_m1_manifest.json", SYN_ROOT / "trajectories-v3.2-m1/manifest.json"),
        ("v32_m1_audit.json", SYN_ROOT / "trajectories-v3.2-m1/audit.json"),
    ]:
        if src_p.is_file():
            shutil.copy2(src_p, aud_dir / dst_name)

    (staging_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (staging_dir / "README.md").write_text(_build_readme(summary), encoding="utf-8")

    if not dry_run:
        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(staging_dir),
            commit_message="Upload C010 CaptainAgent + Magentic-One standardized dataset versions (V2.4, V2.5, V2.6 5.4K/6K + v3.2 pools)",
        )

    return {
        "repo_id": repo_id,
        "private": private,
        "dry_run": dry_run,
        "elapsed_sec": round(time.time() - t0, 2),
        "configs": list(summary.keys()),
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package and push C010 dataset versions to Hugging Face.")
    ap.add_argument("--repo-id", default="nguyenthanhdo/cap-m1")
    ap.add_argument("--staging-dir", type=Path, default=Path("/local/thanhdo/hf_staging_cap_m1"))
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    res = build_and_push_cap_m1_hf(
        repo_id=args.repo_id,
        staging_dir=args.staging_dir,
        private=args.private,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
