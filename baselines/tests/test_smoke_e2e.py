"""End-to-end dummy-backend smoke test covering ALL 6 methods x ALL 4 splits + resume + reporting."""
from __future__ import annotations

import json
from pathlib import Path

from baselines.report_all import aggregate_reports, main as report_main
from baselines.run_all import DEFAULT_METHODS, build_parser, resolve_settings, run_benchmark
from baselines.shared.datasets import ALL_SPLITS
from baselines.tests.test_datasets import _make_synthetic_dataset


def test_e2e_six_methods_four_splits_resume_and_report(tmp_path: Path) -> None:
    data_root = _make_synthetic_dataset(tmp_path / "data")
    out_root = tmp_path / "outputs"

    parser = build_parser()
    args = parser.parse_args(
        [
            "--backend",
            "dummy",
            "--model",
            "dummy-model",
            "--model-name",
            "dummy-e2e",
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--trace-format",
            "unified",
            "--no-gt",
            "--concurrency",
            "2",
            "--quiet",
        ]
    )
    settings = resolve_settings(args)
    rows = run_benchmark(settings)

    # 4 splits + 1 automatic ww_ag_recast124 = 5 reported split groups x 6 methods = 30 rows!
    assert len(rows) == 5 * len(DEFAULT_METHODS)

    # Verify every JSONL file exists, has valid predictions, valid orig_step_idx bounds, and non-zero tokens.
    for split in ALL_SPLITS:
        for method in DEFAULT_METHODS:
            pfile = out_root / "unified" / "no_gt" / "dummy-e2e" / split / method / "predictions.jsonl"
            assert pfile.is_file(), f"Missing {pfile}"
            lines = [json.loads(ln) for ln in pfile.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) >= 1
            for doc in lines:
                assert doc["predicted_step"] is not None, f"{split}/{method}/{doc['id']} unparsed step"
                assert 0 <= doc["predicted_step"] < doc["raw_num_steps"]
                assert doc["usage"]["total_tokens"] > 0

    # Verify clean resume: re-running executes ZERO new traces and preserves exact JSONL line counts.
    before_counts = {
        str(p): len(p.read_text(encoding="utf-8").splitlines())
        for p in out_root.rglob("predictions.jsonl")
    }
    run_benchmark(settings)
    after_counts = {
        str(p): len(p.read_text(encoding="utf-8").splitlines())
        for p in out_root.rglob("predictions.jsonl")
    }
    assert before_counts == after_counts

    # Verify report_all.py aggregates into valid JSON and Markdown tables including ww_ag_recast124.
    report_prefix = out_root / "final_summary"
    report_main(
        [
            "--output-root",
            str(out_root),
            "--data-root",
            str(data_root),
            "--save-prefix",
            str(report_prefix),
        ]
    )
    json_out = json.loads(report_prefix.with_suffix(".json").read_text(encoding="utf-8"))
    md_out = report_prefix.with_suffix(".md").read_text(encoding="utf-8")

    assert len(json_out["rows"]) == 5 * len(DEFAULT_METHODS)
    reported_splits = {r["split"] for r in json_out["rows"]}
    assert reported_splits == {"ww_hc", "ww_ag", "ww_ag_recast124", "te_m1", "te_cap"}
    for m in DEFAULT_METHODS:
        assert f"| {m} |" in md_out

    # Verify ww_ag_recast124 specifically excluded 14 and 59 (leaving 1 of 3 synthetic traces).
    rc_rows = [r for r in aggregate_reports(out_root, data_root=data_root) if r["split"] == "ww_ag_recast124"]
    assert len(rc_rows) == len(DEFAULT_METHODS)
    assert all(r["n_expected"] == 1 and r["n_completed"] == 1 for r in rc_rows)
