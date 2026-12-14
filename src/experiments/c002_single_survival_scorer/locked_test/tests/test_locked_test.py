"""Leakage and lock-resolution tests for locked_test."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.experiments.c002_single_survival_scorer.locked_test.run import MODEL_SPECS, one_test_run, resolve_locked_picks, summarise
from src.utils.outcome_core import EmbeddingDataset, build_subset_indices


def _tiny_npz(seed: int = 0, flip_test_y: bool = False) -> io.BytesIO:
    rng = np.random.default_rng(seed)
    d = 8
    prompt, steps, lens, y, fe, is_err, tid, split, ridx = [], [], [], [], [], [], [], [], []
    for sp, n_tasks in (("train_mc", 10), ("val", 6), ("test", 6)):
        for t in range(n_tasks):
            h0 = rng.standard_normal(d)
            for k in range(4):
                L = int(rng.integers(3, 6))
                s = rng.standard_normal((L, d))
                yy = int((t + k) % 2 == 0)
                f = -1 if yy == 1 else int(rng.integers(0, L))
                if sp == "test" and flip_test_y and yy == 1:
                    # change non-evaluated test traces' labels: must not affect training or val early stopping
                    yy = 1
                em = np.zeros(L, dtype=bool)
                if f >= 0:
                    em[f] = True
                prompt.append(h0)
                steps.append(s)
                lens.append(L)
                y.append(yy)
                fe.append(f)
                is_err.append(em)
                tid.append(f"{sp}:{t}")
                split.append(sp)
                ridx.append(k)
    lens_arr = np.array(lens, dtype=np.int64)
    buf = io.BytesIO()
    np.savez(
        buf,
        prompt_emb=np.stack(prompt).astype(np.float16),
        step_emb=np.concatenate(steps).astype(np.float16),
        layer=np.array(0),
        ids=np.array([f"id:{i}" for i in range(len(lens))]),
        task_id=np.array(tid),
        split=np.array(split),
        rollout_idx=np.array(ridx, dtype=np.int64),
        lengths=lens_arr,
        offsets=np.concatenate([[0], np.cumsum(lens_arr)]).astype(np.int64),
        outcome_y=np.array(y, dtype=np.int64),
        first_error_step=np.array(fe, dtype=np.int64),
        step_is_error=np.concatenate(is_err),
        step_char_lens=np.ones(int(lens_arr.sum()), dtype=np.int64),
    )
    buf.seek(0)
    return buf


@pytest.mark.parametrize("model_name", list(MODEL_SPECS))
def test_training_ignores_test_split_completely(model_name):
    ds1 = EmbeddingDataset(_tiny_npz(0), torch.device("cpu"))
    ds2 = EmbeddingDataset(_tiny_npz(0), torch.device("cpu"))
    # Corrupt every test step embedding on ds2's non-evaluated passing traces and perturb test labels on passing traces
    test_pass = np.where((ds2.split == "test") & (ds2.outcome_y == 1))[0]
    ds2.prompt_emb[test_pass] = 99.0
    _, p1, g1 = build_subset_indices(ds1, "n1000_k8", seed=0)
    _, p2, g2 = build_subset_indices(ds2, "n1000_k8", seed=0)
    r1 = one_test_run(ds1, g1, p1, model_name, seed=2, epochs=4)
    r2 = one_test_run(ds2, g2, p2, model_name, seed=2, epochs=4)
    assert r1["val_outcome_auroc"] == pytest.approx(r2["val_outcome_auroc"], abs=1e-9)
    pr = MODEL_SPECS[model_name]["primary_readout"]
    assert r1["test_step_labels"][pr]["all"]["step1"] == pytest.approx(r2["test_step_labels"][pr]["all"]["step1"], abs=1e-9)


def test_resolve_locked_picks_validates_against_allowed_models(tmp_path: Path):
    sel = {
        "rules": {
            "all_methods": {
                "gated_min_edge_excess": {
                    "per_dataset": {
                        "versaprm_L27": {"setting": "c001_value_reldrop", "readout": "reldrop"},
                        "prm800k_L27": {"setting": "factv2_g0.2_bal", "readout": "posterior"},
                    },
                    "one_setting": {
                        "versaprm_L27": {"setting": "factv2_g0.2_bal", "readout": "posterior"},
                        "prm800k_L27": {"setting": "factv2_g0.2_bal", "readout": "posterior"},
                    },
                }
            }
        }
    }
    p = tmp_path / "sel.json"
    p.write_text(json.dumps(sel))
    got = resolve_locked_picks(p, "all_methods", "gated_min_edge_excess", ["versaprm_L27", "prm800k_L27"], set(MODEL_SPECS))
    assert got["per_dataset"]["versaprm_L27"] == {"setting": "c001_value_reldrop", "readout": "reldrop"}
    assert got["per_dataset"]["prm800k_L27"] == {"setting": "factv2_g0.2_bal", "readout": "posterior"}
    assert got["one_setting"]["versaprm_L27"] == {"setting": "factv2_g0.2_bal", "readout": "posterior"}
    with pytest.raises(ValueError):
        resolve_locked_picks(p, "all_methods", "gated_min_edge_excess", ["versaprm_L27", "prm800k_L27"], {"c001_value_reldrop"})


def test_summarise_aggregates_seeds(tmp_path: Path):
    files = []
    for k, v in enumerate((0.2, 0.4)):
        f = tmp_path / f"seed{k}.json"
        f.write_text(
            json.dumps(
                {
                    "val_outcome_auroc": 0.8 + 0.1 * k,
                    "test_step_labels": {
                        "reldrop": {
                            "all": {"step1": v, "step1_pm1": v, "mrr": v, "auroc_1st": v, "offset": 0.0},
                            "early": {"step1": v, "step1_pm1": v, "mrr": v, "auroc_1st": v, "offset": 0.0},
                        }
                    },
                }
            )
        )
        files.append(f)
    s = summarise(files)
    assert s["n_seeds"] == 2
    assert s["reldrop/all/step1"]["mean"] == pytest.approx(0.3)
    assert s["reldrop/all/step1"]["std"] == pytest.approx(0.1)
