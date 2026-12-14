"""Equivalence checks for the C001 reference wrappers in factorised_v2."""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch

from src.experiments.c002_single_survival_scorer.factorised_v2.run import one_run
from src.utils.outcome_core import EmbeddingDataset, build_subset_indices
from src.utils.step_mlp_scorers import train_m1_stepmlp, train_m3_variant


def _tiny_dataset() -> EmbeddingDataset:
    rng = np.random.default_rng(0)
    d = 8
    prompt, steps, lens, y, fe, is_err, tid, split, ridx = [], [], [], [], [], [], [], [], []
    for sp, n_tasks in (("train_mc", 12), ("val", 8)):
        for t in range(n_tasks):
            h0 = rng.standard_normal(d)
            for k in range(4):
                L = int(rng.integers(3, 6))
                s = rng.standard_normal((L, d))
                yy = int((t + k) % 2 == 0)
                f = -1 if yy == 1 else int(rng.integers(0, L))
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
    return EmbeddingDataset(buf, torch.device("cpu"))


def test_c001_value_probe_wrapper_matches_train_m1_stepmlp():
    ds = _tiny_dataset()
    _, p_hat, groups = build_subset_indices(ds, "n1000_k8", seed=0)
    val_idx = ds.get_indices("val")
    lab_idx, fe, lens, err_masks = ds.get_eval_subset("val")
    ref = train_m1_stepmlp(ds, groups, p_hat, val_idx, lab_idx, fe, lens, err_masks, seed=3, epochs=4)
    got = one_run(ds, groups, {"kind": "value_probe"}, seed=3, epochs=4)
    assert got["val_outcome_auroc"] == pytest.approx(ref["val_outcome_auroc"], abs=1e-6)
    assert got["val_step_labels"]["reldrop"]["all"]["step1"] == pytest.approx(ref["reldrop"]["all"]["step1"], abs=1e-6)
    assert "reldrop_first" in got["label_free"] and "val_terminal_nll" in got


def test_c001_terminal_survival_spec_matches_train_m3_stepmlp():
    ds = _tiny_dataset()
    _, _, groups = build_subset_indices(ds, "n1000_k8", seed=0)
    val_idx = ds.get_indices("val")
    lab_idx, fe, lens, err_masks = ds.get_eval_subset("val")
    ref = train_m3_variant(ds, groups, val_idx, lab_idx, fe, lens, err_masks, "M3-StepMLP", seed=3, lam_sparse=0.05, epochs=4)
    spec = {
        "kind": "survival",
        "factorised": False,
        "gamma": 0.0,
        "use_prior": False,
        "anchor_prompt": False,
        "balance_outcomes": False,
        "lam_sparse": 0.05,
        "pair": "none",
    }
    got = one_run(ds, groups, spec, seed=3, epochs=4)
    assert got["val_outcome_auroc"] == pytest.approx(ref["val_outcome_auroc"], abs=1e-6)
    assert got["val_step_labels"]["posterior"]["all"]["step1"] == pytest.approx(ref["survival"]["all"]["step1"], abs=1e-6)
    assert got["val_step_labels"]["hazard"]["all"]["step1"] == pytest.approx(ref["noisyor"]["all"]["step1"], abs=1e-6)
    assert "posterior_first" in got["label_free"] and "val_terminal_nll" in got
