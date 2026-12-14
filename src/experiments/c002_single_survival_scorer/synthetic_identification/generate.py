"""Synthetic traces with one planted first-error step, written in the format of the step-embedding files.

Inputs
    the content of setup/dataset/synthetic_planted_errors_v1.yaml, a condition name and a seed
Outputs
    generate(...)        the arrays of one dataset (same keys as the embedding files that EmbeddingDataset reads)
    solve_bias(...)      the hazard bias that gives a pass rate

A trace passes if and only if no step errs, so the survival assumption holds exactly and the first error is known.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def solve_bias(pass_rate: float, t_min: int, t_max: int) -> float:
    """Bias b with E[(1 - sigmoid(b + d))^T] = pass_rate for d ~ N(0, 1) and T uniform on t_min..t_max."""
    d = np.random.default_rng(12345).standard_normal(20000)[:, None]
    lengths = np.arange(t_min, t_max + 1)[None, :]
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean((1.0 - _sigmoid(mid + d)) ** lengths) > pass_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate(setup: dict, condition: str, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    cond, sig, dim = setup["conditions"][condition], setup["signals"], int(setup["dim"])
    t_min, t_max = int(setup["steps"]["min"]), int(setup["steps"]["max"])
    bias = solve_bias(float(cond["pass_rate"]), t_min, t_max)
    u_diff, u_err, u_carry, u_ans = np.eye(dim)[:4]

    prompt, steps, lengths, y, first, is_err, task_id, split, rollout = [], [], [], [], [], [], [], [], []
    for split_name, spec in setup["splits"].items():
        for task in range(int(spec["tasks"])):
            diff = rng.standard_normal()
            h0 = rng.standard_normal(dim) + sig["difficulty_prompt"] * diff * u_diff
            hazard = _sigmoid(bias + diff)
            for k in range(int(spec["k"])):
                T = int(rng.integers(t_min, t_max + 1))
                errs = np.where(rng.random(T) < hazard)[0]
                fe = int(errs[0]) if len(errs) else -1
                h, states = h0, []
                for t in range(T):
                    h = 0.7 * h + rng.standard_normal(dim) + sig["difficulty_step"] * diff * u_diff
                    if t == fe:
                        h = h + sig["error"] * u_err
                    if fe >= 0 and t > fe:
                        h = h + sig["carry"] * u_carry
                    if t == T - 1:
                        h = h + float(cond["reveal"]) * (1.0 if fe < 0 else -1.0) * u_ans
                    states.append(h)
                mask = np.zeros(T, dtype=bool)
                if fe >= 0:
                    mask[fe] = True
                prompt.append(h0)
                steps.append(np.stack(states))
                lengths.append(T)
                y.append(int(fe < 0))
                first.append(fe)
                is_err.append(mask)
                task_id.append(f"{split_name}:{task}")
                split.append(split_name)
                rollout.append(k)

    lengths_arr = np.array(lengths, dtype=np.int64)
    n = len(lengths)
    return {
        "prompt_emb": np.stack(prompt).astype(np.float16),
        "step_emb": np.concatenate(steps).astype(np.float16),
        "layer": np.array(0),
        "ids": np.array([f"syn:{i}" for i in range(n)]),
        "task_id": np.array(task_id),
        "split": np.array(split),
        "rollout_idx": np.array(rollout, dtype=np.int64),
        "lengths": lengths_arr,
        "offsets": np.concatenate([[0], np.cumsum(lengths_arr)]).astype(np.int64),
        "outcome_y": np.array(y, dtype=np.int64),
        "first_error_step": np.array(first, dtype=np.int64),
        "step_is_error": np.concatenate(is_err),
        "step_char_lens": np.ones(int(lengths_arr.sum()), dtype=np.int64),
    }
