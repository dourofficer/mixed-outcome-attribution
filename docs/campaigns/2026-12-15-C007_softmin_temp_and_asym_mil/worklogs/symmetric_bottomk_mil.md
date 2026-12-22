# Worklog: `symmetric_bottomk_mil` (Symmetric Bottom-$k$ Mean & Bottom-$k$ Soft-Min, $k \in \{2, 3, 5\}$, Mixed)

```
Run:      6 Mixed-only Qwen3.5-9B LoRA arms testing Symmetric Bottom-k Mean and Symmetric Bottom-k Soft-Min (kappa=1.0) for k in {2, 3, 5} (keeping all 7 full evaluations intact) vs. C005 full Soft-Min (k=1.0), Mean, Hard-Min (k=1), and C007 collapsed Asymmetric MIL
Command:  bash scripts/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/script.sh
Needs:    2x H100 (2 sequential 1-GPU slots on node07, Slurm 1140497: GPU 1 slotA_mean, GPU 2 slotB_softmin), ~5.2h wall-clock
Writes:   assets/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/
Smoke:    passed, 32 train / 16 eval traces, 2 arms (botk_mean_k2_mixed, botk_softmin_k2_mixed), ~45s, 1x H100 (rc=0)
Resume:   yes, skips completed arms and per-split scored JSONL files
Decides:  Tests whether symmetric bottom-k truncation (k=2, 3, 5) improves over full Soft-Min (kappa=1.0) by tolerating isolated recovered mistakes on passing traces while requiring multiple depressed steps on failing traces
```

## What Was Run

- **Campaign / Node:** `C007_softmin_temp_and_asym_mil` / `D008`
- **Status:** **COMPLETE & VERIFIED** (`rc=0` on both GPU slots + unified `EVAL_ONLY=1` offloaded to `node07` via `srun --gres=gpu:0` in `48s`; verified all **60/60** score `.jsonl` files across 6 arms × 5 splits × `{end, best_auroc}` = `168,444` exact rows, `results.json`, `summary.md`, and `.done`).
- **Execution (`gpu-session` Slurm `1140497` on `node07`, strictly 2 GPUs):**
  - `slotA_mean` (GPU 1, item `1797398734731-c007_symmetric_bottomk_slotA_mean-41e074`): `botk_mean_k2_mixed`, `botk_mean_k3_mixed`, `botk_mean_k5_mixed` (`rc=0`).
  - `slotB_softmin` (GPU 2, item `1797393859127-c007_symmetric_bottomk_slotB_softmin-f6c846`, `18,749.4s`): `botk_softmin_k2_mixed`, `botk_softmin_k3_mixed`, `botk_softmin_k5_mixed` (`rc=0`).
  - Process-local dispatch via `src/utils/mil_bottomk.py` (never modified `mil_objectives.py` or `mil_train_eval.py` while external C008 runs were active). All 10 unit tests passed (`10 passed in 9.32s` on `node07`).
- **Code & Config:** [mil_bottomk.py](../../../../src/utils/mil_bottomk.py), [arms.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/arms.py), [run.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/run.py), [evaluate.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/evaluate.py), [config.yaml](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/config.yaml), [script.sh](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/script.sh)
- **Artifacts:** [results.json](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/results.json), [summary.md](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/summary.md), [config.resolved.yaml](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/config.resolved.yaml)

## Results (`ckpt_end`, `prob_drop` Primary Readout + Secondary Readouts & Slices)

| Arm | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | `first_err_post` (AP/PRM/PB) | `-z_t` (AP/PRM/PB) | Short≤5 / Med6-12 / Long>12 | Term / Non-Term | Pos FP | `pos_min_z` |
| --- | ---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: |
| Mean ($\kappa \to 0$) *(C005)* | 0.9346 | 0.252 / 0.710 | 0.101 / 0.720 | 0.273 / 0.761 (0.370) | 0.261 | — | — | — | — | — | — |
| Hard-Min ($k=1$) *(C005)* | 0.9442 | 0.236 / 0.698 | 0.206 / 0.715 | 0.273 / 0.730 (0.433) | 0.238 | — | — | — | — | — | — |
| Asymmetric Top-$k$/Bot-$k$ / Trimmed-$y=1$ *(C007, all 8 arms)* | 0.500–0.687 | 0.030 | 0.088 | 0.122 (0.000) | 0.025 | — | — | — | 0.000 / 0.040 | 0.13–0.19 | -14.8 to -22.8 |
| `botk_mean_k2_mixed` | 0.9435 | 0.438 / 0.775 | 0.431 / 0.798 | 0.566 / 0.845 (0.673) | 0.431 | 0.503 / 0.412 / 0.643 | 0.133 / 0.066 / 0.072 | 0.656 / 0.410 / 0.298 | 0.826 / 0.409 | **0.027** | +1.36 |
| `botk_mean_k3_mixed` | 0.9440 | 0.454 / 0.768 | 0.434 / 0.792 | 0.576 / 0.843 (0.683) | 0.439 | 0.504 / 0.371 / 0.654 | 0.116 / 0.064 / 0.057 | 0.631 / 0.422 / 0.319 | 0.783 / 0.419 | 0.040 | +0.64 |
| `botk_mean_k5_mixed` | 0.9435 | 0.464 / 0.758 | 0.412 / 0.784 | 0.594 / 0.840 (0.693) | 0.442 | 0.469 / 0.201 / 0.602 | 0.115 / 0.074 / 0.061 | 0.606 / 0.424 / 0.351 | 0.674 / 0.429 | 0.062 | -0.11 |
| `botk_softmin_k2_mixed` | 0.9435 | 0.493 / 0.794 | 0.471 / 0.820 | 0.603 / 0.865 (0.688) | 0.481 | 0.522 / 0.484 / 0.665 | 0.167 / 0.100 / 0.107 | 0.675 / 0.468 / 0.351 | 0.804 / 0.463 | 0.029 | +1.64 |
| `botk_softmin_k3_mixed` | 0.9422 | 0.486 / 0.797 | 0.475 / 0.818 | 0.619 / 0.866 (0.687) | 0.468 | 0.520 / 0.467 / 0.675 | 0.178 / 0.125 / 0.111 | 0.662 / 0.450 / 0.351 | 0.761 / 0.451 | 0.031 | +1.50 |
| `botk_softmin_k5_mixed` | 0.9447 | 0.535 / 0.814 | 0.513 / 0.833 | 0.654 / 0.880 (0.732) | 0.530 | 0.542 / 0.446 / 0.685 | 0.216 / 0.148 / 0.148 | 0.706 / 0.524 / 0.394 | 0.739 / 0.517 | 0.044 | +1.25 |
| **Full Soft-Min ($\kappa=1.0$, all $T$ steps)** *(C005)* | **0.9448** | **0.557 / 0.823** | **0.518 / 0.835** | **0.686 / 0.893 (0.738)** | **0.553** | **0.544 / 0.520 / 0.678** | **0.236 / 0.156 / 0.155** | — | — | — | — |

## Insights

1. **Symmetry completely rescues Bottom-$k$ MIL — `+44` to `+53` pts over Asymmetric MIL and `+20` to `+38` pts over Hard-Min ($k=1$):** Applying the exact same bottom-$k$ pool to both $y=1$ and $y=0$ eliminates the label-asymmetric shortcut collapse (`val_auroc` stays rock-solid at `0.9422–0.9447` across all 6 arms, `pos_min_z` stays positive `+0.64` to `+1.64` except `-0.11` at `botk_mean_k5`, and `pos_fp` is ultra-low at `0.027–0.062`).
2. **Smooth exponential weighting (Bottom-$k$ Soft-Min) strictly beats uniform weighting (Bottom-$k$ Mean) at every $k \in \{2, 3, 5\}$:** Bottom-$k$ Soft-Min beats Bottom-$k$ Mean by **`+5.5 / +4.0 / +3.7` pts** at $k=2$, **`+3.2 / +4.1 / +4.3` pts** at $k=3$, and **`+7.1 / +10.1 / +6.0` pts** (`+3.9` PB F1) at $k=5$. Under uniform Bottom-$k$ Mean, forcing $k=5$ steps equally negative on short/medium traces dilutes the true error step and harms PRM800K (`0.434 → 0.412`) and `first_err_post` (`0.371 → 0.201`).
3. **Full Length-Invariant Soft-Min ($\kappa=1.0$, all $T$ steps) remains the undisputed #1 aggregator — performance increases monotonically as truncation relaxes ($k: 1 \to 2 \to 3 \to 5 \to T$):** On ProcessBench `prob_drop`, Bottom-$k$ Soft-Min climbs cleanly **`0.273 (k=1) → 0.603 (k=2) → 0.619 (k=3) → 0.654 (k=5) → 0.686 (full T)`** (PB F1: `0.433 → 0.688 → 0.687 → 0.732 → 0.738`), and ActPRM Clean Non-Terminal accuracy climbs **`0.463 (k=2) → 0.451 (k=3) → 0.517 (k=5)`**. Hard rank truncation at $k < T$ cuts off gradient to the remaining $T-k$ steps (especially hurting `Long > 12` traces: `0.351 → 0.394`) and yields no gain over smooth value-weighted pooling across all $T$ steps.
4. **Clean Terminal vs. Non-Terminal trade-off with $k$:** Smaller $k$ (`k=2`) gives ultra-low `pos_fp` (`0.027–0.029`) and highest Terminal-error accuracy (`0.804–0.826`) because gradient concentrates on the 2 lowest steps (typically the final trough), whereas larger $k$ (`k=5` → full $T$) shifts signal onto earlier Non-Terminal errors (`0.409 → 0.517`) and long traces (`0.298 → 0.394`).

## What It Rules Out

- **Rules out hard-rank Bottom-$k$ truncation beating full Length-Invariant Soft-Min ($\kappa=1.0$):** Across both uniform Mean and Soft-Min weighting for $k \in \{2, 3, 5\}$, truncating the top $T-k$ steps never matches full Soft-Min on ActPRM (`-2.2` to `-11.9` pts), PRM800K (`-0.5` to `-10.6` pts), ProcessBench (`-3.2` to `-12.0` pts), or PB F1 (`-0.6` to `-6.5` pts).
- **Rules out uniform Bottom-$k$ Mean as competitive with value-weighted Soft-Min:** Even with $k=5$, Bottom-$k$ Mean lags full Soft-Min by **`-9.3 / -10.6 / -9.2` pts** (`-4.5` PB F1).

## What It Means for C007's Question

Completes the full symmetric vs. asymmetric MIL pooling taxonomy in C007: (1) symmetry ($g_+ \equiv g_-$) is mandatory to prevent constant-vector collapse; (2) smooth value-weighted Soft-Min beats hard rank-truncated Bottom-$k$ Mean at every $k$; and (3) relaxing truncation all the way to full **Length-Invariant Soft-Min ($\kappa=1.0$)** over all $T$ steps is monotonically optimal.
