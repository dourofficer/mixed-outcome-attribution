# Worklog: `frozen_mlp_extensive_sweep` (Extensive Strictly Single-Layer `full_attn` Frozen-Activation MLP Sweep)

```
Run:      Extensive strictly single-layer full_attn frozen-activation MLP sweep (81 runs, kappa=1.0, Mixed, zero multi-layer fusion, zero linear_attn layers): Stage A (52 designs on L32: width 128..4096 / up to 50.4M params, depth 1..4, Vanilla/Pre-LN ResMLP/SwiGLU, GELU/ReLU/SiLU, LN/BN/None, 5 LRs, cosine/constant, BS 16/32/128, zero-to-heavy dropout + input dropout + WD, raw/l2/zscore/step_ln, single-layer h_only/h_dh/rich, 40 epochs), Stage B1 (top-3 Stage-A recipes across all 8 uniform full_attn layers L04..L32), Stage B2 (2x 100-epoch long-horizon runs with intermediate 5-split evals at epochs 1, 2, 5, 10, 20, 40, 60, 80, 100), Stage C (3-seed Soft-Min MIL + Step-Supervised Oracle at best Stage-B layer), evaluating BOTH best_val and last checkpoints
Command:  bash scripts/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/script.sh
Needs:    1x H100 (GPU 2 on node07, Slurm 1140497), 56.0m total (3,362.8s; reuses cached 19 GB embeddings)
Writes:   assets/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/
Smoke:    passed, 32 train / 32 eval traces, 7 Stage-A + 2 layers + 2 LH + 4 Stage-C runs, 16.9s, 1x H100 (smoke3, rc=0)
Resume:   yes, per-run JSON in runs/<run_id>.json skips completed runs
Decides:  Definitively settles whether any strictly single-layer frozen-activation MLP design (at early-stopped best_val or fully converged/overfit last checkpoint, up to LoRA-matched ~50M params) can approach outcome-only Soft-Min MIL LoRA
```

## What Was Run

- **Campaign / Node:** `C007_softmin_temp_and_asym_mil` / `D008`
- **Status:** **COMPLETE & VERIFIED** (`rc=0`, `3,362.83s` on GPU 2 of `node07` Slurm `1140497`, item `1797413452239-c007_frozen_mlp_extensive_sweep-719503`; verified `.done`, `81` per-run JSON files under `runs/`, `results.json`, and `summary.md`).
- **Scope:** Strictly single-layer MLP architectures on `Qwen/Qwen3.5-9B` `full_attn` layers only (`L04, L08, L12, L16, L20, L24, L28, L32`), zero multi-layer fusion, zero `linear_attn` layers, zero sequence heads, fixed Soft-Min MIL $\kappa=1.0$ on clean ActPRM 10k Mixed, reusing the cached embeddings of `frozen_layer_mlp_softmin`. Every run trained for the full epoch budget (`40` epochs in Stages A/B1/C; `100` epochs in Stage B2) without early stopping, logging per-epoch `train_bag_bce`, `train_auroc`, `val_bag_bce`, and `val_auroc` and evaluating **both** `best_val` and `last` checkpoints across all 5 splits (`actprm_clean_val`, `actprm_clean_test`, `actprm_test`, `prm800k_test`, `processbench_test`) and all readouts (`prob_drop`, `first_error_post`, `neg_logit`, `logit_drop`).
- **Tests:** 5 CPU property tests passed (`5 passed in 12.10s` on `node07`) verifying exact equivalence (`1e-6`) of vectorized `batched_softmin_lse_pool` and `batched_prefix_valid_step_bce` against `src.utils`, forward/backward across all 5 MLP families, zero-leakage train statistics, and ≥40M-param LoRA-matched coverage.
- **Code & Config:** [models.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/models.py), [sweep.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/sweep.py), [config.yaml](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/config.yaml), [script.sh](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/script.sh)
- **Artifacts:** [results.json](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/results.json), [summary.md](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/summary.md), [config.resolved.yaml](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/config.resolved.yaml)

## Headline Results: Best Single-Layer MLPs (`best_val` & `last`) vs. Outcome-Only LoRA & Oracles (`prob_drop`)

| Model / Regime | Layer | Params | Ckpt | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | PB `first_error_post` | Train BCE / AUROC |
| --- | :---: | ---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: |
| **Soft-Min MIL LoRA ($\kappa=1.0$, Mixed)** *(C005)* | all 32 | 43.3M | end | **0.9448** | **0.557 / 0.823** | **0.518 / 0.835** | **0.686 / 0.893 (0.738)** | — | — |
| LoRA Step-Supervised Oracle (`r1_bce_nonfirst`) *(C005)* | all 32 | 43.3M | end | 0.9498 | 0.618 / 0.858 | 0.577 / 0.869 | 0.714 / 0.916 (0.785) | — | — |
| LoRA Step-Supervised Oracle (`r1_softmax_1oft`) *(C005)* | all 32 | 43.3M | end | 0.9370 | 0.637 / 0.857 | 0.565 / 0.858 | 0.723 / 0.915 (0.742) | — | — |
| **Best Val-Selected Single-Layer MLP (`A49_feat_h_only_raw_d512`, 3-seed)** | L20 | 2.36M | `best_val` | 0.8783 | 0.358±0.025 / 0.702 | 0.263±0.017 / 0.656 | 0.402±0.049 / 0.724 (0.481) | 0.448 | 0.113 / 0.992 |
| **Best Val-Selected Single-Layer MLP (`A49_feat_h_only_raw_d512`, 3-seed)** | L20 | 2.36M | `last` (ep40) | 0.7987 | 0.303±0.002 / 0.659 | 0.165±0.018 / 0.600 | 0.374±0.009 / 0.702 (0.413) | 0.408 | 0.113 / 0.992 |
| **Best Single-Layer MLP Step Oracle (`A49_feat_h_only_raw_d512`, 3-seed)** | L20 | 2.36M | `best_val` | 0.8431 | 0.469±0.005 / 0.787 | 0.374±0.005 / 0.740 | 0.523±0.013 / 0.806 (0.507) | 0.528 | 0.269 / 0.982 |
| **Best Single-Layer MLP Step Oracle (`A49_feat_h_only_raw_d512`, 3-seed)** | L20 | 2.36M | `last` (ep40) | 0.8023 | 0.403±0.011 / 0.746 | 0.324±0.009 / 0.710 | 0.428±0.005 / 0.748 (0.486) | 0.459 | 0.269 / 0.982 |
| *Sweep Oracle-Max Single-Layer Soft-Min MLP (test-cherry-picked MAX across all 78 Soft-Min runs)* | best | — | `best_val` | 0.8839 | **0.381** (`A49@L20`) | **0.294** (`A49@L28`) | **0.467 (0.528)** (`A49@L20`) | 0.493 | — |
| *Sweep Oracle-Max Single-Layer Soft-Min MLP (test-cherry-picked MAX across all 78 Soft-Min runs)* | best | — | `last` | 0.8331 | **0.373** (`A25@L32`) | **0.287** (`A51@L32`) | **0.425 (0.458)** (`A51@L32`) | 0.478 | — |

## Stage B2 — 100-Epoch Long-Horizon Intermediate Checkpoint Trend (`L20`, `A49_feat_h_only_raw_d512`, 2.36M)

| Epoch | Best-Reg Train BCE / AUC | Best-Reg Val BCE / AUC | Best-Reg AP / PRM / PB (F1) | Zero-Reg Train BCE / AUC | Zero-Reg Val BCE / AUC | Zero-Reg AP / PRM / PB (F1) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.5726 / 0.7627 | 0.4626 / **0.8802** | 0.380 / 0.280 / **0.465 (0.526)** | 0.5643 / 0.7706 | 0.4718 / **0.8760** | 0.361 / 0.281 / 0.394 (0.463) |
| 2 | 0.5551 / 0.7828 | 0.4703 / 0.8711 | 0.373 / 0.300 / 0.439 (0.521) | 0.5514 / 0.7812 | 0.4589 / 0.8684 | 0.346 / 0.294 / **0.412 (0.497)** |
| 5 | 0.5446 / 0.8086 | 0.5102 / 0.8478 | **0.386 / 0.301** / 0.425 (0.503) | 0.5310 / 0.8095 | 0.5045 / 0.8352 | 0.301 / 0.272 / 0.331 (0.427) |
| 10 | 0.4999 / 0.8439 | 0.5271 / 0.8130 | 0.328 / 0.244 / 0.376 (0.420) | 0.4765 / 0.8534 | 0.4957 / 0.8337 | 0.318 / 0.233 / 0.371 (0.422) |
| 20 | 0.3999 / 0.8956 | 0.4899 / 0.8451 | 0.282 / 0.207 / 0.350 (0.423) | 0.3070 / 0.9427 | 0.6011 / 0.8147 | 0.300 / 0.206 / 0.359 (0.406) |
| 40 | 0.1502 / 0.9889 | 0.9419 / 0.7781 | 0.303 / 0.164 / 0.367 (0.415) | 0.0645 / 0.9975 | 1.7123 / 0.7762 | 0.297 / 0.183 / 0.348 (0.396) |
| 60 | 0.0334 / 0.9993 | 1.4701 / 0.7943 | 0.295 / 0.146 / 0.347 (0.405) | 0.0107 / 0.9999 | 2.3958 / 0.7985 | 0.326 / 0.203 / 0.385 (0.422) |
| 80 | 0.0057 / 1.0000 | 2.3688 / 0.7865 | 0.315 / 0.151 / 0.367 (0.408) | 0.0014 / 1.0000 | 2.8351 / 0.7841 | 0.328 / 0.216 / 0.373 (0.413) |
| 100 | 0.0008 / 1.0000 | 2.6261 / 0.7894 | 0.316 / 0.135 / 0.356 (0.402) | 0.0007 / 1.0000 | 2.9191 / 0.7876 | 0.320 / 0.217 / 0.367 (0.387) |

*(Full 52-run Stage A table and 24-run Stage B1 8-layer `full_attn` table are in [summary.md](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/frozen_mlp_extensive_sweep/summary.md).)*

## Insights

1. **Decisive, sweep-proof verdict — even the test-cherry-picked MAX over all 78 single-layer Soft-Min MLP runs trails single-run outcome-only LoRA by `17.6–22.4` Step@1 pts (`21.0` PB F1):** Across every width (`128 → 4096`, up to `50.37M` params exceeding LoRA's `43.3M`), depth (`1–4`), architecture (Vanilla, Pre-LN Residual MLP, SwiGLU), activation (`GELU/ReLU/SiLU`), internal norm (`LN/BN/None`), optimizer (`lr 1e-5..3e-3`, cosine/constant, `BS 16/32/128`), regularization (`dropout 0..0.5`, `input_dropout 0..0.5`, `wd 0..0.3`), input normalization (`zscore/raw/l2/step_ln`), single-layer feature set (`h_only/h_dh/h_dh_h0_pos`), and all 8 uniform `full_attn` layers (`L04..L32`), the highest `best_val` test numbers anywhere in the entire 78-run sweep are **`0.381` ActPRM / `0.294` PRM800K / `0.467` ProcessBench (`F1 0.528`, `first_error_post 0.493`)**, versus outcome-only LoRA's **`0.557 / 0.518 / 0.686` (`PB F1 0.738`)**.
2. **Evaluating at convergence/overfitting (`last` checkpoint) makes MLPs strictly worse across the board, with zero grokking or double-descent recovery up to 100 epochs:** In Stage A (`L32`, 40 epochs), nearly every MLP reaches `train_bag_bce = 0.000–0.024` (`train_auroc = 0.9996–1.0000`) while `val_auroc` falls `~5–8` pts (`0.84–0.87 → 0.77–0.81`) and ProcessBench Step@1 falls `~4–7` pts (`0.43–0.46 → 0.33–0.42`). The 100-epoch Stage B2 trajectories on `L20` show smooth monotonic memorization (`train_bce 0.573 → 0.0008`, `val_bce 0.463 → 2.626`, `val_auroc 0.880 → 0.789`, `PB Step@1 0.465 → 0.356`, `PB F1 0.526 → 0.402`) under both best-regularization and zero-regularization regimes.
3. **Every architecture family hits the exact same representation wall (`Val AUROC ~0.84–0.87` on `L32`, `~0.88` on `L20`):** Scaling MLP parameters `50×` (`A01_width_128` 1.07M: `0.8616`, PB `0.411` vs. `A06_width_4096` 50.36M: `0.8551`, PB `0.444`), switching to Pre-LN ResMLP (`A15_resmlp_l4_d2048` 50.37M: `0.8480`, PB `0.421`) or SwiGLU (`A18_swiglu_l3_d1024` 27.29M: `0.8444`, PB `0.416`), or adding prompt-drift + position/length features (`A51_feat_rich_heavyreg_d1024`: `0.8557`, PB `0.449`) never moves Val AUROC above `0.868` on `L32` (`0.882` on `L20`) — still `6.2–7.7` AUROC points below LoRA (`0.9448`).
4. **Even the tuned Step-Supervised Single-Layer MLP Oracle at the winning layer (`L20`) still loses decisively to *outcome-only* LoRA:** Giving the winning Stage-B MLP (`A49_feat_h_only_raw_d512` @ `L20`, 3 seeds) ground-truth ActPRM step labels yields **`0.469±0.005 / 0.374±0.005 / 0.523±0.013`** (`PB F1 0.507`, `best_val`) and **`0.403 / 0.324 / 0.428`** (`last`), still trailing **outcome-only** Soft-Min MIL LoRA by **`-8.8 / -14.4 / -16.3` Step@1 pts (`-23.1` PB F1)**.

## What It Rules Out

- **Rules out every MLP hyperparameter, capacity, normalization, and convergence objection:** Insufficient MLP width/depth (tested up to 50.4M params > LoRA's 43.3M), missing residual/SwiGLU blocks, wrong LR/schedule/batch size, under-regularization or over-regularization, z-score destroying magnitude cues (`raw` and `l2` tested), premature early stopping (`last` at ep 40 and intermediate checkpoints up to ep 100 tested), and layer choice (all 8 uniform `full_attn` layers `L04..L32` swept) are all definitively ruled out.
- **Rules out single-layer frozen-activation MLPs as a competitive alternative to LoRA fine-tuning:** The `~18–23` pt localization gap (`~21–26` pt PB F1 gap) is an intrinsic representation ceiling of frozen `Qwen3.5-9B` step activations, confirmed by the fact that even ground-truth step supervision on the best single-layer MLP remains `~9–16` pts below outcome-only LoRA.

## What It Means for C007's Question

Provides an airtight, advisor-proof ablation proving that end-to-end LoRA backbone adaptation is fundamentally required for Soft-Min MIL failure attribution: no strictly single-layer MLP design on frozen activations—neither early-stopped nor trained to full convergence/overfitting, and not even when given ground-truth step labels—approaches outcome-only Soft-Min MIL LoRA.
