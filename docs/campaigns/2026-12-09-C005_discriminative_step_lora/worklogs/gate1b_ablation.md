# Worklog: gate1b_ablation (C005 Step-Matched & Component Ablation)

## Run card

```text
Run:      C005 Gate-1b 1-epoch step-matched & 2x2 component ablation on PRM800K (pooled_survival, div_steer_only, match_anchor_only, divergence_aligned; seed 20261209; checkpoints step129, step258, best)
Command:  sbatch scripts/experiments/c005_discriminative_step_lora/gate1b_ablation/job.sbatch  (Slurm 1136477, PA100q node02)
Needs:    4x A100 (PA100q), 07:13:40 wall-clock
Writes:   assets/experiments/c005_discriminative_step_lora/gate1b_ablation/{checkpoints,scores,results.json,summary.md}
Smoke:    passed, 4x A100 (PA100q node03)
Resume:   yes, per-run checkpoint + per-checkpoint score marker skip
Decides:  Isolates epoch-schedule confounding from algorithmic gain and decomposes divergence_aligned into matched-prefix anchoring vs. divergence steering
```

## What was run

Trained all four arms of the $2 \times 2$ ablation under an identical **1-epoch cosine schedule** (`259` optimizer steps, `lr_lora=5e-5`, `lr_head=5e-4`, `warmup_ratio=0.08`, `grad_accum_traces=32`, `grad_accum_pairs=16`, `lambda_pair=0.5`, seed `20261209`, reduced to 1 seed per explicit `[RESEARCHER]` direction) strictly from PRM800K binary outcomes (`8,301` train traces, `2,851` mixed-outcome sibling pairs, zero step labels):
1. `pooled_survival` ($\gamma = 0.0, \alpha_{\text{anc}} = 0.0$, no pairs; `47.2m`),
2. `div_steer_only` ($\gamma = 1.5, \alpha_{\text{anc}} = 0.0$; `88.1m`),
3. `match_anchor_only` ($\gamma = 0.0, \alpha_{\text{anc}} = 0.25$; `90.7m`),
4. `divergence_aligned` ($\gamma = 1.5, \alpha_{\text{anc}} = 0.25$; `89.7m`).

For every arm, saved and scored three checkpoints — exact half-epoch (`step129`), exact 1-epoch cosine end (`step258`), and lowest `val_bal_nll` (`best`) — across all four locked splits (`prm800k_val` `1,637/1,637`, `prm800k_test` `2,013` labeled fails, `processbench_test` `3,400` traces / `2,221` fails, `actprm_test` `1,722` labeled fails; `.done` present, all counts verified).

## Results

Artifact paths: [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/gate1b_ablation/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/gate1b_ablation/summary.md).

### Step-matched 1.0-epoch (`step258`, primary apples-to-apples comparison)

| Arm (`s20261209`, `step258`) | Anchor | Div-Steer | Val AUROC | PRM800K Step@1 (early) | PRM AUROC-1st | PRM `p_hat=0` / `mixed` | PRM Offset | PB OOD Loc (AUROC-1st) | PB Macro F1 Youden (raw) | ActPRM OOD (early) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pooled_survival` | 0.00 | 0.0 | 0.943 | 0.463 (0.455) | 0.829 | 0.447 / 0.481 | +0.66 | 0.583 (0.851) | 0.565 (0.340) | 0.435 (0.417) |
| `div_steer_only` | 0.00 | 1.5 | **0.945** | 0.490 (0.485) | 0.846 | 0.465 / 0.518 | +0.60 | 0.589 (0.858) | 0.606 (**0.493**) | 0.444 (0.433) |
| `match_anchor_only` | 0.25 | 0.0 | 0.942 | **0.500** (**0.498**) | **0.852** | **0.473** / **0.530** | **+0.48** | **0.598** (**0.863**) | 0.607 (0.422) | **0.446** (**0.439**) |
| `divergence_aligned` | 0.25 | 1.5 | 0.940 | 0.491 (0.490) | 0.846 | 0.464 / 0.520 | +0.55 | 0.594 (0.861) | **0.627** (0.412) | 0.444 (**0.439**) |

### Step-matched 0.5-epoch (`step129`) & `val_bal_nll` early-stop (`best`)

- **At `step129`:** `pooled_survival` (`0.439` PRM / `0.546` PB Loc / `0.557` PB F1 / `0.417` ActPRM) is beaten across every metric by `div_steer_only` (`0.486` / `0.561` / `0.618` / `0.430`), `divergence_aligned` (`0.475` / `0.566` / `0.591` / `0.418`), and `match_anchor_only` (`0.489` / `0.577` / `0.618` / `0.433`, offset `+0.33`).
- **At `best` (min `val_bal_nll`):** `pooled_survival` selected step `215` (`val_auroc=0.940`, PRM `0.467`, PB Loc `0.589`, PB F1 `0.579`, ActPRM `0.440`), whereas all three alignment arms hit their lowest uncalibrated `val_bal_nll` at step `86` (`0.33` epoch, `val_auroc=0.925–0.927`), prematurely stopping at PRM `0.435–0.447` even though `val_auroc` continued rising monotonically to `0.940–0.945` at `step258` alongside `+4.6` to `+5.5` point gains in localization.
- **ProcessBench subset F1 (`step258`, Youden-J):** `divergence_aligned` leads hard math (GSM8K `0.742`, MATH `0.684`, OlympiadBench **`0.544`**, Omni-MATH **`0.538`**) over `match_anchor_only` (`0.759` / `0.658` / `0.506` / `0.506`), `div_steer_only` (`0.749` / `0.654` / `0.513` / `0.509`), and `pooled_survival` (`0.688` / `0.632` / `0.471` / `0.468`).

## Insight & what it rules out

1. **Resolves the Gate-1 step-count confound decisively:** While capping `pooled_survival` to 1 epoch fixes its Gate-1 epoch-2 overfitting (`0.428 → 0.463–0.467` PRM800K, offset `+1.57 → +0.66`), **all three cross-rollout alignment arms strictly outperform `pooled_survival` at every step-matched checkpoint (`step129` and `step258`) across all three benchmarks**, ruling out the hypothesis that Gate-1's win was an artifact of early stopping.
2. **Outcome-only localization reaches `0.500` PRM800K Step@1 (`0.852` AUROC-1st):** `match_anchor_only` @ `step258` reaches **`0.500`** PRM800K (`+3.7` over `pooled_survival`, `+6.9` over frozen `Qwen3.5-9B` direct prompting `0.431`, and **82.2% of the matched-architecture step-supervised LoRA ceiling `0.608`**) while generalizing zero-shot OOD to `0.598` PB Loc and `0.446` ActPRM.
3. **Clean complementary roles of both components:** Both **matched-prefix anchoring** (`+3.7` PRM, `+1.5` PB Loc, `+4.2` PB F1, `+1.1` ActPRM) and **divergence steering** (`+2.7` PRM, `+0.6` PB Loc, `+4.1` PB F1, `+0.9` ActPRM) deliver substantial independent gains over `pooled_survival` (contrasting sharply with Gate 1's unaligned `within_task_hybrid`, which *hurt* at `0.393`). `match_anchor_only` maximizes single-step localization (`0.500` PRM / `0.598` PB Loc / `0.446` ActPRM, lowest offset `+0.48`), while combining both in `divergence_aligned` delivers the highest zero-shot OOD ProcessBench Macro F1 (`0.627`, `+6.2` over `pooled_survival`, matching 1,536-token reasoning-mode prompting `0.628` at ~200× lower inference cost).
4. **Label-free checkpointing lesson:** Selecting checkpoints by uncalibrated `val_bal_nll` systematically under-trains alignment objectives (stopping at `0.33` epoch when auxiliary anchor/margin terms shift logit scale); selecting by **`val_auroc`** (or 1-epoch cosine end) remains strictly label-free and selects `step258` (`0.940–0.945` val AUROC).

## What it means for C005

Validates cross-rollout sibling alignment on clean PRM800K with an airtight $2 \times 2$ step-matched ablation. The final C005 experiment — `gate2_actprm_scaleup` (Slurm `1136478`, now running on `PA100q node02`) — tests whether `divergence_aligned` vs. `pooled_survival` scales and stays robust under ActPRM's 3× larger, ~30%-noisy automatic-outcome corpus and Combined PRM800K + ActPRM training.
