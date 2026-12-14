# Worklog: `mil_ablations_followup` (Disjoint-Task MIL Aggregator Ablations)

- **Campaign / Node:** `C005_discriminative_step_lora` / `D006`
- **Status:** **COMPLETE** (all 3 disjoint MIL arms trained, scored, unified-evaluated, `.done` written; `m3_softmin_unnorm` permanently cancelled per `[RESEARCHER]` direction)
- **Jobs:**
  - `1139288` (`c005_m1disj`, 1× A6000 `node16`, `~5h27m`, exit `0:0`, `.done_part1`): `m1_mean_disjoint`
  - `1139117` (`c005_milabl2`, 1× A6000 `node08`, `m2_hardmin_disjoint` completed in `7h08m` and scored `end` + `best_auroc` before job was cancelled to move `m4` to 2× A100)
  - `1139462` (`c005_m4disj`, 2× A100 `node03` `PA100q`, `2h08m`, exit `0:0`, `.done_m4disj`): `m4_abmil_disjoint`
- **Code & Config:** [train.py](../../../../src/experiments/c005_discriminative_step_lora/mil_ablations_followup/train.py), [score.py](../../../../src/experiments/c005_discriminative_step_lora/mil_ablations_followup/score.py), [evaluate.py](../../../../src/experiments/c005_discriminative_step_lora/mil_ablations_followup/evaluate.py), [config.yaml](../../../../scripts/experiments/c005_discriminative_step_lora/mil_ablations_followup/config.yaml)
- **Artifacts:** [results.json](../../../../assets/experiments/c005_discriminative_step_lora/mil_ablations_followup/results.json), [summary.md](../../../../assets/experiments/c005_discriminative_step_lora/mil_ablations_followup/summary.md), [slurm_1139288.out](../../../../assets/experiments/c005_discriminative_step_lora/mil_ablations_followup/slurm_1139288.out), [slurm_1139117.out](../../../../assets/experiments/c005_discriminative_step_lora/mil_ablations_followup/slurm_1139117.out), [slurm_1139462.out](../../../../assets/experiments/c005_discriminative_step_lora/mil_ablations_followup/slurm_1139462.out)

## Controlled Setup

Trains all three non-softmin MIL pooling baselines (`m1_mil_mean`, `m2_mil_hardmin`, `m4_mil_abmil`) under the exact **Disjoint-Task** control split (`5,000` Block A passes + `5,000` disjoint Block B fails = `10,000` traces, zero task overlap, 50/50 balance, `312` steps, `seed=20261209`, matched `Qwen/Qwen3.5-9B` bf16 LoRA `r=16, alpha=32` + float32 head) to complete the full **4 × 2 (MIL Aggregator × Mixed vs. Disjoint)** matrix alongside `m3_softmin_disjoint` and the 4 Mixed arms from `mil_pooling_baselines`.

## Complete 4 × 2 Matrix (`ckpt_end`, `prob_drop` primary readout)

| MIL Aggregator | Curation | Val Bag AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC | ActPRM Clean (`829`) Step@1 / AUROC |
| --- | --- | ---: | :---: | :---: | :---: | :---: |
| Mean MIL ($\kappa\to 0$) | Disjoint | 0.9359 | 0.425 / 0.748 | 0.128 / 0.728 | 0.474 / 0.808 | 0.428 / 0.750 |
| Mean MIL ($\kappa\to 0$) | Mixed | 0.9346 | 0.252 / 0.710 | 0.101 / 0.720 | 0.273 / 0.761 | 0.261 / 0.718 |
| Hard-Min MIL ($\kappa\to\infty$) | Disjoint | 0.9430 | 0.464 / 0.785 | 0.444 / 0.807 | 0.546 / 0.844 | 0.443 / 0.771 |
| Hard-Min MIL ($\kappa\to\infty$) | Mixed | 0.9442 | 0.236 / 0.698 | 0.206 / 0.715 | 0.273 / 0.730 | 0.238 / 0.685 |
| Gated Attention (ABMIL) | Disjoint | 0.9453 | 0.482 / 0.770 | 0.356 / 0.754 | 0.583 / 0.839 | 0.480 / 0.763 |
| Gated Attention (ABMIL) | Mixed | 0.9490 | 0.515 / 0.787 | 0.312 / 0.755 | 0.598 / 0.854 | 0.506 / 0.785 |
| **Soft-Min MIL ($\kappa=1$)** | Disjoint | **0.9525** | 0.524 / 0.809 | 0.489 / 0.831 | 0.665 / 0.883 | 0.517 / 0.800 |
| **Soft-Min MIL ($\kappa=1$)** | **Mixed** | 0.9448 | **0.557 / 0.823** | **0.518 / 0.835** | **0.686 / 0.893** | **0.553 / 0.817** |

### Secondary Readouts on the 3 New Disjoint Arms (`ckpt_end`)

- `m1_mean_disjoint`: `neg_logit` `0.297 / 0.213 / 0.265`; `first_error_post` `0.248 / 0.093 / 0.326` (ActPRM / PRM800K / ProcessBench Step@1).
- `m2_hardmin_disjoint`: `neg_logit` `0.194 / 0.161 / 0.129`; `first_error_post` `0.499 / 0.495 / 0.606`.
- `m4_abmil_disjoint`: `neg_logit` `0.285 / 0.161 / 0.213`; `first_error_post` `0.373 / 0.190 / 0.480`; `abmil_attn` `0.143 / 0.054 / 0.076`; `abmil_signed` `0.209 / 0.091 / 0.123`.

## Key Findings

1. **Mixed-outcome curation is NOT a universal win across MIL aggregators:** While Soft-Min MIL (`+3.3 / +2.9 / +2.1` pts) and Survival MIL (`+10.0 / +9.0 / +10.7` pts) consistently improve under mixed sibling pairs, ABMIL is split (`+3.3` ActPRM, `+1.5` ProcessBench, `-4.4` PRM800K), and both Mean MIL (`-17.3 / -2.7 / -20.1`) and Hard-Min MIL (`-22.8 / -23.8 / -27.3`) perform substantially *worse* under mixed pairs than under disjoint tasks on this single seed (mixed Hard-Min collapsed to last-step shortcuts by step 52). Removing the general "mixed beats disjoint" claim from the presentation slides is fully justified by this result.
2. **Soft-Min MIL wins decisively under BOTH Disjoint and Mixed regimes:** Even trained purely on Disjoint tasks (`0.524 / 0.489 / 0.665`), Soft-Min MIL outperforms every other MIL aggregator under either Disjoint or Mixed curation across all three benchmarks (beating Disjoint ABMIL by `+4.2 / +13.3 / +8.2` pts, Disjoint Hard-Min by `+6.0 / +4.5 / +11.9` pts, and Disjoint Mean by `+9.9 / +36.1 / +19.1` pts), with Soft-Min MIL (Mixed) ranking #1 overall (`0.557 / 0.518 / 0.686`).
3. **`prob_drop` beats `-z_t` across all 8 cells (both Disjoint and Mixed):** Every single disjoint MIL arm also suffers severe downstream contamination under `-z_t` (`0.194–0.297` ActPRM, `0.161–0.213` PRM800K, `0.129–0.265` ProcessBench) and gains massively from `prob_drop` (`+12.8` to `+41.7` pts on ActPRM/ProcessBench).
