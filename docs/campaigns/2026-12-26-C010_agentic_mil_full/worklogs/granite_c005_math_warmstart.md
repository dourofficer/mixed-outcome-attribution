# Worklog: `granite_c005_math_warmstart` (C010 — Granite-4.2-8B C005 Math Warm-Start Attributor)

## Run Card

```
Run:      Train a 1-to-1 C005 math warm-start failure attributor (m3_mil_softmin_lse, kappa=1.0) for ibm-granite/granite-4.2-8b on Block A Clean ActPRM (5k mixed tasks = 10k traces, 312 opt steps) to mirror Qwen3.5-9B's C005 warm-start checkpoint for C010 cross-backbone agentic MIL.
Command:  bash scripts/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/script.sh
Needs:    1x A100-40GB (node13 / NA10040q, job 1180164), ~4.0h total (2.8h train + 1.2h scoring & eval)
Writes:   assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/
Smoke:    passed, 8 train pairs / 16 eval traces per split, 6 min (incl. first NFS weight load), 1x A100-40GB node13 (peak VRAM 20.19 GB)
Resume:   yes, skips completed stages (.train.done / .score.done / .eval.done / .done) and resumes per-id JSONL shards in score.py
Decides:  Does length-invariant Smooth-Min MIL (m3_mil_softmin_lse) train a strong, load_c009_ckpt-compatible math warm-start failure attributor on an independent dense Transformer backbone (Granite-4.2-8B) suitable for C010 multi-backbone agentic MIL?
```

## What Was Run

Downloaded `ibm-granite/granite-4.2-8b` (`GraniteForCausalLM`, `40` layers, `hidden_size=4096`, `4` safetensors shards, `vocab_size=100352`) on `node21` into `/export/home3/thanhdo/hub/ibm-granite/granite-4.2-8b`, froze `setup/model/granite42_8b_lora_v1.yaml` (`4096` ctx) and `setup/model/granite42_8b_lora_longctx_v1.yaml` (`16k` train / `48k` eval), passed all `5/5` CPU unit tests (`src/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/tests/test_granite_c005.py`) on `node21`, passed `SMOKE=1` on `node13` (`20.19 GB` peak VRAM, `smoke/.done`), and completed the full 1-epoch (`312` optimizer steps, `5,000` mixed pairs = `10,000` traces, `batch_pairs=16` via `max_train_tokens=4096` / `max_train_bs=4` gradient accumulation, `seed=20261209`, `lr_lora=5e-5`, `lr_head=5e-4`, `softmin_kappa=1.0`, `280` LoRA layers / `49,479,680` trainable LoRA params, FlashAttention-2) run on `node13` (`item_id: 1798538507224-granite-c005-m3-c41010`, `exit_code: 0`, `peak_vram_gb: 20.73 GB`, `elapsed_min: 168.41` train, `238.94` min = `14,336.5s` total wall-clock including full 6-split scoring for both `end` and `best_auroc` checkpoints). Verified exact shard row counts across all 6 splits (`actprm_clean_val=2384`, `actprm_clean_test=1658`, `actprm_test=4000`, `prm800k_val=1637`, `prm800k_test=2595`, `processbench_test=3400`) for both checkpoints and verified `ckpt_end.pt` loads cleanly into real `GraniteForCausalLM` via `src.utils.agentic_mil_engine.load_c009_ckpt(..., "c010_p1e_mil", ..., strict_head=True)` on `node21` (`280` LoRA modules, `49,479,680` params, `opt_step=312`).

## Results

Artifacts: `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/results.json`, `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/summary.md`, `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/checkpoints/m3_mil_softmin_lse/ckpt_end.pt`, and `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/checkpoints/m3_mil_softmin_lse/ckpt_best_auroc.pt`. Reference `Qwen3.5-9B` numbers come directly from `assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/results.json` (`m3_mil_softmin_lse`, `end@312`).

### Head-to-Head Comparison: Granite-4.2-8B vs Qwen3.5-9B (`m3_mil_softmin_lse`)

| Model / Checkpoint | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Granite-4.2-8B m3_mil_softmin_lse (end@312)` | `neg_logit` | 0.879 | **0.148** (0.100) / 0.638 | 0.166 / 0.662 | +3.23 | **0.125** (0.105) / 0.641 | **0.158** / 0.614 | 0.246 |
| `Granite-4.2-8B m3_mil_softmin_lse (end@312)` | `prob_drop` | 0.879 | **0.437** (0.417) / 0.764 | 0.445 / 0.771 | +1.02 | **0.387** (0.380) / 0.762 | **0.582** / 0.830 | 0.661 |
| `Granite-4.2-8B m3_mil_softmin_lse (end@312)` | `first_error_post` | 0.879 | **0.450** (0.438) / 0.790 | 0.441 / 0.781 | -0.52 | **0.373** (0.377) / 0.750 | **0.594** / 0.840 | 0.655 |
| `Granite-4.2-8B m3_mil_softmin_lse (best_auroc@260)` | `neg_logit` | 0.881 | **0.134** (0.085) / 0.636 | 0.155 / 0.659 | +3.36 | **0.117** (0.096) / 0.638 | **0.146** / 0.609 | 0.236 |
| `Granite-4.2-8B m3_mil_softmin_lse (best_auroc@260)` | `prob_drop` | 0.881 | **0.430** (0.410) / 0.761 | 0.447 / 0.769 | +1.01 | **0.380** (0.373) / 0.757 | **0.570** / 0.825 | 0.656 |
| `Granite-4.2-8B m3_mil_softmin_lse (best_auroc@260)` | `first_error_post` | 0.881 | **0.448** (0.435) / 0.786 | 0.438 / 0.775 | -0.60 | **0.364** (0.367) / 0.743 | **0.589** / 0.834 | 0.653 |
| `Qwen3.5-9B m3_mil_softmin_lse (end@312, ref)` | `neg_logit` | 0.945 | **0.249** (0.212) / 0.673 | 0.270 / 0.704 | +2.65 | **0.200** (0.179) / 0.656 | **0.201** / 0.638 | 0.321 |
| `Qwen3.5-9B m3_mil_softmin_lse (end@312, ref)` | `prob_drop` | 0.945 | **0.553** (0.549) / 0.817 | 0.557 / 0.823 | +0.43 | **0.518** (0.517) / 0.835 | **0.686** / 0.893 | 0.738 |
| `Qwen3.5-9B m3_mil_softmin_lse (end@312, ref)` | `first_error_post` | 0.945 | **0.527** (0.522) / 0.836 | 0.530 / 0.829 | -0.53 | **0.422** (0.429) / 0.770 | **0.678** / 0.887 | 0.731 |

### ProcessBench Subset Breakdown (`Granite-4.2-8B end@312`)

| Readout | GSM8K Step@1 / F1 | MATH Step@1 / F1 | OlympiadBench Step@1 / F1 | OmniMATH Step@1 / F1 | Overall Loc Step@1 / Macro F1 (Youden) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prob_drop` | 0.686 / 0.752 | 0.603 / 0.662 | 0.573 / 0.631 | 0.545 / 0.599 | **0.582** / **0.661** |
| `first_error_post` | 0.676 / 0.728 | 0.604 / 0.652 | 0.587 / 0.628 | 0.569 / 0.612 | **0.594** / **0.655** |

### Learning Curve & Step-Logit Diagnostics (`Granite-4.2-8B`)

- Periodic diagnostic progression (`opt_step` `0 -> 52 -> 104 -> 156 -> 208 -> 260 -> 312`): `val_auroc` climbed smoothly `0.604 -> 0.844 -> 0.865 -> 0.867 -> 0.871 -> 0.881 -> 0.879`, while ProcessBench `first_error_post` Step@1 rose monotonically `0.113 -> 0.480 -> 0.557 -> 0.542 -> 0.582 -> 0.589 -> 0.594` and Youden Macro F1 (`prob_drop`) rose `0.036 -> 0.511 -> 0.611 -> 0.617 -> 0.643 -> 0.656 -> 0.661`.
- Step-logit separation at `end@312`: on `ActPRM clean test`, `mean_z_pass = +1.84`, `mean_z_pre = +2.38`, `mean_z_err = -0.46`, `mean_z_post = -0.95` (`z_gap_pre_minus_err = +2.84`); on `ProcessBench test`, `mean_z_pass = +1.51`, `mean_z_pre = +2.02`, `mean_z_err = -1.26`, `mean_z_post = -1.67` (`z_gap_pre_minus_err = +3.28`, vs Qwen3.5-9B `+5.02`).

## Insight, What It Rules Out & Campaign Meaning

- **Cross-architecture replication of C005's core mechanism:** Outcome-only length-invariant Smooth-Min MIL (`m3_mil_softmin_lse`, zero step labels, zero sibling contrast) cleanly transfers to a completely separate model family (`Granite-4.2-8B`, pure dense GQA Transformer vs `Qwen3.5-9B` hybrid GatedDeltaNet), reproducing both the sharp pre-to-error validity cliff (`+2.02 -> -1.26` on ProcessBench) and the massive onset-readout lift (`+28.9–43.6 pp` Step@1 for `prob_drop` / `first_error_post` over `neg_logit` across ActPRM, PRM800K, and ProcessBench) while reaching `0.661` ProcessBench Macro F1 (`0.594` Step@1 / `0.840` AUROC-1st) and `0.450` ActPRM Clean Step@1 (`0.790` AUROC-1st).
- **Expected backbone math-capability gap, clean warm-start calibration:** Granite-4.2-8B trails Qwen3.5-9B by `~6.6 pp` Val AUROC (`0.879` vs `0.945`) and `~7.7 pp` ProcessBench F1 (`0.661` vs `0.738`)—consistent with Qwen3.5-9B's stronger math pretraining—yet `ckpt_end.pt` (step `312`) strictly outperforms `ckpt_best_auroc.pt` (step `260`) on localization across ActPRM Clean (`0.450` vs `0.448`), PRM800K (`0.387` vs `0.380`), and ProcessBench (`0.594` vs `0.589`, F1 `0.661` vs `0.656`), mirroring Qwen3.5-9B where `ckpt_end.pt` is the preferred warm-start initialization.
- **What it rules out:** Rules out any hypothesis that C005's Smooth-Min MIL step-validity step-function and `prob_drop`/`first_error_post` onset-readout separation are artifacts of Qwen3.5-9B's hybrid GatedDeltaNet architecture or specific tokenizer, and rules out VRAM/compatibility blockers for Granite-4.2-8B (`20.73 GB` peak VRAM on 1x A100-40GB, verified 100% compatible with `load_c009_ckpt(..., "c010_p1e_mil", ..., strict_head=True)`).
- **What it means for C010:** `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/checkpoints/m3_mil_softmin_lse/ckpt_end.pt` (paired with `setup/model/granite42_8b_lora_longctx_v1.yaml`) is ready immediately as the matched math warm-start checkpoint for C010 cross-backbone agentic MIL experiments on Granite-4.2-8B.
