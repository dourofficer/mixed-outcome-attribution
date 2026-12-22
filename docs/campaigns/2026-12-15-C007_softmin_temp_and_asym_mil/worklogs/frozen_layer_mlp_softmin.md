# Worklog: `frozen_layer_mlp_softmin` (Frozen-Activation Layer Ablation vs. LoRA & Oracles)

```
Run:      10-layer frozen Qwen3.5-9B step-activation ablation (L4, L8, L12, L16, L20, L24, L27, L28, L31, L32) on clean ActPRM 10k Mixed: frozen_mlp_softmin, frozen_linear_softmin, and frozen_mlp_step_oracle (3 seeds each) vs. C005 LoRA Soft-Min MIL and LoRA Step Oracles
Command:  bash scripts/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/script.sh
Needs:    1x H100 (node07, Slurm 1140497), 76m total (15.3m 10-layer extraction + 60.4m 10-layer x 3-head x 3-seed training/eval)
Writes:   assets/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/
Smoke:    passed, 16 train / 16 eval traces, 10 layers x 3 heads, 1x H100 (smoke5, rc=0, 18.8s extract + 6.9s train_eval)
Resume:   yes, skips completed split embeddings and per_layer/layer_<LL>.json files
Decides:  Isolates end-to-end LoRA backbone adaptation vs. frozen Qwen3.5-9B representations across all depths and hybrid attention types under fixed Soft-Min MIL (kappa=1.0)
```

## What Was Run

- **Campaign / Node:** `C007_softmin_temp_and_asym_mil` / `D008`
- **Status:** **COMPLETE & VERIFIED** (`rc=0`, `.done` written, all 10 `per_layer/layer_<LL>.json` files + 12 seed-0 `scores/` directories + unified `results.json` and `summary.md` verified).
- **Execution (`gpu-session` Slurm `1140497` on `node07`, GPU 1, item `1797393859022-c007_frozen_layer_mlp_softmin-632eb5`, `4,575.65s`):**
  - **Stage 1 (`extract.py`, `915.8s`):** Single batched forward pass over `actprm_clean_train` (`10,000` Mixed traces) and all 5 locked evaluation splits (`actprm_clean_val=2,384`, `actprm_clean_test=1,658`, `actprm_test=4,000`, `prm800k_test=2,595`, `processbench_test=3,400`), capturing prompt-end $h_0$ and step-end $h_t$ across 10 depths (`L4, L8, L12, L16, L20, L24, L27, L28, L31, L32`, covering 8 `full_attn` blocks and 2 late `linear_attn` GatedDeltaNet blocks) via lightweight forward hooks (`L32` post-RMSNorm `last_hidden_state`).
  - **Stage 2 (`train_eval.py`, `3,625.3s`):** For each layer, standardized channels strictly on the 10k train split and trained 3 heads × 3 seeds (`20261209, 20261210, 20261211`): `frozen_linear_softmin` (`StepValueHead`, 4k params, Soft-Min MIL $\kappa=1$), `frozen_mlp_softmin` (2-layer `FrozenStepMLP` on $[h_t, h_t - h_{t-1}]$, `d_hid=256`, 2.16M params, Soft-Min MIL $\kappa=1$), and `frozen_mlp_step_oracle` (exact same 2.16M MLP trained on ActPRM ground-truth step labels via `prefix_valid_step_bce`).
- **Code & Config:** [extract.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/extract.py), [train_eval.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/train_eval.py), [config.yaml](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/config.yaml), [script.sh](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/script.sh)
- **Artifacts:** [results.json](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/results.json), [summary.md](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/summary.md), [config.resolved.yaml](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/config.resolved.yaml)

## Results (`prob_drop` Primary Readout, 3-Seed Mean ± Std)

| Model / Layer | Layer Type | Supervision | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0\|y=1)` |
| --- | --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| **Soft-Min MIL LoRA ($\kappa=1$, Mixed)** *(C005)* | all 32 | Outcome-only (Soft-Min) | **0.9448** | **0.557 / 0.823** | **0.518 / 0.835** | **0.686 / 0.893 (0.738)** | **0.553** | — |
| LoRA Step Oracle (`r1_bce_nonfirst`) *(C005)* | all 32 | Step labels (BCE) | 0.9498 | 0.618 / 0.858 | 0.577 / 0.869 | 0.714 / 0.916 (0.785) | 0.615 | — |
| LoRA Step Oracle (`r1_softmax_1oft`) *(C005)* | all 32 | Step labels (1-of-T) | 0.9370 | 0.637 / 0.857 | 0.565 / 0.858 | 0.723 / 0.915 (0.742) | 0.634 | — |
| `frozen_mlp_softmin` L04 | full_attn | Outcome-only (Soft-Min MLP) | 0.6590 | 0.086±0.062 / 0.525 | 0.084±0.006 / 0.480 | 0.159±0.036 / 0.546 (0.179) | 0.087 | 0.334 |
| `frozen_mlp_softmin` L08 | full_attn | Outcome-only (Soft-Min MLP) | 0.6828 | 0.098±0.029 / 0.503 | 0.073±0.015 / 0.441 | 0.168±0.018 / 0.526 (0.202) | 0.093 | 0.203 |
| `frozen_mlp_softmin` L12 | full_attn | Outcome-only (Soft-Min MLP) | 0.7264 | 0.166±0.056 / 0.535 | 0.093±0.023 / 0.505 | 0.201±0.031 / 0.555 (0.245) | 0.167 | 0.212 |
| `frozen_mlp_softmin` L16 | full_attn | Outcome-only (Soft-Min MLP) | 0.8252 | 0.285±0.043 / 0.626 | 0.161±0.021 / 0.572 | 0.316±0.053 / 0.642 (0.376) | 0.275 | 0.129 |
| `frozen_mlp_softmin` L20 | full_attn | Outcome-only (Soft-Min MLP) | 0.8610 | 0.341±0.013 / 0.689 | 0.245±0.014 / 0.638 | 0.392±0.020 / 0.711 (0.468) | 0.338 | 0.142 |
| `frozen_mlp_softmin` L24 | full_attn | Outcome-only (Soft-Min MLP) | 0.8647 | 0.341±0.011 / 0.689 | 0.266±0.010 / 0.667 | 0.410±0.005 / 0.725 (0.488) | 0.342 | 0.099 |
| `frozen_mlp_softmin` L27 | linear_attn | Outcome-only (Soft-Min MLP) | 0.8615 | 0.340±0.005 / 0.687 | 0.265±0.009 / 0.658 | 0.400±0.006 / 0.721 (0.481) | 0.330 | 0.094 |
| `frozen_mlp_softmin` L28 | full_attn | Outcome-only (Soft-Min MLP) | 0.8594 | 0.334±0.003 / 0.674 | 0.250±0.014 / 0.639 | 0.390±0.006 / 0.713 (0.453) | 0.323 | 0.105 |
| **`frozen_mlp_softmin` L31** *(best frozen MIL)* | linear_attn | Outcome-only (Soft-Min MLP) | 0.8561 | **0.362±0.013 / 0.700** | **0.280±0.008 / 0.660** | **0.444±0.006 / 0.750 (0.480)** | 0.359 | 0.109 |
| `frozen_mlp_softmin` L32 | full_attn | Outcome-only (Soft-Min MLP) | 0.8544 | 0.360±0.008 / 0.701 | 0.255±0.002 / 0.648 | 0.444±0.021 / 0.745 (0.476) | 0.364 | 0.096 |
| `frozen_linear_softmin` L24 | full_attn | Outcome-only (Soft-Min Linear) | 0.8724 | 0.330±0.026 / 0.680 | 0.204±0.007 / 0.631 | 0.407±0.013 / 0.727 (0.452) | 0.328 | 0.119 |
| `frozen_linear_softmin` L31 | linear_attn | Outcome-only (Soft-Min Linear) | 0.8610 | 0.339±0.001 / 0.697 | 0.263±0.014 / 0.674 | 0.419±0.006 / 0.744 (0.464) | 0.329 | 0.135 |
| `frozen_linear_softmin` L32 | full_attn | Outcome-only (Soft-Min Linear) | 0.8657 | 0.344±0.006 / 0.700 | 0.259±0.010 / 0.681 | 0.430±0.006 / 0.752 (0.436) | 0.334 | 0.136 |
| **`frozen_mlp_step_oracle` L24** *(best frozen oracle)* | full_attn | Step labels (Frozen MLP Oracle) | 0.8296 | **0.465±0.010 / 0.772** | **0.367±0.006 / 0.727** | 0.504±0.003 / 0.791 (0.535) | 0.459 | 0.022 |
| `frozen_mlp_step_oracle` L31 | linear_attn | Step labels (Frozen MLP Oracle) | 0.8202 | 0.457±0.004 / 0.765 | 0.350±0.018 / 0.721 | **0.508±0.006 / 0.792 (0.510)** | 0.461 | 0.017 |
| `frozen_mlp_step_oracle` L32 | full_attn | Step labels (Frozen MLP Oracle) | 0.8168 | 0.451±0.004 / 0.761 | 0.332±0.013 / 0.716 | 0.508±0.005 / 0.791 (0.507) | 0.463 | 0.018 |

*(Full 10-layer rows for `frozen_linear_softmin` and `frozen_mlp_step_oracle` plus `-z_t` and `first_error_post` readouts are in [summary.md](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/summary.md).)*

## Insights

1. **End-to-end LoRA backbone adaptation drives a massive `+19.5` to `+24.2` pt gain over the best frozen Soft-Min MLP across all depths:** Even at the best frozen layer (`L31`), outcome-only `frozen_mlp_softmin` reaches only `0.362 / 0.280 / 0.444` (`PB F1 0.480`, `Val AUROC 0.8561`), trailing outcome-only Soft-Min MIL LoRA (`0.557 / 0.518 / 0.686`, `PB F1 0.738`, `Val AUROC 0.9448`) by **`-19.5 / -23.8 / -24.2` pts** (and **`-25.8` pts** on PB F1).
2. **Outcome-only Soft-Min MIL LoRA decisively beats even the best *step-supervised* frozen-activation MLP oracle across all 10 layers:** The best frozen-MLP step oracle (`L24`: `0.465 / 0.367 / 0.504`, `PB F1 0.535`; `L31`: `0.457 / 0.350 / 0.508`) still trails outcome-only Soft-Min MIL LoRA by **`-9.2 / -15.1 / -17.8` pts** (`-20.3` pts PB F1). Adapting the backbone with binary outcome supervision creates much stronger verification features than any step-supervised probe can read out of frozen activations.
3. **Clear representation depth profile with a phase transition at L12→L20 and negligible `linear_attn` vs. `full_attn` gap:** Early layers (`L04–L12`) carry minimal step-error signal (`0.086–0.166` AP, `0.159–0.201` PB); verification features emerge sharply between `L12` and `L20` (`PB 0.201 → 0.392`), plateau through `L20–L28`, and peak at `L31–L32` (`0.444` PB) for Soft-Min MIL (and `L24–L31` for the step-supervised frozen oracle). Adjacent GatedDeltaNet and full-attention layers (`L27 vs L28`, `L31 vs L32`) perform within `0.5–2.5` pts of each other (`L31 linear_attn` slightly leads on PRM800K).
4. **MLP nonlinearity adds only `+1.4–2.5` pts over a linear probe on frozen features:** Upgrading from `frozen_linear_softmin` (`L32: 0.344 / 0.259 / 0.430`) to a 2.16M 2-layer MLP (`L31: 0.362 / 0.280 / 0.444`) adds barely 2 points, confirming the bottleneck is the *frozen backbone representations*, not probe expressivity. Under `first_error_post`, `frozen_mlp_softmin` rises slightly (`L31: 0.368 / 0.287 / 0.487`), still `~20` pts below Soft-Min MIL LoRA.

## What It Rules Out

- **Rules out "frozen `Qwen3.5-9B` intermediate layers already contain the verification representation":** Across all 10 depths (`12.5%` to `100%`) and both hybrid block types, neither Soft-Min MIL probes nor step-supervised MLP oracles on frozen activations approach outcome-only LoRA (`-19.5` to `-24.2` pts for Soft-Min MLP; `-9.2` to `-17.8` pts even with ground-truth step labels).
- **Rules out replacing LoRA fine-tuning with a cheap frozen-layer MLP probe under Soft-Min MIL:** Frozen probes lose ~20+ points on localization and ~25 points on ProcessBench F1 regardless of layer choice.

## What It Means for C007's Question

Completes the **LoRA vs. Frozen-Layer MLP vs. Step-Supervised Oracle** ablation table under the locked C005 winning recipe (`Soft-Min MIL κ=1.0`, clean ActPRM 10k Mixed), proving that end-to-end backbone adaptation (LoRA) is essential and that the result is not an artifact of probing only the final layer `L32`.
