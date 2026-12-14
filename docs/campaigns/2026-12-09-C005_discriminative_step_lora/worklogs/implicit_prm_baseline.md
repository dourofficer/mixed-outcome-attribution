# Worklog: `implicit_prm_baseline` (`I1` Implicit PRM CE & `I2` Implicit PRM DPO)

- **Campaign / Node:** `C005_discriminative_step_lora` / `D006`
- **Status:** **COMPLETE** (`.done_ce`, `.done_dpo`, unified `.done`, `results.json`, `summary.md` verified across both arms)
- **Jobs:** `1137753` (`c005_iprm_ce`, 2× A100 40GB `node13`, `2h14m`, exit `0:0`, `.done_ce`) and `1137754` (`c005_iprm_dpo`, 2× A100 40GB `node13`, `2h13m`, exit `0:0`, `.done_dpo`)
- **Code & Config:** [train.py](../../../../src/experiments/c005_discriminative_step_lora/implicit_prm_baseline/train.py), [score.py](../../../../src/experiments/c005_discriminative_step_lora/implicit_prm_baseline/score.py), [evaluate.py](../../../../src/experiments/c005_discriminative_step_lora/implicit_prm_baseline/evaluate.py), [config.yaml](../../../../scripts/experiments/c005_discriminative_step_lora/implicit_prm_baseline/config.yaml)
- **Artifacts:** [results.json](../../../../assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline/results.json), [summary.md](../../../../assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline/summary.md), [slurm_ce_1137753.out](../../../../assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline/slurm_ce_1137753.out), [slurm_dpo_1137754.out](../../../../assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline/slurm_dpo_1137754.out)

## Controlled Setup

Implements Yuan et al. (ICML 2025, *Free Process Rewards without Process Labels*) on the exact same `Qwen/Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32`) and Block A Clean ActPRM split (`5,000` mixed tasks = `10,000` traces, 1.0 epoch = `312` optimizer steps, `32` traces/step = `16` pairs/step, `seed=20261209`, $\beta = 0.05$). Frozen base reference step log-probabilities $\log \pi_{\mathrm{ref}}(s_t \mid x, s_{<t})$ are precomputed once and cached; policy step log-probabilities $\log \pi_\theta(s_t \mid x, s_{<t})$ are computed with chunked `lm_head` projection (exact, zero approximation) giving per-step implicit reward $\Delta r_t = \beta \log \frac{\pi_\theta(s_t \mid x, s_{<t})}{\pi_{\mathrm{ref}}(s_t \mid x, s_{<t})}$ and trajectory reward $R(\tau) = \sum_{t=1}^T \Delta r_t$:

- **`I1` (`i1_implicit_prm_ce`):** Binary cross-entropy on trajectory reward $\sigma(R(\tau))$ against outcome $y \in \{0, 1\}$.
- **`I2` (`i2_implicit_prm_dpo`):** Within-task pairwise DPO loss $-\log \sigma(R(\tau^+) - R(\tau^-))$ on Block A sibling pairs $(\tau^+, \tau^-)$.

## Verified Final Results (`ckpt_end`, step `312`, plus `best_auroc`)

| Arm (`ckpt`) | Readout | Val AUROC | `actprm_clean` Step@1 (`early`) / AUROC-1st | `actprm_test` Step@1 / AUROC-1st | Offset | `prm800k_test` Step@1 (`early`) / AUROC-1st | `processbench` Step@1 / AUROC-1st | PB F1 (Youden) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `i1_implicit_prm_ce (end@312)` | **`neg_step_reward`** (`-\Delta r_t`) | 0.894 | **0.402** (0.386) / 0.736 | 0.412 / 0.749 | +1.53 | **0.294** (0.286) / 0.729 | **0.394** / 0.743 | 0.433 |
| `i1_implicit_prm_ce (end@312)` | `neg_step_reward_norm` | 0.894 | 0.249 (0.224) / 0.691 | 0.265 / 0.707 | +2.28 | 0.055 (0.035) / 0.638 | 0.261 / 0.669 | 0.343 |
| `i1_implicit_prm_ce (end@312)` | `neg_prefix_reward` | 0.894 | 0.118 (0.084) / 0.516 | 0.124 / 0.530 | +2.81 | 0.028 (0.001) / 0.418 | 0.068 / 0.428 | 0.115 |
| `i1_implicit_prm_ce (end@312)` | `first_error_post` | 0.894 | 0.118 (0.120) / 0.539 | 0.109 / 0.514 | -3.81 | 0.088 (0.091) / 0.591 | 0.188 / 0.610 | 0.261 |
| `i1_implicit_prm_ce (best@260)` | `neg_step_reward` | 0.905 | 0.401 (0.385) / 0.739 | 0.415 / 0.754 | +1.56 | 0.293 (0.285) / 0.729 | 0.389 / 0.738 | 0.446 |
| `i2_implicit_prm_dpo (end@312)` | **`neg_step_reward`** (`-\Delta r_t`) | **0.937** | **0.408** (0.390) / **0.778** | **0.427** / **0.793** | **+1.51** | **0.312** (0.304) / **0.753** | **0.368** / 0.739 | **0.466** |
| `i2_implicit_prm_dpo (end@312)` | `neg_step_reward_norm` | 0.937 | 0.150 (0.113) / 0.662 | 0.164 / 0.682 | +2.95 | 0.053 (0.031) / 0.641 | 0.167 / 0.639 | 0.232 |
| `i2_implicit_prm_dpo (end@312)` | `neg_prefix_reward` | 0.937 | 0.061 (0.007) / 0.508 | 0.078 / 0.529 | +4.02 | 0.028 (0.001) / 0.411 | 0.044 / 0.409 | 0.071 |
| `i2_implicit_prm_dpo (end@312)` | `first_error_post` | 0.937 | 0.056 (0.059) / 0.507 | 0.049 / 0.486 | -4.12 | 0.088 (0.091) / 0.591 | 0.138 / 0.599 | 0.218 |

## Key Findings

1. **Both Implicit PRM variants trail discriminative Soft-Min MIL (`M3`) by `+14.5` to `+31.8` Step@1 points:** On identical data and backbone, `M3` (`prob_drop`: `0.553 / 0.557 / 0.518 / 0.686`, `PB F1 0.738`) crushes `I1` CE (`0.402 / 0.412 / 0.294 / 0.394`, `PB F1 0.433`) and `I2` DPO (`0.408 / 0.427 / 0.312 / 0.368`, `PB F1 0.466`) across every split—even though `I2` DPO reaches a strong `0.937` validation outcome AUROC.
2. **DPO likelihood displacement vs. CE:** `I2` DPO lifts validation outcome AUROC (`0.894 → 0.937`), ActPRM/PRM800K AUROC-1st (`+4.2` / `+2.4`), and PB F1 (`0.433 → 0.466`), yet barely moves ActPRM Step@1 (`+0.6`) and slightly drops ProcessBench Step@1 (`0.394 → 0.368`). Consistent with classic DPO displacement, both passing and failing trajectory rewards drift negative ($R(\tau^+) \approx -1.76$, $R(\tau^-) \approx -9.36$), breaking `neg_prefix_reward` (`0.061`) and `first_error_post` (`0.056`) and leaving a large `+1.51` late-step offset even under the strongest readout `neg_step_reward`.
3. **Token-sum dilution under OOD granularity shift:** Both `I1` and `I2` collapse hardest on zero-shot PRM800K (`0.294`–`0.312` Step@1, `-20.6` to `-22.4` pts below `M3`), confirming our C004/C005 hypothesis that summing token-level log-ratios suffers severely across step-length shifts compared to direct discriminative step-validity scoring (`StepValueHead`).
