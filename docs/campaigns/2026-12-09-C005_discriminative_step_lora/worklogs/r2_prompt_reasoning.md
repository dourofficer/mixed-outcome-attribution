# Worklog: `r2_prompt_reasoning` (`R2`: Frozen `Qwen3.5-9B` Reasoning-Mode Prompting, `4096`-Token Cap)

- **Campaign / Node:** `C005_discriminative_step_lora` / `D006`
- **Status:** **COMPLETE** (`.done`, `results.json`, `summary.md` verified across all `5,958` deduplicated failed trajectories)
- **Jobs:** `1137755` (`c005_r2`, 1× RTX A6000 48GB `node08`, `9h41m51s`, exit `0:0`, `.done`)
- **Code & Config:** [score.py](../../../../src/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/score.py), [evaluate.py](../../../../src/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/evaluate.py), [config.yaml](../../../../scripts/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/config.yaml)
- **Artifacts:** [results.json](../../../../assets/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/results.json), [summary.md](../../../../assets/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/summary.md), [slurm_1137755.out](../../../../assets/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/slurm_1137755.out)

## Setup

Frozen zero-shot `Qwen/Qwen3.5-9B` in reasoning mode (`enable_thinking=True`, greedy decoding capped at `max_think_tokens=4096`, `max_prompt_tokens=4096`), followed by exact candidate log-probability scoring over `"Step 1" .. "Step T"` using the error-known prompt (`lp_steps_error_known`). Evaluates all `5,958` deduplicated failed traces across `actprm_clean_test` (`846`), `actprm_test_extra` (`876`, reconstructing full locked `actprm_test` `1,722`), `prm800k_test` (`2,013`), and `processbench_test` (`2,221`).

## Verified Final Results (100% Complete, All 4 Splits)

| Eval Split | `n_failed` | Mean / Med Think Toks | Closed `</think>` % | Step@1 (`all`) | Step@1 (`early`) | Step@1±1 | MRR | AUROC-1st | Offset | `closed_only` Step@1 (`n`) | `capped_only` Step@1 (`n`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actprm_clean_test` | 846 | 4,083 / 4,096 | 1.2% | **0.584** | 0.589 | 0.723 | 0.716 | **0.836** | -0.72 | 0.600 (10) | 0.584 (836) |
| `actprm_test` *(locked)* | 1,722 | 4,085 / 4,096 | 1.0% | **0.593** | 0.600 | 0.728 | 0.724 | **0.842** | -0.85 | 0.765 (17) | 0.591 (1,705) |
| `prm800k_test` | 2,013 | 3,985 / 4,096 | 7.7% | **0.608** | 0.615 | 0.720 | 0.727 | **0.871** | -0.80 | 0.890 (155) | 0.584 (1,858) |
| `processbench_test` | 2,221 | 4,022 / 4,096 | 3.8% | **0.607** | 0.620 | 0.772 | 0.766 | **0.870** | -0.84 | 0.894 (85) | 0.596 (2,136) |

**ProcessBench subset breakdown (`Step@1 / Step@1±1 / AUROC-1st / offset`):**
- `gsm8k` (`n=207`): `0.749 / 0.865 / 0.907 / -0.43`
- `math` (`n=594`): `0.582 / 0.779 / 0.865 / -0.84`
- `olympiadbench` (`n=661`): `0.592 / 0.737 / 0.872 / -1.01`
- `omnimath` (`n=759`): `0.601 / 0.772 / 0.862 / -0.81`

## Key Findings

1. **Strong zero-shot reasoning bar—at ~400× inference compute:** Allowing up to `4,096` thinking tokens lifts frozen `Qwen3.5-9B` substantially over direct prompting (`R0`: `0.517 / 0.523 / 0.431 / 0.618`) on ActPRM (`+6.7` / `+7.0`) and PRM800K (`+17.7`), reaching `0.584 / 0.593 / 0.608 / 0.607`. On the `1.0%–7.7%` of traces where `</think>` closes naturally before `4,096` tokens, accuracy jumps to `0.890` (PRM800K) and `0.894` (ProcessBench).
2. **Single-pass outcome-only Soft-Min MIL (`M3`) beats `R2` by `+7.9` pts on ProcessBench at ~400× lower compute:** Even with `4,096` generated reasoning tokens per trace (~`9h42m` for `5,958` traces vs. ~`1.5m` for a single discriminative forward pass), `R2` trails single-pass outcome-only `M3` (`prob_drop`: `0.686` Step@1, `0.893` AUROC-1st) by **`-7.9` pts** on zero-shot ProcessBench (`0.607` vs. `0.686`) and is closely matched on ActPRM (`0.584` vs. `0.553` clean; `0.593` vs. `0.557` locked).
3. **Budget-saturation failure mode:** Because `Qwen3.5-9B` has only binary thinking on/off (no reasoning-effort knob), `92.3%–99.0%` of traces hit the `4,096`-token thinking cap before emitting `</think>`, introducing an early-bias offset (`-0.72` to `-0.85` steps) whenever truncated thoughts only finished checking early steps.
