# Worklog: `clean_actprm_ablation` (`R1`, `A1`, `A3`, `A4` on Clean 5k ActPRM)

- **Campaign / Node:** `C005_discriminative_step_lora` / `D006`
- **Status:** **COMPLETE** (`.done`, `results.json`, `summary.md` verified across all 4 arms: `R1`, `A1`, `A3`, `A4`)
- **Jobs:** `1137196` (`c005_r1`, 1× RTX A6000 `node16`, `5h45m`, `.done_r1`), `1137198` (`c005_a134`, 2× RTX A6000 `node08`, `A1` & `A3` complete, `A4` clipped at 10h walltime), and `1137536` (`c005_a4`, 2× A100 40GB `node13` → resumed scoring on `node09`, `A4` complete to `step 312`, `.done_a4`)
- **Code & Config:** [train.py](../../../../src/experiments/c005_discriminative_step_lora/clean_actprm_ablation/train.py), [score.py](../../../../src/experiments/c005_discriminative_step_lora/clean_actprm_ablation/score.py), [evaluate.py](../../../../src/experiments/c005_discriminative_step_lora/clean_actprm_ablation/evaluate.py), [config.yaml](../../../../scripts/experiments/c005_discriminative_step_lora/clean_actprm_ablation/config.yaml)
- **Artifacts:** [results.json](../../../../assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/results.json), [summary.md](../../../../assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/summary.md), [summary_a4.md](../../../../assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/summary_a4.md), [slurm_r1_1137196.out](../../../../assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_r1_1137196.out), [slurm_a134_1137198.out](../../../../assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_a134_1137198.out), [slurm_a4_1137536.out](../../../../assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_a4_1137536.out)

## Controlled `5k`-Scale (`10,000`-Trace) Benchmark Table (All 9 Core Arms Complete)

All trained LoRA arms share identical `Qwen/Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32`) + linear `StepValueHead` (`LayerNorm(4096) -> Linear(4096, 1)`), 1.0 epoch = `312` steps (`32` traces/step), cosine LR (`5e-5` LoRA / `5e-4` head), `seed=20261209`, and locked first-error posterior $\log q_t$ readout (`ckpt_end` at `step 312`). Block A = tasks `1..5,000` and Block B = tasks `5,001..10,000` of `actprm_clean_mixed_10k_v1.yaml` (strictly disjoint, `0%` outcome-vs-step disagreement).

| ID | Arm / Objective | Training Data (`10k` traces) | `actprm_clean_test` (`n=846`) Step@1 (`early`) / AUROC-1st | `actprm_test` (`n=1,722`) Step@1 / AUROC-1st | `prm800k_test` (`n=2,013`) Step@1 (`early`) / AUROC-1st | `processbench` (`n=2,221`) Step@1 / AUROC-1st | ActPRM Offset |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `R0` | `prompt_direct` (`neutral` / `err_known`) | Zero-shot frozen LLM | `0.486`–`0.517` / `0.802`–`0.834` | `0.492`–`0.523` / — | `0.419`–`0.431` / `0.798`–`0.818` | `0.567`–`0.618` / — | `-0.16` to `-0.09` |
| `R1` | `step_supervised` *(ceiling)* | Block A+B fails (`10k` step-labeled) | **`0.582`** (`0.576`) / **`0.880`** | **`0.592`** / **`0.883`** | **`0.551`** (`0.551`) / **`0.869`** | **`0.711`** / **`0.919`** | `-0.12` |
| `A0` | `OAT` *(official 3-seed, raw)* | Block A+B passes (`10k` pass only) | `0.099` (`0.105`) / `0.490` | `0.106` / `0.486` | `0.034` (`0.025`) / `0.455` | `0.178` / `0.550` | `-0.12` |
| `A1` | `L_surv` *(disjoint tasks)* | Block A pass (`5k`) + Block B fail (`5k`) | `0.329` (`0.296`) / `0.732` | `0.336` / `0.752` | `0.384` (`0.371`) / `0.795` | `0.417` / `0.790` | `+1.97` |
| `A2` | `L_surv` *(mixed tasks)* | Block A (`5k` mixed pairs) | `0.418` (`0.393`) / `0.759` | `0.436` / `0.778` | `0.474` (`0.467`) / `0.833` | `0.524` / `0.833` | `+1.53` |
| `A3` | `L_surv + L_pair` *(PURE only)* | Block A (`5k` mixed pairs) | `0.392` (`0.366`) / `0.747` | `0.401` / `0.766` | `0.460` (`0.453`) / `0.829` | `0.489` / `0.818` | `+1.70` |
| `A4` | **`L_surv + L_match` *(minimal 2-term)*** | Block A (`5k` mixed pairs) | **`0.467`** (`0.451`) / **`0.800`** | **`0.491`** / **`0.816`** | **`0.524`** (`0.522`) / **`0.858`** | **`0.640`** / **`0.883`** | **`+0.94`** |
| `A5` | `L_surv + L_pair + L_match` ($\gamma_{\mathrm{div}}=0$) | Block A (`5k` mixed pairs) | `0.463` (`0.444`) / `0.782` | `0.481` / `0.799` | `0.513` (`0.509`) / `0.846` | `0.575` / `0.852` | `+1.11` |
| `A6` | `L_surv + L_divpair + L_match` ($\gamma_{\mathrm{div}}=1.5$) | Block A (`5k` mixed pairs) | `0.461` (`0.444`) / `0.798` | `0.481` / `0.813` | `0.499` (`0.496`) / `0.845` | `0.590` / `0.864` | `+1.05` |

## Matched Mid-Epoch Trajectory (`step 52 / 104 / 156 / 208 / 312`, `actprm_clean / prm800k / pb` Step@1)

| Arm | Step `52` | Step `104` | Step `156` | Step `208` | Step `312` (Final) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A1` (`L_surv` disjoint) | `0.264 / 0.303 / 0.385` | `0.227 / 0.263 / 0.301` | `0.194 / 0.293 / 0.278` | `0.253 / 0.329 / 0.348` | `0.329 / 0.384 / 0.417` |
| `A2` (`L_surv` mixed) | `0.349 / 0.360 / 0.473` | `0.264 / 0.376 / 0.361` | `0.208 / 0.347 / 0.301` | `0.253 / 0.322 / 0.323` | `0.418 / 0.474 / 0.524` |
| `A3` (`L_surv + L_pair`) | `0.298 / 0.341 / 0.395` | `0.173 / 0.235 / 0.215` | `0.247 / 0.345 / 0.293` | `0.296 / 0.372 / 0.359` | `0.392 / 0.460 / 0.489` |
| `A4` (`L_surv + L_match`) | **`0.379 / 0.387 / 0.495`** | **`0.385 / 0.458 / 0.502`** | `0.351 / 0.462 / 0.490` | **`0.423 / 0.477 / 0.556`** | **`0.467 / 0.524 / 0.640`** |
| `A5` (`+L_pair+L_match`, $\gamma_{\mathrm{div}}=0$) | `0.317 / 0.339 / 0.404` | `0.137 / 0.125 / 0.148` | `0.290 / 0.379 / 0.357` | `0.352 / 0.416 / 0.433` | `0.463 / 0.513 / 0.575` |
| `A6` (`+L_divpair+L_match`, $\gamma_{\mathrm{div}}=1.5$) | `0.342 / 0.368 / 0.451` | `0.382 / 0.393 / 0.457` | **`0.370`** `/ 0.365 / 0.406` | `0.421 / 0.454 / 0.521` | `0.461 / 0.499 / 0.590` |

## Key Scientific Findings

1. **Success-only fails (`A0`), mixed-outcome curation is huge (`A1 → A2`):** One-class latent anomaly detection (`A0` OAT) sits at near-chance (`0.099` ActPRM / `0.034` PRM800K / `0.178` PB). Switching `L_surv` from disjoint tasks (`A1`) to matched-difficulty mixed-outcome sibling pairs (`A2`, identical loss and data size) adds **`+8.9` pts** ActPRM clean (`0.329 → 0.418`), **`+10.0` pts** ActPRM locked (`0.336 → 0.436`), **`+9.0` pts** PRM800K (`0.384 → 0.474`), and **`+10.7` pts** ProcessBench (`0.417 → 0.524`) — even though `A1` achieved *higher* outcome AUROC (`0.945` vs `0.944`), proving disjoint pass/fail training exploits task-level shortcuts.
2. **Unsteered PURE pairwise contrast (`L_pair`) alone (`A3`) HURTS localization:** Adding `L_pair` without the cross-rollout matcher (`A2 → A3`) **regresses all 4 benchmarks** (`-2.6` ActPRM clean, `-3.5` ActPRM locked, `-1.4` PRM800K, `-3.5` PB) and worsens late-step bias (`+1.70` vs `+1.53`), while pushing val outcome AUROC to `0.949`.
3. **Minimal 2-term `A4` (`L_surv + L_match`) dominates EVERY label-free arm (`A1..A6`) on ALL 4 benchmarks:** Dropping `L_pair` (PURE soft-min $\kappa$, margin $\beta$, and divergence steering $\gamma_{\mathrm{div}}$) completely yields the **highest Step@1, highest AUROC-1st, and lowest late-step offset across every single test split**: **`0.467` / `0.800`** on `actprm_clean_test`, **`0.491` / `0.816`** on `actprm_test`, **`0.524` / `0.858`** on zero-shot OOD `prm800k_test` (+`1.1` over `A5`, +`2.5` over `A6`, +`9.3` over `R0`), and **`0.640` / `0.883`** on zero-shot OOD `processbench_test` (`F1 = 0.687`; +`6.5` over `A5`, +`5.0` over `A6`, +`2.2` over `R0`).
4. **Recovering 90–95% of the step-supervised oracle OOD with zero step labels:** At just `5k` mixed tasks and a 2-term loss (`L_surv + L_match`), `A4` recovers **`80.2%`** of `R1` on ActPRM clean (`0.467 / 0.582`), **`95.1%`** on zero-shot PRM800K (`0.524 / 0.551`, `AUROC-1st 0.858 / 0.869 = 98.7%`), and **`90.0%`** on zero-shot ProcessBench (`0.640 / 0.711`, `AUROC-1st 0.883 / 0.919 = 96.1%`).
