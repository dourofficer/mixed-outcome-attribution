# Campaign: Long-CoT Soft-Min MIL Pilot on OpenR1-Math-220k and DeltaBench

**Campaign:** C008   **Opened:** 2026-12-15   **Node:** D009   **Launch:** ask   **Status:** active

**Experiments folder:** `c008_longcot_deltabench_pilot` under `src/experiments/`, `scripts/experiments/` and `assets/experiments/`

## Question

How far does C005's exact winning recipe (`Qwen3.5-9B` LoRA + Length-Invariant Soft-Min MIL with $\kappa=1$, trained on 10,000 balanced mixed-outcome traces) go when trained on public DeepSeek-R1 Long-CoTs (`open-r1/OpenR1-Math-220k`) and evaluated on **DeltaBench** (in-domain Math plus OOD Code, PCB, and General Reasoning), compared against heuristics, zero-shot C005 short-CoT Soft-Min MIL, top open step-supervised PRMs (`Qwen2.5-Math-PRM-7B`, `Skywork-o1-Open-PRM-7B`), and `Qwen3.5-{9B, 27B}` reasoning critics?

## Decision

Determine whether standard binary-outcome Soft-Min MIL transfers from linear short-CoT math (`C005`) to organic backtracking Long-CoTs (`DeltaBench`) and diagnose where it succeeds or breaks (backtracking on $y=1$, paragraph-to-section granularity, or cross-domain transfer) before scaling to multi-domain Long-CoT training (`SYNTHETIC-1`), Hard2Verify, or backtracking-aware MIL modifications.

## Done condition

Clean, deduplicated 10,000-trace Mixed `OpenR1-Math-220k` split (`5,000` pass/fail pairs) and standardized DeltaBench eval pack curated; all baselines (`heuristics`, zero-shot C005 MIL, `Qwen2.5-Math-PRM-7B`, `Skywork-o1-Open-PRM-7B`, `Qwen3.5-9B` reasoning critic, `Qwen3.5-27B` reasoning critic) and 1 trained `OpenR1-Math-220k` Soft-Min ($\kappa=1$) MIL model evaluated on DeltaBench under primary metrics (**Section Macro-F1** and **`Section@1` / `Section-Hit@1` / Section AUROC**) plus secondary paragraph-level **`Step@1`**, broken down by domain (`Math`, `Code`, `PCB`, `General`) and reflection/backtracking slices, with all worklogs written.

## Kill bar

None (diagnostic pilot confirmed by [RESEARCHER] on 2026-12-15).

## Experiments

| Experiment | Answers | After | Cards | Status |
| ---------- | ------- | ----- | ----- | ------ |
| `data_curation_openr1_math` | Curates initial v1 10k Mixed split (`openr1_math_mixed_10k_v1`) + standardized DeltaBench v1 eval JSONL (v1 train split retired after ~60% `y=0` false-negative audit; DeltaBench eval pack retained) | none | 0 (CPU) | done → worklogs/data_curation_openr1_math.md |
| `openr1_math_softmin_mil` | Initial v1 Soft-Min MIL run on `openr1_math_mixed_10k_v1` (stopped at step 23 after ~60% `y=0` noise audit) | `data_curation_openr1_math` | 1 | stopped → worklogs/openr1_math_softmin_mil.md |
| `data_curation_openr1_math_v2` | Curates 100% Certified-Gold think-only `OpenR1-Math-220k` 12k split (`1,600` train pairs [`79.4%` Mixed + `20.6%` exact-matched Disjoint] + `400` pure Mixed val pairs) with zero length/source/format shortcuts | `data_curation_openr1_math` | 0 (CPU, node07) | done → worklogs/data_curation_openr1_math_v2.md |
| `openr1_math_softmin_mil_v2` | Initial v2 run on `openr1_math_cert_12k_v2`; post-run audit found `set_active_adapter(..., trainable=False)` froze all 496 LoRA tensors (linear-probe baseline only) | `data_curation_openr1_math_v2` | 1 | done (linear probe) → worklogs/openr1_math_softmin_mil_v2.md |
| `openr1_math_softmin_mil_v3` | True bug-fixed C005 Length-Invariant Soft-Min MIL ($\kappa=1$) LoRA baseline (`trainable=True`, `append_eos=False`) on `openr1_math_cert_12k_v2`, evaluated on DeltaBench v1 | `data_curation_openr1_math_v2` | 1 | done → worklogs/openr1_math_softmin_mil_v3.md |
| `iter1_softmin_opt` | Iteration 1: fixes v3 optimization starvation & under-convergence (decoupled LoRA/head grad clipping, `lr_head=2e-4`, `batch_pairs=8` × 3 epochs = 600 steps, same Soft-Min $\kappa=1$) | `openr1_math_softmin_mil_v3` | 1 | done → worklogs/iter1_softmin_opt.md |
| `iter2_noterm_softmin` | Iteration 2: symmetric Terminal/Boxed-Masked Soft-Min $\kappa=1$ (excludes `t >= T-2` and `\boxed{` steps from the training bag pool on both `y=1` and `y=0` to test eliminating the `-2.0` to `-3.0` terminal cliff) | `iter1_softmin_opt` | 1 | done (regressed vs iter1) → worklogs/iter2_noterm_softmin.md |
| `deltabench_baselines` | Benchmarks heuristics, zero-shot C005 short-CoT Soft-Min MIL, `Qwen2.5-Math-PRM-7B`, `Skywork-o1-Open-PRM-7B`, and `Qwen3.5-{9B, 27B}` reasoning critics on DeltaBench | `data_curation_openr1_math` | 1–2 | partial (`heuristics`, `c005_softmin_zeroshot`, `qwen25_math_prm_7b`, `skywork_o1_prm_7b` done; generative critics optional) → worklogs/deltabench_baselines.md |
| `deltabench_paper_repro` | Faithful reproduction of `arXiv:2502.19361` Table 2 & Table 3 open-weight baselines (Subset A: 5 small section-level PRMs; Subset B: `Qwen2.5-Math-PRM-72B`; Subset C: 6 open-weight LLM critics) under exact official `evaluation.py` + untruncated protocols | `data_curation_openr1_math` | 2 | done (`12/12` models, `1,236/1,236` each) → worklogs/deltabench_paper_repro.md |

## Approach

We keep the pilot strictly faithful to C005's winning Soft-Min MIL recipe (`Qwen/Qwen3.5-9B` bf16 text decoder with hybrid `r=16, alpha=32` LoRA adapters, float32 `StepValueHead` with `init_bias=0.0`, logit-pooled Length-Invariant Soft-Min $\kappa=1$ binary BCE, `lr_lora=5e-5`, `lr_head=5e-4`, 32 traces/step, 1 epoch = 312 steps) while extending sequence length to Long-CoT (`qwen35_9b_lora_longcot_v1`: `max_seq_len=8192`, `eval_max_seq_len=16384`). Because `open-r1/OpenR1-Math-220k`'s raw `correctness_math_verify=False` flag contains ~62% false negatives (`correctness_llama=True`), `data_curation_openr1_math` enforces strict outcome hygiene (`y=1`: `math_verify==True`; `y=0`: `math_verify==False` AND `llama!=True` AND `finish_reason=='stop'`), caps training traces at `<= 8,192` tokens, and applies exact plus n-gram deduplication against all 1,217 unique DeltaBench questions. On DeltaBench (`data/deltabench/Deltabench_v1.csv`), we always read trace text from `sections` (avoiding the 87 Excel-truncated `long_cot` rows) and ground-truth error section indices from `reason_error_section_numbers` (avoiding the 264 column-shifted `sections_labeled_info` rows), excluding the 63 zero-error rows from localization denominators. Training splits traces on `\n\n` paragraphs; at DeltaBench evaluation time, discriminative scorers report both within-section pooled scores (`min`/`SoftMin` over paragraph logits for `-z_t`, `max` over paragraph `prob_drop`) and direct section-boundary readouts under DeltaBench's official Section Macro-F1 (Z-score outlier rule `< mu - sigma` for PRMs/MIL, parsed section list for `Qwen3.5` reasoning critics), `Section@1` / `Section-Hit@1` / Section AUROC (primary), and paragraph-level `Step@1` on the 1,108/1,173 clean `error_step` rows (secondary). New setup files to be written in Experiment 1–3: `setup/dataset/deltabench_v1.yaml`, `setup/dataset/openr1_math_mixed_10k_v1.yaml`, `setup/metric/deltabench_attribution_v1.yaml`, `setup/model/qwen35_9b_lora_longcot_v1.yaml`, and baseline model setup files (`qwen25_math_prm_7b_v1`, `skywork_o1_prm_7b_v1`, `qwen35_9b_reasoning_critic_v1`, `qwen35_27b_reasoning_critic_v1`); C005's short-CoT MIL checkpoint is referenced directly by path without copying.
