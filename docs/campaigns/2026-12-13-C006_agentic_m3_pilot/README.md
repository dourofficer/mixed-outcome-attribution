# Campaign: M3 Length-Invariant Soft-Min MIL on Multi-Agent Trajectories

**Campaign:** C006   **Opened:** 2026-12-13   **Nodes:** D007   **Launch:** manual   **Status:** open

**Experiments folder:** `c006_agentic_m3_pilot` under `src/experiments/`, `scripts/experiments/` and `assets/experiments/`

## Question

Can `M3` (Length-Invariant Soft-Min MIL, $\kappa=1$, single class-balanced binary outcome BCE on `Qwen3.5-9B` bf16 LoRA + `StepValueHead`) transfer from math CoT (`D006`) to multi-agent trajectories—trained strictly from root-level pass/fail outcomes on non-GAIA Magentic-One rollouts from `nguyenthanhdo/trajectories-v1.2` (`1,840` traces: `90%` web/coding with timeout fails capped + `10%` math keeping all `97` math fails, zero step labels, zero GAIA leakage)—and localize failure steps zero-shot OOD on `Who&When Hand-Crafted` (`n=58`), `TraceElephant Magentic-One` (`GAIA n=74`, `AssistantBench n=16`), and `MP-Bench MagenticOne_GAIA` (`n=88` majority-vote / `n=100` union)? Specifically, what works and what breaks across agentic step granularities, readouts (`prob_drop` vs. `first_error_post` vs. `neg_logit`), and epochs (`ep1` vs. `ep2`)?

Hypothesis: Using role-aware head+tail per-step truncation (`512` observation / `1,024` reasoning tokens) with dynamic per-trace budget preservation (`16,384` train / `32,768` eval) lets `Qwen3.5-9B` encode complete multi-agent trajectories without dropping failure steps, while `M3`'s length-invariant smooth-min pooling (`-log T` normalized) prevents logit inflation across variable-length agent rollouts (`3`–`130` steps). Potential failure modes to diagnose include residual timeout/termination shortcutting, error recovery in passing traces violating strict weakest-link MIL, step-granularity shift (`Orchestrator (thought)` ledgers in Who&When; per-LLM-call steps in TraceElephant), and visual blindspots on screenshot-heavy `WebSurfer` turns.

## Decision

Determine whether direct outcome-only `M3` learns genuine step-level failure localization on multi-agent trajectories (beating uniform random chance across OOD benchmarks) and identify which readout and data/structural failure modes dominate, guiding the next iteration of agentic MIL training.

## Done condition

1. Curated training split (`trajectories-v1.2`, Option A: `0%` GAIA, `10%` math keeping all `97` math fails, web/coding timeout fails capped at `≤20%` of web/coding fails) and normalized test splits (`Who&When Hand-Crafted`, `TraceElephant Magentic-One GAIA`, `TraceElephant Magentic-One AssistantBench`, `MP-Bench MagenticOne_GAIA`) built and verified leakage-free (`0` overlapping GAIA tasks).
2. `M3` trained for `2` full epochs on `2× NA100q` GPUs without validation checkpoint selection, and both `ep1` and `ep2` checkpoints evaluated on all 4 test subsets with `Top-1`, `Top-3`, and `Top-5` accuracy across `prob_drop`, `first_error_post`, and `neg_logit`, accompanied by error-mode diagnostics.

## Kill bar

None (exploratory diagnostic pilot to observe what works and what breaks across 2 epochs; confirmed by [RESEARCHER] on 2026-12-13).

## Experiments

| Experiment | Answers | After | Cards | Status |
| ---------- | ------- | ----- | ----- | ------ |
| `prep_agentic_data` | Fetch `nguyenthanhdo/trajectories-v1.2`, curate the Option A non-GAIA training split (`~1,840` traces: `90%` web/coding with capped timeout fails + `10%` math keeping all `97` math fails), parse and normalize all 4 OOD test sets (`Who&When Hand-Crafted`, `TraceElephant Magentic-One GAIA` & `AssistantBench`, `MP-Bench MagenticOne_GAIA` excluding Who&When duplicates), and assert `0` GAIA task overlap | none | 0 (CPU) | done → worklogs/prep_agentic_data.md |
| `m3_agentic_lora` | Train `M3` (`Qwen3.5-9B` bf16 LoRA `r=16, alpha=32` + `StepValueHead`, $\kappa=1.0$, class-balanced binary outcome BCE, role-aware head+tail truncation, `max_seq_len=16384` train / `32768` eval, `2` epochs) on `2× RTXA6Kq` GPUs and score `ckpt_ep1` and `ckpt_ep2` on all 4 test sets (`Top-1 / Top-3 / Top-5` across `prob_drop`, `first_error_post`, `neg_logit`) | `prep_agentic_data` | 2 (`RTXA6Kq`) | done → worklogs/m3_agentic_lora.md |
| `m3_agentic_v2_balanced_warmstart` | Warm-start `M3` from C005 math `ckpt_end.pt` (`ep0` zero-shot baseline), train `2` epochs with exact 50/50 class-balanced mixed-sibling-paired domain-stratified batches (`8 pass + 8 fail`, `148` steps/ep, `w_pos=w_neg=1.0`) and calmer optimization (`lr_lora=2e-5`, `lr_head=1e-4`, `wd=0.05`, `warmup=0.10`) on `2× PA100q` GPUs, and score `ep0`, `ep1`, and `ep2` on all 4 OOD test sets | `prep_agentic_data` | 2 (`PA100q`) | done → worklogs/m3_agentic_v2_balanced_warmstart.md |

## Approach

Training uses `setup/model/qwen35_9b_lora_longctx_v1.yaml` (`Qwen/Qwen3.5-9B` bf16 text decoder, `lm_head` dropped, LoRA `r=16, alpha=32` across all 12 hybrid linear/full attention and MLP projections) + float32 `StepValueHead` (`init_bias=0.0` matching C005 `M3`), trained with `M3` length-invariant smooth-min pooling $S_{\min}(z;\kappa=1) = -(\mathrm{logsumexp}_t(-z_t) - \log T)$ and class-balanced binary outcome BCE (equal total positive and negative loss weight). Every turn is formatted as `[Step t | AgentName]\n<content>` with explicit termination strings stripped, observation turns (`WebSurfer`, `ComputerTerminal`, `FileSurfer`, `user`) head+tail capped at `512` tokens (60/40 split) and reasoning turns (`Orchestrator`, `Coder`, `Assistant`, `Orchestrator (thought)`) capped at `1,024` tokens, plus proportional dynamic shrinking whenever a trace still exceeds `max_seq_len` so zero steps are dropped. Non-agent user/human prompt turns (`step 0`) are masked from both MIL pooling and test-time error ranking (when ground truth never assigns step 0, verified during prep). Multi-GPU training uses gradient checkpointing, micro-batch size `1` per GPU, gradient accumulation to effective batch size `16` (`8` traces per GPU per step), and packed-CPU `gloo` gradient synchronization. No validation split, no prompting baselines, and only `Top-1 / Top-3 / Top-5` accuracy (`Hit@k` any-hit for MP-Bench).
