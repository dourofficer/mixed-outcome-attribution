# Campaign: Baseline reproduction and controlled evaluation

**Campaign:** C011   **Opened:** 2027-01-02   **Node:** [D012](../../decisions/nodes/D012-baseline-reproduction/node.md)   **Launch:** auto   **Status:** active

**Experiments folder:** `c011_baseline_reproduction` under `src/experiments/`, `scripts/experiments/` and `assets/experiments/`.

## Question

How accurately do existing prompting, training-free and outcome-supervised methods localize the decisive error under common candidate sets, backbones and training populations where applicable?

## Decision

Determine which comparisons support manuscript claims, which require qualification and which competitors are strongest. C011 owns external baseline reproduction in parallel with C010. C010 retains method development and internal MIL controls. Coordinate with its planned `controlled_baselines_2bb` row to avoid duplicate execution.

## Done condition

Deliver a standalone, clean-environment-tested `baselines/` package with code, data, pinned dependencies, provenance, tests, runnable scripts and manuscript-ready results. Verify all 357 traces, both heuristics, six controlled methods on both backbones, the two SOAP oracle settings, five handoff-ready prompting methods and cited supervised results. Account for every cell with a verified result, a documented feasibility exception or a pending external prompt result. External prompting completion is optional for closure. Leave `icml-draft/` untouched.

## Kill bar

Stop an individual reproduction when essential implementation requirements cannot be recovered faithfully. Record the missing requirement and affected cells without a rescue run. Continue independent methods. No performance threshold stops a method.

## Experiments

| Experiment | Answers | After | Cards | Status |
| --- | --- | --- | --- | --- |
| `b01_source_audit` | Pin upstream versions, audit local ports and verify supervised quotations | none | 0 | planned |
| `b02_eval_contract` | Verify candidate indices, shared metrics and replaceable corpus interface | b01 | 0 | planned |
| `b03_heuristics` | First-Step and expected Uniform Random accuracy | b02 | 0 | planned |
| `b04_prompting` | Validate five prompting methods for external handoff | b02 | 0 | planned |
| `b05_masprism` | ReCast MASPrism on both backbones | b02 | 1–2 | planned |
| `b06_progress_advantage` | Official failure attribution scoring | b02 | 2 | planned |
| `b07_oat` | ReCast OAT on successful traces | b02 | 1–2 | planned |
| `b08_soap` | Original SOAP with reusable features from failed traces | b02 | 1–2 | planned |
| `b09_soap_oracle` | Global and per-benchmark test-tuned ceilings | b08 | 0–1 | planned |
| `b10_implicit_prm` | Train and evaluate mixed-outcome Implicit PRM | b02 | 2 | planned |
| `b11_tips` | Train and evaluate outcome-only LoRA-GRPO critic | b02 | 2 | planned |
| `b12_comparison` | Verify predictions and generate tables with provenance | b03–b11 resolved | 0 | planned |
| `b13_release_validation` | Test standalone installation, data replacement, smoke and reporting outside the repository | b12 | 0 | planned |

Dependencies abbreviate experiment names by their unique numeric prefix. Card estimates are provisional. Record run cards and launch automatically after verified smoke tests. Use only the two A100s on node13 via gpu-pool, serialize two-card runs, and respect the shared eight-GPU quota across campaigns.

## Approach

### Sources and scope

Use [ReCast](https://anonymous.4open.science/r/ReCast-5FB6) for the candidate policy, MASPrism, CHIEF and OAT. Quote AgenTracer, StepFinder, ASCon and ReCast 9B/27B from the [ReCast paper](https://arxiv.org/abs/2610.11334) with table references, training conditions and missing cells preserved. Do not train supervised methods.

Audit existing `baselines/` and `~/workspace/backup/attrib-prompting/{vendored,baselines-rp}/` against original sources. Check Who&When All-at-Once and Step-by-Step, SDBL and ErrorProbe for prompt fidelity, answer access, stopping, parsing, fallbacks and index mapping. Follow [Progress Advantage](https://github.com/deeplearning-wisc/progress-advantage) directly for failure attribution, recording actual checkpoint pairs and aggregation. Use [Implicit PRM](https://github.com/PRIME-RL/ImplicitPRM) and [TIPS](https://github.com/RUCBM/TIPS) with documented agent adaptations. Keep environment observations out of policy-token scoring. Record upstream revisions, licenses and differences for every method.

### Data and evaluation

Freeze new setup `recast_eval_357_v1` using ReCast candidate exports and original index mappings. Verify identities and eligible actions for WW-HC 58, WW-AG 124, TE-M1 90 and TE-Cap 85. Excluding two records alone is insufficient. Require the same candidate manifest for C010 comparisons and rescore when necessary. Use `agentic_topk_hit_v1` with exact Top-1 primary and Top-3/5 for ranking methods. Keep discrete judges and TIPS at Top-1. Report coverage, failures, costs and three fixed seeds with mean and variation for stochastic training.

Start with new setup `prepared_5k4_v26_v1` referencing `assets/experiments/c010_agentic_mil_full/prepared_5k4_v26/` in orchestration configs, derived from `trajectories_v32_captain_v1` (2,400) and `trajectories_v32_m1_v1` (3,000). Select passing rows for OAT, failing rows for SOAP and both for Implicit PRM and TIPS. Match C010's final joint or system-specific population via configuration. Version corpus manifests and key caches by input content, preprocessing, model revision and extraction settings. Test replacement without code edits, preserving earlier results and independent evaluation caches.

Use local `~/hub/Qwen/Qwen3.5-9B` and `~/hub/mistralai/Ministral-3-8B-Reasoning-2512-text`. Check `qwen35_9b_lora_longctx_v3` and `ministral3_8b_reasoning_lora_longctx_v1` for compatibility. Freeze new method-specific setups for incompatible budgets, reference pairs, frozen extraction or generative training. Record final IDs on each card.

### SOAP ceiling

Recover spectral fitting, layer and band choices, attention propagation and scoring from `~/workspace/soap/`. Report the original configuration separately. Only b09 may optimize on test labels, within existing SOAP hyperparameters. Save the full search space and trial metrics. Select one configuration per backbone maximizing unweighted macro Top-1 across four splits and a second set maximizing each split independently. Report Top-3/5 at the corresponding Top-1 choices. Mark both as test-tuned empirical ceilings and exclude them from held-out claims.

### Portable package and handoff

Keep campaign launchers and raw run artifacts in the project experiment layout. Ship all reproduction logic, portable configs, lockfile, tests, scripts, documentation and data under `baselines/` without imports or runtime paths into the parent project. Reference existing data during development. Include redistributable data in transfer exports and preparation instructions for restricted sources. Keep model locations configurable and credentials out of the package.

For b04 provide a quick start, configurable OpenAI-compatible endpoint, GPT-5.6 Luna with task answers, retries, resume, usage and cost reports, prediction validation and return instructions. Exercise mocks first and use `OPENAI_API_KEY` only for minimal bounded correctness checks. Never run the full prompting benchmark locally. The researcher handles transfer. Support external smoke, run, report and import without exposing secrets.

Under `baselines/results/` separate `published/`, `reproduced/` and `soap_oracle/`. Generate `tables/top1.csv`, `tables/topk.csv`, corresponding LaTeX rows, `tables/soap_oracle.csv` and `tables/summary.md` in draft order. Link each value to a source or predictions and resolved configuration. Keep pending external cells distinct from unavailable results and zeros.
