# gate2_actprm_scaleup

Gate-2 scaling and outcome-noise robustness experiments on `Qwen/Qwen3.5-9B` bf16 LoRA + `StepValueHead`:
- `actprm_pooled_survival` & `actprm_divergence_aligned`: trained strictly on ActPRM binary outcomes (`24,000` train traces, `1,647` mixed pairs, ~30% automatic-grader outcome noise).
- `combined_pooled_survival` & `combined_divergence_aligned`: trained strictly on combined PRM800K + ActPRM binary outcomes (`32,301` train traces, `4,498` mixed pairs).

Evaluated on all locked test splits (`prm800k_test`, `processbench_test` OOD, `actprm_test`).
