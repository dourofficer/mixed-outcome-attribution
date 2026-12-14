# prm800k_step_lora (C005 Gate-1 Arms 1–3)

End-to-end direct discriminative step-validity LoRA on `Qwen/Qwen3.5-9B` bf16 (`setup/model/qwen35_9b_lora_v1.yaml`), trained strictly from binary pass/fail outcomes on clean PRM800K (`8,301` train traces, `760` mixed tasks = `2,851` within-task pairs) without invoking the 248k-vocab `lm_head`.

- `train.py`: trains one arm (`pooled_survival`, `within_task_hybrid`, or `divergence_aligned`) with 4-GPU packed-CPU `gloo` sync, exact 2-phase single-trace gradient accumulation for pairs, and label-free `prm800k_val` outcome-NLL checkpoint selection.
- `score.py`: 4-GPU sharded, resume-safe forward scoring across `prm800k_val`, `prm800k_test`, `processbench_test`, and `actprm_test`.
- `evaluate.py`: computes `first_error_step_v1` metrics (locked primary `first_error_post`, diagnostic `neg_logit`, and `step_tok_lens`), `prm800k_val` outcome AUROC, official ProcessBench Macro F1 (threshold calibrated strictly on `prm800k_val` outcomes), and OOD logit diagnostics.
