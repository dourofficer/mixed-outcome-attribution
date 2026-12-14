# Worklog: `train_pseudolabels`

## 2026-12-05, run 1

```
Run:      Gate 2a direct-mode Qwen3-8B pseudo-labeling (single_direct K=1 control + sibling1_direct K>1) on all train_mc mixed-task failures (2,228 VersaPRM + 2,726 PRM800K)
Command:  srun -p PA100q --gres=gpu:4 -c 16 --mem=128G -J c003_train_pl bash scripts/experiments/c003_sibling_divergence_distillation/train_pseudolabels/script.sh
Needs:    4 A100 cards, ~30 min
Writes:   assets/experiments/c003_sibling_divergence_distillation/train_pseudolabels/ (<dataset>/{single,sibling}_direct.jsonl, manifest.json)
Smoke:    passed, 8 traces per dataset, 43 s, 2 A100s
Resume:   yes, per-shard jsonl skips finished trace ids
Decides:  artifact generation for Gate 2b (distill_student); uses zero step labels and zero gold-answer text
```

**Ended** 2026-12-05 23:49 after 27 min 37 s across 4 A100 GPUs (`PA100q`). All four merged files verified exact row counts (`manifest.json`):
- `versaprm/single_direct.jsonl`: 2,228 rows
- `versaprm/sibling_direct.jsonl`: 2,228 rows
- `prm800k/single_direct.jsonl`: 2,726 rows
- `prm800k/sibling_direct.jsonl`: 2,726 rows

**What it rules out.** Nothing (artifact-generation stage only).

**For the campaign's question.** Complete training pseudo-label corpus ready for Gate 2b (`distill_student`).
