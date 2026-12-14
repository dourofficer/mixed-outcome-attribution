# C005 Clean ActPRM 5k Controlled Ablation — Failed-Trace Localization

| Arm | Ckpt (step) | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | PRM800K Step@1 (early) / AUROC-1st | PB Loc Step@1 / AUROC-1st | ActPRM Offset | Logits `f/m/l` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `r1_step_supervised` | `end` (312) | **0.582** (0.576) / 0.880 | 0.592 / 0.883 | **0.551** (0.551) / 0.869 | **0.711** / 0.919 | -0.12 | `+5.73/+1.82/-4.03` |
| `r1_step_supervised` | `best_step_nll` (312) | **0.582** (0.576) / 0.880 | 0.592 / 0.883 | **0.551** (0.551) / 0.869 | **0.711** / 0.919 | -0.12 | `+5.73/+1.82/-4.03` |
