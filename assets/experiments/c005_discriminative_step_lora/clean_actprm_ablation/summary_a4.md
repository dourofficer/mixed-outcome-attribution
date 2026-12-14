# C005 Clean ActPRM 5k Controlled Ablation — Failed-Trace Localization

| Arm | Ckpt (step) | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | PRM800K Step@1 (early) / AUROC-1st | PB Loc Step@1 / AUROC-1st | ActPRM Offset | Logits `f/m/l` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `a4_surv_match` | `end` (312) | **0.467** (0.451) / 0.800 | 0.491 / 0.816 | **0.524** (0.522) / 0.858 | **0.640** / 0.883 | +0.94 | `+5.59/+3.71/+2.45` |
| `a4_surv_match` | `best_auroc` (208) | **0.424** (0.398) / 0.763 | 0.441 / 0.783 | **0.476** (0.469) / 0.839 | **0.553** / 0.845 | +1.49 | `+5.72/+4.09/+1.87` |
