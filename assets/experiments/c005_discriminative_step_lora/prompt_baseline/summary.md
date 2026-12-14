# C005 Arm 0: Frozen Qwen3.5-9B Direct Prompting Baseline

PRM800K val outcome AUROC (neutral log-odds): **0.848** (val-cal threshold `-4.347`)

| Readout | PRM800K Step@1 (early) | PRM800K AUROC-1st | PB Loc Step@1 | PB Macro F1 (native / cal) | ActPRM Step@1 (early) |
| ------- | ---------------------- | ----------------- | ------------- | -------------------------- | --------------------- |
| `direct_error_known` | 0.431 (0.438) | 0.818 | 0.618 | — | 0.523 (0.523) |
| `direct_neutral` | 0.419 (0.424) | 0.798 | 0.567 | 0.594 / 0.191 | 0.492 (0.492) |
| `step_tok_lens` | 0.202 (0.201) | 0.672 | 0.298 | — | 0.303 (0.292) |
