# C005 Frozen Qwen3.5-9B Reasoning-Mode Prompting Baseline (`enable_thinking=True`)

Budget: `max_think_tokens=1536`, cap/split: `800` (0 = full).

| Split | n | Mean Think Toks | Closed % | Step@1 (early) | AUROC-1st | Offset | PB Native Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prm800k_test` | 800 | 1528 | 1.6% | **0.645** (0.646) | 0.875 | -0.52 | — |
| `processbench_test` | 800 | 1479 | 7.5% | **0.675** | 0.885 | -0.60 | **0.628** |
| `actprm_test` | 800 | 1536 | 0.0% | **0.566** (0.575) | 0.833 | -0.81 | — |
