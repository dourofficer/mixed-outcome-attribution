# C005 R2: Frozen Qwen3.5-9B Reasoning-Mode Prompting (`enable_thinking=True`, cap `4096` tokens)

| Eval Split | `n_failed` | Mean / Med Think Toks | Closed % | Step@1 (`all`) | Step@1 (`early`) | Step@1±1 | MRR | AUROC-1st | Offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actprm_clean_test` | 846 | 4083 / 4096 | 1.2% | **0.584** | 0.589 | 0.723 | 0.716 | **0.836** | -0.72 |
| `actprm_test` | 1722 | 4085 / 4096 | 1.0% | **0.593** | 0.600 | 0.728 | 0.724 | **0.842** | -0.85 |
| `prm800k_test` | 2013 | 3985 / 4096 | 7.7% | **0.608** | 0.615 | 0.720 | 0.727 | **0.871** | -0.80 |
| `processbench_test` | 2221 | 4022 / 4096 | 3.8% | **0.607** | 0.620 | 0.772 | 0.766 | **0.870** | -0.84 |
