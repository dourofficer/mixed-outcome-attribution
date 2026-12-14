# C005 A0: Official OAT Success-Only Baseline (`10000` Clean Passing Traces, `3` seed(s))

PCA-64 explained variance: `68.01%` | Backbone: frozen `Qwen/Qwen3.5-9B` last-layer mean-pooled

| Eval Split | `n_failed` | Step@1 (`all`) | Step@1 (`early`) | Step@1±1 | MRR | AUROC-1st | Offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actprm_clean_test` | 846 | **0.099** ± 0.001 | 0.105 ± 0.001 | 0.359 | 0.319 | **0.490** ± 0.005 | -0.12 |
| `actprm_test` | 1722 | **0.106** ± 0.001 | 0.105 ± 0.001 | 0.357 | 0.320 | **0.486** ± 0.002 | -0.15 |
| `prm800k_test` | 2013 | **0.034** ± 0.002 | 0.025 ± 0.001 | 0.136 | 0.218 | **0.455** ± 0.002 | +5.14 |
| `processbench_test` | 2221 | **0.178** ± 0.003 | 0.176 ± 0.004 | 0.458 | 0.408 | **0.550** ± 0.000 | +1.22 |
| `prm800k_test_coral` | 2013 | **0.067** ± 0.002 | 0.059 ± 0.003 | 0.228 | 0.238 | **0.442** ± 0.003 | +3.25 |
| `processbench_test_coral` | 2221 | **0.130** ± 0.001 | 0.128 ± 0.001 | 0.408 | 0.356 | **0.477** ± 0.001 | +1.19 |
