# DeltaBench Paper Baseline Reproduction (`arXiv:2502.19361`)

Reproduces Table 2 and Table 3 of *Can Large Language Models Detect Errors in Long Chain-of-Thought Reasoning?* (`arXiv:2502.19361v3`, official repo `LivingFutureLab/DeltaBench`) across all three open-weight subsets on `<= 2x H100`:

- **Subset A (5 small PRMs, section-level):** `Qwen2.5-Math-PRM-7B`, `Skywork-o1-Open-PRM-Qwen-2.5-{1.5B,7B}`, `RLHFlow/Llama3.1-8B-PRM-{Deepseek,Mistral}-Data`.
- **Subset B (Large PRM, 2x H100):** `Qwen2.5-Math-PRM-72B`.
- **Subset C (6 open-weight LLM Critics, official `utils/prompt.py` + `evaluation.py`):** `Qwen2.5-{7B,14B,32B}-Instruct`, `Llama-3.1-8B-Instruct`, `DeepSeek-R1-Distill-Qwen-{14B,32B}`.

Reports both the **exact official protocol** (`E = error ∪ unuseful`, `x <= max(E)` truncation, dataset-global `t = mu - sigma`, `HitRate@1/3/5`) and **untruncated** localization & backtracking metrics.
