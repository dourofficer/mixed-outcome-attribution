# SDBL Implementation Notes

Reference: Kai Sun, Wenqiang Li, Bo Dong, Yuxin Lin, Jingyao Zhang, and Bin Shi, *"Scope Delineation Before Localization: A Two-Stage Framework for Enhancing Failure Attribution in Multi-Agent Systems"*, Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-26), Vol. 40, No. 39, pp. 33108–33116, DOI `10.1609/aaai.v40i39.40594`, repository `https://github.com/Wen-qiangLi/SDBL`.

## Core Two-Stage Algorithm

Single-pass attribution baselines (`all_at_once`, `step_by_step`, `binary_search`) either overload the LLM context on long multi-agent execution logs or commit prematurely to early false positives. SDBL mimics human debugging by decoupling failure attribution into two sequential stages:

1. **Stage 1 — Scope Delineation:** Narrow the full execution trace of length $T$ down to a compact candidate failure scope set $S \subseteq \{0, \dots, T-1\}$ bounded by hyperparameter $|S| \le N$ (default `scope_size = 5`).
2. **Stage 2 — Within-Scope Localization:** Present the task context, a compact trajectory overview, and the full detailed content (plus $\pm 1$ immediate neighboring turns and Stage-1 rationales) of every step in $S$, and constrain the LLM to select the single decisive root-cause step $t^* \in S$ and responsible agent $a^*$.

## Stage-1 Strategies Implemented

Both Stage-1 strategies introduced in Sun et al. (AAAI 2026) are implemented in `baselines/sdbl/prompts.py` and `baselines/sdbl/methods.py`:

- **EASD — Expertise-Assisted Scope Delineation (`strategy="easd"`, default for `sdbl`):** Injects predefined multi-agent debugging expertise paradigms directly into the Stage-1 scope delineation prompt: (1) **Overstep** (unauthorized agent actions violating designated role authority or responsibility boundaries), (2) **Loop** (command or execution loops where agents repeat equivalent queries/actions without forward progress), and (3) **Execution / Reasoning / Verification Deviation** (factual fabrication, misread observations, broken code/tool arguments, or premature unverified termination). On long traces exceeding `chunk_steps` (default 40 steps), EASD runs over sliding chunks (`chunk_overlap = 4`), merges candidates by maximum suspicion score, and keeps the top $N$ steps as $S$. This requires only 2–3 LLM calls per trace while leveraging the paper's stronger expertise-assisted delineation.
- **SSD — Stepwise Scope Delineation (`strategy="ssd"`, exposed via `--sdbl-strategy ssd` or method `sdbl_ssd`):** Performs iterative step-by-step analysis using the LLM's intrinsic reasoning (without predefined paradigm rules), populating $S$ with suspected failure steps until $|S| = N$ (or the full trace is scanned). Unlike Who&When `step_by_step`, which halts immediately on the very first "Yes" and is brittle to early false positives, SSD collects up to $N$ suspect steps and defers the final root-cause comparison to Stage 2.

## Adaptation & Glue Choices

Because the public AAAI-26 paper specifies the two-stage architecture, scope bound $N$, and EASD/SSD strategies while leaving prompt serialization and cross-benchmark glue to the implementation, every local adaptation is recorded here:

- **Unified 0-based indexing & original-step remapping:** All prompts present 0-based local step indices `0..M-1` matching `record["history"]`; `baselines/shared/runner.py` remaps both `predicted_step` and `ranked_steps` back to exact `orig_step_idx` via `orig_step_map` before scoring.
- **Ground-truth toggle (`--with-gt` / `--no-gt`):** Defaults to `--no-gt` when invoked standalone, and respects the runner's `--with-gt` / `--no-gt` flag by inserting or omitting the standard `The Answer for the problem is: <gt>` line in both Stage 1 and Stage 2 prompts so paired comparisons differ by that line alone.
- **Ranked top-K extraction (`Step@3`, `Step@5`):** `ranked_steps` places Stage 2's chosen `predicted_step` first, followed by the remaining Stage-1 scope steps $S$ ordered by descending Stage-1 suspicion score.
- **Parse-failure & empty-scope guards:** Reasoning `<think>...</think>` blocks are stripped before parsing. If Stage 1 produces zero parseable candidates, SDBL falls back deterministically to the last $\min(N, T)$ steps so Stage 2 always has a valid scope. If Stage 2 fails to parse a valid step index, SDBL falls back to the highest-suspicion step in $S$ and records `stage2_fallback: true` in the JSONL audit trail.
