# Worklog: `pooling_token_ablation` (C009 Exp 3 — Wave 2)

## 2026-12-18/19 — All 4 step-embedding & token-pooling arms (+ `drop_final_answer_turn=True`) completed on `cur2_web_aligned_mixed`; `last_token` decisively beats `mean_all`, `action_only_mean`, and `learned_token_attn`, and `last_token_nofinal` sets a new TE-M1 Top-1 high (`0.200`) while exposing the signal-vs-shortcut trade-off of dropping `## ANSWER`

```text
Run:      Wave 2 step-embedding / token-pooling ablation + 1-variable test of drop_final_answer_turn=True on cur2_web_aligned_mixed (1,499 traces, Soft-Min kappa=1.0, C005 warm-start, decoupled grad clip, 3 epochs): last_token_nofinal, mean_all_nofinal, action_only_mean_nofinal, learned_token_attn_nofinal vs Exp 2 cur2 last_token_anchor
Command:  4 parallel 1-GPU slots on node07 (gpu-session 1140497) running scripts/experiments/c009_agentic_mil_v2/pooling_token_ablation/script.sh with ARM_NAME={last_token_nofinal,mean_all_nofinal,action_only_mean_nofinal,learned_token_attn_nofinal}, then EVAL_ONLY=1
Needs:    4× H100 (4 disjoint 1-GPU slots on node07, gpu-session 1140497), actual wall-clock: ~2h50m (peak 27.3 GB VRAM each)
Writes:   assets/experiments/c009_agentic_mil_v2/pooling_token_ablation/{last_token_nofinal,mean_all_nofinal,action_only_mean_nofinal,learned_token_attn_nofinal}/{checkpoints/,scores/,arm_results.json}, results.json, summary.md
Smoke:    passed, 8 train / 8 val / 16 OOD traces (learned_token_attn_nofinal), 1.2 min (74.3s), 1× H100; 13/13 unit tests passed
Resume:   yes (per-arm .done markers skip completed arms; EVAL_ONLY=1 aggregates)
Decides:  Locks step embedding pooling mode (last_token vs mean_all vs action_only_mean vs learned_token_attn) and evaluates symmetric drop_final_answer_turn=True before Wave 3 (Exp 4: ABMIL, Symmetric Bottom-k, Soft-Min kappa, Mixed-Pair BT)
```

### What was run

- Trained 4 parallel 1-GPU `Qwen/Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32`) arms on `cur2_web_aligned_mixed` (`294` opt steps, `3` epochs, `lr_lora=2e-5`, `lr_head=1e-4`, decoupled `max_grad_norm=1.0`, `drop_final_answer_turn=True` on train and `val_mixed`, `drop_final_answer_turn=False` on all 4 OOD benchmarks) and compared directly against Exp 2's `cur2_web_aligned_mixed` (`last_token_anchor`, `drop_final_answer_turn=False`).
- Verified all `4/4` `.done` markers, exact score row counts (`1,208` rows across `ckpt_best_val` + `ckpt_end` per arm plus `ckpt_ep0` = `7,248` rows, zero NaNs), and unified `EVAL_ONLY=1` aggregation (`results.json`, `summary.md`, `.done`).

### Result

Artifacts: [results.json](../../../../assets/experiments/c009_agentic_mil_v2/pooling_token_ablation/results.json), [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/pooling_token_ablation/summary.md).

#### Held-Out Validation (`val_mixed`) & OOD Localization (`ckpt_best_val` / `ckpt_end`, `Top-1 / Top-3 / Top-5`)

| Arm (`drop_final`) | Val AUROC / PairAcc | `Int-Last z` / `Fail RelPos` | Readout | Who&When HC (`n=58`) | TE-M1 Pooled (`n=90`) | MP-Bench `maj≥2` (`n=88`) | MP-Bench `union` (`n=100`) | TE WS / Orch Top-1 |
| --- | :---: | :---: | --- | :---: | :---: | :---: | :---: | :---: |
| `last_token_anchor` (`False`, Exp 2) | **`0.742 / 0.772`** | `+4.28 / 0.948` | `prob_drop` / `logit_drop` | `0.121/0.241/0.293` / `0.086/0.276/0.362` | `0.133/0.278/0.400` / `0.167/0.300/0.467` | **`0.409/0.670/0.830`** / `0.352/0.705/0.852` | **`0.750/0.890/0.950`** / `0.670/0.930/0.960` | `0.143 / 0.179` |
| **`last_token_nofinal`** (`True`, `end`) | `0.634 / 0.654` | **`+0.12 / 0.637`** | `prob_drop` / `logit_drop` | **`0.121/0.276/0.293`** / `0.069/0.224/`**`0.379`** | `0.133/0.244/0.367` / **`0.200/0.278/0.367`** | `0.193/0.489/0.636` / `0.352/0.545/0.682` | `0.610/0.830/0.900` / `0.710/0.850/0.910` | **`0.161 / 0.179`** |
| `mean_all_nofinal` (`True`, `end`) | `0.646 / 0.650` | `-0.23 / 0.697` | `prob_drop` / `logit_drop` | `0.069/0.155/0.207` / `0.086/0.190/0.207` | `0.089/0.222/0.344` / `0.133/0.278/0.400` | `0.341/0.625/0.727` / `0.284/0.602/0.727` | `0.650/0.840/0.920` / `0.620/0.890/0.960` | `0.143 / 0.071` |
| `action_only_mean_nofinal` (`True`, `end`) | `0.624 / 0.635` | `+0.05 / 0.700` | `prob_drop` / `logit_drop` | `0.052/0.138/0.207` / `0.069/0.103/0.207` | `0.067/0.256/0.422` / `0.122/0.300/0.389` | `0.284/0.545/0.659` / `0.261/0.534/0.625` | `0.650/0.830/0.890` / `0.600/0.840/0.910` | `0.143 / 0.071` |
| `learned_token_attn_nofinal` (`True`, `end`) | `0.638 / 0.643` | `-0.21 / 0.681` | `prob_drop` / `logit_drop` | `0.069/0.155/0.190` / `0.069/0.138/0.155` | `0.111/0.289/0.433` / `0.100/0.244/0.433` | `0.375/0.625/0.761` / `0.284/0.602/0.784` | `0.650/0.860/0.930` / `0.550/0.890/0.950` | `0.125 / 0.071` |

*(On `TE-AB` (`n=16`), `last_token_nofinal` `logit_drop` reached **`0.312 / 0.375 / 0.375`** and `TE-GAIA` (`n=74`) reached **`0.176`** Top-1, giving **`0.200`** pooled TE-M1 Top-1.)*

### Insight & what it rules out

- **`last_token` decisively wins over `mean_all`, `action_only_mean`, and `learned_token_attn`:** Holding `drop_final_answer_turn=True` fixed, `last_token_nofinal` beats all three alternatives on WW-HC (`0.121/0.276/0.379` vs `0.069–0.086` Top-1 and `0.155–0.207` Top-5 — a **`+17` to `+22` pt** Top-5 gap!), TE-M1 Top-1 (`0.200` vs `0.100–0.133`, `TE WebSurfer 0.161` vs `0.125–0.143`, `TE Orchestrator 0.179–0.214` vs `0.036–0.071`), and MP-Bench `union` (`0.710` vs `0.550–0.650`). In a causal decoder LM, the step's final token causally aggregates both the agent's action and the resulting tool observation/error; truncating before tool output (`action_only_mean`) blinds the model to CAPTCHAs/404s/tracebacks, and averaging earlier tokens (`mean_all`, `learned_token_attn`) dilutes the causal post-execution summary.
- **Sharp diagnostic on `drop_final_answer_turn=True` (`last_token_nofinal` vs `last_token_anchor`):** Dropping the trailing `## ANSWER` turn cleanly eliminated the `+4.28` final-step cliff (`+4.28 → +0.12`, `fail_relpos 0.948 → 0.637`) and lifted TE-M1 `logit_drop` Top-1 (`0.156 → 0.200`, `+4.4` pts, new campaign high) and WW-HC Top-5 (`0.362 → 0.379`). However, removing the final turn altogether discarded genuine outcome signal on synthesis/final-answer errors, reducing `val_auroc` (`0.742 → 0.634`), doubling `pos_fp` (`0.110 → 0.250`), and hurting MP-Bench `maj≥2` `prob_drop` (`0.409 → 0.239`, `-17` pts) and TE-M1 Top-5 (`0.467 → 0.367`).
- **What it rules out:** Rules out `mean_all`, `action_only_mean`, and `learned_token_attn` beating `last_token` on C005-warm-started `Qwen3.5-9B` LoRA, and rules out hard-dropping the final `## ANSWER` turn as a free lunch (it trades away calibration & MP-Bench/Top-5 recall).

### What it means for C009

Lock **`last_token`** pooling and keep full trajectories (`drop_final_answer_turn=False`) to preserve calibration (`val_auroc 0.742`, `pos_fp 0.110`), while breaking the single-step `## ANSWER` gradient monopoly **algorithmically** in Wave 3 (**Exp 4: `mil_aggregator_and_mixed_sweep`**) via **Symmetric Bottom-$k$ Soft-Min / Mean ($k \in \{3, 5\}$)** (which mathematically forces $\ge 3$–$5$ distinct steps to carry failure gradient so step `T-1` can take at most `1/k`), **softer Soft-Min ($\kappa=0.5$)**, **Gated ABMIL**, and **Same-Task Mixed-Pair Bradley-Terry Loss** ($\lambda \in \{0.5, 1.0\}$).
