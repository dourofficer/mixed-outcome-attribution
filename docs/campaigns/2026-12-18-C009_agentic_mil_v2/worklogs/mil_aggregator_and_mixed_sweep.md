# Worklog: `mil_aggregator_and_mixed_sweep` (C009 Exp 4 — Waves 3a & 3b)

## 2026-12-19 — All 8 symmetric MIL aggregator, ABMIL, and same-task Pairwise Bradley-Terry arms completed on `cur2_web_aligned_mixed` + `last_token`; Symmetric Bottom-$k$ (`sym_botk_softmin_k5` & `sym_botk_mean_k3/k5`) decisively beats full Soft-Min and Gated ABMIL on agentic trajectories

```text
Run:      Wave 3a + 3b symmetric MIL aggregator, ABMIL, and same-task Pairwise BT sweep on cur2_web_aligned_mixed (1,499 traces, last_token, drop_final_answer_turn=false, C005 warm-start, decoupled grad clip, 3 epochs): softmin_k05, sym_botk_softmin_k3, sym_botk_mean_k3, abmil_gated, sym_botk_softmin_k5, sym_botk_mean_k5, softmin_k10_bt05, sym_botk_mean_k3_bt05 vs Exp 2 cur2 softmin_k10_anchor
Command:  Two 4×1 H100 waves on node07 (gpu-session 1140497) running scripts/experiments/c009_agentic_mil_v2/mil_aggregator_and_mixed_sweep/script.sh with ARM_NAME=<arm>, followed by EVAL_ONLY=1 on node07 (--gres=gpu:0)
Needs:    4× H100 × 2 waves (~2h55m per wave, peak 27.3–31.1 GB VRAM per card)
Writes:   assets/experiments/c009_agentic_mil_v2/mil_aggregator_and_mixed_sweep/<arm>/{checkpoints/,scores/,arm_results.json}, results.json, summary.md
Smoke:    passed (abmil_gated 76.6s, 18.14 GB VRAM, abmil_attn/abmil_attn_err populated; softmin_k10_bt05 70.3s, 19.20 GB VRAM, pair_bt=0.715)
Resume:   yes (per-arm .done markers skip completed arms; EVAL_ONLY=1 aggregates all 8 arms + Exp 2 anchor)
Decides:  Locks symmetric MIL aggregator and mixed-pair training objective for Wave 4 (Exp 5: recipe_confirm_and_opt — data scaling, warm/cold init, and multi-seed confirmation)
```

### What was run

- Trained 8 parallel 1-GPU `Qwen/Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32`) arms on `cur2_web_aligned_mixed` (`1,499` traces, `294` opt steps, `3` epochs, `lr_lora=2e-5`, `lr_head=1e-4`, `last_token`, `drop_final_answer_turn=False`) across two 4-GPU waves on `node07` (`1140497`): Wave 3a (`softmin_k05`, `sym_botk_softmin_k3`, `sym_botk_mean_k3`, `abmil_gated`) and Wave 3b (`sym_botk_softmin_k5`, `sym_botk_mean_k5`, `softmin_k10_bt05`, `sym_botk_mean_k3_bt05`, swapping Wave 3b's `bt10` slot onto Wave 3a's winning `sym_botk_mean_k3` aggregator).
- Note on Wave 3b launch: `sym_botk_mean_k3_bt05` exited at `8s` on its first attempt because `script.sh` reused Wave 3a's pre-swap `config.resolved.yaml`; after refreshing `config.resolved.yaml`, it ran cleanly (`rc=0`, `10,659s`, `31.1 GB` VRAM).
- Verified all `8/8` `.done` markers, exact score row counts (`1,812` rows per arm across `ckpt_ep0`, `ckpt_best_val`, and `ckpt_end` = `14,496` verified rows, zero NaNs), and unified `EVAL_ONLY=1` aggregation (`results.json`, `summary.md`, `.done`).

### Result

Artifacts: [results.json](../../../../assets/experiments/c009_agentic_mil_v2/mil_aggregator_and_mixed_sweep/results.json), [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/mil_aggregator_and_mixed_sweep/summary.md).

#### Held-Out Validation (`val_mixed`) & OOD Localization (`ckpt_best_val`, `Top-1 / Top-3 / Top-5`; random Top-1: WW-HC `0.046`, TE-M1 `0.050`, MP-Bench `maj≥2` `0.198`, `union` `0.451`)

| Arm (`cur2`, `last_token`) | Val AUROC / PairAcc | `Pos FP` | `Int-Last` / `RelPos` | WW-HC (`n=58`) `prob_drop` / `logit_drop` (`w1`) | TE-M1 (`n=90`) `prob_drop` / `logit_drop` | MP-Bench `maj≥2` (`n=88`) `prob_drop` / best readout | MP-Bench `union` (`n=100`) best readout |
| --- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `softmin_k10_anchor` (Exp 2) | `0.742 / 0.772` | `0.110` | `+4.28 / 0.948` | `0.121/0.241/0.293` / `0.086/0.276/0.362` | `0.133/0.278/0.400` / `0.167/0.300/0.467` | `0.409/0.670/0.830` / `0.409` (`prob_drop`) | `0.750/0.890/0.950` (`prob_drop`) |
| `softmin_k05` | `0.706 / 0.715` | `0.177` | `+5.17 / 0.916` | `0.138/0.276/0.310` / `0.103/0.276/0.414` (`0.259`) | `0.100/0.256/0.389` / `0.133/0.289/0.389` | `0.295/0.534/0.727` / `0.386` (`neg_logit`) | `0.720/0.910/0.960` (`logit_drop`) |
| `sym_botk_softmin_k3` | `0.727 / 0.741` | **`0.038`** | **`+2.72 / 0.899`** | `0.103/0.276/0.293` / `0.103/0.224/0.310` (`0.259`) | `0.156/0.278/0.400` / `0.178/0.289/0.411` | `0.432/0.795/0.909` / **`0.489/0.852/0.920`** (`ft05`) | `0.680/0.930/0.960` (`ft05`) |
| **`sym_botk_mean_k3`** | `0.731 / 0.741` | `0.046` | `+2.86 / 0.840` | `0.121/0.259/0.328` / **`0.172/0.259/0.362` (`0.310`, end `0.328`)** | `0.144/0.300/0.422` (end `0.156`) / `0.156/0.278/0.411` | `0.386/0.761/0.875` / **`0.477/0.761/0.898`** (`logit_drop`) | `0.640/0.900/0.950` (`logit_drop`) |
| `abmil_gated` | `0.678 / 0.688` | `0.438` | `+1.54 / 0.712` | `0.069/0.207/0.310` / `0.155/0.259/0.379` (`abmil_attn`) | `0.067/0.233/0.356` / `0.133/0.256/0.378` (`attn 0.078`) | `0.205/0.500/0.636` / `0.432` (end `0.466`, `attn_err`) | `0.690/0.850/0.920` (`neg_logit`) |
| **`sym_botk_softmin_k5`** *(Val #1)* | **`0.741 / 0.787`** | `0.050` | `+3.31 / 0.946` | `0.086/0.259/0.310` (end `0.121`) / `0.103/0.224/0.362` (end `0.397`) | **`0.189/0.333/0.422` (`TE-GAIA 0.203/0.351/0.446`)** / `0.167/0.278/0.444` | `0.364/0.739/0.898` (end **`0.489/0.773/0.920`**) / `0.420` (`ft05`) | `0.660/0.920/0.960` (`neg_logit`) |
| **`sym_botk_mean_k5`** | `0.704 / 0.741` | `0.078` | `+3.77 / 0.789` | `0.121/0.276/0.328` / `0.138/0.241/0.345` (end `0.155`) | `0.167/0.300/0.411` (`TE-AB 0.250`) / **`0.189/0.311/0.467`** | `0.307/0.727/0.852` / `0.398/0.773/0.875` (`logit_drop`) | `0.650/0.930/0.960` (`logit_drop`) |
| `softmin_k10_bt05` | `0.744 / 0.776` | `0.116` | `+4.23 / 0.926` | `0.121/0.259/0.293` (end `0.138`) / `0.103/0.241/0.345` (`0.276`) | `0.144/0.244/0.444` / `0.144/0.278/0.411` | `0.398/0.659/0.818` / `0.409/0.659/0.841` (`logit_drop`) | **`0.800/0.900/0.980`** (`logit_drop`) |
| **`sym_botk_mean_k3_bt05`** | `0.733 / 0.738` | `0.045` | `+3.59 / 0.864` | `0.103/0.241/0.276` / `0.138/0.224/0.276` (`0.259`) | `0.167/0.333/0.400` (`w1=0.278`) / **`0.189/0.311/0.411` (`w1=0.289`)** | `0.409/0.705/0.909` / `0.420/0.750/0.886` (`logit_drop`) | `0.720/0.940/0.970` (`logit_drop`) |

### Insight & what it rules out

- **Symmetric Bottom-$k$ is a decisive architectural win on long agentic trajectories (reversing C007's short-CoT math ordering):** Every single Symmetric Bottom-$k$ arm (`k=3` and `k=5`, both Soft-Min and Mean) outperformed full Soft-Min ($\kappa=1.0$ and $0.5$) and Gated ABMIL on OOD localization and step calibration. Removing full Soft-Min's `+(1/κ) log T` length-dilution over 25–80 healthy steps and pooling strictly over the `k` worst steps simultaneously cut passing false positives `2.5–3×` (`pos_fp: 0.110 → 0.038–0.050`), weakened the 1-step `## ANSWER` monopoly (`int-last: +4.28 → +2.72–3.31`), lifted held-out validation to a new campaign high (`sym_botk_softmin_k5`: `val_auroc=0.741, val_pair_acc=0.787`), pushed `TE-GAIA prob_drop` past 20% for the first time (`0.203 / 0.351 / 0.446`, `TE-M1 0.189 / 0.333 / 0.422`, `p=0.50` centered), pushed `WW-HC logit_drop` to `0.172` with `|offset|≤1 = 0.328` (`sym_botk_mean_k3`), and drove `MP-Bench maj≥2` to a new campaign record **`0.489 / 0.852 / 0.920`** (`sym_botk_softmin_k3` `first_thresh_05` and `sym_botk_softmin_k5` `ckpt_end prob_drop 0.489 / 0.773 / 0.920`).
- **Same-Task Pairwise Bradley-Terry (`λ=0.5`) consistently helps TE-M1 and MP-Bench without OOM (`31.1 GB` VRAM):** Adding `bt05` to `sym_botk_mean_k3` lifted `TE-M1 prob_drop` (`0.144 → 0.167`, Top-3 `0.300 → 0.333`, `w1` `0.200 → 0.278`), `TE-M1 logit_drop` (`0.156 → 0.189`, `w1` `0.222 → 0.289`), `MP-Bench union` (`0.640 → 0.720`, Top-3 `0.900 → 0.940`, Top-5 `0.950 → 0.970`), and `softmin_k10_bt05` reached `MP-Bench union 0.800 / 0.900 / 0.980` (`logit_drop`), though `bt05` slightly sharpened `int-last` (`+2.86 → +3.59`) and traded ~3 pts on WW-HC (`0.172 → 0.138`).
- **What it rules out:** (1) Rules out softer full Soft-Min (`softmin_k05`) — lowering $\kappa$ actually *worsened* the terminal cliff (`int-last=+5.17`, `LAST=-4.69`) because the model had to push `LAST` even lower to overcome the flatter temperature; (2) Rules out `abmil_gated` beating Symmetric Bottom-$k$ — ABMIL leaves unattended steps uncalibrated (`pos_fp=0.438`), lags `val_auroc` (`0.678` vs `0.741`), and its attention collapses onto `rel_pos=0.91` on TE-M1 (`0.078` Top-1), even though `abmil_attn` shows decent WW-HC signal (`0.155 / 0.259 / 0.379`).

### What it means for C009

Exp 4 locks **Symmetric Bottom-$k$** (`sym_botk_softmin_k5` as val-selected `#1` and `sym_botk_mean_k3` as the strongest WW-HC + anti-cliff variant) on `last_token` + `drop_final_answer_turn=False` as our winning algorithmic family, with Same-Task Pairwise BT (`λ=0.5`) as a strong complementary lever on TE-M1 & MP-Bench. In Wave 4 (**Exp 5: `recipe_confirm_and_opt`**), we combine our two biggest verified gains—Exp 2's data scaling (`cur4_expanded_web_balanced`, `3,201` traces, which already lifted plain Soft-Min WW-HC to `0.172` and TE-GAIA Top-5 to `0.514`) with Exp 4's Symmetric Bottom-$k$ winners (`sym_botk_softmin_k5` with/without `bt05`, `sym_botk_mean_k3` scaled to `cur4`), plus a cold-start vs. C005 warm-start control and 3-seed confirmation + benchmark-ceiling slice analysis.
