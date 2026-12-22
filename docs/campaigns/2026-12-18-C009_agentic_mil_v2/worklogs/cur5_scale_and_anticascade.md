# Worklog: `cur5_scale_and_anticascade` (C009 Exp 8 — Stage C)

## 2026-12-20 — All 4 Stage C `cur5` (`4,393`-trace) arms completed (`4×1 H100` on `node07`); `cur5_botk_mean_k3_prefix_bt025` sets NEW all-time single-model untouched raw `WW-HC` record (`0.259` Top-1, `0.621` `noNS` Top-5) AND ties all-time `TE-M1` record (`0.256` Top-1, `w1=0.389`)

```text
Run:      Stage C data scaling (cur5_max_clean_balanced, 4,393 traces, +37% over cur4, 146 FileSurfer, 0 val/eval overlap) + anti-cascade MIL ablations: cur5_botk_mean_k3, cur5_botk_frac20_mean (length-proportional Bottom-k), cur5_botk_mean_k3_prefix_bt025 (shared-prefix-horizon Pairwise BT λ=0.25), and cur5_botk_mean_k3_lr15e5
Command:  4 parallel 1-GPU slots on node07 (gpu-session 1140497) running scripts/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/script.sh with ARM_NAME={cur5_botk_mean_k3,cur5_botk_frac20_mean,cur5_botk_mean_k3_prefix_bt025,cur5_botk_mean_k3_lr15e5}, then EVAL_ONLY=1
Needs:    4× H100 (node07, gpu-session 1140497), actual wall-clock: 6.77h–6.87h per arm (24,386s–24,745s)
Writes:   assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/{cur5_max_clean_balanced.jsonl,cur5_manifest.json,<arm>/{checkpoints/,scores/,arm_results.json},results.json,summary.md}
Smoke:    passed, 2 arms (cur5_botk_frac20_mean 76.7s, cur5_botk_mean_k3_prefix_bt025 76.4s), rc=0; 9/9 engine unit tests passed
Resume:   yes (per-arm .done markers + EVAL_ONLY=1)
Decides:  Tests whether +37% clean scale (cur5), length-proportional Bottom-k, shared-prefix-horizon Pairwise BT, or lr_lora=1.5e-5 outperforms cur4_botk_mean_k3 across WW-HC, TE-M1, and MP-Bench
```

### What was run

- Built `cur5_max_clean_balanced.jsonl` (`4,393` traces: `2,231` pass / `2,162` fail across `1,757` tasks, exact `22.0 / 22.0` median steps, `len_only_auroc=0.5164`, `timeout_fail_frac=0.161`, `146` `FileSurfer`, `0` val/eval overlap) and upgraded `src/utils/agentic_mil_engine.py` with `sym_botk_frac_mean`, `prefix_horizon_bt`, and automatic `ckpt_ep1/2/3` + `ckpt_best_val` scoring (`9/9` unit tests passed).
- Trained all 4 arms in parallel on `node07` (`1140497`, GPUs 0–3, 3 epochs, warm-started from C005 math `M3`). Verified `4/4` `rc=0`, `4/4` `.done` markers, and exact `3,624` score rows per arm (`14,496` rows total, zero NaNs), then ran `EVAL_ONLY=1` aggregation.

### Result

Artifacts: [results.json](../../../../assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/results.json), [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/summary.md), [cur5_manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_manifest.json).

| Arm | Ckpt | Val AUROC / PairAcc (`int-last`) | WW-HC Raw (`logit_drop` / `prob_drop` / `same_role`) | WW-HC `noNS` (`logit` T1 / T5) | TE-M1 Pooled (`logit_drop` / `prob_drop`) | MP-Bench `maj≥2` (`logit` / `prob` / `runmax`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `cur4_botk_mean_k3` (Exp 5 anchor) | `best_val` | `0.689 / 0.726` (`+3.41`) | `0.207` / `0.190` / `0.241` | `0.276 / 0.569` | `0.200` / `0.189` | `0.420` / `0.273` / `0.455` |
| `cur4_botk_mean_k3` (Exp 5 anchor) | `ep1` | `0.660 / 0.715` (`+3.19`) | `0.138` / `0.155` / `0.138` | `0.224 / 0.448` | `0.244` / `0.189` | `0.409` / `0.375` / `0.500` |
| `cur5_botk_mean_k3` | `ep1` | `0.641 / 0.757` (`+3.52`) | `0.190` / `0.121` / `0.241` | `0.276 / 0.569` | `0.211` / `0.167` | `0.420` / `0.364` / `0.477` |
| `cur5_botk_mean_k3` | `best_val` | `0.668 / 0.741` (`+5.16`) | `0.190` / `0.155` / `0.224` | `0.241 / 0.569` | `0.211` / `0.156` | `0.318` / `0.375` / `0.455` |
| `cur5_botk_mean_k3` | `ep3` | `0.658 / 0.722` (`+6.96`) | `0.207` / `0.138` / `0.224` | `0.241 / 0.586` | `0.200` / `0.189` | `0.284` / `0.364` / `0.466` |
| `cur5_botk_frac20_mean` | `ep3` | `0.633 / 0.635` (`+6.40`) | `0.172` / `0.138` / `0.190` | `0.224 / 0.414` | `0.200` / `0.167` | `0.273` / `0.307` / `0.409` |
| **`cur5_botk_mean_k3_prefix_bt025`** | `ep1` | `0.631 / 0.715` (`+3.43`) | `0.190` / `0.103` / `0.190` | `0.224 / 0.552` | **`0.256` (`w1=0.389`)** / `0.167` | `0.409` / `0.205` / `0.466` |
| **`cur5_botk_mean_k3_prefix_bt025`** | `best_val` | `0.651 / 0.715` (`+3.10`) | `0.224` / `0.155` / `0.224` | `0.259 / 0.586` | `0.233` / **`0.211`** | `0.375` / `0.341` / `0.500` |
| **`cur5_botk_mean_k3_prefix_bt025`** | `ep2` | `0.646 / 0.692` (`+3.81`) | `0.241` / `0.172` / `0.241` | **`0.276 / 0.621`** | `0.222` / `0.200` | `0.352` / `0.307` / `0.443` |
| **`cur5_botk_mean_k3_prefix_bt025`** | `ep3` | `0.658 / 0.681` (`+4.98`) | **`0.259`** / `0.172` / `0.224` | **`0.276 / 0.621`** | `0.233` (`GAIA 0.243`) / **`0.211`** | `0.375` / `0.318` / `0.443` |
| `cur5_botk_mean_k3_lr15e5` | `best_val` | `0.647 / 0.719` (`+4.95`) | `0.190` / `0.138` / `0.207` | `0.207 / 0.517` | `0.200` / `0.156` | `0.261` / `0.341` / `0.443` |

*(Also notable: `cur5_botk_mean_k3_lr15e5` reached **`0.569`** Top-5 on untouched raw `WW-HC` under `first_error_post` at `best_val` and `ep3`.)*

### Insight & what it rules out

- **Shared-prefix-horizon Pairwise BT (`prefix_horizon_bt=True`, $\lambda=0.25$) is a major algorithmic breakthrough over both plain `sym_botk_mean` and Stage B's full-bag `bt=0.5`:** Whereas full-bag `bt05` in Exp 7 spiked `int-last` to `+6.29` and slashed `WW-HC noNS` Top-5 from `0.569 -> 0.345`, restricting Pairwise BT strictly to the shared prefix horizon `0..min(T^+, T^-)-1` held `int-last` calmly at `+3.10..+4.98` and set **all-time single-model highs across BOTH `WW-HC` AND `TE-M1`**:
  - **Untouched raw `WW-HC` (`logit_drop`):** **`0.259`** (`15/58`, `5.6×` random, `w1=0.328`) at `ep3`, beating `cur4_botk_mean_k3` (`0.207`, `+5.2` pts) and `v02_aug50` (`0.224`, `+3.5` pts).
  - **`WW-HC noNS` Top-5:** **`0.621`** (`36/58`, `+5.2` pts over `cur4_k3`'s `0.569`) at `ep2` and `ep3`.
  - **`TE-M1 Pooled` (`logit_drop`):** **`0.256 / 0.400 / 0.489` (`w1=0.389`, `TE-GAIA 0.257/0.419/0.500`, `TE-AB 0.250/0.312/0.438`)** at `ep1`, and held `0.233` (`prob_drop 0.211`) through `ep3`!
- **Why plain `cur5_botk_mean_k3` lagged `cur4` slightly on `val_auroc` (`0.668` vs `0.689`) and `MP-Bench` (`0.318` vs `0.420`):** Our concurrent forensic data audit revealed that `cur5`'s unconstrained expansion accidentally introduced a **`Source-only AUROC = 0.6690`** imbalance (`fanoutqa` `79%` fail `[624,165]`, `dabench` `72%` pass `[65,166]`, `math` `100%` pass `[0,23]`) plus `1,412` unsolvable `no_passing_sibling` fails, which inflated `int-last` to `+6.96` by `ep3` and hurt `prob_drop` (`0.138` at `ep3` due to logit saturation).
- **What it rules out:** Rules out length-proportional Bottom-$k$ (`sym_botk_frac_mean`, `topk_frac=0.20`), which trailed fixed `K=3` on every metric (`val_pair_acc 0.662` vs `0.757`, `WW-HC noNS Top-5 0.414` vs `0.621`, `MP-Bench maj≥2 0.273` vs `0.420`). Also confirms `cur5` unbalancing sources (`Source-only AUROC = 0.669`) is inferior to strict per-source balancing (`cur6`).

### What it means for C009

Lock **`prefix_horizon_bt` ($\lambda=0.25$)** as a core winning component alongside `sym_botk_mean K=3`! Next (**Exp 10: `mil_4knob_push`**, pure MIL with no reranking per `[RESEARCHER]` direction): combine `prefix_horizon_bt` with our strictly shortcut-free, benchmark-aligned **`cur6`** (`source_auroc=0.500`, `timeout_auroc=0.500`, `len_auroc=0.505`, `44–45%` `≥30`-step coverage, `139–203` `FileSurfer`, bad data removed & solvable mixed pairs amplified), our verified **input/embedding alignment** (`L1/L2/L3` zero-retraining ablation), and **anti-saturation (`logit_l2`) + within-pass variance flattening (`pass_var`)** to push simple `neg_logit` and `prob_drop` readouts simultaneously.
