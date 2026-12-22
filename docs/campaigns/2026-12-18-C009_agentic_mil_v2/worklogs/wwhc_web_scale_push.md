# Worklog: `wwhc_web_scale_push` (C009 Exp 11 — Stage E)

## 2026-12-21 — Zero-retraining `L4_compact_ledger` ruled out (`-6.9` pts vs `L3`), Wave 1 `cur7` completed (`2/2` `rc=0`, exact `3,624` rows each) and confirmed `cur7 < cur5/cur6` due to hidden `prompt_ONLY=0.829` / `last1_ONLY=0.844` / stale-2026 `fanoutqa` shortcuts; Wave 2 cancelled per `[RESEARCHER]` go-ahead to pivot immediately to `Exp 12` (`cur8_debiased_counterfactual`)

```text
Run:      Exp 11 (wwhc_web_scale_push) — (1) 2-min zero-retraining L4_compact_ledger ablation on cur5_prefbt_ep3 & cur5_k3_bv; (2) cur7_web_scale_clean (4,236 unique traces, 39,879 WebSurfer steps, exact timeout_only_auroc=0.500, max_seq_len=24576) Wave 1 (cur7_k3_prefbt025, cur7_k3_prefbt050)
Command:  2 parallel 1-GPU slots on node07 (gpu-session 1146029, 2x H100) running scripts/experiments/c009_agentic_mil_v2/wwhc_web_scale_push/script.sh with ARM_NAME={cur7_k3_prefbt025,cur7_k3_prefbt050}; Wave 2 (cur7_k3_prefbt025_l2_5e4, cur7_k2_prefbt050) cancelled per [RESEARCHER] approval after forensic audit + Wave 1 confirmation
Needs:    2x H100 (node07, job 1146029), actual wall-clock: 6.61h–6.66h (23,808s–23,969s) for Wave 1; 106s each for L4 checks
Writes:   assets/experiments/c009_agentic_mil_v2/wwhc_web_scale_push/{cur7_web_scale_clean.jsonl,cur7_manifest.json,l4_cur5_prefbt_ep3.json,l4_cur5_k3_bv.json,cur7_k3_prefbt025/,cur7_k3_prefbt050/,summary.md,results.json}
Smoke:    passed, cur7_k3_prefbt025 (76.3s, rc=0) + EVAL_ONLY=1 verified + 3/3 pytest passed
Resume:   yes (per-arm .done markers + EVAL_ONLY=1)
Decides:  Tests whether cur7 high-scale web curation + max_seq_len=24576 + stronger prefix_horizon_bt (λ=0.50) pushes WW-HC past 0.35 while holding TE-M1/MP-Bench; kill bar None
```

### What was run

- **Zero-retraining `L4_compact_ledger` ablation (`2×1` H100, 106s each):** Tested losslessly compacting `WW-HC`'s 758 AutoGen v0.2 JSON `Updated Ledger:` turns into concise natural prose on top of `L3_norm_format` (`cur5_prefbt_ep3` and `cur5_k3_bv`, exact `n=58` unchanged).
- **Wave 1 (`2×1` H100 on `node07` `1146029`, 3 epochs, `max_seq_len=24576`):** Trained `cur7_k3_prefbt025` ($\lambda=0.25$) and `cur7_k3_prefbt050` ($\lambda=0.50$) on `cur7_web_scale_clean.jsonl` (`4,236` unique traces, `2,118` pass / `2,118` fail, `0` val/eval overlap, zero sequence truncation: `max=17,888 < 24,576`). Verified `2/2` `rc=0`, `2/2` `.done` markers, and exact `3,624` score rows per arm (`7,248` rows total), then ran `EVAL_ONLY=1`.
- **Concurrent forensic audit & early Wave 2 stop:** While Wave 1 trained, a 4-part forensic audit uncovered four severe shortcuts in `cur7` (`mixed_trace_frac=26.4%`, `501` non-mixed tasks repeated `3–8×`, `407` stale-2024-gold `fanoutqa` `"2026"` false negatives, `prompt_ONLY=0.829`, `last1_ONLY=0.844`). Once Wave 1 confirmed `cur7` trailed `cur5` and `cur6`, Wave 2 (`cur7_k3_prefbt025_l2_5e4` terminated after 76s, `cur7_k2_prefbt050` cancelled from queue) was stopped with `[RESEARCHER]` approval to save ~6.5h of H100 compute and pivot directly to `Exp 12` (`cur8_debiased_counterfactual`).

### Result

Artifacts: [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/wwhc_web_scale_push/summary.md), [results.json](../../../../assets/experiments/c009_agentic_mil_v2/wwhc_web_scale_push/results.json), [cur7_manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/wwhc_web_scale_push/cur7_manifest.json), [l4_cur5_prefbt_ep3.json](../../../../assets/experiments/c009_agentic_mil_v2/wwhc_web_scale_push/l4_cur5_prefbt_ep3.json), [l4_cur5_k3_bv.json](../../../../assets/experiments/c009_agentic_mil_v2/wwhc_web_scale_push/l4_cur5_k3_bv.json).

**Part A — Zero-retraining `L4_compact_ledger` vs `L3_norm_format` (`WW-HC`, `n=58`):**

| Model | Level | `seq_len` med / p90 / max | `neg_logit` T1 | `prob_drop` T1 | `logit_drop` T1 / T3 / T5 (`w1`) | `logit_drop` by len `<=20 / 21-50 / >50` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `cur5_prefbt_ep3` | **`L3_norm_format`** | `7,486 / 25,096 / 29,893` | **`0.207`** | **`0.224`** | **`0.328` / `0.500` / `0.586`** (`0.397`) | **`0.438` / `0.368` / `0.217`** |
| `cur5_prefbt_ep3` | `L4_compact_ledger` | `6,320 / 20,587 / 24,870` | `0.138` | `0.155` | `0.259` / `0.483` / `0.569` (`0.345`) | `0.313` / `0.263` / `0.217` |
| `cur5_k3_bv` | **`L3_norm_format`** | `7,486 / 25,096 / 29,893` | **`0.172`** | `0.155` | **`0.310` / `0.483` / `0.517`** (`0.379`) | **`0.438` / `0.316` / `0.217`** |
| `cur5_k3_bv` | `L4_compact_ledger` | `6,320 / 20,587 / 24,870` | `0.138` | `0.172` | `0.241` / `0.448` / `0.621` (`0.345`) | `0.313` / `0.263` / `0.174` |

**Part B — Wave 1 `cur7` vs `cur5` & `cur6` anchors (`L0_raw` + post-score `WW noFill`):**

| Arm | Ckpt | Val AUROC / PairAcc (`int-last`) | WW raw `nl/pd/ld` | WW `noFill` `nl/pd0/ld (T5)` | TE-M1 `nl/pd0/ld` | MP2 `nl/pd0/ld` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `cur5_prefix_bt025` (anchor) | `ep1` | `0.631 / 0.715` (`+3.43`) | `0.121/0.103/0.190` | `0.155/0.172/0.224 (0.569)` | `0.178/0.167/0.256` | `0.239/0.205/0.409` |
| `cur5_prefix_bt025` (anchor) | `ep3` | `0.658 / 0.681` (`+4.98`) | **`0.155/0.172/0.259`** | **`0.207/0.224/0.276 (0.621)`** | `0.156/0.211/0.233` | `0.352/0.318/0.375` |
| `cur6_uniq_k3_prefbt` (anchor) | `ep3` | `0.649 / 0.703` (`+3.72`) | `0.138/0.121/0.103` | `0.241/0.241/0.241 (0.569)` | `0.122/0.167/0.167` | **`0.580/0.568/0.568`** |
| `cur7_k3_prefbt025` | `ep1` | `0.652 / 0.696` (`+3.01`) | `0.103/0.121/0.138` | `0.138/0.172/0.155 (0.345)` | `0.133/0.222/0.211` | `0.307/0.284/0.273` |
| `cur7_k3_prefbt025` | `best_val` | `0.653 / 0.700` (`+3.02`) | `0.103/0.121/0.138` | `0.155/0.172/0.172 (0.362)` | `0.144/0.222/0.222` | `0.307/0.284/0.273` |
| `cur7_k3_prefbt025` | `ep2` | `0.640 / 0.681` (`+4.07`) | `0.103/0.155/0.155` | `0.138/0.190/0.207 (0.397)` | `0.100/0.233/0.200` | `0.352/0.318/0.352` |
| `cur7_k3_prefbt025` | `ep3` | `0.650 / 0.684` (`+5.50`) | `0.138/0.155/0.172` | `0.138/0.172/0.207 (0.414)` | `0.089/0.211/0.200` | `0.352/0.307/0.284` |
| `cur7_k3_prefbt050` | `ep1` | `0.646 / 0.688` (`+2.05`) | `0.138/0.138/0.155` | `0.155/0.190/0.224 (0.534)` | `0.111/0.133/0.167` | `0.307/0.284/0.261` |
| `cur7_k3_prefbt050` | `best_val` | `0.652 / 0.684` (`+3.62`) | `0.155/0.155/0.190` | `0.155/0.172/0.207 (0.500)` | `0.111/0.211/0.167` | `0.330/0.284/0.295` |
| `cur7_k3_prefbt050` | `ep2` | `0.654 / 0.673` (`+3.91`) | `0.155/0.190/0.224` | `0.155/0.207/0.276 (0.517)` | `0.111/0.200/0.178` | `0.295/0.318/0.295` |
| `cur7_k3_prefbt050` | `ep3` | `0.650 / 0.673` (`+4.91`) | `0.155/0.190/0.207` | `0.155/0.190/0.241 (0.466)` | `0.122/0.211/0.167` | `0.295/0.295/0.261` |

### Insight & what it rules out

- **Rules out `L4_compact_ledger` (`-6.9` pts on both `cur5` checkpoints):** Rewriting AutoGen v0.2 JSON ledgers into synthetic prose introduced new distribution shift on short/medium traces (`len<=20`: `0.438 -> 0.313`, `len 21–50`: `0.368 -> 0.263`). Furthermore, `WW-HC` `max=29,893 < 32,768` already fits without sequence truncation; `L3_norm_format` stays our aligned eval standard.
- **Rules out `cur7`-style non-mixed expansion (`cur7 < cur5` on `WW-HC`/`TE-M1` and `cur7 << cur6` on `MP-Bench`):** Dropping `dsqa` timeout fails to balance timeouts globally broke `183` `dsqa` mixed tasks (`cur5` `34.1%` mixed -> `cur7` `26.4%` mixed), while keeping `407` stale-2024-gold `fanoutqa` `"2026"` false negatives and `501` multi-rollout non-mixed tasks drove `prompt_ONLY=0.829` and `last1_ONLY=0.844`. Under those shortcuts, `cur7_k3_prefbt025` drifted to `fail_relpos=0.917` / `int-last=+5.50` and stalled at `0.172` raw `WW-HC` / `0.207` `noFill` / `0.352` `MP-Bench`.
- **Validates stronger `prefix_horizon_bt` ($\lambda=0.50 > 0.25$):** Even on poisoned `cur7`, doubling $\lambda$ from `0.25 -> 0.50` cut `int-last` (`+3.01 -> +2.05` at `ep1`), pulled `fail_relpos` earlier (`0.917 -> 0.597`), and lifted `WW-HC` across every epoch (`0.172 -> 0.224` raw, `0.207 -> 0.276` `noFill`, `0.345 -> 0.534` `ep1` Top-5).

### What it means for C009

Pivot immediately to **`Exp 12` (`cur8_debiased_counterfactual`)**, which directly removes every data poison discovered in the audit (`52.1%` mixed share, strict `max 1` trace per non-mixed task, `506` stale-2026 `fanoutqa` false negatives dropped, exact `timeout_only_auroc=0.500`, `prompt_ONLY=0.432`, `last1_ONLY=0.574`) and combines it with interior-only `prefix_horizon_bt` (`H=min(T+,T-)-1`, $\lambda=0.50$) and symmetric `25%` `Updated Ledger` JSON exposure (zero filler).
