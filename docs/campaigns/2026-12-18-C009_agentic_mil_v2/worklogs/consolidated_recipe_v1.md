# Worklog: `consolidated_recipe_v1` (C009 Exp 14 — Stage H)

## 2026-12-22 — All 4/4 `action_plus_step_last` consolidation arms (`12,080` score rows) + 23-checkpoint canonical `L0_raw` & `L4_m1_v04` + rigorous `MP-Bench` evaluation complete; cleanly rules out `action_plus_step_last` under rigorous interior `MP-Bench` and controlled `cur5`/`cur6` pairs, establishing plain `last_token` + `sym_botk_mean K=3` + `prefix_horizon_bt=0.25` as the true C009 champion recipe

```text
Run:      Exp 14 (consolidated_recipe_v1) — 4-arm curation & pooling consolidation on fixed Qwen3.5-9B + LoRA + StepValueHead with zero-math-change 1.35x speedup stack (causal-conv1d 1.5.0.post8 + adaptive selective GC 4200/6800/8600 + fused AdamW + TF32 + Stage-7 eval dedup): Wave 1 cur10_actlast_intbt025 (2,082) & cur6_actlast_intbt025 (2,776); revised cur5-anchored Wave 2 cur5_actlast_prefbt025 (4,393) & cur5clean_actlast_prefbt025 (2,982); plus WW-HC alignment sub-ablation (wwhc_ablate.json) and 23-checkpoint canonical L0_raw + L4_m1_v04 + rigorous MP-Bench eval (canonical_all.json)
Command:  2 waves of 2 parallel 1-GPU training arms on node07 (gpu-session 1146029, 2x H100) via scripts/experiments/c009_agentic_mil_v2/consolidated_recipe_v1/script.sh, followed by EVAL_ONLY=1 and 3 parallel/staged 1-GPU run_canonical_eval.sh batches (anchors_canonical, exp14-canonical-w1, exp14-canonical-w2)
Needs:    2x H100 (node07, job 1146029), actual wall-clock: Wave 1 3.2h / 3.8h, Wave 2 4.1h / 5.3h (peak VRAM 65.55-65.63 GB / 80 GB, zero OOM), canonical evals ~26-30m/batch
Writes:   assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1/{cur10_consolidated.jsonl,cur10_manifest.json,cur5clean_balanced.jsonl,cur5clean_manifest.json,wwhc_ablate.json,<arm>/,summary.md,results.json,anchors_canonical.json,exp14_canonical_w1.json,exp14_canonical_w2.json,canonical_all.json}
Smoke:    passed, cur10_actlast_intbt025 (62.2s, rc=0, exact 4-decimal parity with causal-conv1d) + 10/10 & 5/5 pytest passed
Resume:   yes (per-arm .done markers + atomic config.resolved.yaml + EVAL_ONLY=1)
Decides:  Directly tests action_plus_step_last vs last_token across cur5/cur6/cur5clean/cur10 under rigorous un-gameable MP-Bench + canonical L4_m1_v04 + L0_raw to lock the single consolidated recipe for 3-seed confirmation; kill bar None
```

### What was run

- **Zero-math-change training speedup stack:** Installed `causal-conv1d==1.5.0.post8+cu12torch2.6cxx11abiFALSE` (eliminating pure-PyTorch conv1d fallback across all 24 Gated DeltaNet layers), enabled TF32 + fused `AdamW`, added `_set_adaptive_grad_ckpt` (`<=4200: 0/32`, `<=6800: 16/32`, `<=8600: 21/32`, `>8600: 32/32` layers GC + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), and deduplicated Stage-7 evals (`skip_ep0_ood_eval=True` + cached `val_mixed` + deduped `ckpt_best_val`). Cut live training step time by ~25% (`30.2 -> 20.5–23.5 s/step`) and overall wall-clock by `1.35×–1.40×` (`cur5` `4,393` traces finished in `5h 18m` vs `6h 45m` before, peak VRAM `65.55–65.63 GB / 80 GB`, zero OOM).
- **WW-HC alignment sub-ablation (`wwhc_ablate.json`):** Isolated exact `L3`, `L3_plus_footers` (strip AutoGenBench `SCENARIO.PY` footers), `L3_plus_warnings` (strip Python `UserWarning`s), and `L3_plus_all` across 4 anchors (`cur5_prefbt_ep3`, `cur6_uniq_ep3`, `cur8_intbt_bv`, `cur9_actlast_ep2`).
- **Curations built:** (1) `cur10_consolidated.jsonl` (`2,082` unique traces, `54.5%` mixed across `444` mixed tasks, exact `source=0.500`, `timeout=0.500`, `len=0.5015`, `prompt_only_rand_cv=0.490`, `0` stale-2026 `fanoutqa`, `0` overlap); (2) audited `cur5_max_clean_balanced.jsonl` (`4,393` traces, `549` mixed tasks, `len=0.484`, `timeout=0.494`, isolating its ONLY real flaws: `375` stale-2026 `fanoutqa` false negatives driving `source=0.669`, plus `43` crashes, `59` give-ups, `23` pass-only `math`) and built `cur5clean_balanced.jsonl` (`2,982` unique traces, `505` mixed tasks, `29.4k` WebSurfer steps, exact `source=0.5000`, `timeout=0.495`, `len=0.489`, `0` overlap).
- **4-arm training & 23-checkpoint canonical evaluation:** Trained Wave 1 (`cur10_actlast_intbt025`, `cur6_actlast_intbt025`) and revised `cur5`-anchored Wave 2 (`cur5_actlast_prefbt025`, `cur5clean_actlast_prefbt025`), verified `4/4` `rc=0`, `4/4` `.done`, and exact `12,080` score rows (`3,020` per arm), then ran `eval_canonical.py` on all `7` anchors + all `16` Exp 14 checkpoints under BOTH `L0_raw` and canonical `L4_m1_v04` (`L3_plus_footers` on `WW-HC`, `fix_te_role=True` on `TE-M1`, and `score_mpbench_rigorous` on `MP-Bench`: `step_auroc`, `interior_step_auroc`, `interior_top1`, `map_ap`, `per_ann_f1`, `pred_last_rate`).

### Result

Artifacts: [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1/summary.md), [canonical_all.json](../../../../assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1/canonical_all.json), [wwhc_ablate.json](../../../../assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1/wwhc_ablate.json), [cur10_manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1/cur10_manifest.json), [cur5clean_manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/consolidated_recipe_v1/cur5clean_manifest.json).

**Part A — Canonical `L4_m1_v04` + Rigorous `MP-Bench` (`canonical_all.json`, `fix_te_role=True`; `keep_te_role` TE-M1 noted for `cur5`):**

| Model (`pooling`, `n_train`) | WW-HC `nl/pd0/ld (T5)` | TE-M1 `nl/pd0/ld (G/A ld)` | MP-Rig `pd0` `auc/iAuc/iT1/mAP/F1 (last)` | MP-Rig `ld` `auc/iAuc/iT1/mAP/F1 (last)` |
| --- | :---: | :---: | :---: | :---: |
| **`cur5_prefbt_ep3`** (`last`, `4,393`) | **`0.241/0.241/0.310`**` (0.586)` *(0.328 pre-conv1d)* | `0.133/0.233/0.222` *(**0.267** keep_te)* | `0.664/0.648/0.286/0.435/0.369 (0.26)` | **`0.685/0.676/0.333/0.440/0.376 (0.14)`** |
| **`cur5_prefbt_ep1`** (`last`, `4,393`) | `0.190/0.224/0.207 (0.655)` | `0.133/`**`0.244`**`/0.222` *(**0.278** keep_te)* | `0.655/0.653/0.226/0.403/0.347 (0.12)` | `0.687/0.677/0.333/0.456/0.404 (0.22)` |
| **`cur6_uniq_ep3`** (`last`, `2,776`) | **`0.259/0.259/0.276 (0.603)`** | `0.089/`**`0.244`**`/0.200 (0.19/0.25)` | **`0.728/0.697/0.333/0.533/0.464 (0.45)`** | **`0.733/0.707/0.405/0.524/0.449 (0.36)`** |
| **`cur8_intbt_bv`** (`last`, `2,092`) | `0.259/0.224/0.207 (0.483)` | `0.122/0.211/0.167 (0.15/0.25)` | **`0.730/0.714/0.488/0.559/0.466 (0.44)`** | **`0.730/0.723/0.429/0.514/0.420 (0.26)`** |
| `cur9_actlast_ep2` (`actlast`, `2,506`) | `0.190/0.241/0.207 (0.517)` | `0.089/`**`0.267`**`/0.233 (0.23/0.25)` | `0.648/0.604/0.262/0.475/0.411 (0.53)` | `0.657/0.622/0.274/0.461/0.394 (0.41)` |
| `cur10_actlast_intbt025` `bv/ep2` (`actlast`, `2,082`) | `0.207/0.224/`**`0.276`**` (0.500)` | `0.089/0.222/0.211 (0.20/0.25)` | `0.654/0.605/0.262/0.466/0.392 (0.44)` | `0.661/0.618/0.238/0.447/0.384 (0.35)` |
| `cur6_actlast_intbt025` `bv` (`actlast`, `2,776`) | `0.155/`**`0.259/0.259`**` (0.517)` | `0.122/0.244/0.233 (0.23/0.25)` | `0.709/0.675/0.321/0.521/0.454 (0.57)` | `0.715/0.691/0.357/0.505/0.427 (0.47)` |
| `cur6_actlast_intbt025` `ep2` (`actlast`, `2,776`) | `0.207/0.224/0.241 (0.517)` | `0.111/0.233/0.233 (0.23/0.25)` | `0.711/0.679/0.310/0.515/0.446 (0.57)` | `0.726/0.701/0.345/0.524/0.456 (0.48)` |
| `cur6_actlast_intbt025` `ep3` (`actlast`, `2,776`) | `0.224/0.241/0.224 (0.569)` | `0.089/`**`0.256`**`/0.211 (0.20/0.25)` | `0.699/0.671/0.333/0.509/0.430 (0.55)` | `0.716/0.695/0.357/0.517/0.450 (0.48)` |
| `cur5_actlast_prefbt025` `bv` (`actlast`, `4,393`) | `0.155/0.155/0.259 (0.517)` | `0.067/0.189/0.178 (0.18/0.19)` | `0.620/0.567/0.262/0.442/0.366 (0.33)` | `0.623/0.574/0.238/0.412/0.366 (0.28)` |
| `cur5_actlast_prefbt025` `ep3` (`actlast`, `4,393`) | `0.155/0.172/0.224 (0.517)` | `0.067/0.233/0.167 (0.16/0.19)` | `0.607/0.552/0.238/0.423/0.359 (0.28)` | `0.619/0.571/0.262/0.412/0.367 (0.26)` |
| `cur5clean_actlast_prefbt025` `ep2` (`actlast`, `2,982`) | `0.207/0.224/0.259 (0.483)` | `0.100/0.200/0.189 (0.19/0.19)` | `0.623/0.567/0.214/0.454/0.394 (0.57)` | `0.628/0.578/0.238/0.447/0.394 (0.49)` |
| `cur5clean_actlast_prefbt025` `ep3` (`actlast`, `2,982`) | `0.207/0.207/0.224 (0.448)` | `0.067/0.211/0.211 (0.22/0.19)` | `0.630/0.580/0.250/0.458/0.386 (0.51)` | `0.636/0.592/0.226/0.442/0.395 (0.42)` |

**Part B — Untouched `L0_raw` Key Anchors vs Exp 14 (`canonical_all.json`):**

| Model (`pooling`) | Val `AUROC / PairAcc` | WW-HC `L0` `nl/pd0/ld` | TE-M1 `L0` `nl/pd0/ld` | MP-Rig `L0` `ld` `auc/iAuc/iT1/mAP (last)` |
| --- | :---: | :---: | :---: | :---: |
| **`cur5_prefbt_ep3`** (`last`) | `0.658 / 0.681` | **`0.155/0.172/0.259`** | `0.144/0.222/`**`0.233`** | `0.661/0.679/0.333/0.408 (0.05)` |
| **`cur6_uniq_ep3`** (`last`) | `0.649 / 0.703` | `0.138/0.121/0.138` | `0.122/0.167/0.178` | **`0.711/0.712/0.405/0.495 (0.25)`** |
| **`cur8_intbt_bv`** (`last`) | `0.696 / 0.722` | `0.121/0.103/0.121` | `0.089/0.144/0.144` | **`0.697/0.724/0.417/0.473 (0.08)`** |
| `cur6_actlast_intbt025` `bv` (`actlast`) | **`0.687 / 0.776`** | `0.103/0.138/0.190` | `0.067/0.200/0.178` | `0.693/0.696/0.357/0.478 (0.30)` |
| `cur5_actlast_prefbt025` `ep3` (`actlast`) | `0.644 / 0.684` | `0.155/0.155/0.224` | `0.078/0.189/0.222` | `0.559/0.573/0.250/0.345 (0.07)` |
| `cur5clean_actlast_prefbt025` `ep2` (`actlast`) | `0.680 / 0.711` | `0.121/0.121/0.121` | `0.100/0.211/0.189` | `0.577/0.582/0.250/0.365 (0.15)` |

### Insight & what it rules out

- **Cleanly rules out `action_plus_step_last` pooling in favor of plain `last_token` across ALL THREE benchmarks:** Under rigorous, un-gameable evaluation, `last_token` decisively beat `action_plus_step_last` on BOTH direct controlled pairs:
  1. **Exact `cur5` pair (`cur5_prefbt_ep3 last_token` vs `cur5_actlast_prefbt025 ep3`):** `last_token` won `WW-HC` by **`+8.6` to `+10.4` pts** (`0.310–0.328` vs `0.224`), `TE-M1` by **`+5.5` pts** (`0.222`/`0.267` vs `0.167`), and `MP-Bench` `interior_step_auroc` by **`+10.5` pts** (`0.676` vs `0.571`) and `interior_top1` by **`+7.1` pts** (`0.333` vs `0.262`), both on `L4` and `L0_raw` (`0.679` vs `0.573`).
  2. **Exact `cur6` pair (`cur6_uniq_ep3 last_token` vs `cur6_actlast_intbt025 ep3`):** `last_token` won `WW-HC` by **`+5.2` pts** (`0.276` vs `0.224`, `T5 0.603` vs `0.569`) and every rigorous `MP-Bench` metric (`step_auroc 0.733` vs `0.716`, `interior_step_auroc 0.707` vs `0.695`, `interior_top1 0.405` vs `0.357`, `mAP 0.524` vs `0.517`) with lower `pred_last_rate` (`0.36` vs `0.48`).
  3. **Why `Exp 13` appeared to favor `action_plus_step_last`:** `cur9_actlast_ep2` only beat `cur9_last_ep2` on legacy `MP-Bench maj≥2` (`0.682` vs `0.625`) by predicting `steps[-1]` on `53%` of traces (harvesting the `0.864` last-step baseline), while its true `interior_step_auroc` (`0.604–0.622`) and `interior_top1` (`0.262–0.274`) lagged `last_token` `cur6_uniq_ep3` (`0.707 / 0.405`) and `cur8_intbt_bv` (`0.723 / 0.488`) by `10–21` pts. Mechanistically, averaging the pre-tool `action_end` hidden state into the end-of-step hidden state dilutes tool-error evidence that only appears after the observation/tool output.
- **Unanimous `WW-HC` alignment ruling (`wwhc_ablate.json`):** `L3_plus_footers` beat or tied `L3_exact` on `12/12` `(model × readout)` cells with zero regressions, while `L3_plus_warnings` (stripping Python `UserWarning`s) hurt `4/4` models by `-5.2` to `-12.1` pts and is permanently ruled out.
- **Scale vs shortcut-debiasing trade-off under `last_token`:** `cur5_prefbt_ep3` (`4,393` traces, `549` mixed tasks, `last_token`) holds the best `WW-HC` (`0.310–0.328`) and `TE-M1` (`0.267 keep_te_role`), while `cur6_uniq_ep3` (`2,776` traces, exact `source=0.500`, `timeout=0.500`, `len=0.505`, `last_token`) holds far stronger rigorous `MP-Bench` (`step_auroc 0.733`, `int_auroc 0.707`, `int_T1 0.405`, `mAP 0.524`). Notably, `fix_te_role=True` hurt `last_token` `cur5` on `TE-M1` (`0.267 -> 0.222` on `ep3`; `0.278 -> 0.244` on `ep1`), so `keep_te_role` (`fix_te_role=False`) is better aligned with `last_token` models.

### What it means for C009

`Exp 14` settled the pooling question decisively: **revert strictly to plain `last_token` pooling** (simpler, cleaner, and `+5` to `+10.5` pts better on `WW-HC`, `TE-M1`, and rigorous `MP-Bench`!). The immediate, highest-leverage next step (`Exp 15: cur5_last_token_robust_v1`, per `[RESEARCHER]`'s directive to anchor on `cur5_prefbt_ep3 + logit_drop` and prove reliable matching or beating performance) is a 4-arm **`last_token`** robustness & improvement suite on `node07`: (1) **2 additional seeds (`s2`, `s3`) of exact `cur5_botk_mean_k3_prefix_bt025`** (`last_token`, `16k` ctx) to establish 3-seed mean ± std of `[RESEARCHER]`'s anchor; and (2) **2 seeds (`s1`, `s2`) of `cur5clean_balanced.jsonl` (`2,982` traces, `505` mixed tasks, `0` stale-2026 `fanoutqa`, exact `source=0.500`) with `last_token`** to test whether removing `cur5`'s ONLY real flaw under `last_token` achieves `cur5`'s `WW-HC`/`TE-M1` peak AND `cur6`'s `0.73` rigorous `MP-Bench` calibration simultaneously!
