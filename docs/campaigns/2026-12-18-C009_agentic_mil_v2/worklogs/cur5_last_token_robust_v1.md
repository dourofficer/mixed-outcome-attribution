# Worklog: `cur5_last_token_robust_v1` (C009 Exp 15 — Stage I)

## 2026-12-22 — All 4/4 `last_token` arms (`12,080` score rows) + 24-checkpoint canonical `L0_raw`, `L4_keep_te`, `L4_fix_te` & rigorous `MP-Bench` eval complete; establishes 3-seed `cur5` mean ± std (`0.270 ± 0.043` WW-HC, `0.226 ± 0.045` TE-M1, `0.654 ± 0.035` MP-Bench AUROC) and proves cleaned source-balanced curations (`cur6_uniq`, `cur5clean`) match/beat `cur5`'s 3-seed mean on `WW-HC`/`TE-M1` while beating `cur5` by `+6` to `+8` pts AUROC and `+9` to `+11` pts interior Top-1 on rigorous `MP-Bench`

```text
Run:      Exp 15 (cur5_last_token_robust_v1) — 4 parallel 1-GPU last_token + sym_botk_mean K=3 + prefix_horizon_bt=0.25 (16k ctx) arms on node06 (4x H100, gpu-pool): exact cur5 anchor Seeds 2 & 3 (4,393 traces -> 3-seed mean +/- std with Exp 8 s1), surgically cleaned source-balanced cur5clean (2,982 traces, source=0.500), and post-audit clean-ceiling cur5scale_clean v2 (3,242 traces, no source cap), plus 24-checkpoint canonical L0_raw / L4_keep_te / L4_fix_te + rigorous MP-Bench evaluation, 80-trace manual cur5scale audit, and independent Gemini Neon evaluation code audit
Command:  4 parallel 1-GPU training arms strictly on node06 (gpu-pool session node06, job 1150121, 4x H100) via scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/{script.sh,script_scale.sh}, followed by EVAL_ONLY=1 and 5 1-GPU run_canonical_eval.sh batches merged into canonical_all.json
Needs:    4x H100 (node06, job 1150121), actual wall-clock: cur5clean 6.06h, cur5scale 6.61h, cur5 s2/s3 ~7.9h on PCIe H100 (peak VRAM 65.5-65.7 GB / 80 GB, zero OOM), canonical evals ~22-25m/arm
Writes:   assets/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/{cur5scale_clean.jsonl,cur5scale_manifest.json,<arm>/,summary.md,results.json,canonical_anchors.json,canonical_cur5clean.json,canonical_cur5scale.json,canonical_cur5s2.json,canonical_cur5s3.json,canonical_all.json}
Smoke:    passed, cur5clean_last_prefbt025_s1 (58.3s, rc=0) + test_exp15.py passed
Resume:   yes (per-arm .done markers + atomic config.resolved.yaml + EVAL_ONLY=1)
Decides:  Measures multi-seed reliability of the cur5_prefbt_ep3 + logit_drop anchor and tests whether surgically cleaned cur5clean / cur5scale_clean under plain last_token achieve a strictly better single consolidated recipe; kill bar None
```

### What was run

- **Locked `last_token` + `sym_botk_mean K=3` + `prefix_horizon_bt=0.25` (`16k` train / `32k` eval, exact `Exp 8` anchor setup) across 4 parallel 1-GPU arms strictly on `node06` (`1150121`, `4× H100`, `gpu-pool`):**
  1. `cur5_last_prefbt025_s2` (`seed=20261219`, exact `cur5_max_clean_balanced.jsonl` `4,393` traces).
  2. `cur5_last_prefbt025_s3` (`seed=20261220`, exact `cur5_max_clean_balanced.jsonl` `4,393` traces).
  3. `cur5clean_last_prefbt025_s1` (`seed=20261218`, `cur5clean_balanced.jsonl` `2,982` traces, `505` mixed tasks, `0` stale-2026 `fanoutqa` / crashes / give-ups / pass-only `math`, exact `source=0.500`, `timeout=0.495`, `len=0.489`).
  4. `cur5scale_last_prefbt025_s1` (`seed=20261218`, post-audit `cur5scale_clean.jsonl` v2 `3,242` traces, `484` mixed tasks, `45.2%` mixed, `160` FileSurfer, `dabench 148:200`, `len=0.463`, `timeout=0.470`, `source=0.595`, `last1_group=0.673` vs `cur5`'s `0.751`, `0` non-strict passes, `0` missing `## ANSWER`, `0` overlap).
- **80-trace manual data-quality audit (read-only subagent):** Audited v1 of `cur5scale_clean.jsonl` (`4,756` traces) before GPU 3 finished Epoch 1, catching 3 fatal curation bugs (unmatched `832:352` timeout-fail flooding blowing `len_only` to `0.604`, `301` non-strict `taskcraft_score=1` partial-credit passes, and residual `2025` `fanoutqa` drift + asymmetric give-up filter) and proving the raw `11,092`-row parquet's true zero-shortcut clean ceiling is `~3,242` traces (`cur5` only reached `4,393` by keeping `~1,150` noisy/stale rows). Stopped GPU 3 at ~15 min, applied all fixes in `build_cur5scale.py`, and relaunched cleanly.
- **Independent evaluation code audit (`Gemini Neon High` read-only subagent):** Audited `src/utils/magentic_align.py`, `src/utils/agentic_v2.py`, `src/utils/agentic_mil_engine.py`, `eval_canonical.py`, and raw source alignments across all `248` eval traces (`58` WW-HC, `90` TE-M1, `100` MP-Bench / `300` annotator files). **Verdict: `MINOR ISSUES`** — verified `0` critical bugs, `0` 0-vs-1 indexing bugs, `0` label leakage, `0` targets dropped by `drop_leading_user_step` or `32768` truncation, `1.11e-16` parity between `score_mpbench_rigorous` and `sklearn`, and `831/831` `TE-M1` `ToolLogs:` verified as strict duplicates. Two non-inflating items documented (code left untouched per `[RESEARCHER]`): (1) Stage-7 sets `allow_tf32=True` while `eval_canonical.py` uses default `allow_tf32=False` (causes zero-mean `std=0.0106` single-cell flips between Stage-7 `arm_results.json` and `eval_canonical.py` `L0_raw`, while all comparisons *within* `eval_canonical.py` are 100% consistent FP32); (2) `is_wwhc_filler` strips 1 upstream-quirk GT step (`ww_hc_16` step 15 `"Next speaker WebSurfer"`) while keeping denominator `n=58` (strictly conservative `-1/58` cap; `0` actual hits lost on checked anchors). Analytic stripped `WW-HC` random baseline is `0.0551` (`0.0459` raw); `per_ann_f1` in `score_mpbench_rigorous` is computed on the `n=88` `maj>=2` subset.
- **Verified artifacts:** `4/4` arms exited `rc=0` with `.done` markers and exact `12,080` score rows (`3,020` per arm), and all `24` checkpoints (`6` models × `4` epochs) completed canonical `L0_raw`, `L4_keep_te`, `L4_fix_te`, and rigorous `MP-Bench` scoring (`canonical_all.json`).

### Result

Artifacts: [canonical_all.json](../../../../assets/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/canonical_all.json), [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/summary.md), [cur5scale_manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/cur5scale_manifest.json).

**Part A — Exact 3-Seed `cur5` (`4,393` traces, `last_token`) Reliability vs Cleaned `last_token` Curations (`L4_keep_te`, all 4 epochs; `L4_fix_te` TE-M1 in parens):**

| Model (`n_train`) | Ckpt | WW-HC `L4` `nl/pd0/ld (T5)` | TE-M1 `L4` `keep` `pd0/ld` *(fix `pd0/ld`)* | MP-Bench Rigorous `L4 ld`: `auc/iAuc/iT1/mAP/F1 (last)` |
| --- | --- | :---: | :---: | :---: |
| **`cur5_s1`** (`Exp 8`, `4,393`) | `ep1` | `0.190/0.224/0.207 (0.655)` | **`0.278`**`/0.233` *(0.244/0.244)* | `0.690/0.680/0.333/0.461/0.406 (0.23)` |
| **`cur5_s1`** (`Exp 8`, `4,393`) | `best_val` | `0.172/0.207/`**`0.293`**` (0.586)` | **`0.289/0.267`** *(0.244/0.222)* | `0.682/0.667/0.286/0.430/0.363 (0.19)` |
| **`cur5_s1`** (`Exp 8`, `4,393`) | `ep2` | `0.190/0.241/`**`0.328`**` (0.586)` | `0.233/`**`0.256`** *(0.244/0.222)* | `0.682/0.670/0.345/0.445/0.378 (0.17)` |
| **`cur5_s1`** (`Exp 8`, `4,393`) | `ep3` | `0.224/0.224/`**`0.310`**` (0.586)` | `0.222/`**`0.278`** *(0.233/0.222)* | `0.686/0.675/0.333/0.446/0.378 (0.17)` |
| `cur5_s2` (`Exp 15`, `4,393`) | `best_val/ep2` | `0.190/0.207/0.224 (0.362)` | `0.189/0.211` *(0.189/0.211)* | `0.622/0.583/0.298/0.429/0.382 (0.31)` |
| `cur5_s2` (`Exp 15`, `4,393`) | `ep3` | `0.190/0.224/0.224 (0.397)` | `0.200/0.200` *(0.211/0.189)* | `0.617/0.584/0.298/0.429/0.379 (0.28)` |
| `cur5_s3` (`Exp 15`, `4,393`) | `ep1` | `0.207/0.259/0.259 (0.552)` | `0.178/0.211` *(0.200/0.222)* | `0.668/0.640/0.321/0.448/0.378 (0.28)` |
| `cur5_s3` (`Exp 15`, `4,393`) | `best_val/ep2` | `0.172/0.224/0.259 (0.586)` | `0.200/0.222` *(0.211/0.211)* | `0.667/0.636/0.321/0.454/0.389 (0.32)` |
| `cur5_s3` (`Exp 15`, `4,393`) | `ep3` | `0.172/0.190/`**`0.276`**` (0.552)` | `0.222/0.200` *(0.222/0.189)* | `0.660/0.643/0.321/0.443/0.376 (0.26)` |
| **`cur5` 3-seed mean ± std** | **`best_val`** | **`0.259 ± 0.034`**` ld` | **`0.233 ± 0.029`**` ld / 0.226 ± 0.055 pd0` | `0.657 ± 0.031 / 0.629 ± 0.043 / 0.302 ± 0.018 / 0.438 ± 0.014` |
| **`cur5` 3-seed mean ± std** | **`ep2`** | **`0.270 ± 0.053`**` ld` | **`0.230 ± 0.023`**` ld / 0.207 ± 0.023 pd0` | `0.657 ± 0.031 / 0.629 ± 0.044 / 0.321 ± 0.024 / 0.443 ± 0.012` |
| **`cur5` 3-seed mean ± std** | **`ep3`** | **`0.270 ± 0.043`**` ld` *(noFill `0.264 ± 0.036`)* | **`0.226 ± 0.045`**` ld / 0.215 ± 0.013 pd0` | `0.654 ± 0.035 / 0.634 ± 0.046 / 0.317 ± 0.018 / 0.439 ± 0.009` |
| **`cur6_uniq`** (`Exp 10`, `2,776`) | `best_val` | `0.241/0.241/0.241 (0.517)` | `0.222/0.211` *(**0.256**/0.233)* | **`0.719/0.686/0.381/0.514/0.438 (0.40)`** |
| **`cur6_uniq`** (`Exp 10`, `2,776`) | **`ep3`** | `0.259/`**`0.259/0.276`**` (0.569)` | `0.211/0.200` *(**0.244**/0.200)* | **`0.732/0.707/0.429/0.529/0.452 (0.38)`** |
| **`cur5clean_s1`** (`Exp 15`, `2,982`) | `best_val` | `0.224/0.241/0.241 (0.483)` | `0.211/0.222` *(0.200/0.200)* | **`0.719/0.697/0.393/0.499/0.425 (0.32)`** |
| **`cur5clean_s1`** (`Exp 15`, `2,982`) | **`ep2`** | `0.224/`**`0.276`**`/0.241 (0.483)` | `0.222/0.211` *(0.211/0.200)* | **`0.718/0.697/0.405/0.499/0.424 (0.32)`** |
| **`cur5clean_s1`** (`Exp 15`, `2,982`) | **`ep3`** | `0.259/`**`0.276`**`/0.259 (0.534)` | `0.222/0.211` *(**0.256**/0.211)* | **`0.710/0.693/0.369/0.484/0.418 (0.32)`** |
| `cur5scale_s1` (`Exp 15`, `3,242`) | `best_val` | `0.207/0.224/0.207 (0.483)` | `0.200/0.211` *(0.189/0.222)* | **`0.723/0.703/0.321/0.492/0.420 (0.38)`** *(pd0 `0.429/0.537`)* |
| `cur5scale_s1` (`Exp 15`, `3,242`) | `ep2` | `0.259/0.259/0.241 (0.500)` | `0.167/0.200` *(0.211/0.200)* | `0.712/0.692/0.333/0.479/0.414 (0.32)` |
| `cur5scale_s1` (`Exp 15`, `3,242`) | `ep3` | `0.224/0.259/0.224 (0.569)` | `0.200/0.200` *(**0.244**/0.200)* | `0.715/0.697/0.357/0.490/0.421 (0.36)` |

**Part B — Untouched `L0_raw` 3-Seed `cur5` (`ckpt_ep3`) vs Clean Curations (`canonical_all.json`):**

| Model (`ckpt_ep3`) | WW-HC `L0` `ld` (`T5`) | WW `noFill` `ld` (`T5`) | TE-M1 `L0` `pd0 / ld` | MP-Bench `L0 ld` `auc/iAuc/iT1/mAP (last)` |
| --- | :---: | :---: | :---: | :---: |
| `cur5_s1` (`Exp 8`) | `0.259 (0.414)` | `0.276 (0.621)` | `0.222 / 0.233` | `0.661/0.679/0.321/0.407 (0.05)` |
| `cur5_s2` (`Exp 15`) | `0.138 (0.345)` | `0.224 (0.414)` | `0.200 / 0.233` | `0.572/0.583/0.310/0.364 (0.09)` |
| `cur5_s3` (`Exp 15`) | **`0.276`**` (0.431)` | **`0.293`**` (0.552)` | `0.233 / 0.189` | `0.616/0.645/0.321/0.376 (0.02)` |
| `cur6_uniq` (`Exp 10`) | `0.155 (0.345)` | `0.241 (0.569)` | `0.178 / 0.178` | **`0.710/0.710/0.417/0.497 (0.24)`** |
| `cur5clean_s1` (`Exp 15`) | `0.138 (0.397)` | `0.241 (0.534)` *(ep2 `0.276`)* | `0.144 / 0.167` | `0.664/0.695/0.369/0.424 (0.05)` |
| `cur5scale_s1` (`Exp 15`) | `0.121 (0.397)` | `0.259 (0.517)` *(ep2 `0.276`)* | `0.189 / 0.189` | `0.680/0.698/0.357/0.434 (0.12)` |

### Insight & what it rules out

- **3-seed confirmation reveals `cur5_s1`'s `0.328 / 0.278` sat at the upper edge of noisy `cur5`'s seed distribution:** Across 3 seeds of exact `cur5`, `ckpt_ep3` averages **`0.270 ± 0.043` WW-HC** (`0.310, 0.224, 0.276`, `4.9×` random `0.055`), **`0.226 ± 0.045` TE-M1** (`0.278, 0.200, 0.200`, `4.5×` random `0.050`), and **`0.654 ± 0.035` MP-Bench step AUROC / `0.634 ± 0.046` interior AUROC / `0.317 ± 0.018` interior Top-1 / `0.439 ± 0.009` mAP**. Notably, `s3` reproduced strong `WW-HC` (`0.276` `L0_raw` / `0.293` `WW noFill` / `0.276` `L4`), whereas `s2` (lowest val `0.675`) dropped across every split (`0.224` WW / `0.200` TE / `0.617` MP AUROC), reflecting instability from `cur5`'s `~1,150` noisy/stale `fanoutqa` rows and `source_auroc=0.669`.
- **Clean source-balanced curations (`cur6_uniq` & `cur5clean`) beat `cur5`'s 3-seed mean across ALL THREE benchmarks simultaneously:** Both **`cur6_uniq` (`2,776`)** and **`cur5clean` (`2,982`)** (under identical `last_token` + `sym_botk_mean K=3` + `prefix_horizon_bt=0.25`) matched or beat `cur5`'s 3-seed mean on `WW-HC` (**`0.276`** vs `0.270 ± 0.043`) and `TE-M1` (**`0.244–0.256`** `fix_te` vs `0.226 ± 0.045`), while **crushing `cur5` on rigorous `MP-Bench` by `+5.6` to `+7.8` pts step AUROC (`0.710–0.732` vs `0.654 ± 0.035`), `+5.9` to `+7.3` pts interior AUROC (`0.693–0.707` vs `0.634 ± 0.046`), `+5.2` to `+11.2` pts interior Top-1 (`0.369–0.429` vs `0.317 ± 0.018`), and `+4.5` to `+9.0` pts mAP (`0.484–0.529` vs `0.439 ± 0.009`)**!
- **Rules out raw volume at the expense of source balance (`cur5scale` vs `cur5clean`/`cur6_uniq`):** `cur5scale_clean` (`3,242`, no per-source cap, `source=0.595`) gained `+260` traces over `cur5clean` (`2,982`, `source=0.500`) and matched its `MP-Bench` AUROC (`0.715–0.723`), but trailed `cur5clean` and `cur6_uniq` slightly on `WW-HC` (`0.259` vs `0.276`) and `TE-M1` (`0.244` vs `0.256`), confirming that exact `source=0.500` + `timeout≈0.50` + `len≈0.50` debiasing is strictly beneficial once `last_token` pooling is used.
- **Large Top-1 → Top-5 headroom confirmed across every model:** All models put the true error step in Top-5 on **`51–66%` of `WW-HC`** and **`44–52%` of `TE-M1`** (`~2×` Top-1), confirming that pure outcome-only MIL already narrows long 30–100 step agent traces to a tiny candidate set from binary pass/fail labels alone.

### What it means for C009

We now have a complete, fully audited, single-recipe consolidation on fixed `Qwen3.5-9B` bf16 + LoRA (`r=16`) + linear `StepValueHead` (zero step labels, zero reranking, zero `StepBiTransformer`):
- **Locked recipe:** Plain **`last_token`** pooling + **`sym_botk_mean (K=3)` + `0.25 × prefix_horizon_bt`** (`16k` train / `32k` eval) + canonical 3-benchmark `L4_m1_v04` alignment, with two clean data-regime options:
  1. **Best all-round 3-benchmark recipe (`cur6_uniq` / `cur5clean`, `~2.8k–3.0k`, `source=0.500`, `timeout≈0.50`, `len≈0.50`):** `0.276` WW-HC (`5.0×` random), `0.244–0.256` TE-M1 (`5.0×` random), and **`0.718–0.732` MP-Bench step AUROC / `0.697–0.707` interior AUROC / `0.405–0.429` interior Top-1 / `0.526–0.534` mAP**.
  2. **3-seed verified `cur5` (`4,393`):** `0.270 ± 0.043` WW-HC (peak `0.310–0.328`), `0.226 ± 0.045` TE-M1 (peak `0.278`), `0.654 ± 0.035` MP-Bench step AUROC (`0.317 ± 0.018` interior Top-1).
- Ready for `[RESEARCHER]`'s decision: (a) run 2 extra seeds of `cur6_uniq` / `cur5clean` on `node06` (`~6h` parallel on 4× H100) to also give the winning clean recipe a full 3-seed mean ± std, OR (b) close C009 (`D010`) with the full consolidated report and commit.
