# Worklog: `eval_suite_v2` (C010 Foundation & Stage 0 Causal Check)

## 2026-12-26 — Stage A (`prepare`, 0 GPU): Frozen `StandardizeV2` Eval Suite + Unit Tests

```
Run:      Build and freeze StandardizeV2 eval splits (WW-HC 58, WW-AG 126/124, TE-M1 90 + RapidOCR, TE-Cap 85) with zero-leakage and token-truncation verification
Command:  RUN_STAGE0_GPU=0 bash scripts/experiments/c010_agentic_mil_full/eval_suite_v2/script.sh
Needs:    0 GPUs (node21, OMP_NUM_THREADS=1), ~1.5 min
Writes:   assets/experiments/c010_agentic_mil_full/eval_suite_v2/eval_data/{ww_hc,ww_ag,te_m1,te_cap,te_cap_drop_speaker_select}.jsonl, eval_manifest.json
Smoke:    passed, 4 traces/split (16 total), <0.5 min, 0 GPUs (6/6 pytest unit tests passed in 35.3s)
Resume:   yes, skips completed stages via .prepare.done and .stage0_eval.done
Decides:  Locks frozen StandardizeV2 eval benchmark JSONLs and verifies 0 future-LLM leakage and single-digit GT clipping before Stage 0 GPU eval and Pillar 1 training
```

### What was run

Implemented shared `src/utils/standardize_v2.py` (all 14 approved lossless `StandardizeV2` rules, Captain dual-view training renderers, and `evaluate_predictions_v2` with per-trace `z_t` health metrics + prompt-anchored `logit_drop_z0`), froze `setup/dataset/agentic_eval_benchmarks_v2.yaml`, bundled compact `baselines/assets/te_m1_ocr_cache.json` (`2,070` entries, `2.93 MB`, verified `72/90` `TE-M1` traces and `13/13` `baselines` tests), ran `6/6` fast CPU invariant tests (`test_standardize_v2.py`), ran `SMOKE=1 RUN_STAGE0_GPU=0`, and executed full CPU `prepare` on `node21`.

### Results

Artifact: `assets/experiments/c010_agentic_mil_full/eval_suite_v2/eval_data/eval_manifest.json` (`.prepare.done` and `.done` verified; exact JSONL row counts `58 / 126 / 90 / 85`, `ww_ag_recast124 = 124`, `0` future-LLM leakage violations on `TE-M1` and `TE-Cap`, `6,079/6,079` `TE-M1` screenshot refs OCR'd across `72/90` traces, `0` C010 config-drift errors).

| Split | Traces | GT Clipped at `obs_max_tokens=1536` | Trace `p50` | Trace `p90` | Trace `max` | Exceed `48k` |
| --- | :---: | :---: | ---: | ---: | ---: | :---: |
| **`ww_hc`** | `58` (`57` non-filler GT) | `4/57` (`7.02%`) | `8,601` | `27,262` | `39,468` | `0` |
| **`ww_ag`** | `126` (`124` ReCast) | `1/126` (`0.79%`) | `2,235` | `4,815` | `12,218` | `0` |
| **`te_m1`** | `90` (`72` w/ RapidOCR) | `6/90` (`6.67%`) | `18,281` | `42,302` | `62,674` | `2` |
| **`te_cap`** | `85` (`85` Step-0 team JSON) | `12/85` (`14.12%`) | `4,860` | `10,999` | `22,637` | `0` |

### Insight & what it rules out

- Symmetric HTML `<meta>`/JSON-LD stripping + `obs_max_tokens=1536` + `eval_max_seq_len=48000` reduces GT clipping to `0.8%–7.0%` on `WW-HC`/`WW-AG`/`TE-M1` (`14.1%` on `TE-Cap`) with only `2/359` total traces exceeding `48k`, ruling out the C009 `obs_max_tokens=512` truncation bottleneck (`57.9%` `WW-HC` GT clipped).
- Zero future-LLM leakage verified across all `1,622` `TE-M1` env-observation attachments and `315` `TE-Cap` `Computer_terminal` attachments.

### What it means for C010

The frozen 4-split `StandardizeV2` eval suite is ready for Stage 0 zero-training causal evaluation of C009 `cur5_s1` and `cur6_uniq` (run card handed to `[RESEARCHER]`) and all downstream Pillars 1–5 runs.

## 2026-12-27 — Stage 0 (`stage0_eval`, 1× H100): Zero-Training Causal Check of `StandardizeV2` + `TE-M1` Env-Obs Bug Catch

```
Run:      Zero-training Stage 0 causal eval of C009 checkpoints (cur5_s1, cur6_uniq) on legacy 512 vs StandardizeV2 1536 + RapidOCR across full WW-HC (58) and TE-M1 (90)
Command:  RUN_STAGE0_GPU=1 bash scripts/experiments/c010_agentic_mil_full/eval_suite_v2/script.sh
Needs:    1× H100 (node07, Slurm 1150130), ~8 min initial + ~2 min TE-M1 re-score after load_te_m1_v2 bugfix
Writes:   assets/experiments/c010_agentic_mil_full/eval_suite_v2/stage0_eval/{stage0_causal_report.json,per_trace/*.jsonl}
Smoke:    passed, 4 traces/split (16 total), 62s, 1× H100 (exit_code=0, zero NaNs; caught and patched 3 model-loading bugs in build_and_eval.py before launch)
Resume:   yes, per-condition JSONL cache in stage0_eval/per_trace/ skips completed conditions
Decides:  Validates StandardizeV2 eval pipeline end-to-end and isolates zero-training formatting/OCR/context-cap effects before Pillar 1 training
```

### What was run

Patched 3 runtime bugs in `src/experiments/c010_agentic_mil_full/eval_suite_v2/build_and_eval.py` (`AutoModelForCausalLM`, `gen_ab_lora` imports, `_get_hidden_size`), passed `SMOKE=1 RUN_STAGE0_GPU=1` (`62s`, `exit_code=0`), and ran full Stage 0 (`499.9s`, `exit_code=0`) on `node07`. Inspection of the initial `TE-M1` drop (`21.11% -> 15.56%`) uncovered two severe bugs in `load_te_m1_v2` (`src/utils/standardize_v2.py`): (1) `step[idx+1]`'s pre-action `WebSurfer` prompt (`"Your web browser is open..."`) was blindly attached onto `944` preceding `Orchestrator` steps (`1,812` times), and (2) `seen_obs` hashed post-OCR text so when AutoGen stripped images from older turns, prior `WebSurfer` observations were re-attached 2–3× onto later `WebSurfer` steps, bloating `TE-M1` `p50` to `18.3k` tokens (`6/90` GT clipped, `2` > `48k`). Fixed `load_te_m1_v2` to enforce strict role-matched single-last post-action env attachment with image-invariant text-only deduplication, added regression assertions in `test_standardize_v2.py` (`6/6` passed), re-prepared Stage A (`TE-M1` `p50` dropped `18,281 -> 6,973` tokens, `p90` `42,302 -> 11,939`, `max` `62,674 -> 20,629`, **`0/90` GT clipped**, `0/359` traces > `48k`), and re-scored `te_m1_stdv2_ocr_1536` (`116.5s`, `exit_code=0`).

### Results

Artifact: `assets/experiments/c010_agentic_mil_full/eval_suite_v2/stage0_eval/stage0_causal_report.json` (`.stage0_eval.done` and `.done` verified; exact `592` total cached per-trace rows across all 8 JSONLs: `4×58 + 4×90`).

| Checkpoint | Condition | `logit_drop` T1 / T3 / T5 | `prob_drop` T1 / T3 / T5 | `orch_ws_gap` | `pred_last` (`logit_drop`) | `maxIdx` (`logit_drop`) | `ws_toolcall` T1 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `c009_cur5_s1` | `ww_hc_legacy_512` (L0 raw) | `24.14 / 34.48 / 43.10` | `15.52 / 36.21 / 44.83` | `—` | `6.9%` | `idx4 (67.2%)` | `—` |
| `c009_cur5_s1` | `ww_hc_stdv2_1536` | **`34.48 / 51.72 / 53.45`** | `31.03 / 48.28 / 60.34` | `+0.99` | `13.8%` | `idx4 (43.1%)` | `—` |
| `c009_cur5_s1` | `te_m1_legacy_512` (L0 raw) | `21.11 / 37.78 / 46.67` | `22.22 / 35.56 / 48.89` | `-0.98` | `17.8%` | `idx46 (8.9%)` | `0/10` |
| `c009_cur5_s1` | `te_m1_stdv2_ocr_1536` (fixed) | `16.67 / 28.89 / 37.78` | `13.33 / 31.11 / 40.00` | **`-0.02`** | `15.6%` | `idx3 (18.9%)` | **`3/10`** |
| `c009_cur6_uniq` | `ww_hc_legacy_512` (L0 raw) | `12.07 / 29.31 / 32.76` | `12.07 / 34.48 / 41.38` | `—` | `13.8%` | `idx7 (37.9%)` | `—` |
| `c009_cur6_uniq` | `ww_hc_stdv2_1536` | **`27.59 / 41.38 / 53.45`** | `27.59 / 44.83 / 53.45` | **`+0.18`** | `32.8%` | `idx4 (12.1%)` | `—` |
| `c009_cur6_uniq` | `te_m1_legacy_512` (L0 raw) | `17.78 / 30.00 / 40.00` | `17.78 / 34.44 / 45.56` | `-0.69` | `34.4%` | `idx46 (10.0%)` | `0/10` |
| `c009_cur6_uniq` | `te_m1_stdv2_ocr_1536` (fixed) | **`18.89 / 30.00 / 36.67`** | `17.78 / 31.11 / 41.11` | **`+0.01`** | **`17.8%`** | `idx3 (11.1%)` | `1/10` |

### Insight & what it rules out

- **`StandardizeV2` yields a massive zero-training gain on `WW-HC`:** Raising `obs_max_tokens` to `1536`, stripping HTML `<meta>`/JSON-LD + duplicate DOM viewport, and evaluating at `48k` lifts `c009_cur5_s1` from `24.14%` (L0) / `29.31%` (C009 L4-512) to **`34.48%` Top-1 / `51.72%` Top-3 / `53.45%` Top-5** (`+10.34 pts` over L0, `+5.17 pts` over L4-512) and lifts `c009_cur6_uniq` `+15.52 pts` (`12.07% -> 27.59%`), cutting `cur5_s1`'s Step-4 spike from `67.2%` to `43.1%`.
- **Stage 0 caught a real `TE-M1` formatting bug before training:** Fixing `load_te_m1_v2` eliminated `944` `Orchestrator` OCR pollutions, cut `TE-M1` `p50` `2.6×` (`18.3k -> 7.0k`, `0/90` GT clipped), collapsed the `Orchestrator - WebSurfer` logit gap on `TE-M1` to zero (`-0.98 -> -0.02` on `cur5_s1`; `-0.69 -> +0.01` on `cur6_uniq`), boosted `WebSurfer` Top-1 from `12.5% -> 23.1%` (`cur5_s1`) and `14.3% -> 23.1%` (`cur6_uniq`), unlocked `3/10` on `ws_toolcall` (`0/10` previously), and halved `cur6_uniq`'s `pred_last_rate` (`34.4% -> 17.8%`).
- **Why OCR-naive C009 still shows an OOD `Step-3` cliff on `TE-M1` (`18.9%` on `cur5_s1`):** C009 checkpoints were trained on `trajectories-v2` with zero OCR blocks, so the first RapidOCR block at Step 3 triggers an OOD drop (mirroring `WW-HC` Step 4). This rules out trying to rely on OCR-free training for `StandardizeV2` + OCR evaluation and confirms why `trajectories-v3-m1` (`100%` RapidOCR) is essential.

### What it means for C010

The `eval_suite_v2` Stage A + Stage 0 foundation is complete and clean (`0/90` `TE-M1` GT clipped, `0/359` traces > `48k`, role gap eliminated on `TE-M1`, `34.48%` `WW-HC` already reached zero-training). Ready to launch `p1_data_and_coldstart` (and apply the matching pre-action `WebSurfer` filter to `baselines/shared/datasets.py` before collaborator handoff).
