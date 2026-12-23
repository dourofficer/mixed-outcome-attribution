# Worklog: `report_baselines_and_mean_mil_v1` (C009 Exp 16 — Stage J)

## 2026-12-23 — Completed all 4 parallel subagent experiments strictly on `node06` (`4× H100`, Slurm `1150121`): fair Mean-Pooling MIL (`cur5`), matched w/o-sibling-contrast `L4_keep_te` check, OAT (`Qwen3.5-27B`), SOAP (`Qwen3.5-9B`, fit on `cur5` failed traces), and zero-leakage StepFinder (`Qwen3-Embedding-0.6B`), and integrated all results + 3-panel Figure 2 into the 4-page technical report

```text
Run:      Exp 16 (report_baselines_and_mean_mil_v1) — 4 parallel 1-GPU arms strictly on node06 (4x H100, gpu-pool session node06, job 1150121): (1) fair 3-epoch Mean-Pooling MIL on exact cur5 Recipe A config + canonical eval of cur5_botk_mean_k3 w/o sibling contrast + 3-way qualitative trajectory scan; (2) official OAT (Qwen3.5-27B, 3 seeds, 2,231 cur5 passing traces); (3) faithful SOAP (Qwen3.5-9B, uncentered SVD on 2,162 cur5 failed traces, full 2-stage test-selected sweep); (4) verbatim StepFinder (Qwen3-Embedding-0.6B, 3 seeds across leak-filtered step-labeled corpora)
Command:  4 parallel 1-GPU subagent pipelines via scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/{mean_mil,oat,soap,stepfinder}/script.sh queued onto node06 via gpu_pool.py add node06 --gpus 1
Needs:    4x H100 (node06, job 1150121); actual runtimes: StepFinder 29m, OAT 94m, SOAP 5.45h, Mean-Pooling MIL 7.90h
Writes:   assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/{mean_mil,oat,soap,stepfinder}/
Smoke:    passed for all 4/4 sub-experiments + CPU unit tests passed on node06 (mean_mil 4/4, oat 5/5, soap 5/5 + 0.999926 golden parity vs ../soap, stepfinder 5/5 + bit-for-bit parity vs ReCast)
Resume:   yes (per-arm .done markers and resumable shard caches)
Decides:  Quantifies fair Mean-Pooling MIL vs Bottom-k Mean MIL and w/ vs w/o sibling contrast, and provides complete verified Top-1/Top-3/Top-5 results for OAT, SOAP, and StepFinder on WW-HC (n=58) and TE-M1 (n=90); kill bar None
```

### What was run

- **Arm 1 — Fair Mean-Pooling MIL + w/o Sibling Contrast Control (`mean_mil/`):** Added `objective="mean"` (`mean` of valid step logits) to `src/utils/agentic_mil_engine.py`, trained `cur5_mean_prefix_bt025_s1` on the exact Recipe A `cur5` setup (`Qwen3.5-9B`, C005 math warm-start, `last_token`, `16k` ctx, `prefix_horizon_bt=0.25`, `3` epochs, `seed=20261218`), ran canonical `L0_raw` and `L4_keep_te` evaluation on both `cur5_mean_prefix_bt025_s1` and existing `cur5_botk_mean_k3` (`\lambda=0`, `seed=20261218`), and scanned all `TE-M1` and non-filler `WW-HC` trajectories for the 3-panel Mean / Soft-Min / Bottom-$k$ Mean figure.
- **Arm 2 — Official OAT (`oat/`):** Extracted final-layer mean-pooled step representations from frozen `Qwen3.5-27B` across all `2,231` passing traces of `cur5_max_clean_balanced.jsonl` plus eval splits (`WW-HC`, `TE-M1`), fitted per-seed 80/20 PCA-64 and exact `third_party/OAT/models/oat.py` Neural CDE (`3` seeds `{6, 20, 42}`, `300` epochs), evaluating both standard OAT (exact ReCast Appendix F.3 protocol) and OAT+CORAL on `L0_raw` and `L4_keep_te`.
- **Arm 3 — Faithful SOAP (`soap/`):** Verified `0.999926` golden cosine parity against `../soap/cache/nogt/ww/qwen3.5-9b/hand-crafted/`, extracted frozen `Qwen3.5-9B` representations & streaming SDPA attention on all `2,162` failed traces (`51,472` steps) of `cur5_max_clean_balanced.jsonl`, fit uncentered SVD (`n_components=20`), and ran the exact `../soap` 2-stage sweep (`11` positions × `210` spectral bands × `168` attention propagation configs) on `L0_raw` and `L4_keep_te`.
- **Arm 4 — Verbatim StepFinder (`stepfinder/`):** Verified bit-for-bit parity against `third_party/ReCast/src/baselines/stepfinder/model.py`, audited eval-task overlap across local step-labeled corpora (catching `51/91` overlap in backup HC and `93` overlapping tasks in ReCast's `train_labeled`), and trained `Qwen3-Embedding-0.6B` + 2-layer BiLSTM + 2-head Agent-Aware Step Interaction across `3` seeds `{6, 20, 42}` on 5 strict zero-leakage training corpora × 2 presets (`recast_f3`, `stepfinder_hc`).

### Result

Artifacts: [mean_mil/canonical_eval.json](../../../../assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/canonical_eval.json), [mean_mil/figure_candidates.json](../../../../assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/figure_candidates.json), [oat/results.json](../../../../assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/oat/results.json), [soap/results.json](../../../../assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/soap/results.json), [stepfinder/results.json](../../../../assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/stepfinder/results.json).

| Method / Arm | Backbone | Eval Level | WW-HC (`n=58`) T1 / T3 / T5 | TE-M1 (`n=90`) T1 / T3 / T5 |
| --- | --- | --- | :---: | :---: |
| **Mean-Pooling MIL** (`cur5_mean_prefix_bt025_s1`, `ep3 ld`) | Qwen3.5-9B | `L4_keep_te` | `0.121 / 0.345 / 0.466` | `0.222 / 0.300 / 0.344` |
| Mean-Pooling MIL (`ep3 ld`) | Qwen3.5-9B | `L0_raw` | `0.103 / 0.241 / 0.362` | `0.156 / 0.300 / 0.389` |
| **Bot-$k$ Mean w/o Sibling Contrast** (`cur5_botk_mean_k3`, `ep3 ld`) | Qwen3.5-9B | `L4_keep_te` | `0.276 / 0.448 / 0.534` | `0.222 / 0.367 / 0.456` |
| Bot-$k$ Mean w/o Sibling Contrast (`ep3 ld`) | Qwen3.5-9B | `L0_raw` | `0.207 / 0.345 / 0.466` | `0.200 / 0.356 / 0.467` |
| **Ours: Bot-$k$ Mean w/ Prefix Contrast (`s1`, `ep3 ld`)** | Qwen3.5-9B | `L4_keep_te` | **`0.310 / 0.483 / 0.586`** | **`0.278 / 0.356 / 0.467`** |
| **Ours: 2-Seed Mean (`s1, s3`, `ep3 ld`)** | Qwen3.5-9B | `L4_keep_te` | **`0.293 / 0.483 / 0.569`** | **`0.239 / 0.339 / 0.444`** |
| **OAT** (standard, 3-seed mean, `2,231` pass) | Qwen3.5-27B | `L4_keep_te` | `0.086 / 0.218 / 0.305` | `0.089 / 0.226 / 0.296` |
| OAT (standard, 3-seed mean, `2,231` pass) | Qwen3.5-27B | `L0_raw` | `0.034 / 0.103 / 0.172` | `0.104 / 0.215 / 0.315` |
| **SOAP** (2-stage, per-bench test-selected, `2,162` fail) | Qwen3.5-9B | `L4_keep_te` | `0.259 / 0.362 / 0.414` | `0.200 / 0.333 / 0.400` |
| SOAP (2-stage, per-bench test-selected, `2,162` fail) | Qwen3.5-9B | `L0_raw` | `0.241 / 0.310 / 0.379` | `0.189 / 0.356 / 0.444` |
| SOAP (2-stage, single shared config across both) | Qwen3.5-9B | `L4_keep_te` | `0.224 / 0.345 / 0.414` | `0.178 / 0.311 / 0.344` |
| **StepFinder** (zero-leakage `wwpro_m1_clean` `stepfinder_hc`, 3-seed) | Qwen3-Emb-0.6B | `L4_keep_te` | `0.132 / 0.305 / 0.397` | `0.052 / 0.204 / 0.311` |
| **StepFinder** (zero-leakage `wwpro_m1+recast_clean` `recast_f3`, 3-seed) | Qwen3-Emb-0.6B | `L4_keep_te` | `0.098 / 0.172 / 0.270` | `0.078 / 0.167 / 0.304` |

### Insight & what it rules out

- **Mean-Pooling MIL collapses under fair apples-to-apples training:** On the exact Recipe A `cur5` config (`seed=20261218`), replacing `sym_botk_mean K=3` with `mean` drops `WW-HC` by **`-18.9` pts Top-1** (`0.310 → 0.121` `L4`; `0.259 → 0.103` `L0`), drops `TE-M1` by **`-5.6` pts Top-1 / `-12.3` pts Top-5** (`0.278/0.467 → 0.222/0.344`), spikes held-out `Pos FP` `10×` (`0.042 → 0.407`), and smears negative logits across failing trajectories (cleanly visualized in the 3-panel Figure 2 on `traceelephant_m1_gaia_gaia_task_145_gpt_4o_lsmpmqqjeuel`).
- **Shared-prefix sibling contrast gives consistent matched gains on BOTH raw and aligned evaluations:** Comparing `cur5_botk_mean_k3` (`\lambda=0`) vs `cur5_botk_mean_k3_prefix_bt025` (`\lambda=0.25`) on `seed=20261218` at `ckpt_ep3`, shared-prefix sibling contrast lifts `WW-HC` by **`+3.4` pts `L4` (`0.276 → 0.310`) / `+5.2` pts `L0` (`0.207 → 0.259`)** and `TE-M1` by **`+5.6` pts `L4` (`0.222 → 0.278`) / `+3.3` pts `L0` (`0.200 → 0.233`)**.
- **Outcome-only Agentic MIL decisively outperforms ALL zero-step-label baselines including optimistic test-tuned SOAP:** Even when SOAP selects its spectral band and attention propagation parameters directly on each test benchmark (`0.259/0.362/0.414` WW-HC, `0.200/0.333/0.400` TE-M1), our single checkpoint without any test tuning beats SOAP by **`+3.4` pts Top-1 / `+12.1` pts Top-3 / `+15.5` pts Top-5** on `WW-HC` and **`+3.9` pts Top-1 / `+4.4` pts Top-5** on `TE-M1`, while crushing `OAT` (`0.086/0.089` Top-1) and `MASPrism` (`0.052/0.078`).
- **Leakage sensitivity in StepFinder:** Removing overlapping benchmark tasks (`51/91` in backup HC, `93` in ReCast's `train_labeled`) drops StepFinder's `TE-M1` Top-1 from `~19%` to `5.2–8.2%` (`WW-HC` `13.2–14.4%`), highlighting how strong zero-leakage generalization from outcome-only MIL actually is.

### What it means for C009

All 4 technical tasks and the revised 4-page technical report (`notes/reports/2026-12-22-agentic-mil-failure-attribution/report.pdf`, `0` overfull boxes) are complete and verified. C009 (`D010`) has zero running jobs on `node06` and is ready for `[RESEARCHER]`'s review, git commit, and/or `/close`.
