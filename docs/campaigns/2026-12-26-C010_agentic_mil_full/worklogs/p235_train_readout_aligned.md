# Worklog: `p235_train_readout_aligned` (Campaign C010, Train–Readout Alignment Pilot)

## Entry 1 — Captain `2/2` Completed (`30.6%` `TE-Cap` `sse2_z0`), Uncalibrated `Drop-MIL` Diagnosed, M1 `intpref` Running (`2026-12-31 13:38 SGT`)

### Run Cards

```text
Run:      P235 Captain Bounded-Depth Soft-Min (logit_cap=3.0) + Interior-Trimmed Prefix Contrast (H_int=min(M+, M--1), lambda_pref=0.75) +- Uncalibrated 1-Step Drop-MIL (2/2 completed)
Command:  ARM=<cap_arm> bash scripts/experiments/c010_agentic_mil_full/p235_train_readout_aligned/script.sh
Needs:    2x H100 (1x H100/arm on node06), ~6.2h per arm (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p235_train_readout_aligned/arms/cap_{intpref,drop_intpref}_cap_sm10/
Smoke:    passed, 5/5 CPU property tests (node21, 13.51s) + SMOKE=1 STAGE=all (node06, 56.11 GB Cap / 61.12 GB M1)
Resume:   yes, per-arm .done markers and half-epoch checkpointing
Decides:  Whether logit_cap=3.0 + H_int interior prefix contrast (lambda_pref=0.75) + 2-segment sse2 readouts improve WW-AG and TE-Cap over p234, and whether 1-step Drop-MIL helps

Run:      P235 Magentic-One Bounded-Depth Soft-Min (logit_cap=3.0) + Interior-Trimmed Prefix Contrast (lambda_pref=0.75) (live on node06 GPU 0)
Command:  ARM=m1_intpref_cap_sm10 bash scripts/experiments/c010_agentic_mil_full/p235_train_readout_aligned/script.sh
Needs:    1x H100 (node06 GPU 0), ~8.0h (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p235_train_readout_aligned/arms/m1_intpref_cap_sm10/
Smoke:    passed, SMOKE=1 STAGE=all (node06, 61.12 GB peak)
Resume:   yes, per-arm .done markers and half-epoch checkpointing
Decides:  Tests logit_cap=3.0 + Soft-Min(kappa=1.0) + H_int prefix contrast on 27-step M1 traces (live at ep1.0; m1_drop_intpref_cap_sm10 cancelled before start after Captain ruled out uncalibrated Drop-MIL)
```

### Results So Far (`assets/experiments/c010_agentic_mil_full/p235_train_readout_aligned/summary.md`, `results.json`)

- **`cap_intpref_cap_sm10` (`DONE`, Captain `7/7` evals):**
  - Eliminated late-step bias (`iml = -0.81` at `ep2.0`, `-0.85` at `ep2.5`, `-0.75` at `ep3.0`; `FailRel = 0.575–0.606`).
  - **`ep2.5`:** **`WW-AG = 29.4%` (`sse2_z0` & `sse2_p`, `29.8%` `recast124`)** and **`TE-Cap = 30.6%` (`sse2_z0`, `26/85` — first run crossing `30%` on fair `n=85` `TE-Cap`; `29.4%` `sse2_z`, `27.1%` `PD`)**.
  - **`ep3.0` (`val_auroc = 0.5942` peak):** **`WW-AG = 29.4%` (`FT05` & `sse2_p`, `28.6%` `sse2_z0`, `27.8%` `LD0`, `27.0%` `LD`)** and **`TE-Cap = 29.4%` (`sse2_z0`), `28.2%` (`PD` & `sse2_z`, new standard-readout campaign high)**.
- **`cap_drop_intpref_cap_sm10` (`DONE`, Captain `7/7` evals — RULED OUT):**
  - Trailed `cap_intpref_cap_sm10` at every checkpoint (`val_auroc = 0.5706` peak at `ep2.5`, `WW-AG 25.4% sse2_z0` / `26.2%` `@ep3.0`, `TE-Cap 24.7% sse2_p` / `22.4%` `@ep3.0`).
  - **Root-cause diagnosis:** `soft_prob_drop_score_1d` in `engine_p235.py` omitted prompt prior supervision $\mathrm{BCE}(z_0, y)$ and hardcoded `p_prev[0] = 1.0`, forcing `z0_mean` down to `-0.90` (`p_0 = 0.29` vs `+0.22` on `cap_intpref_cap_sm10`) while penalizing hard-prompt passing traces (`1.0 - p_1 ≈ 0.65`) and aligning to 1-step local drops (`p_{t-1} - p_t`) rather than 2-segment `sse2_p0` regime shifts.
- **`m1_intpref_cap_sm10` (`RUNNING` on GPU 0, `ep1.0` completed):** `val_auroc = 0.5749`, `WW-HC 15.5% sse2_z0` (`20.7%` `@ep0.5`), `TE-M1 14.4% sse2_z0` — consistent with $-\log M$ (`\log 27 = 3.30`) diluting `logit_cap = 3.0` + `Soft-Min (κ=1.0)` on long 27-step M1 trajectories (`S_sm > 0` even when 1–2 steps hit `-3.0`).
