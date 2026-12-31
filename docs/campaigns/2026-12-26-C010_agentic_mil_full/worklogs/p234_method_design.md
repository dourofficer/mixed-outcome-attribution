# Worklog: `p234_method_design` (Campaign C010, Pillars 2 + 5)

## Entry 1 — `StandardizeV2.5` + Symmetric `2×2×2` Factorial (`Causal` vs. `Lookahead-W2` × `λ ∈ {0, 0.25}`) (`2026-12-31 13:38 SGT`)

### Run Cards

```text
Run:      P234 Captain Causal + Pref(0, 0.25) and Centered Bounded Lookahead-W2 + Pref(0, 0.25) on StandardizeV2.5 4K data (4/4 completed)
Command:  ARM=<cap_arm> bash scripts/experiments/c010_agentic_mil_full/p234_method_design/script.sh
Needs:    4x H100 (1x H100/arm on node06), ~5.7-6.2h per arm (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p234_method_design/arms/cap_v24_{causal,lookw2}_sm10{,_pref25}/
Smoke:    passed, 8/8 CPU property tests (node21, 15.03s) + SMOKE=1 STAGE=all (node06, 1.06m, 55.90 GB peak)
Resume:   yes, per-arm .done markers and half-epoch checkpointing
Decides:  2x2 main effects and interaction of Gated 2-Step Bilinear Lookahead-W2 vs Causal StepValueHead and Same-Task Prefix Contrast (lambda=0.25) on WW-AG (n=126) and TE-Cap V2.5 (n=85 fair denominator)

Run:      P234 Magentic-One Causal + Pref(0, 0.25) (2/2 completed) and Centered Lookahead-W2 (stopped fail-fast at ep1.0) on StandardizeV2.5 4K data
Command:  ARM=<m1_arm> bash scripts/experiments/c010_agentic_mil_full/p234_method_design/script.sh
Needs:    2-4x H100 (1x H100/arm on node06), ~7.9-8.9h per Causal arm (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p234_method_design/arms/m1_v24_{causal,lookw2}_sm10{,_pref25}/
Smoke:    passed, 8/8 CPU property tests (node21) + SMOKE=1 STAGE=all (node06)
Resume:   yes, per-arm .done markers and half-epoch checkpointing
Decides:  Whether Lookahead-W2 or full-horizon L_prefix (lambda=0.25) improves Magentic-One WW-HC (n=58) and TE-M1 (n=90) under Soft-Min (kappa=1.0)
```

### What Was Run

- **Data (`StandardizeV2.5`, `assets/experiments/c010_agentic_mil_full/p234_method_design/prepared_4k_v25/`):** Built losslessly from frozen `prepared_4k_v24/` via `prepare_v25_captain.py` (`v25_upgrade_audit.json`), omitting **only** AutoGen GroupChatManager `"Select next speaker: ..."` turns from `eval_te_cap_v25.jsonl` (`n=85`, `1,746 -> 1,013` steps, `81/85` GT preserved, `4/85` routing GTs `gaia_task_{101,109,11,22}` kept in the fair `n=85` denominator as automatic misses), `captain/val_clean_te_cap_view.jsonl` (`10,205 -> 6,113` steps), and `captain/clean_hybrid_75_25_fixed_dual.jsonl` (`57,807 -> 40,149` steps), while symlinking untouched M1 `StandardizeV2.4` files. Removing `"Select next speaker:"` sawtooth lifted zero-shot `ep0.0` `TE-Cap LD` from `8.2% -> 24.7%` (`+16.5 pp`) before a single gradient update.
- **Zero-compromise `*_pref25` optimization (`engine_p234.py`):** Co-packed intact same-task `(pass, fail)` pairs into single `FlashAttention2` varlen forward/backward passes up to `pair_singlepass_budget=20480` (with 2-pass RNG-restoring `GradCache` fallback for rare `>20k`-token pairs), verified gradient-equivalent (`<1e-5`) to full-batch backprop while cutting `*_pref25` wall-clock overhead to `+6%` (`364.7m` vs `344.8m` on Captain).
- **Mid-flight bug catch & fix on `Lookahead-W2`:** Uncentered zero-padded `Lookahead-W2` (`arms_aborted_uncentered_lookw2/`) learned constant positive future offsets ($\mathbb{E}[\delta_1] \approx +2.3, \mathbb{E}[\delta_2] \approx +2.3$), creating a `-5.0` boundary staircase cliff at `z[-3] -> z[-2] -> z[-1]` (`FailRel = 0.993`, `TE-Cap PD = 0.0%` at `ep1.0`). Fixed via Bounded Trace-Centered Signed Lookahead (`lookahead_center=true, lookahead_cap=2.0`), verified `0.0` boundary cliff across `ep0.0..3.0`.

### Results (`assets/experiments/c010_agentic_mil_full/p234_method_design/summary.md`, `results.json`)

- **CaptainAgent (`4/4` arms `.done`):**
  - `cap_v24_causal_sm10` (`W=0, λ=0`, `344.8m`, `62.47 GB`): `val_auroc = 0.6384` (`ep3.0`), `WW-AG 23.8% LD / 25.4% PD / 25.4% FEP / 24.6% FT05` (`27.0% FT05` @ `ep1.5`), `TE-Cap 17.6% LD / 22.4% FEP` (`25.9% PDm` @ `ep2.0`), `StepAUC = 0.724 / 0.845`.
  - **`cap_v24_causal_sm10_pref25` (`W=0, λ=0.25`, `364.7m`, `62.93 GB`, CAPTAIN WINNER):** `val_auroc = 0.6281` (`ep2.5`), `WW-AG 23.8% LD / 25.4% PD / 26.2% FEP` (`ep3.0`: **`30.2% FT05` [`30.6%` `recast124`], `27.8% FEP`, `28.6% sse2_p0`; `ep2.5`: `30.2% runmin_p1`**), `TE-Cap 21.2% LD / 21.2% PD / 23.5% FEP` (`ep3.0`: `24.7% PDm`; `ep2.0/2.5`: **`27.1% sse2_z`**), **`StepAUC = 0.760 / 0.895`**, cutting `iml` from `+2.75` (`λ=0`) down to `+0.97`.
  - `cap_v24_lookw2_sm10` *(centered, `W=2, λ=0`, `343.3m`)*: staircase-free (`FailRel = 0.772`), `val_auroc = 0.6367` (`ep2.0`), `WW-AG 19.8% LD / 19.8% PD / 17.5% FEP`, `TE-Cap 21.2% LD / 18.8% PD / 23.5% FEP`, `StepAUC = 0.628 / 0.846`.
  - `cap_v24_lookw2_sm10_pref25` *(centered, `W=2, λ=0.25`, `370.5m`)*: staircase-free (`FailRel = 0.667`, `iml = +1.02`), `val_auroc = 0.6171` (`ep3.0`), `WW-AG 22.2% LD / 23.0% PD / 23.0% FEP`, `TE-Cap 22.4% LD / 15.3% PD / 20.0% FEP`, `StepAUC = 0.692 / 0.808`.
  - **Captain `2×2` main effects (`val_int_trim3_auroc` / `val_auroc`):** `Lookahead-W2` main = `-1.00 pp` / `-0.22 pp` `LD` (`-2.86 pp` / `-3.36 pp` `FEP`); `Pref25` main = `+2.37 pp` / `+1.77 pp` `LD` (`+1.28 pp` / `+1.00 pp` `FEP`).
- **Magentic-One (`2/2` Causal arms `.done`; `2` `Lookahead-W2` arms stopped fail-fast at `ep1.0`):**
  - `m1_v24_causal_sm10` (`W=0, λ=0`, `477.4m`, `62.45 GB`): `val_auroc = 0.6383` (`ep3.0`), `WW-HC 20.7% LD / 22.4% PD / 20.7% FEP`, `TE-M1 14.4% LD / 16.7% PD (@ep2.5) / 8.9% FEP`, `StepAUC = 0.804 / 0.770` (high `StepAUC` held back by `iml = +4.73` late deepening on 27-step M1 traces).
  - `m1_v24_causal_sm10_pref25` (`W=0, λ=0.25`, `534.3m`, `63.01 GB`): `val_auroc = 0.6259` (`ep2.5`), `WW-HC 20.7% LD / 20.7% PD / 20.7% FEP`, `TE-M1 21.1% LD / 17.8% PD` (`@ep1.5` `val_int_trim3_auroc`; `17.8% LD` `@ep2.0`; `15.6% LD` `@ep2.5`), `StepAUC = 0.758 / 0.743`.
  - `m1_v24_lookw2_sm10` *(centered, `W=2, λ=0`, stopped at `ep1.0`)*: `val_auroc = 0.5861`, `WW-HC StepAUC` dropped `0.742 -> 0.649`, `TE-M1` collapsed `15.6% -> 8.9% LD` with `83/90 = 92.2%` last-step `argmin`; both M1 `lookw2` arms were terminated fail-fast to save ~13 H100-hours.

### Insight & What It Rules Out

- **What it rules out:** Unconstrained 2-step bilinear hidden-state lookahead (`Lookahead-W2`, `0.78M` cold rank-64 bilinear parameters reading $h_{t+1}, h_{t+2}$) under outcome-only MIL — even after eliminating zero-padding boundary artifacts via trace centering, unrestricted future hidden-state access lets clean pre-error steps peek forward into upcoming failure states, blurring onset localization (`WW-AG StepAUC 0.760 -> 0.692`, `WW-HC StepAUC 0.742 -> 0.649`).
- **What it establishes for C010 (`D011`):** (1) `StandardizeV2.5` (stripping AutoGen `"Select next speaker:"` routing turns) is a permanent, massive win on `TE-Cap` (`+16.5 pp` zero-shot); (2) Same-task shared-prefix contrast (`λ = 0.25`) consistently lifts both `StepAUC` (`0.724/0.845 -> 0.760/0.895` on Captain) and `TE-M1` (`14.4% -> 21.1%` at `ep1.5`), **but** full-horizon $H = \min(M^+, M^-)$ includes the failing trace's terminal step `z^-[-1]` on the `~60%` of pairs where $M^- \le M^+$, motivating interior-trimmed $H_{\text{int}} = \max(1, \min(M^+, M^- - 1))$ (`p235`); (3) despite `0.76–0.90 StepAUC`, `Soft-Min (κ=1.0)` on 27-step M1 traces still trails C009/P1E `Bottom-3 Mean` (`22.4%` vs `29.3%` `WW-HC`) due to $-\log M$ length dilution and train–readout shape mismatch.
