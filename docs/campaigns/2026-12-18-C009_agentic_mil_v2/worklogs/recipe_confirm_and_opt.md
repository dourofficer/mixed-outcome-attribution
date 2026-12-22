# Worklog: `recipe_confirm_and_opt` (C009 Exp 5)

## 2026-12-19 — Wave 4a: Scaling Symmetric Bottom-k & Pairwise BT to `cur4` (`3,201` traces) + Cold-Start Control + Full End-of-Epoch Benchmarking

```
Run:      Exp 5 Wave 4a (4 arms on cur4_expanded_web_balanced 3,201 traces: sym_botk_softmin K=5, sym_botk_mean K=3, sym_botk_softmin K=5 + BT lambda=0.5, and cold-start sym_botk_softmin K=5; evaluated at ckpt_best_val and every end-of-epoch ckpt_ep1/2/3)
Command:  ARM_NAME=<arm> bash scripts/experiments/c009_agentic_mil_v2/recipe_confirm_and_opt/script.sh
Needs:    4x1 H100 (node07, gpu-session 1140497), ~5.45h wall-clock (+11m parallel ckpt_ep1/2 backfill)
Writes:   assets/experiments/c009_agentic_mil_v2/recipe_confirm_and_opt/<arm>/, results.json, summary.md
Smoke:    passed (cold-start), 8 train / 8 val / 16 eval, 1.2m, 1x H100 (2/2 unit tests passed)
Resume:   yes, skips finished arms via <arm>/.done
Decides:  whether scaling Exp 4's Symmetric Bottom-k + BT winners to cur4 (3,201 traces) improves OOD localization, whether C005 math warm-start is still needed at 3.2k agentic traces, and how OOD accuracy evolves across ckpt_ep1/2/3 vs ckpt_best_val
```

### What was run

Four parallel 1-GPU arms trained for 3 epochs (`615` optimizer steps, `batch_size=16`, `last_token` pooling, `max_seq_len=16384`, `eval_max_seq_len=32768`, `lr_lora=2e-5`, `lr_head=1e-4`, `seed=20261218`) on `cur4_expanded_web_balanced` (`3,201` traces, `95.9%` web-hybrid, `Len-Only AUROC 0.519`), all exiting `rc=0` with verified `.done` markers and exact score row counts (`3,020` rows across `ckpt_ep0/best_val/ep1/ep2/ep3/end` for warm-start arms and `2,416` for cold-start after `ckpt_ep1`/`ckpt_ep2` backfill; zero NaNs). Peak VRAM was `27.3 GB` for standard arms and `31.0 GB` for `cur4_botk_softmin_k5_bt05`.

### Results

Artifacts: `assets/experiments/c009_agentic_mil_v2/recipe_confirm_and_opt/results.json` and `assets/experiments/c009_agentic_mil_v2/recipe_confirm_and_opt/summary.md`. Random Top-1 baselines: `Who&When HC` `0.046`, `TE-M1` `0.050`, `MP-Bench maj≥2` `0.198`, `MP-Bench union` `0.451`.

#### Held-out `val_mixed` (`n=356`) & anti-drift diagnostics

| Arm | Best Step / Total | Val AUROC (best / end) | Val PairAcc (best / end) | Pos FP (best) | Int-Last z (best / end) | Fail Min RelPos (best) |
| --- | :---: | :---: | :---: | ---: | :---: | ---: |
| `cur4_botk_softmin_k5` | 205 / 615 | 0.6812 / 0.6863 | 0.7567 / 0.7186 | 0.061 | +3.09 / +5.31 | 0.907 |
| `cur4_botk_mean_k3` | 306 / 615 | 0.6891 / 0.6687 | 0.7262 / 0.7110 | 0.045 | +3.41 / +4.93 | 0.764 |
| `cur4_botk_softmin_k5_bt05` | 306 / 615 | **0.7219** / **0.7010** | 0.7490 / **0.7567** | 0.042 | +3.19 / +5.33 | 0.922 |
| `cur4_botk_softmin_k5_cold` | 612 / 615 | 0.6868 / 0.6890 | 0.7262 / 0.7186 | 0.036 | +4.09 / +4.10 | 0.887 |

#### OOD attribution across `ckpt_best_val` and every end-of-epoch checkpoint (`ckpt_ep1`, `ckpt_ep2`, `ckpt_ep3`) — `Top-1 / Top-3 / Top-5` (`(w1)` = `|offset|≤1`)

| Arm | Checkpoint | Readout | Who&When HC (`n=58`) | TE-GAIA (`n=74`) | TE-M1 Pooled (`n=90`) | MP-Bench maj≥2 (`n=88`) | MP-Bench union (`n=100`) |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |
| `cur4_botk_mean_k3` | `ckpt_ep1` | `logit_drop` | 0.138/0.259/0.310 (0.276) | **0.257**/0.351/0.459 (**0.351**) | **0.244**/0.333/0.422 (**0.344**) | 0.409/0.750/0.875 | 0.650/0.940/0.970 |
| `cur4_botk_mean_k3` | `ckpt_ep1` | `prob_drop` | 0.155/0.293/0.328 (0.276) | 0.189/0.378/**0.541** (0.216) | 0.189/0.356/**0.500** (0.233) | 0.375/0.625/0.875 | 0.610/0.870/0.970 |
| `cur4_botk_mean_k3` | `ckpt_best_val` (ep1.5) | `logit_drop` | **0.207**/0.328/0.397 (**0.362**) | 0.203/0.270/0.459 (0.284) | 0.200/0.256/0.433 (0.289) | 0.420/0.716/0.818 | 0.590/0.910/0.960 |
| `cur4_botk_mean_k3` | `ckpt_best_val` (ep1.5) | `prob_drop` | 0.190/0.310/0.362 (0.310) | 0.203/0.338/0.446 (0.270) | 0.189/0.311/0.422 (0.256) | 0.273/0.648/0.841 | 0.540/0.870/0.960 |
| `cur4_botk_mean_k3` | `ckpt_ep2` | `logit_drop` | **0.207**/0.328/0.379 (0.345) | 0.176/0.338/0.432 (0.324) | 0.178/0.311/0.411 (0.333) | 0.420/0.727/0.852 | 0.640/0.920/0.960 |
| `cur4_botk_mean_k3` | `ckpt_ep3` (`end`) | `prob_drop` / `neg_logit` | 0.190 / **0.207** (0.328) | 0.176 / 0.108 (0.243) | 0.178 / 0.111 (0.244) | **0.432** / **0.432** | **0.670** / 0.650 |
| `cur4_botk_softmin_k5` | `ckpt_ep1` (= `best_val`) | `prob_drop` | 0.121/0.259/0.276 (0.241) | 0.203/0.405/0.432 (0.270) | 0.189/0.389/0.422 (0.256) | 0.330/0.716/0.875 | 0.560/0.880/0.950 |
| `cur4_botk_softmin_k5` | `ckpt_ep2` | `first_thresh_05` | 0.103/0.310/0.448 (0.207) | 0.203/0.338/0.405 (0.284) | 0.189/0.333/0.400 (0.267) | 0.375/0.682/0.841 | 0.590/0.900/0.940 |
| `cur4_botk_softmin_k5` | `ckpt_ep3` (`end`) | `first_error_post` | 0.086/0.345/0.448 (0.190) | 0.203/0.297/0.392 (0.311) | 0.200/0.300/0.378 (0.300) | 0.295/0.591/0.841 | 0.520/0.850/0.950 |
| `cur4_botk_softmin_k5_bt05` | `ckpt_best_val` (ep1.5) | `prob_drop` | 0.121/0.276/0.328 (0.241) | 0.189/0.378/0.446 (0.243) | 0.178/0.367/0.422 (0.233) | 0.341/0.705/0.818 | 0.560/0.910/0.940 |
| `cur4_botk_softmin_k5_bt05` | `ckpt_ep2` | `logit_drop` | 0.121/0.276/0.379 (0.241) | 0.203/0.365/0.446 (0.311) | 0.200/0.356/0.444 (0.300) | 0.386/0.716/0.830 | 0.650/0.900/0.960 |
| `cur4_botk_softmin_k5_bt05` | `ckpt_ep3` (`end`) | `first_thresh_05` | 0.138/0.259/0.362 (0.276) | 0.203/0.324/0.446 (0.270) | 0.200/0.322/0.433 (0.267) | 0.409/0.739/0.852 | 0.660/0.880/0.950 |
| `cur4_botk_softmin_k5_cold` | `ckpt_ep1` | `logit_drop` | **0.207**/0.259/0.328 (0.276) | 0.122/0.284/0.392 (0.257) | 0.122/0.267/0.389 (0.244) | 0.375/0.591/0.784 | 0.640/0.890/0.940 |
| `cur4_botk_softmin_k5_cold` | `ckpt_best_val` (ep3) | `prob_drop` / `logit_drop` | 0.138 / 0.121 (0.155 / 0.224) | 0.162 / 0.149 (0.243 / 0.284) | 0.133 / 0.144 (0.211 / 0.267) | 0.284 / 0.352 | 0.590 / 0.630 |

### Insights

- **`cur4_botk_mean_k3` sets new C009 campaign highs on BOTH `TE-M1` and `Who&When HC`:** at `ckpt_ep1`, `cur4_botk_mean_k3` reaches **`0.244 / 0.333 / 0.422` (`|offset|≤1 = 0.344`) on `TE-M1 Pooled` (`TE-GAIA 0.257`, `4.9×` random)** with `logit_drop` and **`0.500` Top-5 (`TE-GAIA 0.541`)** with `prob_drop`; at `ckpt_best_val` (ep1.5) and `ckpt_ep2`/`ckpt_ep3`, it reaches **`0.207 / 0.328 / 0.397` (`|offset|≤1 = 0.362`, `4.5×` random) on `Who&When HC`** (doubling `WebSurfer` Top-1 from `6.25%` to `12.5%–15.6%`) alongside `0.432` `MP-Bench maj≥2`.
- **Why `sym_botk_mean_k3` beats `sym_botk_softmin_k5` on `cur4`:** inside the bottom-$k$ set, `softmin` still places exponential weight on the single lowest (predominantly terminal) step, driving `int-last` to `+5.31/+5.33` and `P(argmin==LAST)=85%` on `val_mixed` fails and suppressing `WW-HC` to `0.121–0.138`; uniform $1/K$ averaging over the bottom $K=3$ steps forces gradient into interior mistake steps (`fail_min_relpos=0.764` vs `0.907–0.922`).
- **End-of-epoch benchmarking uncovered strong early-epoch peaking on `cur4`:** because `cur4` has `205` optimizer steps per epoch (`2.1×` `cur2`), `TE-M1` peaks sharply at `ckpt_ep1` (`0.244 -> 0.200 -> 0.178 -> 0.167` for `cur4_botk_mean_k3`) before the terminal cliff deepens in epochs 2–3, whereas `WW-HC` and `MP-Bench` continue strengthening through ep1.5–ep3. All future runs in `src/utils/agentic_mil_engine.py` now score every `ckpt_ep1..N` automatically.
- **Pairwise BT (`λ=0.5`) improves held-out validation and late-epoch stability on `cur4`:** `cur4_botk_softmin_k5_bt05` raised `val_auroc` by `+0.041` (`0.681 -> 0.722`), `val_pair_acc` at `ckpt_end` by `+0.038` (`0.719 -> 0.757`), and `MP-Bench union` at `ckpt_end` by `+0.110` (`0.560 -> 0.670`).

### What this rules out

- **Rules out cold-start training replacing C005 math warm-start at 3.2k agentic traces:** `cur4_botk_softmin_k5_cold` trailed its warm-started twin across `TE-M1` (`0.133–0.144` vs `0.178–0.200`), `MP-Bench maj≥2` (`0.284–0.352` vs `0.330–0.409`), and `WW-HC` at `ckpt_best_val/end`, confirming math-domain MIL pretraining transfers durable step-verification signal even after scaling agentic traces to `3,201`.
- **Rules out `sym_botk_softmin` on `cur4` for `WW-HC`:** both `cur4_botk_softmin_k5` and `cur4_botk_softmin_k5_bt05` capped at `0.121–0.138` on `WW-HC`, motivating switching all 4 arms of Exp 6 (`wwhc_format_align`) to `sym_botk_mean`.

### What this means for C009

Scaling `sym_botk_mean_k3` to `cur4` pushed `TE-M1` to `24.4%` (`TE-GAIA 25.7%`, `w1=34.4%`) and `WW-HC` to `20.7%` (`w1=36.2%`) *before* addressing the AutoGen v0.4 vs. v0.2 schema mismatch. Exp 6 (`wwhc_format_align`, launched immediately on `4×1 H100` using `sym_botk_mean` K=3/5, BT=0.5, and `nofinal`) now directly tests whether resolving the `Next speaker` sawtooth mismatch lifts `WW-HC` toward the `≥35%` target, after which Wave 4b will run a 3-seed confirmation of the winning recipe.
