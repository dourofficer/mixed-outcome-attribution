# Worklog: `m3_agentic_lora`

Run:      Train M3 Soft-Min MIL LoRA (Qwen3.5-9B bf16) for 2 epochs on 1,840 Option A non-GAIA agentic traces and score ep1 + ep2 on 4 OOD benchmarks (Top-1 / Top-3 / Top-5)
Command:  sbatch scripts/experiments/c006_agentic_m3_pilot/m3_agentic_lora/submit_rtxa6kq.sbatch
Needs:    2× RTX A6000 48 GB (RTXA6Kq, node08), 2h53m (Slurm job 1139134, exit 0)
Writes:   assets/experiments/c006_agentic_m3_pilot/m3_agentic_lora/
Smoke:    passed, 8 train + 16 eval traces (16k train / 32k eval), 3.5 min, 2× RTXA6Kq (job 1139124)
Resume:   yes
Decides:  Whether direct outcome-only M3 localizes multi-agent failures OOD and which failure modes dominate

## Result

- **Artifacts:** [results.json](../../../../assets/experiments/c006_agentic_m3_pilot/m3_agentic_lora/results.json), [summary.md](../../../../assets/experiments/c006_agentic_m3_pilot/m3_agentic_lora/summary.md), [slurm_1139134.out](../../../../assets/experiments/c006_agentic_m3_pilot/m3_agentic_lora/slurm_1139134.out)
- **Training:** Epoch 1 `loss=0.7056`, `raw_bce=0.6983`, `acc=0.590` (`81.6m`); Epoch 2 `loss=0.5994`, `raw_bce=0.5883`, `acc=0.686` (`82.1m`). Scoring `248` traces × `2` epochs took `~9m` total (`~270s` per epoch across 2 GPUs).

### OOD Top-1 / Top-3 / Top-5 Accuracy

| Epoch | Readout | Who&When HC (`n=58`) | TraceElephant GAIA (`n=74`) | TraceElephant AB (`n=16`) | MP-Bench maj≥2 (`n=88`) | MP-Bench union (`n=100`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| *Random* | *uniform* | `0.046 / 0.138 / 0.217` | `0.055 / 0.164 / 0.273` | `0.031 / 0.093 / 0.155` | `0.198 / 0.471 / 0.641` | `0.451 / 0.762 / 0.881` |
| `ep1` | `prob_drop` | `0.017 / 0.190 / 0.224` | **`0.108`** `/ 0.176 / 0.257` | `0.000 / 0.000 / 0.188` | `0.182 / 0.511 / 0.693` | `0.470 / 0.760 / 0.920` |
| `ep1` | `first_error_post` | `0.017 / 0.103 / 0.241` | `0.068 / 0.122 / 0.243` | `0.000 / 0.000 / 0.062` | `0.102 / 0.250 / 0.409` | `0.170 / 0.470 / 0.680` |
| `ep1` | `neg_logit` | **`0.138`** `/ 0.190 / 0.293` | `0.054 / 0.135 / 0.176` | `0.000 / 0.062 / 0.250` | **`0.250 / 0.534 / 0.739`** | **`0.550 / 0.830 / 0.930`** |
| `ep2` | `prob_drop` | `0.034 /` **`0.224`** `/ 0.259` | `0.068 / 0.162 / 0.284` | `0.000 / 0.000 / 0.062` | `0.216 / 0.489 / 0.659` | `0.470 / 0.780 / 0.920` |
| `ep2` | `first_error_post` | `0.017 / 0.086 / 0.224` | `0.068 / 0.108 / 0.297` | `0.000 / 0.000 / 0.000` | `0.125 / 0.261 / 0.443` | `0.250 / 0.510 / 0.720` |
| `ep2` | `neg_logit` | `0.034 / 0.207 / 0.293` | `0.054 / 0.108 / 0.203` | `0.000 / 0.062 / 0.250` | `0.182 / 0.477 / 0.625` | `0.530 / 0.790 / 0.880` |

## Diagnostics & What Worked vs. What Broke

1. **Overall signal is weak (modestly above random on Who&When / MP-Bench, near-random on TraceElephant):** Best single readout is `ep1 neg_logit` on Who&When (`0.138 / 0.190 / 0.293` vs `0.046 / 0.138 / 0.217` random) and MP-Bench (`maj>=2`: `0.250 / 0.534 / 0.739` vs `0.198 / 0.471 / 0.641`; `union`: `0.550 / 0.830 / 0.930` vs `0.451 / 0.762 / 0.881`).
2. **Smoking gun #1 — Flat/uncalibrated step logits (`z ≈ 0`) break `first_error_post` and weaken `prob_drop`:** Unlike C005 math `M3` (`z_first/mid/last = +4.39 / +0.33 / -5.46`, train BCE `0.22`), here 2 epochs of outcome training only reached train BCE `0.588` (`acc 0.686`), leaving OOD step logits near zero (`+0.01 / +0.29 / -0.59` on Who&When; `+0.05 / +0.33 / +0.89` on TraceElephant GAIA). Because `p_t ≈ 0.5`, `first_error_post`'s cumulative product `prod_{u<t} p_u ~ 0.5^t` collapses onto step 1 (`rel_pos = 0.00–0.01` across Who&When and TraceElephant).
3. **Smoking gun #2 — Stark `Orchestrator` vs. `WebSurfer` split (visual + schema blindspot confirmed):** On `ep2`, `M3` beats random by 2.5–3.5× on text-only `Orchestrator` mistakes (`Who&When` `n=18`: `prob_drop 0.111 / 0.278 / 0.389`; `TraceElephant GAIA` `n=26`: `prob_drop 0.154 / 0.231 / 0.385`, `first_error_post 0.192 / 0.269 / 0.423`), while sitting at or below random on `WebSurfer` mistakes (`Who&When` `n=33`: `0.000 / 0.242 / 0.242`; `TraceElephant GAIA` `n=42`: `0.024 / 0.095 / 0.190`; `TraceElephant AB` `n=14`: `0.000 / 0.000 / 0.000`).
4. **Smoking gun #3 — `ep2` regressed vs `ep1` on Who&When & MP-Bench:** Lowering train BCE from `0.698 -> 0.588` on only `1,840` heterogeneous traces with noisy task-grouped `K=4` batches overfit training-domain surface cues rather than improving OOD step attribution.
5. **What this rules out:** Cold-start `M3` on `1,840` text-only non-GAIA trajectories with noisy `K=4` batches is NOT sufficient for strong zero-shot OOD agentic localization, especially on screenshot-driven `WebSurfer` steps.
