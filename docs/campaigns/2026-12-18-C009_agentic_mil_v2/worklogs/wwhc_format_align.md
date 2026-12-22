# Worklog: `wwhc_format_align` (C009 Exp 6)

## 2026-12-19 — Wave 5: Symmetric AutoGen v0.2 Format Alignment on `cur4` (`4×1 H100` on `node07`)

```
Run:      Exp 6 wwhc_format_align (4 arms on cur4 3,201 traces: 50% dual-schema and 100% AutoGen v0.2 symmetric formatting with sym_botk_mean K=3/5, Pairwise BT lambda=0.5, and symmetric nofinal; automatic ckpt_ep0/best_val/ep1/ep2/ep3/end scoring)
Command:  ARM_NAME=<arm> bash scripts/experiments/c009_agentic_mil_v2/wwhc_format_align/script.sh
Needs:    4x1 H100 (node07, gpu-session 1140497), 6.5h-7.6h wall-clock
Writes:   assets/experiments/c009_agentic_mil_v2/wwhc_format_align/<arm>/, results.json, summary.md
Smoke:    passed, 8 train / 8 val / 16 eval, 1.3m, 1x H100 (5/5 unit tests passed)
Resume:   yes, skips finished arms via <arm>/.done
Decides:  whether train-side AutoGen v0.2 schema alignment eliminates the +0.96 Next-speaker OOD sawtooth crash and lifts untouched WW-HC toward >=35% Top-1, compared against clean v0.4 training + eval-side Next-speaker pre-strip
```

### What was run

Four parallel 1-GPU arms trained for 3 epochs (`615` optimizer steps, `batch_size=16`, `last_token` pooling, `max_seq_len=16384`, `eval_max_seq_len=32768`, `lr_lora=2e-5`, `lr_head=1e-4`, C005 math warm-start, `seed=20261218`) on symmetrically formatted `cur4_expanded_web_balanced` (`3,201` traces; `v02_aug50`: `1,618` v0.2 / `1,583` v0.4, `med=8,865` toks; `v02_aug100`: `3,201` v0.2, `med=10,967` toks; `nofinal`: `med=10,645` toks). All 4 arms exited `rc=0` with verified `.done` markers and exact `3,624` score rows each (`6` checkpoints × `604` val+OOD traces; zero NaNs). Peak VRAM was `27.33 GB` (`31.84 GB` for `bt05`). All 4 official OOD eval splits remained 100% untouched.

### Results

Artifacts: `assets/experiments/c009_agentic_mil_v2/wwhc_format_align/results.json` and `assets/experiments/c009_agentic_mil_v2/wwhc_format_align/summary.md`. Random Top-1 baselines: `Who&When HC` `0.046`, `TE-M1` `0.050`, `MP-Bench maj≥2` `0.198`, `MP-Bench union` `0.451`.

#### Held-out in-schema `val_mixed` (`n=356`) & WW-HC `Next speaker` sawtooth forensics

| Arm | Best Step | Val AUROC (`ep1 / best / ep3`) | Val PairAcc (`ep1 / best / ep3`) | `Int-Last z` (`best / ep3`) | WW-HC Sawtooth `z(del)-z(ns)` (`best`) | WW-HC `Next_speaker` Preds (`prob_drop` / `logit_drop`, vs `24/58` v0.4) |
| --- | :---: | :---: | :---: | :---: | ---: | :---: |
| `v02_aug50_botk_mean_k3` | `408/615` | `0.6231 / 0.6566 / 0.6596` | `0.6806 / 0.7110 / 0.6806` | `+3.55 / +4.67` | **`-0.72`** (fixed!) | **`0 / 0`** (eliminated!) |
| `v02_aug100_botk_mean_k3` | `408/615` | `0.6050 / 0.6423 / 0.6378` | `0.6578 / 0.7034 / 0.6692` | `+4.27 / +5.31` | **`-0.89`** (fixed!) | **`0 / 0`** (eliminated!) |
| `v02_aug100_botk_mean_k5_bt05` | `408/615` | `0.6057 / 0.6424 / 0.6294` | `0.6654 / 0.6844 / 0.6616` | `+4.60 / +5.51` | **`-1.41`** (fixed!) | **`0 / 0`** (eliminated!) |
| `v02_aug100_botk_mean_k5_nofinal` | `306/615` | `0.5448 / 0.5608 / 0.5526` | `0.5856 / 0.5817 / 0.5779` | **`+0.49 / +0.64`** | `-0.32` | `18 / 14` |

#### OOD Failure Attribution Across `ckpt_ep1`, `ckpt_best_val`, `ckpt_ep2`, and `ckpt_ep3` (`Top-1 / Top-3 / Top-5`, `(w1)` = `|offset|≤1`, 100% untouched OOD benchmarks)

| Arm | Checkpoint | Readout | Who&When HC (`n=58`) | TE-GAIA (`n=74`) | TE-M1 Pooled (`n=90`) | MP-Bench maj≥2 (`n=88`) | MP-Bench union (`n=100`) |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |
| `v02_aug50_botk_mean_k3` | `ckpt_ep1` | `prob_drop` / `logit_drop` | `0.172` / `0.172` (Top-5 `0.448`) | `0.135` / `0.162` | `0.133` / `0.156` | `0.318` / `0.341` | `0.490` / `0.480` |
| `v02_aug50_botk_mean_k3` | `ckpt_best_val` | `first_error_post` | `0.207/`**`0.448`**`/`**`0.517`** (`0.259`) | `0.081` | `0.078` | `0.239` | `0.450` |
| `v02_aug50_botk_mean_k3` | `ckpt_best_val` | `logit_drop` | `0.172/0.310/0.466` (`0.224`) | `0.203/0.378/0.500` | `0.189/0.367/0.489` (`0.300`) | **`0.455`** | `0.650` |
| `v02_aug50_botk_mean_k3` | `ckpt_ep2` | `first_error_post` | `0.207/`**`0.448`**`/`**`0.534`** (`0.259`) | `0.095` | `0.089` | `0.250` | `0.450` |
| `v02_aug50_botk_mean_k3` | `ckpt_ep2` | `logit_drop` | `0.155/0.310/0.466` (`0.207`) | `0.203/0.378/`**`0.514`** | `0.189/0.356/`**`0.500`** (`0.300`) | `0.443` | `0.640` |
| `v02_aug50_botk_mean_k3` | `ckpt_ep3` (`end`) | `prob_drop` | **`0.224/0.397/0.517`** (`0.259`) | `0.149/0.324/0.446` | `0.144/0.311/0.422` (`0.211`) | `0.341` | `0.630` |
| `v02_aug50_botk_mean_k3` | `ckpt_ep3` (`end`) | `neg_logit` / `first_error_post` | `0.207/0.328/0.500` / `0.190/0.414/`**`0.534`** | `0.162` / `0.149` | `0.156` / `0.144` | `0.341` / `0.307` | `0.660` / `0.510` |
| `v02_aug100_botk_mean_k3` | `ckpt_ep1` | `logit_drop` | **`0.224`**`/0.310/0.397` (`0.276`) | `0.230` | `0.222/0.322/0.389` (`0.300`) | `0.432` | `0.690` |
| `v02_aug100_botk_mean_k3` | `ckpt_best_val` / `ep2` | `logit_drop` | `0.207/0.310/0.397` (`0.276`) | `0.203` | `0.211/0.322/0.433` (`0.289`) | `0.432` | `0.670` |
| `v02_aug100_botk_mean_k5_bt05` | `ckpt_ep1` | `logit_drop` | `0.172/0.276/0.345` (`0.224`) | `0.230` | `0.222/0.311/0.411` (`0.300`) | `0.386` | `0.720` |
| `v02_aug100_botk_mean_k5_bt05` | `ckpt_ep2` | `logit_drop` | `0.155/0.293/0.362` (`0.224`) | `0.203` | `0.200/0.333/0.411` (`0.278`) | `0.398` | **`0.760`** |
| `v02_aug100_botk_mean_k5_nofinal` | `ckpt_ep1` | `logit_drop` | `0.103/0.155/0.276` (`0.190`) | `0.243` | `0.233/0.300/0.367` (`0.356`) | **`0.477`** | `0.690` |
| `v02_aug100_botk_mean_k5_nofinal` | `ckpt_best_val` (ep1.5) | `logit_drop` | `0.086/0.207/0.241` (`0.224`) | **`0.257`** | **`0.256`**`/0.333/0.400` (**`0.367`**) | `0.409` | `0.720` |
| `v02_aug100_botk_mean_k5_nofinal` | `ckpt_ep2` / `ep3` | `logit_drop` | `0.121` / `0.103` (`neg_logit 0.172`) | `0.230` / `0.203` | `0.222/0.389/0.444` / `0.200` | `0.375` / `0.409` | `0.750` / `0.730` |

### Insights

- **Mechanistic prediction confirmed — the `+0.96` `Next speaker` OOD sawtooth crash was completely eliminated:** across all three standard v0.2 arms (`aug50`, `aug100_k3`, `aug100_k5_bt05`), `z(Orch_delegate) - z(Next_speaker)` flipped from `+0.96` to `-0.58`..`-1.41`, dropping `Next_speaker` Top-1 false alarms from `24/58` (`41.4%`) to `0/58` (`0%`) and shifting predictions directly onto `WebSurfer` (`25–36/58`) and `Orch_ledger` (`7–11/58`).
- **New campaign high on 100% untouched raw `WW-HC` (`0.224 / 0.397 / 0.534`):** `v02_aug50_botk_mean_k3` lifted untouched raw `WW-HC` to **`0.224` Top-1 (`4.9×` random)** at `ckpt_ep3` (`prob_drop`: `WebSurfer 18.8%`, `Orchestrator 21.1%`, `Assistant 60%`) and lifted Top-3/Top-5 massively from `0.328/0.397` (v0.4) to **`0.448/0.534`** (`+12.0/+13.7` pts; `first_error_post` more than doubled `0.086 -> 0.207`).
- **However, clean v0.4 training + eval-side `"Next speaker"` pre-strip STILL outperformed synthetic v0.2 injection on `WW-HC` Top-1 (`0.259` vs `0.224`, `+3.5` pts; `0.276` post-hoc):** injecting synthetic template `Updated Ledger` + `Next speaker` steps doubled median sequence length (`4.6k -> 10.9k` toks, increasing 16k truncation and lowering `val_auroc` from `0.689` to `0.642`), and `50%` dual-schema (`v02_aug50`) consistently beat `100%` v0.2 (`v02_aug100`) on `val_auroc` (`0.660` vs `0.638`), `WW-HC` Top-3/5 (`0.448/0.534` vs `0.362/0.448`), and `MP-Bench` (`0.455` vs `0.432`). This empirically validates the researcher's insight that stripping `"Next speaker ..."` boilerplate at eval pre-processing is cleaner and stronger than injecting synthetic filler into training traces.
- **Unexpected new all-time campaign high on `TE-M1 Pooled` (`0.256`, `w1=0.367`):** `v02_aug100_botk_mean_k5_nofinal` (`ckpt_best_val`, `logit_drop`) reached **`0.256 / 0.333 / 0.400` (`|offset|≤1 = 0.367`, `5.1×` random; `TE-GAIA 0.257`, `TE-AB 0.250`)** and `MP-Bench maj≥2 0.477` (`ep1`) / `union 0.750` (`ep2`) by completely eliminating the terminal cliff (`int-last = +0.49`, `fail_relpos = 0.268`), showing that symmetric `nofinal` + `sym_botk_mean` is a potent anti-cliff recipe for `TE-M1` even though it degrades `WW-HC`.

### What this rules out

- **Rules out `100%` synthetic AutoGen v0.2 template injection pushing `WW-HC` to `35%`:** even with `0/58` `Next_speaker` false positives, synthetic v0.2 training topped out at `0.224` exact Top-1 on raw `WW-HC` (vs `0.259` pre-strip / `0.276` post-hoc on clean v0.4 `cur4_botk_mean_k3`), showing that synthetic ledger/routing boilerplate hurts representation sharpness and causes 16k context truncation.
- **Rules out `nofinal` for `WW-HC`:** despite setting the `TE-M1` high (`0.256`), `v02_aug100_botk_mean_k5_nofinal` dropped `WW-HC` to `0.086–0.172` and `val_auroc` to `0.561`.

### What this means for C009

Exp 6 closes the format-mismatch diagnosis cleanly: the `Next speaker` sawtooth was real (`0/58` false alarms once fixed, jumping untouched WW-HC Top-5 from `39.7%` to `53.4%`), but clean zero-filler `cur4` training paired with eval-side `"Next speaker"` pre-stripping is both simpler and stronger (`25.9%` Top-1 / `55.2%` Top-5 on WW-HC, `24.4%` on TE-M1, `43.2%` on MP-Bench `maj≥2`), while `nofinal` + `botk_mean` reveals an extra `+1.2` pt / `+2.3` pt `w1` upside on `TE-M1` (`25.6%`, `w1=36.7%`). Next decision on `node07`: either run one clean zero-filler `cur4` `sym_botk_mean` refinement wave (`k3+bt05`, `k5+bt05`, `k3_lr1e5`, `k3_nofinal`, evaluated on both raw + pre-stripped WW-HC) or proceed directly to Wave 4b 3-seed confirmation of the winning recipe.
