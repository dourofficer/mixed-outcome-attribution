# Worklog: `cur4_botk_mean_refine` (C009 Exp 7, Stage B)

## 2026-12-20 — Stage B: Clean Zero-Filler `cur4` `sym_botk_mean` Refinement (`4×1 H100` on `node07`)

```
Run:      Exp 7 cur4_botk_mean_refine (Stage B: 4 controlled arms on frozen clean cur4 3,201 traces — k3_bt05, k5_bt05, k3_lr1e5, k3_nofinal; automatic ckpt_ep0/best_val/ep1/ep2/ep3/end scoring plus Stage-A same_role_drop, runmax_drop, and post-hoc noNS diagnostics)
Command:  ARM_NAME=<arm> bash scripts/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/script.sh
Needs:    4x1 H100 (node07 only, gpu-session 1140497), 5.5h-5.6h wall-clock
Writes:   assets/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/<arm>/, results.json, summary.md
Smoke:    passed, 8 train / 8 val / 16 eval, 1.2m, 1x H100 (2/2 unit tests passed)
Resume:   yes, skips finished arms via <arm>/.done
Decides:  locks winning (K, bt_weight, lr_lora, final_turn) on clean cur4 before Stage C cur5 scale-up
```

### What was run

Four parallel 1-GPU arms trained for 3 epochs (`615` optimizer steps, `batch_size=16`, `last_token`, `max_seq_len=16384`, `eval_max_seq_len=32768`, C005 math warm-start, `seed=20261218`) on frozen clean `cur4_expanded_web_balanced` (`3,201` traces): `cur4_botk_mean_k3_bt05` (`K=3`, `bt=0.5`), `cur4_botk_mean_k5_bt05` (`K=5`, `bt=0.5`), `cur4_botk_mean_k3_lr1e5` (`lr_lora=1e-5`, `lr_head=5e-5`), and `cur4_botk_mean_k3_nofinal` (`drop_final_answer_turn=True`). All 4 arms exited `rc=0` with verified `.done` markers and exact `3,624` score rows each (`6` checkpoints × `604` traces; zero NaNs). Peak VRAM: `27.3 GB` (`31.0 GB` for `bt05`).

### Results

Artifacts: `assets/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/results.json` and `assets/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/summary.md`.

#### Held-out `val_mixed` (`n=356`), Stage-A readouts, and OOD highlights vs. Wave 4a anchor (`cur4_botk_mean_k3`)

| Arm | Checkpoint | Val AUROC / PairAcc | `Int-Last z` | WW_raw (`logit` / `same_role`) | WW_noNS `logit` (`T5`) | TE-M1 (`prob` / `logit`, `T5`) | MP-Bench `maj≥2` (`logit` / `runmax`) | MP-Bench `union` |
| --- | --- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `cur4_botk_mean_k3` *(Exp 5 anchor)* | `ckpt_ep1` / `best_val` / `ep3` | `0.6891 / 0.7262` (`bv`) | `+3.41 / +5.61` | **`0.207`** / **`0.241`** (`bv`) | **`0.276` (`0.569`)** (`bv`) | `0.189` / **`0.244`** (`0.500` @ `ep1`) | `0.420` / **`0.545`** (`ep3`) | `0.670` |
| `cur4_botk_mean_k3_bt05` | `ckpt_ep1` / `best_val` / `ep3` | `0.6809 / 0.7300` (`bv`) | `+4.13 / +5.81` | `0.172` / `0.172` (`ep3`) | `0.207` (`0.362`) | **`0.211`** (`bv`) / `0.200` (`0.500`) | `0.466` (`ep1`) / `0.500` | `0.750` |
| `cur4_botk_mean_k5_bt05` | `ckpt_ep1` / `best_val` / `ep3` | `0.6818 / 0.7186` (`bv`) | `+3.75 / +6.29` | `0.138` / `0.138` (`ep1/3`) | `0.224` (`0.379`) | `0.178` / `0.189` (`0.456`) | `0.398` / `0.489` | **`0.770`** |
| `cur4_botk_mean_k3_lr1e5` | `ckpt_ep1` / `best_val` / `ep3` | `0.6714 /` **`0.7376`** (`bv`) | **`+3.11 / +3.14`** | `0.138` / `0.138` (`ep3`) | `0.224` (**`0.552`**) | `0.167` / `0.167` (`0.422`) | **`0.523`** (`ep1`, T5 **`0.932`**) / **`0.557`** | `0.630` |
| `cur4_botk_mean_k3_nofinal` | `ckpt_ep1` / `best_val` / `ep3` | `0.5339 / 0.5970` (`bv`) | **`+0.33 / +0.33`** | `0.190` / `0.172` (`bv/ep3`) | `0.224` (`0.500`) | `0.178` / `0.200` (`w1=0.344`) | `0.455` (`bv`) / `0.534` | `0.660` |

### Insights

- **Plain `sym_botk_mean_k3` (`bt=0`, `lr_lora=2e-5`, `drop_final=False`) remains the strongest overall clean `cur4` recipe:** it beat all 4 Stage B variations on `WW-HC` (`0.207` raw / `0.241` `same_role` / `0.276` `noNS` / `0.569` Top-5) and `TE-M1` `logit_drop` (`0.244` @ `ep1`).
- **Why full-bag Pairwise BT (`bt=0.5`) hurt `WW-HC` under `sym_botk_mean`:** both `k3_bt05` and `k5_bt05` sharpened the terminal cliff (`int-last = +5.81 / +6.29`), slashing `WW-HC noNS Top-5` from `0.569` to `0.345–0.379` while lifting `TE-M1 prob_drop` to a new high (`0.211 / 0.356 / 0.467`, `TE-AB 0.250`) and `MP-Bench union` to `0.750–0.770`. This directly motivates testing **prefix-horizon BT** (contrasting pass vs. fail siblings strictly over their shared prefix `0..min(T^+, T^-)-1` at gentle `λ=0.25`) in Stage C so late timeout tails cannot dominate the pair loss.
- **Gentler LR (`lr_lora=1e-5`) completely stabilized late-epoch drift and set two new `MP-Bench` highs:** `cur4_botk_mean_k3_lr1e5` kept `int-last` flat at `+3.11 -> +3.14` through epoch 3, hit **`0.523` `MP-Bench maj≥2` (`logit_drop`, new locked-readout high by `+3.4` pts, Top-5 `0.932`)** and **`0.557` (`runmax_drop`, new overall high)** at `ckpt_ep1`, and preserved `WW-HC noNS Top-5 = 0.552`, though `1e-5` was slightly under-trained for WW-HC/TE-M1 Top-1 in 3 epochs (motivating `1.5e-5` on the `+37%` larger `cur5` in Stage C).
- **Clean `cur4` `nofinal` avoided v0.2 `nofinal`'s WW-HC collapse:** `cur4_botk_mean_k3_nofinal` eliminated the terminal cliff (`int-last=+0.33`, `P(argmin==LAST)=8.0%` on val fails) while holding `WW-HC raw 0.190` (`noNS 0.224 / 0.500`), `TE-M1 0.200` (`w1=0.344`), and `MP-Bench maj≥2 0.455` (`runmax 0.534`).

### What this rules out

- **Rules out full-bag `bt=0.5` paired with `sym_botk_mean` for `WW-HC`:** despite helping `TE-M1 prob_drop` (`0.211`) and `MP-Bench union` (`0.770`), full-bag `bt=0.5` inflated `int-last` to `+5.8/+6.3` and cut `WW-HC` Top-5 by `-20` pts.
- **Rules out `lr_lora=1e-5` for 3 epochs on `cur4` for `WW-HC`/`TE-M1` Top-1:** while exceptional on `MP-Bench` (`0.523/0.557`), it lagged `2e-5` by `-5–8` pts on `WW-HC` and `TE-M1` Top-1.

### What this means for C009

Stage B cleanly locks `sym_botk_mean_k3` (`bt=0`, `lr_lora=2e-5`) as the `cur5` baseline for Stage C (`cur5_scale_and_anticascade`, `4,393` traces, `+37%` data, `len_only_auroc=0.5164`, `146` `FileSurfer`), alongside length-proportional Bottom-$k$ Mean ($k=\max(3, \lfloor 0.20\,T \rfloor)$), shared-prefix-horizon BT (`λ=0.25`), and `lr_lora=1.5e-5`.
