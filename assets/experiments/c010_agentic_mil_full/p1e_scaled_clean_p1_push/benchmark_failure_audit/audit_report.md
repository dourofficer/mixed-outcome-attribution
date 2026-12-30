# C010 Independent Benchmark Failure Mode Audit Report (359 Traces)

**Scope:** Full forensic audit across all 4 official C010 agentic benchmarks — **WW-HC (`n=58`)**, **WW-AG (`n=126` / `124` Recast)**, **TE-M1 (`n=90`)**, and **TE-Cap (`n=85`)** (`359` traces total) — combining deterministic raw-to-token provenance checks (**Audit A**), `Qwen3.5-27B` causal observability & taxonomy judging across all 359 traces on `node06` 4× H100 (`359/359` valid JSON, **Audit B**), and step-offset / C009-diff / GPU counterfactual forward passes on trained P1E-v2 checkpoints (**Audit C**).

---

## 1. Severity-Ranked Headline Verdict

### CRITICAL (Direct Standardization / Evaluation Bugs & High-Impact Modeling Flaws)

1. **`TE-M1` Progress-Ledger Erasure Bug (`unwrap_te_instruction_json` strips failure evidence on 40/90 = 44.4% of `gt` steps; Zero-Shot Fix = +5.6pp Top-1 / +11.1pp Within-1 on `m1_sm10`):**
   - In raw TraceElephant `TE-M1`, `40/90` ground-truth mistake steps are Orchestrator JSON progress-ledger turns containing `is_request_satisfied`, `is_in_loop`, `is_progress_being_made`, `next_speaker`, and `instruction_or_question.{reason, answer}`. Furthermore, **`37/90` (41.1%)** of `TE-M1` traces have `meta_gt_agent` = `WebSurfer`/`FileSurfer`/`Coder` because raw TraceElephant logs the Orchestrator ledger turn with `agent_name = next_speaker` and annotators labeled the step where the ledger reacts to the worker's CAPTCHA/page-load/OCR failure (e.g., `gaia_task_101` `gt_orig=8`, `assistant_bench_task_13` `gt_orig=6`, `assistant_bench_task_22` `gt_orig=27`).
   - `unwrap_te_instruction_json` in `src/utils/magentic_align.py` discards every ledger field except `instruction_or_question.answer`, erasing explicit failure diagnostics (`is_in_loop: true`, `is_progress_being_made: false`, reasons citing CAPTCHA/stalling) and leaving only a benign next-turn command.
   - **GPU Counterfactual Proof (Zero Retraining):** Simply restoring full `Updated Ledger:\n{JSON}` on `TE-M1` (`n_restored=1,217` across all 90 traces) jumps `m1_sm10@ep2.0` **`logit_drop` Top-1 from `13.3% -> 18.9%` (+5.6pp, +5 net hits: 9 miss→hit vs 4 hit→miss)**, **`Within-1` from `23.3% -> 34.4%` (+11.1pp)**, and **`prob_drop` Top-1 from `11.1% -> 16.7%` (+5.6pp)**; and jumps `m1_botk3@ep3.0` **`logit_drop` Top-1 from `12.2% -> 14.4%` (+2.2pp)** and `Within-1` from `20.0% -> 23.3%`.

2. **Causal Observability Horizon Bottleneck (`delayed_t_plus_1` = 32.6% of all traces, where causal MIL collapses 3×–9× to 9.4% Top-1):**
   - Across all 359 traces, `Qwen3.5-27B` classifies **`124 (34.5%)` as `intrinsic_at_t`**, **`117 (32.6%)` as `delayed_t_plus_1`**, and **`118 (32.9%)` as `needs_external_or_visual_or_gold`**.
   - On `intrinsic_at_t`, P1E-v2 already achieves **`29.8%` LD / `30.6%` FEP** overall (`37.5%` on WW-HC, `36.5%` LD / `38.5%` FEP on WW-AG).
   - On `delayed_t_plus_1`, strictly causal prefix scoring `z_t = f(x_{<=t})` **collapses to `9.4%` LD (`11/117`) / `11.1%` FEP (`13/117`) / `3.4%` secondary LD (`4/117`)** — specifically **`5.6%` on WW-AG (`2/36`)**, **`5.0%` on TE-Cap (`1/20`)**, and **`10.0%` / `2.5%` on TE-M1 (`4/40` / `1/40`)**.
   - Because causal encoders cannot see `steps[t+1]` when scoring `steps[t]`, they can only detect failure at the next turn (`+1` on WW-AG: **25 traces**, taking `{gt, gt+1}` from `25.4% -> 45.2%`; **`+2` on TE-Cap: 11–14 traces**, skipping over the `Select next speaker:` spacer to the next Expert turn!).

3. **`TE-Cap` Massive Role-Transition Sawtooth (`orch_minus_expert_z = +1.81 / +1.90`, 78% Bounce Rate, 0/15 = 0.0% on Orchestrator GT):**
   - On `TE-Cap`, `cap_sm10@ep3.0` assigns `Orchestrator` mean `z = +2.78` vs Expert means `-0.54` (`Verification_Expert`) to `+1.38` (`WebServing_Expert`), creating a **`+1.81` logit gap** (`+1.90` on `cap_sm05@ep2.5`).
   - Every `Orchestrator: Select next speaker: <Expert>` → `Expert` transition triggers an artificial `-2.0` to `-3.3` logit drop that snaps right back up on the next speaker-select turn (**`67.1%` LD / `77.7%` FEP bounce rate**).
   - Consequence: **`0/15` (0.0%) Top-1 on `Orchestrator` ground-truth steps** (`15/15` misses blame an `Expert`), and heavy false-positive concentration on late `Verification_Expert` turns (`mean z = -0.54` on `sm10`, `-2.04` on `sm05`).

4. **Severe Terminal-Synthesis Hijack & Train-vs-Eval Ending Mismatch (26.5% of ALL `LD` misses; 41.1% on `TE-M1`, 31.8% on `TE-Cap`):**
   - In M1 training (`prepared_4k_v23/m1`, `n=4,000`), **100.0% (`4,000/4,000`) of traces end on an `Orchestrator` final-answer turn**. In eval, **`50.0%` of `WW-HC` (`29/58`) and `75.6%` of `TE-M1` (`68/90`) end on a worker step (`WebSurfer`/`FileSurfer`/`Coder`)**, often due to mid-loop abort/crash/timeout rather than clean synthesis.
   - Combined with pure `full_sm10` / `full_botk3` MIL (where late steps carry the strongest outcome signal), `logit_drop` suffers massive terminal hijack on interior-GT traces: **`47.8%` on WW-AG (`44/92`)**, **`32.5%` on TE-M1 (`27/83`)**, and **`29.8%` on WW-HC (`14/47`)** — compared to only **`8.5%` (`4/47`)** for C009 `cur5_s1` on WW-HC (`34.5%` Top-1 vs P1E-v2's `25.9%`).

---

### MAJOR (Confirmed Standardization Drops & Calibration / Readout Asymmetries)

5. **`WW-HC` Trace `ww_hc_16` (`gt_orig = 15`) Completely Dropped by `is_wwhc_filler` (`gt_local = -1`, Unhittable):**
   - Raw `Hand-Crafted/16.json` labels `mistake_step = "15"`, whose raw entry is `{"role": "Orchestrator (thought)", "content": "Next speaker WebSurfer"}` (raw benchmark off-by-1 annotation pointing at the speaker-routing filler immediately after `history[14]`). Because `is_wwhc_filler` deletes it, `gt_orig=15` disappears from `orig_step_map`, capping `WW-HC` at `57/58` (`98.3%`).
   - Three additional `WW-HC` traces have raw-benchmark `gt_agent` vs `steps[gt_orig]` role mismatches: `ww_hc_20` (`Orchestrator (-> WebSurfer)` vs `WebSurfer`), `ww_hc_22` (`WebSurfer` vs `FileSurfer`), and `ww_hc_49` (`Assistant`/`Coder` vs `WebSurfer`).

6. **`WW-AG` Unhittable 2 Traces (`ww_ag_14`, `ww_ag_59`) Under `n=126` & 2 Empty Steps (`ww_ag_36`, `ww_ag_99`):**
   - `ww_ag_14` (`gt_orig=2`) and `ww_ag_59` (`gt_orig=1`) both have raw `gt_orig` on a `Computer_terminal` step, which `merge_computer_terminal_steps` merges into the preceding Expert step (`gt_local = None`). These are **the exact 2 Recast-excluded traces**, so evaluating `ww_ag_recast124` is clean (`124/124` preserved), while `ww_ag` (`n=126`) carries an unreachable `2/126` (`1.6%`) ceiling loss.
   - GPU counterfactual confirms `Computer_terminal` merging **genuinely helps** `WW-AG` (`cap_sm10@ep3.0` LD: `20.6% -> 25.4%`, FEP: `26.2% -> 29.4%`, MRR: `0.418 -> 0.466`), and trailing `TERMINATE` stripping adds `+0.8%` on LD/PD/FT05 (`MRR: 0.458 -> 0.466`).
   - Minor hygiene note: `ww_ag_36` (`local=4, orig=7`) and `ww_ag_99` (`local=4, orig=5`) became empty strings (`""`) after `TERMINATE` stripping (neither is `gt`).

7. **P1E-v2 vs C009 `cur5_s1` Calibration & Dynamic-Range Regression (`WW-HC` 25.9% vs 34.5%; `TE-M1` 13.3% vs 16.7%):**
   - `c009_cur5_s1` maintains high positive baseline logits on normal steps (`Orchestrator +2.95`, `WebSurfer +2.98`, `orch_minus_ws_z = -0.02` on `TE-M1`; sharp drops of `5–7` logits at error steps, e.g., `ww_hc_21` `+7.60 -> +1.98`, `ww_hc_40` `+6.75 -> +0.02`, `gaia_task_114` `+6.18 -> +0.60`), keeping WW-HC terminal hijack at just **`8.5%` (`4/47`)** vs **`29.8%` (`14/47`)** for `m1_botk3@ep3.0`.
   - `m1_sm10@ep2.0` suffers low baseline logits (`Orchestrator +0.71`, `WebSurfer +0.50`, `Coder -1.18`), causing `prob_drop` and `first_error_post` to misfire on **step 0** (`<=-3` early collapse on **`85.6%` (`77/90`)** of `TE-M1` under FEP!) because `p_0 = 1.0 -> sigmoid(z_0) ~ 0.5`.

---

### MINOR / VERIFIED NON-BUGS (Ruled Out by Audit A & Audit C)

8. **Step Truncation at 3072 / Sequence Limit 48k is NOT a Bottleneck:**
   - **0/359** traces hit prompt truncation (`>1024`) or `eval_max_seq_len=48000` dynamic shrink!
   - Only **22/359 (6.1%)** traces have ANY step clipped at `3072`, and only **2/359 (0.56%)** have `gt_local` clipped (`ww_ag_80` 4,028 toks; `te_cap` `assistantbench_task_0` 3,212 toks).
   - **GPU Counterfactual (`3072/48k -> 8192/65k`):** Net `logit_drop` delta across all 4 models/splits is **`0` on WW-HC**, **`0` on WW-AG**, **`0` on TE-Cap**, and **`-1` / `+1` on TE-M1** (`+1` on `cap_sm10` TE-Cap FEP). Relaxing step caps beyond 3072 does not recover misses.

9. **`TE-Cap` Eval Has ZERO Orchestrator `[Computer_terminal]:` Attachment Defects & `TE-M1` RapidOCR Coverage is Clean:**
   - Contrary to code-level suspicion, `eval_te_cap_v22.jsonl` has **`0` Orchestrator steps with `[Computer_terminal]:`**, **`0` `Select next speaker: Computer_terminal`**, and **`0` duplicate speaker-select turns** (`315` CT blocks all land on Experts).
   - `TE-M1` has `556` OCR blocks with `0` un-OCR'd `<Image>` tags or empty OCR at `gt ± 1`, and `0` unattached immediate env observations on `gt`.
   - `TE-M1` `fix_te_m1_eval_step1_role` (`29` traces re-tagged, `0` on `gt`) is nearly neutral (`+1` hit on `m1_sm10` LD, `-1` on `m1_botk3` LD).

---

### STRUCTURAL CEILINGS (Inherent Benchmark Properties)

10. **External World Knowledge / Visual Screenshot Layout / Gold-Hindsight Ceiling (`32.9%` = 118/359 traces):**
    - Highest on **`TE-Cap` (`42.4%`, 36/85)** and **`TE-M1` (`34.4%`, 31/90)**, lower on **`WW-AG` (`29.4%`, 37/126)** and **`WW-HC` (`24.1%`, 14/58)**.
    - Examples: UI affordances invisible in OCR (`ww_hc_11` expandable flavor tabs, `ww_hc_35` missing pass prices), unretrieved external facts (`te_m1` `assistant_bench_task_10` Ensembl Release 101 vs 102; `ww_ag_109` Chicago 16 E-W / 8 N-S blocks per mile vs assumed 20; `ww_ag_1` hidden Excel edge cases).
    - Note: Our models still score **`25.4%` (`30/118`)** on these (often catching ungrounded claims/hedging), so this is a **soft ceiling**, not a hard 0% wall.
11. **Multi-Fault Traces & Annotation Noise:**
    - `13.6%` (`49/359`) have multiple genuine errors (`20.7%` on `WW-HC`, `16.7%` on `TE-M1`), and `9.2%` (`33/359`) have `off_by_1_convention_arguable` (`16`) or `questionable_or_noisy` (`17`) gold labels — including `4` `TE-Cap` traces where `gt` lands on a 4-word `Select next speaker:` step (`gaia_task_109`, `gaia_task_11`, `gaia_task_22` cite the Expert's calculation/unit/PDF error in `gt_reason` while labeling the Orchestrator speaker-select step!).

---

## 2. Quantitative Tables Across All 4 Splits

### Table A — Audit A Integrity, Truncation & Train-vs-Eval Alignment (`n=359`)

| Split | N | GT Lost | GT Role Mismatch | Any Step >3072 | GT >3072 | GT±1 >3072 | Shrink >48k | Max Toks | Train vs Eval Last-Step Role |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ww_hc` | 58 | 1 (`ww_hc_16`) | 3 | 2 | 0 | 0 / 0 | 0 | 43,322 | Train 100% Orch vs Eval 47% Orch / 50% WS |
| `ww_ag` | 126 (124) | 2 (`14`,`59`) | 1 (`ww_ag_15`) | 4 | 1 (`ww_ag_80`) | 2 / 2 | 0 | 14,819 | Train 100% Expert vs Eval 100% Expert |
| `te_m1` | 90 | 0 | **37** (ledger) | 11 | 0 | 2 / 0 | 0 | 22,456 | Train 100% Orch vs Eval **24% Orch / 76% Worker** |
| `te_cap` | 85 | 0 | 0 | 5 | 1 (`ab_0`) | 0 / 0 | 0 | 31,450 | Train 100% Orch vs Eval 100% Orch |

### Table B1 — Audit B `Qwen3.5-27B` Causal Observability Horizon & Hit Rates (`359/359 parse_ok`)

| Split | N | `intrinsic_at_t` (N / % / LD Hit) | `delayed_t_plus_1` (N / % / LD Hit) | `needs_ext_vis_gold` (N / % / LD Hit) | Multi-Error % | Noisy/Arguable GT |
| --- | ---: | --- | --- | --- | ---: | ---: |
| `ww_hc` | 58 | 24 (41.4%) — **37.5%** | 20 (34.5%) — **20.0%** | 14 (24.1%) — 14.3% | 20.7% | 4 (6.9%) |
| `ww_ag` (`recast124`) | 124 | 52 (41.9%) — **36.5%** | 36 (29.0%) — **5.6%** | 36 (29.0%) — 30.6% | 8.9% | 5 (4.0%) |
| `te_m1` | 90 | 19 (21.1%) — **15.8%** | 40 (44.4%) — **10.0%** (sm10: **2.5%**) | 31 (34.4%) — 16.1% | 16.7% | 11 (12.2%) |
| `te_cap` | 85 | 29 (34.1%) — **20.7%** | 20 (23.5%) — **5.0%** (sm05: **0.0%**) | 36 (42.4%) — 33.3% | 11.8% | 12 (14.1%) |
| **ALL** | **359** | **124 (34.5%) — 29.8%** | **117 (32.6%) — 9.4%** | **118 (32.9%) — 25.4%** | **13.6%** | **33 (9.2%)** |

### Table B2 — Audit B Root-Cause Failure Taxonomy & Primary `LD` Hit Rate (`ALL`, `n=359`)

| Root-Cause Category | Count | % of 359 | Primary `LD` Top-1 | Weakest Splits |
| --- | ---: | ---: | ---: | --- |
| `hallucination_or_premature_answer` | 124 | 34.5% | **34.7%** (43/124) | `te_m1` 21.1% (4/19) |
| `web_search_or_nav` | 89 | 24.8% | **10.1%** (9/89) | `te_m1` **4.2%** (1/24), `te_cap` **9.7%** (3/31), `ww_ag` **0.0%** (0/7) |
| `code_or_terminal_bug` | 52 | 14.5% | **17.3%** (9/52) | `ww_ag` 16.2% (6/37), `te_cap` **0.0%** (0/4), `ww_hc` **0.0%** (0/2) |
| `orchestrator_plan_or_delegation` | 38 | 10.6% | **13.2%** (5/38) | `te_m1` **0.0%** (0/12), `ww_hc` 18.2% (2/11) |
| `math_or_logic_error` | 23 | 6.4% | **39.1%** (9/23) | `ww_hc` 0/1 |
| `visual_ocr_ui` | 14 | 3.9% | **7.1%** (1/14) | `te_m1` **0.0%** (0/9), `ww_ag` **0.0%** (0/2) |
| `file_pdf_table_parse` | 11 | 3.1% | **9.1%** (1/11) | `te_cap` **0.0%** (0/3), `ww_hc` **0.0%** (0/2) |
| `loop_or_stagnation` | 7 | 1.9% | **14.3%** (1/7) | `te_m1` 0/2, `ww_hc` 0/1 |

### Table B3 — Audit B Primary `LD` vs `FEP` Miss-Mode Breakdown (`n=359`)

| Split | Readout | Hit | Off-by-1/2 Conv | Terminal Hijack | Valid Alt Fault | Genuine Blindness |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ww_hc` (`m1_botk3@3.0`) | `LD` / `FEP` | 15 (25.9%) / 15 | 9 (15.5%) / 6 | **10 (17.2%)** / 1 | 2 (3.4%) / 4 | 22 (37.9%) / 32 |
| `ww_ag` (`cap_sm10@3.0`) | `LD` / `FEP` | 32 (25.4%) / 37 | **50 (39.7%)** / 36 | **21 (16.7%)** / 5 | 7 (5.6%) / 4 | 16 (12.7%) / 44 |
| `te_m1` (`m1_botk3@3.0`) | `LD` / `FEP` | 12 (13.3%) / 8 | 16 (17.8%) / 20 | **37 (41.1%)** / 3 | 2 (2.2%) / 5 | 23 (25.6%) / 54 |
| `te_cap` (`cap_sm10@3.0`) | `LD` / `FEP` | 19 (22.4%) / 21 | **22 (25.9%)** / 28 | **27 (31.8%)** / 8 | 4 (4.7%) / 8 | 13 (15.3%) / 20 |
| **ALL** | **`LD` / `FEP`** | **78 (21.7%) / 81** | **97 (27.0%) / 90** | **95 (26.5%) / 17** | **15 (4.2%) / 21** | **74 (20.6%) / 150** |

### Table C1 — Audit C Exact Signed Offset Histograms (`pred_sc - gt_sc`, `logit_drop`) & Shift Upper Bounds

| Split | Model | Top-1 | Shift -1 | {gt, gt+1} | Within-1 | <=-3 | -2 | -1 | 0 | +1 | +2 | >=+3 | Term Hijack (`>=T-2`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ww_hc` | `m1_botk3@3.0` | 25.9% | 3.5% | 29.3% | 31.0% | 15 | 0 | 1 | 15 | 2 | 1 | 23 | 14/47 (29.8%) |
| `ww_hc` | `m1_sm10@2.0` | 22.4% | 1.7% | 24.1% | 25.9% | 13 | 0 | 1 | 13 | 1 | 6 | 23 | 11/47 (23.4%) |
| `ww_hc` | **`c009_cur5_s1`** | **34.5%** | 5.2% | 39.7% | **43.1%** | 16 | 0 | 2 | 20 | 3 | 2 | 14 | **4/47 (8.5%)** |
| `te_m1` | `m1_botk3@3.0` | 13.3% | 6.7% | 20.0% | 21.1% | 18 | 2 | 1 | 12 | 6 | 2 | **49** | 27/83 (32.5%) |
| `te_m1` | `m1_sm10@2.0` | 13.3% | 6.7% | 20.0% | 23.3% | 18 | 3 | 3 | 12 | 6 | 3 | **45** | 21/83 (25.3%) |
| `te_m1` | **`c009_cur5_s1`** | **16.7%** | 6.7% | 23.3% | **26.7%** | 21 | 3 | 3 | 15 | 6 | 1 | 41 | **16/83 (19.3%)** |
| `ww_ag_124` | `cap_sm10@3.0` | 25.8% | **22.6%** | **46.0%** | **54.8%** | 7 | 8 | 11 | 32 | **25** | 17 | 24 | **44/92 (47.8%)** |
| `ww_ag_124` | `cap_sm10@3.0 (FEP)` | **29.8%** | 16.1% | 37.1% | **55.6%** | 30 | 15 | **23** | 37 | 9 | 7 | 3 | 10/92 (10.9%) |
| `te_cap` | `cap_sm10@3.0` | 22.4% | 1.2% | 23.5% | 29.4% | 1 | 2 | 5 | 19 | 1 | **11** | **46** | 6/81 (7.4%) |
| `te_cap` | `cap_sm10@3.0 (FT05)` | **27.1%** | 2.4% | 29.4% | 35.3% | 3 | 4 | 5 | 23 | 2 | **14** | 34 | 2/81 (2.5%) |

### Table C2 — Audit C GPU Counterfactual Forward Passes (`node06` 4× H100)

| Counterfactual | Checkpoint | Split | Metric | Baseline | Counterfactual | Net Delta |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **TE-M1 Full Ledger Retention** | `m1_sm10@ep2.0` | `te_m1` | `LD` Top-1 / W1 | 13.3% / 23.3% | **18.9% / 34.4%** | **+5.6pp (+5 hits) / +11.1pp** |
| **TE-M1 Full Ledger Retention** | `m1_sm10@ep2.0` | `te_m1` | `PD` Top-1 / W1 | 11.1% / 16.7% | **16.7% / 26.7%** | **+5.6pp (+5 hits) / +10.0pp** |
| **TE-M1 Full Ledger Retention** | `m1_botk3@ep3.0` | `te_m1` | `LD` Top-1 / W1 | 12.2% / 20.0% | **14.4% / 23.3%** | **+2.2pp (+2 hits) / +3.3pp** |
| Truncation `3072 -> 8192` | `m1_sm10` / `m1_botk3` | `ww_hc` | `LD` Top-1 | 22.4% / 27.6% | 22.4% / 27.6% | `0` / `0` |
| Truncation `3072 -> 8192` | `m1_sm10` / `m1_botk3` | `te_m1` | `LD` Top-1 | 13.3% / 12.2% | 12.2% / 13.3% | `-1` / `+1` |
| Truncation `3072 -> 8192` | `cap_sm10` / `cap_sm05` | `ww_ag` | `LD` / `FEP` | 25.4% / 29.4% | 25.4% / 29.4% | `0` / `0` |
| Truncation `3072 -> 8192` | `cap_sm10` / `cap_sm05` | `te_cap` | `LD` / `FEP` | 21.2% / 25.9% | 21.2% / **27.1%** | `0` / `+1` |
| `WW-AG` Merge & Term | `cap_sm10@ep3.0` | `ww_ag` | `LD` / `FEP` | Unmerged: 20.6% / 26.2% | Merged V2.2: **25.4% / 29.4%** | **+4.8pp / +3.2pp** |
| `TE-Cap` Orch-CT Reattach | `cap_sm10` / `cap_sm05` | `te_cap` | `LD` / `FEP` | 21.2% / 25.9% | 21.2% / 25.9% | `0` (`0` defects found) |

### Table C3 — P1E-v2 vs C009 `cur5_s1` Head-to-Head (`logit_drop` & `prob_drop`)

- **`WW-HC` (`c009_cur5_s1` vs `m1_botk3@ep3.0`):** `z_t` Pearson `r = 0.62` (approx); `LD` Top-1 `34.5%` vs `25.9%` (`c009_only` dominated by early `WebSurfer` step 4 hits like `ww_hc_21`, `ww_hc_52`, `ww_hc_56` and `Orchestrator` `ww_hc_24`, `ww_hc_42`, where `c009` has sharp drops from `+6.0..+7.6` down to `+0.0..+2.0` while `m1_botk3` drifts late to terminal hijack).
- **`TE-M1` (`c009_cur5_s1` vs `m1_botk3@ep3.0`):** `z_t` Pearson `r = 0.5864`; `LD` contingency: `both_hit=8, c009_only=7, p1e_only=4, both_miss=71` (`16.7%` vs `13.3%`). `c009` wins on early/clean drops (`gaia_task_114`, `gaia_task_124`, `gaia_task_153`, `gaia_task_156`); `m1_sm10` loses on `prob_drop`/`FEP` because its low baseline `z` causes step-0 collapse (`gaia_task_104`, `gaia_task_124`, `gaia_task_153`, `gaia_task_76`, `gaia_task_94` all predicted `step 0`).

---

## 3. Concrete Trace Exemplars Grounding Every Major Finding

1. **`TE-M1` Progress-Ledger Erasure (`gaia_task_101`, `assistant_bench_task_13`, `gaia_task_124`, `gaia_task_75`):**
   - `magentic-runs-gaia__gaia_task_101_gpt_4o_4dukklab6hjl` (`gt_orig=8`, `meta_gt_agent=WebSurfer`, `gt_reason="Encountered a CAPTCHA and was unable to solve it."`): `std 7` holds the ScienceDirect `[Just a moment...]` CAPTCHA screenshot; raw `step_records[8]` is the Orchestrator ledger JSON (`agent_name="WebSurfer"`) declaring failure due to CAPTCHA. Unwrapping strips `is_in_loop` / `is_progress_being_made` / `reason`.
   - `magentic-runs-assistant-bench__assistant_bench_task_13_gpt_4o_nolj1o8x5jsq` (`gt_orig=6`): Dropped ledger explicitly says `"is_in_loop": true` & `"is_progress_being_made": false` ("Attempts to enter search terms have not moved past the Zillow homepage"), while kept text is only *"Check if Zillow's search functionality supports queries for Prince Edward Island..."*.
   - `gaia_task_124`, `gaia_task_155`, `gaia_task_2`, `gaia_task_75`, `gaia_task_94`, `assistant_bench_task_9`: ALL flipped **Miss → Hit** under `te_m1_full_ledger_retention` on `m1_sm10@ep2.0`!
2. **Causal `delayed_t_plus_1` Failure (`ww_ag_112`, `ww_ag_122`, `ww_hc_13`, `te_cap` `gaia_task_0`):**
   - `ww_ag_112` (`gt_local=2`, `pred_local=3` `+1` miss): Step 2 writes placeholder API code; Step 3 reacts to the `404`/`KeyError`.
   - `ww_ag_122` (`gt_local=3`, `pred_local=4` `+1` miss): Step 3 calls undefined `perform_web_search`; Step 4 hits `NameError` reaction.
   - `captain-runs-gaia__gaia_task_0_gpt-4o_898a9espvjvi` (`gt_orig=10`, `pred_ld=18`): Step 10 runs PDF text extraction; the broken word fragments (`"recommenda"`, `"tions"`) only surface at Step 12 (2 steps later, past `Step 11: Select next speaker`), and `cap_sm10` hijacks onto `Step 18: Verification_Expert`!
3. **`WW-HC` Dropped GT & `TE-Cap` Speaker-Select Label Noise:**
   - `ww_hc_16` (`gt_orig=15`): Raw `history[15]` is literally `"Next speaker WebSurfer"`, stripped by `is_wwhc_filler` (`gt_local = -1`).
   - `captain-runs-gaia__gaia_task_109_gpt-4o_0g5okd53v1ws` (`gt_orig=2`): `steps[2]` is `"Select next speaker: DataVerification_Expert"`, yet `gt_reason` describes the metro station miscount from `steps[1]` (`pred_ld=1`, `-1` miss!). Same pattern on `gaia_task_11` (`gt=3`) and `gaia_task_22` (`gt=4`).
4. **`TE-Cap` Orchestrator-vs-Expert Sawtooth (`gaia_task_101`, `gaia_task_104`, `gaia_task_117`):**
   - `captain-runs-gaia__gaia_task_101_gpt-4o_0ggbb0dbj5p6` (`gt_orig=1` `Orchestrator`, `pred_ld=4` `Verification_Expert`): Because `Orchestrator` sits `+1.81` logits above Experts (`+3.33` above `Verification_Expert`), the model never flags `Orchestrator` delegation (`0/15` across all `TE-Cap`!).

---

## 4. Concrete Actionable Recommendations Before/During Pillars 2–5

1. **FIX `TE-M1` Standardization Immediately (Pillar 2 Data/Eval Upgrade — Highest-ROI Zero-Training Fix):**
   - Stop discarding `is_request_satisfied`, `is_in_loop`, `is_progress_being_made`, `next_speaker`, and `instruction_or_question.reason` in `unwrap_te_instruction_json`! Render `TE-M1` progress-ledger steps in unified `Updated Ledger:\n{JSON}` format (matching `ww_hc_view` in training!) so `WW-HC` and `TE-M1` share ONE unified ledger representation AND `TE-M1` keeps all 40/90 gold failure diagnostics (`+5.6pp` Top-1 / `+11.1pp` Within-1 zero-shot even before retraining!).
2. **Design Pillar 2/3 Architecture Explicitly for Bidirectional / Future-Conditioned Attribution (`delayed_t_plus_1` = 32.6% of all benchmarks!):**
   - Strictly causal prefix scoring `z_t = f(x_{<=t})` hits a hard physics wall on `delayed_t_plus_1` (`9.4%` Top-1 vs `29.8%` on `intrinsic_at_t`).
   - **Action:** Prioritize **bidirectional / full-trace-conditioned step scoring** (Pillar 2/3: e.g., backward-looking cross-attention / 2nd-pass hindsight scorer or lookahead-aware MIL / contrastive credit assignment that sees `x_{1..T}` when scoring step `t`) — that directly unlocks the `32.6%` `delayed_t_plus_1` slice (`44.4%` of `TE-M1`, `29.0%` of `WW-AG`, `34.5%` of `WW-HC`, `23.5%` of `TE-Cap`)!
3. **Eliminate Role-Baseline Sawtooth & Terminal-Synthesis Hijack (Pillar 2 Loss & Augmentation):**
   - **Role-debiased / within-role contrast or speaker-select masking (`TE-Cap`):** Stop letting `Select next speaker: <Expert>` inflate `Orchestrator` `z_t` by `+1.81` logits over Experts (`78%` bounce rate, `0/15` Orchestrator GT). Either mask/exclude trivial speaker-select turns from MIL pooling (or train with role-centered / pass-variance-regularized MIL + per-prefix `L_prefix` calibration like C009!).
   - **Train-vs-eval ending symmetry (`M1`):** Randomly truncate or drop trailing Orchestrator final-answer wrap-up turns during M1 training (matching `eval_ww_hc` 50% and `eval_te_m1` 76% worker-ending traces!) and restore interior supervision / `L_prefix` + `pass_var` calibration so baseline `z_t` stays high and positive (`+2..+4`) like C009 `cur5_s1` (cutting WW-HC terminal hijack from `29.8%` back down toward `8.5%`!).
4. **Targeted Eval Hygiene Fixes (Transparent Reporting):**
   - Keep reporting `ww_ag_recast124` alongside `ww_ag (126)` (since `14` and `59` are merged `Computer_terminal` GTs); document `ww_hc_16` (`gt_orig=15` is raw `"Next speaker WebSurfer"` filler dropped by `is_wwhc_filler`, capping `ww_hc` at `57/58`); drop/prevent empty post-TERMINATE steps (`ww_ag_36`, `ww_ag_99`).
   - Do **NOT** waste compute raising `obs_max_tokens` / `reason_max_tokens` above `3072` — GPU counterfactuals proved `3072 -> 8192` yields `~0` net gain.
