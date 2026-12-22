# error_profile_v2 — Fidelity Report (`trajectories-v2` root release vs. 4 Magentic-One benchmarks)

**Dataset evaluated:** `assets/experiments/export_v2/trajectories-v2/data/train-00000-of-00001.parquet` (`11,092` root trajectories across `2,958` non-GAIA/non-AssistantBench tasks; `1,299` verified genuine-error fails, `5,868` passes, `787` mixed tasks / `1,838` pairs, `732` strict mixed / `1,678` strict pairs).

## 1. Marker-Frequency Comparison

| Cohort | N | Med steps | tracebacks | no_code_blocks | captcha_denied | assume_estimate | stalled_replanning | loop_admissions | click_stuck | max_rounds_timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_fails_kept` | 1,299 | 42.0 | 36.9% | 21.2% | 18.5% | 66.1% | 26.3% | 2.3% | 26.0% | 50.0% |
| `v2_passes_kept` | 5,868 | 9.0 | 18.9% | 14.7% | 5.9% | 49.1% | 4.9% | 1.6% | 9.3% | 6.8% |
| `v1.2_fails_clean` | 1,117 | 32.0 | 48.2% | 32.6% | 15.8% | 61.7% | 30.3% | 2.6% | 25.2% | 42.6% |
| `who_and_when_hc` | 58 | 32.5 | 46.6% | 0.0% | 5.2% | 29.3% | 43.1% | 62.1% | 5.2% | 46.6% |
| `traceelephant_m1_gaia` | 74 | 24.5 | 1.4% | 0.0% | 12.2% | 25.7% | 43.2% | 54.1% | 9.5% | 31.1% |
| `traceelephant_m1_ab` | 17 | 38.0 | 0.0% | 0.0% | 5.9% | 47.1% | 52.9% | 82.4% | 17.6% | 47.1% |
| `mp_bench_m1_gaia` | 112 | 23.5 | 33.9% | 13.4% | 8.9% | 48.2% | 51.8% | 1.8% | 25.9% | 39.3% |

Key contrasts:

- **Strong pass-vs-fail separation in `v2`:** genuine fails are much longer (`42.0` vs `9.0` median steps) and carry sharp enrichment in `stalled_replanning` (`26.3%` vs `4.9%`, `5.4×`), `captcha_denied` (`18.5%` vs `5.9%`, `3.1×`), `click_stuck` (`26.0%` vs `9.3%`, `2.8×`), and `tracebacks` (`36.9%` vs `18.9%`, `2.0×`).
- **Close alignment with `MP-Bench MagenticOne_GAIA`:** `v2_fails_kept` closely tracks MP-Bench on `tracebacks` (`36.9%` vs `33.9%`), `click_stuck` (`26.0%` vs `25.9%`), `no_code_blocks` (`21.2%` vs `13.4%`), and outward-message `loop_admissions` (`2.3%` vs `1.8%`; Who&When and TraceElephant log raw orchestrator JSON progress ledgers directly in step text, explaining their `54–82%` `is_in_loop` hits).
- **Web-heavy shift vs `v1.2`:** median fail length increased from `32.0` to `42.0` steps, `no_code_blocks` dropped from `32.6%` to `21.2%`, and `max_rounds_timeout` is `50.0%` (concentrated in `dsqa` `70.3%`, `taskcraft` `65.3%`, `webwalkerqa` `55.4%`, vs `0–18%` on `math`/`dabench`/`fanoutqa`/`frames`), flagged via `fail_timeout` so MIL training can cap timeout share cleanly.

## 2. Stratified 30-Trace Reading & 8-Category Taxonomy

All 30 stratified fails drawn prior to the final formatting fix (`assets/experiments/error_profile_v2/sample_30_readable.md`, seed `20261218`) were read end-to-end against gold answers and trace evidence (assistant-read audit):

- **Pre-fix grader catch (FIXED before release):** `2/30` sampled fails (`dabench/219/k1`, `dabench/178/k2`) were exact numeric matches differing only in trailing zeros inside comma-separated field lists (`9.00` vs `9.0`, `0.0, 1.0` vs `0.00, 1.00`). Auditing the full corpus found `9/85` kept `dabench` fails with this exact artifact (`dabench/178` ×7, `dabench/219` ×2); adding exact-float list detection to `export_v2`'s `near_miss` drop removed all 9 from `keep_fail`, raising empirical genuine-fail precision on the remaining 28 sampled traces to **`28/28` (`100%`)**.
- **8-category failure breakdown across the 28 genuine fails:**
  1. **Web navigation / UI interaction & PDF handling (`10/28`, `35.7%`):** `[03]` IUCN search bar not clearing, `[06]` BiggestUSCities year-button misclick + WebSurfer error, `[09]` Serious Eats slow scroll + back-nav error, `[10]` PDF viewer `"Nothing to summarize"`, `[11]` StatsWales radio unresponsive + ONS download dir mismatch, `[14]` slow QS ranking scroll hitting budget, `[22]` Pew search query concatenation + misclick, `[23]` Wayback Machine click error + CDX timeout, `[29]` MRS hidden roster, `[30]` VLDB click stuck + insecure form error.
  2. **Wrong search premise / wrong entity retrieval (`6/28`, `21.4%`):** `[07]` searched Tipperary North instead of Wicklow, `[12]` 404 on guessed exoplanet.eu URL leading to wrong WASP-47 c mass, `[16]` wrong 5th Barcelona scorer from blog, `[18]` guessed Cognac instead of Le Creusot, `[20]` wrong Hatfield predecessor Kitchin, `[24]` rationalized Backlinko's "Noplace" as fictional wordplay.
  3. **Orchestrator tool-routing / `No code blocks found` protocol failure (`4/28` primary, `14.3%`; also secondary cascade in `[06]`, `[30]`):** `[05]` wrong WB indicator + 5 prose calls to `ComputerTerminal`, `[25]` 10+ prose calls to `ComputerTerminal` + missing `PyPDF2`, `[27]` prose curl calls after Rovio PDF failure, `[28]` repeated empty-snippet scraping scripts on CIIE.
  4. **Code / data-filtering logic error (`2/28`, `7.1%`):** `[04]` CCAMLR CSV filter bug returning empty list accepted uncritically, `[21]` math formulation error (`50800` vs `49896`).
  5. **Table / evidence misreading or final synthesis contradiction (`2/28`, `7.1%`):** `[08]` misread Table 3 male cat peak on PMC (`17–18` vs `14–15`), `[19]` stop reason states `20 - 15 = 5 years` yet final answer writes `14 years`.
  6. **Skipped verification / parametric overconfidence (`2/28`, `7.1%`):** `[15]` 0-round memory answer on US presidents, `[17]` rationalized Defenders riddle to `Iron Fist` (`8`) despite retrieving `Namor` (`5`).
  7. **Access restriction / anti-bot / HTTP 403 block (`1/28` primary, `3.6%`; secondary in `[08]`, `[17]`):** `[13]` SEC EDGAR HTTP 403 + `[+]` toggle stuck leading to fabricated 5th company.
  8. **Live-web drift / temporal staleness (`1/28`, `3.6%`):** `[26]` Shaoyu Yuan rolled off Page 1 of The Conversation's Culture topic by 2026-12-12 (sibling solved via author profile).

## 3. Coverage & Residual Gaps vs. Target Benchmarks

- **Well covered by `trajectories-v2`:** web navigation & click/scroll traps, PDF extraction failures, anti-bot/403 blocks, wrong-entity multi-hop retrieval, orchestrator-to-terminal routing loops, code/CSV filtering bugs, table misreading, and budget-exhaustion fabrication (`1,149` non-math web/multi-hop/table genuine fails across `703` mixed web tasks).
- **Under-covered (backbone gap):** GPT-4o-2024 traces in Who&When / TraceElephant / MP-Bench exhibit higher `stalled_replanning` (`43–53%` vs `26.3%` in `v2`), while Qwen3.5-27B fabricates confident answers more readily when hitting budget (`assume_estimate` `66.1%` vs `26–48%`). Also, shared-prefix branches (`branch_rollouts`, already built and smoke-verified at `8/8`) are deferred to the next iteration, so all `1,838` pairs in this release are independent root siblings.
- **Cannot be covered by text-only MIL:** ~16–22% of Who&When and TraceElephant mistake steps depend on screenshot pixels absent from text (`image_files` filenames are preserved in metadata, with raw base64 stripped).
