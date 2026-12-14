# Worklog: `prep_agentic_data`

Run:      Curate Option A non-GAIA trajectories-v1.2 train split and normalize 4 Magentic-One OOD test suites
Command:  bash scripts/experiments/c006_agentic_m3_pilot/prep_agentic_data/script.sh
Needs:    0 GPUs (CPU), ~5 s
Writes:   assets/experiments/c006_agentic_m3_pilot/prep_agentic_data/
Smoke:    passed, 32 train + 8/split eval, <5 s, 0 GPUs
Resume:   yes (`.done` marker)
Decides:  Data readiness and strict zero-leakage gate before GPU training

## Result

- **Artifacts:** [manifest.json](../../../../assets/experiments/c006_agentic_m3_pilot/prep_agentic_data/manifest.json), [summary.md](../../../../assets/experiments/c006_agentic_m3_pilot/prep_agentic_data/summary.md), [train_trajectories_optA.jsonl](../../../../assets/experiments/c006_agentic_m3_pilot/prep_agentic_data/train_trajectories_optA.jsonl)
- **Train Option A (`1,840` traces, `0` GAIA):** `1,183` pass / `657` fail; `1,656` web/coding (`90.0%`: `dabench 535`, `dsqa 208`, `frames 308`, `taskcraft 357`, `webwalkerqa 248`) + `184` math (`10.0%`: all `97` fails + `87` mixed passes); timeout fails capped at `115` (`17.5%` of all fails vs `542` non-timeout fails).
- **OOD Evaluation Splits (verified `0` overlap by both task UUID and normalized question text; `0` OOB or non-scoreable targets):**
  - `who_and_when_hc`: `58` traces (median `31.5` scoreable steps, max `129`)
  - `traceelephant_m1_gaia`: `74` traces (median `24.5` scoreable steps, max `50`)
  - `traceelephant_m1_ab`: `16` traces (median `39.5` scoreable steps, max `48`; excluded 1 `"none"` run, parsed `"Step 36"` -> `36`)
  - `mp_bench_m1_gaia`: `100` scorable traces from MAST `MagenticOne_GAIA` only (`88` with ≥2/3 majority-vote labels, `100` with ≥1/3 union labels; excluded 57 Who&When duplicates and 12 zero-annotation traces)
