# Pillar 1E: `p1e_scaled_clean_p1_push`

Scaled, debiased, format-aligned pure single-trace MIL push (zero sibling contrast / zero `prefix_horizon_bt`) implementing revised `StandardizeV2.2` across train, validation, and all four official text-only benchmarks.

## Revised `StandardizeV2.2` + Data + Pooling Fixes

1. **Symmetric trailing standalone `TERMINATE` stripping (`strip_trailing_standalone_terminate_steps`):** Pops AutoGen's trailing 1-word `TERMINATE` / `**TERMINATE**` shutdown turns identically across train, val, and eval while preserving interior turns (`0/359` gold error steps lost across `WW-HC`, `WW-AG`, `TE-M1`, and `TE-Cap`, keeping `TE-Cap` `gaia_task_125` intact); `train_p1e.py` also logs unstripped `ww_ag_raw_term_diag` alongside `ww_ag` at every half-epoch.
2. **Symmetric Captain timeout-rescue & broken-tool filter (`is_captain_clean_eligible`):** Applied symmetrically to both `ww_ag_view_merged` and `te_cap_view` (eliminating P1D's `156/700 = 22.3%` `te_cap_view` timeout-rescue `y=1` contamination so `timeout_only_auroc == 0.500`).
3. **`te_m1_view_v22` `Step-0/Step-1` split + `WebSurfer` `Reasoning:` extraction + Fact-Sheet container-echo cleanup:** Splits `te_m1_view`'s merged initial `Orchestrator` turn into Fact Sheet (`step[0]`) and Plan (`step[1]`), strips synthetic container date/OS/sudo/output-format echo bullets, and extracts chronological `WebSurfer` `"Reasoning: ...\n\n"` thoughts from `raw_llm_calls_dir` into `te_m1_view_v22` (while keeping `ww_hc_view` at `0%` `"Reasoning:"` with real `Updated Ledger:\n` JSONs matching `WW-HC`).
4. **Lossless `TE-M1` `step[1]` role fix (`fix_te_m1_eval_step1_role`):** Produces `eval_te_m1_v22.jsonl` correcting the `29/90` raw TraceElephant Initial Plan turns mis-tagged as `WebSurfer`/`Coder`, while always keeping `eval_te_m1_raw_role_v22.jsonl` evaluated alongside it.
5. **M1 SERP-engine shortcut elimination (`classify_m1_serp_engine` + `normalize_serp_brand_v22`):** Pairs pass/fail traces 1-to-1 with greedy length matching inside `(source, serp_bucket, is_timeout=0)` buckets (`serp_only_auroc == 0.500`), and symmetrically canonicalizes Google, Bing, and DuckDuckGo SERP wrapper headers/URLs to `[<query> - Web Search](https://search.local/search?q=<query>)` across train, val, and eval (removing `WW-HC`'s `98.3%` `bing.com` OOD brand novelty while preserving all search queries and result content).
6. **Scaled `4K` clean pools + length-matched pooling:** `prepare_p1e_scaled.py` targets exact `N = 4,000` (`2,000` pass + `2,000` fail) per system with round-robin unique-task prioritization, paired with `dual_notail_botk3` / `dual_notail_botk3_sm10` on M1 (`3` ep = `750` steps) and `dual_notail_sm05` / `dual_notail_sm10` on Captain (`4` ep = `1,000` steps).

## Running

- Tests (`node21`): `OMP_NUM_THREADS=1 UV_NO_SYNC=1 uv run pytest src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/tests/ -v`
- Prepare (`node21`, only after synthetic generation completes): `UV_NO_SYNC=1 uv run python src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepare_p1e_scaled.py --config ... --out-dir ... --system both --prep-subdir prepared_4k`
- Wave arms (`node06` only): `ARM=<arm> bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k.sh`
- Analyze (`node21`): `STAGE=analyze bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/script.sh`
