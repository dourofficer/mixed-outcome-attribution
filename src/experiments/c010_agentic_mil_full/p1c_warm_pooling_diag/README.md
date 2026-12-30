# C010 Pillar 1C: Warm-Start Pure Pooling Diagnosis & Canonical Standardization (`p1c_warm_pooling_diag`)

## Purpose

Isolate pure MIL pooling behavior under **C005 math Soft-Min warm-start** (strictly zero `prefix_horizon_bt` sibling contrast) on clean `StandardizeV2.1` (`100%` mixed, zero `tablebench`/`da_code`, zero infra crashes, zero Captain phantom-rescue false-passes) data across both Magentic-One (`M1`, `N = 3,200`) and CaptainAgent (`Cap`, `N = 2,800`) to diagnose remaining shortcuts and traps before Pillars 2–4:

1. **Train-side `StandardizeV2.1` hygiene:** anonymize `/local/thanhdo/*` and `/export/home*` host paths to `/workspace`, strip raw PNG base64 (`iVBORw0KGgo...`), strip synthetic rollout-harness wrappers (`Today's date...`, `System: Linux...`, `seek_experts_help`, `# Important Constraint`, `# Output format (MANDATORY)`), tighten inline `## ANSWER:`/`## REASON:` header stripping symmetrically, and symmetrically drop Enroot mount/disk-full and OpenAI-400 context-overflow crash traces.
2. **Exact 50/50 disjoint-task fixed dual-view (never alternating across epochs, zero multi-view tasks):**
   - **M1 (`1,600 / 1,600`):** `50%` permanently in `ww_hc_view` (`Initial plan:\n\n` + real LLM-generated `Updated Ledger:\n{...JSON...}` interleaved from `raw_llm_calls_dir`) and `50%` permanently in `te_m1_view` (standard `messages.jsonl` + RapidOCR).
   - **Captain (`1,400 / 1,400`):** `50%` permanently in clean `ww_ag_view_merged` (symmetric non-timeout, non-unexecuted-search, non-orch-failed gate removing 100% of phantom-rescue false-passes; sliced to final nested groupchat; canonical `Computer_terminal` merged into preceding Expert turn) and `50%` permanently in cleaned `te_cap_view` (zero `[Computer_terminal]` on `Orchestrator` `ToolCalls` or speaker-selects; zero orphaned `Select next speaker: Computer_terminal` turns).
3. **Canonical `Computer_terminal` step merging (`TE-Cap` convention) applied symmetrically to Captain `ww_ag_view` training AND `WW-AG` eval:** merges `Computer_terminal` step `t+1` into preceding Expert step `t` as `[Computer_terminal]:\n<stdout>`, preserving `orig_step_map` pointing to the Expert step (only `2/126` `WW-AG` GTs are `Computer_terminal`, stored as `gt_local: null` and evaluated strictly over the full `n=126` denominator). Standalone `"TERMINATE"` / `"**TERMINATE**"` steps are kept untouched by default (`drop_standalone_terminate: false`) with `ww_ag_noterm` logged as a secondary diagnostic.

## Arms (`4` pure pooling variants × `2` systems = `8` arms, C005 warm-start, zero `prefix_horizon_bt`)

1. `warm_softmin_k05`: Soft-Min ($\kappa = 0.5$)
2. `warm_softmin_k10`: Soft-Min ($\kappa = 1.0$)
3. `warm_botk_mean_k3`: Symmetric Bottom-$3$ Mean
4. `warm_botk_frac_20`: Length-adaptive Symmetric Bottom-$20\%$ Mean (`ceil(0.2 * T)`)

## Files

- `standardize_v21.py`: Self-contained `StandardizeV2.1` hygiene, M1 `Updated Ledger` `ww_hc_view` builder, and canonical `Computer_terminal` merger (leaves live `src/utils/standardize_v2.py` untouched during Pillar 1B).
- `prepare_p1c.py`: Builds `N=3,200` clean mixed subsets + fixed 50/50 dual views + `val_clean` dual views + canonical merged `WW-AG` eval JSONL.
- `train_p1c.py`: Warm-start `fast_mil_engine.py` training & `0.5`-epoch evaluation runner logging all 7 readouts (`LD`, `LD0`, `PD`, `PDm`, `FEP`, `FT05`, `Neg`) + `ww_ag_noterm` diagnostic.
- `analyze_p1c.py`: Cross-arm summary across all 7 readouts, shortcut/collapse diagnostics, and val-to-OOD Spearman correlation.
- `tests/test_p1c.py`: Fast CPU invariant tests.
