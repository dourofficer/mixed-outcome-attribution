# `audit_and_curate_v2`

Deep quality and benchmark-alignment audit of `nguyenthanhdo/trajectories-v2` against `Who&When Hand-Crafted`, `TraceElephant Magentic-One` (`GAIA` + `AssistantBench`), and `MP-Bench MagenticOne_GAIA`, producing:

- Canonical held-out Mixed validation split (`val_mixed.jsonl`, 15% stratified strict-mixed tasks, zero overlap with any train curation or OOD benchmark).
- Four pure-agentic training curations (`curations/{cur1_strict_mixed,cur2_web_aligned_mixed,cur3_shortcut_free_mixed,cur4_expanded_web_balanced}.jsonl`).
- Aligned OOD evaluation JSONLs (`eval/{who_and_when_hc,traceelephant_m1_gaia,traceelephant_m1_ab,mp_bench_m1_gaia}.jsonl`) preserving exact ground-truth target indices while annotating canonical agent names and deterministic action vs. tool-output boundaries.
- Full quantitative audit report (`audit_report.md`, `manifest.json`, `summary.md`), including length-only shortcut AUROC, timeout shares, agent-role alignment, and action-vs-tool-output character shares.

Run via compute node (`srun --jobid=<id> --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 bash scripts/experiments/c009_agentic_mil_v2/audit_and_curate_v2/script.sh`), never directly on `ccdsAAI`.
