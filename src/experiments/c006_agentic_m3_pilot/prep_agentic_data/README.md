# prep_agentic_data

Curates the non-GAIA Option A training dataset from `nguyenthanhdo/trajectories-v1.2` (`1,840` traces: `90%` web/coding with timeout fails capped at `115` + `10%` math keeping all `97` math fails) and parses/normalizes the 4 Magentic-One OOD evaluation splits (`Who&When Hand-Crafted`, `TraceElephant Magentic-One GAIA`, `TraceElephant Magentic-One AssistantBench`, `MP-Bench MagenticOne_GAIA`) with strict zero-leakage and step-index assertions.
