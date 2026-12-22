# mixed-outcome-attribution

A research project on **step-level failure attribution learned from mixed-outcome rollouts**: each task is run several times, every rollout is graded pass or fail against a gold answer, and an attributor is trained from those outcomes alone, with no step labels. At test time it sees one failed trajectory and names the error step.

The project grew out of `../failure-attribution-research` (conformal failure attribution). The proposal and the first pilot were written there on 2 and 3 December 2026 and moved here as campaign C001.

- `MANUAL.md`: how the project is run. For people; start here.
- `AGENTS.md`: the same workflow as rules for agents.
- `docs/STATE.md`: what is active right now.
- `docs/decisions/index.md`: what has been decided, and which lines are closed.
- `docs/campaigns/2026-12-03-C001_outcome_only_pilot/`: the first campaign, the pilot on VersaPRM and PRM800K.
- `notes/`: the researcher's own writing: the proposal, the pilot report, background; layout in `notes/README.md`.

## Data

No data is stored here. `data/lrm_traces` is a link to `../failure-attribution-research/data/lrm_traces` (reasoning traces with step labels; described in its `README.md`). `data/` is git-ignored, so after a fresh clone run:

```bash
bash scripts/link_data.sh
```

The heavy outputs of the pilot (split files, 48 MB; step embeddings, 3.4 GB) sit in `assets/experiments/c001_outcome_only_pilot/rollout_splits/` and `assets/experiments/c001_outcome_only_pilot/step_embeddings/`. They were moved there from `~/scratch/mixed_outcomes_tmp/` on 2026-12-03, are git-ignored, and are the only copy.

## Environment

| Component | Version |
| --- | --- |
| Python | 3.12.3 |
| torch | 2.6.0 (pinned to match the flash-attn wheel) |
| flash-attn | 2.7.4.post1 (prebuilt wheel, see `pyproject.toml`) |
| transformers | 5.23.0 |
| numpy / scikit-learn / sympy | 2.5.5 / 1.9.1 / 1.13.1 |
| GPUs | Slurm cluster `ccdsAAI`; see `~/slurm.md` |

```bash
uv sync             # install, once
uv run pytest -q    # test
```

`uv sync` and plain `uv run` reinstall the flash-attn wheel on every call, which races when two runs start together. The experiment scripts therefore set `UV_NO_SYNC=1`; do the same for anything run in parallel.
