# `cur5_scale_and_anticascade` (C009 Exp 8, Stage C)

Scales clean pure-agentic training from `cur4` (`3,201` traces) to `cur5_max_clean_balanced` (`4,393` traces, `+37%` data, `22.0/22.0` exact median steps, `len_only_auroc=0.5164`, timeout fail fraction `16.1%`, `146` `FileSurfer`, `1,650` `Coder`, `0` val/eval overlap) and tests anti-cascade symmetric MIL upgrades across 4 parallel 1-GPU arms on `node07`:

- `cur5_botk_mean_k3`: pure data-scaling test of locked `sym_botk_mean K=3` (`bt=0`, `lr_lora=2e-5`).
- `cur5_botk_frac20_mean`: length-proportional Symmetric Bottom-$k$ Mean ($k = \max(3, \lfloor 0.20\,T \rfloor)$) so long traces do not collapse gradient into 3 late cascade steps.
- `cur5_botk_mean_k3_prefix_bt025`: `sym_botk_mean K=3` + shared-prefix-horizon Pairwise BT ($\lambda=0.25$ over `0..min(T^+, T^-)-1`) to contrast pass vs. fail siblings without amplifying late timeout cliffs.
- `cur5_botk_mean_k3_lr15e5`: gentler LR (`lr_lora=1.5e-5`, `lr_head=7.5e-5`) tuned for `cur5`'s `+37%` larger epoch step count (`275` steps/epoch).

Build `cur5`: `uv run python -m src.experiments.c009_agentic_mil_v2.cur5_scale_and_anticascade.build_cur5`
Run unit tests: `uv run pytest src/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/tests/`
Run smoke: `SMOKE=1 ARM_NAME=cur5_botk_frac20_mean bash scripts/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/script.sh`
Run arm: `ARM_NAME=<arm> bash scripts/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/script.sh`
Aggregate: `EVAL_ONLY=1 bash scripts/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/script.sh`
