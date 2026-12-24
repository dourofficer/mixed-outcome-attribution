# Notes layout

Everything [RESEARCHER] writes lives in this folder. It was started on 2026-12-03 with the notes of `../failure-attribution-research/notes` that concern mixed-outcome attribution; the rest of that folder (dataset survey, conformal tutorial, other proposals) stays there.

- `proposals/mixed_outcomes.{tex,pdf}`: the proposal of 2 December 2026: the setting, four candidate method families, pitfalls, research questions, success and kill bars. `./build.sh` builds it (pdflatex + bibtex); it reads `../tutorial/cpstyle.tex` and the two `refs_*.bib` files, which are copied whole from the other repo.
- `tutorial/cpstyle.tex`: the box and colour style the proposal uses. Nothing else of the tutorial is here.
- `reports/2026-12-03-mixed-outcome-attribution/`: the technical report of the pilot (campaign C001). `./build.sh` runs `make_assets.py`, which rebuilds `generated/` and `figures/` from the result files under `assets/experiments/c001_outcome_only_pilot/`, then compiles `report.tex`.
- `background/pps02_labelfree.pdf`: the earlier proposal on label-free attribution (a hazard model on the flow of trajectories), PDF only; its source is `../failure-attribution-research/notes/proposals/pps02_labelfree.tex`.
- `writing_guide/writing_guide.{tex,pdf}`: general writing, typography, color palette, plot styling, and layout guide (with DON'T/DO tables and a visual Gallery) to follow for all technical reports.
