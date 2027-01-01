# notes/erfaneh/ (Erfaneh)

Erfaneh's working notes, committed with the code they describe:

- feasibility (go / no-go) note for the Extension B benchmark
- one-sentence hypotheses for each extension part
- reproduction analysis: our numbers vs the official ones, domain and ID / OOD breakdown, error types
- extension analysis notes

Tables are Markdown (`.md`). Data files (`.csv`, `.json`…) are blocked: results go in `results/results.csv`, model outputs stay in `outputs/` or on the shared Drive. Figures for the report go in `report/figures/`.

## Notes

- [task3-test-set.md](task3-test-set.md) — `ALL-01` Task 3 (Event-Aware Forecasting) onboarding notes, dataset statistics, and hypotheses.
- [stratified-sample.md](stratified-sample.md) — `P3-01` shared stratified sample (`75 × 4 tasks × 2 splits = 600`, `seed = 42`): design, implementation, and workflow diagram (`assets/stratified-sampling.svg`).
- [p3-02-task3-analysis.md](p3-02-task3-analysis.md) and [p3-02-task3-tables.md](p3-02-task3-tables.md) — `P3-02` Task 3 (Event-Aware Forecasting) reproduction analysis, generated tables, and deterministic SVG figures (`assets/p3-02-*.svg`) (**partial**: `TimeOmni-1-7B` ID & OOD complete; `Qwen2.5-7B-Instruct` pending; counts, metrics, and question IDs only).
- [e3-remove-context.md](e3-remove-context.md) — `P3-03` Extension A context-removal transform (`E3`, `no_context`): approved per-task rules, scientific hypotheses, methodological clarifications, and deterministic unit tracking.
- [p3-04-e3-analysis-plan.md](p3-04-e3-analysis-plan.md) — `P3-04` Extension A (`E3`) pre-run statistical analysis plan, overlap cluster counts, and proposed confirmatory/exploratory classification (pending team sign-off; no full-run outputs).
- [chatts-feasibility.md](chatts-feasibility.md) and [e7-benchmark-selection.md](e7-benchmark-selection.md) — `P3-05` Extension B feasibility audit and E7 benchmark selection notes.
