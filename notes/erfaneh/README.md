# notes/erfaneh/ (Erfaneh)

Erfaneh's working notes, committed with the code they describe:

- feasibility (go / no-go) note for the Extension B benchmark
- one-sentence hypotheses for each extension part
- reproduction analysis: our numbers vs the official ones, domain and ID / OOD breakdown, error types
- extension analysis notes

Tables are Markdown (`.md`). Data files (`.csv`, `.json`…) are blocked: results go in `results/results.csv`, model outputs stay in `outputs/` or on the shared Drive. Figures for the report go in `report/figures/`.

## Notes

- [stratified-sample.md](stratified-sample.md) — P3-01 shared stratified sample (`75 × 4 tasks × 2 splits = 600`, `seed = 42`): design, implementation, and workflow diagram (`assets/stratified-sampling.svg`).
- [p3-02-task3-tables.md](p3-02-task3-tables.md) — P3-02 Task 3 (Event-Aware Forecasting) reproduction tables (**partial**: `TimeOmni-1-7B` ID & OOD complete; `Qwen2.5-7B-Instruct` pending; counts, metrics, and question IDs only).
