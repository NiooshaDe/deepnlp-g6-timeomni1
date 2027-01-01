# P3-04 · E3 (Remove the Context) Pre-Run Statistical Analysis Plan

**Status: PRE-RUN PROTOCOL (recorded before any full E3 inference outputs exist).**
No full E3 (`P3-04`) model answers exist yet; this note locks the planned evaluation metrics,
dependence structure, and proposed confirmatory/exploratory classification before viewing E3
outputs. No raw dataset prompts, gold sequences, or model outputs are included.

- **Config:** [`configs/e3_no_context.yaml`](../../configs/e3_no_context.yaml) (`no_context`, levels `half` and `all`, `seed = 42`)
- **Transform & approved hypotheses:** [`e3-remove-context.md`](e3-remove-context.md) (merged in PR `#65`)
- **Execution & verification tooling:** [`src/timeomni_t3/erfaneh/e3_runner.py`](../../src/timeomni_t3/erfaneh/e3_runner.py), [`notebooks/e3_no_context_colab.ipynb`](../../notebooks/e3_no_context_colab.ipynb)
- **Baseline:** Verified E0 reproduction runs (`outputs/E0_reproduction/`, never re-run)

---

## 1. Existing Team-Approved E3 Hypotheses and Shared Rules (Already Approved)

These elements come directly from merged PR `#65` ([`e3-remove-context.md`](e3-remove-context.md)),
`CONTRIBUTING.md`, Issue `#32`, and the shared statistical and execution agreements in Issues `#38`
and `#39`. They are **not** modified here.

### 1.1 Pre-Specified E3 Scientific Hypotheses (Untested, PR `#65`)

1. **Task 1 (`scenario_understanding`):** Removing the explicitly stated series length (`stated_length`) is expected to reduce Task 1 accuracy more than removing generic introductory framing (`intro_framing`), revealing the extent to which each model relies on textual length cues rather than numerical time-series patterns.
2. **Task 2 (`causality_discovery`):** Removing explicit hydrological context is expected to affect causal-discovery accuracy if the models rely on domain information provided in the prompt, while limited performance changes may reflect numerical reasoning or previously learned domain knowledge (noting the residual `"measurement stations"` phrasing in the verbatim question).
3. **Task 3 (`event_aware_forecasting`):** Removing future-event context (`future_events`) is expected to increase forecasting MAE more on questions containing informative scheduled events than on questions without scheduled events. *(Within-ID comparisons serve as the primary diagnostic for this hypothesis, because 100% of OOD Task 3 examples contain both past and future events.)*
4. **Task 4 (`decision_making`, Policy 4A):** Removing calendar dates (`calendar_dates`) is expected to affect decision-making accuracy more than removing generic role framing (`role_framing`), while preserving the essential operational constraints.

### 1.2 Shared Execution & Pairing Rules (Approved)

- **Sample and pairing:** `600` distinct `(split, question_id)` sample questions (`75` per task × `4` tasks × `2` splits; committed list `data/splits/timeomni_stratified75_seed42.txt`), paired strictly against the exact same `(split, question_id)` answers from `outputs/E0_reproduction/` (`43` raw IDs repeat across ID and OOD as distinct questions, so `split` is always part of the join key).
- **Mandatory E0-matched batch sizes (Issues `#38`/`#39`):**
  - `TimeOmni-1-7B`: ID `batch_size = 8`, OOD `batch_size = 32`.
  - `Qwen2.5-7B-Instruct`: ID `batch_size = 32`, OOD `batch_size = 32`.
- **Batch-size vs. batch-composition limitation:** Matching E0's `inference.batch_size` per `(model, split)` controls the batch-size hyperparameter, but **does not guarantee identical per-question batch composition** between E0 and E3: E0 evaluates the full official test splits (`1,606` ID / `2,448` OOD), whereas E3 evaluates the `300`-question stratified sample per split (so co-batched peers under upstream's `random.seed(42)` shuffle differ, and `half`/`all` prompt lengths also change). Within an E3 run, [`e3_runner.py`](../../src/timeomni_t3/erfaneh/e3_runner.py) blocks partial-batch resumes (`0 < completed < expected` with `completed % batch_size != 0`) so disconnects cannot silently shift batch boundaries mid-run.
- **Cross-model ID limitation:** Because `TimeOmni-1-7B` uses `batch_size = 8` on ID while `Qwen2.5-7B-Instruct` uses `batch_size = 32` on ID (matching E0), cross-model ID comparisons will explicitly document this difference and avoid causal attribution solely to model weights.
- **Shared metrics per task:**
  - **Tasks 1, 2, and 4 (choice tasks):** All-question accuracy (`invalid = wrong`, paired difference `E3 − E0` in percentage points with 95% bootstrap CI), reported alongside valid-only accuracy, success rate (`SR %`), exact two-sided McNemar test (noted as an item-level reference that can understate variance under series overlap), domain/task breakdowns, and chosen-letter distributions.
  - **Task 3 (`event_aware_forecasting`):** Corrected overall MAE (recomputing `stats.invalid_penalty` = all-zeros MAE for every invalid forecast so zero items are dropped and empty outputs never receive 0.0 MAE), reported alongside valid-only MAE, both-valid paired MAE (`n_both_valid`), success rate (`SR %`), empty-output counts, mutually exclusive invalid-answer taxonomy, horizon (`12h`/`24h`) and `event_presence` (`both`/`future_only`/`past_only`/`neither`) breakdowns, and comparison with the 24-hour seasonal-naive baseline (`P3-02`).
- **Overlapping-series dependence (Issue `#39`):** Group overlapping series by `24` consecutive shared values (`k = 24`), include a `12`-value (`k = 12`) sensitivity check, preserve item-level `t3-stats` outputs for comparison, and treat **ID Task 3 descriptively** due to insufficient independent clusters.

### 1.3 Verified Overlap Cluster Counts on the 600-Question Sample (`n = 75` per cell)

Computed deterministically from `data/questions/timeomni_{id,ood}_stratified75_seed42.json` prior to E3 inference:

| Split | Task | `k = 24` Clusters (max size) | `k = 12` Sensitivity Clusters (max size) | Planned Treatment |
|---|---|---:|---:|---|
| ID | Task 1 (`scenario_understanding`) | 75 (max 1) | 75 (max 1) | Cluster bootstrap + sign-flip |
| ID | Task 2 (`causality_discovery`) | 73 (max 2) | 73 (max 2) | Cluster bootstrap + sign-flip |
| ID | Task 3 (`event_aware_forecasting`) | 11 `hist` / 6 `hist+gold` (max 22) | 7 `hist` / 4 `hist+gold` (max 22) | **Descriptive only** (single May–Jun 2015 NYC period) |
| ID | Task 4 (`decision_making`) | 57 (max 3) | 54 (max 4) | Cluster bootstrap + sign-flip |
| OOD | Task 1 (`scenario_understanding`) | 74 (max 2) | 73 (max 3) | Cluster bootstrap + sign-flip |
| OOD | Task 2 (`causality_discovery`) | 68 (max 7) | 50 (max 25) | Cluster bootstrap + sign-flip |
| OOD | Task 3 (`event_aware_forecasting`) | 67 `hist` / 59 `hist+gold` (max 2–3) | 59 `hist` / 55 `hist+gold` (max 3) | Cluster bootstrap + sign-flip (`k = 24` primary) |
| OOD | Task 4 (`decision_making`) | 63 (max 2) | 35 (max 33; flat zero stretches) | Cluster bootstrap + sign-flip (`k = 24` primary) |

---

## 2. Proposed E3-Specific Confirmatory / Exploratory Classification (PROPOSED — Pending Team Sign-Off)

E4 (`shuffle_order`, Issue `#39`) uses a 14-test Holm-corrected family (`7` cells × `2` shuffle seeds at `p100`). That 14-test structure does **not** apply directly to E3 because E3 uses a single transform seed (`42`), tests deterministic span deletion rather than random permutation replicates, and has asymmetric `half` removal fractions (`1/2` on Tasks 1 & 4; `1/3` on Tasks 2 & 3).

Before examining any full E3 outputs, we propose the following **E3-specific comparison family** for team sign-off on Issue `#32`:

### 2.1 Primary Confirmatory Family (`m = 7` Tests, Holm-Bonferroni at α = 0.05)

- **Model & contrast:** `TimeOmni-1-7B`, **`all` vs. `original`** (`all` removes 100% of every task's approved removable context units cleanly without `half`'s unit-selection heterogeneity).
- **Cells (`7` cluster-sufficient task × split cells):**
  1. `ID` · Task 1 (`scenario_understanding`) — all-question accuracy (`invalid = wrong`)
  2. `ID` · Task 2 (`causality_discovery`) — all-question accuracy (`invalid = wrong`)
  3. `ID` · Task 4 (`decision_making`) — all-question accuracy (`invalid = wrong`)
  4. `OOD` · Task 1 (`scenario_understanding`) — all-question accuracy (`invalid = wrong`)
  5. `OOD` · Task 2 (`causality_discovery`) — all-question accuracy (`invalid = wrong`)
  6. `OOD` · Task 3 (`event_aware_forecasting`) — **corrected overall MAE** (all-zeros penalty for every invalid forecast)
  7. `OOD` · Task 4 (`decision_making`) — all-question accuracy (`invalid = wrong`)
- **Inference procedure:** Two-sided **cluster sign-flip permutation test** (`10,000` sign flips, seed `42`) on the `k = 24` overlap clusters (question-weighted mean estimand; `hist+gold` for OOD Task 3 matching `task3_analysis.py`, with `hist`-only and `k = 12` reported as sensitivity checks), with **Holm-Bonferroni** adjustment across the `m = 7` primary tests.

### 2.2 Secondary and Exploratory Analyses (Reported in Full, Non-Confirmatory)

All items below are run and reported in full with item-level and cluster-level 95% CIs, but are **not** part of the `m = 7` confirmatory family:

- **ID Task 3 (`event_aware_forecasting`):** Descriptive summary and within-ID `event_presence × removed_units` diagnostics (testing Hypothesis 3 descriptively without claiming generalizable out-of-period inference, because all 75 ID questions share one contiguous taxi period).
- **`half` vs. `original` and `half` unit-removal subgroups (`plan_questions`):**
  - Task 1 stratified by `removed_units` (`stated_length` vs. `intro_framing`, Hypothesis 1 diagnostic).
  - Task 2 stratified by `removed_units` (`domain_units_intro`, `method_framing`, `sampling_metadata`).
  - Task 3 stratified by `removed_units` (`domain_header`, `past_events`, `future_events`) × `event_presence` (Hypothesis 3 diagnostic).
  - Task 4 stratified by `removed_units` (`calendar_dates` vs. `role_framing`, Hypothesis 4 diagnostic).
- **`Qwen2.5-7B-Instruct` contrasts (`half` and `all` vs. `original`)** and **cross-model difference-in-differences** (`Δ_TimeOmni − Δ_Qwen`, explicitly documenting the ID `batch_size = 8` vs. `32` difference).
- **Domain, horizon, chosen-answer distribution, and invalid-answer taxonomy breakdowns.**
- **Qualitative error and reasoning-alignment inspection:** Deterministic sample (`seed = 42`) of ~30 wrong/high-error E3 answers across tasks to check error types and whether `<think>` reasoning matches the `<answer>`.

### 2.3 Post-Hoc Diagnostic Guardrail

Any subgroup, pattern, or mechanism discovered **after** inspecting full E3 outputs will be explicitly labeled **post-hoc / exploratory** and will never be added retroactively to the primary confirmatory family.

---

## 3. Planned Publication-Quality Figures (Post-Run Only)

No figures are generated before full E3 runs complete. Once scored, pure-Python deterministic SVG scripts (matching [`task3_figures.py`](../../src/timeomni_t3/erfaneh/task3_figures.py), colourblind-safe palette + distinct marker shapes, explicit `n` and cluster counts, separate ID/OOD axes, zero embedded raw prompts or model outputs) will produce:

1. `e3-choice-accuracy-levels.svg` — Tasks 1, 2, 4 all-question accuracy across `original / half / all` for both models (ID and OOD separated, with chance lines).
2. `e3-task3-mae-levels.svg` — Task 3 ID and OOD MAE on separate axes across `original / half / all` (corrected overall MAE, valid-only MAE, and 24h seasonal-naive baseline, with item + cluster 95% CIs).
3. `e3-paired-effects-forest.svg` — Paired `all − original` and `half − original` effect sizes with item and `k = 24` cluster 95% CIs, clearly marking the 7 Holm-tested confirmatory contrasts.
4. `e3-success-and-errors.svg` — Task 3 success-rate changes, invalid-answer taxonomy, and `half` removed-unit subgroup comparisons for Tasks 1, 3, and 4.
