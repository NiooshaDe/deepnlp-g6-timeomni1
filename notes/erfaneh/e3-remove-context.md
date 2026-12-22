# E3 · Remove-the-Context Transform (`P3-03`, Issue `#31`)

Design, approved per-task rules, scientific hypotheses, and methodological clarifications for the Extension A context-removal transform (`no_context`).

- **Implementation:** [`src/timeomni_t3/erfaneh/remove_context.py`](../../src/timeomni_t3/erfaneh/remove_context.py) (`CONTEXT_RULES`, `BLOCKING_ISSUES`, `DROP_REASONS`, `plan_question`, `plan_questions`, `transform`)
- **Config:** [`configs/e3_no_context.yaml`](../../configs/e3_no_context.yaml) (`condition.name: no_context`, levels `half` and `all`, `seed: 42`, shared 600-question stratified sample `75 × 4 tasks × 2 splits`)
- **Unit tests:** [`tests/test_remove_context.py`](../../tests/test_remove_context.py) and [`tests/test_cli.py`](../../tests/test_cli.py)

Per the repository data policy, no verbatim test prompts, numerical sequences, or gold answers are committed here; all summary counts reflect verified local checks on `data/questions/timeomni_{id,ood}_stratified75_seed42.json` and `data/raw/timeomni/`. A 20-question Colab L4 smoke test (`no_context`, `half`, ID split) has verified end-to-end inference and scoring; full E3 experiments (`P3-04`) have not been run yet, so all scientific hypotheses below remain untested.

---

## Scientific Hypotheses (Approved, Untested)

- **Task 1 (`scenario_understanding`):**
  > Removing the explicitly stated series length is expected to reduce Task 1 accuracy more than removing generic introductory framing, revealing the extent to which each model relies on textual length cues rather than numerical time-series patterns.
- **Task 2 (`causality_discovery`):**
  > Removing explicit hydrological context is expected to affect causal-discovery accuracy if the models rely on domain information provided in the prompt, while limited performance changes may reflect numerical reasoning or previously learned domain knowledge.
- **Task 3 (`event_aware_forecasting`):**
  > Removing future-event context is expected to increase forecasting MAE more on questions containing informative scheduled events than on questions without scheduled events.
  *(Within-ID comparisons serve as the primary diagnostic for this hypothesis, because all OOD Task 3 examples contain both past and future events.)*
- **Task 4 (`decision_making`, Policy 4A):**
  > Removing calendar dates is expected to affect decision-making accuracy more than removing generic role framing, while preserving the essential operational constraints.

---

## Shared Transform Design & Contract

1. **Levels & floor selection rule:**
   - `half`: removes `k = max(1, n // 2)` of the question's `n` logical removable context units (`50.0%` for 2-unit tasks [Tasks 1 and 4]; `33.3%` for 3-unit tasks [Tasks 2 and 3]).
   - `all`: removes all `n` removable context units (`100.0%`).
   - Deterministic per-question selection uses `random.Random(f"{seed}:{question.question_id}")`, ensuring exact reproducibility independent of input list ordering or filtering.
   - **Cross-split seeding limitation (PR `#65` review):** Because the shared `transform` contract and `Question` schema do not carry split metadata and `question_id` values repeat across ID and OOD (`43/300` [`14.3%`] shared IDs in the 600-question stratified sample: T1 `7/75`, T2 `8/75`, T3 `13/75`, T4 `15/75`), any `question_id` present in both splits receives the same `half`-removal selection in both splits (correlated cross-split draws). Within each split all IDs are unique, and ID and OOD are evaluated separately (`t3-stats`), so the existing seed logic is kept unchanged to preserve contract compatibility and consistency with the completed smoke test.
2. **Pure character-span deletion & protected-span invariants:**
   - Every removal deletes exact character spans with zero synthetic text rewriting.
   - All removable spans are verified to be mutually disjoint and strictly disjoint from protected structural spans (series, station bindings, question text, answer options, forecast horizon, battery specifications, pricing rates/windows, and Task 4's trailing `Note:`).
3. **Shared parser compatibility & named drop reasons:**
   - Uses `timeomni_t3.shared.problem_parser.parse_problem` to gate unsafe inputs before transformation.
   - Blocking parser issues (`no_series`, `options_not_found`, `options_not_consecutive`, `irregular_series_format`, `question_not_found`) are dropped as `parser_issue:<issue>` (specifically `parser_issue:no_series`, matching `remove_numbers.py`).
   - Non-blocking `length_mismatch` is still transformed safely.
   - Template or defensive guard failures are dropped explicitly under `unmatched_task_template`, `no_removable_context`, or `protected_span_violation`.
4. **Input immutability & schema preservation:**
   - Input `Question` objects are never mutated; only `problem` changes (`check_transform` verified).
   - Removed units remain identifiable for `P3-04` analysis without altering the shared `Question` schema or committing dataset records via `plan_question(q, level=..., seed=...)` and `plan_questions(qs, level=..., seed=...)`, which deterministically return `available_units`, `removed_units`, `kept_units`, `effective_removal_ratio`, and (for Task 3) `event_presence`.

---

## Per-Task Context Removal Rules & Methodological Clarifications

### Summary Table

| Task (`task_type`) | Removable Units (`n`) | `half` Removal (`k / n`) | Preserved Protected Components | Residual Context Retained Under `all` |
|---|---:|---:|---|---|
| **T1** `scenario_understanding` | **2:** `intro_framing`, `stated_length` | `1 / 2` (`50.0%`) | Question, `The input series is:[...].`, full `Options:` block | Scenario descriptions inside `Options:`, structural phrase `The input series is:` |
| **T2** `causality_discovery` | **3:** `domain_units_intro`, `method_framing`, `sampling_metadata` | `1 / 3` (`33.3%`) | Station IDs & series bindings (`<ST1>`, `<ST2>`, both series), verbatim question, full `Options:` block | Phrase `"measurement stations"` in verbatim question |
| **T3** `event_aware_forecasting` | **3:** `domain_header`, `past_events`, `future_events` | `1 / 3` (`33.3%`) | Historical series, verbatim forecasting instruction (exact horizon `<T>` and target timestamps `<TS3>`–`<TS4>`), system prompt, ground truth | Phrase `"and events provided above"` and target timestamps in Block 3 |
| **T4** `decision_making` *(Policy 4A)* | **2:** `role_framing`, `calendar_dates` (both `YYYY-MM-DD` spans as 1 logical unit) | `1 / 2` (`50.0%`) | All 4 battery parameters, `48-hour` duration, hourly aggregation, explicit `from 00:00 to 23:00` clock alignment, load series, pricing rates & windows, verbatim question, `Options:`, trailing `Note:` | Full operational domain context (battery specs, `electricity load (kWh)`, pricing rates/windows, question, `Note:`) |

### Structural Validity vs. Information Sufficiency

Across all four tasks, preserving the gold target ensures **structural validity** (the prompt remains well-formed, parseable with 0 parser issues, and scorable by upstream `get_score.py`), **not** that the gold answer remains uniquely inferable after context removal:

- **Task 1 (`scenario_understanding`):**
  - Primarily tests reliance on **explicit length metadata** (`The input length is:<N>.`) and **prompt framing** (`You are given a time series.`), rather than domain context (which lives inside `Options:`).
  - Observed exact-length matches in the stratified sample (`36/75` ID, `32/75` OOD matching only the gold option) indicate a *potential* shortcut, not evidence that either model actually uses it.
  - Because `half` removes one of two highly asymmetric units, `P3-04` analysis will stratify `half` by `removed_units` (`intro_framing` vs. `stated_length`).
- **Task 2 (`causality_discovery`):**
  - Preserves anonymized station identifiers, series bindings, numerical values, verbatim question wording, and all 3 options.
  - **Unchanged accuracy does not establish pure numerical reasoning:** `TimeOmni-1-7B` was trained on CausalRivers, so training-time hydrological priors and the residual `"measurement stations"` wording in the question remain plausible explanations alongside numerical reasoning.
  - Differences in mean discharge alone do not establish causal direction (non-causal pairs also exhibit unequal means).
- **Task 3 (`event_aware_forecasting`):**
  - Treats `domain_header`, `past_events`, and `future_events` as three independent removable units, including explicit no-event statements (`"During this time, no significant events took place."` and `"In the next <T> hours, no significant events are scheduled."`).
  - Removing informative future events intentionally reduces **forecasting information sufficiency**, because exogenous event shocks cannot be inferred from historical values alone; removing past events can likewise hinder distinguishing historical anomalies from baseline periodicity.
  - Target timestamps (`<TS3>`–`<TS4>`) and the wording `"and events provided above"` remain present in Block 3 under `all` and are documented as residual cues.
  - **Analysis safeguards for `P3-04`:** Track both `removed_units` and `event_presence` (`both`, `future_only`, `past_only`, `neither`); use within-ID comparisons as the primary diagnostic (since OOD has 0 no-event items); do not attribute ID vs. OOD differences solely to context reliance (different domains, ~14× target scale difference, and different event distributions); and evaluate MAE alongside success rate (SR%) and jointly valid paired comparisons.
- **Task 4 (`decision_making` — Policy 4A):**
  - Pure span deletion removes `You manage a home energy storage system with a ` (leaving original lowercase `battery capacity of ...`) and removes **only** the two `YYYY-MM-DD ` calendar-date spans as a single logical unit `calendar_dates` (preserving `from 00:00 to 23:00`, hourly aggregation, and `Historical 48-hour electricity load (kWh)`).
  - By design, Policy 4A is an **intentionally narrower, constraint-preserving ablation** that retains substantial domain context (battery parameters, load units, pricing rates and peak/off-peak windows, question, options, and trailing `Note:`).
  - Do not treat the 25% random-choice baseline as a hard lower bound on model accuracy.

---

## Stratified Sample Unit-Removal Breakdown (`seed = 42`, `level = half`)

Verified locally with `plan_questions(..., level="half", seed=42)` on the 600-question stratified sample (`75` per task × split): **0 drops** and **0 post-transform parser issues** across all 600 questions (`half` and `all`), and likewise across all 4,054 official test questions (`1,606` ID + `2,448` OOD).

| Task | Removed Unit (`half`, `seed=42`) | ID (`n=75`) | OOD (`n=75`) | Effective Removal |
|---|---|---:|---:|---:|
| T1 `scenario_understanding` | `intro_framing` | 41 | 38 | 50.0% (`1/2`) |
| T1 `scenario_understanding` | `stated_length` | 34 | 37 | 50.0% (`1/2`) |
| T2 `causality_discovery` | `domain_units_intro` | 21 | 30 | 33.3% (`1/3`) |
| T2 `causality_discovery` | `method_framing` | 27 | 31 | 33.3% (`1/3`) |
| T2 `causality_discovery` | `sampling_metadata` | 27 | 14 | 33.3% (`1/3`) |
| T3 `event_aware_forecasting` | `domain_header` | 24 | 25 | 33.3% (`1/3`) |
| T3 `event_aware_forecasting` | `past_events` | 25 | 24 | 33.3% (`1/3`) |
| T3 `event_aware_forecasting` | `future_events` | 26 | 26 | 33.3% (`1/3`) |
| T4 `decision_making` | `role_framing` | 37 | 28 | 50.0% (`1/2`) |
| T4 `decision_making` | `calendar_dates` | 38 | 47 | 50.0% (`1/2`) |

Task 3 ID `(event_presence × removed_unit)` breakdown under `half` (`seed = 42`, `n = 75`):
- `both` (`n = 13`): `domain_header` = 3, `past_events` = 5, `future_events` = 5
- `future_only` (`n = 5`): `domain_header` = 2, `past_events` = 1, `future_events` = 2
- `past_only` (`n = 32`): `domain_header` = 12, `past_events` = 9, `future_events` = 11
- `neither` (`n = 25`): `domain_header` = 7, `past_events` = 10, `future_events` = 8
- OOD (`n = 75`, 100% `both`): `domain_header` = 25, `past_events` = 24, `future_events` = 26

---

## Materialized Transform Verification (`t3-transform`, 600-Question Stratified Sample)

Executed `t3-transform --config configs/e3_no_context.yaml` (`half`) and `t3-transform --config configs/e3_no_context.yaml --set condition.level=all` (`all`) locally against `data/questions/timeomni_{id,ood}_stratified75_seed42.json`. All four materialized files (gitignored under `data/questions/`) passed automated full-file verification:

| Output File (gitignored) | Split | Level | Questions | Changed / Unchanged / Dropped | Post-Transform Parser Issues |
|---|---|---|---:|---|---:|
| `timeomni_id_stratified75_seed42__no_context_half_s42.json` | ID | `half` | 300 | `300 / 0 / 0` | 0 |
| `timeomni_ood_stratified75_seed42__no_context_half_s42.json` | OOD | `half` | 300 | `300 / 0 / 0` | 0 |
| `timeomni_id_stratified75_seed42__no_context_all_s42.json` | ID | `all` | 300 | `300 / 0 / 0` | 0 |
| `timeomni_ood_stratified75_seed42__no_context_all_s42.json` | OOD | `all` | 300 | `300 / 0 / 0` | 0 |

Verified across all 1,200 transformed records (`600 × 2` levels):
- Exact `question_id` set and ordering preserved; `response`, `task_type`, `domain`, `system`, and `source_category` unchanged.
- Byte-for-byte agreement with `plan_question(orig, level=..., seed=42).transformed_problem` and pure character-span deletion (only planned removable spans deleted; zero characters inserted or altered elsewhere).
- Numerical series values and separators, verbatim questions, all option blocks, Task 2 station bindings, Task 3 forecast horizons/target timestamps, and Task 4 battery parameters, `48-hour` duration, hourly aggregation, `00:00`–`23:00` clock alignment, pricing rates/windows, and trailing `Note:` preserved identically across every record.

---

## Manual Eye-Check Summary (5 Real Questions per Task, Original vs. Half vs. All)

Manually compared Original, Half, and All prompts on 20 real questions from the materialized stratified sample files (5 per task, covering both ID and OOD splits, all `half` unit-removal realizations, and all four Task 3 event-presence categories). No verbatim prompts or gold sequences are committed here per data policy.

| Task | Split | `question_id` | `half` Removed Unit (`k / n`) | `all` Removed Units | Eye-Check Result |
|---|---|---|---|---|---|
| T1 | ID | `101_scenario_understanding_test` | `intro_framing` (`1/2`) | `intro_framing`, `stated_length` | Pass — series, question, options intact |
| T1 | ID | `116_scenario_understanding_test` | `stated_length` (`1/2`) | `intro_framing`, `stated_length` | Pass — series, question, options intact |
| T1 | ID | `152_scenario_understanding_test` | `intro_framing` (`1/2`) | `intro_framing`, `stated_length` | Pass — series, question, options intact |
| T1 | OOD | `155_scenario_understanding_test` | `stated_length` (`1/2`) | `intro_framing`, `stated_length` | Pass — series, question, options intact |
| T1 | OOD | `102_scenario_understanding_test` | `intro_framing` (`1/2`) | `intro_framing`, `stated_length` | Pass — series, question, options intact |
| T2 | ID | `345_causality_discovery_test` | `domain_units_intro` (`1/3`) | all 3 units | Pass — station IDs, series, question, options intact |
| T2 | ID | `348_causality_discovery_test` | `method_framing` (`1/3`) | all 3 units | Pass — station IDs, series, question, options intact |
| T2 | ID | `650_causality_discovery_test` | `sampling_metadata` (`1/3`) | all 3 units | Pass — station IDs, series, question, options intact |
| T2 | OOD | `363_causality_discovery_test` | `method_framing` (`1/3`) | all 3 units | Pass — station IDs, series, question, options intact |
| T2 | OOD | `785_causality_discovery_test` | `method_framing` (`1/3`) | all 3 units | Pass — station IDs, series, question, options intact |
| T3 | ID | `221_event_aware_forecasting_test` (`both`) | `future_events` (`1/3`) | all 3 units | Pass — series, `12h` horizon, target timestamps intact |
| T3 | ID | `109_event_aware_forecasting_test` (`future_only`) | `domain_header` (`1/3`) | all 3 units | Pass — series, `24h` horizon, target timestamps intact |
| T3 | ID | `137_event_aware_forecasting_test` (`past_only`) | `future_events` (`1/3`, no-event block) | all 3 units | Pass — series, `24h` horizon, target timestamps intact |
| T3 | ID | `100_event_aware_forecasting_test` (`neither`) | `past_events` (`1/3`, no-event block) | all 3 units | Pass — series, `24h` horizon, target timestamps intact |
| T3 | OOD | `11_event_aware_forecasting_test` (`both`) | `past_events` (`1/3`, multi-event block) | all 3 units | Pass — series, `24h` horizon, target timestamps intact |
| T4 | ID | `101_decision_making_test` | `role_framing` (`1/2`) | `role_framing`, `calendar_dates` | Pass — lowercase `battery`, specs, `00:00–23:00`, pricing, `Note:` intact |
| T4 | ID | `112_decision_making_test` | `calendar_dates` (`1/2`, both dates) | `role_framing`, `calendar_dates` | Pass — specs, `from 00:00 to 23:00`, pricing, `Note:` intact |
| T4 | OOD | `129_decision_making_test` | `calendar_dates` (`1/2`, both dates) | `role_framing`, `calendar_dates` | Pass — specs, `from 00:00 to 23:00`, pricing, `Note:` intact |
| T4 | OOD | `110_decision_making_test` | `calendar_dates` (`1/2`, both dates) | `role_framing`, `calendar_dates` | Pass — specs, `from 00:00 to 23:00`, pricing, `Note:` intact |
| T4 | OOD | `189_decision_making_test` | `role_framing` (`1/2`) | `role_framing`, `calendar_dates` | Pass — lowercase `battery`, specs, `00:00–23:00`, pricing, `Note:` intact |

---

## Colab L4 20-Question Smoke Test (Pipeline Verification Only)

A 20-question end-to-end smoke test (`inference.limit=20`, 5 questions per task) was executed on Google Colab L4 to verify prompt compatibility, vLLM inference, and upstream `get_score.py` scoring for both models.

**Run configuration:**
- Commit: `c362620` (`erfaneh/remove-context`, including PR `#59`'s `max_model_len: 16384`)
- Condition / Split / Seed: `no_context`, `half`, `ID`, `seed = 42`, `inference.limit = 20` per model
- Inference settings: `max_model_len = 16384`, `batch_size = 8`
- Environment: NVIDIA L4, Python `3.13.18`, PyTorch `2.14.0+cu130`, Transformers `5.24.1`, vLLM `0.35.0`

**Smoke-test results (`ID`, `half`, `n = 20` total / `5` per task):**

| Metric | `TimeOmni-1-7B` | `Qwen2.5-7B-Instruct` |
|---|---:|---:|
| Task 1 accuracy | 100% | 20% |
| Task 2 accuracy | 80% | 20% |
| Task 3 valid MAE | 12.9521 | 31.0 |
| Task 3 success rate | 80% | 40% |
| Task 4 accuracy | 80% | 20% |
| Overall success rate | 95% (19/20) | 85% (17/20) |
| Batch inference time | 4m 28s | 2m 07s |

**Verification & artifact checks:**
- Both models completed inference and upstream scoring without fatal errors.
- Both `run.json` and `scores.json` were verified on Google Drive under `timeomni_t3/outputs/E3_no_context/` (`*_first20` run directories).
- No rows were added to `results/results.csv` (as enforced for `inference.limit > 0` test runs).

**Scope & methodological limitations (distinction from full `P3-04` E3 experiment):**
- **Pipeline check only:** This smoke test confirms only that transformed E3 prompts run cleanly through `t3-infer` and yield extractable, scorable answers through `t3-score` within L4 memory and timing budgets. It is **not** a full E3 experimental evaluation.
- **Hypotheses remain untested:** None of the four context-removal hypotheses above are confirmed or refuted by these numbers — sample size is `n = 5` per task, only the `ID` split and `half` level were run, there is no paired comparison against full `E0` (`original`) outputs, and no confidence intervals or significance tests were computed.
- **Full `P3-04` scope still ahead:** Full E3 evaluation requires running both models across all 600 stratified sample questions (`300` ID + `300` OOD) at both `half` and `all` levels, scoring into `results/results.csv`, and running paired statistical analysis (`t3-stats`) against full `E0` reproduction outputs (`P1-02`).

---

## Usage (Transform & Full `P3-04` Runs)

```bash
# Generate transformed stratified sample files (gitignored under data/questions/)
t3-transform --config configs/e3_no_context.yaml
t3-transform --config configs/e3_no_context.yaml --set condition.level=all

# 20-question Colab L4 smoke test (completed for half / ID; writes to *_first20, no CSV rows)
t3-infer --config configs/e3_no_context.yaml --set inference.limit=20 \
  --set "data.splits=[id]" \
  --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs \
  --set model.cache_dir=/content/hf
t3-score --config configs/e3_no_context.yaml --set inference.limit=20 \
  --set "data.splits=[id]" \
  --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs
```

> `configs/e3_no_context.yaml` sets `inference.max_model_len: 16384` directly (merged from PR `#59` in `c362620`), matching the team's `E0` configuration.
