# P3-01 · Shared Stratified Sample: Design and Implementation Notes

Concise reference for the shared Extension A stratified sample (`Issue #29`, `src/timeomni_t3/shared/sampler.py`).

![P3-01 stratified sampling workflow](assets/stratified-sampling.svg)

## Why Stratified Sampling

Upstream `eval/run-timeomini_test.sh` (`SAMPLE_N`) draws uniformly at random per split, which under-samples smaller cells (e.g., `decision_making` ID has `188 / 1,606` items). To give all Extension A ablations (`E1`–`E4`) equal sample sizes across every task and split—and exact pairing with `E0` reproduction outputs—we sample **`75` questions per task × split** (`75 × 4 tasks × 2 splits = 600` total: `300` ID + `300` OOD, `seed = 42`).

| Split | `scenario_understanding` | `causality_discovery` | `event_aware_forecasting` | `decision_making` | Total |
|---|---:|---:|---:|---:|---:|
| `id` | 75 | 75 | 75 | 75 | **300** |
| `ood` | 75 | 75 | 75 | 75 | **300** |

*Post-hoc Task 3 ID check: the 75 sampled Task 3 ID items include `18` future-event, `32` past-only, and `25` neither-event items. Here, **future-event** items have at least one scheduled event during the forecast horizon (with or without past events), **past-only** items list events only in the history window, and **neither-event** items list no significant events in either window.*

## Implementation (`src/timeomni_t3/shared/sampler.py`)

Because `question_id` values repeat between the ID and OOD files, every sampled item is uniquely keyed as `(split, question_id)` (`<split>:<question_id>`).

1. **`stratified_sample(questions_by_split, per_task_split, seed)`** — Pure deterministic selection (no file I/O). Validates `per_task_split >= 1`, non-empty input, and no duplicate `question_id` within a split. Iterates splits in `sorted()` order and tasks in canonical `TASKS` order, sorts each cell's `question_id`s before calling `rng.sample(ids, per_task_split)` on a local `random.Random(seed)`, and fails loudly with `ConfigError` if any cell has fewer than `per_task_split` items. Sorting splits and IDs guarantees complete independence from input ordering. Returns sorted `(split, question_id)` pairs.
2. **`build_sample(cfg)`** — Loads the official raw splits (`official_question_path` + `read_questions`), runs `stratified_sample`, and formats `<split>:<question_id>` lines via `format_key`. **Overwrite protection:** if `data/splits/timeomni_stratified75_seed42.txt` already exists with identical IDs, it is preserved without calling `write_ids`; if the existing file contains different IDs, `build_sample` raises `ConfigError` refusing to overwrite a committed ID list and directs the user to `--rebuild`. Otherwise it writes the ID list via `write_ids`. After successful validation, it delegates JSON generation to `materialize_sample`.
3. **`materialize_sample(cfg)`** — Reconstructs per-split JSONs from the committed ID list. Parses every line with `read_ids` + `parse_key` and rejects empty lists, malformed keys, unknown splits, duplicate `(split, question_id)` pairs, and missing splits. Uses **two-phase validation before writing**: it first loads every configured split's official raw JSON, verifies all requested IDs exist, selects the original unmodified `Question` objects in sorted ID order, and verifies exact `per_task_split` balance across all four `TASKS` (even when invoked with a 3-task config such as `E2`). Only after every split passes validation does it write each split's official JSON array via `write_questions` (atomic per-file write, not a multi-file transaction) to `data/questions/timeomni_{id,ood}_stratified75_seed42.json` and log verified cell counts—preventing partial outputs on validation failures.

## Data Policy, Reproducibility, and Usage

- **Committed artifact:** Only `data/splits/timeomni_stratified75_seed42.txt` (`600` unique keys, LF SHA-256 `d13fb3b2f0111cfdb5e62759b4eb3f108d370eee5d80f8d7150a83b903142665`) is committed.
- **Git-ignored outputs:** `data/questions/timeomni_{id,ood}_stratified75_seed42.json` are gitignored and rebuilt identically on any machine given the same raw dataset and configuration:
  ```bash
  # Teammates: rebuild local JSONs from the committed ID list
  t3-sample --config configs/e1_no_reasoning.yaml --rebuild

  # Initial build (already run; protected against accidental overwrite)
  t3-sample --config configs/e1_no_reasoning.yaml
  ```
- **Verification:** `tests/test_sampler.py` and `tests/test_cli.py` verify balance, determinism, seed sensitivity, input-order independence, overwrite protection, zero partial outputs on validation failures, byte-identical `--rebuild` reconstruction for the same raw dataset and configuration, and a data-free CI check on the committed 600-ID list (`100%` statement and branch coverage on `sampler.py`).
