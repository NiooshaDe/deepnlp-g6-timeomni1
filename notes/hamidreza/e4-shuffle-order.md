# P4-02 · E4 shuffle the time order: hypotheses and design (9 Dec)

Transform: `timeomni_t3.hamidreza.shuffle_order` (levels `p50` / `p100`, `condition.seed`,
`condition.shuffle_mode`). Config: `configs/e4_shuffle_order.yaml`. Baselines quoted below are
from Parsa's test-set analysis (`notes/parsa/p2-01-testset-analysis.md`, PR #52).

## What the transform changes

- `p50`: `n // 2` positions of each series, chosen at random, are permuted among themselves.
  `p100`: all positions are permuted.
- A random permutation can map a chosen position to itself (a fixed point, about one per series
  on average at either level), and two positions can hold the same value. So the share of
  positions whose value actually changes is below 50 % or 100 % (see the checks below).
- Only the order of the values changes. Each series keeps the same values, written as before, so
  its mean, range and spread are unchanged. Context, dates, events, stated lengths, question,
  options and the gold answer are unchanged.
- Task 3 (forecasting): the history is identified from the three official templates, not from
  being the only list in the text. The text must start with one of these headers, with only N
  and the two timestamps varying:
  - `Over the past N hours (from A to B), the total number of taxi pickups per hour was (it is
    the cumulative number of pickups in the preceding one-hour window):` (taxi, ID);
  - the same with `dropoffs` in both places (taxi, ID);
  - `… the total electricity load per hour was (it is the cumulative number of load in the
    preceding one-hour window):` (electricity, OOD; timestamps like `2016/6/3 12:00`).

  The list must follow on the next line with N values, and a blank line and `During this time,`
  must follow it. Other formats are not supported and are dropped as
  `forecast_unsupported_format` or `forecast_length_mismatch`; a second number list, such as a
  future target, is rejected as `unexpected_series`. All 894 forecasting questions of the official test set (418 ID,
  476 OOD) match a template and are shuffled at both levels and both seeds, with 0 drops.
- Seeds: each question has its own generator seeded with `condition.seed`, the question id and a
  hash of the original text, so the output does not depend on the order or subset of the file.
  Two seeds give different permutations in general but can, by chance, give the same one for a
  short series; on the sample no question was identical between seeds 42 and 43. Runs: seeds 42
  and 43 per level.

## Multi-series questions: `shuffle_mode: same`

Only Task 2 (causality) has more than one series: two river stations, equal length, one value
per 12 hours.

- **`same` (the E4 mode):** one permutation for both series. The two values of each time step
  stay together, so the contemporaneous relation between the stations is kept and only the time
  order (trends, peaks, lead and lag) is changed.
- **`independent`:** a separate permutation per series also breaks the pairing of time steps,
  so it changes two things at once (order and alignment).

`independent` is disabled in `t3-transform` for now. The question-file and run names
(`common/paths.py`) contain the condition, level and seed but not `shuffle_mode`, so an
`independent` run would write to the same files and result folders as `same` and overwrite
them. It can be enabled once the team agrees how to name it. Single-series questions give the
same output in both modes.

## Structure checks

The series are found by the shared parser (`shared/problem_parser.py`): a list is a series only
if every item is a plain number (no exponent, `+` sign, `nan` or `inf`) and it is outside the
options. The transform then checks the structure of each question before it changes anything:

- **Expected series:** the number and places of the series of each task's official template
  (scenario 1, causality 2, decision 1, forecasting 1). Fewer lists are rejected as
  `expected_series_missing`, more as `unexpected_series` (a one-number bracket such as `[2]` is
  a list to the parser, so it is rejected too), the right number in other places as
  `unsupported_template`. Stated lengths must equal the series lengths.
- **Number grammar:** a bracketed list outside the options where some item is a number in a
  wider grammar (exponent, `+` sign, leading dot, `nan`, `inf`) but not every item is a plain
  number is rejected (`non_finite_value` or `unsupported_number_format`). Supporting such
  numbers would widen the parser's agreed scope.
- **Harmless brackets** whose items are not numbers (`[station 42]`, `[01:00–02:00]`) are
  context and stay byte for byte; option text is never inspected or changed.

So a series is never shuffled in part, and a multi-series question is never shuffled with one
of its series left out. On the official test set every question passes (0 rejections of
4,054, both levels, seeds 42 and 43); the transformed files are byte-identical to those of the
earlier versions.

**Zero drops.** E4 compares the same questions across conditions. This module guarantees it
for the questions it receives (`ALLOW_DROPS = False`): any rejection raises `TransformError`
with every rejected id and reason, so `t3-transform` exits with an error and does not write that
split's file. The shared `t3-transform` step (`cli.py`), which this PR does not change, still
has three gaps on `main`:

- splits are written one at a time, so if the second split fails, the first split's new file
  stays, and a file from an earlier run at the same path is not removed;
- questions whose task is not in `data.tasks` are skipped before the transform, with only a log
  line (the E4 config keeps the default, all four tasks);
- nothing records the source and output checksums or question counts next to the file.

A shared guard for these (a record per transformed file, and failing on any drop the transform
does not declare) was only suggested on #38 (11 Dec); it is not implemented. My shared-code
patch candidates (denominators, scoring, resume, provenance) were withdrawn the same day and
never opened as a PR. The `shuffle_mode` guard for all commands (A2) was proposed but is not on
`main`. Until a shared guard exists, check after each `t3-transform` run that both split files
were written by that run and hold as many questions as their source.
Excluding questions would need a team decision and a recorded exclusion policy; the project has
none yet.

## Interpretation

E4 measures sensitivity to the time order: how much the score changes when the order of the
values is changed and everything else is kept. A drop shows that the model's answers depend on
the order. It does not by itself show temporal reasoning, and an unchanged score does not show
that a particular heuristic is used.

The score is computed against the original gold answer. After shuffling, that answer may no
longer be the correct answer for the altered input: for example, a scenario defined by a peak at
a given time, a forecast that continues the last hours, or a decision based on the hour-of-day
profile. The analysis (P4-03) therefore reports agreement with the original gold answer and
does not call it correctness on the shuffled input.

As Nioosha noted on #38, shuffling keeps each series' mean and scale. The rule "the series with
the smaller mean is the cause" gives 69.6 % (ID) / 62.5 % (OOD) without a model, close to
TimeOmni-1's 69.3 / 64.0. Since that rule gives the same answer before and after shuffling, the
analysis should also report how often the model's answers agree with it, so that an unchanged
Task 2 score is not read as evidence for or against the use of the time order.

Two rules without a model, on the 1,600 Task 2 questions of the full test set (`same` mode,
seed 42; 95 % Wilson intervals in the P4-03 tables):

| subset | n | smaller-mean rule: original → `p50` → `p100` | lag-1 rule: original → `p50` → `p100` |
|---|---|---|---|
| all Task 2 | 1,600 | 66.1 → 66.1 → 66.1 % | 56.3 → 43.4 → 38.3 % |
| gold "X is the cause" | 1,200 | 88.1 → 88.1 → 88.1 % | 75.1 → 57.8 → 51.1 % |
| …where the mean rule is right | 1,057 | 100 → 100 → 100 % | 77.0 → 58.4 → 51.0 % |
| …where the mean rule is wrong | 143 | 0 → 0 → 0 % | 60.8 → 53.8 → 51.7 % |
| gold "not causal" | 400 | 0 % (the rules always name a cause) | 0 % |

The lag-1 rule (the series that better predicts the other one step ahead is the cause) loses its
signal in both directional subsets, so order information is present in the mean-rule-right
questions too, not only in the 143 where the mean rule fails. A model that combines both cues
could keep its Task 2 score after shuffling while still using the order on the original input.
P4-03 therefore reports, per task and level, three things kept apart:

- **agreement with the original gold answer** (what `t3-score` computes);
- **temporal sensitivity**: the share of questions whose answer changes between the original and
  the shuffled input, regardless of the gold answer (and the MAE change for Task 3);
- for Task 2, both, on the full subset and on the mean-rule-right and mean-rule-wrong subsets.

"Correctness on the shuffled input" is not reported for Tasks 1, 2 and 4: no gold answer exists
for the shuffled data. For Task 3 the gold future is the real continuation of the original
history, so the MAE is reported against it, as for E0.

## Hypotheses (one sentence per task, written before any run)

- **Task 1 (scenario):** agreement with the original gold answer falls, most at `p100`, because
  spikes, dips and trends described in the options lose their position; it should stay above
  the length-sentence baseline (58.4 % ID / 53.9 % OOD), which the shuffle does not touch.
- **Task 2 (causality):** agreement with the original gold answer changes little at both
  levels, because cues that do not depend on the order, such as the series means, are kept.
- **Task 3 (forecasting):** MAE against the original future rises clearly at `p100`, because
  the shuffled history no longer shows the daily cycle or the last hours before the horizon.
- **Task 4 (decision):** agreement with the original gold answer falls toward the price-rule
  baseline (32.6 % ID / 32.1 % OOD), because the hour-of-day load profile is changed while the
  prices stay in the text.

## Checks on the shared sample

The shared 600-question sample was used (PR #48 id list, `seed=42`): 2 splits × 2 levels × 2
seeds × 2 modes, 16 single-split runs of 300 questions (`same` through `transform`,
`independent` through `shuffle_question`).

- **Drops:** 0, and every question changed.
- **Invariants:** `check_transform` passed every run. For every question, the following hold:
  - the gold answer and id are unchanged;
  - the values of each series are the same multiset, in the order given by the permutation;
  - the text outside the series is identical;
  - options and stated lengths are unchanged;
  - in `same` mode, every Task 2 question keeps its time-step pairs.
- **Positions moved:** the permutation moves 48–50 % of the positions at `p50` and 98–100 % at
  `p100`; the rest are fixed points. The value changes at 42–49 % (`p50`) and 85–98 % (`p100`)
  of the positions; the gap comes from repeated values (Task 4 OOD has many zeros, Task 2 has
  repeated readings).
- **Lag-1 autocorrelation** (mean per task): from 0.53–0.80 before to 0.10–0.25 at `p50`, and
  −0.05 to 0.00 at `p100`.
- **Full official test set** (`same`, seeds 42 and 43): 1,606 ID and 2,448 OOD questions, 0
  drops at both levels; every Task 3 history keeps its values and every gold answer is
  unchanged.
- **Series whose text stays the same:** across the 4 level × seed runs of the full test set,
  10 of 22,616 series (5,654 per run) have the same text after shuffling. The transform moved
  their positions, but the moved positions hold equal values. All 10 are Task 2 series, and in
  every case the question's other series changed, so every question still changed.
  - 4 are the same constant series, series 2 of OOD `531_causality_discovery_test` (60 equal
    values), at both levels and both seeds: no permutation can change it.
  - 6 are `p50` cases of series with 2–3 distinct values, where the half of the positions that
    moved happened to swap equal values: ID `424` (seed 42) and `656` (seed 43); OOD `112`, `347`
    (seed 42) and `437`, `503` (seed 43).

Side-by-side check, 20 questions (5 per task, ID split, both levels, `t3-transform`): for each
series, the first 10 values were compared before and after, together with the gold answer and
the text outside the series. Only the order of the values changed, and the gold answer is
unchanged.

- **Prompt length** (system prompt + problem, Qwen2.5 chat template, TimeOmni-1 tokenizer):
  every prompt of the shared sample fits the configured `max_model_len` of 16,384 tokens (#59),
  before and after shuffling (the token counts do not change). The longest is 5,404 tokens (ID)
  and 5,356 (OOD). At the earlier 4,096, 17 Task 1 questions (11 ID, 6 OOD) were too long,
  including `101_scenario_understanding_test` (4,574 tokens) among the 20 ID test-run questions.

The 20-question model test run (`t3-infer … --set inference.limit=20`) needs a Colab L4 GPU. It
is pending: it runs after this PR is opened and the GPU run is approved.

Environment for the test run: the code must come from this branch. Install the checkout of this
branch in editable mode (`pip install -e .`) or run with `PYTHONPATH=src` from its root, then
check `python -c "import timeomni_t3; print(timeomni_t3.__file__)"` before any command: the path
must lie inside that checkout. Record the SHA-256 of every question file read (the sample and its
shuffled copy) and of every output file.
