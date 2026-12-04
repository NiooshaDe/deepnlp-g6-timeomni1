# Task 2 · Causality Discovery: test-set notes (onboarding, 4 Dec)

What the official Task 2 test questions look like, and what that means for the reproduction (P1-02, P1-03), the prefill (P1-04) and the teammates' Extension A parts.

Source: the official test files downloaded with `data/download_timeomni.sh` (`timeomni1_id_test.json`, `timeomni1_ood_test.json`), all Task 2 questions counted, plus 5–10 questions per task read by hand. Nothing from the test set is committed: counts and one shortened example only.

## Official numbers to reproduce

Accuracy on valid answers / success rate, % (TimeOmni-1 paper, README › Reproduction targets):

| Model | T2 ID | T2 OOD |
|---|---|---|
| TimeOmni-1-7B | 69.3 / 99.8 | 64.0 / 99.8 |
| Qwen2.5-7B-Instruct (base) | 21.6 / 99.8 | 26.3 / 100 |

Base Qwen is **below chance** (33.3 %) on ID while answering almost every question, so it is not guessing at random: it is biased towards a wrong kind of answer. A model that always answers "not causal" would get exactly 25 % (see *Gold answers* below). Worth checking in our own runs.

## Size and splits

- 800 ID + 800 OOD questions (1,606 ID / 2,448 OOD in total over the 4 tasks).
- The split is the **file**, not a field: no question has an `id` / `ood` field, and question ids repeat between the two files (`1_causality_discovery_test` exists in both, as different questions). Always identify a question by `(split, question_id)`.
- Domain: `Hydrology` for all 1,600 questions.
- One system prompt for all 1,600 questions (below).

## What a question looks like

Every `problem` follows the same template; only the station codes, numbers, dates and option order change:

```
You are given two time series related to river discharge measurements, expressed in m^3/s.
Through causal discovery methods, we aim to identify potential causal relationships between
different measuring stations from time-series data alone. The time series of 5QZZ is: [0.9,
0.86, 0.68, 0.7, 1.22, …]. The time series of SG2W is [0.41, 0.36, 0.27, …]. Please identify
the causal relationships between the two measurement stations? The data is collected every
12 hours from 2020-05-01 to 2020-05-31 totally 62 points each series.


Options:
A. 5QZZ and SG2W are not causal.
B. SG2W is the cause and 5QZZ is the effect.
C. 5QZZ is the cause and SG2W is the effect.
```

Gold (`response`) for this one: `B`. The options are at the very end of `problem`, after the series.

### Context
- The intro sentence is **identical in all 1,600 questions**, and so is the question sentence. It carries no information about the particular question.
- The only text that changes: the two station codes, the dates, and the number of points.
- Small template quirk: the first series is introduced with `is:`, the second with `is` (no colon), in every question.

### Station codes
- 4-character codes (letters, sometimes one digit), apparently anonymised: ~1,590 different codes per split for 800 questions, so almost every question uses a new pair. A code says nothing about the river or region.
- 5 station pairs appear twice within each split (other dates, other questions).
- 100 codes appear in both splits, but with different values and dates; no identical question or identical series is shared between ID and OOD. So it looks like reused labels, not leakage.

### The series
- Two series per question (one per station), always of **equal length**, sampled **every 12 hours** over about one month.

| Points per series | ID | OOD |
|---|---|---|
| 62 | 457 | 429 |
| 60 | 272 | 292 |
| 58 | 14 | 16 |
| 56 | 57 | 55 |
| 42 | – | 5 |
| 24 | – | 2 |
| 21 | – | 1 |

- **Precision:** 2 decimals (796 / 800 ID, 787 / 800 OOD); the rest are whole numbers only.
- **Values:** discharge in m³/s, never negative, from 0 up to 1,894 (ID) / 920 (OOD). Most values are small: median 1.47 (ID) vs 0.54 (OOD), so OOD stations are smaller rivers on average.
- **Dates:** start years 2019–2023 in both splits (ID 167 / 188 / 137 / 142 / 166, OOD 154 / 164 / 154 / 186 / 142 for 2019–2023).
- **Length:** a whole `problem` is 1,126–1,368 characters (ID) and 861–1,391 (OOD). Even if every character were one token, Task 2 prompts stay far below the 4,096-token limit, so truncation is not a concern for Task 2 prompts (the model's reasoning can still run long).

### Options
- **Always 3 options**, A–C, in all 1,600 questions. That's why the paper puts chance at 33.3 % (not 25 %).
- The three options are always the same three relations: *not causal*, *first station causes second*, *second station causes first*.
- The **order is shuffled**: all 6 orders occur, each in 113–150 questions per split. "A" is not always "not causal".

### Gold answers

By letter:

| | A | B | C | Most common letter |
|---|---|---|---|---|
| ID | 270 | 244 | 286 | C = 35.8 % |
| OOD | 256 | 277 | 267 | B = 34.6 % |

By relation (what the letter means):

| | not causal | first → second | second → first |
|---|---|---|---|
| ID | 200 (25 %) | 297 (37.1 %) | 303 (37.9 %) |
| OOD | 200 (25 %) | 302 (37.8 %) | 298 (37.3 %) |

- Exactly 25 % of the questions are "not causal" in both splits; the two directions share the rest about equally.
- **Baselines** for the analysis: chance 33.3 %; most common letter ~35 %; always answering one fixed direction ~37–38 %; always "not causal" 25 %. A score has to beat all of them to mean anything.

## Output format and scoring

The system prompt (identical for all Task 2 questions):

```
Output Format:
<think>Your step-by-step reasoning process that justifies your answer</think>
<answer>Your final answer(Note: Only output a single uppercase letter of the correct option)</answer>
```

The official scorer (`eval/utils.py`, `eval/get_score.py`, run unmodified):
- takes the **first** `<answer>…</answer>`; both tags are needed, otherwise the answer is **invalid** (lowers the success rate);
- keeps only letters and spaces, uppercases, and needs an **exact match** with the gold letter. `Option B`, `Answer: B` or `B) …` are therefore **valid but wrong**: the success rate does not show them. We need a separate count of valid answers that are not a single letter;
- reports per task `valid_score` (what the paper reports), `overall_score` (invalid counted as wrong), `success_rate` and sample counts. The extra "overall" row averages accuracies and MAEs together: ignore it (`t3-score` skips it);
- needs `task_type` to be one of the 4 TimeOmni names (otherwise `ValueError`).

## Inference settings (official `eval/inference.py`)

- temperature 0.1 and top_p 0.001: effectively greedy; `max_tokens` = `max_model_len` (4,096).
- The test data is shuffled with seed 42 before being split into chunks.
- Resume counts the lines already written and skips that many questions (not by id): every model × condition needs its own output folder (`t3-infer` does this and refuses a folder with other settings).
- Output length in tokens is computed but only printed. Plan: count tokens afterwards from `pred_rat` with the model's tokenizer.

## What this means

### My reproduction analysis (P1-02, P1-03)
- No breakdown by domain or context: everything is Hydrology with one fixed text. Break down instead by **ID vs OOD**, **series length** (62 / 60 / 58 / 56, and the few short OOD ones), **gold relation** (not causal vs a direction) and **option position** (is the model biased towards a letter or a position?).
- Compare every score with the baselines above, and with base Qwen.
- Look at base Qwen's answers: which relation does it pick so often that it ends up below chance?
- Error types from ~30 wrong answers: wrong direction vs "not causal" confusions, and whether the reasoning matches the answer.

### Remove the reasoning (P1-04, prefill)
- The prefill has to match the format above: `<think>` closed empty, then `<answer>` opened, so the model only writes the letter and `</answer>`.
- Save `pred_rat = PREFILL + generated_text`; keep this system prompt unchanged; same prefill for base Qwen.

### For the teammates
- **Remove the numbers (Parsa, P2-02 / P2-05):** without the series nothing about the question is left (fixed text, anonymised codes), so Task 2 should drop to about chance. Clearly above chance would mean a shortcut (option order, wording, dates). Baselines: chance and most common letter, as above.
- **Remove the context (Erfaneh, P3-03 / P3-04):** the context is the same sentence in every question, so removing it should change almost nothing on Task 2: a good control. A drop would mean the model depends on the template, not on its meaning.
- **Shuffle the time order (Hamidreza, P4-02 / P4-03):** causality between stations depends on which station's peaks come first, so Task 2 should be very sensitive to shuffling, if the model really uses the timing.
- **Test-set analysis (Parsa, P2-01):** the same counts are needed for the other three tasks (options per question, gold balance, series length, precision).

## Open questions
- [ ] How were Task 2's ID and OOD built? In the text they look the same (same template, domain, years, 12-hour sampling); the paper's data section / appendix should say (other basins or stations?).
- [ ] Does Task 2 come from the CausalRivers dataset (river discharge, causal pairs between stations)? If yes, any TSRBench questions built from CausalRivers may overlap with TimeOmni-1's training data (Parsa's P2-06 check).
- [ ] Why does base Qwen land below chance on ID (21.6 %)? Check its answer distribution once P1-02 has run.
- [ ] Do we drop any Task 2 question? None so far; every dropped question needs a named reason and a count.
