# Task 2 · Causality Discovery: onboarding notes (4 Dec)

What I saw reading sample questions from the official test files (`data/download_timeomni.sh`), the official numbers, and how answers are scored. These notes describe the **samples I read** (5–10 per task, more for Task 2), not counts over the whole test set: that is the test-set analysis (P2-01). Nothing from the test set is committed: one shortened example only.

## Official numbers to reproduce

Accuracy on valid answers / success rate, % (TimeOmni-1 paper, README › Reproduction targets):

| Model | T2 ID | T2 OOD |
|---|---|---|
| TimeOmni-1-7B | 69.3 / 99.8 | 64.0 / 99.8 |
| Qwen2.5-7B-Instruct (base) | 21.6 / 99.8 | 26.3 / 100 |

With 3 options, chance is 33.3 % (the paper's chance level for Task 2). Base Qwen is **below chance** on ID while answering almost every question, so it is not guessing at random.

## Splits

- 800 ID + 800 OOD Task 2 questions (1,606 ID / 2,448 OOD over the 4 tasks).
- The split is the **file** (`timeomni1_id_test.json` / `timeomni1_ood_test.json`), not a field in the question. Question ids repeat between the two files (`1_causality_discovery_test` exists in both, as different questions), so a question is identified by `(split, question_id)`.
- In the samples I read, ID and OOD Task 2 questions look the same: same text, same domain, same format. The difference is the **region**: ID = rivers in Eastern Germany, OOD = Bavaria (paper, Appendix D.1).

## What a question looks like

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

Gold (`response`) for this one: `B`, i.e. "SG2W is the cause and 5QZZ is the effect".

- **Domain:** `Hydrology` (river discharge between measuring stations). Source: the **CausalRivers** dataset (paper, Appendix D.1).
- **Context:** the same intro sentence in every Task 2 question I read. Only the station codes, the numbers and the dates change.
- **Station codes:** short codes like `5QZZ`, `SG2W`; they don't name the river or region (they look anonymised).
- **Series:** two series per question, one per station, of the same length: about 62 points each (sampled every 12 hours over a month).
- **Precision:** 2 decimals (e.g. `0.41`, `2.33`).
- **Options:** 3 (A, B, C): *not causal*, *first station causes second*, *second station causes first*, not always in this order (in the paper's example, Table 14, A = cause and B = not causal). The options are at the very end of `problem`, after the series.
- **Gold answer:** the `response` field, a single letter (A/B/C) pointing at one of the options.

## Output format and scoring

The system prompt of the Task 2 questions:

```
Output Format:
<think>Your step-by-step reasoning process that justifies your answer</think>
<answer>Your final answer(Note: Only output a single uppercase letter of the correct option)</answer>
```

So the model writes its reasoning, then one letter (A/B/C) inside `<answer>`.

The official scorer (`eval/utils.py`, `eval/get_score.py`, run unmodified):
- takes the **first** `<answer>…</answer>`; both tags are needed, otherwise the answer is **invalid** (lowers the success rate);
- keeps only letters and spaces, uppercases, and needs an **exact match** with the gold letter. `Option B`, `Answer: B` or `B) …` are **valid but wrong**, so the success rate does not show them;
- reports per task `valid_score` (what the paper reports), `overall_score` (invalid counted as wrong) and `success_rate`. Its extra "overall" row averages accuracies and MAEs together: ignore it;
- needs `task_type` to be one of the 4 TimeOmni names.

Inference (`eval/inference.py`): temperature 0.1 and top_p 0.001 (effectively greedy), `max_tokens` = `max_model_len` (4,096), test data shuffled with seed 42 before splitting into chunks, and resume by counting lines (not by id), so every model × condition needs its own output folder.

## What this means

### My parts
- **Reproduction analysis (P1-03):** every Task 2 question is Hydrology with the same text, so a breakdown by domain says nothing. Look at ID vs OOD (Eastern Germany vs Bavaria: a change of region, not of task), series length and the kind of gold answer (not causal vs a direction) instead, and compare with chance (33.3 %), the most-common-letter baseline (from P2-01) and base Qwen.
- **Remove the reasoning (P1-04):** the prefill has to match the format above: `<think>` closed empty, then `<answer>` opened, so the model only writes the letter and `</answer>`. Save `pred_rat = PREFILL + generated_text`, keep this system prompt, same prefill for base Qwen.

### For the teammates (expectations, to check with real runs)
- **Remove the numbers (Parsa):** without the series, nothing about the question is left (fixed text, anonymised codes), so Task 2 should drop to about chance. Clearly above chance would point to a shortcut.
- **Remove the context (Erfaneh):** the context is a fixed sentence, but **not a pure control**: it is the only place that says the series are *river discharge*. Domain rules such as "small rivers flow into big ones" (so the smaller station is likely the cause) need that information, so removing it may lower accuracy if the model uses that knowledge. A drop would say the model reasons with the domain, no drop that it only compares the series.
- **Shuffle the time order (Hamidreza):** causality between stations depends on which station's peaks come first, so Task 2 should be sensitive to shuffling if the model really uses the timing.

## Open questions
- [ ] Option order: the paper's example (Table 14) has A = cause, B = not causal, while my example has A = not causal, so the order seems to change between questions. Parsa confirms it in the test-set analysis (P2-01).
- [ ] Is the gold balanced between A/B/C and between "not causal" and the two directions? Left for P2-01; it decides the baselines (most common letter).
- [ ] Are all series about 62 points with 2 decimals, or are there shorter ones / other precisions? (P2-01)
- [x] How were Task 2's ID and OOD built? By region: ID = Eastern Germany, OOD = Bavaria (paper, Appendix D.1).
- [x] Does Task 2 come from the CausalRivers dataset? Yes (paper, Appendix D.1). So TSRBench questions built from CausalRivers may overlap with the data TimeOmni-1 was trained on: Parsa's P2-06 check, with a named reason and a count for any dropped question.
- [ ] Why is base Qwen below chance on ID (21.6 %)? Check its answers once the reproduction run (P1-02) is done.
