# P1-07 · TSAQA conversion: decisions and counts (20 Dec)

Source: Hugging Face `TSAQA/TSAQA-Benchmark`, revision `883dcb0f96e0d1c8fd3806f35548ff1f2058a9cd`, file `test.parquet` (42,000 questions, MIT). The converter pins the file's SHA-256 (`08946f6c…1594`, the same value as `data/download_tsaqa.sh`) and refuses any other file, because question ids are row numbers of this file. Code: `src/timeomni_t3/nioosha/tsaqa.py`, config `configs/e5_tsaqa.yaml`. Feasibility: `tsaqa-feasibility.md` (go).

The converter follows the TSRBench one (`src/timeomni_t3/parsa/tsrbench.py`) and imports its pool split, sampler, few-shot text and token count.

All numbers below come from the converter run on the real file (Qwen2.5 tokenizer, TimeOmni's choice-task system prompt, Qwen chat template, `max_model_len` 16,384, seed 42). Counts only, no question text, except the one shortened example at the end.

## Decisions

Items marked **(proposed)** are my choices. Please confirm or change them in review. No run has used the sample yet, so it can still change.

1. **Series.** `input_ts`, exactly as stored (z-scored, at most 4 decimals), written `Time series: [v1, v2, …]`. Not `raw_ts`. The text is never reformatted: in all 350 sample questions the series is byte for byte the stored one.
2. **Two series in `comparison`.** Written `Time series 1: […]` and `Time series 2: […]`. The questions already use these names.
3. **Context (proposed).** `meta_info` is one description in 3 tasks and a JSON list in the other 3.
   - `comparison`: 2 descriptions, one per series. Each is written after its series (`Context of time series 1: …`).
   - `data_transformation` and `temporal_relationship`: 2 or 4 descriptions. Only the first describes the input series. The others describe the sources of the wrong choices. The converter shows **only the first**.
   - Evidence: some series also appear in a question with one known source. For those, the first entry was the input's source in 16 of 16 questions, and in `comparison` entry *i* was the source of series *i* in 15 of 15.
   - The order of the list gives no cue: "pick the choice whose description repeats" scores 24.4–25.2 % in the three strata with 4 descriptions (chance 25 %).
4. **Answer instruction (proposed).** The sentence "Respond ONLY with the letter of the correct choice (…)" is removed. It contradicts TimeOmni's system prompt, which asks for reasoning first. It was present in all 35,965 converted questions (5 variants) and removed from all of them: 350 of 350 in the sample.
5. **True-or-false letters: `A` / `B`, not `T` / `F` (proposed, differs from the first plan).** `T: True.` / `F: False.` become `A. True.` / `B. False.`, and the gold answer is mapped the same way. 17,942 questions.
   - The official scorer would accept `T` / `F`: it compares letters only.
   - The shared parser does not. It reads an option only if its letter comes after the previous one, so it reads `T` and misses `F`. Written the other way round it reads both, but reports `options_not_consecutive`.
   - Remove-the-numbers drops every question with that issue. With `T` / `F`, 6 of the 12 strata would lose the no-numbers condition.
   - No true-or-false question mentions the letter `T` or `F` in its own text (0 of 17,942), so the new letters contradict nothing.
6. **Options.** An `Options:` line, then `A. text`, `B. text`, … like TimeOmni's questions. The benchmark's `Choices:` / `A: text` layout is not read by the shared parser.
7. **Ids.** TSAQA has no id field. The id is the row number in `test.parquet`: `tsaqa_test_000123`.
8. **Strata.** `source_category` = `task/question_type`, 12 strata. The `ordering` questions are split by their answer: `ordering_letter` (one letter), `ordering_true_or_false`, and `ordering` (an ordering, dropped).
9. **Sample: equal share per stratum (proposed).** 350 / 12 = 29 per stratum, 30 for the first two in name order. This is TSRBench's sampler. It gives every stratum enough questions to report on its own. It is not TSAQA's own mix: `temporal_relationship` has 4 strata, so it is 116 of the 350 questions. Report per stratum; an overall average needs this sentence next to it.
10. **Domain.** The `domain` field is a plain string in 3 tasks and a JSON list in the other 3. The converter writes the domain if the question has exactly one, else `mixed`. In the sample: 184 `mixed`, 166 with one of the 13 domains.
11. **Length.** TSRBench's rule: drop if the prompt is longer than `max_model_len` − 2,048 (= 14,336). Reasons `too_long` and `too_long_fewshot`. Both are 0 here.
12. **Few-shot.** 3 solved examples, answers only (`Correct answer: X`): TSAQA has no gold reasoning. The examples go in `problem`, never in `system`.
    - The pool is split off first: 10 questions per stratum, 120 in all. They are never evaluated.
    - Questions that share an input series stay on the same side. A question that still shares a series with a pool question of another stratum is dropped (`shares_series_with_pool`, 7).
    - Every question of a stratum gets the same 3 examples: short ones, with different gold letters where possible.
    - A question whose few-shot prompt is too long would be dropped from every condition, so the three conditions stay paired. None is.
13. **File order (proposed).** The sample file cycles through the strata: one question of each, then the second of each, and so on. The id list and the few-shot file have the same order. Reason: the 20-question test takes the first 20 questions, and all TSAQA questions share one `task_type`. In id order they would all be anomaly detection.
14. **The committed id list is protected.** `t3-convert` refuses to overwrite `data/splits/tsaqa_test_seed42.txt` with a different sample. To change the sample on purpose, delete the file first.

## Counts per stratum

`n` = rows in the file. Drops in order: ordering answers and duplicates → `identical_options` → `too_long` → few-shot pool → `shares_series_with_pool` → `too_long_fewshot`. `available` = left for sampling. Chance = mean of 1 / (number of options) over the sample. Top letter = share of the most common gold letter in the sample (the "always that letter" baseline); in true-or-false strata `A` is True and `B` is False. Tokens = median (max) prompt length in the sample.

| Stratum | n | duplicate_copy | identical_options | too_long | pool | shares_series_with_pool | too_long_fewshot | available | sample | options | chance % | top letter % | tokens zero-shot | tokens 3-shot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anomaly_detection/true_or_false | 6,000 | 51 | 0 | 0 | 10 | 0 | 0 | 5,939 | 30 | 2 | 50.0 | A 56.7 | 596 (1,927) | 1,696 (3,027) |
| characterization/multiple_choices | 2,997 | 0 | 0 | 0 | 10 | 1 | 0 | 2,986 | 30 | 4 | 25.0 | **A 50.0** | 1,003 (2,126) | 2,521 (3,644) |
| characterization/true_or_false | 3,003 | 0 | 0 | 0 | 10 | 1 | 0 | 2,992 | 29 | 2 | 50.0 | A 62.1 | 1,062 (2,117) | 2,637 (3,692) |
| classification/multiple_choices | 6,000 | 6 | 0 | 0 | 10 | 0 | 0 | 5,984 | 29 | 2–4 | 46.6 | B 58.6 | 1,132 (2,545) | 4,132 (5,545) |
| comparison/multiple_choices | 3,055 | 0 | 1 | 0 | 10 | 4 | 0 | 3,040 | 29 | 4 | 25.0 | **A 44.8** | 2,782 (4,035) | 7,204 (8,457) |
| comparison/true_or_false | 2,945 | 0 | 0 | 0 | 10 | 1 | 0 | 2,934 | 29 | 2 | 50.0 | **A 69.0** | 1,740 (4,160) | 5,096 (7,516) |
| data_transformation/multiple_choices | 2,998 | 0 | 4 | 0 | 10 | 0 | 0 | 2,984 | 29 | 4 | 25.0 | A/C 31.0 | 2,843 (3,967) | 9,167 (10,291) |
| data_transformation/true_or_false | 3,002 | 0 | 0 | 0 | 10 | 0 | 0 | 2,992 | 29 | 2 | 50.0 | A 62.1 | 1,051 (1,592) | 3,826 (4,367) |
| temporal_relationship/multiple_choices | 1,966 | 0 | 1 | 0 | 10 | 0 | 0 | 1,955 | 29 | 4 | 25.0 | B/C 27.6 | 1,482 (3,009) | 4,446 (5,973) |
| temporal_relationship/ordering_letter | 1,013 | 0 | 2 | 0 | 10 | 0 | 0 | 1,001 | 29 | 4 | 25.0 | C 34.5 | 1,560 (3,034) | 3,598 (5,072) |
| temporal_relationship/ordering_true_or_false | 987 | 0 | 0 | 0 | 10 | 0 | 0 | 977 | 29 | 2 | 50.0 | B 51.7 | 1,043 (2,039) | 3,811 (4,807) |
| temporal_relationship/true_or_false | 2,056 | 0 | 0 | 0 | 10 | 0 | 0 | 2,046 | 29 | 2 | 50.0 | A 62.1 | 1,034 (2,110) | 2,906 (3,982) |
| temporal_relationship/ordering (answer is an ordering) | 5,978 | – | – | – | – | – | – | 0 | 0 | | | | | |
| **Total** | **42,000** | **57** | **8** | **0** | **120** | **7** | **0** | **35,830** | **350** | | 39.3 | | 1,307 (4,160) | 3,774 (10,291) |

Drops by reason: `answer_not_single_letter` 5,978 · `duplicate_copy` 57 · `duplicate_conflicting_answers` 0 · `identical_options` 8 · `too_long` 0 · `shares_series_with_pool` 7 · `too_long_fewshot` 0.
Check: 5,978 + 57 + 8 + 7 + 120 + 35,830 = 42,000. The converter makes this check itself on every run and stops if a row is not accounted for.

Notes on the drops:
- **Ordering answers: 5,978**, as expected.
- **Duplicates: 57, not 210.** A duplicate is a row with the same prompt as an earlier row (series, context and question). 210 was the first count, which ignored the context; the feasibility note corrected it to 57. The first row of each group is kept. No kept group disagrees on the gold answer.
- **Identical options: 8.** The options are already identical in TSAQA's own data; the converter does not change them. Ids: `tsaqa_test_019718`, `028172`, `033228`, `035331`, `035694`, `035703`, `036496`, `037605`. Seven have series as choices; `028172` has text choices (A = B and C = D).
- **Length: 0.** No zero-shot or 3-shot prompt is longer than 14,336 tokens. The longest 3-shot prompt in the sample is 10,291 tokens, which leaves 6,093 for the answer.

## Series inside the questions (for the open remove-the-numbers decision)

This is a team decision and is not settled here. The table shows what the shared parser reads today, checked by running remove-the-numbers (level `none`) on the 350 sample questions: 350 changed, 0 dropped.

| Stratum | Converted questions | In the sample | Extra series | How the parser reads it | Remove-the-numbers today |
|---|---|---|---|---|---|
| data_transformation/multiple_choices | 2,998 | 29 | 4 choices | options | input removed, 4 choices stay |
| temporal_relationship/multiple_choices | 1,966 | 29 | 4 choices | options | input removed, 4 choices stay |
| temporal_relationship/ordering_letter | 1,013 | 29 | 4 choices | options | input removed, 4 choices stay |
| data_transformation/true_or_false | 3,002 | 29 | 1 candidate in the question text | second series | both removed |
| temporal_relationship/true_or_false | 2,056 | 29 | 1 candidate in the question text | second series | both removed |
| temporal_relationship/ordering_true_or_false | 987 | 29 | 1 candidate in the question text | second series | both removed |
| comparison (both strata) | 6,000 | 58 | second input series | two series | both removed |

- **Series as choices: 5,977 questions** in three strata (87 in the sample). No other stratum has them.
- **New for the team:** the true-or-false versions of the same two tasks hold a candidate series too, in the question text (6,045 questions, 87 in the sample). The team question so far named only the choices. Today the two versions are treated differently: the multiple-choice questions keep their 4 choice series, the true-or-false ones lose the candidate.
- The other 6 strata have one series and nothing else. After level `none` no number list is left in them.

## Format-cue check

In TSRBench a format difference between the options pointed to the gold answer. Here it does not.

- The choices and the input series are stored in the same format (z-scored, at most 4 decimals, trailing zeros dropped). The converter keeps both as stored.
- Rule "guess among the choices with the same most decimals as the input": 26.1 % (`data_transformation/multiple_choices`), 25.7 % (`temporal_relationship/multiple_choices`), 26.0 % (`ordering_letter`) over all converted questions; 24.4 / 25.3 / 25.9 % in the sample. Chance is 25 %.
- Length: in all 5,977 questions the 4 choices have the same number of values. No cue.
- Context list: no cue (decision 3).
- One row has an invisible control character before each choice text. It is removed (0 control characters in the converted questions).
- Number lists in the text: the self-check found none outside the series, the candidates and the choices. It ran on all 35,965 converted questions: the shared parser finds exactly the rendered series and options, the gold letter is one of the options, and no question has a parser issue that blocks remove-the-numbers.

## 10 questions checked by eye

I compared 10 converted sample questions with their source rows: positions 13–22 of the sample file, one per stratum for 10 of the 12 strata (`tsaqa_test_006218`, `012345`, `012595`, `000461`, `024518`, `024089`, `030167`, `030162`, `018340`, `036117`).

For each one I checked:
- the gold letter (true-or-false: `T` → `A`, `F` → `B`; the others unchanged): 10 of 10 right;
- the series: the same text as `input_ts`, same number of values, `[v1, v2, …]`;
- the context: the one description, the two per-series descriptions (`comparison`), or the first of the list;
- the question text: complete, the answer instruction gone, nothing else removed;
- the options: all present, in order, same text; series choices unchanged;
- the system prompt: TimeOmni's choice-task prompt;
- the few-shot version: 3 examples of the same stratum, then the same question, same gold answer.

All 10 passed. Over all 350, a script confirmed the gold letters and the stored series text.

One thing I noticed: the 3 anomaly-detection examples and the checked question all come from the same source dataset, with series of the same length. They are different series, so the "no shared series" rule holds. But windows cut from one recording can overlap, and the rule does not see that. See "Open".

## Sample and what we report

- **Sample:** 350 questions, seed 42, ids in `data/splits/tsaqa_test_seed42.txt`. Files: `data/questions/tsaqa_test.json` (zero-shot, 0.8 MB) and `tsaqa_test_fewshot3.json` (the same 350 questions with 3 examples, 2.1 MB). `tsaqa_test__no_numbers_none_s42.json` comes from `t3-transform`. A second `t3-convert` run gives byte-identical files. One run takes about 3.5 minutes on a laptop (most of it is counting few-shot tokens).
- **Baselines:** chance and the top-letter baseline per stratum, from the table. Chance over the sample is 39.3 %, not 25 %. Several strata have a strong top letter (`comparison/true_or_false` 69.0 %, `characterization/true_or_false` 62.1 %).
- **Per stratum:** 29 questions give a 95 % margin of about ±18 points. Conclusions at group level only.
- **Paired comparisons:** zero-shot, few-shot and no-numbers all use the same 350 questions.
- **Similar sources:** 145 of the 350 questions contain a source that is similar to a TimeOmni-1 training source (see the feasibility note). Report them on a separate row.
- **Label noise:** `characterization` and `comparison` were labelled by LLMs (human agreement 91.2 % / 87.4 %), so their ceiling is below 100 %.
- **Published numbers:** not comparable. TSAQA's overall score includes the ordering-answer questions and uses its own mix.

## Extension B rules (from the TSRBench note) and how TSAQA meets them

1. *Series in options use the question's number format.* Met without reformatting: both are stored alike, and the cue check is at chance.
2. *One length rule, with counts.* Same rule; 0 dropped.
3. *No number list in the context may look like a series.* Checked on every question (parser series = rendered series).
4. *Few-shot examples go in `problem`.* Yes; `system` is unchanged.
5. *All options differ.* 8 questions dropped.

## Open

- **To confirm in review:** `A` / `B` for true-or-false (5), the answer instruction (4), the first context only (3), equal share per stratum (9), the file order (13).
- **Remove-the-numbers** on the 6 strata with an extra series (table above): team decision with Parsa.
- **Overlapping windows.** Pool and sample never share an identical input series. Two different windows of one recording can still overlap. I did not measure this.
- **The 20-question test** takes the first 20 questions of the file, because `inference.limit` cycles through `task_type` and every converted question has the same one. The file order (13) makes these 20 cover all 12 strata. A shared fix would be to cycle through `source_category` when it is set.
- **Few-shot examples for `classification`** come from other source datasets than most questions (60 sources, 3 examples per stratum). They show the format, not the classes.
- **Runtime.** `max_tokens` = `max_model_len` = 16,384, so a looping model can write very long answers. The 20-question test measures this.

## To run on a GPU

```bash
bash data/download_tsaqa.sh                                 # pinned revision + SHA-256 check
uv run t3-convert --config configs/e5_tsaqa.yaml            # needs pyarrow, tokenizers and .hf/tokenizers/qwen2.5-7b-instruct
# refuses if data/splits/tsaqa_test_seed42.txt holds a different sample: delete it only to change the sample on purpose

# 20-question test (12 strata + 8), both models
uv run t3-infer --config configs/e5_tsaqa.yaml --set inference.limit=20
uv run t3-infer --config configs/e5_tsaqa.yaml --set inference.limit=20 --set condition.name=few_shot

# no-numbers copy for the later runs
uv run t3-transform --config configs/e5_tsaqa.yaml --set condition.name=no_numbers --set condition.level=none
```

In the test, check: the run starts with 3-shot prompts of up to 10,291 tokens, how long the answers are, the share of valid answers, and the time per question.

## One example (shortened)

Row 12,000 of `test.parquet` (the example in the feasibility note), gold `F`:

```
Time series: [-0.6111, -0.6111, 0.6326, -0.6111, …]
Context: A numerical sequence of hourly aggregated Uber pickup counts … for a single New York City taxi zone …
Does the time series exhibit constant variance throughout, indicating no change in volatility, along with a clearly defined global shape?
Options:
A. True.
B. False.
```

`question_id` = `tsaqa_test_012000`, `response` = `B`, `source_category` = `characterization/true_or_false`, `domain` = `transport`.
