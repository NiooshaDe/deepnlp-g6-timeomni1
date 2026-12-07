# TSAQA feasibility check (P1-06, 7 Dec)

**Decision: go.** TSAQA is usable for Extension B. 36,022 of the 42,000 test questions have a single-letter gold answer that the official scorer accepts; we need about 350. The 5,978 "puzzling" questions whose answer is an ordering are left out.

Source: Hugging Face `TSAQA/TSAQA-Benchmark`, paper arXiv 2601.23204 (v2, 5 Jun 2026). All counts below are over the whole `test.parquet` (downloaded 7 Dec into `data/raw/tsaqa/`, not committed).

## Checklist

| Check | Result |
|---|---|
| License | MIT (`LICENSE` in the dataset repo); not gated. The paper itself is CC BY 4.0. |
| Download | Three parquet files: train 287 MB, val 39 MB, test 80 MB. Only test is downloaded so far. |
| Size | 210,000 questions in total, split 70 / 10 / 20; **test = 42,000**. |
| Format | Closed questions with lettered choices: true-or-false, multiple choice, and "puzzling" (ordering). |
| Categories | 6 tasks × 3 question types, 13 domains (below). |
| TimeOmni-1 already reported? | **No.** The paper does not mention TimeOmni-1 or Qwen2.5. It reports GPT-4.1, GPT-4o, Claude-3.5-Sonnet, Gemini-2.5-Flash, Qwen3-8B, LLaMA-3.1-8B, Ministral-8B, three ~1B models, and two time-series models (ChatTime, ChatTS). |

Nearest published reference point for our base model: Qwen3-8B zero-shot, 51.04 % overall (their overall includes the puzzling questions, ours will not, so the numbers are not directly comparable).

## Fields

`task`, `question_type`, `input_ts`, `meta_info`, `question`, `answer`, `domain`, `dataset`, `raw_ts`. No nulls or empty values. **There is no id field.**

- `input_ts`: the series as text, `[v1, v2, …]`, z-scored, 4 decimals, 32–256 values. For `comparison` it holds two series (`[[…], […]]`).
- `raw_ts`: the same series at full precision. We use `input_ts`, which is what the benchmark shows the model.
- `meta_info`: one or two sentences of context about where the series comes from.
- `question`: the question, an answer instruction ("Respond ONLY with the letter of the correct choice …") and the choices.
- `answer`: `A`–`D`, `T` / `F`, or an ordering such as `C,A,B,D`.

## Questions per task and question type (test)

| Task | Multiple choice | True-or-false | Ordering | Total |
|---|---|---|---|---|
| anomaly_detection | 0 | 6,000 | 0 | 6,000 |
| classification | 6,000 | 0 | 0 | 6,000 |
| characterization | 2,997 | 3,003 | 0 | 6,000 |
| comparison | 3,055 | 2,945 | 0 | 6,000 |
| data_transformation | 2,998 | 3,002 | 0 | 6,000 |
| temporal_relationship | 1,966 | 2,056 | 7,978 | 12,000 |
| **Total** | 17,016 | 17,006 | 7,978 | 42,000 |

The 7,978 rows labelled `ordering` are three different things:

| Gold answer | Count | Usable? |
|---|---|---|
| an ordering of A, B, C, D (24 different ones) | 5,978 | no: not a single letter |
| one letter A–D ("which choice is the future continuation?") | 1,013 | yes |
| T / F ("is this patch the future continuation?") | 987 | yes |

## Options per question

- True-or-false: always 2 (`T: True.` / `F: False.`).
- Multiple choice: 4, except `classification`, which has 2 (4,591 questions), 3 (535) or 4 (874).

So questions have 2, 3 or 4 options. Chance is the average of 1 / (number of options) over the sampled questions, not 25 %.

## Gold answers are not balanced

| Task · type | Most common answer | Share |
|---|---|---|
| classification · multiple choice | B | 3,331 / 6,000 = 56 % |
| characterization · true-or-false | T | 1,913 / 3,003 = 64 % |
| comparison · true-or-false | T | 1,803 / 2,945 = 61 % |
| comparison · multiple choice | A | 1,278 / 3,055 = 42 % |
| characterization · multiple choice | B | 1,074 / 2,997 = 36 % |
| anomaly_detection, data_transformation, temporal_relationship | – | roughly balanced |

We report both baselines: chance and "always the most common letter".

## Domains

13 after cleaning: energy, transport, healthcare, sales, finance, nature, web, it, biomedical, environmental sensing, manufacturing, synthetic, robotics.

The `domain` field is a plain string for some tasks and a JSON list for others (`["energy", "transport"]`): 2,082 distinct raw values, and 13,525 rows mix more than one domain (the distractor series come from other datasets). It is not a usable stratification key as it is.

## Decisions for the conversion (P1-07)

1. **Drop the 5,978 ordering-answer questions.** Reason name: `answer_not_single_letter`. Everything else is kept.
2. **Stratify by `task` × `question_type`** and store that in `source_category` (e.g. `characterization/true_or_false`). `domain`: the single domain where there is one, `mixed` otherwise.
3. **Question id:** the row number in `test.parquet` (e.g. `tsaqa_test_000123`), because the benchmark has none.
4. **Remove exact duplicates before sampling:** 210 rows repeat the same task, type, series and question.
5. **True-or-false letters (team decision):** keep `T` / `F` as the option letters (the scorer accepts any letter, and the gold answer stays as released), or relabel to `A` / `B` like TimeOmni's own questions. Proposal: keep `T` / `F`.
6. **Answer instruction (team decision):** each question says "Respond ONLY with the letter of the correct choice", which contradicts TimeOmni's system prompt (reasoning first, then the answer). Proposal: remove that sentence in the conversion and count how many questions it was removed from.

## Things to watch

- **Prompt length:** series + context + question is at most 5,309 characters (median 1,687; 1,847 questions over 4,000). The official TimeOmni problems go up to 7,798 characters and run with `max_model_len` 4096, so zero-shot should fit, but TSAQA text is mostly numbers. Count tokens with the model's tokenizer before the 20-question test run. Few-shot (3 examples) needs the larger limit already planned (16,384).
- **"Remove the numbers" condition:** in `data_transformation` and `temporal_relationship` the choices themselves are series, and `comparison` has two input series. The shared transform has to handle series inside the choices, or these questions lose their options.
- **Label quality:** `characterization` and `comparison` questions were written and labelled by LLMs (majority vote of three models). In the paper's human check, experts agreed with 91.2 % (characterization) and 87.4 % (comparison) of the labels, so accuracy on these two tasks has a ceiling below 100 %.
- **Normalised values:** every series is z-scored, unlike TimeOmni's series, which keep their units. Worth one sentence in the report.

## One example (shortened)

```
task: characterization · question_type: true_or_false · domain: transport · answer: F
meta_info: A numerical sequence of hourly aggregated Uber pickup counts … for a single New York City taxi zone …
input_ts:  [-0.6111, -0.6111, 0.6326, -0.6111, …]
question:  Does the time series exhibit constant variance throughout, indicating no change in
           volatility, along with a clearly defined global shape?
           Respond ONLY with the letter of the correct choice (T or F).

           Choices:
           T: True.
           F: False.
```
