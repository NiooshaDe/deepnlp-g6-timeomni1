# TSAQA feasibility check (P1-06, 7 Dec, updated 9 and 11 Dec)

**Decision: go.** TSAQA is usable for Extension B. After dropping the questions whose answer is an ordering and the duplicate copies, **35,965** of the 42,000 test questions remain; we need about 350. Two points need a team decision before the conversion (P1-07): the context length for zero-shot (below, [Token lengths](#token-lengths)) and the proposals in [Proposals for the conversion](#proposals-for-the-conversion-p1-07).

Source: Hugging Face `TSAQA/TSAQA-Benchmark`, paper arXiv 2601.23204 (v2, 5 Jun 2026).

**Every number below** comes from one script over the whole test file, except the lines marked *(card)*, which come from the dataset card:

```bash
bash data/download_tsaqa.sh            # pinned revision + SHA-256 check
python -m timeomni_t3.nioosha.tsaqa_check
```

The script's docstring lists the tokenizer files it needs (no model weights). It prints Markdown and writes nothing.

## Version

| | |
|---|---|
| Dataset revision | `883dcb0f96e0d1c8fd3806f35548ff1f2058a9cd` (Hugging Face commit) |
| `test.parquet` SHA-256 | `08946f6c3e5ee636eda60f5bc920fbda45c7d50ac083286431aba896f4531594` |

Question ids will be row numbers of this file, so the committed id list only makes sense against it. `data/download_tsaqa.sh` downloads exactly this file and stops if the checksum differs.

## Checklist

| Check | Result |
|---|---|
| License | MIT (`LICENSE` in the dataset repo); not gated. The paper itself is CC BY 4.0. |
| Download | Three parquet files *(card)*: train 287 MB, val 39 MB, test 80 MB. Only test is downloaded. |
| Size | 210,000 questions in total, split 70 / 10 / 20 *(card)*; **test = 42,000** (checked). |
| Format | Closed questions with lettered choices. `question_type` is `multiple_choices`, `true_or_false` or `ordering` (the paper calls the last one "puzzling"). |
| Categories | 6 tasks × 3 question types, 13 domains, 60 source datasets (below). |
| TimeOmni-1 already reported? | **No.** The paper does not mention TimeOmni-1 or Qwen2.5. It reports GPT-4.1, GPT-4o, Claude-3.5-Sonnet, Gemini-2.5-Flash, Qwen3-8B, LLaMA-3.1-8B, Ministral-8B, three ~1B models, and two time-series models (ChatTime, ChatTS). |

Nearest published reference point for our base model: Qwen3-8B zero-shot, 51.04 % overall. Their overall includes the ordering-answer questions and ours will not, so the numbers are not directly comparable.

## Fields

`task`, `question_type`, `input_ts`, `meta_info`, `question`, `answer`, `domain`, `dataset`, `raw_ts`. No nulls or empty values. **There is no id field.**

- `input_ts`: the series as text, `[v1, v2, …]`, z-scored, at most 4 decimals. 48,000 series in 42,000 rows: all 6,000 `comparison` rows hold two series (`[[…], […]]`).
  - Lengths: 32–256 values, as the card says, except in two places. `classification` keeps each UCR dataset's own length (15–345). In `temporal_relationship` the input is a patch: 24–204 values, and 6–51 for the ordering-answer questions.
- `raw_ts`: the same series at full precision. We use `input_ts`, which is what the benchmark shows the model.
- `meta_info`: one or two sentences of context about where the series comes from.
- `question`: the question, an answer instruction ("Respond ONLY with the letter of the correct choice …") and the choices.
- `answer`: `A`–`D`, `T` / `F`, or an ordering such as `C,A,B,D` (24 distinct orderings).

## Questions per task and question type

| task | `multiple_choices` | `true_or_false` | `ordering` | total |
|---|---|---|---|---|
| anomaly_detection | 0 | 6,000 | 0 | 6,000 |
| characterization | 2,997 | 3,003 | 0 | 6,000 |
| classification | 6,000 | 0 | 0 | 6,000 |
| comparison | 3,055 | 2,945 | 0 | 6,000 |
| data_transformation | 2,998 | 3,002 | 0 | 6,000 |
| temporal_relationship | 1,966 | 2,056 | 7,978 | 12,000 |
| **total** | 17,016 | 17,006 | 7,978 | 42,000 |

The 7,978 `ordering` rows hold three kinds of question:

| Gold answer | Rows | Options | Usable? |
|---|---|---|---|
| an ordering of A, B, C, D | 5,978 | 4 patches | no: not a single letter |
| one letter A–D ("which choice is the future continuation?") | 1,013 | 4 | yes |
| `T` / `F` ("is this patch the future continuation?") | 987 | 2 | yes |

## Options per question

Counted on the usable pool (35,965 questions, see below), not on all test rows. The first version of this table counted all 6,000 classification rows (4,591 with 2 options); the 6 classification duplicate copies are not in the pool.

| Stratum | 2 options | 3 options | 4 options |
|---|---|---|---|
| every `true_or_false` stratum, and `ordering` with a T/F answer | all | – | – |
| `classification` / `multiple_choices` | 4,585 | 535 | 874 |
| every other `multiple_choices` stratum, and `ordering` with a letter answer | – | – | all |

### Option letters and header

Every pool question writes its options under a `Choices:` line as `A: text`; none uses `Options:`.

| Option letters | Pool questions |
|---|---|
| `T`, `F` | 17,942 |
| `A`, `B`, `C`, `D` | 12,903 |
| `A`, `B` | 4,585 |
| `A`, `B`, `C` | 535 |

TimeOmni's own choice questions use an `Options:` line, with `A.` (Tasks 1 and 2) or `A:` (Task 4). The shared problem parser (`shared/problem_parser.py`) finds options only under an `Options:` line, and only with consecutive letters `A`, `B`, `C`, …. So as released, it finds no options in any TSAQA question, and it would reject `T` / `F` even under `Options:` (`options_not_consecutive`). This decides proposals 5 and 7 below.

### Series inside the choices

In 5,977 pool questions the choices are themselves series: all of `data_transformation` / `multiple_choices` (2,998), `temporal_relationship` / `multiple_choices` (1,966) and `temporal_relationship` / `ordering` with a letter answer (1,013). No other stratum has them, so `source_category` already marks these questions.

**Number format.** In TSRBench a format difference between the options pointed to the gold answer (P2-07). In TSAQA it does not:

| Stratum | n | All choices have the input's most decimals | Chance % | Format rule % |
|---|---|---|---|---|
| data_transformation / multiple_choices | 2,998 | 2,820 | 25.0 | 26.1 |
| temporal_relationship / multiple_choices | 1,966 | 1,872 | 25.0 | 25.7 |
| temporal_relationship / ordering (letter answer) | 1,013 | 957 | 25.0 | 26.0 |

Format rule: guess at random among the choices written with the same most decimals as the input series (all choices if none is). It stays at chance, so the stored format gives no cue. The choices and `input_ts` are already written alike (z-scored, at most 4 decimals), so the converter keeps both as stored.

## Duplicates and usable pool

A duplicate is a row with the same `task`, `question_type`, `input_ts`, `meta_info` and `question` as an earlier row, i.e. the same prompt.

- **Groups:** 64 groups, 140 rows in them, **76 extra copies**. 12 groups disagree on the gold answer.
- **Where:** all 12 disagreeing groups are ordering-answer questions, which are dropped anyway. Among the usable questions every duplicate group agrees, so we keep the first occurrence by row number.
- **Correction:** the first version of this note said 210. That counted rows with the same series and question but ignored `meta_info`; those rows are not the same prompt.

| Drop reason | Rows |
|---|---|
| `answer_not_single_letter` | 5,978 |
| `duplicate_copy` (51 anomaly_detection, 6 classification) | 57 |
| `duplicate_conflicting_answers` | 0 (proposed rule: drop the whole group) |
| **usable pool** | **35,965** |

If the team chooses option 2 under [Token lengths](#token-lengths), `too_long` is added to this table. With a 2,048-token minimum room for few-shot, `too_long_fewshot` is added too (see [Few-shot](#few-shot-within-16384)).

### The same series in several questions

Duplicates above are whole prompts. Different questions can also share a series (the same list of values) with a different question:
- All rows: 47,140 distinct input series, 668 of them in more than one row.
- Pool: 532 series in more than one question, touching 1,226 questions (3.4 %); 769 of them share a series with a question of their own stratum. Most are in `classification` (497 questions).

This matters for few-shot: an example built on the same series as the evaluated question shows the model that series with its answer. See proposal 9.

## Baselines over the usable pool

Chance is the average of 1 / (number of options) over the questions. "Most common" is the score of always giving the stratum's most common gold answer.

| Stratum | n | Chance % | Most common | Share % |
|---|---|---|---|---|
| anomaly_detection / true_or_false | 5,949 | 50.0 | F | 50.5 |
| characterization / multiple_choices | 2,997 | 25.0 | B | 35.8 |
| characterization / true_or_false | 3,003 | 50.0 | T | 63.7 |
| classification / multiple_choices | 5,994 | 44.9 | B | 55.6 |
| comparison / multiple_choices | 3,055 | 25.0 | A | 41.8 |
| comparison / true_or_false | 2,945 | 50.0 | T | 61.2 |
| data_transformation / multiple_choices | 2,998 | 25.0 | B | 26.5 |
| data_transformation / true_or_false | 3,002 | 50.0 | F | 50.7 |
| temporal_relationship / multiple_choices | 1,966 | 25.0 | A | 26.1 |
| temporal_relationship / ordering (letter answer) | 1,013 | 25.0 | C | 27.2 |
| temporal_relationship / ordering (T/F answer) | 987 | 50.0 | F | 51.3 |
| temporal_relationship / true_or_false | 2,056 | 50.0 | F | 50.6 |

**Chance over the whole pool: 40.8 %.** For the team: the shared Extension B checklist's "chance = 25 % for 4 options" does not apply to TSAQA. Half of its questions are true-or-false (50 %) and classification has 2–4 options, so chance must be computed from each sampled question's own number of options.

## Domains

13 after splitting lists: energy, healthcare, transport, sales, finance, nature, web, it, biomedical, environmental sensing, manufacturing, synthetic, robotics.

The `domain` field is a plain string for some tasks and a JSON list for others (`["energy", "transport"]`). It has 2,082 distinct raw values, and 13,525 rows mix more than one domain (the distractor series come from other datasets). It is not a usable stratification key as it is.

## Token lengths

**Upstream limit.** `eval/inference.py` passes `max_model_len` (default 4,096, `MAX_MODEL_LEN` in `eval/run-timeomini_test.sh`) to vLLM and also sets `max_tokens = max_model_len`. vLLM's `max_model_len` covers prompt + output together, so the room left for reasoning and answer is **4,096 − prompt tokens**.

**Method.** Each pool question is built the way the conversion plans to:
- System prompt: TimeOmni's exact multiple-choice one, taken from the `system` field of the official test set (one string, shared by Tasks 1, 2 and 4).
- User message: `input_ts` + `meta_info` + `question`, with the "Respond ONLY with the letter …" sentence removed. It was present in all 35,965 pool questions, in five variants.
- Rendering and counting: the model's own chat template with the generation prompt, counted with the Qwen2.5-7B-Instruct tokenizer.

The TimeOmni-1-7B tokenizer has the same vocabulary, merges and chat template, and gives the same count for all 35,965 prompts.

### TSAQA zero-shot, within 4,096

| Stratum | n | Median | p95 | Max | > 4,096 | Room < 512 | Room < 1,024 | Room < 2,048 |
|---|---|---|---|---|---|---|---|---|
| anomaly_detection / true_or_false | 5,949 | 830 | 2,045 | 2,225 | 0 | 0 | 0 | 289 |
| characterization / multiple_choices | 2,997 | 1,154 | 2,052 | 2,224 | 0 | 0 | 0 | 152 |
| characterization / true_or_false | 3,003 | 1,115 | 2,012 | 2,165 | 0 | 0 | 0 | 104 |
| classification / multiple_choices | 5,994 | 1,178 | 2,536 | 2,879 | 0 | 0 | 0 | 1,156 |
| comparison / multiple_choices | 3,055 | 2,139 | 3,987 | 4,295 | 78 | 420 | 772 | 1,623 |
| comparison / true_or_false | 2,945 | 2,220 | 3,964 | 4,223 | 51 | 386 | 761 | 1,609 |
| data_transformation / multiple_choices | 2,998 | 2,563 | 3,803 | 4,095 | 0 | 376 | 903 | 2,139 |
| data_transformation / true_or_false | 3,002 | 1,073 | 1,588 | 1,694 | 0 | 0 | 0 | 0 |
| temporal_relationship / multiple_choices | 1,966 | 1,651 | 3,215 | 3,475 | 0 | 0 | 167 | 707 |
| temporal_relationship / ordering (letter answer) | 1,013 | 1,717 | 3,237 | 3,446 | 0 | 0 | 89 | 392 |
| temporal_relationship / ordering (T/F answer) | 987 | 1,066 | 1,972 | 2,161 | 0 | 0 | 0 | 27 |
| temporal_relationship / true_or_false | 2,056 | 1,055 | 2,000 | 2,176 | 0 | 0 | 0 | 68 |
| **pool** | 35,965 | 1,324 | 3,348 | 4,295 | **129** | 1,182 | **2,692** | 8,266 |

p95 is the nearest-rank 95th percentile.

What the table shows:
- **129 prompts are longer than 4,096 on their own**, all in `comparison`. vLLM rejects a prompt longer than `max_model_len`, and upstream has no error handling around `llm.chat`, so such a prompt may stop the run (not tested).
- **2,692 (7.5 %) leave less than 1,024 tokens for the answer.** They are concentrated in `comparison` (about 25 %) and `data_transformation` / `multiple_choices` (30 %).

### Reference: official TimeOmni-1 test set, measured the same way

The same counts for system + problem on the official files: the max is 6,837 and the p95 3,384 over all 4,054 questions. Only Scenario Understanding goes beyond 4,096 (24 / 200 ID and 85 / 899 OOD), which matches the test-set analysis (P2-01). Its p95 is 4,637 (ID) and 4,550 (OOD). Every other task stays under 1,000 tokens.

So TSAQA's longest prompts are shorter than the official Task 1's. But TSAQA has far more mid-length prompts that leave little room for the answer: 7.5 % below 1,024 tokens of room, against 6.1 % of the whole official set.

### Few-shot, within 16,384

For each pool question, 3 examples were drawn from the same stratum (never itself, seed 42), with answers only. Its length is estimated as its own prompt plus each example's user-message tokens + 7 for the answer line; the counts are added, not re-tokenized, so they can be off by a few tokens.

- Median 5,145, p95 11,093, max 15,596.
- None is over 16,384. 22 leave less than 2,048 tokens of room, and 2 less than 1,024.
- Worst case (the longest question + 3 × the longest example of its stratum): 17,045, in `comparison` / `multiple_choices`. It is over the limit, but the random draw never came close.
- If the examples include reasoning, they are longer; this is decided in P1-07.
- **Shared series:** 1 of the 35,965 draws picked an example that shares an input series with its question. The converter will exclude such examples by rule (proposal 9), not by luck.
- **Room for the answer:** with the team's 2,048-token minimum room, the 22 questions with less would be dropped as `too_long_fewshot` (proposal 10). That is 0.06 % of the pool, so a sample of 350 expects none.

### Team decision: questions that do not fit in 4,096

**Why it matters.** A cut-off answer has no `<answer>` tag, so it is invalid, and invalid answers are silently left out of `valid_score`. This probably hurts TimeOmni-1, which reasons longer, more than base Qwen.

**Option 1: raise `MAX_MODEL_LEN` for TSAQA zero-shot too.** Use the same value for both models and report it in the setup. No question is removed.

| Room wanted for the answer | Smallest `max_model_len` that gives every question that room |
|---|---|
| 512 | 4,807 |
| 1,024 | 5,319 |
| 2,048 | 6,343 |

16,384, the value proposed for the reproduction runs and planned for few-shot, leaves at least 12,089 tokens for every question.

**Option 2: drop the questions that do not fit,** with reason `too_long`, before sampling.

| Minimum room | Pool questions dropped |
|---|---|
| 512 | 1,182 (3.3 %) |
| 1,024 | 2,692 (7.5 %) |
| 2,048 | 8,266 (23.0 %) |

This removes the longest series, so it is not neutral: at 1,024 it takes out about a quarter of `comparison` and 30 % of `data_transformation` / `multiple_choices`. The benchmark we report would no longer be TSAQA's own distribution.

**Proposal: option 1 with 16,384**, the same value as the reproduction runs and the few-shot runs, so all three TSAQA conditions share one setting. The cost is runtime: `max_tokens` grows with it, so a model that loops can write much longer answers.

## Overlap with TimeOmni-1's training sources

TimeOmni-1's training sources:
- Merrill et al. 2024 (Scenario Understanding);
- CausalRivers river discharge (Causality Discovery);
- NYC taxi drop-offs near the Barclays Center (Event-aware Forecasting);
- CityLearn building load (Decision Making).

EWELD electricity load is in TimeOmni-1's OOD *test* set, not its training data.

**Labels:**
- *same* = the same dataset;
- *similar* = the same kind of measured signal from a different source;
- *unrelated* = everything else.

**No TSAQA source is the same as a training source.** Seven are similar:

| TSAQA source | Rows | Similar to |
|---|---|---|
| `uber_tlc_hourly` (NYC ride-hail pickups per TLC zone) | 3,319 | NYC taxi drop-offs |
| `saugeenday` (Saugeen River daily flow, Canada) | 1,604 | CausalRivers river discharge |
| `bdg-2_rat` (one building's electricity use) | 3,310 | CityLearn building load |
| `gfc12_load` (zone electricity load) | 3,338 | CityLearn building load |
| `australian_electricity_demand` (state demand) | 2,382 | CityLearn building load |
| `UCR_Classification_ItalyPowerDemand` | 165 | CityLearn building load |
| `UCR_Classification_PowerCons` (household power use) | 56 | CityLearn building load |

The other 53 sources are unrelated. They include the UCR classification sets, the anomaly-detection sets (SMD, ECG, Occupancy, GHL, MGAB, Genesis), Wikipedia views, M5 and hierarchical sales, exchange rates, FRED-MD, precipitation, sunspots, pedestrian counts, PEMS03 traffic, US births and two medical signals. None comes from Merrill et al.

**How many questions are affected.** 10,502 of the 35,965 pool questions (29 %) contain at least one similar source. By task:

| Task | Share of pool questions with a similar source |
|---|---|
| anomaly_detection | 0 % |
| classification | 3.6 % |
| characterization | 23.0 % |
| comparison | 34.1 % |
| data_transformation | 56.0 % |
| temporal_relationship | 58.1 % |

For `data_transformation` and `temporal_relationship`, the `dataset` list also names the series used for the *wrong* options, so these shares are upper bounds.

This is not a blocker. **Proposal:** report accuracy separately for questions with and without a similar source, as one extra row, so a gain from familiar signals is visible.

## Proposals for the conversion (P1-07)

1. **Drop the 5,978 ordering-answer questions** (`answer_not_single_letter`) and the 57 duplicate copies (`duplicate_copy`). If a later duplicate group disagrees on the gold answer, drop the whole group (`duplicate_conflicting_answers`).
2. **Stratify by `task` × `question_type`**, with `ordering` split by answer kind, and store that in `source_category` (e.g. `characterization/true_or_false`). `domain`: the single domain where there is one, `mixed` otherwise.
3. **Question id:** the row number in `test.parquet` at the pinned revision (e.g. `tsaqa_test_000123`), because the benchmark has none.
4. **Context length:** see [Token lengths](#token-lengths) (team decision).
5. **True-or-false letters: relabel `T` / `F` to `A` / `B`** (`T: True.` → `A: True.`, `F: False.` → `B: False.`, gold answer mapped the same way), like TimeOmni's own questions. *Changed since 9 Dec:* I first proposed keeping `T` / `F`. The scorer would accept them, but the shared parser would not (see [Option letters and header](#option-letters-and-header)), and the remove-the-numbers transform depends on the parser. The original letter stays recoverable from the fixed mapping. Count: 17,942 pool questions.
6. **Answer instruction: one rule for all four Extension B benchmarks.** Remove the benchmark's own answer-format instruction, keep TimeOmni's system prompt unchanged, and count the removals per benchmark. In TSAQA this is the "Respond ONLY with the letter of the correct choice (…)" sentence, which contradicts TimeOmni's system prompt (reasoning first, then the answer). It is present in all 35,965 pool questions, in five variants, so removing it is one rule with no exceptions. TSRBench has its own instruction, handled the same way.
7. **Write the options like TimeOmni's:** an `Options:` line, then `A. text`, `B. text`, … (the same layout as Parsa's TSRBench converter). After converting, check every question with the shared parser: it must find exactly the input series (two for `comparison`) and options `A`, `B`, … that include the gold letter; any failure is counted with a named reason, never dropped silently.
8. **Remove the numbers:** remove only the input series (both series in `comparison`), and keep the choices as they are, including series choices. Report the three strata with series in the choices (5,977 pool questions, [above](#series-inside-the-choices)) on their own rows. The main no-numbers comparison uses only the questions without series in the choices, so no numbers remain anywhere in its prompts.
9. **Few-shot examples never share a series with an evaluated question.** Take the few-shot pool from the same test file, after sampling the evaluated questions, and leave out every question that shares an input series with any evaluated question (reason `shares_series_with_evaluated`, counted). Never draw the question itself. Alternative: take examples from TSAQA's `val` split. That needs a second pinned download, and the same series check across splits, because nothing says the splits never share a series.
10. **Few-shot room:** follow the team rule (at least 2,048 tokens of room). Drop the questions below it as `too_long_fewshot` *before* sampling, from every condition, so zero-shot, few-shot and no-numbers use the same questions.

## Things to watch

- **"Remove the numbers" condition:** handled by proposals 7 and 8. It depends on the `Options:` rewrite: without it, the parser sees no options and the transform could treat the series in the choices as input series.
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

This example's source, `uber_tlc_hourly`, is one of the *similar* sources above.
