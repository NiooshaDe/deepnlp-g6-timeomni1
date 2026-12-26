# P2-07 · TSRBench conversion: decisions and counts (10 Dec, updated 19 Dec)

Source: Hugging Face `umd-zhou-lab/TSRBench`, revision `de20bef327be628cb79fc8f93965ba904470f3fc` (downloaded 7 Dec, 12 JSONL files, 4,125 questions; the converter pins the SHA-256 of all 12 files and refuses a missing or changed one; the pinned values match the ETags Hugging Face recorded at download, checked 19 Dec). License not stated → evaluation only, never commit the data. Code: `src/timeomni_t3/parsa/tsrbench.py`, config `configs/e6_tsrbench.yaml`. Feasibility: `p2-06-tsrbench-go-no-go.md` (conditional GO, team decision after Ali).

Every question uses TimeOmni's choice-task system prompt, which is identical for Tasks 1, 2 and 4 (output format only), so `task_type = scenario_understanding` is only the label the official scorer needs.

All numbers below come from the converter run on the real files (Qwen2.5 tokenizer, TimeOmni's choice-task system prompt, Qwen chat template, `max_model_len` 16,384, seed 42). Counts only, no question text.

## Decisions (10 Dec)

1. **Numbers: per-series fixed decimals.** Each series is printed as `[v1, v2, …]` with a fixed number of decimals: at least 2 (like the official TSRBench text pipeline, `f"{v:.2f}"`) and enough that one rounding step is ≤ 1 % of the series' standard deviation (max 6). All-whole series are printed as integers. Never an exponent (Python's `.4g` would print `1.235e-05`, and the shared parser would then miss the series). **Series inside the options use the question's decimals.** Checked on all 13,610 numeric series: no exponent, no visible loss (the one exception is a constant series with float noise). The standard deviation uses `math.fsum` (fixed 22 Dec, found by Erfaneh in #75): with `sum()`, Python 3.10 and 3.12+ gave 1 of the 350 sampled questions different decimals (`etiological_reasoning_0034`; same values, other file hash).
   - Why not `.2f`: it loses detail on small-valued series (346 causal, 221 etiological, 21 numerical series).
   - Why not 4 significant digits (7 Dec plan): it loses detail on large values (2,723 forecasting series, e.g. `18361.16` → `18360`) and on star magnitudes.
   - The rule does **not** change which questions fit (726 too long under all three rules): it is about faithfulness and the format cue below.
2. **Length: drop per question.** `too_long` = prompt longer than `max_model_len` − 2,048 (answer room = RL response cap, paper Appendix H; same rule as P2-01). `max_model_len` is a config value: **16,384, the team value in every config since #59.** With another value, re-run `t3-convert`; the counts change.
3. **Few-shot: 3 solved examples (answer only) for every kept task except deductive and forecasting.** TSRBench has no reasoning traces, so examples end with `Correct answer: X`. The pool (10 per task) is split off before sampling; questions that share a series stay on one side. Each task uses the same 3 short examples for all its questions, with different gold letters where possible. A question whose few-shot prompt is too long is dropped from the sample as `too_long_fewshot`.
   - Deductive (median 6,348 tokens) and forecasting (median 6,452) have 4 option series each; a 3-shot prompt is ≈ 4× longer and never fits. So they get zero-shot and no-numbers only. (On 10 Dec I first estimated "forecasting 84 % fits"; that draft showed only 1 of its 4 series.)
   - **Comparisons:** zero-shot / few-shot / no-numbers are compared only on questions present in all three conditions (paired). Zero-shot vs no-numbers uses all 350.
4. **Identical options: drop (18 Dec, review of #57).** A question whose options are not all different after formatting can't be answered fairly (the gold text also stands under another letter). It is dropped as `identical_options`, before the length check. On the real files this affects **3 causal questions**, and their options are already identical strings in TSRBench's own data; our number format adds no new case (forecasting: 0, the float-noise distractors all stay different after rounding):
   - `tsrbench_causal_reasoning_0070`: A = B = C (Elbe Flood, 2,793 tokens: it fitted);
   - `tsrbench_causal_reasoning_0124`: A = C = D (1,024 values per series, 34,099 tokens: was `too_long`);
   - `tsrbench_causal_reasoning_0174`: B = C = D (1,024 values, 36,920 tokens: was `too_long`).
5. **The committed id list is protected (18 Dec, review of #57).** `t3-convert` refuses to overwrite `data/splits/tsrbench_test_seed42.txt` with a different sample (e.g. another `max_model_len`). To change the sample on purpose, delete the file first: same rule as `t3-sample`, no force flag.

## Findings from the real files (for the report)

- **Official text pipeline** (`inference/text_opensource/text_inference_opensource.py`): series as `.2f` joined by commas (raw values if the first value is not a float), options **as stored**, JSON answer format.
- **Format cue in forecasting:** the gold option always has clean values (720/720 have ≤ 3 decimals); 1,407 of 2,160 distractors have float noise (`18519.300000000003`). "Pick at random among the clean options" = **49.2 %** (chance 25 %). Our number rule removes the cue (after conversion all options of a question have the same format, 720/720). Important for remove-the-numbers, where the options stay.
- **Forecasting has 4 series but 1 name** (`Closing Price`). The other 3 are High, Low, Open: series 2 is the maximum and series 3 the minimum at every step in all 720 items; alphabetical order Close, High, Low, Open. We name them so.
- **The official text script cannot run forecasting with the released data:** with 4 series and 1 `<ts><ts/>` placeholder, the prompt loop raises `IndexError` on 720/720 items, and the `try/except` skips them. So the published TSF numbers (TimeOmni 30.0 / Qwen 33.5) cannot come from this script + this data → **don't use TSF as a pipeline check.**
- **Abductive** shows past **and** future events on purpose (infer the event in between; my 7 Dec note "show history only" was wrong). The gold event text appears word-for-word among the shown events in 14/150 questions, some option does in 17/150 (events repeat, e.g. free throws) → weak cue, not a leak. With past + future, all 150 prompts are > 14,336 tokens (median ≈ 18,000).
- **Causal:** the 100 that fit are exactly the **Elbe Flood** sub-dataset (64 values per series); 1 of them (`0070`) is dropped for identical options, so 99 remain (89 available + 10 pool). All Bavaria and East Germany questions (1,024 values) are too long. ⚠️ **Contamination warning:** Elbe Flood stations very likely overlap the East German network TimeOmni trained on (same station IDs; time period may differ). Evidence: CausalRivers (Stein et al., ICLR 2025), supplementary Fig. 4: RiversEastGermany station IDs 166–176, RiversElbeFlood 174–177 → 174–176 in both. In TSRBench itself, 26 of the 36 Elbe Flood station IDs also appear in the East Germany questions, and all 100 Elbe Flood questions use at least one of them. → **Report causal on its own line, outside the TSRBench average.**
- **Etiological (HAR, 150 questions):** the question text says "values lie in the range [-20, 20]". The shared parser would take `[-20, 20]` as a series and remove it at level `none` (context, not series). The converter writes it as "from -20 to 20". It rewrites only a two-number list right after the word "range"; any other number list in a question text is an error, so a list like `[3, 7]` is never changed silently, and lists with text stay as they are. Scan of all 3,425 kept items (19 Dec): 560 questions have a `[...]` list in the text (250 deductive formulas like `[x(t), y(t), z(t)]`, 160 temporal-relation time stamps, 150 etiological, each with a variable list and the range); the only number list is this `range [-20, 20]`, rewritten in all 150 etiological questions. A self-check on every question makes sure the parser finds exactly the rendered input series and options.
- **Temporal relation:** the `Time Stamps` series and the event times in the question are text lists; they stay under remove-the-numbers (values only, option A). The 40 `too_long` questions have long series (median 713 vs 75 points) → the kept 120 are the shorter ones.
- Small layout notes: quantitative-decision options repeat their letter (`A) SMA Crossover`, removed); 50 numerical items have no series names (`Series 1`); causal options are 5×5 0/1 matrices (written as integers); 4 quantitative items share a series with another item.
- ECG (qualitative decision): ≈ 84,500 tokens per question → unusable at any limit ≤ 32,768.

## Counts per task

`n` = file size; drops in order: `identical_options` → `too_long` → few-shot pool → `too_long_fewshot`; `available` = left for sampling; chance = mean 1/K over the sample; top letter = share of the most common gold letter in the sample ("always that letter" baseline; B/D = tie). Tokens = median (max) prompt length in the sample. Sample of 18 Dec.

| Task | n | identical_options | too_long | pool | too_long_fewshot | available | sample | options | chance % | top letter % | tokens zero-shot | tokens 3-shot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| perception (4 TimeSeriesExam tasks) | 700 | – | – | – | – | 0 | 0 | | | | | |
| qualitative decision (ECG) | 335 | 0 | 335 | 0 | 0 | 0 | 0 | | | | | |
| abductive | 150 | 0 | 150 | 0 | 0 | 0 | 0 | | | | | |
| causal ⚠️ (Elbe Flood only) | 300 | 3 | 198 | 10 | 0 | 89 | 39 | 4 | 25.0 | A 33.3 | 2,811 (2,985) | 10,920 (11,094) |
| deductive | 250 | 0 | 0 | 10 | – | 240 | 39 | 4 | 25.0 | D 38.5 | 6,346 (6,390) | no few-shot |
| etiological | 350 | 0 | 1 | 10 | 1 | 338 | 39 | 5–6 | 18.5 | A 30.8 | 1,094 (12,247) | 2,447 (13,600) |
| event prediction | 360 | 0 | 0 | 10 | 0 | 350 | 39 | 2 | 50.0 | **B 84.6** | 766 (788) | 2,914 (2,936) |
| inductive | 100 | 0 | 0 | 10 | 0 | 90 | 39 | 4 | 25.0 | C 38.5 | 1,698 (1,945) | 6,522 (6,769) |
| numerical | 400 | 0 | 0 | 10 | 0 | 390 | 39 | 3–4 | 25.4 | B/D 28.2 | 1,038 (7,206) | 2,534 (8,702) |
| quantitative decision | 300 | 0 | 0 | 10 | 0 | 290 | 39 | 5 | 20.0 | **E 41.0** | 2,022 (2,111) | 7,677 (7,766) |
| temporal relation | 160 | 0 | 40 | 10 | 29 | 81 | 39 | 4 | 25.0 | A 28.2 | 3,200 (4,123) | 13,360 (14,283) |
| forecasting | 720 | 0 | 2 | 10 | – | 708 | 38 | 4 | 25.0 | C 31.6 | 6,452 (12,214) | no few-shot |
| **Total** | **4,125** | **3** | **726** | **90** | **30** | **2,576** | **350** | | | | | |

Drops by reason: `timeseriesexam_overlap` 700 · `identical_options` 3 · `too_long` 726 · `too_long_fewshot` 30. Check: 700 + 3 + 726 + 90 + 30 + 2,576 = 4,125.

**What changed on 18 Dec** (old sample: commit `5b44230`). Dropping the 3 questions shifts the random draw: one RNG serves all tasks and causal comes first. **33 of the 350 ids changed** (causal 19, inductive 7, deductive 3, numerical 2, etiological 1, event prediction 1; still 39 per task, 38 forecasting); none of the 3 dropped questions was in the old sample or pool. The causal pool changed too (6 of 10), so **causal has 3 new few-shot examples**; every other task keeps its pool and examples. No E6 run used the old sample. Only the table cells of these 6 tasks changed (old values in `5b44230`); the old note said numerical "B 30.8", it was a B/D tie.

## Sample and what we report

- **Sample:** 350 questions, 39 per task (38 forecasting), seed 42, ids in `data/splits/tsrbench_test_seed42.txt`. Files: `data/questions/tsrbench_test.json` (zero-shot, 1.6 MB), `tsrbench_test_fewshot3.json` (273 questions: no deductive, no forecasting; 3.1 MB), `tsrbench_test__no_numbers_none_s42.json` from `t3-transform` (350 changed, 0 dropped; no numeric list left in any series block; 1.0 MB). A second `t3-convert` run gives byte-identical files.
- **TSRBench average** = the 8 tasks without causal (311 questions). Causal (39) on its own line with the contamination warning.
- **Paired comparisons:** zero-shot vs no-numbers on all 311 (+ causal line); zero-shot vs few-shot vs no-numbers on the 6 tasks with few-shot and without causal (234 questions).
- **Per task: always report chance and the top-letter baseline** (event prediction 84.6 %, quantitative 41.0 %). With 39 questions per task the 95 % margin is about ±15 points → conclusions at group level only.
- **Zero-shot vs published (loose check):** valid-only accuracy, our 8 tasks, not forecasting (see finding above).

## Proposed team rules for Extension B

1. **Options that contain series are written in the same number format as the question's series** (TSAQA has series in the choices too). Otherwise a format difference can point to the gold option, especially under remove-the-numbers.
2. One length rule: drop if prompt > `max_model_len` − 2,048, with a count per task (`too_long`, and `too_long_fewshot` for the few-shot file).
3. A number list in the **context text** must not look like a series to the shared parser (check: parser series count = rendered series count).
4. **Few-shot examples go in `problem`, never in `system`** (agreed, Nioosha's review of #53, 14 Dec): `system` stays TimeOmni's prompt, and `t3-stats` refuses a pair whose `system` differs. TSRBench does this (`few_shot_problem` changes only `problem`); the TSAQA and ChatTime converters should do the same.
5. **All options of a question differ after formatting** (review of #57); otherwise drop the question with a named reason and a count.

## Open

- The decisions above (number format, drops, causal on its own line, few-shot only where it fits): ask Ali (question 6). `max_model_len` = 16,384 is decided (#59); the L4 check is the 20-question test.
- **KV cache on the L4** (Nioosha's E0 log): 79,872 tokens at `max_model_len` 16,384. A 3-shot temporal-relation prompt is 13,360 tokens (median; max 14,283) + 2,048 answer room, so only 4–5 fit at once and the rest queue. This changes speed, not results; the 20-question test measures it.
- 20-question test run on Colab: `t3-infer --config configs/e6_tsrbench.yaml --set inference.limit=20`, after #62 (it takes questions from every task; before #62 all 20 would be causal).

## Reproduce

```bash
uvx --from huggingface_hub hf download umd-zhou-lab/TSRBench --repo-type dataset \
  --revision de20bef327be628cb79fc8f93965ba904470f3fc --local-dir data/raw/tsrbench
uv run t3-convert --config configs/e6_tsrbench.yaml        # needs tokenizers + .hf/tokenizers/qwen2.5-7b-instruct
# refuses if data/splits/tsrbench_test_seed42.txt holds a different sample: delete it only to change the sample on purpose
uv run t3-transform --config configs/e6_tsrbench.yaml --set condition.name=no_numbers --set condition.level=none
```
