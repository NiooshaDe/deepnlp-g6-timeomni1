# P2-08 · TSRBench (Extension B, E6): analysis

Runs of 26 and 27 Dec 2026. All tables: [`p2-08-tsrbench-tables.md`](p2-08-tsrbench-tables.md) (generated). Conversion, sample and rules: [`p2-07-tsrbench-counts.md`](p2-07-tsrbench-counts.md). TSRBench has no stated license, so this note has question ids and counts only, no question text and no model output.

## 1. Main result

- **TimeOmni-1-7B and Qwen2.5-7B-Instruct score about the same.** On 8 tasks (311 questions, zero-shot): 30.9 % and 30.5 %.
- **Both are below a very simple baseline.** Always answering the most common gold letter of each task gives 40.2 %; chance is 26.7 %.
- **Few-shot may help Qwen** (+9.8 points), but 10 of its 23 extra correct answers come from event prediction. Without that task the gain is +6.7 [-1.0, +14.9]. For TimeOmni we see no clear gain (+1.7).
- **Without the numbers** both lose 4 to 5 points, but 0 is inside both intervals, so a drop is not shown.

## 2. Setup

| | |
|---|---|
| Questions | 350 zero-shot, the same 350 without numbers, 273 few-shot (deductive and forecasting don't fit) |
| Settings | batch size 32, `max_model_len` 16,384, TimeOmni's decoding settings, the same for all six runs |
| Accuracy | over all questions, an invalid answer counts as wrong |
| Differences | paired: 95 % bootstrap interval and exact McNemar p |
| Causal | on its own line, outside every average (likely overlap with TimeOmni's training data, P2-07) |

The `score` in `results/results.csv` is another number: valid answers only, and with causal. TimeOmni zero-shot is 30.8 there; counting invalid answers as wrong gives 29.7 on the same 350 questions, and 30.9 on our 8 tasks.

## 3. The three conditions

![Accuracy of both models in the three conditions](assets/p2-08-tsrbench-conditions.svg)

The figure shows the 6 tasks that have all three conditions (234 questions). Its intervals are for each accuracy alone. They don't show whether two conditions differ; the paired differences below do.

| Questions | Change | TimeOmni | Qwen |
|---|---|---|---|
| 8 tasks, n = 311 | zero-shot → no numbers | -4.8 [-11.6, +1.9], p = 0.191 | -4.2 [-10.6, +2.3], p = 0.246 |
| 6 tasks, n = 234 | zero-shot → no numbers | -7.7 [-15.8, +0.4], p = 0.0758 | -3.4 [-10.7, +3.4], p = 0.403 |
| 6 tasks, n = 234 | zero-shot → few-shot | +1.7 [-5.1, +8.1], p = 0.708 | +9.8 [+2.6, +17.1], p = 0.014 |

- Only Qwen's few-shot gain has an interval without 0. It starts from chance level (26.9 %, chance 27.3 %) and ends at 36.8 %, still below the most common letter (41.9 %). With a Bonferroni correction for these 6 tests its p would be 0.084, so the effect is not certain.
- **Much of this gain is event prediction**, where Qwen's zero-shot answers look like a default letter (section 5). Without that task (n = 195) Qwen goes from 50 to 63 correct answers: +6.7 [-1.0, +14.9], p = 0.13, so a gain is not shown. We made this split after seeing the results.
- TimeOmni's whole drop without numbers comes from event prediction. On the other 7 tasks it scores 23.9 % with and without the numbers, close to chance (23.4 %). So "no drop" does **not** mean that it can do these tasks without numbers: it does not do them with numbers either.

## 4. TimeOmni and Qwen

| Questions | Condition | TimeOmni − Qwen |
|---|---|---|
| 8 tasks | zero-shot | +0.3 [-6.4, +6.8] |
| 8 tasks | no numbers | -0.3 [-7.1, +6.1] |
| 6 tasks | few-shot | -1.7 [-9.0, +5.6] |
| 8 tasks without event prediction | zero-shot | -6.2 [-12.9, +0.4] |

We see no overall advantage of TimeOmni's training on this benchmark. The intervals are wide: about 6 points in either direction stay possible.

**Our hypotheses (P2-06, written before the runs)**

- *Few-shot helps Qwen more than TimeOmni.* The direction is right, but it is not proven: TimeOmni's gain minus Qwen's gain is -8.1 [-17.9, +1.7].
- *Without numbers, TimeOmni drops little on temporal relation, numerical, deductive and forecasting, and more on etiological and event prediction.* The direction is right: +5.1, +10.3, +12.8 and -5.3 points against -12.8 and -38.5. But each task has only about 39 questions, and the event prediction drop is a change of default answer (section 5).

## 5. Question types

With about 39 questions per task (± 15 points) we draw no conclusions for single tasks. The chosen letters explain some extreme scores:

- **Event prediction** (two options, B is correct in 33 of 39): TimeOmni answers B in 35 of 39 and scores 79.5 %; always B gives 84.6 %. Qwen answers A in 28 of 39 and scores 33.3 %. Without numbers Qwen answers A in all 39. These look like default answers, not a skill.
- **Deductive:** TimeOmni answers only A (28) or D (11).
- **Etiological:** Qwen answers C in 28 of 39; C is correct in 5.

## 6. Published results

Zero-shot, valid answers only, mean of the 7 tasks we can compare:

| | Ours | TSRBench paper |
|---|---|---|
| TimeOmni | 31.9 | 31.5 |
| Qwen | 27.6 | 27.4 |

The means agree, well inside the 8 points we set in P2-06 as the limit for a problem in the conversion. It is a loose check: prompt, answer format and questions differ, and single tasks differ by up to 30 points (TimeOmni, event prediction: 79.5 and 49.4), so part of the agreement can be luck.

## 7. Causal task (39 questions, on its own line)

| | zero-shot | no numbers | few-shot |
|---|---|---|---|
| TimeOmni | 20.5 | 25.6 | 25.6 |
| Qwen | 61.5 | 33.3 | 35.9 |

- Zero-shot, TimeOmni is 41.0 points below Qwen [-59.0, -23.1], although these rivers likely overlap with its training data.
- The options are graphs, written as matrices (columns = cause, rows = effect). The correct graph with all arrows turned around is an option in all 39 questions. TimeOmni chooses it in 14, and the correct one in 8. Qwen: 1 and 24.
- "Small rivers flow into big rivers" (mean of the series) alone finds the correct graph in 76.9 %. TimeOmni states this rule in 36 of 39 answers, but its choice fits the rule best in only 13 (Qwen 26). So the rule is good, but TimeOmni does not turn it into the right matrix. We don't know why.
- Qwen loses 28.2 points without the numbers [-46.2, -10.3], so it seems to use them here.

We looked at the turned-around graphs and the river rule only after seeing the results.

## 8. Types of errors

32 wrong zero-shot answers: 2 per task and model, 8 tasks without causal, drawn with seed 42. Each has one main type.

| Main type | TimeOmni | Qwen |
|---|---|---|
| Does not calculate or finds no difference, then guesses | 4: deductive 0080, 0020; quantitative 0217, 0145 | 6: deductive 0169, 0041; numerical 0381, 0277; quantitative 0049, 0249 |
| Uses TimeOmni's training checklist on the wrong kind of question | 5: event 0058, 0056; inductive 0079; forecasting 0212, 0072 | 0 |
| Wrong method, wrong fact or misread data | 5: etiological 0302, 0113; numerical 0038, 0036; inductive 0013 | 6: etiological 0029, 0210; event 0083, 0057; inductive 0016, 0093 |
| Same time for two events, answer doesn't fit its own order | 2: temporal 0009, 0000 | 2: temporal 0005, 0004 |
| Follows a story about the news, not the series | 0 | 2: forecasting 0136, 0247 |

- **Checklist:** 217 of TimeOmni's 350 zero-shot answers name its step "Trend Consistency", also in tasks where it does not fit. Qwen: 0. This does not prove that the checklist causes the errors.
- **Answers without an end:** 13 TimeOmni answers are longer than 10,000 characters (Qwen 1). TimeOmni has 12 answers without a valid letter, Qwen 1.

## 9. Limits

- **One sample, one run per condition.** Small effects can't be seen: the intervals are about ± 7 points on 311 questions.
- **The error types are one pass, made with an AI assistant.** I checked only a few labels by hand, the types overlap, and only zero-shot answers were read.
- **Many comparisons.** The p-values are not corrected, and several findings (causal graphs, default letters, checklist) came after we saw the results.
- **Webster questions.** In all 50 numerical questions about traffic signal delay, the formula written in the question gives none of the options. This is already so in the original data, and we don't know the cause. 5 are in our sample; without them the 8-task averages move by at most 0.5 points.
- **"No numbers" is not without any number.** It removes the input series, not the options: 116 of the 350 questions keep number lists in their options (causal, deductive, forecasting), 77 of them in the 311.
- **Default letters.** Some tasks have a very common gold letter (event prediction 84.6 %), so accuracy alone can reward a model that always gives the same answer.

## 10. Reproduce

The answers are in `outputs/E6_tsrbench/` (not committed).

```bash
# 1. inference (GPU, vLLM), then scoring; repeat both with the two --set lines below
t3-infer --config configs/e6_tsrbench.yaml --set inference.batch_size=32
t3-score --config configs/e6_tsrbench.yaml --set inference.batch_size=32
#    --set condition.name=no_numbers --set condition.level=none
#    --set condition.name=few_shot
# 2. tables and figure
uv run python -m timeomni_t3.parsa.tsrbench_analysis
uv run python -m timeomni_t3.parsa.tsrbench_figure
```

`t3-score` refuses rows that are already in `results/results.csv`; add `--no-append` to score again.
