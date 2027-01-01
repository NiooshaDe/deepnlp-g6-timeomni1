# Task 4 · Decision Making: reproduction analysis (P4-01, 1 Jan 2027)

**Status:** scores and error types of both models are done (ID and OOD). Generated tables: [scores and breakdowns](p4-01-task4-tables.md) of both models and [answer checks](p4-01-task4-error-tables.md) of TimeOmni-1. The reviewed Qwen cases are in [p4-01-task4-qwen-labels.md](p4-01-task4-qwen-labels.md).

## Result

TimeOmni-1-7B reproduces the paper on Task 4 within one standard error: slightly lower on ID, slightly higher on OOD. The most visible error is that it reads two discharge hours as a span. A simple rule on the same loads scores higher than the model in both splits. Qwen2.5-7B-Instruct stays close to chance and compares the options in words, often with untrue reasons.

## Our scores and the paper's

Accuracy on valid answers / success rate, %. Every question has four options, so chance is 25 %.

| model | split | questions | correct | ours | 95 % interval | paper | gap (accuracy) |
|---|---|---:|---:|---|---|---|---:|
| TimeOmni-1-7B | ID | 188 | 84 | 44.7 / 100 | 37.8–51.8 | 47.9 / 100 | −3.2 |
| TimeOmni-1-7B | OOD | 273 | 166 | 60.8 / 100 | 54.9–66.4 | 58.9 / 100 | +1.9 |
| Qwen2.5-7B-Instruct | ID | 188 | 43 | 22.9 / 100 | 17.4–29.4 | 25.5 / 100 | −2.6 |
| Qwen2.5-7B-Instruct | OOD | 273 | 68 | 24.9 / 100 | 20.2–30.4 | 24.9 / 100 | 0.0 |

![Task 4 accuracy of our four runs with 95 % intervals, next to the published values and chance](assets/p4-01-accuracy.svg)

**The gap.** It is about 6 questions on ID and 5 on OOD, within one standard error (3.6 and 3.0 points), and both published values lie inside our Wilson intervals. All 461 answers were valid single letters, so the gap does not come from answer extraction. Software version, GPU and batch size (8 for ID, 32 for OOD) may differ from the paper's setup; with one run per split we can't tell whether any of them matters.

## TimeOmni-1 against Qwen on the same questions

| split | only TimeOmni-1 right | only Qwen right | both | neither | difference | McNemar, exact |
|---|---:|---:|---:|---:|---:|---:|
| ID | 58 | 17 | 26 | 87 | +21.8 points | 2.2e-06 |
| OOD | 114 | 16 | 52 | 91 | +35.9 points | 2.1e-19 |

- Qwen is close to chance (25 %) in both splits; both intervals include it. This does not show that it guesses.
- **Price rule:** Qwen picks an option that charges at peak or discharges off-peak in 20 of 188 (ID) and 38 of 273 (OOD) questions, TimeOmni-1 in 0 and 4. A random pick would do so in about 22 %.
- **Calculation:** a text search finds a written sum (`a + b = c`) in 0 and 2 of Qwen's answers, and in 180 and 237 of TimeOmni-1's. Qwen mostly says in words whether an option fits the price hours.
- **Hours:** the text check finds one span in Qwen's answers (`35_decision_making_test`, OOD: hours 16 to 19 named for `{16,19}`), but this count is not a result. The labels below show that the check misses answers that describe two hours as a whole period in words. So its counts for Qwen are not reported, and the two models are not compared on this error.

## Breakdowns

There is one domain (`energy_battery_arbitrage`), so the domain row equals the total.

| gold letter | ID n | ID acc. | OOD n | OOD acc. |
|---|---:|---:|---:|---:|
| A | 44 | 54.5 | 61 | 72.1 |
| B | 58 | 50.0 | 73 | 53.4 |
| C | 48 | 35.4 | 73 | 61.6 |
| D | 38 | 36.8 | 66 | 57.6 |

| predicted letter | A | B | C | D |
|---|---:|---:|---:|---:|
| ID | 57 | 57 | 31 | 43 |
| OOD | 78 | 65 | 66 | 64 |

| peak price, $/kWh | ID n | ID acc. | OOD n | OOD acc. |
|---|---:|---:|---:|---:|
| 0.40 | 52 | 55.8 | 34 | 67.6 |
| 0.50 | – | – | 157 | 55.4 |
| 0.54 | 136 | 40.4 | 82 | 68.3 |

All ID histories are from July 2023. OOD by month (n, accuracy): 2023-08 (26, 69.2), 09 (25, 64.0), 10 (26, 57.7), 11 (9, 22.2), 12 (14, 35.7), 2024-01 (13, 61.5), 02 (16, 62.5), 03 (24, 62.5), 04 (23, 52.2), 05 (33, 60.6), 06 (32, 65.6), 07 (32, 75.0).

A is predicted more often than it is gold in both splits (57 against 44, 78 against 61). Accuracy does not move in one direction with price. The month groups are small: November is 2 of 9.

## What the answers show

These checks were designed after reading some answers, so they are descriptive.

**1. The model often reads two hours as a span.** `Discharge:{16,19}` means hours 16 and 19 only, as the question states. In many answers the model also counts the hours in between, which inflates the saving of that option. An automatic text check finds this for the chosen option:

| the chosen option was … | ID n | ID acc. | OOD n | OOD acc. |
|---|---:|---:|---:|---:|
| read as a span | 93 (49.5 %) | 28.0 | 83 (30.4 %) | 8.4 |
| read as listed | 90 (47.9 %) | 60.0 | 152 (55.7 %) | 84.9 |
| an hour substituted | 2 (1.1 %) | 50.0 | 1 (0.4 %) | 0.0 |
| calculation not readable | 3 (1.6 %) | 100 | 37 (13.6 %) | 81.1 |

These two groups can't be compared directly. An option such as `{15,16}` has no hour in between, so it can never be read as a span, and the model is right much more often with these options (ID 46 of 65, OOD 148 of 164). Only the chosen options with a gap between the two hours:

| chosen options with a gap | ID n | ID acc. | OOD n | OOD acc. |
|---|---:|---:|---:|---:|
| read as a span | 93 (75.6 %) | 28.0 | 83 (76.1 %) | 8.4 |
| read as listed | 27 (22.0 %) | 37.0 | 15 (13.8 %) | 53.3 |
| an hour substituted | 2 (1.6 %) | 50.0 | 1 (0.9 %) | 0.0 |
| calculation not readable | 1 (0.8 %) | 100 | 10 (9.2 %) | 30.0 |

The model reads about three of four such options as a span, in both splits. On ID the accuracy differs little between the two readings (28.0 and 37.0 %). On OOD the difference is large (8.4 and 53.3 %), but only 15 answers read the hours as listed.

The span reading appears in 67 of 104 wrong answers (ID) and 76 of 107 (OOD). In 32 and 41 of these, the exact hours with the model's own loads give the gold option; in 35 and 33 they do not, and in 2 OOD answers the loads are not readable. A span means that every hour from the first to the last listed one is counted. Three answers instead replace one listed hour with its neighbour, for example 16,17 for 16,18 (`85` and `172` ID, `76` OOD); they are counted separately. The check describes the hours an answer writes, not the energy the battery could deliver.

**2. Loads are often copied wrongly.** The loads written for the peak hours differ from the forecast method the answer uses (last day, or the larger of the two days) in 106 of 188 (ID) and 144 of 273 (OOD) answers. In 52 and 77 of these, they are the right values moved by exactly one hour. The link to accuracy is weak on ID: 44.3 % with wrong loads and 43.0 % with right ones (OOD: 56.2 % and 66.4 %).

**3. A simple rule does better.** Forecast the next day from the two given days, add up the load in the listed discharge hours, drop options that discharge off-peak, and take the largest. Ties count as a fraction.

| | ID | OOD |
|---|---:|---:|
| rule, average of the two days | 63.8 % | 78.2 % |
| rule, last day | 59.0 % | 79.6 % |
| rule, larger of the two days | 60.9 % | 76.9 % |
| rule with the average, hours read as a span | 37.2 % | 53.5 % |
| TimeOmni-1-7B | 44.7 % | 60.8 % |
| random choice among the options without off-peak discharge | 32.6 % | 32.1 % |

The model gives the same answer as the span version of the average rule more often (68.6 % ID, 73.6 % OOD) than as the exact version (43.1 %, 66.3 %).

## Qwen2.5-7B-Instruct: what the sampled answers show

Two samples, no answer in both: 36 answers to test the text check, drawn per split from its reading groups, and 30 wrong answers (15 per split, seed 42).

**Text check against labels, 36 answers**

| | ID | OOD | both |
|---|---:|---:|---:|
| check decides, label agrees | 11 of 11 | 12 of 15 | 23 of 26 (88 %) |
| check undecided | 5 | 5 | 10 |

- The three disagreements are OOD: `203` (a whole period in words, read as a repetition) and `9`, `237` (an amount that fits no clear set of hours, read as the listed hours).
- The ten undecided answers were labelled as only repeated (4), contradictory (4) and a whole period (2).
- In the 30 wrong answers the same comparison gives 19 of 28. Seven of the nine disagreements are answers that count or name a whole period, such as "discharges for 3 hours" for `{15,18}`, without an amount of energy. The check needs an amount, so it leaves them out by design.
- The 36 answers were drawn per group, so the percentages are not estimates for all 461 answers.

**30 wrong answers**

| main reason for the wrong pick | ID | OOD | all |
|---|---:|---:|---:|
| wrong statement about an option | 6 | 9 | 15 |
| hours read as a period or duration | 3 | 3 | 6 |
| wrong statement about the loads | 4 | 1 | 5 |
| breaks the price rule | 2 | 0 | 2 |
| no real comparison | 0 | 2 | 2 |

![Main reasons in 30 wrong Qwen answers, ID and OOD](assets/p4-01-qwen-errors.svg)

| what the choice is based on | ID | OOD | all |
|---|---:|---:|---:|
| the price rule only | 8 | 9 | 17 |
| loads in words only | 7 | 6 | 13 |
| a calculation with loads | 0 | 0 | 0 |

| discharge hours of the chosen option | ID | OOD | all |
|---|---:|---:|---:|
| only repeated, no calculation | 8 | 12 | 20 |
| whole period | 4 | 3 | 7 |
| contradictory or unclear | 3 | 0 | 3 |

- **No calculation:** none of the 30 answers uses load numbers to compare the options.
- **Typical error:** several options pass the price check, and one is then rejected for an untrue reason. Example: an option "does not fully utilize the off-peak hours" although it charges in two off-peak hours like the chosen one.
- **The loads were enough in most cases:** the average rule gives the gold option in 10 of 15 (ID) and 11 of 15 (OOD). In 11 and 11, the gold option covers more load than the chosen one with all three forecasts. These counts are recomputed and use no labels.
- **Descriptive only:** the counts describe these 30 answers, not all wrong answers of Qwen. With 15 answers per split, the differences are too small in number to interpret.
- The reasons use other categories than TimeOmni-1's below, because Qwen writes no calculation that could be recomputed. The two tables can't be compared row by row.

## TimeOmni-1: error types in 30 wrong answers

15 per split, drawn with seed 42 by the analysis script. How each answer reads the hours is recorded in the module (`HOUR_READING`), from comparing its calculation with the question; the rest of the classification is recomputed.

| error type | ID | OOD |
|---|---:|---:|
| hour span, decisive: the listed hours give the gold option, with the model's loads and with correct loads | 7 | 2 |
| hour span, decisive only with the miscopied loads | 0 | 3 |
| hour span, not decisive alone | 3 | 5 |
| loads miscopied, hours read correctly | 3 | 3 |
| calculation or copying slip | 1 | 2 |
| consistent with its own forecast, gold differs | 1 | 0 |

**Observed errors and sufficient errors.** An error we can see in an answer does not have to be the reason for the wrong choice. The table counts both. An error is *sufficient* here if correcting it alone gives the gold option, with the saving taken as the summed load times the price difference.

| Main error | n | hours read as a span | loads miscopied | correcting the main error alone gives gold | correcting hours and loads gives gold |
|---|---:|---:|---:|---:|---:|
| Hour span, decisive | 9 | 9 | 4 | 9 | 9 |
| Hour span, decisive only with the miscopied loads | 3 | 3 | 3 | 3 | 0 |
| Hour span, not decisive alone | 8 | 8 | 5 | 0 | 2 |
| Loads miscopied | 6 | 0 | 6 | 1 | 1 |
| Calculation or copying slip | 3 | 0 | 1 | 1 | 1 |
| Consistent with its own forecast | 1 | 0 | 0 | – | 0 |
| **Total** | 30 | 20 | 19 | 14 | 13 |

- **Observed:** the span reading appears in 20 answers and miscopied loads in 19; 12 have both.
- **Sufficient:** correcting the main error alone is enough in 14 of 30 (9 ID, 5 OOD). In 3 of these, all OOD, the gold option appears only because the miscopied loads stay in place.
- **Hours and loads corrected:** each answer's own forecast method selects the gold option in 13 of 30 cases (10 ID, 3 OOD).
- **Not explained:** the other 17. The question does not show the next day's loads, so neither a forecasting failure nor a wrong gold label can be claimed.
- **Wrong sums:** ten answers with another main error also contain a wrong addition. It changes the choice in one (`249_decision_making_test`, OOD: 1.78 + 1.31 + 1.94 written as 4.03 instead of 5.03); the listed hours alone still give the gold option there.

The counts describe this sample of wrong answers, not the full test set.

<details><summary>The 30 cases</summary>

| split | question | gold | predicted | error type |
|---|---|---|---|---|
| ID | `36_decision_making_test` | C | D | hour span, decisive |
| ID | `100_decision_making_test` | C | D | hour span, decisive |
| ID | `168_decision_making_test` | D | A | hour span, decisive |
| ID | `142_decision_making_test` | B | A | consistent with its own forecast, gold differs |
| ID | `156_decision_making_test` | C | D | loads miscopied |
| ID | `39_decision_making_test` | D | C | hour span, decisive |
| ID | `187_decision_making_test` | D | A | calculation or copying slip |
| ID | `28_decision_making_test` | D | B | hour span, not decisive alone |
| ID | `44_decision_making_test` | D | B | loads miscopied |
| ID | `170_decision_making_test` | D | A | hour span, decisive |
| ID | `163_decision_making_test` | B | C | hour span, not decisive alone |
| ID | `57_decision_making_test` | C | A | hour span, not decisive alone |
| ID | `114_decision_making_test` | A | D | hour span, decisive |
| ID | `78_decision_making_test` | B | D | hour span, decisive |
| ID | `175_decision_making_test` | A | B | loads miscopied |
| OOD | `193_decision_making_test` | A | D | loads miscopied |
| OOD | `175_decision_making_test` | C | A | loads miscopied |
| OOD | `136_decision_making_test` | B | A | hour span, not decisive alone |
| OOD | `16_decision_making_test` | B | A | calculation or copying slip |
| OOD | `202_decision_making_test` | D | A | hour span, decisive only with the miscopied loads |
| OOD | `270_decision_making_test` | A | B | hour span, decisive only with the miscopied loads |
| OOD | `267_decision_making_test` | A | D | hour span, not decisive alone |
| OOD | `232_decision_making_test` | C | D | hour span, not decisive alone |
| OOD | `257_decision_making_test` | B | D | hour span, decisive only with the miscopied loads |
| OOD | `238_decision_making_test` | B | D | hour span, decisive |
| OOD | `249_decision_making_test` | A | C | hour span, decisive |
| OOD | `263_decision_making_test` | C | B | hour span, not decisive alone |
| OOD | `200_decision_making_test` | D | C | hour span, not decisive alone |
| OOD | `250_decision_making_test` | B | A | loads miscopied |
| OOD | `76_decision_making_test` | A | B | calculation or copying slip |

</details>

## Possible causes (not tested)

- **Span reading may explain part of the distance to the rule.** We see an association, not an effect, and on ID it is weak once only options with a gap are compared. A test would write the hours in a form that can't be read as a span and run the same questions again.
- **OOD may be easier rather than better generalised.** The average rule is also 14.4 points better on OOD. The model also chooses fewer options with a gap there (109 of 273, ID 123 of 188); among these, span reading is equally frequent (76 %).
- **Some errors may come from the forecast itself**, because the gold answer depends on a day the question does not show.

## Limits

- One run per split and model. The McNemar test treats the questions as independent, although some share parts of a load history.
- The text check can't read every answer (3 ID, 37 OOD); this does not mean that the calculation is missing. On the 30 classified answers it agrees with the recorded reading in all 30 on whether the hours are read as a span.
- **Qwen labels:** All 66 cases were individually read, manually evaluated, and verified by a single human reviewer. Pre-filled labels with a quote from the answer were visible during the review, and the reviewer kept all of them. This may have influenced the decisions. It is a manual review, not an independent annotation: there was no second annotator, so no agreement between annotators is given, and the labels are not an independent test of the text check.
- The wrong answers were labelled with the gold answer visible. Eight of the 30 are marked as borderline in their notes.
- The labels for the hours count a period named in words; the instructions asked for an amount. With the strict rule, several "whole period" labels would be "only repeated". The main reasons would not change.
- **Ranges such as "15-17":** a plain range from the first to the last listed hour is labelled "whole period" in OOD `261`, but "only repeated" in OOD `250` and `96`, and in three of the 36 other answers (ID `165`, OOD `128` and `213`). The labels are kept as recorded. Counting `250` and `96` as a whole period would give 18 "only repeated" and 9 "whole period" instead of 20 and 7, with the same main reasons.
- **TimeOmni-1 labels:** the labels were pre-filled from the recomputed totals, and one reviewer checked and kept them. No agreement figure is given here either.
- The rule ignores battery limits and does not compute an optimal schedule. It is a diagnostic, not a baseline model.

## Run details of the Qwen runs

`run.json` has the settings (batch size 32, 16,384 tokens), but no model revision, software versions, GPU or session. From the notebook's session log, Parsa reports (#37): NVIDIA L4, repo commit `9d3dff5`, Python 3.13.18, vLLM 0.35.0, torch 2.14.0, transformers 5.24.1. Model revision: not recorded; Parsa names `a09a354` as the likely one (not confirmed). Start time plus run time matches the time `run.json` was saved within 15 seconds in both runs (reported by Parsa), so a resume is unlikely, but it is not recorded.

## How to reproduce

```bash
python -m timeomni_t3.hamidreza.task4_analysis --config configs/e0_reproduction.yaml --set "model.names=[timeomni-1-7b,qwen2.5-7b-instruct]"
```

This writes the scores and breakdowns. It needs the scored run folders in `outputs/E0_reproduction/` and does not change the scores. The script is in PR #63, not yet on `main`.

```bash
python -m timeomni_t3.hamidreza.task4_errors --config configs/e0_reproduction.yaml --set "model.names=[timeomni-1-7b]"
python -m timeomni_t3.hamidreza.task4_compare --config configs/e0_reproduction.yaml
```

These write the answer checks of TimeOmni-1 and the comparison of both models (McNemar, price rule, written sums). The scripts are in PR #87, which needs #63 first.

**Not in the repository:** the version of the text check used for Qwen, with the groups "restated only", "listed" and "uncertain". The agreement figures 23 of 26 and 19 of 28 can therefore not be recomputed from the repository. They only show why no hour counts are reported for Qwen; no other result uses them.
