# P2-05 · Remove the numbers (Extension A, E2): analysis

**TimeOmni-1-7B and its base model Qwen2.5-7B-Instruct** (added on 31 Dec: tables, figure and section 8). Sections 5 to 7 are about TimeOmni only. All tables: [`p2-05-no-numbers-tables.md`](p2-05-no-numbers-tables.md) (generated). Hypotheses: [`p2-02-hypothesis.md`](p2-02-hypothesis.md), written on 7 Dec, before the runs. This note has question ids and counts only, no question text and no model output.

## 1. Main result

- **Tasks 2 and 4 need the numbers.** Without them Task 2 falls from 68.7 % to 36.0 % (chance 33.3 %) and Task 4 from 54.0 % to 18.0 % (chance 25.0 %).
- **Task 1 does not drop** (84.7 % to 89.3 %). TimeOmni can answer these questions without seeing the series, so a high Task 1 score does not show that the model reads it.
- **Half of the numbers** changes little in Task 2. In Task 4 the result is not clear.
- **Against Qwen:** with the numbers TimeOmni is far ahead in all three tasks. Without them the lead is gone in Task 2 (both 36.0 %), and in Task 1 it stays (89.3 % and 57.3 %). Task 4 (18.0 % and 14.0 %) differs by split: in OOD the lead is gone (14.7 % and 22.7 %), in ID a smaller lead stays (21.3 % and 5.3 %), but TimeOmni is not better than chance there (section 8).

## 2. Setup

| | |
|---|---|
| Questions | 450 of the shared sample: Tasks 1, 2 and 4, 75 per task and split |
| Levels | `original` (the E0 answers to the same questions), `half` (first half of every series), `none` (no series) |
| What stays | everything else, also the sentences that state the length of the series |
| Settings | the same for all levels of a model and split; batch size: TimeOmni 8 (ID) and 32 (OOD), Qwen 32 |
| Accuracy | over all questions, an invalid answer counts as wrong |
| Differences | paired (same questions): 95 % bootstrap interval and exact McNemar p |

## 3. The three levels

![Accuracy of TimeOmni and Qwen at the three levels, ID and OOD](assets/p2-05-no-numbers-levels.svg)

The intervals in the figure are for each accuracy alone. They don't show whether two levels differ; the paired differences below do (ID and OOD together, n = 150 per task).

| TimeOmni | original → half | original → none |
|---|---|---|
| Task 1 | +2.0 [-4.7, +8.0], p = 0.678 | +4.7 [-1.3, +10.7], p = 0.189 |
| Task 2 | -3.3 [-9.3, +2.7], p = 0.359 | -32.7 [-42.0, -23.3], p < 0.001 |
| Task 4 | -10.0 [-20.0, +0.0], p = 0.0674 | -36.0 [-45.3, -26.0], p < 0.001 |

The next points are about TimeOmni. Qwen is in section 8.

- **ID and OOD** show the same picture in Tasks 1 and 2. In Task 4 the loss without numbers is larger in OOD (61.3 to 14.7) than in ID (46.7 to 21.3).
- **Task 4 without numbers** is not better than guessing. It is even a little below chance (p = 0.0478), but this is weak evidence: we make many tests.
- **Task 1, valid answers only:** 87.6 to 89.3. Part of the gain is that all answers at `none` are valid (96.7 % with the numbers). On the 145 questions that are valid in both, TimeOmni gets 127 and 130 right.
- **Domains:** only Task 1 has more than one per split, and most are small. We draw no conclusions for single domains.

## 4. Were the hypotheses right?

| Prediction (7 Dec) | Result |
|---|---|
| Task 1, `half`: small drop | **No.** We see no drop (+2.0) |
| Task 1, `none`: well above chance, near the length-only baseline (58 % ID, 54 % OOD) | **Half right.** Well above chance, but much higher than the baseline: 94.7 and 84.0 |
| Task 2, `half`: about the same | **Fits** (-3.3), but a loss of up to 9 points stays possible |
| Task 2, `none`: about chance or below | **Yes** (36.0, chance 33.3, p = 0.489) |
| Task 4, `half`: small drop | **Right direction** (-10.0), not certain |
| Task 4, `none`: about 32 % (price rule), close to chance | **Lower:** 18.0 |
| TimeOmni almost never refuses | **Yes.** All 450 answers at `none` have a letter |
| Qwen refuses more often | **No.** All 450 answers at `none` have a letter. It often says that the data is missing, but then guesses (section 8) |

## 5. Why does Task 1 not drop?

The likely reason is the length. The question still says how long the series is, and the options describe series of different lengths.

- In about 125 of the 150 answers the model's own length check leaves one option; 118 of these answers are right.
- In 80 questions an option contains the stated length as a number: 74 right. In the other 70 no option does, but TimeOmni still gets 60 right, probably because it calculates the length from the description (for example from the time step and the period).
- Our baseline of 58 % and 54 % counted only exact numbers, so it was too low as a prediction.

This is **likely, not proven**. The test would be a run without the length sentences, which we have not done.

## 6. What happens in Tasks 2 and 4?

**Task 2.** Without the series TimeOmni never answers "not causal", which is right in 33 of 150 questions (with the series it gave this answer 19 times). In the other 117 it gets the direction right in 54, about like a coin flip. In 114 of 150 answers it says that the second station is the cause (68 with the series).

**Task 4.** In 53 of 150 answers TimeOmni writes a full table of loads for 24 hours, although the question has none. In the wrong answers we read, invented loads often rise during the expensive hours. The real loads mostly fall. This fits the choices, which move to later hours (0 = earliest possible option, 1 = latest):

| | correct option | original | `none` |
|---|---|---|---|
| ID (n = 75) | 0.20 | 0.30 | 0.54 |
| OOD (n = 72, others not comparable) | 0.21 | 0.21 | 0.67 |

So the invented loads are a possible reason for the low score in OOD. The price rule still works: 149 of 150 answers charge and discharge at allowed hours.

## 7. Types of errors, and does the reasoning match the answer?

29 wrong answers at `none`, drawn with seed 42 (Task 1: 9, Tasks 2 and 4: 10 each). Each has one main type, but an answer can have more than one mistake: ID 38 (Task 4) reads two hours as a range and also invents rising loads.

| Task | Main type | n | Questions |
|---|---|---|---|
| 1 | the stated length fits no option well | 4 | ID 45; OOD 63, 154, 390 |
| 1 | two options fit the length | 4 | ID 132, 162; OOD 157, 28 |
| 1 | length of the correct option calculated wrong | 1 | ID 90 |
| 2 | correct answer is "not causal", a direction is invented | 7 | ID 241, 144, 391, 348; OOD 109, 689, 289 |
| 2 | wrong direction | 3 | ID 773; OOD 603, 193 |
| 4 | reads two single hours as a range | 4 | ID 38, 115, 64; OOD 220 |
| 4 | invented loads that rise, so late hours win | 4 | ID 105; OOD 167, 116, 227 |
| 4 | ignores the load, takes the first of several equal options | 2 | ID 142; OOD 233 |

- **The letter usually follows from the text, but much of the evidence is invented.** All 10 Task 2 answers describe a common rise and peak that the model could not see.
- **Does the model say that the data is missing?** In Task 1 in 106 of 150 answers, in Task 2 in none.
- **Reading two hours as a range does not need missing numbers.** We count an answer if the calculation of the chosen option also uses the hours between the two listed discharge hours. This happens in 55 of 150 answers with the series (35 ID, 20 OOD) and in 71 without it. The chosen option has such a gap more often without the series (97 against 77 answers); among these answers the share is about the same (73 % and 71 %).
- In 22 of the 150 Task 1 answers the model's last length check says "no", but it keeps the option (13 right, 9 wrong).

## 8. TimeOmni against Qwen

TimeOmni minus Qwen on the same questions (ID and OOD together, n = 150 per task):

| Task | original | `half` | `none` | change of TimeOmni minus change of Qwen, original → none |
|---|---|---|---|---|
| Task 1 | +37.3 [+28.7, +46.0] | +40.0 [+30.7, +49.3] | +32.0 [+23.3, +40.7] | -5.3 [-15.3, +4.7] |
| Task 2 | +44.0 [+33.3, +54.0] | +39.3 [+28.7, +50.0] | +0.0 [-12.7, +12.0] | -44.0 [-60.0, -28.7] |
| Task 4 | +26.0 [+16.7, +35.3] | +24.7 [+14.7, +34.7] | +4.0 [-4.7, +12.7] | -22.0 [-35.3, -9.3] |

- **Task 2: the lead of TimeOmni needs the numbers.** Without them we see no clear difference between the models. This does not prove that they are equal: a gap of about 12 points either way is still possible.
- **Task 1: the lead does not need the numbers.** It hardly changes at any level.
- **At `half`** the lead is about as large as with all numbers.
- **Task 4: the lead needs the numbers in OOD. For ID we can't say this.** The two splits together hide the difference (n = 75 per split):

| Task 4 | original | `none` | change of TimeOmni minus change of Qwen, original → none |
|---|---|---|---|
| ID | +24.0 [+10.7, +37.3] | +16.0 [+5.3, +28.0] | -8.0 [-24.0, +8.0] |
| OOD | +28.0 [+14.7, +41.4] | -8.0 [-20.0, +4.0] | -36.0 [-54.7, -17.3] |

The ID lead at `none` does not show that TimeOmni still solves the task: it gets 21.3 %, not better than chance (25.0 %, p = 0.508), and Qwen is far below chance (5.3 %).

The changes of Qwen alone:

| Qwen | original → half | original → none |
|---|---|---|
| Task 1 | -0.7 [-8.0, +6.7], p = 1 | +10.0 [+1.3, +18.7], p = 0.04 |
| Task 2 | +1.3 [-7.3, +9.3], p = 0.878 | +11.3 [+0.7, +22.0], p = 0.0464 |
| Task 4 | -8.7 [-17.3, +0.0], p = 0.066 | -14.0 [-23.3, -4.7], p = 0.0046 |

- **Qwen does not become better at Task 2 without numbers.** It only reaches chance (36.0 %, chance 33.3 %). With the numbers it is below chance (24.7 %): it names a direction in 83 of the 117 questions that have one, and only 24 are right, fewer than by coin flip. Without the numbers it says in 125 of 150 answers that the first station is the cause. The directions it names are then right in about half of the cases (52 of 108).
- **Task 1:** Qwen gains in both types of questions, with the stated length in an option (46 to 52 of 80) and without (25 to 34 of 70). We don't know why. The evidence is weak (p = 0.04, many tests).
- **Task 4:** without numbers Qwen is below chance (14.0 %, chance 25.0 %), mostly because of ID (5.3 %).
- **In Tasks 2 and 4 Qwen says more often than TimeOmni that the data is missing.** With the same word list as in section 7: Task 2 in 46 of 150 answers (TimeOmni 0), Task 4 in 82 (TimeOmni 59), but Task 1 in only 1 (TimeOmni 106). These are minimum counts, a longer word list finds more. It still always gives a letter.

## 9. Limits

- **Qwen has less to lose.** In Tasks 2 and 4 it is below or near chance even with the numbers (24.7 % and 28.0 %), and TimeOmni starts much higher. So the difference of the changes partly shows the different starting points. In Task 4 Qwen still falls, to 14.0 %.
- **Single Qwen answers are not repeatable.** We ran the 225 OOD questions with all numbers twice with the same settings: only 129 answers were the same, but the totals were close (81 and 82 right). We did not test this for `half` and `none`, or for TimeOmni.
- **Batch size:** for ID, TimeOmni ran with batch size 8 and Qwen with 32. We did not test if this changes the scores.
- **Small groups:** 75 questions per task and split. The p-values are not corrected for many tests, so p-values near 0.05 are weak evidence.
- **Task 4 questions overlap.** Some share 24 load values in a row (the rule of #39): 57 groups in the 75 ID questions, 63 in OOD. If we resample groups instead of questions, the intervals in sections 3 and 8 move by about one point or less, and no conclusion changes.
- **The error types are for TimeOmni only, one pass, made with an AI assistant.** Parsa checked 4 of the 29 (ID 132, 241 and 38; OOD 167) and agreed with all 4 labels. The 4 were not drawn at random and the labels were visible, so this is a small check, not a second independent reading.
- **The counts in sections 5 to 7 are approximate.** They come from simple text rules (scripts not in the repo), also the text counts in section 8, and we looked for these patterns after seeing the results.
- **"Without numbers" is not without any information:** the length, the prices and the options stay in the question.

## 10. Reproduce

The answers are in `outputs/E0_reproduction/` and `outputs/E2_no_numbers/` (not committed), the official questions in `data/raw/timeomni/`.

```bash
# question files (both levels), then inference (GPU, vLLM) and scoring
uv run t3-transform --config configs/e2_no_numbers.yaml                               # half
uv run t3-transform --config configs/e2_no_numbers.yaml --set condition.level=none    # none
# t3-infer and t3-score: same config and level, with the model, split and batch size of E0
#   --set 'model.names=[timeomni-1-7b]' --set 'data.splits=[id]' --set inference.batch_size=8
#   --set 'model.names=[timeomni-1-7b]' --set 'data.splits=[ood]' --set inference.batch_size=32
#   --set 'model.names=[qwen2.5-7b-instruct]' --set inference.batch_size=32
# tables and figure
uv run python -m timeomni_t3.parsa.no_numbers_analysis
uv run python -m timeomni_t3.parsa.no_numbers_figure
```

The rows in `results/results.csv` come from `t3-score`. Their `score` counts valid answers only, so for TimeOmni it can be a little higher than the accuracy here.
