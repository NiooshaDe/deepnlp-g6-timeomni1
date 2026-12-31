# Task 2 · Causality Discovery: reproduction tables (P1-03)

Written by `python -m timeomni_t3.nioosha.task2_analysis`; do not edit by hand. All Task 2 questions are in one domain (Hydrology), so there is no breakdown by domain: the breakdowns are ID vs OOD and gold relation.

## 1. Our scores and the paper's

Accuracy (valid) counts only answers the official scorer could read, as the paper does; accuracy (all) counts an unreadable answer as wrong. Chance is 33.3 % (3 options).

| model | split | questions | accuracy (valid), % | paper | gap | success rate, % | paper | accuracy (all), % |
|---|---|---|---|---|---|---|---|---|
| timeomni-1-7b | ID | 800 | 68.2 | 69.3 | -1.1 | 99.9 | 99.8 | 68.1 |
| timeomni-1-7b | OOD | 800 | 63.5 | 64.0 | -0.5 | 99.8 | 99.8 | 63.4 |
| qwen2.5-7b-instruct | ID | – | not scored yet | – | – | – | – | – |
| qwen2.5-7b-instruct | OOD | – | not scored yet | – | – | – | – | – |

## 2. Gold relation and predicted relation

Rows: gold. Columns: model answer.

### timeomni-1-7b, ID

| gold \ answer | not causal | first → second | second → first | invalid | other text | total | correct, % |
|---|---|---|---|---|---|---|---|
| not causal | 28 | 81 | 91 | 0 | 0 | 200 | 14.0 |
| first → second | 12 | 266 | 19 | 0 | 0 | 297 | 89.6 |
| second → first | 22 | 29 | 251 | 1 | 0 | 303 | 82.8 |
| **all** | 62 | 376 | 361 | 1 | 0 | 800 | 68.1 |
| share of answers, % | 7.8 | 47.0 | 45.1 | 0.1 | 0.0 |  |  |

### timeomni-1-7b, OOD

| gold \ answer | not causal | first → second | second → first | invalid | other text | total | correct, % |
|---|---|---|---|---|---|---|---|
| not causal | 72 | 67 | 61 | 0 | 0 | 200 | 36.0 |
| first → second | 37 | 215 | 49 | 1 | 0 | 302 | 71.2 |
| second → first | 32 | 45 | 220 | 1 | 0 | 298 | 73.8 |
| **all** | 141 | 327 | 330 | 2 | 0 | 800 | 63.4 |
| share of answers, % | 17.6 | 40.9 | 41.2 | 0.2 | 0.0 |  |  |

## 3. The model and the smaller-mean rule

The rule answers "the series with the smaller mean is the cause" for every question and never "not causal". Shares are of the valid answers.

| run | rule accuracy, % | same as rule, % | … correct, % | other direction, % | … correct, % | not causal, % | … correct, % |
|---|---|---|---|---|---|---|---|
| timeomni-1-7b, ID | 69.6 | 89.1 | 71.9 | 3.1 | 20.0 | 7.8 | 45.2 |
| timeomni-1-7b, OOD | 62.5 | 77.6 | 68.3 | 4.8 | 31.6 | 17.7 | 51.1 |

## 4. Error types

Every answer that is not correct, by type (share of the run's errors).

| run | errors | gold not causal, model gave a direction | gold causal, model said not causal | direction reversed, same as the mean rule | direction reversed, against the mean rule | no valid answer |
|---|---|---|---|---|---|---|
| timeomni-1-7b, ID | 255 | 172 (67.5 %) | 34 (13.3 %) | 33 (12.9 %) | 15 (5.9 %) | 1 (0.4 %) |
| timeomni-1-7b, OOD | 293 | 128 (43.7 %) | 69 (23.5 %) | 70 (23.9 %) | 24 (8.2 %) | 2 (0.7 %) |

## 5. Answer format and length

| run | invalid | valid, not a single letter | answer letters | differs from official reward | unreadable questions | answer tokens, mean | median | max | answers ≥ 4,096 tokens |
|---|---|---|---|---|---|---|---|---|---|
| timeomni-1-7b, ID | 1 | 0 | A 277, B 254, C 268 | 0 | 0 | 579.0 | 554 | 15531 | 1 |
| timeomni-1-7b, OOD | 2 | 0 | A 246, B 280, C 272 | 0 | 0 | 578.3 | 536 | 15477 | 2 |

## 6. Wrong answers to read by hand

Up to 30 wrong valid answers per run, drawn with seed 42. Ids only: the answers are in the run folder.

### timeomni-1-7b, ID

30 answers (20 × gold not causal, model gave a direction; 4 × gold causal, model said not causal; 5 × direction reversed, same as the mean rule; 1 × direction reversed, against the mean rule).

`119_causality_discovery_test`, `120_causality_discovery_test`, `121_causality_discovery_test`, `161_causality_discovery_test`, `166_causality_discovery_test`, `174_causality_discovery_test`, `17_causality_discovery_test`, `197_causality_discovery_test`, `242_causality_discovery_test`, `256_causality_discovery_test`, `262_causality_discovery_test`, `270_causality_discovery_test`, `284_causality_discovery_test`, `2_causality_discovery_test`, `387_causality_discovery_test`, `437_causality_discovery_test`, `465_causality_discovery_test`, `476_causality_discovery_test`, `4_causality_discovery_test`, `502_causality_discovery_test`, `532_causality_discovery_test`, `53_causality_discovery_test`, `566_causality_discovery_test`, `578_causality_discovery_test`, `592_causality_discovery_test`, `607_causality_discovery_test`, `612_causality_discovery_test`, `752_causality_discovery_test`, `80_causality_discovery_test`, `85_causality_discovery_test`

### timeomni-1-7b, OOD

30 answers (13 × gold not causal, model gave a direction; 5 × gold causal, model said not causal; 10 × direction reversed, same as the mean rule; 2 × direction reversed, against the mean rule).

`10_causality_discovery_test`, `138_causality_discovery_test`, `145_causality_discovery_test`, `14_causality_discovery_test`, `150_causality_discovery_test`, `22_causality_discovery_test`, `233_causality_discovery_test`, `240_causality_discovery_test`, `254_causality_discovery_test`, `295_causality_discovery_test`, `313_causality_discovery_test`, `31_causality_discovery_test`, `365_causality_discovery_test`, `383_causality_discovery_test`, `384_causality_discovery_test`, `385_causality_discovery_test`, `388_causality_discovery_test`, `398_causality_discovery_test`, `413_causality_discovery_test`, `446_causality_discovery_test`, `449_causality_discovery_test`, `50_causality_discovery_test`, `515_causality_discovery_test`, `575_causality_discovery_test`, `619_causality_discovery_test`, `621_causality_discovery_test`, `655_causality_discovery_test`, `730_causality_discovery_test`, `787_causality_discovery_test`, `88_causality_discovery_test`
