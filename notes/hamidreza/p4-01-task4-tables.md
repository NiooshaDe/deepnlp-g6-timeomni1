# Task 4 (decision making): reproduction vs official

Accuracy over valid answers (`acc_valid`) is what the paper reports. `acc_all` also counts invalid and missing answers as wrong, over the official number of questions.

| run | n | correct | incorrect | invalid (empty) | invalid (no answer) | missing | acc_valid | official | Δ | acc_all | success % | official success % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| timeomni-1-7b/id | 188 | 84 | 104 | 0 | 0 | 0 | 44.7 | 47.9 | -3.2 | 44.7 | 100.0 | 100.0 |
| timeomni-1-7b/ood | 273 | 166 | 107 | 0 | 0 | 0 | 60.8 | 58.9 | 1.9 | 60.8 | 100.0 | 100.0 |
| qwen2.5-7b-instruct/id | 188 | 43 | 145 | 0 | 0 | 0 | 22.9 | 25.5 | -2.6 | 22.9 | 100.0 | 100.0 |
| qwen2.5-7b-instruct/ood | 273 | 68 | 205 | 0 | 0 | 0 | 24.9 | 24.9 | 0.0 | 24.9 | 100.0 | 100.0 |

## Reference points (all official questions)

| run | chance % | most common gold letter | its share % |
|---|---|---|---|
| timeomni-1-7b/id | 25.0 | B | 30.9 |
| timeomni-1-7b/ood | 25.0 | B, C | 26.7 |
| qwen2.5-7b-instruct/id | 25.0 | B | 30.9 |
| qwen2.5-7b-instruct/ood | 25.0 | B, C | 26.7 |

## Predicted letter (valid answers; `other` = not a single letter, graded wrong)

| run | A | B | C | D | other |
|---|---|---|---|---|---|
| timeomni-1-7b/id | 57 | 57 | 31 | 43 | 0 |
| timeomni-1-7b/ood | 78 | 65 | 66 | 64 | 0 |
| qwen2.5-7b-instruct/id | 45 | 56 | 42 | 45 | 0 |
| qwen2.5-7b-instruct/ood | 69 | 61 | 85 | 58 | 0 |

## By domain

| run | group | n | acc_valid | success % |
|---|---|---|---|---|
| timeomni-1-7b/id | energy_battery_arbitrage | 188 | 44.7 | 100.0 |
| timeomni-1-7b/ood | energy_battery_arbitrage | 273 | 60.8 | 100.0 |
| qwen2.5-7b-instruct/id | energy_battery_arbitrage | 188 | 22.9 | 100.0 |
| qwen2.5-7b-instruct/ood | energy_battery_arbitrage | 273 | 24.9 | 100.0 |

## By gold answer

| run | group | n | acc_valid | success % |
|---|---|---|---|---|
| timeomni-1-7b/id | A | 44 | 54.5 | 100.0 |
| timeomni-1-7b/id | B | 58 | 50.0 | 100.0 |
| timeomni-1-7b/id | C | 48 | 35.4 | 100.0 |
| timeomni-1-7b/id | D | 38 | 36.8 | 100.0 |
| timeomni-1-7b/ood | A | 61 | 72.1 | 100.0 |
| timeomni-1-7b/ood | B | 73 | 53.4 | 100.0 |
| timeomni-1-7b/ood | C | 73 | 61.6 | 100.0 |
| timeomni-1-7b/ood | D | 66 | 57.6 | 100.0 |
| qwen2.5-7b-instruct/id | A | 44 | 15.9 | 100.0 |
| qwen2.5-7b-instruct/id | B | 58 | 24.1 | 100.0 |
| qwen2.5-7b-instruct/id | C | 48 | 25.0 | 100.0 |
| qwen2.5-7b-instruct/id | D | 38 | 26.3 | 100.0 |
| qwen2.5-7b-instruct/ood | A | 61 | 13.1 | 100.0 |
| qwen2.5-7b-instruct/ood | B | 73 | 23.3 | 100.0 |
| qwen2.5-7b-instruct/ood | C | 73 | 43.8 | 100.0 |
| qwen2.5-7b-instruct/ood | D | 66 | 16.7 | 100.0 |

## By peak price ($/kWh)

| run | group | n | acc_valid | success % |
|---|---|---|---|---|
| timeomni-1-7b/id | 0.4 | 52 | 55.8 | 100.0 |
| timeomni-1-7b/id | 0.54 | 136 | 40.4 | 100.0 |
| timeomni-1-7b/ood | 0.4 | 34 | 67.6 | 100.0 |
| timeomni-1-7b/ood | 0.5 | 157 | 55.4 | 100.0 |
| timeomni-1-7b/ood | 0.54 | 82 | 68.3 | 100.0 |
| qwen2.5-7b-instruct/id | 0.4 | 52 | 17.3 | 100.0 |
| qwen2.5-7b-instruct/id | 0.54 | 136 | 25.0 | 100.0 |
| qwen2.5-7b-instruct/ood | 0.4 | 34 | 32.4 | 100.0 |
| qwen2.5-7b-instruct/ood | 0.5 | 157 | 26.1 | 100.0 |
| qwen2.5-7b-instruct/ood | 0.54 | 82 | 19.5 | 100.0 |

## By month of the load history

| run | group | n | acc_valid | success % |
|---|---|---|---|---|
| timeomni-1-7b/id | 2023-07 | 188 | 44.7 | 100.0 |
| timeomni-1-7b/ood | 2023-08 | 26 | 69.2 | 100.0 |
| timeomni-1-7b/ood | 2023-09 | 25 | 64.0 | 100.0 |
| timeomni-1-7b/ood | 2023-10 | 26 | 57.7 | 100.0 |
| timeomni-1-7b/ood | 2023-11 | 9 | 22.2 | 100.0 |
| timeomni-1-7b/ood | 2023-12 | 14 | 35.7 | 100.0 |
| timeomni-1-7b/ood | 2024-01 | 13 | 61.5 | 100.0 |
| timeomni-1-7b/ood | 2024-02 | 16 | 62.5 | 100.0 |
| timeomni-1-7b/ood | 2024-03 | 24 | 62.5 | 100.0 |
| timeomni-1-7b/ood | 2024-04 | 23 | 52.2 | 100.0 |
| timeomni-1-7b/ood | 2024-05 | 33 | 60.6 | 100.0 |
| timeomni-1-7b/ood | 2024-06 | 32 | 65.6 | 100.0 |
| timeomni-1-7b/ood | 2024-07 | 32 | 75.0 | 100.0 |
| qwen2.5-7b-instruct/id | 2023-07 | 188 | 22.9 | 100.0 |
| qwen2.5-7b-instruct/ood | 2023-08 | 26 | 26.9 | 100.0 |
| qwen2.5-7b-instruct/ood | 2023-09 | 25 | 16.0 | 100.0 |
| qwen2.5-7b-instruct/ood | 2023-10 | 26 | 26.9 | 100.0 |
| qwen2.5-7b-instruct/ood | 2023-11 | 9 | 44.4 | 100.0 |
| qwen2.5-7b-instruct/ood | 2023-12 | 14 | 28.6 | 100.0 |
| qwen2.5-7b-instruct/ood | 2024-01 | 13 | 15.4 | 100.0 |
| qwen2.5-7b-instruct/ood | 2024-02 | 16 | 18.8 | 100.0 |
| qwen2.5-7b-instruct/ood | 2024-03 | 24 | 37.5 | 100.0 |
| qwen2.5-7b-instruct/ood | 2024-04 | 23 | 26.1 | 100.0 |
| qwen2.5-7b-instruct/ood | 2024-05 | 33 | 21.2 | 100.0 |
| qwen2.5-7b-instruct/ood | 2024-06 | 32 | 12.5 | 100.0 |
| qwen2.5-7b-instruct/ood | 2024-07 | 32 | 34.4 | 100.0 |
