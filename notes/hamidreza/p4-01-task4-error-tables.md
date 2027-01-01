# Task 4 (decision making): what the answers show

Written by `python -m timeomni_t3.hamidreza.task4_errors`. Descriptive checks, designed after reading answers; percentages are of the valid single-letter answers of a run.

## Uncertainty of the accuracy

| run | valid | accuracy % | Wilson 95 % | standard error |
|---|---|---|---|---|
| timeomni-1-7b/id | 188 | 44.7 | 37.8–51.8 | 3.6 |
| timeomni-1-7b/ood | 273 | 60.8 | 54.9–66.4 | 3.0 |

## Discharge hours of the chosen option

| run | group | n | share % | accuracy % |
|---|---|---|---|---|
| timeomni-1-7b/id | read as a span | 93 | 49.5 | 28.0 |
| timeomni-1-7b/id | read as listed | 90 | 47.9 | 60.0 |
| timeomni-1-7b/id | an hour substituted | 2 | 1.1 | 50.0 |
| timeomni-1-7b/id | not readable | 3 | 1.6 | 100.0 |
| timeomni-1-7b/ood | read as a span | 83 | 30.4 | 8.4 |
| timeomni-1-7b/ood | read as listed | 152 | 55.7 | 84.9 |
| timeomni-1-7b/ood | an hour substituted | 1 | 0.4 | 0.0 |
| timeomni-1-7b/ood | not readable | 37 | 13.6 | 81.1 |

## Discharge hours, only chosen options with a gap between the hours

| run | group | n | share % | accuracy % |
|---|---|---|---|---|
| timeomni-1-7b/id | read as a span | 93 | 75.6 | 28.0 |
| timeomni-1-7b/id | read as listed | 27 | 22.0 | 37.0 |
| timeomni-1-7b/id | an hour substituted | 2 | 1.6 | 50.0 |
| timeomni-1-7b/id | not readable | 1 | 0.8 | 100.0 |
| timeomni-1-7b/ood | read as a span | 83 | 76.1 | 8.4 |
| timeomni-1-7b/ood | read as listed | 15 | 13.8 | 53.3 |
| timeomni-1-7b/ood | an hour substituted | 1 | 0.9 | 0.0 |
| timeomni-1-7b/ood | not readable | 10 | 9.2 | 30.0 |

## Loads written for the peak hours

| run | group | n | share % | accuracy % |
|---|---|---|---|---|
| timeomni-1-7b/id | right | 79 | 42.0 | 43.0 |
| timeomni-1-7b/id | wrong | 106 | 56.4 | 44.3 |
| timeomni-1-7b/id | wrong, one hour off | 52 | 27.7 | 55.8 |
| timeomni-1-7b/id | unreadable | 3 | 1.6 | 100.0 |
| timeomni-1-7b/ood | right | 116 | 42.5 | 66.4 |
| timeomni-1-7b/ood | wrong | 144 | 52.7 | 56.2 |
| timeomni-1-7b/ood | wrong, one hour off | 77 | 28.2 | 63.6 |
| timeomni-1-7b/ood | unreadable | 13 | 4.8 | 61.5 |

## Wrong answers that read a span

| run | with a span | of wrong answers | listed hours and its own loads give gold | they do not | loads unreadable |
|---|---|---|---|---|---|
| timeomni-1-7b/id | 67 | 104 | 32 | 35 | 0 |
| timeomni-1-7b/ood | 76 | 107 | 41 | 33 | 2 |

## Reference rule

| run | rule | accuracy % | ties | same answer as the model % |
|---|---|---|---|---|
| timeomni-1-7b/id | mean, listed | 63.8 | 0 | 43.1 |
| timeomni-1-7b/id | mean, span | 37.2 | 0 | 68.6 |
| timeomni-1-7b/id | last day, listed | 59.0 | 1 | 44.7 |
| timeomni-1-7b/id | last day, span | 38.6 | 1 | 67.6 |
| timeomni-1-7b/id | larger, listed | 60.9 | 2 | 46.3 |
| timeomni-1-7b/id | larger, span | 34.6 | 0 | 69.1 |
| timeomni-1-7b/id | random usable option | 32.6 |  | n/a |
| timeomni-1-7b/ood | mean, listed | 78.2 | 7 | 66.3 |
| timeomni-1-7b/ood | mean, span | 53.5 | 15 | 73.6 |
| timeomni-1-7b/ood | last day, listed | 79.6 | 10 | 65.9 |
| timeomni-1-7b/ood | last day, span | 51.4 | 20 | 75.5 |
| timeomni-1-7b/ood | larger, listed | 76.9 | 10 | 68.5 |
| timeomni-1-7b/ood | larger, span | 50.5 | 15 | 74.4 |
| timeomni-1-7b/ood | random usable option | 32.1 |  | n/a |

## Error types in the sampled wrong answers (seed 42)

| error type | timeomni-1-7b/id | timeomni-1-7b/ood |
|---|---|---|
| hour span, decisive | 7 | 2 |
| hour span, decisive only with the miscopied loads | 0 | 3 |
| hour span, not decisive alone | 3 | 5 |
| loads miscopied | 3 | 3 |
| calculation or copying slip | 1 | 2 |
| consistent with its own forecast, gold differs | 1 | 0 |

With the listed hours and correct loads, the answer's own forecast gives the gold option in 13 of 30 classified answers (timeomni-1-7b/id: 10, timeomni-1-7b/ood: 3). The text check for spans agrees with the recorded reading in 30 of 30.

| run | question | gold | error type |
|---|---|---|---|
| timeomni-1-7b/id | `36_decision_making_test` | C | hour span, decisive |
| timeomni-1-7b/id | `100_decision_making_test` | C | hour span, decisive |
| timeomni-1-7b/id | `168_decision_making_test` | D | hour span, decisive |
| timeomni-1-7b/id | `142_decision_making_test` | B | consistent with its own forecast, gold differs |
| timeomni-1-7b/id | `156_decision_making_test` | C | loads miscopied |
| timeomni-1-7b/id | `39_decision_making_test` | D | hour span, decisive |
| timeomni-1-7b/id | `187_decision_making_test` | D | calculation or copying slip |
| timeomni-1-7b/id | `28_decision_making_test` | D | hour span, not decisive alone |
| timeomni-1-7b/id | `44_decision_making_test` | D | loads miscopied |
| timeomni-1-7b/id | `170_decision_making_test` | D | hour span, decisive |
| timeomni-1-7b/id | `163_decision_making_test` | B | hour span, not decisive alone |
| timeomni-1-7b/id | `57_decision_making_test` | C | hour span, not decisive alone |
| timeomni-1-7b/id | `114_decision_making_test` | A | hour span, decisive |
| timeomni-1-7b/id | `78_decision_making_test` | B | hour span, decisive |
| timeomni-1-7b/id | `175_decision_making_test` | A | loads miscopied |
| timeomni-1-7b/ood | `193_decision_making_test` | A | loads miscopied |
| timeomni-1-7b/ood | `175_decision_making_test` | C | loads miscopied |
| timeomni-1-7b/ood | `136_decision_making_test` | B | hour span, not decisive alone |
| timeomni-1-7b/ood | `16_decision_making_test` | B | calculation or copying slip |
| timeomni-1-7b/ood | `202_decision_making_test` | D | hour span, decisive only with the miscopied loads |
| timeomni-1-7b/ood | `270_decision_making_test` | A | hour span, decisive only with the miscopied loads |
| timeomni-1-7b/ood | `267_decision_making_test` | A | hour span, not decisive alone |
| timeomni-1-7b/ood | `232_decision_making_test` | C | hour span, not decisive alone |
| timeomni-1-7b/ood | `257_decision_making_test` | B | hour span, decisive only with the miscopied loads |
| timeomni-1-7b/ood | `238_decision_making_test` | B | hour span, decisive |
| timeomni-1-7b/ood | `249_decision_making_test` | A | hour span, decisive |
| timeomni-1-7b/ood | `263_decision_making_test` | C | hour span, not decisive alone |
| timeomni-1-7b/ood | `200_decision_making_test` | D | hour span, not decisive alone |
| timeomni-1-7b/ood | `250_decision_making_test` | B | loads miscopied |
| timeomni-1-7b/ood | `76_decision_making_test` | A | calculation or copying slip |

## Observed and sufficient errors

Observed: visible in the answer. Sufficient: correcting the main error alone gives the gold option. Classified answers only.

| main error, timeomni-1-7b | n | span | loads miscopied | both | main error sufficient | gold with hours and loads corrected |
|---|---|---|---|---|---|---|
| hour span, decisive | 9 | 9 | 4 | 4 | 9 | 9 |
| hour span, decisive only with the miscopied loads | 3 | 3 | 3 | 3 | 3 | 0 |
| hour span, not decisive alone | 8 | 8 | 5 | 5 | 0 | 2 |
| loads miscopied | 6 | 0 | 6 | 0 | 1 | 1 |
| calculation or copying slip | 3 | 0 | 1 | 0 | 1 | 1 |
| consistent with its own forecast, gold differs | 1 | 0 | 0 | 0 | 0 | 0 |
| total | 30 | 20 | 19 | 12 | 14 | 13 |

Main error sufficient by split: id: 9, ood: 5.

Wrong additions in 10 answers with another main error. The choice doesn't follow from the answer's own hours and loads in 1 of them; 0 can't be checked.

- `249_decision_making_test` (ood): 1.78+1.31+1.94 = 4.03, not 5.03
