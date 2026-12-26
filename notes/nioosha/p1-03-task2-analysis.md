# Task 2 · Causality Discovery: reproduction analysis (P1-03, 18 Dec)

**Status:** TimeOmni-1-7B is done (ID and OOD). The two Qwen2.5-7B-Instruct runs are not finished, so every Qwen row is still open. All numbers come from `notes/nioosha/p1-03-task2-tables.md`, which is written by `python -m timeomni_t3.nioosha.task2_analysis` from the scored run folders.

## Result

TimeOmni-1-7B reproduces the paper on Task 2, and it does so by applying one fixed rule: "the series with the smaller mean is the cause". It gives the same answer as that rule in 89 % (ID) and 78 % (OOD) of its answers, and its accuracy is the same as the rule's.

## Our scores and the paper's

Accuracy on valid answers / success rate, %. 800 questions per split, chance 33.3 %.

| model | split | ours | paper | gap (accuracy) |
|---|---|---|---|---|
| TimeOmni-1-7B | ID | 68.2 / 99.9 | 69.3 / 99.8 | −1.1 |
| TimeOmni-1-7B | OOD | 63.5 / 99.8 | 64.0 / 99.8 | −0.5 |
| Qwen2.5-7B-Instruct | ID | open | 21.6 / 99.8 | |
| Qwen2.5-7B-Instruct | OOD | open | 26.3 / 100 | |

**The gap.** Both gaps are smaller than one standard error of an accuracy measured on 800 questions (about 1.7 points at 68 %), so they are what a different vLLM version (0.35.0), GPU (L4) and batch size can produce with near-greedy decoding. Our 16,384-token limit plays no part on Task 2: no Task 2 prompt is longer than 990 tokens. The 3 invalid answers (1 ID, 2 OOD) are answers that repeat numbers until the token limit (about 15,500 tokens) and never reach `<answer>`.

## What the model does

- **One template.** 794 of 800 (ID) and 791 of 800 (OOD) answers have the same three steps: 1. trend consistency, 2. key fluctuation alignment, 3. direction of causality. If step 1 or 2 fails, the answer is "not causal". Otherwise step 3 compares the two means and names the series with the smaller mean as the cause ("small rivers flow into big rivers").
- **Same answer as the rule.** The rule alone scores 69.6 % (ID) and 62.5 % (OOD), from Parsa's test-set analysis (P2-01). The model scores 68.2 % and 63.5 %.

| | ID | OOD |
|---|---|---|
| answers equal to the rule | 89.1 % | 77.6 % |
| … of these correct | 71.9 % | 68.3 % |
| answers with the other direction | 3.1 % | 4.8 % |
| … of these correct | 20.0 % | 31.6 % |
| answers "not causal" | 7.8 % | 17.7 % |
| … of these correct | 45.2 % | 51.1 % |

- **"Not causal" is the weak point.** 25 % of the gold answers are "not causal" (200 per split). The model says it in 7.8 % (ID) and 17.7 % (OOD) of its answers and finds only 28 of 200 (ID) and 72 of 200 (OOD). When it does say "not causal", it is right about half the time.
- **The means are estimated, not computed.** In step 3 the model reads the range of each series and guesses the mean. When the two means are close this goes wrong: 3.1 % (ID) and 4.8 % (OOD) of the answers name the direction the rule does not give, and most of those are wrong.

## Error types

All answers that are not correct: 255 (ID), 293 (OOD).

| error type | ID | OOD |
|---|---|---|
| gold "not causal", model gave a direction | 172 (67.5 %) | 128 (43.7 %) |
| gold causal, model said "not causal" | 34 (13.3 %) | 69 (23.5 %) |
| direction reversed, same as the mean rule (the rule is wrong for this pair) | 33 (12.9 %) | 70 (23.9 %) |
| direction reversed, against the mean rule (mean misjudged) | 15 (5.9 %) | 24 (8.2 %) |
| no valid answer | 1 (0.4 %) | 2 (0.7 %) |

I read the conclusion of 30 wrong answers per split (ids in the tables file, seed 42). They match the types above with no exception: every wrong direction comes out of the step 3 mean comparison, and every wrong "not causal" stops at step 1 or 2 because the model judged the two shapes as different.

## ID and OOD

There is one domain (Hydrology) in all 1,600 questions, so there is no breakdown by domain. ID and OOD differ in two ways:

- **The rule is worse on OOD.** On the 600 causal pairs per split the rule is right for 92.8 % (ID) and 83.3 % (OOD). The model's accuracy on causal pairs falls with it: 86.2 % (ID), 72.5 % (OOD).
- **The model says "not causal" more often on OOD** (17.7 % against 7.8 %). This finds more of the "not causal" pairs (36 % against 14 %) and loses more causal ones (69 against 34).

The two effects nearly cancel, which is why OOD is only 4.7 points below ID.

## What this means for the extensions

- **Remove the reasoning (P1-04, P1-05).** Hypothesis, written before those runs: removing the reasoning costs little on Task 2, because the answer needs only a comparison of two means. A large drop would mean the written steps do work that the rule does not.
- **Remove the numbers (P2-02).** Without the numbers the means cannot be compared, so Task 2 should fall to about chance.
- **Report the rule next to every Task 2 score.** A Task 2 accuracy near 69.6 % (ID) or 62.5 % (OOD) is the level of the rule, not evidence of causal reasoning.

## Still open

- Qwen2.5-7B-Instruct: scores, relation table, error types. Run the script again once the two Qwen runs are scored; it fills the Qwen rows of the tables file.
- Why base Qwen is below chance on ID (21.6 % in the paper): the relation table will show whether it answers "not causal" too often.

## How to reproduce

```bash
t3-score --config configs/e0_reproduction.yaml
python -m timeomni_t3.nioosha.task2_analysis --config configs/e0_reproduction.yaml
```

The first command needs the finished run folders in `outputs/E0_reproduction/`. The second writes `notes/nioosha/p1-03-task2-tables.md` and skips runs that are not scored yet.
