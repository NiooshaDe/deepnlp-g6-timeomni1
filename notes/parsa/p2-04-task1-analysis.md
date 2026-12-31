# P2-04 · Task 1 (Scenario Understanding): reproduction analysis (25 Dec, Qwen added 31 Dec)

Tables: [`p2-04-task1-tables.md`](p2-04-task1-tables.md) (generated; counts, ids and letters only). Re-run with
`uv run --with tokenizers python -m timeomni_t3.parsa.task1_analysis` (needs the four scored E0 run folders in
`outputs/E0_reproduction/`). "Qwen" below is Qwen2.5-7B-Instruct, the baseline of the paper.

## Result

| model | split | n | accuracy (valid) | paper | gap | success rate | paper |
|---|---|---|---|---|---|---|---|
| TimeOmni-1-7B | ID | 200 | 88.8 ± 2.2 | 90.7 | -1.9 | 98.5 | 97.5 |
| TimeOmni-1-7B | OOD | 899 | 87.7 ± 1.1 | 87.7 | -0.0 | 98.2 | 98.3 |
| Qwen2.5-7B | ID | 200 | 47.0 ± 3.5 | 48.5 | -1.5 | 100.0 | 100.0 |
| Qwen2.5-7B | OOD | 899 | 42.3 ± 1.6 | 42.8 | -0.5 | 99.9 | 100.0 |

± is one standard error. It covers the choice of questions, not how much a repeated run would vary. **We reproduce
Task 1 for both models:** every gap is smaller than one standard error. Our letters agree with upstream's `reward` on all
2,198 answers.

**TimeOmni is far better than Qwen on the same questions:** +40.5 points on ID, 95 % CI [+32.5, +48.5], and +43.8 on OOD
[+40.0, +47.7] (invalid = wrong, paired bootstrap with 10,000 resamples, seed 42).

Known differences from the paper's setup: vLLM 0.35.0 on a Colab L4, `max_model_len` 16,384 (the paper does not
state its limit), and batch size 32, but 8 for TimeOmni on ID. With gaps this small, we can't see an effect of any of them.

## What the tables show

TimeOmni-1-7B:

1. **An option that states the exact length is not needed for a good score.** About half of the questions have such an
   option. TimeOmni gets 91.3 (ID) / 89.3 (OOD) on those and 86.2 / 86.1 on the others. The differences (5.1 and 3.2
   points) are within 1.5 standard errors. The rule "pick the option with the length" alone gets 58.4 / 53.9.
   This does **not** mean that length is unimportant: the model also computes the length of each option (e.g. every
   30 minutes for one week = 336), and this rule does not cover that. See "What this means for Extension A".
2. **All 19 invalid answers (3 ID, 16 OOD) are runaway answers** that repeat themselves until the token limit. None
   has an `<answer>` tag.
3. **Long prompts work at 16,384:** the 24 ID / 85 OOD prompts above 4,096 tokens reach 87.5 / 84.3. Those groups are
   small. At 4,096 they could not run at all.
4. **Domains:** ID goes from 76.9 (Technological, n = 13) to 100, OOD only from 86.8 to 89.3. The ID groups are too
   small for conclusions: 100 % on 30 questions still has a 95 % Wilson interval from 88.6 to 100.
5. **5 valid answers can never be correct** (2 ID, 3 OOD) because they are not one letter, e.g. two options. Upstream
   counts them as valid and wrong, and so do we.

Qwen2.5-7B:

1. **Qwen says "D" too often:** in 46.0 % (ID) and 43.3 % (OOD) of its valid answers. "D" is correct in 27.0 % and 25.3 % of
   the questions.
2. **Qwen often passes over the option with the exact length.** When there is one, it picks such an option in 59.6 % (ID) /
   56.2 % (OOD) of its valid answers, TimeOmni in 92.2 % / 91.6 %.
3. **Qwen is better when an option states the length:** 56.7 / 50.9 with, 36.5 / 34.1 without. This compares different
   questions, so it does not show that the length is the cause.
4. **Almost every answer is valid.** The only invalid one (OOD) is a runaway answer.
5. **Domains:** ID goes from 41.2 (Transport, n = 17) to 61.5 (Technological, n = 13), OOD only from 37.6 (Educational,
   n = 173) to 44.2 (Agricultural, n = 327). The ID groups are again too small for conclusions.

## Error types: TimeOmni-1-7B

150 answers are wrong or invalid (25 ID, 125 OOD). We read 40 of them: 20 ID and 20 OOD, drawn with seed 42 (table 6; who
read them: see Limits).
TimeOmni almost always writes the same six steps, so the type is **the step where the correct option is lost**:

| Type | Step | read: ID | read: OOD | all 150 (script) |
|---|---|---|---|---|
| Length: the expected length seems wrong | 1 | 6 | 9 | 53 (35 %) |
| Value range: the numbers seem too large or too small | 2 | 4 | 2 | 20 (13 %) |
| Shape or story: the pattern or event seems not to fit | 3–4 | 2 | 2 | 28 (19 %) |
| Final choice: correct option kept, but not chosen alone | 5–6 | 5 | 4 | 30 (20 %) |
| Runaway: loops, in 18 of 19 while describing the shape | 3–4 | 3 | 3 | 19 (13 %) |

The last column comes from a one-off script that reads the options kept at each step (not in the repo). It agrees with
our reading on 39 of the 40; for OOD 466 we read "length" and the script says "value range".

- **An error in the length step is almost never repaired.** The correct option is dropped there in 56 of the 1,099
  answers, and only 3 of those are still correct.
- **Why the length seems wrong, in the 15 answers we read:** in 7 the model computes a wrong length for an option that
  fits; in 7 the series really does not have the length the correct option describes; in 1 it rejects a 31-day month.
- **The final length check does not help.** In all 15 the model writes that the length does not match, and still gives
  that answer.
- **Some final choices are close calls:** two or three options fit the length, the range and the shape.

## Error types: Qwen2.5-7B

625 answers are wrong or invalid (106 ID, 519 OOD). 40 of them were read: 20 ID and 20 OOD, seed 42 (table 6). Qwen does not
write fixed steps, so the type is **the main reason it gives when it drops the correct option**. These types can't be
compared one to one with the ones above.

| Type | read: ID | read: OOD | all 40 |
|---|---|---|---|
| Pattern or story: the shape or the event seems not to fit | 14 | 15 | 29 |
| Length or sampling: the number of values seems not to fit | 5 | 5 | 10 |
| Final choice: correct option kept to the end, another one chosen | 1 | 0 | 1 |

We also compared the length that each option describes with the length of the series ("fits" = within 10 %):

| Option chosen by Qwen | read: ID | read: OOD | all 40 |
|---|---|---|---|
| fits the series length | 4 | 2 | 6 |
| does not fit, but Qwen writes that the length or sampling fits | 7 | 9 | 16 |
| does not fit, and Qwen says nothing about it | 9 | 9 | 18 |

- **In 34 of the 40 answers the chosen option has the wrong length;** the correct option fits in 38 (not in OOD 161 and 742).
- **The 10 % limit is our choice, but it changes little:** with 5 % the chosen option misses in 35, with 15 % in 33. The closest
  miss is 15 % off (OOD 55), the next one 27 %.
- **Examples of what goes wrong:** Qwen does not multiply sampling rate and duration (OOD 226), takes a length from an option as
  the length of the series (OOD 824), forgets its own length check (ID 10), or uses the same pattern against one option and for
  another (ID 85). We did not count how often each of these happens.
- **Qwen names the series length in only about half of all its answers** (106 of 200 ID, 457 of 899 OOD), TimeOmni in all
  1,099. Qwen is right more often when it names it (55.7 against 37.2 on ID, 52.1 against 32.1 on OOD). This is **not a proof of
  cause**: the questions differ, and the number can also be copied from an option.

## What this means for Extension A

E2 removes the values but keeps the sentence with the series length. First E2 results for TimeOmni-1-7B (26 Dec, the
same 75 questions per split; "all" counts an invalid answer as wrong):

| Task 1 | values | success rate | accuracy (all) | accuracy (valid) |
|---|---|---|---|---|
| ID | all (E0) | 97.3 | 90.7 | 93.2 |
| ID | `half` | 98.7 | 92.0 | 93.2 |
| ID | `none` | 100.0 | 94.7 | 94.7 |
| OOD | all (E0) | 96.0 | 78.7 | 81.9 |
| OOD | `half` | 98.7 | 81.3 | 82.4 |
| OOD | `none` | 100.0 | 84.0 | 84.0 |

Paired change of accuracy (all) against E0 (`t3-stats`: bootstrap with 10,000 resamples, seed 42; exact McNemar test):

| Task 1 | values | change | 95 % CI | right → wrong | wrong → right | McNemar p |
|---|---|---|---|---|---|---|
| ID | `half` | +1.3 | [-6.7, +9.3] | 4 | 5 | 1.00 |
| ID | `none` | +4.0 | [-4.0, +13.3] | 4 | 7 | 0.55 |
| OOD | `half` | +2.7 | [-6.7, +12.0] | 6 | 8 | 0.79 |
| OOD | `none` | +5.3 | [-2.7, +13.3] | 3 | 7 | 0.34 |

- **We see no drop without any values.** The small gains may be chance: all four intervals include 0. They also do not
  prove that the scores are equal: a drop of about 4 (ID) or 3 (OOD) points at `none` is still possible.
- **Part of the gain is validity, not accuracy.** At `none` every answer is valid. On the questions that are valid in both
  runs, the model gets 68 → 69 of 73 (ID) and 59 → 61 of 72 (OOD). The other 2 extra correct answers per split come from
  questions that were invalid in E0.
- **The P2-02 hypothesis was only half right.** The score stays well above chance, as expected, but it is far higher than
  the length rule (58.4 / 53.9).
- **Likely reason: the stated length.** In 125 of the 150 answers at `none`, the model keeps only one option after its
  length step, and 118 of those are correct (counted by a one-off script).
- Other causes, such as remembered questions, are not ruled out. A run without the length sentence would test this.

The full E2 analysis is in [`p2-05-no-numbers-analysis.md`](p2-05-no-numbers-analysis.md).

## Limits

- The steps and reasons are what the models write. They don't prove how they reach their answers.
- **Who read the answers:** an AI assistant (Claude) did the first pass over all 80 (40 per model). Parsa then checked 8 per
  model (4 ID, 4 OOD) and changed no type.
- **This check was not blind and, for Qwen, not random:** the first type was visible, and the 8 Qwen answers were picked by the
  assistant and include the least clear ones. So it is a plausibility check, not a measure of agreement between two readers.
- For the 40 Qwen answers, a one-off script (not in the repo) checked the sample, the quoted passages behind each type and the
  length calculations. It can't check whether a type is the right one.
- Some answers give two reasons; the type is the main one (e.g. OOD 161 names the length and the pattern).
- 20 answers per split show which types exist. For TimeOmni, use the last column for shares; for Qwen there is no such count.
- Single Qwen answers are not repeatable. We ran 75 of the OOD questions twice with the same settings: 37 and 33 were right, and
  54 of 75 answers had the same letter. So another run could give other examples in the tables above.
