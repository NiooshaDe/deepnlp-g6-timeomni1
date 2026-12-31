# P2-04 · Task 1 (Scenario Understanding): reproduction analysis (25 Dec)

Tables: [`p2-04-task1-tables.md`](p2-04-task1-tables.md) (generated; counts, ids and letters only). Re-run with
`uv run --with tokenizers python -m timeomni_t3.parsa.task1_analysis --allow-missing` (needs the scored E0 run
folders in `outputs/E0_reproduction/`). **The Qwen2.5-7B-Instruct rows are open** until its E0 runs are scored.

## Result

| TimeOmni-1-7B | n | accuracy (valid) | paper | gap | success rate | paper |
|---|---|---|---|---|---|---|
| ID | 200 | 88.8 ± 2.2 | 90.7 | -1.9 | 98.5 | 97.5 |
| OOD | 899 | 87.7 ± 1.1 | 87.7 | -0.0 | 98.2 | 98.3 |

± is one standard error. It covers the choice of questions, not how much a repeated run would vary. **We reproduce
Task 1:** the ID gap is smaller than one standard error, and there is no OOD gap. Our letters
agree with upstream's `reward` on all 1,099 answers.

Known differences from the paper's setup: vLLM 0.35.0 on a Colab L4, `max_model_len` 16,384 (the paper does not
state its limit), and batch size 8 for ID but 32 for OOD. With gaps this small, we can't see an effect of any of them.

## What the tables show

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

## Error types

150 answers are wrong or invalid (25 ID, 125 OOD). We read 40 of them: 20 ID and 20 OOD, drawn with seed 42 (table 6).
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
| ID | `none` | +4.0 | [-4.0, +12.0] | 4 | 7 | 0.55 |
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

The full E2 analysis (Tasks 2 and 4, Qwen) follows in P2-05.

## Limits

- The steps are what the model writes. They don't prove how it reaches its answer.
- 20 answers per split show which types exist; use the last column for shares.
- 8 of the 40 answers (4 ID, 4 OOD) were read a second time and no type changed. The second reading was not blind: the
  first type was visible.
- **Open:** the Qwen rows.
