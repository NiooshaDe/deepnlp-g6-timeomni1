# P2-01 · Test-set analysis: what the numbers mean (7 Dec)

Tables: [`p2-01-testset-tables.md`](p2-01-testset-tables.md) (generated, counts only). Re-run with
`python -m timeomni_t3.parsa.testset_analysis --tokenizer-dir .hf/tokenizers/qwen2.5-7b-instruct`
(test set from `bash data/download_timeomni.sh`; tokenizer files only, no model weights).
Parser: `timeomni_t3.shared.problem_parser` (0 issues on all 4,054 questions).

## Main findings

1. **Counts match the paper** (Table 3) for every task × split.
2. **Every question states its series length in the text** (`The input length is:N`, `totally N points`,
   `Historical N-hour`, `Over the past N hours`), always equal to the real count. The paper's Task 1
   example (Table 13) does not show this sentence. → Open P2-02 decision (keep or edit the sentence).
3. **Task 1 prompts often do not fit in `max_model_len` = 4,096** (prompt and answer share it):
   24 / 200 ID and 85 / 899 OOD prompts are **longer than 4,096 tokens** (max 6,837), and 48 ID /
   201 OOD leave less than 1,024 tokens for the answer. All other tasks stay under 1,000 tokens.
   The paper's Task 1 success rate (97.5 % ID, 98.3 % OOD) is impossible with 4,096, so the authors
   must have used a larger limit. **For reproduction we should raise `inference.max_model_len`
   (16,384 leaves ≥ 9,500 tokens for the answer)** and test one long question first.
   Tokens are counted with the Qwen2.5 chat template (system + user), as upstream sends them;
   TimeOmni-1-7B has the same tokenizer and template. Our Task 1 mean (≈ 1,950) matches the paper's
   Table 5 (1,962).
4. **Upstream decoding is almost greedy**: `temperature=0.1, top_p=0.001, repetition_penalty=1.05,
   max_tokens=max_model_len` (`eval/inference.py`). Runs should be (nearly) repeatable.
5. **Gold letters are balanced**: the most common letter is 26.7–35.8 % (chance 25 / 33.3 %).
   Task 2 gold relations are 25 % "not causal", 37.5 % each direction (not 1/3 each).
6. **Domains**: 15 distinct `domain` values; Task 1 alone has 10 (7 ID, 3 OOD = Health, Agriculture,
   Education, as in Appendix D.1). Task 3 ID = taxi pick-ups + drop-offs, OOD = electricity load.

## No-model baselines (the most important result for Extension A)

| Task | Simple rule (no model) | ID | OOD | TimeOmni (paper) | Qwen (paper) |
|---|---|---|---|---|---|
| 1 | pick the option that contains the stated length | 58.4 | 53.9 | 90.7 / 87.7 | 48.5 / 42.8 |
| 2 | "the series with the smaller mean is the cause" | **69.6** | **62.5** | **69.3 / 64.0** | 21.6 / 26.3 |
| 4 | "charge only off-peak, discharge only at peak" | 32.6 | 32.1 | 47.9 / 58.9 | 25.5 / 24.9 |

- **Task 2:** the template's step-3 rule alone (it never answers "not causal") scores as high as
  TimeOmni-1. On questions whose gold is a direction it is right 92.8 % (ID) / 83.3 % (OOD). So
  TimeOmni's Task 2 result can be explained by this one rule; deciding "not causal" may add nothing.
  To check in P2-04 / P2-05: how often TimeOmni answers "not causal", and how often it agrees with
  the rule.
- **Task 2, half series:** the rule gives the same answer on the first half of the values in
  97.2 % (ID) / 96.2 % (OOD) of questions → if TimeOmni uses the rule, the **"half" level should
  barely hurt Task 2**.
- **Task 1:** the length sentence alone beats base Qwen (lower bound: only exact numbers like
  "90 days" count, not "three months"). → If the sentence is kept, **Task 1 at "none" can stay
  near 55 %** without any value.
- **Task 4:** the prices alone give only a small edge (≈ 32 % vs 25 %). → Task 4 at "none" should
  fall close to chance.

## ID vs OOD

- Task 1: different domains by design; similar series lengths and prompt sizes; the share of
  prompts over 4,096 tokens is similar (12 % ID, 9.5 % OOD).
- Task 2: OOD has some shorter series (min 21 vs 56); the mean rule is weaker on OOD (83.3 % vs
  92.8 % on direction questions), like TimeOmni (64.0 vs 69.3).
- Task 3: OOD series always 60 values (details: Erfaneh's
  [`task3-test-set.md`](../erfaneh/task3-test-set.md), #47). Task 4: always 48 values; the
  peak / off-peak hours are the same in every question, the rates differ (2 pairs ID, 3 OOD).

## Data quirks (for the report)

- 11 OOD Task 1 questions (0 ID) have an option that runs over several lines (counted by
  script: a line break inside the option). In 4 (ids 32, 43, 461, 893) it is the same
  data-generator description with Python code (`np.random.normal(50000, 5000, 60)`). Its 60 is
  the series length only in id 43, where it is the gold option; in the other 3 it is a wrong
  option and the series has 52, 52 or 90 values. The other 7 have 4-line options without code.
- Task 4 note has a template typo (`{{2,4}}`); Task 3 events have typos ("02High temperature").
- Task 2 option order changes per question; the "not causal" option is A / B / C about equally.

## Hypotheses for P2-05 (one sentence each)

- Task 2: "half" ≈ original; "none" → about the "not causal" share or chance.
- Task 1: with the length sentence kept, "none" stays well above chance (≈ length-only baseline).
- Task 4: "none" ≈ 25–33 %.
