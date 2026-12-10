# Task 4 · Decision Making: onboarding notes

These notes summarize the official Task 4 setup, published reproduction targets, the answer-scoring path, and its relevance to P4. The example observations are descriptive only; they are not a full test-set analysis or a new model evaluation.

## Official numbers to reproduce

Accuracy is reported on valid answers; success rate (SR) is the proportion of all outputs that produce a valid, extractable answer.

| Model | Task 4 ID accuracy | Task 4 OOD accuracy | ID / OOD SR |
|---|---:|---:|---:|
| TimeOmni-1-7B | 47.9% | 58.9% | 100% / 100% |
| Qwen2.5-7B-Instruct | 25.5% | 24.9% | 100% / 100% |

These are the paper's published targets, not results from a run in this repository. Table 3 reports 188 ID and 273 OOD Task 4 test questions. In the official test files, every Task 4 question has four options (A–D), so chance accuracy is 25%; the published Qwen2.5-7B-Instruct accuracy is at chance level.

## Task and splits

Task 4 evaluates decisions about the outcomes of actions that have not yet been taken. The paper uses CityLearn building-load data and a sandbox with battery charge/discharge operations under dynamic peak-valley electricity prices. Each question provides 48 hours of building-load history and pricing information; the model selects a charging/discharging strategy for the following 24 hours. The OOD test set uses two buildings whose load patterns differ significantly from those in the training and ID sets.

## What the sampled questions show

Eight official Task 4 questions were reviewed: `question_id` prefixes 1, 48, 95 and 142 from the ID file and 1, 69, 137 and 205 from the OOD file. In these examples, the question gives the battery capacity, current charge level and maximum charging and discharging power, 48 hours of hourly building load, and the next day's peak and off-peak price hours. It asks the model to predict the next day's load and then select one of four candidate sets of charging and discharging hours; only the selected option is scored. The gold response is a single option letter. These observations describe only the reviewed examples; they do not establish how frequent any feature is in the full test set.

The official testbed has separate ID and OOD files. Use the split together with `question_id` when identifying an item because IDs can repeat across files. The repository does not commit copies of these test questions or their time-series values.

## Output format and scoring

Task 4 is a discrete-choice task. The system prompt requests reasoning in `<think>...</think>` and one uppercase option letter in `<answer>...</answer>`.

The pinned scorer takes the first `<answer>...</answer>` span, removes characters other than letters and whitespace, and compares the result with the gold letter as a case-insensitive exact match. An answer such as `Option B` is therefore valid but wrong; valid-answer accuracy and SR describe different things. The paper reports accuracy on valid answers and SR over all outputs. No Task 4 model inference or new score calculation was performed for these notes.

## What this means for P4

- **P4-01, Task 4 reproduction analysis (#37):** compare both models' actual E0 accuracy and SR with the published ID/OOD targets. Explain any gap from measured outputs; do not infer a reproduction result from the targets alone.
- **P4-02, shuffle-the-time-order (#38):** chronology may matter to action selection, while magnitudes and price context may also provide cues. A later interpretation should distinguish these explanations and use the approved transform and matched baseline.
- **P4-04 and P4-05, benchmark feasibility and conversion (#40–#41):** keep those Extension B decisions separate from the official Task 4 reproduction. The onboarding figures above are not MMTS-Bench results.
- **P4-08, reproducibility demo (#44):** show the original Task 4 input, model answer, and official score only after the required inference setup and checks are available.

## Open questions for later work

- Which details of battery state, operating limits, and peak-valley prices distinguish the candidate schedules in each question?
- Do the OOD buildings change which temporal or pricing cues are useful, and how should that be tested against the paper's split definition?
- If a later shuffle condition changes Task 4 accuracy, how much of the change is attributable to chronology rather than the distribution of observed values?

These are questions for inspection or later experiments, not findings established by the onboarding sample.

## References

- Guan et al., *TimeOmni-1: Incentivizing Complex Reasoning with Time Series in Large Language Models*, v3, §3.1, Table 1, and Appendix D.1–D.2. [Paper](https://arxiv.org/html/2509.24803v3).
- Official TimeOmni-1 testbed, pinned revision `a9ee07f`. [Dataset files](https://huggingface.co/datasets/anton-hugging/timeomni-1-testbed/tree/a9ee07f).
- Official answer parsing and scoring: [`eval/utils.py`](https://github.com/AntonGuan/TimeOmni-1/blob/b0f8acae935cc0e2e1c3ee07be5b0e08e582f1dd/eval/utils.py) and [`eval/get_score.py`](https://github.com/AntonGuan/TimeOmni-1/blob/b0f8acae935cc0e2e1c3ee07be5b0e08e582f1dd/eval/get_score.py), at the TimeOmni-1 commit pinned by the repository's submodule (`b0f8aca`).
- Project reproduction targets and evaluation conventions: [README.md](../../README.md#reproduction-targets) and [CONTRIBUTING.md](../../CONTRIBUTING.md#shared-conventions-apply-to-every-issue).
