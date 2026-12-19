# P2-06 · TSRBench feasibility check: go / no-go (7 Dec)

**Proposal: conditional GO**, with 4 conditions (below). The final GO is a **team decision** after the consulting with Ali (16 Dec), together with the team license rule.

*Update 10 Dec (review of PR #52):* the 4 TimeSeriesExam tasks are now **dropped**, not reported separately (condition 2); source = `umd-zhou-lab/TSRBench` at revision `de20bef` (downloaded 7 Dec, never committed). Counts per task and token lengths follow in P2-07 (`notes/parsa/p2-07-tsrbench-counts.md`).

*Update 14 Dec (review of PR #52, Erfaneh):* the published reference now excludes the dropped tasks (33.3 / 30.4 over 11 tasks, unweighted; see the table), and the sample design uses the real P2-07 numbers (350 questions, 39 per task, ±15 points).

Sources: TSRBench paper v2 (arXiv 2601.18744, ICML 2026, Table 2 and Table 6), website https://tsrbench.github.io/, code https://github.com/tianyi-lab/TSRBench (read, not run), dataset https://huggingface.co/datasets/umd-zhou-lab/TSRBench, revision `de20bef327be628cb79fc8f93965ba904470f3fc`. This note was written before the download; question counts per task and token lengths are measured in P2-07.

## Checklist (from the issue)

| Check | Result |
|---|---|
| Data downloadable | Yes, Hugging Face `umd-zhou-lab/TSRBench` @ `de20bef`, 12 JSONL files, 127 MB, not gated. (The repo's `download_data.py` uses `ParadiseYu/TSRBench`, which is not accessible → we use `umd-zhou-lab/TSRBench`.) |
| License | **Not stated** (no LICENSE file on GitHub, no license field on Hugging Face) → condition 4 |
| Format | Multiple choice, answer = one letter. **2 to 6 options** depending on the task (e.g. Event Prediction 2, Quantitative Decision 5, most tasks 4; checked on the downloaded files) → our scorer accepts any letter (checked 5 Dec) |
| Text-only questions | All 4,125. Each question is a JSON line with `question` (with `<ts><ts/>` placeholders), `timeseries` (list of series), `name_of_series`, `choices`, `answer`, `domain`; Perception questions also have `category`. Abductive Reasoning uses a different field (`multiple_choice_question`) → the converter must handle it |
| Categories | 4 dimensions, 15 tasks: Perception (PR, NU, AD, CA), Reasoning (ER, CD, AR, TR, NR, DR, IR), Prediction (TSF, EP), Decision (QualDM, QuantDM); 14 domains (README says 13); 58.1 % of samples multivariate |
| Usable questions | 4,125 in total; per-task counts not in the paper text (only in a figure) → count in P2-07 |
| TimeOmni-1 already reported? | **Yes**, zero-shot, text input (Table 2): TimeOmni-1-7B **36.7**, Qwen2.5-7B **33.7** overall (all 15 tasks, weighted by question count). Without the 4 dropped TimeSeriesExam tasks: **33.3 / 30.4** (11 tasks, unweighted) → zero-shot is not new (pipeline check only) |

## Published per-task numbers (TSRBench Table 2, text input)

| Task | Source (Table 6) | TimeOmni-1 | Qwen2.5-7B | Gap |
|---|---|---|---|---|
| PR Pattern Recognition | TimeSeriesExam | 55.0 | 50.7 | +4.3 |
| NU Noise Understanding | TimeSeriesExam | 59.8 | 50.6 | +9.2 |
| AD Anomaly Detection | TimeSeriesExam | 41.9 | 41.1 | +0.8 |
| CA Comparative Analysis | TimeSeriesExam | 64.6 | 54.9 | +9.7 |
| ER Etiological Reasoning | LEAVES, HAR | 28.0 | 15.1 | +12.9 |
| CD Causal Discovery | CausalRivers | 35.3 | 32.3 | +3.0 |
| AR Abductive Reasoning | GAMETIME | 46.7 | 46.0 | +0.7 |
| TR Temporal Relation | Time-IMM | 24.4 | 28.1 | −3.7 |
| NR Numerical Reasoning | synthetic | 31.5 | 33.2 | −1.7 |
| DR Deductive Reasoning | synthetic | 22.8 | 24.0 | −1.2 |
| IR Inductive Reasoning | typhoon, sunspots | 34.0 | 28.0 | +6.0 |
| TSF Forecasting (MC) | CAMFE | 30.0 | 33.5 | −3.5 |
| EP Event Prediction | TimeCAP | 49.4 | 37.5 | +11.9 |
| QualDM Qualitative Decision | ECG-QA, PTB-XL | 34.0 | 31.0 | +3.0 |
| QuantDM Quantitative Decision | synthetic | 30.3 | 25.7 | +4.6 |
| **Overall, 15 tasks (paper)** | | **36.7** | **33.7** | **+3.0** |
| **Mean of the 11 kept tasks** (no TimeSeriesExam, unweighted) | | **33.3** | **30.4** | **+2.9** |

Unweighted mean gap: +6.0 on the 4 TimeSeriesExam tasks, +2.9 on the other 11. TimeOmni is below Qwen on TR, NR, DR, TSF.

The paper's overall is the mean over all questions, so large tasks count more: with the per-task counts measured in P2-07 it gives 36.65 / 33.67, while the plain mean of the 15 task scores is 39.2 / 35.5. Our sample has the same number of questions per task, so our accuracy is a plain mean of task scores → we compare it with **unweighted** references: 33.3 / 30.4 for the 11 kept tasks (weighted: 33.0 / 30.4), and **31.5 / 27.4** for the 7 tasks in our average (P2-07: without abductive and ECG, which don't fit, causal, on its own line, and forecasting, where the official script fails).

## What is new for us

- **New:** few-shot and remove-the-numbers on TSRBench (TimeOmni paper Appendix K is zero-shot only; TSRBench paper is zero-shot only).
- **Not new:** zero-shot (published above) → used as a pipeline check.
- **Small overlap:** arXiv 2610.05686 (COMMON-TSQA) uses some TSRBench pattern-recognition items with the series removed, mixed with other sources → cite; PR is dropped anyway (condition 2).
- **Good news for remove-the-numbers:** the series are a separate field (`timeseries`), not mixed into the text. L1 / L2 change only that field; numbers in `choices` (e.g. TSF options are number lists) and in the question text stay. Same rules as P2-02.

## Conditions for GO

1. **Length check before sampling (P2-07).** After download: count questions per task and measure tokens per question (Qwen tokenizer). Some sources may be very long (e.g. a 12-lead ECG at 100 Hz for 10 s ≈ 12,000 values ≈ 48k tokens, more than Qwen2.5-7B's 32,768 context). Fix MAX_MODEL_LEN and an exclusion rule **before** drawing the sample; report how many questions were excluded per task. Colab L4 check: ~7 GB left for the KV cache after the bf16 weights ≈ 135k tokens at once, so one long prompt fits but batches get small. Few-shot multiplies prompt length by ~4 → pick the 3 shortest solved examples per task (outside the test sample); if a task still does not fit, no few-shot for that task, and say so.
2. **Overlap.** **Drop** the 4 TimeSeriesExam tasks (PR, NU, AD, CA = all 700 Perception questions) with the reason `timeseriesexam_overlap` and a count (team rule: TimeOmni Appendix K already covers TimeSeriesExam). Published means over the other 11 tasks: TimeOmni 33.3 vs Qwen 30.4 (unweighted, from the table above). Flag **CD**: the paper's CD example uses **East German** rivers, the same region as TimeOmni's Task 2 training data; the format is different (5 sensors, daily, graph options, 4 options vs TimeOmni's 2 series, 12-hourly, 3 options), and the published gap is only +3.0. Report CD separately with this note.
3. **Zero-shot is a loose pipeline check, not an exact one.** TSRBench's open-source pipeline asks for a JSON answer (`{"reasoning", "answer"}`) with structured output, sets no temperature and no max tokens (`temperature=0.0` is commented out), skips unparseable answers (valid-only accuracy), and its run script lists neither TimeOmni-1 nor Qwen2.5 (only Qwen3-8B); Table 2 says "Qwen2.5-7B", not "-Instruct". We use TimeOmni's own `<think>/<answer>` format. So: compare our **valid-only** accuracy with the published numbers of the same tasks (7-task unweighted mean 31.5 / 27.4, above) and the per-task pattern; a gap of a few points is expected; a big gap (> ~8 points overall) → inspect the conversion first.
4. **License not stated.** Academic, evaluation-only use; never commit TSRBench data (our `notes/` rules already block data files); cite the paper; mention the missing license in the report. Optional: ask the authors (GitHub issue) or Ali.

## Sample design (input for P2-07)

- Real P2-07 sample (seed 42): **350 questions, 39 per task over 9 tasks** (38 for forecasting); abductive and ECG (qualitative decision) are fully `too_long`.
- With 39 questions per task the 95 % margin is about ±15 points (at 35 % accuracy), so **no per-task conclusions**. Conclusions at group level instead (≈ ±7–9 points with 100–200 questions per group): "text carries task information" vs "text is only instructions" (tests the TimeOmni paper's Appendix K claim).
- Random baseline = mean of 1/K over the sample (K = 2 to 6), not 25 %.

## One-line hypotheses

- Few-shot: helps base Qwen more than TimeOmni (TimeOmni already has a fixed reasoning template).
- Remove the numbers: drops are small where TimeOmni's gain over Qwen is small (TR, NR, DR, TSF), and larger on ER and EP.
