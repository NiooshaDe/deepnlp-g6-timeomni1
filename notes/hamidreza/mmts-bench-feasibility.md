# MMTS-Bench feasibility check (P4-04, 7 Dec)

**Decision: no-go for MMTS-Bench.** There is no accessible canonical release: the paper's data repository returns HTTP 401, and the only public copy is not linked from the paper and differs from the paper's own format and subtask counts. Results on this copy could not be tied to the benchmark the paper describes.

**Separate, unresolved concern: no data license.** No license is published for the MMTS-Bench data. TSRBench (P2-06) also has no stated license, so the team needs one rule for all Extension B benchmarks. This is an open question for the consultation with Ali, whose date is not set yet.

**Backup: not chosen yet.** Two candidates remain, each with open points:
- **Time-MQA (TSQA)**, real-world data, without its arithmetic questions;
- **TimerBed**, real-world signal classification.

The TSAIA multiple-choice subset is unsuitable for our text-only protocol. E7 proposes ChatTime TSQA (synthetic, PR #55), so Time-MQA no longer overlaps with another extension, and a real-world benchmark would complement E7. The choice needs team agreement (see [Backup plan](#backup-plan)).

MMTS-Bench can be reconsidered if the authors publish a canonical release that matches the paper.

## MMTS-Bench

Paper: Yin et al., [arXiv 2602.08588v1](https://arxiv.org/abs/2602.08588) (KDD 2026, per the paper header).

| Check | Result |
|---|---|
| Official data | The paper's [anonymous repository](https://anonymous.4open.science/r/MMTS-BENCH-BEF7/) (Abstract footnote 1, Appendix E) returned HTTP 401 on 6 and 7 Dec. No MMTS-Bench dataset was found on Hugging Face or GitHub. |
| Download | Five CSV files in the [MMTS-Bench-Explorer Space](https://huggingface.co/spaces/MMTS-Bench/MMTS-Bench-Explorer/tree/ab6d1eb500e2a8101125053cda8d9b0b5a6ed200), revision `ab6d1eb` (latest on 7 Dec). The paper does not link this Space. |
| License | None found for the data. CC BY 4.0 on arXiv covers the paper only. |
| Size | 2,424 questions: Base 700, InWild 1,084, Match 400, Align 240. This matches the paper (Abstract, Appendix A.3). |
| Format | 2,032 lettered questions with 2, 3 or 4 options, and 392 numerical questions (all in Base). |
| TimeOmni-1 reported? | No. "TimeOmni" does not occur in v1. Table 2 includes Qwen2.5-7B (text, 0.45 average). |

| File (`Benchmark/`) | Rows | 2 opt. | 3 opt. | 4 opt. | Numerical | SHA-256 (first 12) |
|---|---:|---:|---:|---:|---:|---|
| `Base/synthtic_qa_700.csv` | 700 | 27 | 100 | 181 | 392 | `b73ff4f90131` |
| `InWild/tsqa_1084.csv` | 1,084 | 541 | 0 | 543 | 0 | `e940bfe937d7` |
| `Match/qats_400.csv` | 400 | 0 | 0 | 400 | 0 | `ab5b51a821a7` |
| `Align/caption2ts_qa_120.csv` | 120 | 0 | 0 | 120 | 0 | `5e544fabeac9` |
| `Align/ts2caption_qa_120.csv` | 120 | 0 | 0 | 120 | 0 | `087894462504` |

Categories in `task_type` by subset:

- **Base:** basic analysis 200; index, noise, seasonality, stationarity and trend analysis 100 each.
- **InWild:** 35 combinations of five feature tags and five reasoning tags.
- **Match:** choose it, find it, reverse it and smooth it, 100 each.
- **Align:** `caption`; the direction comes from the file.

Differences from the paper:

- Appendix D.2 Table 23 counts 568 Base choice questions and 2,292 categorical questions. The release has 308 and 2,032. Table 10 lists a different size (2,524 / 1,724).
- The paper reports 140 InWild subtask types; the release has 35 tag combinations.
- It is unclear whether this copy is the release the paper evaluated.

Conversion issues:

- **Structural conversion:** feasible for 2,030 lettered questions. Two InWild questions (66 and 976) repeat a gold option letter and would be dropped. The 392 numerical questions have no options and would also be dropped.
- **Comparability:** results would not be comparable to the paper's. The paper averages five runs at temperature 1.0 and uses `<final_answer>`.
- **Context length (not a no-go reason):** the raw CSV content (series, question and options) is at least 4,096 tokens (Qwen2.5-7B-Instruct and TimeOmni-1-7B tokenizers) in 917 of the 2,032 lettered questions, at least 16,384 in 154, and at most 23,475. These counts exclude the chat template and the output budget. Zero-shot runs would need a larger `max_model_len` than the default 4,096, and few-shot prompts at 16,384 would not fit for the longest questions. Series values already have at most two decimal places, so rounding would shorten them little.

## Backup candidates

[TimeSeriesExamAgent](https://github.com/magwiazda/TimeSeriesExamAgent), also permitted by CONTRIBUTING.md, has no license file and no released question set.

### TSAIA

[TSAIA](https://huggingface.co/datasets/Melady/TSAIA) (CC BY 4.0, revision `5646575`) has 1,054 questions, the size TimeOmni-1 v3 cites (Section 3.2). Only 150 are multiple choice; the other 904 `analysis_questions` are open-ended analysis tasks with task-specific metrics, which do not fit our letter scorer.

- **Content:** all 150 are finance questions of four types: value at risk and Sharpe ratio (50 each, three options), and market alpha and beta (25 each, two options). Chance is 38.9%.
- **Format:** the questions are written for a code-executing agent. The prompt asks for Python code that stores a letter in a variable, and the inputs are in pickle files. The text field `data_info` holds only historical stock prices. Compared with the generator (`gen_eval_mc.py`), it lacks calculation inputs: the value-at-risk confidence level (stated in 0 of 50 prompts), the risk-free rate and evaluation-window prices of the Sharpe ratio questions, and the market index series of the alpha and beta questions. Value at risk is also computed on future returns, which are the forecasting target and intentionally not given.
- **Text-only use:** none of the 150 questions can be answered from the text alone, so TSAIA is unsuitable for our text-only protocol.
- **Sample size:** at 50% accuracy, the 95% interval for one accuracy is about ±8 points with 150 questions. Whether this is enough depends on the expected effect size: a large gap from chance or between conditions could be detected, but per-type results (25–50 questions) or differences of a few points could not.

### Time-MQA (TSQA)

[Time-MQA](https://huggingface.co/datasets/Time-MQA/TSQA) ([ACL 2025](https://aclanthology.org/2025.acl-long.1437/)) is Apache-2.0 and gated with automatic approval: each member must sign in and accept the terms. It is a different benchmark from E5's TSAQA.

### File and counts

- **File identity:** `Open_Ended_QA/open_ended_QA.csv`, dataset revision `a7f9e95` (latest on 7 Dec). The size is 19,298,869 bytes, the same as the size listed on the Hub. SHA-256 is `64e6453f4f84b46135d6cc386399a3dae7852877f39649939319390fdf488ff4`; the Hub hides file hashes for gated datasets, so it could not be compared.
- **Fields:** `application_domain`, `task_type`, `question_format`, and `QA_list` (a JSON fragment with `question` and `answer`). There is no id or split field.

| `question_format` | Card | Rows | Empty | Excluded | Structurally convertible |
|---|---:|---:|---:|---:|---:|
| `multiple_choice` | 11,281 | 11,283 | 10 | 547 without option labels, 226 without a leading gold letter, 45 with repeated option text | **10,455** |
| `true/false`, `True/False` | 6,919 | 6,918 | 2 | 147 whose answer does not start with True/False | **6,769** |
| `open_ended_question` | 12,510 | 19,428 | 4 | all (free-text answers; one record is not valid JSON) | 0 |
| Total | 37,629 | 37,629 | | | 17,224 |

The card's total of 37,629 (its size table) matches the file, but its per-format counts in the prose add up to 30,710. Most of the difference is in open-ended questions (12,510 on the card, 19,428 in the file). "Structurally convertible" means a question, options and a gold letter could be parsed. It does not mean the answer is correct.

- **Options:** multiple choice has 2 (1,440), 3 (3,256) or 4 (5,759) options; true/false has 2.
- **Baselines:**
  - Chance is 31.0% for multiple choice and 50% for true/false.
  - The gold letter is B in 41.9% of multiple-choice questions (A 2,839, B 4,378, C 2,613, D 625).
  - The gold answer is False in 61.1% of true/false questions.
- **Categories:** `task_type` is free text, with 940 distinct values among the convertible multiple-choice questions and 676 among the true/false ones. Keep the original value in `source_category`. Any grouping used for stratification belongs in a separate field.
- **Domains:** Healthcare 10,344, Nature 4,316, Web 2,242, Energy 172, Traffic 150. Only five of the card's 12 domains appear.
- **Context length:** question text is at most 617 tokens (Qwen2.5-7B-Instruct and TimeOmni-1-7B tokenizers). The prompt template and few-shot examples were not measured.

### Answer checks

Only questions whose answer can be computed from the series were checked. The rest are unverified.

**Population:** structurally convertible multiple-choice questions that ask for the mean, average, highest, maximum, largest, lowest, minimum or smallest value of one bracketed series, with numeric options. Questions were excluded when:

- the stem refers to part of the series or a derived quantity (e.g. first, last, between, range, difference, change, median, outlier);
- the stem asks about variability, volatility or fluctuation rather than a value (e.g. data row 30560, "highest variability");
- the stem says "peaks", "troughs", "a peak", "local", "seasonal" or "cycle", which point to local extremes.

All checked maximum and minimum stems were read by hand; the remaining ones ask for the extreme value of the whole series.

**Correctness rules:**

- An option is correct if it is within half a unit of its last decimal place of the true value.
- With "closest", "approximately" or similar wording, the nearest option is correct, including ties.

| Question | Checked | Gold correct | Another option correct | No option correct, gold nearest | No option correct, gold not nearest |
|---|---:|---:|---:|---:|---:|
| Mean, exact wording | 443 | 36 | 44 | 135 | 228 |
| Maximum | 45 | 45 | 0 | 0 | 0 |
| Minimum | 14 | 14 | 0 | 0 | 0 |

With approximate wording, the nearest option is the correct one: the gold is nearest in 31 of 61 mean questions and another option is nearer in 30.

These results describe only the 563 audited questions (5.4% of the 10,455 convertible multiple-choice questions). They do not estimate label accuracy for the rest of the file.

- **Incorrect labels:** another option is correct, or nearer under approximate wording. This applies to 44 exact-wording and 30 approximate-wording mean questions. For example, in data row 25591 (counting from 0), option A equals the mean but the gold is B.
- **Invalid answer choices:** no option equals the true mean (363 of 443 exact-wording mean questions). In 228 of these, the gold is not even the nearest option. For example, data row 29 has mean 12.06 and gold `12.56`.
- **Extreme values:** all 59 gold labels are correct, but the sample is small.
- **Qualitative questions:** labels such as seasonality or trend on about 24 points cannot be checked this way. TimeOmni-1 v3 found many ambiguous Time-MQA questions caused by missing context (Section 3.1). In its Appendix C (Figure 9), models reach only 50–60% on Time-MQA anomaly detection, where the questions lack the context needed to decide; multiple-choice and true/false tasks saturate in the in-distribution setting.

### Limitations before use

- **Held-out split:** none. The card says a dedicated evaluation set will be released later. These questions come from a corpus that was used to fine-tune the Time-MQA models.
- **Contamination:** TimeOmni-1's training data does not include Time-MQA (TimeOmni-1 v3, Appendix D.1), but its Table 1 evaluates Time-MQA fine-tuned models, and Section 3.1 and Appendix C evaluate models on Time-MQA questions. The paper does not say which Time-MQA files or questions were used, so overlap with this file is unknown. Time-MQA's series come from public datasets. Overlap with TimeOmni-1's sources, with E5's TSAQA, or with Qwen2.5's pre-training data was not checked.
- **Leakage between questions:** there are no exact question-and-answer repeats. However, 297 series appear verbatim in more than one convertible question (635 questions). This is a lower bound: overlapping windows and rewritten values were not checked. The few-shot pool must be split by series.
- **Converter:** the project has no Time-MQA converter registered yet.

Before adoption, the team needs to:

- exclude arithmetic questions entirely (mean, extreme values and other computed quantities). The audited mean questions have a correct gold answer in only 36 of 443 cases, and the label reliability of the other arithmetic questions has not been established, so they are excluded as a group;
- review a sample of qualitative labels;
- accept the lack of a held-out split.

### TimerBed

[TimerBed](https://github.com/AdityaLab/TimerBed) ([arXiv 2411.06018](https://arxiv.org/abs/2411.06018), commit `e688d84`) turns real-world time-series classification datasets into questions for LLMs. Three of its tasks fit a lettered text-only format:
- human activity recognition (HAR): 2,520 test items, 6 classes;
- computer type (CTU): 250 items, 2 classes;
- TEE: 42 items, 7 classes.

Each task has separate train files for a disjoint few-shot pool. TimeOmni-1 v3 does not mention TimerBed or its source datasets.

Open points:

- **License:** the repository has no license. UCI HAR is CC BY 4.0, and the terms of the other source datasets were not checked. The same rule as for MMTS-Bench and TSRBench applies.
- **Class names:** the test files hold label numbers only. For HAR, CTU and TEE the repository does not map them to class names, which are needed as options. The mapping must be confirmed from the original datasets, not guessed.
- **Context length:** the raw series alone take about 4.8k (HAR), 7.8k (CTU) and 3.5k (TEE) tokens. Zero-shot needs a `max_model_len` of 8,192–16,384, and 3-shot needs close to 32,768.
- **Number format:** 194 HAR rows and 2 TEE rows use scientific notation, so the series must be written as plain decimals before parsing.
- **Scope:** TimerBed tests classification of raw signals rather than multi-step reasoning, and HAR dominates the item count, so the sample needs a cap per task.

## Backup plan

Proposed timeline, to be agreed by the team:

| Date | Step |
|---|---|
| 9–14 Dec | Validate the candidates: for Time-MQA, read a random sample of qualitative labels (arithmetic questions excluded); for TimerBed, confirm the class names, the license terms and the context budget. |
| Date to be set | Consultation with Ali: one license rule for Extension B benchmarks without a stated license (MMTS-Bench, TSRBench); whether the MMTS-Bench no-go stands; whether a replacement benchmark is required, and which candidate fits. |
| After the consultation | Team decision on the backup, recorded on Issue #40. |
| By 21 Dec | Converter and config for the chosen benchmark (end of M2). |
| From 22 Dec | Runs with the other Extension B benchmarks (M3). |

## Reproduce

```bash
base=https://huggingface.co/spaces/MMTS-Bench/MMTS-Bench-Explorer/resolve/ab6d1eb500e2a8101125053cda8d9b0b5a6ed200/Benchmark
mkdir -p data/raw/mmts_bench data/raw/time_mqa
for f in Base/synthtic_qa_700.csv InWild/tsqa_1084.csv Match/qats_400.csv \
         Align/caption2ts_qa_120.csv Align/ts2caption_qa_120.csv; do
  curl -fLsS -o "data/raw/mmts_bench/$(basename "$f")" "$base/$f"
done
```

For Time-MQA, accept the terms on the Hub, then download `Open_Ended_QA/open_ended_QA.csv` at revision `a7f9e95` into `data/raw/time_mqa/`. Compare the hashes with the ones above:

```bash
shasum -a 256 data/raw/mmts_bench/*.csv data/raw/time_mqa/open_ended_QA.csv
```

Save the script below as `/tmp/check.py` and run it from the repository root with Python 3.10 or later. It prints every count in this note as JSON:

```bash
python -I /tmp/check.py data/raw/mmts_bench data/raw/time_mqa/open_ended_QA.csv
```

The optional third argument adds the token counts. It needs [uv](https://docs.astral.sh/uv/) and a pinned `tokenizer.json`. The commands below download the two tokenizer files into `.hf/tokenizers/`, which `.gitignore` excludes:

```bash
mkdir -p .hf/tokenizers/qwen2.5-7b-instruct .hf/tokenizers/timeomni-1-7b
curl -fLsS -o .hf/tokenizers/qwen2.5-7b-instruct/tokenizer.json https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/a09a35458c702b33eeacc393d103063234e8bc28/tokenizer.json
curl -fLsS -o .hf/tokenizers/timeomni-1-7b/tokenizer.json https://huggingface.co/anton-hugging/TimeOmni-1-7B/resolve/22ae9bf80572bd309d5926b66d608754c53172a0/tokenizer.json
for t in qwen2.5-7b-instruct timeomni-1-7b; do
  uv run --no-project --with tokenizers==0.21.1 python -I /tmp/check.py \
    data/raw/mmts_bench data/raw/time_mqa/open_ended_QA.csv ".hf/tokenizers/$t/tokenizer.json"
done
```

The two `tokenizer.json` files have SHA-256 prefixes `c0382117ea32` (Qwen2.5-7B-Instruct) and `9c5ae00e602b` (TimeOmni-1-7B). Both give `"mmts_lettered": 2032`, `"mmts_at_least_4096": 917`, `"mmts_at_least_16384": 154`, `"mmts_max": 23475` and `"time_mqa_question_max": 617`.

<details>
<summary><code>check.py</code></summary>

```python
"""Recompute the counts and answer checks of mmts-bench-feasibility.md (standard library only)."""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal

csv.field_size_limit(10**9)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f, strict=True)


# MMTS-Bench: options are labelled at line starts, or as "A) Time Series N" in Match and caption2ts.
LINE = re.compile(r"^[ \t]*(?:<option>[ \t]*)?(?:\(([A-Z])\)|([A-Z])[.)])\s*(?=\S)", re.M)
REF = re.compile(r"(?:^|\s)([A-Z])\)\s+(?=Time Series \d+\b)")
MMTS = ["synthtic_qa_700", "tsqa_1084", "qats_400", "caption2ts_qa_120", "ts2caption_qa_120"]


def mmts(folder):
    out = {}
    for name in MMTS:
        counts, invalid = Counter(), []
        for r in read(f"{folder}/{name}.csv"):
            if r["qa_type"] == "numerical":
                counts["numerical"] += 1
                continue
            if name.startswith(("qats", "caption2ts")):
                labels = REF.findall(r["option"])
            else:
                labels = [a or b for a, b in LINE.findall(r["option"])]
            counts[f"{len(labels)} options"] += 1
            if set(labels) != set("ABCDEFGH"[: len(labels)]) or r["answer"].strip() not in labels:
                invalid.append(r["num"])
        out[name] = {**dict(sorted(counts.items())), "invalid_labels": invalid}
    return out


# Time-MQA: options are the longest in-order run A, B, C... of "A)", "(A)", "A." or "A:" labels.
LABEL = re.compile(r"(?:(?<=\s)|(?<=^)|(?<=[;:,.?]))\(?([A-Ha-h])(?:\)|\.(?=\s)|:)\s*(?=\S)")
GOLD = re.compile(
    r"^\s*(?:\**\s*)?(?:(?:the\s+)?correct\s+answer\s*(?:is)?\s*[:\-]?\s*|answer\s*[:\-]\s*|option\s+)?"
    r"\(?([A-Ha-h])(?:\)|\.|:|\s|,|$)",
    re.I,
)
SERIES = re.compile(r"\[(-?\d[\d.eE+\-]*(?:\s*,\s*-?\d[\d.eE+\-]*)+)\]")


def options(question):
    hits = [(m.start(), m.end(), m.group(1).upper()) for m in LABEL.finditer(question)]
    best = []
    for i, hit in enumerate(hits):
        if hit[2] != "A":
            continue
        run = [hit]
        for h in hits[i + 1 :]:
            if h[2] == chr(ord(run[-1][2]) + 1):
                run.append(h)
        best = max(best, run, key=len)
    if len(best) < 2:
        return 0, []
    ends = [s for s, _, _ in best[1:]] + [len(question)]
    return best[0][0], [
        (L, question[e:end].strip(" ;,\n\t")) for (_, e, L), end in zip(best, ends, strict=True)
    ]


def gold_letter(answer, opts):
    m = GOLD.match(answer)
    if m:
        return m.group(1).upper()
    hit = [L for L, t in opts if t and answer.lower().startswith(t.lower())]
    return hit[0] if len(hit) == 1 else None  # fallback: answer starts with one option's text


def time_mqa(path):
    out = defaultdict(Counter)
    mc, tf = [], []
    for i, r in enumerate(read(path)):
        fmt = r["question_format"].lower()
        out["rows"][fmt] += 1
        try:
            d = json.loads("{" + r["QA_list"] + "}", strict=False)
        except json.JSONDecodeError:
            out["invalid_json"][fmt] += 1
            continue
        q, a = d.get("question") or "", str(d.get("answer") or "")
        if not q or not a.strip():
            out["empty"][fmt] += 1
        elif fmt == "multiple_choice":
            start, opts = options(q)
            g = gold_letter(a, opts) if opts else None
            texts = [re.sub(r"\W+", " ", t).strip().lower() for _, t in opts]
            if not opts:
                out["mc_excluded"]["no option labels"] += 1
            elif g not in [L for L, _ in opts]:
                out["mc_excluded"]["no gold letter"] += 1
            elif len(set(texts)) < len(texts):
                out["mc_excluded"]["repeated option text"] += 1
            else:
                mc.append((i, r, q, opts, g, q[:start]))
        elif fmt == "true/false":
            m = re.match(r"^\W*(true|false)\b", a, re.I)
            if m:
                tf.append((i, r, q, m.group(1).lower()))
            else:
                out["tf_excluded"]["no leading True/False"] += 1
    out["convertible"] = Counter(
        multiple_choice=len(mc), true_false=len(tf), total=len(mc) + len(tf)
    )
    out["mc_option_count"] = Counter(len(p[3]) for p in mc)
    out["mc_gold"] = Counter(p[4] for p in mc)
    out["mc_chance_percent"] = Counter(
        value=round(100 * sum(1 / len(p[3]) for p in mc) / len(mc), 1)
    )
    out["tf_gold"] = Counter(p[3] for p in tf)
    out["distinct_task_type"] = Counter(
        multiple_choice=len({p[1]["task_type"] for p in mc}),
        true_false=len({p[1]["task_type"] for p in tf}),
    )
    out["domain"] = Counter(p[1]["application_domain"] for p in mc + tf)
    owners = defaultdict(set)
    for i, _, q, *_ in mc + tf:
        for s in SERIES.findall(q):
            owners[s.replace(" ", "")].add(i)
    shared = [v for v in owners.values() if len(v) > 1]
    out["shared_series"] = Counter(series=len(shared), questions=len(set().union(*shared)))
    out.update(label_checks(mc))
    return out


# Answer checks: whole-series mean, maximum or minimum of one bracketed series, numeric options.
PART = re.compile(  # part of the series, a derived quantity, or not the value itself
    r"\b(first|last|between|after|before|subset|period|week|month|day|hour|half|segment|window|"
    r"moving|rolling|from|range|differ\w*|spread|change|growth|rate|increase|decrease|drop|"
    r"deviation|variance|median|mode|ratio|sum|total|minus|percent\w*|index|position|time|when|"
    r"occur\w*|where|which (?:data )?point|excluding|without|outlier|anomal\w*|second|third|"
    r"variab\w*|volatil\w*|fluctuat\w*)\b"
)
LOCAL = re.compile(r"\b(local|a peak|seasonal|cycl\w*|peaks|troughs)\b")
MAX = re.compile(r"\b(highest|maximum|max|largest)\b")
MIN = re.compile(r"\b(lowest|minimum|min|smallest)\b")
APPROX = re.compile(
    r"\b(closest|nearest|approximate\w*|approx\.?|about|roughly|estimate\w*|near)\b"
)
NUMBER = re.compile(r"\s*(-?\d+(?:\.\d+)?)\s*\.?\s*")


def label_checks(mc):
    out = defaultdict(Counter)
    for *_, opts, g, stem in mc:
        stem = stem.lower()
        if re.search(r"\b(mean|average)\b", stem):
            kind = "mean"
        elif LOCAL.search(stem) or bool(MAX.search(stem)) == bool(MIN.search(stem)):
            continue
        else:
            kind = "max" if MAX.search(stem) else "min"
        c = out[f"check_{kind}"]
        series, nums = SERIES.findall(stem), [NUMBER.fullmatch(t) for _, t in opts]
        if PART.search(stem):
            c["excluded: part, derived or not the value"] += 1
        elif len(series) != 1:
            c["excluded: not one series"] += 1
        elif not all(nums):
            c["excluded: non-numeric options"] += 1
        else:
            values = [Decimal(x) for x in series[0].split(",")]
            target = sum(values) / len(values) if kind == "mean" else max(values)
            target = min(values) if kind == "min" else target
            texts = [m.group(1) for m in nums]
            gap = {L: abs(Decimal(t) - target) for (L, _), t in zip(opts, texts, strict=True)}
            places = {L: len(t.partition(".")[2]) for (L, _), t in zip(opts, texts, strict=True)}
            correct = {L for L in gap if gap[L] <= Decimal(5) / 10 ** (places[L] + 1)}
            nearest = {L for L in gap if gap[L] == min(gap.values())}
            if APPROX.search(stem):
                c[f"approximate: gold {'' if g in nearest else 'not '}nearest"] += 1
            elif g in correct:
                c["exact: gold correct"] += 1
            elif correct:
                c["exact: another option correct"] += 1
            else:
                c[f"exact: no option correct, gold {'' if g in nearest else 'not '}nearest"] += 1
    return out


def tokens(tokenizer, mmts_folder, time_mqa_csv):
    """Raw question content only: no chat template, system prompt or output budget."""
    from tokenizers import Tokenizer

    encode = Tokenizer.from_file(tokenizer).encode
    mmts_n = sorted(
        len(encode("\n".join([r["value"], r["question"], r["option"]])).ids)
        for name in MMTS
        for r in read(f"{mmts_folder}/{name}.csv")
        if r["qa_type"] != "numerical"
    )
    tmqa_max = 0
    for r in read(time_mqa_csv):
        if r["question_format"].lower() in ("multiple_choice", "true/false"):
            try:
                q = json.loads("{" + r["QA_list"] + "}", strict=False).get("question") or ""
            except json.JSONDecodeError:
                continue
            tmqa_max = max(tmqa_max, len(encode(q).ids))
    return {
        "mmts_lettered": len(mmts_n),
        "mmts_max": mmts_n[-1],
        "mmts_at_least_4096": sum(n >= 4096 for n in mmts_n),
        "mmts_at_least_16384": sum(n >= 16384 for n in mmts_n),
        "time_mqa_question_max": tmqa_max,
    }


if __name__ == "__main__":
    report = {"mmts_bench": mmts(sys.argv[1]), "time_mqa": time_mqa(sys.argv[2])}
    if len(sys.argv) > 3:
        report["tokens"] = tokens(sys.argv[3], sys.argv[1], sys.argv[2])
    print(json.dumps(report, indent=1, sort_keys=True))
```

</details>
