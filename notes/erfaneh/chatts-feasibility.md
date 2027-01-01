# P3-05 · Extension B Feasibility Check: ChatTS Evaluation Datasets

**Issue:** `#33` · **Owner:** Erfaneh · **Verdict:** **NO-GO (ChatTS)** *(initial `Time-MQA` backup recommendation superseded; see [`e7-benchmark-selection.md`](e7-benchmark-selection.md) — E7 replacement: **`ChatTime TSQA`**, **Approved by the team**; technical implementation and registration PR tracked in `PR #75`)*

## 1. Official Sources, Availability & Licenses

| Component | Primary Source | License & Caveats |
|---|---|---|
| **Paper** | Xie et al., *"ChatTS: Aligning Time Series with LLMs via Synthetic Data for Enhanced Understanding and Reasoning"*, [arXiv:2412.03104](https://arxiv.org/abs/2412.03104) / [PVLDB Vol. 18, pp. 2385–2398 (2025)](https://www.vldb.org/pvldb/vol18/p2385-xie.pdf) | — |
| **Code Repo** | [NetManAIOps/ChatTS](https://github.com/NetManAIOps/ChatTS) (`evaluation/dataset/` contains only `.gitkeep`) | **MIT License** (verified in repo `LICENSE` and `evaluation/*.py` headers) |
| **Model Weights** | [bytedance-research/ChatTS-14B](https://huggingface.co/bytedance-research/ChatTS-14B), [ChatTS-8B](https://huggingface.co/bytedance-research/ChatTS-8B) | **Apache-2.0** (per Hugging Face metadata; not downloaded) |
| **Evaluation Datasets** | [Zenodo 10.5281/zenodo.14349206](https://doi.org/10.5281/zenodo.14349206) — `dataset_a.json` (`7,414,712` B), `dataset_b.json` (`38,490,320` B), `README.md` (`2,143` B), downloaded locally to gitignored `data/raw/chatts/` and MD5-verified | Declared **CC BY 4.0** (open access), requiring attribution to the dataset and sources (`NAB`, `Weather`, `Oracle`, `AIOps`). **Caveats in Zenodo `README.md`:** includes an informal ShareAlike sentence despite CC BY 4.0, and leaves literal unfilled license placeholders for `Oracle` (`zenodo.org/records/6955909`) and `AIOps` (`netmanaiops/kpi-anomaly-detection`) — treated as an unresolved documentation limitation rather than proof of incompatibility. |

Per the Zenodo `README.md`, the external `MCQ2` subset (from [behavioral-data/TSandLanguage](https://github.com/behavioral-data/TSandLanguage), Merrill et al. 2024 — explicitly excluded by `CONTRIBUTING.md`) is **not** distributed in Zenodo `14349206`, and programmatic inspection confirmed `0` Merrill/`MCQ2` items in both JSON files.

---

## 2. Dataset Structure, Counts & Category Audit

Every record shares the exact 6-key schema `('ability_types', 'answer', 'attributes', 'cols', 'question', 'timeseries')` with `len(ability_types) == len(attributes)` and `<ts><ts/>` count `== len(timeseries)` on 100% of records. Multiple sub-questions for the same time series are bundled into one numbered `question` string.

### Record, Sub-Question & Unique Time-Series Counts

| File | Source Type | Records | Unique Ordered Series Collections | Shared Collections (>1 Record) | Unique Individual Series / Occurrences | Individual Sub-Questions | Univariate / Multivariate Records |
|---|---|---:|---:|---:|---:|---:|---:|
| `dataset_a.json` | Real-world (NAB, Weather, Oracle, AIOps) | **159** | **136** | 21 | **439** / 991 | **411** | 117 / 42 |
| `dataset_b.json` | Synthetic (ChatTS generator + TSEvol) | **400** | **165** | 67 | **595** / 2,591 | **985** | 125 / 275 |
| **Total** | Mixed | **559** | — | — | — | **1,396** | 242 / 317 |

*(Count-discrepancy note: Paper Table 2 reports `525` questions for Dataset A and `1,616` for Dataset B, versus `411` and `985` individual sub-questions in Zenodo. Counting each `-inductive` sub-question twice—once for alignment and once for inductive reasoning, consistent with the Zenodo `README.md` and `evaluate_qa.py`—yields exact arithmetic matches `411 + 114 = 525` and `985 + 631 = 1,616`. Because the paper's Table 2 counting script was not inspected, this remains an evidence-supported explanation rather than a definitively proven resolution.)*

### Category (`ability_type`) Distribution & Conversion Fidelity

Preliminary regex matching found `0/559` native lettered (`A./B./C.`) MCQs, while verbatim inspection revealed inline unlettered choices in `causal` (`Choose from: ...`).

| `ability_type` | `dataset_a` | `dataset_b` | Observed Format & Options | Official Evaluator ([evaluate_qa.py](https://github.com/NetManAIOps/ChatTS/blob/main/evaluation/evaluate_qa.py)) | Choice-Conversion Assessment |
|---|---:|---:|---|---|---|
| `causal` | **92** | **0** | Inline `"Choose from: ..."` (`92/92`); preliminary comma-split options: `{2: 8, 3: 83, 4: 1}`; `92/92` normalized substring gold match | `evaluate_causal` (exact match on sentence 1) | **Convertible** — spans `38` records / **`37` unique series collections** (`dataset_a` only). |
| `deductive` | **43** | **0** | Binary `Yes/No` + explanation prompt (`43/43`; `21 Yes`, `22 No`; `43/43` gold attributes include explanation text) | `evaluate_deductive` (sentence-1 `yes`/`no` exact match for all 43) | **Partially faithful** — binary `A/B` matches automated scoring but drops the explanation requested in the prompt and has a 50% chance baseline; spans `23` records / **`22` unique series collections**, of which **`21` overlap with `causal`**. |
| `trend` | 41 | 84 | 3-class (`keep steady`, `increase`, `decrease`) **+ `start`, `amplitude`** (`0` pure-categorical) | Categorical + numerical tolerance | **Lossy** — strips numerical evaluation; skewed in `dataset_a` (`29/7/5`). |
| `noise` | 42 | 82 | 2-class (`noisy`, `almost no noise`) **+ `std`** (`0` pure-categorical) | Categorical + numerical `std` | **Lossy & underspecified** — strips `std`; no numeric noise threshold. |
| `season` | 37 | 97 | 2-class (`no periodic` vs `periodic`) **+ `period`, `amplitude`** (`0` pure-categorical) | Categorical + numerical | **Lossy & skewed** — `36/37` (`97.3%`) negative in `dataset_a`; strips numbers. |
| `shape-correlation-inductive` | 15 | 138 | Multivariate `Yes/No` + physical explanation (`5–17` series) | Yes/No + RAGAS LLM-judge | **Lossy + long multivariate context** — drops RAGAS explanation. |
| `local-correlation-inductive` | 27 | 137 | Multivariate `Yes/No` + `(metric, event_type)` pairs + explanation (`3–33` series) | Yes/No + pair match + RAGAS | **Not faithfully convertible** — structured pairs + RAGAS + long context. |
| `local` / `local-inductive` | 42 / 30 | 91 / 81 | Multi-event extraction (`0–4` events × 19 types + `position`, `amplitude`, optional explanation) | Multi-event + numerical (+ RAGAS) | **Not convertible** without fabricating arbitrary distractors. |
| `shape-` / `local-cluster-inductive` | 15 / 27 | 138 / 137 | Multi-label subset / `(metric, type)` extraction + explanation (`3–33` series) | Set F1 + RAGAS | **Not convertible** without fabricating arbitrary subset distractors. |

---

## 3. Why ChatTS Is a **NO-GO** for Extension B (`E7`)

1. **Severe shortfall vs. `350` eval questions + disjoint few-shot pool (`configs/e7_chatts.yaml`):** Combining all `causal` (`92`) and `deductive` (`43`) items yields at most **`135` candidate choice sub-questions** (`61` records) built on **only `38` unique ordered time-series collections** (`37 + 22 - 21` overlapping collections), all from `dataset_a.json` (`0` in `dataset_b.json`).
2. **Severe methodological degradation if forced to `>= 350`:** Adding `trend`, `noise`, and `season` still yields only `255` real-world sub-questions (`dataset_a.json`), forcing >50% reliance on synthetic `dataset_b.json` (`263` sub-questions), discarding numerical targets on 100% of those items, introducing `97.3%` single-class skew on real `season`, and introducing threshold-free `noise` ambiguity.
3. **Multivariate context-window risk (preliminary estimates):** All `42` multivariate records in `dataset_a.json` (`13–33` series × `256` steps; `3,328–8,448` points) and `261/400` records in `dataset_b.json` (up to `17` series × `1,010` steps; `16,405` points) are **estimated** from serialized character/point heuristics to exceed `4,096` tokens zero-shot (up to `~28.7k` in `dataset_a` and `~54.0k` in `dataset_b`), posing a high risk of exceeding `configs/e7_chatts.yaml` limits (`4,096` zero-shot; `16,384` / `32,768` max for `k=3` few-shot). *(Exact Qwen2.5 token counts were not computed.)*

---

## 4. Overlap, Novelty & Related Numerical-Evidence Work

- **Official repositories & papers:** Neither [NetManAIOps/ChatTS](https://github.com/NetManAIOps/ChatTS) nor [AntonGuan/TimeOmni-1](https://github.com/AntonGuan/TimeOmni-1) nor the TimeOmni-1 paper ([arXiv:2509.24803v3](https://arxiv.org/abs/2509.24803)) reports TimeOmni-1 evaluated on ChatTS Dataset A/B. TimeOmni-1 instead evaluates ChatTS on TSR-Suite (Table 1) and evaluates TimeOmni-1 externally only on MTBench, TimeSeriesExam, and CaTS-Bench (Appendix K).
- **Recent work on numerical-evidence interventions:** Chen et al., *"Do Time-Series QA Systems Read the Time Series? Evidence Use and Reasoning Reliability"* ([arXiv:2610.05686](https://arxiv.org/abs/2610.05686), Oct 2026), evaluates `TimeOmni-1`, `ChatTS`, `Time-MQA`, and `TimeOmni-VL` on the unified **Common-TSQA** benchmark under six time-series interventions (*Shuffle, Flat, Noise, Swap, Answer-only, Zero*) plus rationale auditing, finding that aggregate accuracy can hide weak numerical grounding and unsupported rationales. **Novelty caveat:** We have only checked the public metadata/abstract of `arXiv:2610.05686` (not its full dataset composition), so we should inspect it directly before claiming novelty for `E7` (`no_numbers`) or Extension A numerical-intervention analyses.

---

## 5. Initial Approved Backup Screening (`CONTRIBUTING.md`) — Historical Context

*Note: The table below preserves the initial pre-download screening conducted immediately after the ChatTS NO-GO verdict. Subsequent feasibility audits superseded its preliminary `Time-MQA` recommendation.*

| Backup | Primary Source & Access | License | Format & Size | Few-Shot / Context Fit | Overlap & Key Risks |
|---|---|---|---|---|---|
| **`Time-MQA`** ([arXiv:2503.01875](https://arxiv.org/abs/2503.01875)) | [HF `Time-MQA/TSQA`](https://huggingface.co/datasets/Time-MQA/TSQA) (**gated**; requires HF terms acceptance) | **Apache-2.0** (HF metadata) | ~200k QA pairs across 12 real-world domains, incl. **`11,281` native MCQA** + `6,919` True/False in `Open_Ended_QA/` | High — ample native MCQA pool for `350` eval + disjoint `k=3` pool; text-only compatible (`t3-infer`/`get_score.py`/`no_numbers`) | TimeOmni-1 paper (Sec. 3.1 Fig. 1, App. C Fig. 9) critiques Time-MQA ambiguity/saturation using base `Qwen2.5-7B` and separate diagnostic SFT models, without reporting final `TimeOmni-1` (`CoT-SFT+RL`) scores. **Unverified:** official held-out test split inside `Open_Ended_QA/`, raw source overlap with TSR-Suite, and possible overlap with `Common-TSQA` (`arXiv:2610.05686`). |
| **`TSAIA`** ([arXiv:2509.01822](https://arxiv.org/abs/2509.01822)) | [HF `Melady/TSAIA`](https://huggingface.co/datasets/Melady/TSAIA) (open); [USC-Melady/TSAIA](https://github.com/USC-Melady/TSAIA) | **CC BY 4.0** (HF metadata; no root `LICENSE` in GitHub) | `1,054` total (`analysis_questions.csv` + `multiple_choice.csv`); [gen_eval_mc.py](https://github.com/USC-Melady/TSAIA/blob/main/gen_eval_mc.py) defines 3 finance MCQ types (`VaR`, `SharpeRatio`, `MarketAB`; `150` items in code) | Poor without major re-engineering — designed for a **Python CodeAct executor** (`static_query_CodeAct_mc.py`); text `data_info` omits `market_VAL` (`MarketAB`) and `risk_free_rate` (`SharpeRatio`) | Cited only for size in TimeOmni-1 (p. 5). Exact row count of `multiple_choice.csv` on HF is unverified without download, and finance-only CodeAct tasks mismatch single-turn text inference. |
| **`TimeSeriesExamAgent`** ([arXiv:2604.10291](https://arxiv.org/abs/2604.10291)) | [magwiazda/TimeSeriesExamAgent](https://github.com/magwiazda/TimeSeriesExamAgent) | No root `LICENSE` in repo; paper CC BY 4.0 | **Exam-generation pipeline only** (no static pre-built exam dataset found; requires paid LLM APIs + raw `ptbxl`/`mitbih`/`yfinance`) | Blocked as a static benchmark | Linked static dataset ([AutonLab/TimeSeriesExam1](https://huggingface.co/datasets/AutonLab/TimeSeriesExam1)) is the **excluded** `TimeSeriesExam` (already evaluated in TimeOmni-1 Appendix K). |

### Superseded Backup Recommendation & Current Status
This note's initial conditional recommendation of **`Time-MQA` (`Time-MQA/TSQA`, MCQA subset)** has been **superseded** by subsequent feasibility investigations covering `Time-MQA`, `TSAIA`, `TimeSeriesExamAgent`, and four additional external candidates. The full consolidated assessment and decision rationale are documented in **[`e7-benchmark-selection.md`](e7-benchmark-selection.md)**. The E7 replacement is **`ChatTime TSQA` (`ChengsenWang/TSQA`)**, **Approved by the team** (with technical implementation and shared benchmark registration reviewed separately in `PR #75`).

---

## 6. Remaining Uncertainties & Limitations
- **ChatTS option-parse edge cases:** The local inspection script did not separately assert `len(subqs) == len(abilities)` per record or manually inspect the `8` two-option / `1` four-option `causal` parses (e.g., internal commas inside options); however, the **NO-GO** verdict is invariant because the upper bound is `135` sub-questions on `38` unique series collections.
- **Token lengths:** Serialized prompt token counts for ChatTS are preliminary character/point-based estimates, not exact Qwen2.5 tokenizer measurements.
- **ChatTS upstream licenses & Table 2 count:** Oracle/AIOps license placeholders in Zenodo `README.md` and the exact Table 2 script remain unverified.
- **Subsequent backup verification:** The preliminary backup uncertainties noted at the time of this initial ChatTS audit were followed up in subsequent feasibility checks documented in [`e7-benchmark-selection.md`](e7-benchmark-selection.md); `arXiv:2610.05686` (`Common-TSQA`) was checked via abstract/metadata only during this initial audit.
