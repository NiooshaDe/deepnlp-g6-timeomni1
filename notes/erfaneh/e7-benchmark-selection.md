# Extension B (E7) Benchmark Feasibility and Selection Report

**Issue:** `#33` (`P3-05`) · **Owner:** Erfaneh · **Date:** 8 December 2026 · **Prior Record:** `notes/erfaneh/chatts-feasibility.md` *(preserved)*

**Status:** **ChatTime TSQA (`ChengsenWang/TSQA`) — Approved by the team.** · **Conditional Real-World Backup:** `TS-Instruct QA Gold v2` · **High-Risk Conditional (Deferred):** `ARFBench`

> **Evidence attribution:** Throughout this report, claims are separated into *independently verified* (primary sources, local scripts, exact tokenization, blind audits), *teammate-reported* (Nioosha's full-dataset `ChatTime TSQA` audit; Parsa's `PR #52`/`#53`/`#55` checks and draft `PR #57`; Hamidreza's `PR #54`), *hypotheses* (pre-experimental expectations), and *pending decisions*.

## 1. Objective and Selection Criteria

Extension B (`E7`) evaluates unmodified `TimeOmni-1-7B` and base `Qwen2.5-7B-Instruct` on one benchmark unseen in the TimeOmni-1 paper under three paired conditions—`zero_shot`, `few_shot` (`k=3`), and `no_numbers` (`level=none`)—via upstream `eval/inference.py` and `eval/get_score.py` on Colab L4 GPUs. Following `README.md`, `CONTRIBUTING.md`, `configs/e7_chatts.yaml`, and Issues `#33`–`#35`, candidate benchmarks were assessed against four mandatory requirements:

- **Schema & parser compatibility:** Static dataset convertible to TimeOmni's `Question` schema (`scenario_understanding` + `source_category`) with single-letter uppercase gold answers (`<answer>X</answer>`) and plain-decimal inline `[v1, v2, ...]` series outside `Options:` compatible with `problem_parser.py` and `remove_numbers.py` (Option A, `PR #53`; no scientific notation unless parser support is added).
- **Sample size & disjoint splits:** At least `~350` stratified evaluation questions (`seed=42`) plus a strictly non-overlapping, series-disjoint `k=3` few-shot pool, with all exclusions logged by named drop reason.
- **Approved context budget vs. pending proposals:** Approved configuration is `max_model_len = 4,096` (zero-shot) and `16,384` (few-shot; `32,768` is only the model's context maximum, not a configured setting) with lossless serialization. Project-wide `16,384` zero-shot (`PR #52`), a shared Extension B length-exclusion rule reserving `2,048` tokens of generation headroom (dropping items whose full prompt—system prompt, chat template, few-shot demonstrations where applicable, and question—exceeds `max_model_len − 2,048`, counted per task; proposed in `PR #50`/`#55`), per-series fixed-decimal formatting (draft `PR #57`, superseding Parsa's earlier 4-significant-digit TSRBench plan; not yet merged), unified handling of unlicensed Hugging Face datasets (next consultation with Ali Yassine, date to be set), and stripping conflicting answer instructions (`PR #50`) remain **pending team proposals**.
- **Governance & non-duplication:** Exclude `MTBench`, `TimeSeriesExam`, `CaTS-Bench`, and `Merrill et al. 2024` (`CONTRIBUTING.md`); avoid duplicating `E5` (`TSAQA`, proposed GO in `PR #50`), `E6` (`TSRBench`, proposed GO in `PR #52`), and `E8` (`MMTS-Bench`, proposed NO-GO in `PR #54`); verify licensing; and register any replacement benchmark via a whole-team PR (`schema.py`, `registry.py`).

## 2. Individual Benchmark Assessments

### 2.1 ChatTS (`Zenodo 14349206`) — NO-GO

*Independently verified (full audit preserved in `notes/erfaneh/chatts-feasibility.md`):* Contains `559` records / `1,396` sub-questions (`dataset_a.json` real; `dataset_b.json` synthetic; `0` Merrill/MCQ2 items). Code is MIT; Zenodo is CC BY 4.0 with README caveats (informal ShareAlike wording and unfilled Oracle/AIOps license placeholders). Neither the ChatTS repo nor the TimeOmni-1 paper evaluates `TimeOmni-1` on these sets.

Zero native lettered MCQs exist (`0/559`). Only `causal` (`92`) and `deductive` (`43`, binary Yes/No) are choice-structured, yielding at most **`135` sub-questions on `38` unique ordered series collections** (`< 350`). Expanding into `trend`/`noise`/`season` discards numerical targets, introduces `97.3%` real `season` skew and threshold-free `noise` ambiguity, and relies `>50%` on synthetic data. Preliminary heuristics estimate multivariate prompts up to `~28.7k` (`dataset_a`) and `~54.0k` (`dataset_b`) tokens. Rejected due to severe sample-size shortfall and lossy conversion.

### 2.2 Time-MQA (TSQA) (`Time-MQA/TSQA`, `open_ended_QA.csv`) — NO-GO for E7

*Independently verified & teammate-reported:* Gated Hugging Face release under `Apache-2.0`. Of `11,283` MCQA rows, `10,503` parse cleanly (`780` malformed), alongside `~6,800` True/False items. Prompts are compact (`<= 617` tokens, `PR #54`) and mechanically compatible with `remove_numbers.py`, but lack an official test split, show `6,173` 8-point window-overlap clusters, and exhibit strong Position-`B` bias (`36.0%–63.5%` across 2–4 options).

Across `977` arithmetic items screened by automated checks, **`78.4%` (`766/977`) were flagged as potentially incorrect** (`622` no matching option, `144` mismatched gold letter; `mean` `45/615 = 7.3%` matched), consistent with Hamidreza's independent check (`PR #54`: `36/443 = 8.1%` exact mean). A `seed=42` blind-then-reveal audit (`n=100`) found **`33` valid, `46` ambiguous/underspecified, and `21` confirmed incorrect** (`13` math + `8` non-math factual defects). TimeOmni-1 already uses Time-MQA diagnostically (§3.1, App. C), and `E8` (`PR #54`) is actively evaluating it as a backup. Rejected for E7 due to pervasive label invalidity/ambiguity and E8 collision (`Time-MQA/Classification/` remains unverified).

### 2.3 TSAIA (`Melady/TSAIA`) — NO-GO

*Independently verified:* Ungated HF (`CC BY 4.0`; no root GitHub `LICENSE`), comprising `1,054` rows: `904` open-ended CodeAct tasks and only **`150` native finance MCQs** (`50` VaR, `50` SharpeRatio, `50` MarketAB), failing `< 350` with zero room for a disjoint few-shot pool.

In `static_query_CodeAct_mc.py` and `gen_eval_mc.py`, evaluation relies on a Python `CodeActAgent` over pickled `executor_variables`, while text `data_info` omits required ground-truth inputs (`market_VAL`, `risk_free_rate`, `future_data`, and VaR `confidence_level`). Cited only for size in TimeOmni-1. Rejected for insufficient MCQ count and text unsolvability.

### 2.4 TimeSeriesExamAgent (`magwiazda/TimeSeriesExamAgent`) — NO-GO / Blocked

*Independently verified:* Paper is CC BY 4.0; GitHub repository has no root `LICENSE`. The release provides only a dynamic paid-API exam-generation pipeline rather than a static dataset, and its linked static Hugging Face dataset (`AutonLab/TimeSeriesExam1`) is the explicitly excluded `TimeSeriesExam` (TimeOmni-1 Appendix K).

### 2.5 ChatTime TSQA (`ChengsenWang/TSQA`) — Approved by the team (Primary E7 Selection)

*Independently verified & teammate-reported (Nioosha):* Ungated `Apache-2.0` single `266 MB` CSV containing **`48,000` zero-null synthetic `KernelSynth` univariate 3-option MCQs**, perfectly balanced (`1,000`/cell across `4 features × 3 labels × 4 lengths`, `33.33%` theoretical chance). Univariate inline JSON float arrays fit TimeOmni's pipeline directly, and TimeOmni-1 cites ChatTime in related work without evaluating on it. Detailed selection rationale, weaknesses, and conversion terms appear in §§4–6.

### 2.6 ARFBench (`Datadog/ARFBench`) — High-Risk Conditional Candidate (Deferred)

*Independently verified (Stages 1–2b):* Ungated `Apache-2.0` release with `750` real-world SRE native MCQs (`24.44%` chance; 8 categories / 3 tiers; `142` `query_group`s; `63` incidents forming 1 connected component; `748` tidy parquet files at `10s–86400s`; `0` TimeOmni-1 evaluations; Domain Experts `72.7%`, κ = `0.667`).

Exact `Qwen2.5-7B-Instruct` tokenization revealed high dimensionality (`med=15`, `max=814` variates/question), pervasive `NaN`s (`33%–43%` of files), irregular `10s` grids (`33.6%`), and severe downsampling distortion (`>=1800s` collapses median peak deviation to `3%–30%`, with `58%–78%` losing `>50%`). Under **approved `4,096` ZS**, only **`241–281` common items (`<=300s`)** fit across all three conditions (`< 350`; `40%` of the `402–471` token-fitting items rely on `>=1800s`). `PR #52`'s `zs=16,384, fs=16,384` yields `0` common items (3 median demos take `17.6k–19.7k` tokens); only **unapproved `zs=16,384 + fs=32,768`** reaches `436–481` RAW (`551–557` `sig4`) at `<=300s` (`355` at `<=60s` with both `PR #52` + 4-significant-digit rounding), still carrying `43%–46%` `NaN` items, `18%` irregular grids, and non-comparable Table 3/4 baselines. Preserved as a high-risk conditional candidate rather than an absolute NO-GO.

### 2.7 TS-Skill (`Anonymous-Dataset-H/TS-Skill`) — Deferred / Deprioritized

*Independently verified (metadata/summaries):* Open anonymous Hugging Face repo containing `3,000` QAs over `1,547` HDF5 files (`25` synthetic `SKEvol` domains, composable skills `SK1–SK3` across `L1–L3`). Deferred due to compounded unresolved risks: anonymous release with unverified license, unverified single-letter MCQ share vs. free-text/code answers, unverified HDF5 text token lengths, and search summaries suggesting possible prior `TimeOmni`/`Qwen2.5` evaluation.

### 2.8 TS-Instruct QA Gold v2 (`PaulQ1/TS_Instruct_QA_Gold_v2`) — Conditional Real-World Backup

*Independently verified (lightweight HF API + 27-page EACL 2026 PDF):* Ungated HF (`~82.2 MB`): `1,407` JSON conversations paired 1:1 with `1,407` `time_series/*.arrow` files (`~58 KB` avg), compared with `1,056` balanced 4-option MCQs (`25%` chance) in the paper (`GPT-4o-mini`-synthesized, human-verified). Sampled prompts show `0/20` visual wording and compact text (`203–264` Qwen2.5 tokens); the paper has `0` TimeOmni mentions and clean Table 1 baselines (`Llama 3.1-8B 54.22%`, `Chat-TS 67.22%`, `GPT-4o-mini* 74.55%`, `GPT-4o* 78.50%`). Unresolved items—unspecified HF/GitHub license (123-byte stub repo; pending team license rule at the next consultation, date to be set), uninspected `.arrow` schema/`4,096` fit, `1,407` vs. `1,056` split mapping, and Appendix C source overlap (UCR/UEA cited)—make it our primary real-world conditional backup.

## 3. Comparative Analysis Table

| # | Benchmark | License & Access | Eligible Pool & Disjoint FS | Approved `4,096` Fit & Parser | Data & Label Reliability | TimeOmni-1 Eval / Overlap | E7 Verdict |
|---:|---|---|---|---|---|---|---|
| 1 | **ChatTS** | CC BY 4.0 *(caveats)* · Open | `135` choice Q / `38` coll. (`<350`) | Multivariate est. `>4k–54k`; lossy | Mixed real/synth; mostly non-MCQ | No | **NO-GO** |
| 2 | **Time-MQA (TSQA)** | Apache-2.0 · Gated | `10,503` parsed; reliable subset unisolated | Fits (`<=617` tok); inline `[...]` | Real; `78.4%` auto-flagged math, `46%` ambig. | Diag. in §3.1/App. C; E8 overlap | **NO-GO (E7)** |
| 3 | **TSAIA** | CC BY 4.0 (HF) · Open | `150` finance MCQs (`<350`) | CodeAct; text omits variables | Real finance; Python-dependent | Cited for size only | **NO-GO** |
| 4 | **TimeSeriesExamAgent** | Unstated repo · GitHub | `0` static MCQs (API pipeline) | N/A | Dynamic LLM-generated | Links excluded `TimeSeriesExam` | **NO-GO / Blocked** |
| 5 | **ChatTime TSQA** | **Apache-2.0** · Open | **`36,000`** (`64/128/256`); trivial | Inline floats (`774` exp.); `4k`/`16k` fit after 4-dec *(Nioosha, 6k; full prompt pending)* | Synthetic `KernelSynth`; controlled | Cited only; no `TimeOmni-1` eval in `arXiv:2610.04942` *(Parsa)*; train overlap unconfirmed | **Approved by the team** |
| 6 | **ARFBench** | **Apache-2.0** · Open | `241–281` `<=300s` (`436–557` at `16k/32k`) | Fails `4,096`; `NaN`/irreg. grids | Real SRE; expert κ = `0.667` | No (cited once); no known overlap | **High-Risk Cond.** |
| 7 | **TS-Skill** | Unverified · Anon HF | `3,000` QAs *(MCQ share unverified)* | HDF5 lengths unverified | Synthetic `SKEvol` (`SK1–SK3`) | Possible prior eval *(unverified)* | **Deferred** |
| 8 | **TS-Instruct QA Gold v2** | Unspecified · Open | `1,407` HF / `1,056` paper 4-opt | `.arrow` schema & `4k` fit unverified | Real TS + `GPT-4o-mini` QA (human check) | No (`0` mentions); overlap unverified | **Cond. Backup** |

## 4. ChatTime TSQA Selection Rationale

Combining **Nioosha's independent full-dataset assessment** (*teammate-reported*) with our primary-source checks, **`ChatTime TSQA`** is the strongest practical E7 benchmark:

- **Governance, balance, and low conversion risk:** Explicit `Apache-2.0` license, ungated `266 MB` CSV, `48,000` zero-null native 3-option MCQs (`1,000`/cell across `4 features × 3 labels × 4 lengths`; published AAAI 2025 baselines: `GPT-4`, `GPT-3.5`, `GLM-4`, `LLaMA3-70B`), and clean inline float lists that map directly to `problem_parser.py`, `remove_numbers.py`, and `get_score.py` without multivariate loaders or `NaN`/irregular-grid workarounds. On a 6,000-row Qwen2.5 tokenizer check (*teammate-reported — Nioosha*, question + series only, excluding system prompt, chat template, and output budget), max tokens drop from raw to 4-decimal rounding as follows: length `64`: `1,430 → 636`; `128`: `2,728 → 1,148`; `256`: `5,332 → 2,172`; `512`: `10,514 → 4,221`. These partial measurements indicate that raw length-`256` exceeds `4,096`, 4-decimal rounding brings lengths `64`–`256` within `4,096` zero-shot (and ~`8.7k` 3-shot within `16,384`), and excluding length `512` is empirically justified; full-prompt compatibility (including system prompt, chat template, few-shot demonstrations where applicable, and generation headroom—with the `2,048`-token headroom rule currently a pending team proposal) on the final converted sample remains unverified until `P3-06`.
- **Scientific complementarity:** Synthetic series with controlled programmatic labels provide a principled contrast against real-world Extension B benchmarks such as **`E5` `TSAQA`**, whose LLM-annotated labels exhibit ~8.8%–12.6% human disagreement (`PR #50`). All weaknesses are known before experimentation and can be transparently mitigated or documented.
- **Selection status, implementation terms & naming:** `ChatTime TSQA` is **Approved by the team** as the E7 benchmark under these implementation terms: (1) numerical rounding and restricting lengths to `{64, 128, 256}`, (2) reproducible option shuffling, (3) treating `no_numbers` as a control, and (4) coordination with the `E8` replacement for Extension B diversity. Technical review of the converter implementation and shared registration changes (`schema.py`, `config.py`, `registry.py`, `data/README.md`, and E7 config) is tracked separately in `PR #75` (`Issue #34`). To prevent confusion with `Time-MQA/TSQA`, the benchmark must always be cited as **`ChatTime TSQA`**.

## 5. Proposed Experimental Methodology

Nioosha's full-dataset audit identified four concrete conversion issues: ~16-decimal float precision (`~1,300` chars at length `64`; `~10,500` chars at length `512`, remaining `~4,350` chars even after 4-decimal rounding), fixed class-to-letter positions (`constant`/`none` always assigned to `(a)`), absence of native question IDs, and the conflicting instruction `"Only answer (a), (b), or (c)"`. Initial `P3-06` conversion protocol (as proposed at selection time; finalized implementation decisions and counts are recorded in `notes/erfaneh/p3-06-chattime-tsqa-counts.md`):

1. **Numerical rounding with label-preservation validation:** Format and round series to fixed plain decimals (zero scientific notation) *before* parsing, and validate that rounding preserves variance and deterministic feature labels. For E5–E7 consistency, a **pending team proposal** from draft `PR #57` (`format_series` / `check_rendered` in `src/timeomni_t3/parsa/tsrbench.py`) uses per-series fixed decimals (at least `2` decimals, step `<= 1%` of series standard deviation, at most `6`, no exponents, plus a parser self-check), which addresses variance preservation and the `774` exponent rows. Plain-decimal serialization is required both to fit the `4,096`/`16,384` token budgets and because `problem_parser.py` rejects scientific notation (e.g., `1.2e-05`, present in `774` raw rows, *teammate-reported — Hamidreza & Nioosha*), which would prevent `problem_parser.py` and `remove_numbers.py` from recognizing those series (causing univariate items to be dropped as `no_series_found`, or leaving exponent series unmasked in multi-series prompts).
2. **Sequence-length filtering & stratification:** Exclude length `512` (logged as `sequence_length_512_excluded`) and stratify `~350` (or `360` = `10`/cell) evaluation items across the `36` remaining `(feature, label, length)` cells (`{64, 128, 256}`, `36,000` eligible pool, `seed=42`).
3. **Reproducible option shuffling & gold remapping:** Reformat `(a)/(b)/(c)` into an `Options:` block (`A`/`B`/`C`), apply deterministic per-row shuffling seeded by `(42, row_index)` to mitigate fixed answer-position bias, and assert 100% exact gold-text remapping.
4. **Stable IDs & prompt hygiene:** Assign deterministic IDs from original CSV row indices (committed in `data/splits/`), remove `"Only answer (a), (b), or (c)."` while logging modification counts (`PR #50` rule), and retain TimeOmni's `<think>/<answer>` system prompt.
5. **Exact token & disjoint-pool checks:** Measure exact `Qwen2.5-7B-Instruct` full-prompt tokens (system prompt, chat template, few-shot demonstrations for `k=3` `few_shot`, and question) for `zero_shot` and `k=3` `few_shot` before the 20-item test run—applying the team's agreed Extension B length-exclusion rule (currently a **pending team proposal**: drop items whose full prompt exceeds `max_model_len − 2,048`, logged per task/stratum)—hash canonical series to guarantee **series-disjoint** few-shot and evaluation pools, and verify `remove_numbers.py` leaves options and gold answers byte-identical.
6. **`no_numbers` control framing:** Because prompts use four fixed feature templates with no domain narrative, stripping the series removes all instance-specific signal, yielding a **theoretical expected chance accuracy of `33.33%`**. This condition functions as a pipeline and bias control rather than a novel textual-shortcut finding; because `33.33%` is a theoretical expectation rather than a guaranteed empirical result, both models must still be evaluated empirically alongside the most-common-letter baseline and `t3-stats` paired tests.

## 6. Limitations and Pending Decisions

### Methodological Limitations
- **Synthetic univariate scope:** `KernelSynth` GP series assess clean univariate signal discrimination rather than noisy real-world multivariate telemetry and should be interpreted alongside real-world Extension B benchmarks (`TSAQA`, `TSRBench`).
- **Pattern recognition vs. complex reasoning:** On a `1,200`-question sample (*teammate-reported — Nioosha*), a fitted-line slope heuristic recovered `Trend` labels with **`100%` accuracy** and a simple volatility heuristic achieved **`59%`**. *Hypothesis:* `TimeOmni-1-7B` may therefore show limited gain over base `Qwen2.5-7B-Instruct` on `ChatTime TSQA`.
- **Fixed templates & baseline non-comparability:** Four static templates limit linguistic diversity. Moreover, the released `48,000`-row CSV does not mark which `25,000` rows were used for ChatTime fine-tuning versus the `23,000` evaluation rows; combined with length-`512` exclusion, rounding, shuffling, and CoT prompting, published AAAI 2025 scores serve only as non-identical contextual references.
- **Unresolved provenance/novelty caveats:** Because TimeOmni-1's training data is unreleased, Nioosha's negative keyword search cannot definitively exclude training overlap. Regarding prior evaluation, `arXiv:2610.04942` (*TSHarness*) was checked (*teammate-reported — Parsa*, 7 Dec): it evaluates other models (`ChatTime`, `Time-MQA` models, `GPT-5.6-sol`, `Qwen3.8-27B`, and agents) on `412` sampled `ChatTime TSQA` questions without reporting `TimeOmni-1` results (to be cited); however, this check does not by itself establish definitive novelty across all literature or rule out training-data overlap.

### Selection Status and Pending Technical Requirements (Prior to `P3-06`)
- **E7 benchmark selection:** `ChatTime TSQA` is **Approved by the team** as the E7 benchmark (coordinated with `E8` selection).

Documented technical requirements tracked separately from benchmark selection:
1. Team sign-off on per-series fixed-decimal formatting (draft `PR #57`), the proposed `2,048`-token generation headroom / full-prompt exclusion rule (`full prompt > max_model_len − 2,048`), exact sample size (`350` vs. `360`), `no_numbers` control framing, `few_shot_with_reasoning` (`false` vs. `true`), and `PR #52` (`max_model_len = 16,384`).
2. Technical whole-team PR review registering `chattime_tsqa` in `src/timeomni_t3/common/schema.py` and `registry.py` (`CONTRIBUTING.md`), plus updating `data/README.md` and E7 configuration (`PR #75`).

## 7. References

1. Guan et al. (2026). *TimeOmni-1: Incentivizing Complex Reasoning with Time Series in Large Language Models*. ICLR 2026 ([arXiv:2509.24803](https://arxiv.org/abs/2509.24803)).
2. Wang et al. (2025). *ChatTime: A Unified Multimodal Time Series Foundation Model Bridging Numerical and Textual Data*. AAAI 2025 ([arXiv:2412.11376](https://arxiv.org/abs/2412.11376); HF [`ChengsenWang/TSQA`](https://huggingface.co/datasets/ChengsenWang/TSQA)).
3. Xie et al. (2025). *ChatTS: Aligning Time Series with LLMs via Synthetic Data*. PVLDB 18 ([arXiv:2412.03104](https://arxiv.org/abs/2412.03104); [Zenodo 14349206](https://doi.org/10.5281/zenodo.14349206); `notes/erfaneh/chatts-feasibility.md`).
4. Kong et al. (2025). *Time-MQA: Time Series Multi-Task Question Answering with Context Enhancement*. ACL 2025 ([arXiv:2503.01875](https://arxiv.org/abs/2503.01875); HF [`Time-MQA/TSQA`](https://huggingface.co/datasets/Time-MQA/TSQA)).
5. Ye et al. (2025). *TSAIA: Time Series AI Assistant* ([arXiv:2509.01822](https://arxiv.org/abs/2509.01822); HF [`Melady/TSAIA`](https://huggingface.co/datasets/Melady/TSAIA); GitHub [`USC-Melady/TSAIA`](https://github.com/USC-Melady/TSAIA)).
6. Gwiazda et al. (2026). *TimeSeriesExamAgent* ([arXiv:2604.10291](https://arxiv.org/abs/2604.10291); GitHub [`magwiazda/TimeSeriesExamAgent`](https://github.com/magwiazda/TimeSeriesExamAgent)).
7. Datadog & CMU (2026). *ARFBench* ([arXiv:2604.21199](https://arxiv.org/abs/2604.21199); HF [`Datadog/ARFBench`](https://huggingface.co/datasets/Datadog/ARFBench)).
8. Anonymous (2026). *TS-Skill* ([arXiv:2605.24703](https://arxiv.org/abs/2605.24703); HF [`Anonymous-Dataset-H/TS-Skill`](https://huggingface.co/datasets/Anonymous-Dataset-H/TS-Skill)).
9. Quinlan, Li & Zhu (2026). *Chat-TS: Enhancing Multi-Modal Reasoning Over Time-Series and Natural Language Data*. EACL 2026 ([`2026.eacl-long.263`](https://aclanthology.org/2026.eacl-long.263/); [arXiv:2503.10883](https://arxiv.org/abs/2503.10883); HF [`PaulQ1/TS_Instruct_QA_Gold_v2`](https://huggingface.co/datasets/PaulQ1/TS_Instruct_QA_Gold_v2)).
10. Project conventions and reviews: `CONTRIBUTING.md`, `configs/e7_chatts.yaml`, `PR #50` (`TSAQA`), `PR #52`/`#53` (`TSRBench` & shared tools), `PR #54` (`MMTS-Bench` / `Time-MQA`).
