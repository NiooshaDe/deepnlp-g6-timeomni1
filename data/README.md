# data/

Only scripts, documentation and **id lists** (`data/splits/`) are committed. Everything else is gitignored:

```
data/raw/timeomni/            official test set, upstream file names                 – gitignored
data/raw/<benchmark>/         Extension B downloads (tsaqa, tsrbench, chattime_tsqa, mmts_bench) – gitignored
data/questions/               samples, transformed copies, converted benchmarks (JSON)  – gitignored
data/splits/                  id lists, one <split>:<question_id> per line             – COMMITTED
```

A sample is committed as an **id list**. Question files are rebuilt from it, so everyone runs every condition on the same questions without committing data. See `src/timeomni_t3/common/paths.py` for every file name.

## Datasets

| Dataset | Content | Size | Fields | Where to get it (owner) |
|---|---|---|---|---|
| TimeOmni-1 testbed | 4 tasks, ID + OOD test sets | 4,054 questions (1,606 ID / 2,448 OOD), 8.6 MB | `question_id, problem, response, task_type, domain, system` | HF `anton-hugging/timeomni-1-testbed` (MIT), revision `a9ee07f541e863c1787dad65eedf420b05eaa879`; SHA-256 `d57492e653b3f5b37899c5bf4338d1bb545e7801ef79db9bd58921dd802378bd` (ID), `425c6b5ec0b512bc78a22124a0d00f2e114109d37523e5f376b9c84343850fc2` (OOD): `bash data/download_timeomni.sh` (checks both; a file that differs is renamed to `*.mismatch`, so a re-run downloads it again) (Nioosha) |
| TSAQA | time-series QA: 6 tasks, `question_type` `multiple_choices` / `true_or_false` / `ordering`, 13 domains | 42,000 test questions (210,000 with train and val), `test.parquet` 80 MB; 35,965 usable | `task, question_type, input_ts, meta_info, question, answer, domain, dataset, raw_ts` (no id: ids are row numbers) | HF `TSAQA/TSAQA-Benchmark` (MIT), revision `883dcb0f96e0d1c8fd3806f35548ff1f2058a9cd`, `test.parquet` SHA-256 `08946f6c3e5ee636eda60f5bc920fbda45c7d50ac083286431aba896f4531594`: `bash data/download_tsaqa.sh` → `data/raw/tsaqa/`; see `notes/nioosha/tsaqa-feasibility.md` (Nioosha, P1-06) |
| TSRBench | time-series reasoning, 15 tasks in 4 groups; multiple choice, 2–6 options (arXiv 2601.18744) | 4,125 questions, 12 JSONL files, 127 MB | most files: `question, timeseries, name_of_series, choices, answer, domain`; perception and abductive differ (see `notes/parsa/p2-07-tsrbench-counts.md`) | HF `umd-zhou-lab/TSRBench` @ `de20bef`, **license not stated → evaluation only, never commit**: `uvx --from huggingface_hub hf download umd-zhou-lab/TSRBench --repo-type dataset --revision de20bef327be628cb79fc8f93965ba904470f3fc --local-dir data/raw/tsrbench` (Parsa) |
| ChatTS evaluation sets | time-series QA (VLDB 2025) | 559 records (1,396 sub-questions), 2 JSON files, 45.9 MB | `ability_types, answer, attributes, cols, question, timeseries` | arXiv 2412.03104; Zenodo `14349206` (CC BY 4.0) → `data/raw/chatts/`. **No-go** (replaced by ChatTime TSQA): see `notes/erfaneh/chatts-feasibility.md` and `notes/erfaneh/e7-benchmark-selection.md` (Erfaneh, P3-05) |
| ChatTime TSQA | synthetic `KernelSynth` univariate 3-option MCQs across 4 features (`Trend`, `Volatility`, `Seasonality`, `Outliers`) × 3 labels × 4 lengths (AAAI 2025, arXiv 2412.11376) | 48,000 questions (`TSQA.csv`, 266 MB); 36,000 eligible (`len != 512`) | `Task, Size, Question, Answer, Label, Series` (no id: ids use CSV row indices) | HF `ChengsenWang/TSQA` (Apache-2.0), revision `5f9565d441f7e5fa6c3635f0686386065c662f6d`, `TSQA.csv` SHA-256 `49759d7713a3a98478ff4e30f71324c449b9b88255578c1facd651fe97a7fdce`: `uvx --from huggingface_hub hf download ChengsenWang/TSQA TSQA.csv README.md --repo-type dataset --revision 5f9565d441f7e5fa6c3635f0686386065c662f6d --local-dir data/raw/chattime_tsqa`; see `notes/erfaneh/p3-06-chattime-tsqa-counts.md` (Erfaneh, P3-06) |
| MMTS-Bench | multi-modal time-series QA (KDD 2026) | 2,424 questions (2,032 lettered, 392 numerical), 5 CSV files | `num, qa_type, task_type, question, option, answer, domain, freq, value` and metadata | arXiv 2602.08588; official repo HTTP 401, no data license. Unofficial copy: HF Space `MMTS-Bench/MMTS-Bench-Explorer` at `ab6d1eb`. **No-go**: see `notes/hamidreza/mmts-bench-feasibility.md` (Hamidreza, P4-04) |

Questions per task in the official test set:

| Task | `task_type` | ID | OOD | Gold `response` |
|---|---|---|---|---|
| 1 Scenario Understanding | `scenario_understanding` | 200 | 899 | letter, e.g. `"B"` |
| 2 Causality Discovery | `causality_discovery` | 800 | 800 | letter |
| 3 Event-aware Forecasting | `event_aware_forecasting` | 418 | 476 | list as text, e.g. `"[30, 20, 20]"` |
| 4 Decision Making | `decision_making` | 188 | 273 | letter |

ID = in-distribution (same kind of data as training) · OOD = out-of-distribution (new regions, buildings, domains). Question ids (`1_causality_discovery_test`) repeat between the ID and OOD files, so the split is always part of a file name and of the join key.

## Samples and leakage rules

- **Extension A:** one shared stratified sample, 75 questions per task × split = 600, seed 42 (`t3-sample`, Erfaneh). The ids are committed as `data/splits/timeomni_stratified75_seed42.txt`; teammates rebuild the question files with `t3-sample --config configs/e1_no_reasoning.yaml --rebuild`.
- **The "original" condition** is the reproduction output (E0) for the same ids. It is never re-run.
- **Extension B:** ~350 questions per benchmark, fixed seed, stratified by the benchmark's own categories. Ids are committed as `data/splits/<benchmark>_test_seed42.txt`.
- **Few-shot examples** come from a pool that is split off *before* sampling and never overlaps the evaluated questions. If a benchmark asks several questions about the same series, keep each series on one side of that split.
- Every question a transform or conversion cannot handle is dropped **with a named reason and a count** (logged and written in the owner's notes).

## Licensing

The TimeOmni-1 testbed is MIT. Each new benchmark has its own terms: check them in the feasibility issue. Downloaded or converted copies are **never committed** (enforced by `.gitignore`, the pre-commit hooks and `tests/test_repo_hygiene.py`).

## Pipeline

```bash
git submodule update --init third_party/TimeOmni-1   # upstream code, pinned
uv pip install -e ".[infer]"                         # huggingface_hub (+ vLLM on a GPU machine)
bash data/download_timeomni.sh                       # → data/raw/timeomni/, SHA-256 checked
bash data/download_tsaqa.sh                          # TSAQA test.parquet, pinned + checksum → data/raw/tsaqa/
t3-sample  --config configs/e1_no_reasoning.yaml --rebuild   # shared sample from committed ids
t3-convert --config configs/e5_tsaqa.yaml                    # Extension B benchmark → questions
```
