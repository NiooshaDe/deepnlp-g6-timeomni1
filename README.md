# T3 – Reproducing and extending TimeOmni-1: time-series reasoning with LLMs

Deep Natural Language Processing (01VIXSM), Politecnico di Torino, 2026/27, project **T3: Time Series and Language Models**.
Paper: *TimeOmni-1: Incentivizing Complex Reasoning with Time Series in Large Language Models* (ICLR 2026, [arXiv 2509.24803](https://arxiv.org/html/2509.24803v3)) · code [AntonGuan/TimeOmni-1](https://github.com/AntonGuan/TimeOmni-1) · models and test set [huggingface.co/anton-hugging](https://huggingface.co/anton-hugging).

**Task.** TimeOmni-1 answers questions about time series written into the prompt as text (`[0.9, 0.86, 0.68, …]` + a description): which scenario produced a series, which series causes which, how an event changes a forecast, which action to take. We **reproduce** the released model's results on the released test set (4,054 questions, 4 tasks, ID + OOD), then **extend** the study with two extensions the paper does not contain. **We do not train**: the authors released no training code and no training data, so every experiment re-runs the released checkpoints on (modified copies of) test questions.

**Approach.** Every experiment runs TimeOmni-1-7B and its untrained base, Qwen2.5-7B-Instruct, with the authors' unmodified inference and scoring scripts. *Extension A (ablation):* each team member removes or changes one ingredient of the input (the reasoning, the numbers, the text context, the time order) at two levels, on a shared stratified sample of 600 questions, and compares with the reproduction outputs on the same questions. *Extension B (new benchmarks):* each member converts one benchmark the paper never used (TSAQA, TSRBench, ChatTS, MMTS-Bench) into TimeOmni's format and runs zero-shot, few-shot (3 examples) and "remove the numbers". Differences are tested with paired bootstrap CIs and McNemar's test.

| Step | What | Where |
|---|---|---|
| 1 | Upstream code, environment, test set | `third_party/TimeOmni-1/`, `data/download_timeomni.sh` |
| 2 | Reproduction, both models, full test set (E0) | `t3-infer` / `t3-score`, `configs/e0_reproduction.yaml` |
| 3 | Shared stratified sample (600 questions) | `src/timeomni_t3/shared/sampler.py`, `data/splits/` |
| 4 | Extension A: prefill + 3 transforms (E1–E4) | `src/timeomni_t3/{nioosha,shared,erfaneh,hamidreza}/`, `configs/e1–e4_*.yaml` |
| 5 | Extension B: 4 converted benchmarks (E5–E8) | `src/timeomni_t3/<name>/<benchmark>.py`, `configs/e5–e8_*.yaml` |
| 6 | Scores, results table, paired statistics | `results/results.csv`, `src/timeomni_t3/shared/stats.py` |
| 7 | Analysis notes, figures, report, demo | `notes/<name>/`, `report/figures/`, `notebooks/` |

> **Status:** this repository is a **template**. Shared plumbing (data contract, file I/O, config, seeding, CLI, the upstream inference/scoring wrappers and the results table) is implemented and tested; the project work itself is stubbed with `NotImplementedError` and docstrings describing what to build, each naming its owner.

## Setup

Requires Python ≥ 3.10 (upstream uses 3.10; Colab's own Python works too). Inference needs an NVIDIA GPU (Colab L4 or better).

```bash
git clone --recurse-submodules https://github.com/NiooshaDe/deepnlp-g6-timeomni1.git
cd deepnlp-g6-timeomni1                            # (already cloned? git submodule update --init)
# with uv (recommended)
uv venv -p 3.10
uv pip install -e ".[dev]"            # light: contract, config, CLI, tests (CPU only)
uv pip install -e ".[dev,analysis]"   # + scipy / pandas / matplotlib (stats, analysis, figures)
uv pip install -e ".[dev,bench]"      # + datasets (Extension B downloads)
uv pip install -e ".[infer]"          # + vLLM / transformers / torch (GPU machine only)

# or with pip
python3.10 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pre-commit install                    # ruff, shellcheck, the data / secrets / local-files guards, no commits on main
cp .env.example .env                  # optional HF_TOKEN (never commit .env)
```

On **Colab**: `!git clone --recurse-submodules https://github.com/NiooshaDe/deepnlp-g6-timeomni1.git && cd deepnlp-g6-timeomni1 && pip install -e ".[infer]"`, mount Drive, and point `output.dir` and `model.cache_dir` at Drive (see *Compute*).

## Folder map

```
third_party/TimeOmni-1/   upstream code, git submodule pinned at b0f8aca (never edited)
configs/                  one YAML per experiment: e0 reproduction, e1–e4 Extension A, e5–e8 Extension B
data/                     download script + committed id lists (data/splits/) ONLY
results/results.csv       the shared results table (committed, one row per run × task × split)
src/timeomni_t3/
  common/                 contract, I/O, config, paths, seeding, results table, upstream wrappers
                                                                      (owner: Nioosha, whole-team review)
  shared/                 sampler (Erfaneh) · problem parser, remove_numbers, stats (Parsa)
  nioosha/                no reasoning (prefill) · TSAQA                          (owner: Nioosha)
  parsa/                  test-set analysis · TSRBench                            (owner: Parsa)
  erfaneh/                remove the context · ChatTS evaluation sets             (owner: Erfaneh)
  hamidreza/              shuffle the time order · MMTS-Bench                     (owner: Hamidreza)
  registry.py             condition → transform, benchmark → converter
  cli.py                  t3-sample, t3-transform, t3-convert, t3-infer, t3-score, t3-stats
notes/<name>/             each person's go/no-go notes, hypotheses and analysis (Markdown)
notebooks/                reproducibility demo (Hamidreza)
outputs/                  model answers and scores (gitignored; use Drive on Colab)
report/figures/           figures for the Overleaf report
tests/
```

## The data contract

All code reads and writes the formats in `src/timeomni_t3/common/schema.py`. They mirror the upstream files exactly, so the official scripts run on our copies unchanged, each person can work alone, and the scorer never needs to know who produced a file.

```jsonc
// Question – JSON array file, e.g. data/raw/timeomni/timeomni1_id_test.json or any transformed copy
{"question_id": "1_causality_discovery_test",
 "problem": "You are given two time series … The time series of 5QZZ is: [0.9, 0.86, 0.68, …] … A) … D) …",
 "response": "B",                          // event_aware_forecasting: "[30, 20, 20, …]"
 "task_type": "causality_discovery",       // one of the 4 TimeOmni task names
 "domain": "Hydrology",
 "system": "Output Format:\n<think>…</think>\n<answer>…</answer>",
 "source_category": "trend"}               // Extension B only: the benchmark's own category

// Prediction – JSONL written by upstream eval/inference.py: <run dir>/outputs0.json
{"question_id": "1_causality_discovery_test", "problem": "…", "pred_rat": "<think>…</think><answer>B</answer>",
 "response": "B", "task_type": "causality_discovery", "domain": "Hydrology", "system": "…"}

// <run dir>/run.json – every setting of the run (model, condition, level, seed, question-file hash,
// vLLM arguments, decoding); a run directory is never resumed with different settings
// <run dir>/scores.json – upstream get_score.py: [{task: {valid_score, success_rate, …}}, item + reward + is_valid, …]
```

```python
from timeomni_t3.common import read_questions, read_scores, write_questions

qs = read_questions("data/raw/timeomni/timeomni1_id_test.json")  # validated, path:row errors
```

The join key is `(split, question_id)`: ids repeat between the ID and OOD files, so the split is in every file name. Changes to the contract need a PR reviewed by the whole team.

### Results table

`results/results.csv` has one row per model × condition × level × seed × task × split × metric, added by `t3-score` (never by hand; a duplicate key is refused):

`person, model, benchmark, extension, condition, level, seed, task, split, n, metric, score, success_rate, runtime_min`

These are the team's agreed columns plus `benchmark` (which question set) and `metric` (`acc_valid`, `mae_valid`, … – accuracy in %, MAE raw; `valid` = on extractable answers only, as in the paper). `success_rate` is in %. Conditions and levels: reproduction `original/na`; A `no_reasoning/none`, `no_numbers/half|none`, `no_context/half|all`, `shuffle_order/p50|p100`; B `zero_shot/na`, `few_shot/na`, `no_numbers/none`.

## Running

All commands take `--config`, accept `--set key.sub=value` overrides (repeatable) and `--dry-run` (print the resolved config). `t3-infer` / `t3-score` also take `--show-commands` (print the upstream commands without running them). Exit code 2 means "stage not implemented yet".

```bash
bash data/download_timeomni.sh                                         # official test set → data/raw/timeomni/
t3-infer  --config configs/e0_reproduction.yaml --set inference.limit=20   # 20-question timing test first
t3-infer  --config configs/e0_reproduction.yaml                        # reproduction: 2 models × ID + OOD
t3-score  --config configs/e0_reproduction.yaml                        # get_score.py → scores.json + 16 CSV rows

t3-sample --config configs/e1_no_reasoning.yaml                        # build shared 600-question sample once (writes data/splits/)
t3-sample --config configs/e1_no_reasoning.yaml --rebuild              # rebuild local JSONs from data/splits/timeomni_stratified75_seed42.txt
t3-sample --config configs/e1_no_reasoning.yaml --rebuild --set 'data.splits=[id]'  # rebuild one split only
t3-infer  --config configs/e1_no_reasoning.yaml                        # no reasoning: prefilled copy of inference.py
t3-transform --config configs/e2_no_numbers.yaml --set condition.level=none   # numbers removed
t3-transform --config configs/e3_no_context.yaml                       # half of the context removed
t3-transform --config configs/e4_shuffle_order.yaml --set condition.seed=43   # 50 % shuffled, 2nd seed
t3-infer  --config configs/e2_no_numbers.yaml --set condition.level=none && t3-score --config …

t3-convert --config configs/e5_tsaqa.yaml                              # TSAQA → questions + few-shot file
t3-infer   --config configs/e5_tsaqa.yaml --set condition.name=few_shot             # few-shot (3 examples)
t3-stats   --config configs/e2_no_numbers.yaml --baseline outputs/E0_reproduction/<run>/scores.json \
           --condition outputs/E2_no_numbers/<run>/scores.json         # paired bootstrap + McNemar
```

### How to run each person's part

<!-- Each person adds their own entry here (ALL-02). -->
- **Nioosha** – remove the reasoning (`P1-04`, `configs/e1_no_reasoning.yaml`, see `notes/nioosha/p1-04-prefill.md`): for this config `t3-infer` runs `src/timeomni_t3/nioosha/prefill_inference.py` instead of upstream `eval/inference.py`. The model's answer is started for it with an empty think block and `<answer` (the model writes the `>` itself), so it answers directly; the system prompt stays the same and base Qwen gets the same prefill. Build the shared sample first (`t3-sample`, above). Test run: `t3-infer --config configs/e1_no_reasoning.yaml --set inference.limit=20`, then `t3-score` with the same arguments (a test run adds no CSV rows). Full run: the same two commands without `--set inference.limit=20`. Output length (tokens, counted afterwards from the saved answers) and runtime of a run: `python -m timeomni_t3.nioosha.output_length --run-dir outputs/E1_no_reasoning/<run>`. TSAQA: TODO(Nioosha)
- **Parsa** – test-set analysis, remove the numbers, statistics, TSRBench: TODO(Parsa)
- **Erfaneh** – stratified sample (`P3-01`, `data/splits/timeomni_stratified75_seed42.txt`, see `notes/erfaneh/stratified-sample.md`); remove the context, ChatTS: TODO(Erfaneh)
- **Hamidreza** – Colab reproducibility demo (`P4-08`, [`notebooks/reproducibility_demo.ipynb`](notebooks/reproducibility_demo.ipynb), Colab L4); shuffle the time order, MMTS-Bench: TODO(Hamidreza)

## Compute

Plan: one Colab Pro account (100 compute units / month), inference on an **L4** (22.5 GB, ~1.7 units/h). A T4 is too small for the 7B model in bf16; an A100 is faster but ~3× the price.

| Work | Model answers | L4 estimate |
|---|---|---|
| Reproduction: 2 models × full test set | ~8,100 | ~4–6 h |
| Extension A: ~9 conditions × 2 models × 600-question sample | ~10,000 | ~5–7 h (no-reasoning runs are much faster) |
| Extension B: 4 benchmarks × 3 conditions × 2 models × ~350 questions | ~8,400 | ~5–8 h (few-shot prompts are longer) |
| Debugging and re-runs (+50 %) | | ~7–10 h |
| **Total** | | **~21–31 h ≈ 36–53 units** |

Rough estimates; re-check after the 20-question timing run (`--set inference.limit=20`; `run.json` records the minutes). Rules of thumb:

1. Disconnect as soon as a run finishes.
2. Write outputs straight to Drive: upstream appends answers line by line and resumes after a disconnect, so `--set output.dir=/content/drive/MyDrive/timeomni_t3/outputs` loses no work. `t3-infer` refuses to resume a run directory with different settings.
3. Extension runs use the shared 600-question sample, not upstream's `SAMPLE_N` (a plain random sample gives small tasks too few questions). Full test set only for the reproduction.
4. Every config sets `inference.max_model_len: 16384` (prompt and answer share it). Few-shot runs may need more (3 examples add several thousand tokens; the model supports 32,768): check the prompt lengths first.
5. Backups: Kaggle free GPUs (4B model or small tests).

**Switching hardware** – only these keys matter: `inference.batch_size`, `inference.gpu_memory_utilization`, `inference.max_model_len`, `inference.gpu_ids` (one process per GPU), `inference.dtype`, `model.cache_dir`, `output.dir`.

## Reproduction targets

Official numbers (accuracy or MAE / success rate %, valid answers only):

| Model | T1 ID | T1 OOD | T2 ID | T2 OOD | T3 ID (MAE) | T3 OOD (MAE) | T4 ID | T4 OOD |
|---|---|---|---|---|---|---|---|---|
| TimeOmni-1-7B | 90.7 / 97.5 | 87.7 / 98.3 | 69.3 / 99.8 | 64.0 / 99.8 | 14.30 / 93.8 | 145.53 / 82.3 | 47.9 / 100 | 58.9 / 100 |
| Qwen2.5-7B-Instruct | 48.5 / 100 | 42.8 / 100 | 21.6 / 99.8 | 26.3 / 100 | 23.28 / 53.1 | 146.12 / 55.5 | 25.5 / 100 | 24.9 / 100 |

T1 Scenario Understanding · T2 Causality Discovery · T3 Event-aware Forecasting · T4 Decision Making. Expected sources of gaps: sampling at temperature 0.1 (upstream passes no seed to vLLM), vLLM / GPU versions, and the context limit. Upstream's default `max_model_len` is 4,096 tokens for prompt and answer together, but 109 Task 1 prompts are longer (24 ID, 85 OOD; max 6,837), so every run here uses 16,384: our one deviation from upstream's default settings (counts in `notes/parsa/p2-01-testset-analysis.md`).

## Upstream code

`third_party/TimeOmni-1` is a git submodule of [AntonGuan/TimeOmni-1](https://github.com/AntonGuan/TimeOmni-1) (Apache-2.0, LICENSE inside), pinned at commit `b0f8acae935cc0e2e1c3ee07be5b0e08e582f1dd`. It contains inference and evaluation code only (no training code).

- It runs **unmodified**. `t3-infer` / `t3-score` only translate the config into the arguments that upstream `eval/run-timeomini_test.sh` passes to `eval/inference.py` and `eval/get_score.py` (`src/timeomni_t3/common/upstream.py`).
- Decoding is fixed inside upstream: temperature 0.1, top_p 0.001, repetition_penalty 1.05, `max_tokens = max_model_len`.
- **Changed copies** (separate files, each starting with a comment saying what changed and why): `src/timeomni_t3/nioosha/prefill_inference.py` (copy of `eval/inference.py`: prefilled assistant turn for "no reasoning"; `tests/test_prefill.py` checks that nothing else differs).

## Data policy

- **Never commit data**: test-set copies, converted benchmarks, samples as JSON, model answers, scores, model files, paper PDFs or `.env`. `data/raw/`, `data/questions/`, `outputs/`, `.hf/` and data / weight file types are blocked by `.gitignore`, the pre-commit hooks and `tests/test_repo_hygiene.py` (the same list in all three, case-insensitive). The allowed exceptions are `results/results.csv`, id lists in `data/splits/`, and PDFs under `report/`.
- **Local files are never committed** either: `CLAUDE.md`, `CLAUDE.local.md`, `.claude/` and the team's local planning folder (`plan`).
- Each member downloads the data following `data/README.md`; each benchmark's license is checked in its feasibility issue.
- Secrets (an optional `HF_TOKEN`) live only in `.env`.
- Model checkpoints come from the Hugging Face Hub into `model.cache_dir`; nothing is trained or uploaded.
- Reproducibility: seed 42; fixed samples committed as id lists in `data/splits/`; every run's settings in its `run.json`; configs and id lists are never edited after their results are reported (add a new id instead).

## Team

| Member | Reproduction task | Extension A | Extension B | Folders |
|---|---|---|---|---|
| Nioosha | Task 2 Causality Discovery, batch run of all tasks | no reasoning (prefill) | TSAQA | `src/timeomni_t3/nioosha/`, `common/`, `notes/nioosha/` |
| Parsa | Task 1 Scenario Understanding, test-set analysis | remove the numbers (method reused in B) | TSRBench | `src/timeomni_t3/parsa/`, `shared/{problem_parser,remove_numbers,stats}.py`, `notes/parsa/` |
| Erfaneh | Task 3 Event-aware Forecasting | remove the text context | ChatTS evaluation sets | `src/timeomni_t3/erfaneh/`, `shared/sampler.py`, `notes/erfaneh/` |
| Hamidreza | Task 4 Decision Making | shuffle the time order | MMTS-Bench | `src/timeomni_t3/hamidreza/`, `notebooks/`, `notes/hamidreza/` |

Course contact: Ali Yassine (teaching staff). Consulting sessions: 4, 9, 16, 23 Dec 2026 and 7 Jan 2027.

Milestones: M1 Setup 2–8 Dec · M2 Scripts and reproduction 9–21 Dec · M3 Real runs 22 Dec – 10 Jan · M4 Analysis 11–17 Jan · M5 Report 18 Jan – 5 Feb · M6 Submission 6–12 Feb (**submit before 13 Feb 2027**).

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow. Licensed under Apache-2.0.
