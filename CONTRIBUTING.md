# Contributing

## Branches
- `main` is protected by a GitHub ruleset with no bypass: always runnable, CI green, **no direct pushes**, no force pushes, no deletion.
- The scaffold itself is on `setup/scaffold`.
- Everything else goes on `<name>/<topic>` branches: short, kebab-case, one topic per branch. For example `nioosha/prefill-inference`, `parsa/remove-numbers`, `erfaneh/stratified-sample`, `hamidreza/mmts-bench-conversion`.
- To get updates from `main`, **merge `main` into your branch** (`git merge origin/main`). Don't rebase a branch others have pulled.

## Pull requests
- Open a PR into `main`, link the issue (`Closes #12`) and fill in the template: what changed, the area boxes, how it was tested, the data-safety checklist and the **Main contributor** line (it feeds the contribution page).
- A PR merges only after **at least 2 other members approve**. New commits dismiss earlier approvals, the most recent push must be approved, and all conversations must be resolved. CODEOWNERS requests the owner of the files you touch; review teammates' PRs promptly.
- Changes to `src/timeomni_t3/common/` (contract, config, results table), `registry.py`, `cli.py`, `pyproject.toml` or the guard files affect everyone: tag the whole team.
- CI must pass, and it is strict on purpose (we are all new to this: let the machine catch mistakes before a reviewer has to). It runs:
  - **pre-commit** on every file: whitespace, YAML/TOML, large files, private keys, Python syntax, leftover `breakpoint()`, file-name case clashes, test file names, shellcheck, ruff, and the data / secrets / local-files guards;
  - **ruff** lint and format check (errors show up inline on the PR diff) and **mypy** strict type checking of `src/`;
  - **pytest** on Python 3.10 and 3.12, Linux and macOS: every warning is an error, and test coverage of `src/` must stay ≥ 85 %, so new code comes with tests;
  - a `--dry-run` of every command on every config.
- Run the same checks before pushing (each CI step's name also says how to fix it):
  ```bash
  uv run pre-commit run --all-files   # also fixes whitespace / formatting for you: re-add and commit
  uv run ruff check . --fix
  uv run mypy
  uv run pytest --cov
  ```
- Merge with a **merge commit** (`Merge pull request #N from <owner>/<branch>`). Fixes after review go in new commits on the branch, never as force-pushes.

## Commit messages – [Conventional Commits](https://www.conventionalcommits.org/)
```
<type>(<scope>): <summary>
```
- The summary is imperative, lower case, without a full stop, at most ~72 characters. An optional body explains *why*; reference issues and PRs with `#N`.
- **Types:** `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `ci`, `build` (dependencies), `exp` (experiment configs and results rows).
- **Scopes:** `common`, `shared`, `nioosha`, `parsa`, `erfaneh`, `hamidreza`, `configs`, `results`, `data`, `upstream`, `notebooks`, `report`, `deps` (with `build`).
- One logical change per commit. A fix made after review says so.

```
feat(shared): add remove-the-numbers transform with half and none levels
feat(nioosha): add prefilled copy of upstream eval/inference.py
fix(erfaneh): keep option lines when removing context sentences
exp(results): add E2 no_numbers rows for both models
exp(configs): add e9_no_numbers_tsaqa config
build(deps): pin vllm>=0.19.0 in the infer extra
fix(parsa): address #22 review on bootstrap seed and missing ids
chore: project scaffold (contract, config, CLI, CI, docs)
```

## Experiments
- One config per experiment: `configs/e<N>_<short_name>.yaml`, plus an *Experiment* issue (hypothesis, config, setup, results, conclusion). Levels and seeds of the same condition are `--set` overrides; their run directories and CSV rows are kept apart automatically.
- Never edit a config, a committed id list or a transform's rules after its results are reported: copy it to a new id.
- Always a 20-question test run first (`--set inference.limit=20`); test runs never add CSV rows.

## Shared conventions (apply to every issue)
- **Models:** always run both TimeOmni-1-7B and the base Qwen2.5-7B-Instruct (`model.names`).
- **Code:** in your own folder (`src/timeomni_t3/<name>/`, notes in `notes/<name>/`). Use the official scripts (`eval/inference.py`, `get_score.py`) through `t3-infer` / `t3-score`, on modified copies of the data. Upstream code is never edited; a changed copy is a separate file with a header comment.
- **Data format:** the same JSON fields as the official test set (`question_id`, `problem`, `system`, `response`, `task_type`, `domain`). Keep the question id. `t3-transform` checks that a transform only changes `problem` and that every dropped question has a named reason.
- **Outputs:** keep every output file (full reasoning + answer) on the shared Google Drive (`--set output.dir=/content/drive/MyDrive/…`). Upstream skips finished questions on restart, so write outputs straight to Drive.
- **Results CSV:** `t3-score` adds one row per model × task × split: `person, model, benchmark, extension, condition, level, seed, task, split, n, metric, score, score_all, success_rate, not_single_letter, runtime_min` (`score` on valid answers only, `score_all` on all answers, `not_single_letter` = valid answers that are not one letter).
- **Metrics:** accuracy (Tasks 1, 2, 4) or MAE (Task 3), always reported with the success rate (share of valid answers). Published scores are computed on valid answers only.
- **Sample:** Extension A runs use the shared 600-question stratified sample (P3-01). The "original" condition comes from the reproduction outputs (P1-02) and is never re-run.
- **Statistics:** use the shared statistics script (`t3-stats`, P2-03). Show confidence intervals and don't claim differences that aren't significant.
- **GPU:** Colab L4. Do a 20-question test run first and disconnect as soon as a run ends.
- **Extension B format:** label converted multiple-choice questions with a TimeOmni task name (e.g. `scenario_understanding`) so the official scorer accepts them. Keep the benchmark's own category in `source_category`. Few-shot examples come from a pool that never overlaps the evaluated questions. For few-shot prompts, raise `inference.max_model_len` (the model supports 32,768 tokens).
- **Extension B backups:** if a feasibility check fails, switch to a backup and tell the team which one you take: Time-MQA (present its known question ambiguity carefully), TSAIA (arXiv 2509.01822), TimeSeriesExamAgent (arXiv 2604.10291). Excluded: MTBench, TimeSeriesExam, CaTS-Bench (already in the paper's Appendix K) and Merrill et al. 2024 (source of Task 1's data).

## Data and local files
Never commit data, outputs, model files, paper PDFs or `.env`, and never commit `CLAUDE.md`, `CLAUDE.local.md`, `.claude/` or the local planning folder. The pre-commit hooks block them even after a forced `git add`, and CI fails if one is tracked. See README › Data policy.
