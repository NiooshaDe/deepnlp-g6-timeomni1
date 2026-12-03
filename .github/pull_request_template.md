## What
<!-- One or two sentences: what changed and why. -->

Closes #

**Main contributor:** <!-- Nioosha / Parsa / Erfaneh / Hamidreza: for the contribution page -->

## Area
- [ ] nioosha  - [ ] parsa  - [ ] erfaneh  - [ ] hamidreza  - [ ] shared (sampler / parser / remove_numbers / stats)
- [ ] common / schema / results CSV (**whole-team review**)  - [ ] configs  - [ ] docs / infra / upstream

## How was it tested?
<!-- pytest, t3-* --dry-run, a 20-question test run (--set inference.limit=20), 5 original vs modified questions checked by eye, a notebook… -->

## Checklist
- [ ] `uv run pre-commit run --all-files`, `uv run mypy` and `uv run pytest --cov` pass (new code has tests)
- [ ] No data (`*.json`, `*.csv` other than `results/results.csv`, benchmark copies), outputs, model files, PDFs of papers or `.env` committed
- [ ] No local files: `CLAUDE.md`, `CLAUDE.local.md`, `.claude/`, the planning folder
- [ ] Reads / writes the contract (`Question`, `Prediction`, `ScoredItem`, `ResultRow`); upstream code untouched
- [ ] New experiment ⇒ new config file (old configs and committed id lists untouched)
- [ ] Results rows added with `t3-score` (not by hand), one per key
- [ ] Commit messages follow Conventional Commits; branch is `<name>/<topic>`
- [ ] Merging needs **2 approvals from other members**; new commits reset them
