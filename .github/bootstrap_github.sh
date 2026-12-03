#!/usr/bin/env bash
# SC2016: backticks in single quotes are Markdown for the issue bodies, not commands.
# SC2034: the checklist variables are used indirectly by issue() through ${!var}.
# shellcheck disable=SC2016,SC2034
# One-off GitHub project setup: the team's labels, milestones, project board and issues
# (task division v4). Run it yourself, once, after pushing the scaffold:
#
#   brew install gh && gh auth login
#   gh auth refresh -s project          # Projects need the "project" scope
#   bash .github/bootstrap_github.sh    # or: REPO=owner/name bash .github/bootstrap_github.sh
#
# Safe to re-run for labels / milestones (existing ones are updated / skipped);
# issues are NOT de-duplicated – run that part only once.
set -euo pipefail

REPO="${REPO:-$(gh repo view --json nameWithOwner --jq .nameWithOwner)}"
OWNER="${REPO%%/*}"
PROJECT_TITLE="${PROJECT_TITLE:-TimeOmni-1 T3}"

# GitHub usernames (without @). Leave one empty to create its issues unassigned.
NIOOSHA="${NIOOSHA:-NiooshaDe}"
PARSA="${PARSA:-parsatimi}"
ERFANEH="${ERFANEH:-ErfanehBesharatiyan}"
HAMIDREZA="${HAMIDREZA:-Hamidrezatahmasbifar}"

M1="M1 Setup"
M2="M2 Scripts and reproduction"
M3="M3 Real runs"
M4="M4 Analysis"
M5="M5 Report"
M6="M6 Submission"

# ---------------------------------------------------------------- labels
label() { gh label create "$1" --repo "$REPO" --color "$2" --description "$3" --force; }
label setup        BFD4F2 "Repo, environment, shared sample, feasibility checks"
label shared-tool  1D76DB "A tool the whole team uses (sampler, transforms, statistics)"
label reproduction 0E8A16 "Reproducing the paper's numbers"
label extension-A  5319E7 "Extension A: ablation (what does TimeOmni-1 really use?)"
label extension-B  D93F0B "Extension B: new benchmarks (zero-shot, few-shot, no numbers)"
label report       FBCA04 "Overleaf report sections and contribution page"
label demo         C5DEF5 "Reproducibility demo (Colab notebook)"
label everyone     F9D0C4 "One issue per person"

# ---------------------------------------------------------------- milestones
milestone() {
  if gh api "repos/$REPO/milestones?state=all" --jq '.[].title' | grep -qxF "$1"; then
    echo "milestone exists: $1"
  else
    gh api "repos/$REPO/milestones" -f title="$1" -f due_on="$2" -f description="$3" >/dev/null
    echo "milestone created: $1"
  fi
}
milestone "$M1" "2026-12-08T23:59:59Z" "2–8 Dec: repo + environment, stratified sample, benchmark feasibility checks, 4 Dec consulting"
milestone "$M2" "2026-12-21T23:59:59Z" "9–21 Dec: reproduction runs, transform / conversion scripts, prefill, 20-question test runs"
milestone "$M3" "2027-01-10T23:59:59Z" "22 Dec – 10 Jan: real runs for Extensions A and B"
milestone "$M4" "2027-01-17T23:59:59Z" "11–17 Jan: analysis, plots, error analysis (before the exams start)"
milestone "$M5" "2027-02-05T23:59:59Z" "18 Jan – 5 Feb: report sections in Overleaf, reproducibility demo"
milestone "$M6" "2027-02-12T23:59:59Z" "6–12 Feb: consistency pass, final review, submit before 13 Feb"

# ---------------------------------------------------------------- project board
PROJECT_NUM="$(gh project list --owner "$OWNER" --format json \
  --jq ".projects[] | select(.title==\"$PROJECT_TITLE\") | .number" | head -1)"
if [[ -z "$PROJECT_NUM" ]]; then
  PROJECT_NUM="$(gh project create --owner "$OWNER" --title "$PROJECT_TITLE" --format json --jq .number)"
  gh project link "$PROJECT_NUM" --owner "$OWNER" --repo "$REPO" || true
fi
echo "project #$PROJECT_NUM"

# Default Status field is Todo / In Progress / Done – replace with Todo / In progress / Review / Done.
STATUS_ID="$(gh project field-list "$PROJECT_NUM" --owner "$OWNER" --format json \
  --jq '.fields[] | select(.name=="Status") | .id')"
gh api graphql -f query='
mutation($field: ID!) {
  updateProjectV2Field(input: {fieldId: $field, singleSelectOptions: [
    {name: "Todo",        color: GRAY,   description: ""},
    {name: "In progress", color: YELLOW, description: ""},
    {name: "Review",      color: BLUE,   description: ""},
    {name: "Done",        color: GREEN,  description: ""}
  ]}) { projectV2Field { ... on ProjectV2SingleSelectField { name } } }
}' -f field="$STATUS_ID" >/dev/null \
  || echo "WARN: could not update Status options – add a 'Review' column in the board UI."

# ---------------------------------------------------------------- shared checklists
FOOTER='

---
Shared conventions (models, data format, outputs on Drive, results CSV, metrics, sample, statistics, GPU, Extension B format and backups): see `CONTRIBUTING.md` › Shared conventions. Work on a `<name>/<topic>` branch; the PR needs 2 approvals from other members.'

EXT_A_RECIPE='

**Extension A recipe**
1. Look at 10–20 real test questions of every task you change.
2. Write a one-sentence hypothesis (in `notes/<name>/`).
3. Transform: read the sampled test JSON, write a modified copy in the same format (`t3-transform`).
4. Check 5 original vs modified questions by eye: only the intended change, gold answer still correct.
5. 20-question test run (`t3-infer … --set inference.limit=20`): speed, valid answers.
6. Real runs: each level × 2 models on the shared sample.
7. Score with `t3-score` (upstream `get_score.py`: accuracy / MAE and success rate); it adds the rows to `results/results.csv`.
8. Analyse (next list).'

EXT_A_ANALYSIS='

**Extension A analysis**
- Breakdown by task, domain, and ID vs OOD.
- Paired bootstrap confidence interval and McNemar'"'"'s test against the original condition (`t3-stats`).
- Error types from ~30 wrong answers.
- Check whether the reasoning matches the answer.
- Was the hypothesis right?'

EXT_B_ANALYSIS='

**Extension B analysis**
- Compare with the benchmark'"'"'s published results.
- Breakdown by the benchmark'"'"'s own question types (`source_category`).
- Paired tests between conditions (zero-shot vs few-shot vs no-numbers) with `t3-stats`.
- No-numbers accuracy vs two baselines: chance (the average of 1/number of options over the questions: 25% only when every question has 4 options) and the most-common-letter baseline (always answering the most frequent gold letter).
- Error types from ~30 wrong answers.'

# ---------------------------------------------------------------- issues
# issue <title> <labels> <milestone> <assignee> <owner-name> [extra-block-var ...]; body on stdin
issue() {
  local title="$1" labels="$2" ms="$3" assignee="$4" owner="$5"
  shift 5
  local body extra=""
  body="$(cat)"
  for var in "$@"; do extra+="${!var}"; done
  local args=(--repo "$REPO" --title "$title" --label "$labels" --milestone "$ms"
              --body "**Owner:** $owner"$'\n\n'"$body$extra$FOOTER")
  [[ -n "$assignee" ]] && args+=(--assignee "$assignee")
  local url
  url="$(gh issue create "${args[@]}")"
  gh project item-add "$PROJECT_NUM" --owner "$OWNER" --url "$url" >/dev/null
  echo "created $url"
}

# ---------------------------------------------------------------- everyone (one per person)
for person in "Nioosha:$NIOOSHA:nioosha" "Parsa:$PARSA:parsa" "Erfaneh:$ERFANEH:erfaneh" "Hamidreza:$HAMIDREZA:hamidreza"; do
  IFS=: read -r name handle folder <<<"$person"
  issue "ALL-01 · Onboarding: paper, code and own task ($name)" "everyone,setup" "$M1" "$handle" "$name" <<EOF
**Due:** ~4 Dec · **Depends on:** —

- [ ] Read TimeOmni-1, current version v3 (https://arxiv.org/html/2509.24803v3): introduction, task definitions, training method, results tables, Appendices E.3 and K.
- [ ] Read the official repo README and \`eval/utils.py\` (how answers are scored), in \`third_party/TimeOmni-1/\`.
- [ ] Look at 5–10 real test questions per task, especially your own task.
- [ ] Write down the official numbers for your reproduction task (README › Reproduction targets).
- [ ] Sort out GPU access (Colab, Kaggle, lab machine).
- [ ] Accept the repo invitation and check you can open a pull request.
- [ ] Bring questions on your parts to the 4 Dec consulting.

**Done when:** you can explain the 4 tasks, the metrics and your own parts in a few sentences.
EOF
  issue "ALL-02 · Own results write-up, README entry and oral prep ($name)" "everyone,report" "$M5" "$handle" "$name" <<EOF
**Due:** ~31 Jan · **Depends on:** own analysis issues

- [ ] Write the results + analysis subsection for your reproduction task and your Extension A and B parts in Overleaf, within the page budget.
- [ ] Add a "how to run" entry for your folder (\`src/timeomni_t3/$folder/\`, \`notes/$folder/\`) to the README.
- [ ] Write your own contribution-page entry and send it to Nioosha.
- [ ] Review the full report draft.
- [ ] Prepare for the oral: ~5 min on your own parts, then questions on the whole project.

**Done when:** your subsection and README entry are in, and your contribution entry is with Nioosha.
EOF
done

# ---------------------------------------------------------------- Nioosha (Person 1)
issue "P1-01 · Set up repo, merge rules, results CSV and Overleaf template" "setup,shared-tool" "$M1" "$NIOOSHA" Nioosha <<'EOF'
**Due:** ~5 Dec · **Depends on:** —

- [ ] Scaffold PR (`setup/scaffold`): one folder per person (`src/timeomni_t3/<name>/`, `notes/<name>/`) and a shared folder for common scripts (`src/timeomni_t3/shared/`: sampler, transforms, statistics).
- [ ] Make sure branch rules are enforced: either make the repo public, or get GitHub Pro (free for verified students through the GitHub Student Developer Pack) on the owner's account. Rulesets aren't enforced on private repos under a free account.
- [ ] Add all four members as collaborators with the Write role.
- [ ] Add a branch ruleset on `main` (Settings → Rules → Rulesets → New branch ruleset): Enforcement Active, bypass list empty, target the default branch. Rules: require a pull request before merging with **2 required approvals**; dismiss stale approvals when new commits are pushed; require approval of the most recent reviewable push; require conversation resolution before merging; require status checks to pass (`pre-commit`, `lint-types`, `tests (ubuntu-latest, 3.10)`, `tests (ubuntu-latest, 3.12)`, `tests (macos-latest, 3.12)`; they can be selected after CI has run once) and require branches to be up to date; restrict deletions; block force pushes.
- [ ] Test the ruleset: a pull request can't merge with fewer than 2 approvals, and a direct push to `main` is rejected.
- [ ] Add the official TimeOmni-1 code (`third_party/TimeOmni-1`, git submodule pinned at `b0f8aca`) and an environment setup (Python 3.10, vLLM, `pip install -e ".[infer]"`) that runs on a Colab L4.
- [ ] Results CSV `results/results.csv` with the agreed columns plus `benchmark` and `metric` (README › Results table).
- [ ] Create the Overleaf project from the IEEE conference template, with every report section and a page budget for each (4 pages + 3 pages references/appendix + 1 page contribution statement).
- [ ] Share the repo and Overleaf links with the team.

**Done when:** everyone can clone the repo and run the official inference on a 20-question test (`t3-infer --config configs/e0_reproduction.yaml --set inference.limit=20`), the `main` ruleset blocks merges with fewer than 2 approvals, and Overleaf has every section with its page budget.
EOF
issue "P1-02 · Reproduction batch run: all tasks, both models" "reproduction,shared-tool" "$M2" "$NIOOSHA" Nioosha <<'EOF'
**Due:** ~16 Dec · **Depends on:** P1-01

Config: `configs/e0_reproduction.yaml` (E0). Code: `t3-infer` / `t3-score` (wrappers in `src/timeomni_t3/common/upstream.py`, upstream scripts unmodified).

- [ ] Download the official test set (`bash data/download_timeomni.sh`; 4,054 questions: 1,606 ID, 2,448 OOD). TimeOmni-1-7B and Qwen2.5-7B-Instruct are fetched into `model.cache_dir` on the first run.
- [ ] 20-question timing test (`--set inference.limit=20`); update the compute estimate in the README (Compute section).
- [ ] Run both models on the full test set (all 4 tasks, ID + OOD) with the official scripts and default settings: `t3-infer --config configs/e0_reproduction.yaml`.
- [ ] Save every output file to the shared Drive (`--set output.dir=/content/drive/MyDrive/...`).
- [ ] Score with `t3-score --config configs/e0_reproduction.yaml` (upstream `get_score.py`); it adds the rows to the results CSV.

**Done when:** 16 rows (2 models × 4 tasks × 2 splits) are in the results CSV and all output files are on Drive.
EOF
issue "P1-03 · Reproduction analysis: Task 2, Causality Discovery" "reproduction" "$M2" "$NIOOSHA" Nioosha <<'EOF'
**Due:** ~21 Dec · **Depends on:** P1-02

Official numbers (accuracy / success rate %): TimeOmni-1-7B 69.3 / 99.8 (ID), 64.0 / 99.8 (OOD). Qwen2.5-7B-Instruct 21.6 / 99.8 (ID), 26.3 / 100 (OOD). Questions: 800 ID, 800 OOD.

- [ ] Table: our accuracy and success rate vs official, both models, ID and OOD.
- [ ] Explain any gap in 2–3 sentences (sampling at temperature 0.1, vLLM/GPU versions, the 4,096-token limit).
- [ ] Breakdown by domain and ID vs OOD.
- [ ] Error types from ~30 wrong answers.

**Done when:** table and notes are committed in `notes/nioosha/`.
EOF
issue "P1-04 · Extension A: prefill inference script (remove the reasoning)" "extension-A" "$M2" "$NIOOSHA" Nioosha EXT_A_RECIPE <<'EOF'
**Due:** ~21 Dec · **Depends on:** P1-01

Stub: `src/timeomni_t3/nioosha/prefill.py` (`prefill_script`). Config: `configs/e1_no_reasoning.yaml`.

An answer-only system prompt is not enough: Appendix E.3 shows the model keeps reasoning even with no system prompt. Instead, prefill the start of the model's answer with an empty `<think></think>` (and `<answer>`) so it must answer directly.

- [ ] Write a one-sentence hypothesis (e.g. "reasoning matters most for Causality, least for Scenario Understanding").
- [ ] Modified copy of the inference script (`src/timeomni_t3/nioosha/prefill_inference.py`, header comment saying what changed and why) that sends a partial assistant message with the prefill (vLLM chat). Upstream stays unmodified.
- [ ] Save the prefill together with the generated text, so `get_score.py` finds the `<answer>` tag.
- [ ] Record output length (tokens) and runtime per run.
- [ ] 20-question test run with both models: valid answers, speed, output length.

**Done when:** the script is in your folder, the test run gives valid answers for both models, and the README explains how to run it.
EOF
issue "P1-05 · Extension A: remove-the-reasoning runs and analysis" "extension-A" "$M4" "$NIOOSHA" Nioosha EXT_A_ANALYSIS <<'EOF'
**Due:** runs ~10 Jan, analysis ~17 Jan · **Depends on:** P1-02, P1-04, P2-03, P3-01

Config: `configs/e1_no_reasoning.yaml` (E1).

- [ ] Levels: full (reproduction outputs for the sampled question ids) vs none (prefill). Add "short reasoning" only if time is left.
- [ ] Run "none" on the shared 600-question sample (all tasks) with TimeOmni-1-7B, and with base Qwen using the same prefill as the control.
- [ ] Compare output length and runtime with the full-reasoning outputs.
- [ ] Score and add rows to the results CSV (`t3-score`).
- [ ] Analysis: Extension A analysis checklist (below).

**Done when:** rows are in the CSV, and the analysis notes and figure are in `notes/nioosha/`.
EOF
issue "P1-06 · Extension B: TSAQA feasibility check" "extension-B" "$M1" "$NIOOSHA" Nioosha <<'EOF'
**Due:** ~8 Dec · **Depends on:** —

Benchmark: TSAQA, Hugging Face `TSAQA/TSAQA-Benchmark`.

- [ ] Download it (into `data/raw/tsaqa/`, gitignored) and check the license.
- [ ] Check the format: multiple choice (how many options per question: 3, 4, 6…?), or convertible to lettered options? The scorer accepts any letter (A, B, …), not only A–D.
- [ ] Count the questions and list the benchmark's categories.
- [ ] Check whether the TSAQA paper already reports TimeOmni-1 results.
- [ ] Post a go/no-go to the team. If no-go, pick a backup (CONTRIBUTING.md › Shared conventions).

**Done when:** a short go/no-go note is in `notes/nioosha/`.
EOF
issue "P1-07 · Extension B: TSAQA conversion and test run" "extension-B" "$M2" "$NIOOSHA" Nioosha <<'EOF'
**Due:** ~21 Dec · **Depends on:** P1-06

Stub: `src/timeomni_t3/nioosha/tsaqa.py` (`convert`, `build_few_shot`). Run: `t3-convert --config configs/e5_tsaqa.yaml`.

- [ ] Conversion script into TimeOmni JSON: `problem` (series as `[v1, v2, …]` + context + question + options A, B, … as many as the question has), `system` (TimeOmni's exact system prompt), `response` (gold letter), `task_type` (a TimeOmni task name), `domain`. Keep the benchmark's category in `source_category`.
- [ ] Check 10 converted questions by eye: gold letter right, series written like TimeOmni's.
- [ ] Sample ~300–400 questions with a fixed seed, stratified by the benchmark's categories; commit the id list in `data/splits/`.
- [ ] Build the few-shot prompts: 3 solved examples from the same benchmark, from a pool that never overlaps the evaluated questions. Decide whether the examples include reasoning or only answers (`condition.few_shot_with_reasoning`).
- [ ] 20-question test run.

**Done when:** the converted sample and few-shot prompts can be rebuilt with `t3-convert` and the test run gives valid answers.
EOF
issue "P1-08 · Extension B: TSAQA runs and analysis" "extension-B" "$M4" "$NIOOSHA" Nioosha EXT_B_ANALYSIS <<'EOF'
**Due:** runs ~10 Jan, analysis ~17 Jan · **Depends on:** P1-07, P2-02, P2-03

Config: `configs/e5_tsaqa.yaml` (E5).

- [ ] Three conditions × 2 models: zero-shot, few-shot (`--set condition.name=few_shot --set inference.max_model_len=16384`), remove the numbers (P2-02 transform: `--set condition.name=no_numbers --set condition.level=none`).
- [ ] Score and add rows to the results CSV (`t3-score`).
- [ ] Analysis: Extension B analysis checklist (below).

**Done when:** 6 rows are in the CSV, and the analysis notes and figure are in `notes/nioosha/`.
EOF
issue "P1-09 · Report: Methodology" "report" "$M5" "$NIOOSHA" Nioosha <<'EOF'
**Due:** ~31 Jan · **Depends on:** P1-01

- [ ] Pipeline overview: input → model → answer extraction → scoring.
- [ ] Each module: stratified sampler, Extension A transforms, prefill, benchmark conversion, scoring, statistics.
- [ ] Pseudocode where needed.

**Done when:** the section is in Overleaf within its page budget.
EOF
issue "P1-10 · Report: contribution page, consistency pass and submission" "report" "$M6" "$NIOOSHA" Nioosha <<'EOF'
**Due:** ~12 Feb · **Depends on:** P1-09, P2-09, P3-08, P4-07, ALL-02

- [ ] Collect everyone's contribution entries into the contribution page. Check that main contributions don't overlap and that each person is main contributor of a part of each extension (Parsa: "remove the numbers" method; each person: own Extension A part and own benchmark's conversion, runs and analysis).
- [ ] Consistency pass: notation, table and figure style, references, repo link, page limits (4 + 3 + 1).
- [ ] Everyone reviews the final version.
- [ ] Submit report + code on the Didactic Portal ("Elaborati") before 13 Feb, then book the oral by email.

**Done when:** the submission is confirmed.
EOF

# ---------------------------------------------------------------- Parsa (Person 2)
issue "P2-01 · Test-set analysis" "reproduction" "$M2" "$PARSA" Parsa <<'EOF'
**Due:** ~12 Dec · **Depends on:** —

Stubs: `src/timeomni_t3/parsa/testset_analysis.py` (`analyse`), `src/timeomni_t3/shared/problem_parser.py` (`parse_problem`).

- [ ] Domains per task and split (15 in the data vs 10 in the paper?).
- [ ] Question lengths in tokens (Qwen tokenizer) per task and split; how many come close to the 4,096-token limit.
- [ ] Answer-letter balance per task (A, B, …), the number of options per question, and the most common gold letter (needed for the most-common-letter baseline).
- [ ] ID vs OOD differences.
- [ ] Write a reusable parser that finds the series, context, question and options inside `problem` (used again in P2-02).

**Done when:** tables or plots and short notes are in `notes/parsa/`.
EOF
issue "P2-02 · Extension A: remove-the-numbers transform (shared) and test run" "extension-A,shared-tool" "$M2" "$PARSA" Parsa EXT_A_RECIPE <<'EOF'
**Due:** ~15 Dec · **Depends on:** —

Stub: `src/timeomni_t3/shared/remove_numbers.py` (`transform`). Config: `configs/e2_no_numbers.yaml`. Run: `t3-transform`.

Question: does the model even look at the series, or does the wording give the answer away? Applies to Tasks 1, 2 and 4 (not Task 3: forecasting without numbers is meaningless). Everyone reuses this transform for the "remove the numbers" condition in Extension B.

- [ ] Look at 10–20 questions of Tasks 1, 2, 4 and write a one-sentence hypothesis.
- [ ] Level 1 (`half`): keep only the first half of each series' values. Level 2 (`none`): replace the values with "[series omitted]".
- [ ] Make it work on both the official test JSON and converted benchmark JSON (same format).
- [ ] Check 5 original vs modified questions by eye.
- [ ] 20-question test run.
- [ ] Document usage in the README and tell the team it's ready.

**Done when:** the transform is in the shared folder, documented, and tested on official questions.
EOF
issue "P2-03 · Statistics script (shared)" "shared-tool" "$M2" "$PARSA" Parsa <<'EOF'
**Due:** ~21 Dec · **Depends on:** P1-02

Stub: `src/timeomni_t3/shared/stats.py`. Run: `t3-stats --config … --baseline <scores.json> --condition <scores.json>`.

- [ ] Input: two scored output files on the same question ids (e.g. original vs condition).
- [ ] Accuracy: paired bootstrap 95% confidence interval of the difference, and McNemar's test (counts of right→wrong and wrong→right flips).
- [ ] MAE (Task 3): paired bootstrap 95% confidence interval of the difference.
- [ ] A confidence interval for a single condition's score.
- [ ] Test it on the reproduction outputs (TimeOmni-1 vs base Qwen).
- [ ] Document usage in the README and tell the team it's ready.

**Done when:** the script is in the shared folder, documented, and gives results on the reproduction outputs.
EOF
issue "P2-04 · Reproduction analysis: Task 1, Scenario Understanding" "reproduction" "$M2" "$PARSA" Parsa <<'EOF'
**Due:** ~21 Dec · **Depends on:** P1-02

Official numbers (accuracy / success rate %): TimeOmni-1-7B 90.7 / 97.5 (ID), 87.7 / 98.3 (OOD). Qwen2.5-7B-Instruct 48.5 / 100 (ID), 42.8 / 100 (OOD). Questions: 200 ID, 899 OOD.

- [ ] Table: our accuracy and success rate vs official, both models, ID and OOD.
- [ ] Explain any gap in 2–3 sentences.
- [ ] Breakdown by domain and ID vs OOD.
- [ ] Error types from ~30 wrong answers.

**Done when:** table and notes are committed in `notes/parsa/`.
EOF
issue "P2-05 · Extension A: remove-the-numbers runs and analysis" "extension-A" "$M4" "$PARSA" Parsa EXT_A_ANALYSIS <<'EOF'
**Due:** runs ~10 Jan, analysis ~17 Jan · **Depends on:** P1-02, P2-02, P2-03, P3-01

Config: `configs/e2_no_numbers.yaml` (E2; `--set condition.level=none` for level 2).

- [ ] Run both levels (half, none) × 2 models on the Tasks 1, 2, 4 part of the shared sample (450 questions).
- [ ] Score and add rows to the results CSV (`t3-score`).
- [ ] Compare with chance (the average of 1/number of options over the questions: 25% only when every question has 4 options) and the most-common-letter baseline (always answering the most frequent gold letter), and with base Qwen.
- [ ] Analysis: Extension A analysis checklist (below).

**Done when:** rows are in the CSV, and the analysis notes and figure are in `notes/parsa/`.
EOF
issue "P2-06 · Extension B: TSRBench feasibility check" "extension-B" "$M1" "$PARSA" Parsa <<'EOF'
**Due:** ~8 Dec · **Depends on:** —

Benchmark: TSRBench (arXiv 2601.18744).

- [ ] Find the data and check that it can be downloaded (into `data/raw/tsrbench/`, gitignored), and the license.
- [ ] Check the format: multiple choice (how many options per question: 3, 4, 6…?), or convertible to lettered options? The scorer accepts any letter (A, B, …), not only A–D. It is multi-modal, so identify the questions that use only series and text.
- [ ] Count the usable questions and list the benchmark's categories.
- [ ] Check whether the TSRBench paper already reports TimeOmni-1 results.
- [ ] Check overlap with data we must not evaluate on. TSRBench includes 4 tasks taken from TimeSeriesExam, which is excluded (already in the TimeOmni-1 paper's Appendix K): drop those questions. Some questions use CausalRivers: check whether it is also in TimeOmni-1's training data (Task 2, Causality Discovery). Record a named reason and a count for every dropped question.
- [ ] Post a go/no-go to the team. If no-go, pick a backup (CONTRIBUTING.md › Shared conventions).

**Done when:** a short go/no-go note is in `notes/parsa/`.
EOF
issue "P2-07 · Extension B: TSRBench conversion and test run" "extension-B" "$M2" "$PARSA" Parsa <<'EOF'
**Due:** ~21 Dec · **Depends on:** P2-06

Stub: `src/timeomni_t3/parsa/tsrbench.py` (`convert`, `build_few_shot`). Run: `t3-convert --config configs/e6_tsrbench.yaml`.

- [ ] Conversion script into TimeOmni JSON (fields as in P1-07). Keep the benchmark's category in `source_category`.
- [ ] Check 10 converted questions by eye.
- [ ] Sample ~300–400 questions with a fixed seed, stratified by the benchmark's categories; commit the id list in `data/splits/`.
- [ ] Build the few-shot prompts: 3 solved examples from the same benchmark, from a pool that never overlaps the evaluated questions.
- [ ] 20-question test run.

**Done when:** the converted sample and few-shot prompts can be rebuilt with `t3-convert` and the test run gives valid answers.
EOF
issue "P2-08 · Extension B: TSRBench runs and analysis" "extension-B" "$M4" "$PARSA" Parsa EXT_B_ANALYSIS <<'EOF'
**Due:** runs ~10 Jan, analysis ~17 Jan · **Depends on:** P2-02, P2-03, P2-07

Config: `configs/e6_tsrbench.yaml` (E6).

- [ ] Three conditions × 2 models: zero-shot, few-shot (raise `inference.max_model_len`), remove the numbers.
- [ ] Score and add rows to the results CSV (`t3-score`).
- [ ] Analysis: Extension B analysis checklist (below).

**Done when:** 6 rows are in the CSV, and the analysis notes and figure are in `notes/parsa/`.
EOF
issue "P2-09 · Report: Data description and Experimental setup" "report" "$M5" "$PARSA" Parsa <<'EOF'
**Due:** ~31 Jan · **Depends on:** P1-01, P2-01 (benchmark details from P1-07, P3-06, P4-05)

- [ ] Data: the official test set (tasks, question counts, ID/OOD, domains, lengths) and the four new benchmarks (source, size, format, conversion).
- [ ] Experimental setup: hardware, software and libraries with versions, validation method, metrics (including valid-only scoring and success rate), sampling and statistics, execution times.

**Done when:** both sections are in Overleaf within their page budget.
EOF

# ---------------------------------------------------------------- Erfaneh (Person 3)
issue "P3-01 · Stratified sample (shared)" "setup,shared-tool" "$M1" "$ERFANEH" Erfaneh <<'EOF'
**Due:** ~5 Dec · **Depends on:** —

Stub: `src/timeomni_t3/shared/sampler.py` (`stratified_sample`, `build_sample`, `materialize_sample`). Run: `t3-sample --config configs/e1_no_reasoning.yaml`.

- [ ] Sampler script on the official test set: the same number of questions per task and split (75 × 4 tasks × ID/OOD = 600), fixed seed (42).
- [ ] Output in the official JSON format (same fields, question ids kept).
- [ ] Verify the counts per task and split.
- [ ] Commit the script and the sample **id list** (`data/splits/timeomni_stratified75_seed42.txt`); the question files are rebuilt from it with `t3-sample --rebuild` (the JSON itself is data and is blocked from commits). Document usage in the README and tell the team it's ready.

**Done when:** the 600-question id list is in the repo with verified counts, and `t3-sample --rebuild` recreates the sample files.
EOF
issue "P3-02 · Reproduction analysis: Task 3, Event-aware Forecasting" "reproduction" "$M2" "$ERFANEH" Erfaneh <<'EOF'
**Due:** ~21 Dec · **Depends on:** P1-02

Official numbers (MAE / success rate %, lower MAE is better): TimeOmni-1-7B 14.30 / 93.8 (ID), 145.53 / 82.3 (OOD). Qwen2.5-7B-Instruct 23.28 / 53.1 (ID), 146.12 / 55.5 (OOD). Questions: 418 ID, 476 OOD.

- [ ] Table: our MAE and success rate vs official, both models, ID and OOD.
- [ ] Explain any gap in 2–3 sentences.
- [ ] Count the reasons for invalid answers (missing tags, wrong list length), since MAE is computed on valid answers only.
- [ ] Breakdown by domain and ID vs OOD.
- [ ] Error types from ~30 poor forecasts.

**Done when:** table and notes are committed in `notes/erfaneh/`.
EOF
issue "P3-03 · Extension A: remove-the-context transform and test run" "extension-A" "$M2" "$ERFANEH" Erfaneh EXT_A_RECIPE <<'EOF'
**Due:** ~21 Dec · **Depends on:** —

Stub: `src/timeomni_t3/erfaneh/remove_context.py` (`CONTEXT_RULES`, `transform`). Config: `configs/e3_no_context.yaml`. Run: `t3-transform`.

Question: does the model use the text description, or just the numbers?

- [ ] Look at 10–20 questions of every task and write a one-sentence hypothesis.
- [ ] Write a clear rule, per task, for what counts as "context" (domain, units, events, prices). Keep the series, question and options.
- [ ] Level 1 (`half`): remove half of the context sentences. Level 2 (`all`): remove all of them.
- [ ] Check 5 original vs modified questions per task by eye: gold answer still correct.
- [ ] 20-question test run.

**Done when:** the rules and transform are in your folder and the test run gives valid answers.
EOF
issue "P3-04 · Extension A: remove-the-context runs and analysis" "extension-A" "$M4" "$ERFANEH" Erfaneh EXT_A_ANALYSIS <<'EOF'
**Due:** runs ~10 Jan, analysis ~17 Jan · **Depends on:** P1-02, P2-03, P3-01, P3-03

Config: `configs/e3_no_context.yaml` (E3; `--set condition.level=all` for level 2).

- [ ] Run both levels (half, all removed) × 2 models on the shared 600-question sample.
- [ ] Score and add rows to the results CSV (`t3-score`).
- [ ] Look closely at Task 3 (the event is the context) and Task 4 (prices may be in the text).
- [ ] Analysis: Extension A analysis checklist (below).

**Done when:** rows are in the CSV, and the analysis notes and figure are in `notes/erfaneh/`.
EOF
issue "P3-05 · Extension B: ChatTS evaluation sets feasibility check" "extension-B" "$M1" "$ERFANEH" Erfaneh <<'EOF'
**Due:** ~8 Dec · **Depends on:** —

Benchmark: ChatTS evaluation sets (VLDB 2025, arXiv 2412.03104, released on GitHub).

- [ ] Download them (into `data/raw/chatts/`, gitignored) and check the license.
- [ ] Check the format: multiple choice (how many options per question: 3, 4, 6…?), or convertible to lettered options? The scorer accepts any letter (A, B, …), not only A–D.
- [ ] Count the questions and list the categories.
- [ ] Check whether the ChatTS paper or repo already reports TimeOmni-1 results.
- [ ] Post a go/no-go to the team. If no-go, pick a backup (CONTRIBUTING.md › Shared conventions).

**Done when:** a short go/no-go note is in `notes/erfaneh/`.
EOF
issue "P3-06 · Extension B: ChatTS conversion and test run" "extension-B" "$M2" "$ERFANEH" Erfaneh <<'EOF'
**Due:** ~21 Dec · **Depends on:** P3-05

Stub: `src/timeomni_t3/erfaneh/chatts.py` (`convert`, `build_few_shot`). Run: `t3-convert --config configs/e7_chatts.yaml`.

- [ ] Conversion script into TimeOmni JSON (fields as in P1-07). Keep the benchmark's category in `source_category`.
- [ ] Check 10 converted questions by eye.
- [ ] Sample ~300–400 questions with a fixed seed, stratified by the benchmark's categories; commit the id list in `data/splits/`.
- [ ] Build the few-shot prompts: 3 solved examples from the same benchmark, from a pool that never overlaps the evaluated questions.
- [ ] 20-question test run.

**Done when:** the converted sample and few-shot prompts can be rebuilt with `t3-convert` and the test run gives valid answers.
EOF
issue "P3-07 · Extension B: ChatTS runs and analysis" "extension-B" "$M4" "$ERFANEH" Erfaneh EXT_B_ANALYSIS <<'EOF'
**Due:** runs ~10 Jan, analysis ~17 Jan · **Depends on:** P2-02, P2-03, P3-06

Config: `configs/e7_chatts.yaml` (E7).

- [ ] Three conditions × 2 models: zero-shot, few-shot (raise `inference.max_model_len`), remove the numbers.
- [ ] Score and add rows to the results CSV (`t3-score`).
- [ ] Analysis: Extension B analysis checklist (below).

**Done when:** 6 rows are in the CSV, and the analysis notes and figure are in `notes/erfaneh/`.
EOF
issue "P3-08 · Report: Abstract, Introduction and Problem statement" "report" "$M5" "$ERFANEH" Erfaneh <<'EOF'
**Due:** Introduction and Problem statement ~31 Jan, Abstract ~8 Feb · **Depends on:** P1-01 (Abstract: all results)

- [ ] Introduction: context, research question, contributions.
- [ ] Problem statement: formal input, task and output for the 4 tasks.
- [ ] Abstract (~250 words): context, methodology, proposed extensions, results. Write it last, once all results are final.

**Done when:** all three sections are in Overleaf within their page budget.
EOF

# ---------------------------------------------------------------- Hamidreza (Person 4)
issue "P4-01 · Reproduction analysis: Task 4, Decision Making" "reproduction" "$M2" "$HAMIDREZA" Hamidreza <<'EOF'
**Due:** ~21 Dec · **Depends on:** P1-02

Official numbers (accuracy / success rate %): TimeOmni-1-7B 47.9 / 100 (ID), 58.9 / 100 (OOD). Qwen2.5-7B-Instruct 25.5 / 100 (ID), 24.9 / 100 (OOD). Questions: 188 ID, 273 OOD.

- [ ] Table: our accuracy and success rate vs official, both models, ID and OOD.
- [ ] Explain any gap in 2–3 sentences.
- [ ] Breakdown by domain and ID vs OOD.
- [ ] Error types from ~30 wrong answers.

**Done when:** table and notes are committed in `notes/hamidreza/`.
EOF
issue "P4-02 · Extension A: shuffle-the-time-order transform and test run" "extension-A" "$M2" "$HAMIDREZA" Hamidreza EXT_A_RECIPE <<'EOF'
**Due:** ~21 Dec · **Depends on:** —

Stub: `src/timeomni_t3/hamidreza/shuffle_order.py` (`transform`). Config: `configs/e4_shuffle_order.yaml`. Run: `t3-transform`.

Question: does the model use *when* things happen, or only *which* values appear (min, max, average)?

- [ ] Look at 10–20 questions of every task and write a one-sentence hypothesis.
- [ ] Transform: reorder 50% (`p50`) or 100% (`p100`) of the positions in each series, with a seed parameter (`condition.seed`).
- [ ] Multi-series questions (e.g. Causality): choose between the same permutation for all series and independent permutations (`condition.shuffle_mode`), and write down the choice and why.
- [ ] Check 5 original vs modified questions per task by eye: only the order changed, gold answer unchanged.
- [ ] 20-question test run.

**Done when:** the transform and the written choice are in your folder and the test run gives valid answers.
EOF
issue "P4-03 · Extension A: shuffle-the-time-order runs and analysis" "extension-A" "$M4" "$HAMIDREZA" Hamidreza EXT_A_ANALYSIS <<'EOF'
**Due:** runs ~10 Jan, analysis ~17 Jan · **Depends on:** P1-02, P2-03, P3-01, P4-02

Config: `configs/e4_shuffle_order.yaml` (E4; `--set condition.level=p100`, `--set condition.seed=43`).

- [ ] Run both levels (50%, 100%) × 2 seeds × 2 models on the shared 600-question sample.
- [ ] Score and add rows to the results CSV (`t3-score`).
- [ ] Report the difference between the two seeds, to show the result isn't luck.
- [ ] Analysis: Extension A analysis checklist (below).

**Done when:** rows are in the CSV, and the analysis notes and figure are in `notes/hamidreza/`.
EOF
issue "P4-04 · Extension B: MMTS-Bench feasibility check" "extension-B" "$M1" "$HAMIDREZA" Hamidreza <<'EOF'
**Due:** ~8 Dec · **Depends on:** —

Benchmark: MMTS-Bench (KDD 2026, arXiv 2602.08588; anonymous repo).

- [ ] Find the data and check that it can be downloaded (into `data/raw/mmts_bench/`, gitignored), and the license.
- [ ] Check the format: multiple choice (how many options per question: 3, 4, 6…?), or convertible to lettered options? The scorer accepts any letter (A, B, …), not only A–D.
- [ ] Count the questions and list the benchmark's categories.
- [ ] Check whether the MMTS-Bench paper already reports TimeOmni-1 results.
- [ ] Post a go/no-go to the team. If no-go, pick a backup (CONTRIBUTING.md › Shared conventions).

**Done when:** a short go/no-go note is in `notes/hamidreza/`.
EOF
issue "P4-05 · Extension B: MMTS-Bench conversion and test run" "extension-B" "$M2" "$HAMIDREZA" Hamidreza <<'EOF'
**Due:** ~21 Dec · **Depends on:** P4-04

Stub: `src/timeomni_t3/hamidreza/mmts_bench.py` (`convert`, `build_few_shot`). Run: `t3-convert --config configs/e8_mmts_bench.yaml`.

- [ ] Conversion script into TimeOmni JSON (fields as in P1-07). Keep the benchmark's category in `source_category`.
- [ ] Check 10 converted questions by eye.
- [ ] Sample ~300–400 questions with a fixed seed, stratified by the benchmark's categories; commit the id list in `data/splits/`.
- [ ] Build the few-shot prompts: 3 solved examples from the same benchmark, from a pool that never overlaps the evaluated questions.
- [ ] 20-question test run.

**Done when:** the converted sample and few-shot prompts can be rebuilt with `t3-convert` and the test run gives valid answers.
EOF
issue "P4-06 · Extension B: MMTS-Bench runs and analysis" "extension-B" "$M4" "$HAMIDREZA" Hamidreza EXT_B_ANALYSIS <<'EOF'
**Due:** runs ~10 Jan, analysis ~17 Jan · **Depends on:** P2-02, P2-03, P4-05

Config: `configs/e8_mmts_bench.yaml` (E8).

- [ ] Three conditions × 2 models: zero-shot, few-shot (raise `inference.max_model_len`), remove the numbers.
- [ ] Score and add rows to the results CSV (`t3-score`).
- [ ] Analysis: Extension B analysis checklist (below).

**Done when:** 6 rows are in the CSV, and the analysis notes and figure are in `notes/hamidreza/`.
EOF
issue "P4-07 · Report: Related work and Conclusions" "report" "$M5" "$HAMIDREZA" Hamidreza <<'EOF'
**Due:** Related work ~31 Jan, Conclusions ~5 Feb · **Depends on:** P1-01 (Conclusions: all results)

- [ ] Related work: LLMs for time-series reasoning, input representation, time-series QA benchmarks, and critical work (e.g. Tan et al. 2024, *Are Language Models Actually Useful for Time Series Forecasting?*; TimeThink, arXiv 2609.13457).
- [ ] Conclusions: notable outcomes, main challenges, lessons learnt.

**Done when:** both sections are in Overleaf within their page budget.
EOF
issue "P4-08 · Reproducibility demo: Colab notebook" "demo" "$M5" "$HAMIDREZA" Hamidreza <<'EOF'
**Due:** ~31 Jan · **Depends on:** P1-01, P1-02

File: `notebooks/reproducibility_demo.ipynb` (clear large outputs before committing).

- [ ] Notebook that installs the environment (`git submodule update --init`, `pip install -e ".[infer]"`) and loads TimeOmni-1-7B on a Colab L4.
- [ ] Runs one test question per task and shows the reasoning, the answer and the score.
- [ ] Shows one question under an Extension A condition (e.g. numbers removed, order shuffled) using the repo's transforms.
- [ ] Test it from a clean Colab session and link it from the README.

**Done when:** the notebook runs end to end from a clean session and is linked in the README.
EOF

echo "Done. Board: $(gh project view "$PROJECT_NUM" --owner "$OWNER" --format json --jq .url)"
