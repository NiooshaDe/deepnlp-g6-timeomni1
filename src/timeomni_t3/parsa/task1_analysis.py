"""Reproduction analysis of Task 1, Scenario Understanding (P2-04, owner: Parsa).

Reads the scored reproduction runs (``scores.json`` in each E0 run folder) and writes Markdown
tables (counts and ids only, never question text or model output) to
``notes/parsa/p2-04-task1-tables.md``. Issue #23 asks for: our accuracy and success rate next to
the official ones, the gap explained, a breakdown by domain and ID vs OOD, and error types from
about 30 wrong answers.

Grading follows upstream exactly, so these tables and ``get_score.py`` count the same answers:

* the letter is the first ``<answer>`` tag, letters and spaces only, upper case
  (``eval/utils.py`` ``extract_answer`` + ``compute_reward``); nothing left → no valid answer;
* an output that is exactly ``""`` or ``"null"`` is empty and never scored
  (``get_score.py`` lines 72–74, :func:`timeomni_t3.shared.stats.is_empty_output`);
* success rate = valid answers / answered questions, as ``get_score.py`` computes it (a missing
  answer is not in its file). ``acc_all`` counts every official question, missing ones included,
  so the denominator can't shrink silently.

Before a run is used, :func:`load_run` checks that it is the run it claims to be: ``run.json``
names the TimeOmni benchmark, the ``original`` condition, the expected model and split and the
config's ``max_model_len``; the official file matches revision ``a9ee07f`` (SHA-256); it has the
paper's number of Task 1 questions (200 ID, 899 OOD); every answer belongs to its original
question with the problem unchanged; and ``scores.json``'s own Task 1 summary agrees with its
items. A run without ``scores.json`` is not scored yet and is skipped.

Every answer falls in exactly one class: ``correct``, ``incorrect`` (valid, wrong letter),
``invalid_empty``, ``invalid_unextracted`` (no letter after cleaning) or ``missing``.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import read_scores
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem, TaskScore
from timeomni_t3.parsa.testset_analysis import PAPER_TEST_COUNTS
from timeomni_t3.shared import stats

TASK = "scenario_understanding"
SCORES_FILE = "scores.json"

CLASSES = ("correct", "incorrect", "invalid_empty", "invalid_unextracted", "missing")
VALID = ("correct", "incorrect")

# upstream eval/utils.py: extract_answer (line 26) and the letters-only cleaning (line 50)
_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_NOT_LETTERS = re.compile(r"[^a-zA-Z\s]")


def extract_letter(pred_rat: str) -> str | None:
    """The answer upstream grades: first tag, letters and spaces only, upper case; None if none."""
    m = _ANSWER.search(pred_rat)
    if m is None:
        return None
    content = _NOT_LETTERS.sub("", m.group(1).strip())
    return content.strip().upper() or None


def classify(item: ScoredItem | None) -> str:
    if item is None:
        return "missing"
    if not item.is_valid:
        return "invalid_empty" if stats.is_empty_output(item.pred_rat) else "invalid_unextracted"
    return "correct" if item.reward == 1.0 else "incorrect"


def disagrees_with_reward(item: ScoredItem) -> bool:
    """True if ``scores.json``'s reward differs from the letter read here (expected: never)."""
    if stats.is_empty_output(item.pred_rat):  # upstream: reward 0, invalid, never graded
        return item.is_valid or item.reward != 0.0
    letter = extract_letter(item.pred_rat)
    valid = letter is not None
    correct = valid and letter == item.response.strip().upper()
    return item.is_valid != valid or (item.reward == 1.0) != correct


def summarise(classes: Iterable[str]) -> dict[str, Any]:
    """Counts per class plus the three rates in percent (None when undefined)."""
    c = Counter(classes)
    unknown = set(c) - set(CLASSES)
    if unknown:
        raise ValueError(f"unknown answer classes: {sorted(unknown)}")
    n = sum(c.values())
    answered = n - c["missing"]
    valid = c["correct"] + c["incorrect"]
    return {
        "n": n,
        "answered": answered,
        "valid": valid,
        **{k: c[k] for k in CLASSES},
        "acc_valid": 100 * c["correct"] / valid if valid else None,
        "acc_all": 100 * c["correct"] / n if n else None,
        "success_rate": 100 * valid / answered if answered else None,
    }


def cell(text: str) -> str:
    """Text made safe for one Markdown table cell that is printed inside a code span."""
    text = re.sub(r"\s*[\r\n]+\s*", " ", text)
    return text.replace("`", "'").replace("|", "\\|")


class AnalysisError(ValueError):
    """A run folder that can't be analysed as it is."""


@dataclass(frozen=True)
class Answer:
    """One official Task 1 question and what the run did with it."""

    question: Question
    item: ScoredItem | None  # None: missing
    cls: str

    @property
    def letter(self) -> str | None:
        return None if self.item is None else extract_letter(self.item.pred_rat)


@dataclass(frozen=True)
class Run:
    model: str
    split: str
    settings: RunSettings
    answers: tuple[Answer, ...]  # one per official Task 1 question, in file order
    disagreements: int  # answers whose reward in scores.json differs from the letter read here


def load_run(
    cfg: ExperimentConfig, split: str, model: str, *, allow_missing: bool = False
) -> Run | None:
    """The checked Task 1 answers of one scored run; None if it has no ``scores.json`` yet."""
    scores = run_path(cfg, split, model) / SCORES_FILE
    if not scores.is_file():
        return None
    settings = stats.read_run(scores)
    expected = {"benchmark": "timeomni", "condition": "original", "split": split, "model": model}
    wrong = {k: getattr(settings, k) for k, v in expected.items() if getattr(settings, k) != v}
    if wrong:
        raise AnalysisError(f"{scores}: run.json says {wrong}, expected {expected}")
    limit = settings.inference.get("max_model_len")
    if limit != cfg.inference.max_model_len:
        raise AnalysisError(
            f"{scores}: run used max_model_len {limit}, the config says "
            f"{cfg.inference.max_model_len}"
        )
    _, _, originals = stats.load_originals(cfg, settings)  # checks the SHA-256
    questions = [q for q in originals.values() if q.task_type == TASK]
    n_expected = PAPER_TEST_COUNTS[(TASK, split)]
    if len(questions) != n_expected:
        raise AnalysisError(
            f"{split}: {len(questions)} Task 1 questions, expected {n_expected} (paper Table 3)"
        )
    summary, items = read_scores(scores)
    task_items = [x for x in items if x.task_type == TASK]
    stats.check_against_originals(task_items, originals, side=str(scores), unchanged_problem=True)
    _check_summary(summary.get(TASK), task_items, scores)
    by_id = {x.question_id: x for x in task_items}
    answers = tuple(
        Answer(q, by_id.get(q.question_id), classify(by_id.get(q.question_id))) for q in questions
    )
    n_missing = sum(a.cls == "missing" for a in answers)
    if n_missing and not allow_missing:
        raise AnalysisError(
            f"{scores}: {n_missing} of {len(questions)} Task 1 questions have no scored answer "
            "(pass --allow-missing to count them as missing)"
        )
    return Run(model, split, settings, answers, sum(map(disagrees_with_reward, task_items)))


def _check_summary(s: TaskScore | None, items: Sequence[ScoredItem], path: Path) -> None:
    """``scores.json``'s own Task 1 line must agree with its items."""
    if s is None:
        raise AnalysisError(f"{path}: scores.json has no {TASK} summary")
    n, valid = len(items), [x for x in items if x.is_valid]
    valid_score = sum(x.reward for x in valid) / len(valid) if valid else 0.0
    ok = (
        s.total_samples == n
        and s.valid_samples == len(valid)
        and math.isclose(s.success_rate, len(valid) / n if n else 0.0, abs_tol=1e-9)
        and math.isclose(s.valid_score, valid_score, abs_tol=1e-9)
    )
    if not ok:
        raise AnalysisError(f"{path}: the {TASK} summary in scores.json disagrees with its items")
