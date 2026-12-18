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

Every answer falls in exactly one class: ``correct``, ``incorrect`` (valid, wrong letter),
``invalid_empty``, ``invalid_unextracted`` (no letter after cleaning) or ``missing``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from timeomni_t3.common.schema import ScoredItem
from timeomni_t3.shared import stats

TASK = "scenario_understanding"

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
