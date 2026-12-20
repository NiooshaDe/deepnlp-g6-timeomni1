"""How the official scorer reads a multiple-choice answer, and what it lets through.

Upstream ``eval/utils.py`` takes the text between ``<answer>`` and ``</answer>``, removes
everything that is not a letter or a space, and compares the rest with the gold letter. Any
non-empty rest counts as a **valid** answer, so ``Option B``, ``Answer: B`` or ``B) rising``
are valid and wrong. The success rate does not show them. :func:`not_single_letter` counts
them, so every row of the results table can report how many valid answers were lost to the
format and not to the content.

This module only reads answers. Scoring stays with upstream ``get_score.py``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from timeomni_t3.common.schema import CHOICE_TASKS, ScoredItem

# The same two steps as upstream eval/utils.py: extract_answer, then letters and spaces only.
_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_NOT_LETTERS = re.compile(r"[^a-zA-Z\s]")


def choice_answer(pred_rat: str) -> str | None:
    """The answer text the official scorer compares with the gold letter (upper case, without
    surrounding spaces), or None if there is no ``<answer>…</answer>``."""
    m = _ANSWER.search(pred_rat)
    if not m:
        return None
    return _NOT_LETTERS.sub("", m.group(1).strip()).strip().upper()


def is_single_letter(pred_rat: str) -> bool:
    answer = choice_answer(pred_rat)
    return answer is not None and len(answer) == 1


def not_single_letter(items: Iterable[ScoredItem]) -> Counter[str]:
    """Per choice task: valid answers (``is_valid`` from ``get_score.py``) that are not one
    letter. Forecasting answers are series, so that task is never counted."""
    counts: Counter[str] = Counter()
    for item in items:
        if item.task_type in CHOICE_TASKS and item.is_valid and not is_single_letter(item.pred_rat):
            counts[item.task_type] += 1
    return counts
