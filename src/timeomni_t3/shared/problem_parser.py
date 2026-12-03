"""Find the parts of a question's ``problem`` text.  **Stub – owner: Parsa (P2-01).**

Every transform needs to know where the numbers, the context and the options are. This
parser is written once, during the test-set analysis, and reused by the remove-the-numbers
transform (and by anyone else who wants it).

Observed format (official test set): series are written inline as ``[v1, v2, …]`` lists
(several per question for Causality Discovery), surrounded by descriptive sentences (domain,
units, time range, events, prices), then the question and, for choice tasks, options
``A)``–``D)``. Look at 10–20 real questions per task before fixing the rules.

To implement :func:`parse_problem`:

1. Locate every ``[...]`` list of numbers; record its character span and values.
2. Split the remaining text into context sentences, the question and the options (choice
   tasks only).
3. Round-trip check: rebuilding the text from the parts must give back ``problem`` exactly.
4. Report questions the parser cannot handle with a named reason (count them; never drop
   them silently).

Tests to add: ``tests/test_problem_parser.py`` with one hand-written fake question per task.
"""

from __future__ import annotations

from dataclasses import dataclass

from timeomni_t3.common.schema import Question


@dataclass(frozen=True)
class SeriesSpan:
    """One inline series: ``problem[start:end] == "[v1, v2, …]"``."""

    start: int
    end: int
    values: tuple[float, ...]


@dataclass(frozen=True)
class ParsedProblem:
    series: tuple[SeriesSpan, ...]
    context: tuple[str, ...]
    question: str
    options: dict[str, str]


def parse_problem(question: Question) -> ParsedProblem:
    """Steps 1–3: split ``question.problem`` into series, context, question and options."""
    raise NotImplementedError("problem parser not implemented yet – see module docstring (Parsa)")
