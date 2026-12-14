"""Extension A / B: remove the numbers.  **Owner: Parsa (P2-02).**

Question: does the model even look at the series, or does the wording give the answer away?
Tasks 1, 2 and 4 only (forecasting without numbers is meaningless; the config refuses
``event_aware_forecasting`` for this condition). Everyone reuses this transform for the
"remove the numbers" condition of their Extension B benchmark, so it works on the official
JSON and on converted benchmark JSON alike, as long as series are written ``[v1, v2, …]``
outside the options (see :mod:`timeomni_t3.shared.problem_parser`).

Levels (``condition.level``):

* ``half`` – each series keeps its first ``max(1, n // 2)`` values, written exactly as before
  (same number text, same separator);
* ``none`` – each series is replaced with :data:`OMITTED`.

Everything else in ``problem`` stays byte for byte: context, question, options, and the
sentences that state the series length (``The input length is:N``…). Keeping those sentences is
option A of the open team decision of 7 Dec 2026 (notes/parsa/p2-01-testset-analysis.md): the
transform removes **values only**. If the team chooses to edit them too (option B), that is one
argument of :meth:`~timeomni_t3.shared.problem_parser.ParsedProblem.rebuild`
(``length_values=…``) in :func:`transform`.

Questions are dropped only with a named reason (:data:`DROP_REASONS`). A problem whose series
or options the shared parser cannot read safely (:data:`BLOCKING_ISSUES`, e.g.
``options_not_found`` when the options are not under an ``Options:`` line) is dropped as
``parser_issue:<issue>``, never transformed half-read: otherwise ``none`` could also remove
series inside unrecognised options. A problem without a series is ``parser_issue:no_series``.
The other parser issues don't touch what the transform reads or changes, so those questions are
transformed normally: ``question_not_found`` (no sentence ending in ``?``: 158 of the 350
TSRBench sample questions, all with correctly found series and options) and
``length_mismatch`` (option A keeps the length sentences anyway).
The transform is deterministic; ``seed`` is accepted for the common transform signature and
not used.

Run: ``t3-transform --config configs/e2_no_numbers.yaml`` (``--set condition.level=none`` for
the other level). Output: :func:`timeomni_t3.common.paths.transformed_question_path`.
"""

from __future__ import annotations

from collections import Counter

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.schema import FORECAST_TASK, Question
from timeomni_t3.shared.problem_parser import ISSUES, ParsedProblem, parse_problem

OMITTED = "[series omitted]"
LEVELS: tuple[str, ...] = ("half", "none")
BLOCKING_ISSUES: tuple[str, ...] = (
    "no_series",
    "options_not_found",
    "options_not_consecutive",
    "irregular_series_format",
)
"""Parser issues that make the transform unsafe: no series to cut, or series / options that
may be misread (keys of :data:`~timeomni_t3.shared.problem_parser.ISSUES`)."""
DROP_REASONS: dict[str, str] = {
    "forecasting_not_supported": "event-aware forecasting is not part of this condition",
    **{
        f"parser_issue:{k}": f"the parser could not read it safely: {ISSUES[k]}"
        for k in BLOCKING_ISSUES
    },
}
"""One reason per dropped question. With several blocking issues, the first one in
:data:`BLOCKING_ISSUES` is counted."""


def cut_series(parsed: ParsedProblem, level: str) -> list[str]:
    """New text for every series of ``parsed`` at ``level``."""
    if level == "half":
        return [s.format(s.items[: max(1, len(s.items) // 2)]) for s in parsed.series]
    if level == "none":
        return [OMITTED] * len(parsed.series)
    raise ValueError(f"unknown level {level!r}; expected one of {list(LEVELS)}")


def transform(
    questions: list[Question], *, level: str, seed: int, cfg: ExperimentConfig
) -> tuple[list[Question], dict[str, int]]:
    """Return the questions with their series cut (``half``) or removed (``none``), and the
    number of dropped questions per reason."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {list(LEVELS)}")
    out: list[Question] = []
    drops: Counter[str] = Counter()
    for q in questions:
        if q.task_type == FORECAST_TASK:
            drops["forecasting_not_supported"] += 1
            continue
        parsed = parse_problem(q)
        blocking = [i for i in BLOCKING_ISSUES if i in parsed.issues]
        if blocking:
            drops[f"parser_issue:{blocking[0]}"] += 1
            continue
        problem = parsed.rebuild(series=cut_series(parsed, level))
        out.append(q.model_copy(update={"problem": problem}))
    return out, dict(drops)
