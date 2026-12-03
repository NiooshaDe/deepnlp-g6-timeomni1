"""Extension A / B: remove the numbers.  **Stub – owner: Parsa (P2-02, due ~15 Dec).**

Question: does the model even look at the series, or does the wording give the answer away?
Tasks 1, 2 and 4 only (forecasting without numbers is meaningless; the config refuses
``event_aware_forecasting`` for this condition). Everyone reuses this transform for the
"remove the numbers" condition of their Extension B benchmark, so it must work on the official
JSON and on converted benchmark JSON alike.

Levels (``condition.level``):

* ``half`` – keep only the first half of each series' values;
* ``none`` – replace each series with :data:`OMITTED`.

To implement :func:`transform`:

1. Write a one-sentence hypothesis in ``notes/parsa/``.
2. Use :func:`timeomni_t3.shared.problem_parser.parse_problem` to find every series.
3. Rebuild ``problem`` with the series cut or replaced; nothing else changes (ids, options,
   gold answer, system prompt: :func:`timeomni_t3.common.transforms.check_transform` enforces
   it).
4. Return ``(questions, drops)``, with a named reason for every question you cannot transform.
5. Check 5 original vs modified questions by eye; 20-question test run
   (``t3-infer --set inference.limit=20``); document usage in the README.

Run: ``t3-transform --config configs/e2_no_numbers.yaml``. Output:
:func:`timeomni_t3.common.paths.transformed_question_path`.

Tests to add: ``tests/test_remove_numbers.py`` (both levels, multi-series question, a
question with no series is dropped with a reason).
"""

from __future__ import annotations

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.schema import Question

OMITTED = "[series omitted]"


def transform(
    questions: list[Question], *, level: str, seed: int, cfg: ExperimentConfig
) -> tuple[list[Question], dict[str, int]]:
    """Steps 2–4: return modified questions and drop counts by reason."""
    raise NotImplementedError("remove-the-numbers transform not implemented yet (Parsa)")
