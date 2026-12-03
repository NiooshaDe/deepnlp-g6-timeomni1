"""Extension A: remove the text context.  **Stub – owner: Erfaneh (P3-03 / P3-04).**

Question: does the model use the text description, or only the numbers?

Levels (``condition.level``): ``half`` – remove half of the context sentences; ``all`` –
remove all of them. Keep the series, the question and the options.

To implement :func:`transform`:

1. Look at 10–20 questions of every task; write a one-sentence hypothesis in
   ``notes/erfaneh/``.
2. Fill :data:`CONTEXT_RULES`: a clear rule, per task, for what counts as "context" (domain,
   units, events, prices). Task 3 (the event *is* the context) and Task 4 (prices may be in
   the text) need the most care.
3. Find sentences with :func:`timeomni_t3.shared.problem_parser.parse_problem`; for ``half``
   pick which sentences to remove with ``random.Random(seed)`` per question, so it is
   reproducible.
4. Return ``(questions, drops)``; :func:`timeomni_t3.common.transforms.check_transform`
   checks that only ``problem`` changed.
5. Check 5 original vs modified questions per task by eye; 20-question test run.

Run: ``t3-transform --config configs/e3_no_context.yaml [--set condition.level=all]``.

Tests to add: ``tests/test_remove_context.py`` (one fake question per task, both levels).
"""

from __future__ import annotations

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.schema import Question

CONTEXT_RULES: dict[str, str] = {}
"""Task name → what counts as context for that task (step 2). Edit here, in one place."""


def transform(
    questions: list[Question], *, level: str, seed: int, cfg: ExperimentConfig
) -> tuple[list[Question], dict[str, int]]:
    """Steps 3–4: return modified questions and drop counts by reason."""
    raise NotImplementedError("remove-the-context transform not implemented yet (Erfaneh)")
