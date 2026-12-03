"""Extension A: shuffle the time order.  **Stub – owner: Hamidreza (P4-02 / P4-03).**

Question: does the model use *when* things happen, or only *which* values appear (min, max,
average)?

Levels (``condition.level``): ``p50`` – reorder 50 % of the positions in each series;
``p100`` – reorder all of them. Two seeds per level (``--set condition.seed=43``) show the
result isn't luck.

To implement :func:`transform`:

1. Look at 10–20 questions of every task; write a one-sentence hypothesis in
   ``notes/hamidreza/``.
2. Find every series with :func:`timeomni_t3.shared.problem_parser.parse_problem`.
3. Permute the chosen positions with ``random.Random(seed)``; write values back in the same
   number format. Multi-series questions (Causality): ``condition.shuffle_mode`` = ``same``
   (one permutation for all series) or ``independent``; write the choice and why in the notes.
4. Forecasting (Task 3): only the input series is shuffled; the gold future is unchanged.
5. Return ``(questions, drops)``; :func:`timeomni_t3.common.transforms.check_transform`
   checks that only ``problem`` changed. Check 5 questions per task by eye; 20-question test
   run.

Run: ``t3-transform --config configs/e4_shuffle_order.yaml [--set condition.level=p100]``.

Tests to add: ``tests/test_shuffle_order.py`` (the multiset of values is unchanged, ``p50``
moves about half the positions, same seed ⇒ same output).
"""

from __future__ import annotations

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.schema import Question


def transform(
    questions: list[Question], *, level: str, seed: int, cfg: ExperimentConfig
) -> tuple[list[Question], dict[str, int]]:
    """Steps 2–5: return modified questions and drop counts by reason."""
    raise NotImplementedError("shuffle-the-time-order transform not implemented yet (Hamidreza)")
