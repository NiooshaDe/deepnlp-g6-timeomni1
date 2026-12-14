"""Checks every Extension A / B transform must pass, whoever wrote it.

A transform (``remove_numbers``, ``remove_context``, ``shuffle_order``) has the signature::

    def transform(questions: list[Question], *, level: str, seed: int, cfg: ExperimentConfig
                  ) -> tuple[list[Question], dict[str, int]]

It returns the modified questions and the number of **dropped** questions per named reason
(e.g. ``{"parser_issue:no_series": 3}``). ``t3-transform`` then calls :func:`check_transform`, so a
transform can never change the gold answer, the task, the system prompt or the ids by
accident, and every drop is counted.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.schema import Question

Transform = Callable[..., tuple[list[Question], dict[str, int]]]

_KEPT_FIELDS = ("response", "task_type", "domain", "system", "source_category")


class TransformError(ValueError):
    pass


def check_transform(
    before: list[Question], after: list[Question], drops: Mapping[str, int]
) -> dict[str, int]:
    """Validate a transform's output; return counts ``{"changed", "unchanged", "dropped"}``.

    Rules: ids are a subset of the input ids, in the same order; every missing question is
    counted in ``drops``; only ``problem`` may differ.
    """
    by_id = {q.question_id: q for q in before}
    order = {q.question_id: i for i, q in enumerate(before)}
    if len({q.question_id for q in after}) != len(after):
        raise TransformError("transform output has duplicate question ids")
    unknown = [q.question_id for q in after if q.question_id not in by_id]
    if unknown:
        raise TransformError(f"transform invented question ids: {unknown[:5]}")
    positions = [order[q.question_id] for q in after]
    if positions != sorted(positions):
        raise TransformError("transform changed the question order")
    if any(v < 0 for v in drops.values()):
        raise TransformError(f"negative drop counts: {dict(drops)}")
    missing = len(before) - len(after)
    if missing != sum(drops.values()):
        raise TransformError(
            f"{missing} question(s) missing but drop reasons count {sum(drops.values())}: "
            f"{dict(drops)}. Every dropped question needs a named reason."
        )
    changed = 0
    for q in after:
        orig = by_id[q.question_id]
        for f in _KEPT_FIELDS:
            if getattr(q, f) != getattr(orig, f):
                raise TransformError(f"{q.question_id}: transform changed {f!r}")
        changed += q.problem != orig.problem
    return {"changed": changed, "unchanged": len(after) - changed, "dropped": missing}


def run_transform(
    fn: Transform, questions: list[Question], cfg: ExperimentConfig
) -> tuple[list[Question], dict[str, int], dict[str, int]]:
    """Call a transform with the config's level / seed and check its output."""
    out, drops = fn(questions, level=cfg.condition.level, seed=cfg.condition.seed, cfg=cfg)
    counts = check_transform(questions, out, drops)
    return out, dict(drops), counts
