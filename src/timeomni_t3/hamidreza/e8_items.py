"""E8 converter parts that do not depend on the benchmark (P4-05).

A benchmark-specific reader only has to yield :class:`Item` records. This module turns them into
TimeOmni questions and checks the finished files:

* :func:`to_questions` writes each item as a :class:`Question` and rejects, with a named and
  counted reason, every item the shared parser would not read back exactly as written;
* :func:`check_conversion` checks the sample, the few-shot prompts and the pool together before
  they are written.

Everything else comes from the TSRBench converter (:mod:`timeomni_t3.parsa.tsrbench`):
``format_series``, ``split_pool``, ``stratified_sample``, ``pick_examples``, ``few_shot_problem``,
``prompt_tokens``. ``split_pool`` separates shared series within a category only;
:func:`check_conversion` refuses a series that is in the pool and the sample across categories.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from string import ascii_uppercase

from timeomni_t3.common.schema import Question
from timeomni_t3.parsa.tsrbench import (
    SYSTEM_PROMPT,
    TASK_TYPE,
    TokenCounter,
    format_series,
    prompt_tokens,
)
from timeomni_t3.shared.problem_parser import parse_problem

DROP_REASONS: dict[str, str] = {
    "no_series": "no series, or an empty one",
    "non_finite_value": "a series value is NaN or infinite",
    "missing_text": "the question, an option or the category is blank",
    "bad_options": "fewer than 2 or more than 26 options",
    "gold_not_an_option": "the gold index is not one of the options",
    "identical_options": "two or more options have the same text",
    "parser_mismatch": "the shared parser does not read back the series and options as written",
}


class Rejected(ValueError):
    """An item that can't be converted; ``reason`` is a key of :data:`DROP_REASONS`."""

    def __init__(self, question_id: str, reason: str) -> None:
        super().__init__(f"{question_id}: {DROP_REASONS[reason]}")
        self.reason = reason


@dataclass(frozen=True)
class Item:
    """One multiple-choice question of any benchmark, before it is written as text."""

    question_id: str
    series: Sequence[tuple[str, Sequence[float]]]  # (label, values), e.g. ("Time series", […])
    question: str
    options: Sequence[str]
    gold: int  # index into ``options``
    category: str
    domain: str
    context: str = ""
    decimals: int | None = None  # fixed precision of the series; None = format_series decides


def to_question(item: Item) -> Question:
    """Write ``item`` in TimeOmni's layout, or raise :class:`Rejected`."""

    def reject_if(bad: bool, reason: str) -> None:
        if bad:
            raise Rejected(item.question_id, reason)

    options = [o.strip() for o in item.options]
    reject_if(not item.series or any(not len(v) for _, v in item.series), "no_series")
    reject_if(not all(math.isfinite(x) for _, v in item.series for x in v), "non_finite_value")
    reject_if(not all([item.question.strip(), item.category.strip(), *options]), "missing_text")
    reject_if(not 2 <= len(options) <= len(ascii_uppercase), "bad_options")
    reject_if(not 0 <= item.gold < len(options), "gold_not_an_option")
    reject_if(len(set(options)) != len(options), "identical_options")

    written = [format_series(values, item.decimals) for _, values in item.series]
    lettered = dict(zip(ascii_uppercase, options, strict=False))
    lines = [f"{label}: {text}" for (label, _), text in zip(item.series, written, strict=True)]
    if item.context.strip():
        lines.append(f"Context: {item.context.strip()}")
    lines += [item.question.strip(), "Options:", *(f"{k}. {v}" for k, v in lettered.items())]
    q = Question(
        question_id=item.question_id,
        problem="\n".join(lines),
        response=ascii_uppercase[item.gold],
        task_type=TASK_TYPE,
        domain=item.domain,
        system=SYSTEM_PROMPT,
        source_category=item.category,
    )
    parsed = parse_problem(q)  # equal text also rules out remove-the-numbers' BLOCKING_ISSUES
    same = [q.problem[s.start : s.end] for s in parsed.series] == written and {
        k: v.strip() for k, v in parsed.options.items()
    } == lettered
    reject_if(not same, "parser_mismatch")
    return q


def to_questions(items: Iterable[Item]) -> tuple[list[Question], dict[str, Counter[str]]]:
    """All questions, and the rejected items as reason → per-category counts."""
    questions: list[Question] = []
    drops: dict[str, Counter[str]] = defaultdict(Counter)
    seen: set[str] = set()
    for item in items:
        if item.question_id in seen:
            raise ValueError(f"duplicate question_id {item.question_id!r}")
        seen.add(item.question_id)
        try:
            questions.append(to_question(item))
        except Rejected as e:
            drops[e.reason][item.category] += 1
    return questions, dict(drops)


def _series(q: Question) -> set[tuple[str, ...]]:
    return {s.items for s in parse_problem(q).series}


def check_conversion(
    sample: Sequence[Question],
    few_shot: Sequence[Question],
    pool: Sequence[Question],
    *,
    k: int,
    count: TokenCounter,
    limit: int,
) -> None:
    """Raise one ``ValueError`` that lists every problem of the finished files.

    ``limit`` is the longest prompt allowed in tokens (``max_model_len`` minus the answer room).
    The few-shot file must hold the same questions as the sample, in the same order, so that the
    two conditions stay paired.
    """
    problems: list[str] = []
    ids = [q.question_id for q in sample]
    if not ids:
        problems.append("the sample is empty")
    problems += [f"{i}: more than once in the sample" for i, n in Counter(ids).items() if n > 1]
    if [q.question_id for q in few_shot] != ids:
        problems.append("the few-shot file does not hold the sample's questions in the same order")

    pool_ids = {q.question_id for q in pool}
    pool_series = {s for q in pool for s in _series(q)}
    for q in sample:
        if q.question_id in pool_ids:
            problems.append(f"{q.question_id}: also in the few-shot pool")
        elif _series(q) & pool_series:
            problems.append(f"{q.question_id}: shares a series with the few-shot pool")
        if q.response not in parse_problem(q).options:
            problems.append(f"{q.question_id}: gold {q.response!r} is not an option")

    solved = {f"{q.problem}\nCorrect answer: {q.response}\n" for q in pool}
    original = {q.question_id: q for q in sample}
    for fs in few_shot:
        q0 = original.get(fs.question_id)
        if q0 is None:
            continue  # reported above
        if fs.model_copy(update={"problem": q0.problem}) != q0:
            problems.append(f"{fs.question_id}: few-shot changes more than the problem text")
        if not fs.problem.endswith(q0.problem):
            problems.append(f"{fs.question_id}: few-shot prompt does not end with the question")
            continue
        examples = fs.problem.removesuffix(q0.problem)
        n = sum(s in examples for s in solved)
        if n != k or examples.count("\nCorrect answer: ") != k:
            problems.append(f"{fs.question_id}: {n} examples from the pool, expected {k}")
    for name, questions in (("zero-shot", sample), ("few-shot", few_shot)):
        for q in questions:
            tokens = prompt_tokens(q, count)
            if tokens > limit:
                problems.append(f"{q.question_id}: {name} prompt has {tokens} tokens > {limit}")
    if problems:
        shown = "\n".join(problems[:20])
        more = f"\n… and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise ValueError(f"{len(problems)} problem(s) in the conversion:\n{shown}{more}")
