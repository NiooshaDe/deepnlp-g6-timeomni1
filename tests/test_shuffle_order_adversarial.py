"""Adversarial and randomized property tests for the shuffle-the-time-order transform."""

import random
import re
from collections import Counter

import pytest

from timeomni_t3.common.schema import Question
from timeomni_t3.hamidreza.shuffle_order import LEVELS, permutation, shuffle_question
from timeomni_t3.shared.problem_parser import parse_problem

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"
OPTIONS = (
    "\n\n\nOptions:\nA. AAA1 and BBB2 are not causal.\nB. BBB2 is the cause and AAA1 is the "
    "effect.\nC. AAA1 is the cause and BBB2 is the effect.\n"
)


def _value(rng: random.Random) -> str:
    """A number as text, including the awkward cases: zero, negatives, trailing zeros."""
    kind = rng.randrange(6)
    if kind == 0:
        return rng.choice(["0", "0.0", "-0.0", "0.10", "1.50"])
    if kind == 1:
        return str(rng.randint(-50, 50))
    return f"{rng.uniform(-1000, 1000):.{rng.randint(0, 4)}f}"


def _causality(a: list[str], b: list[str], context: str = "") -> str:
    return (
        f"{context}The time series of AAA1 is: [{', '.join(a)}], The time series of BBB2 is "
        f"[{', '.join(b)}]. Please identify the causal relationships between the two stations?"
        + OPTIONS
    )


def _q(problem: str, qid: str = "7", task: str = "causality_discovery") -> Question:
    return Question(question_id=qid, problem=problem, response="C", task_type=task, system=SYSTEM)


def _items(q: Question) -> list[tuple[str, ...]]:
    return [tuple(s.items) for s in parse_problem(q).series]


def _outside(q: Question) -> str:
    p = parse_problem(q)
    text, out, pos = p.text, [], 0
    for s in p.series:
        out.append(text[pos : s.start])
        pos = s.end
    return "".join(out) + text[pos:]


@pytest.mark.parametrize("level", sorted(LEVELS))
def test_randomized_invariants(level):
    """Over many random two-series questions (odd/even, short, repeated and constant values):
    each series keeps its values as text, the two series keep their time-step pairs (``same``),
    all text outside the series is unchanged, and at most ``int(n * share)`` positions move."""
    rng = random.Random(f"adversarial:{level}")
    for case in range(300):
        n = rng.randint(1, 41)
        pool = [_value(rng) for _ in range(rng.randint(1, n))]  # small pool => repeated values
        a = [rng.choice(pool) for _ in range(n)]
        b = [rng.choice(pool) for _ in range(n)] if case % 7 else ["5"] * n  # some constant
        q = _q(_causality(a, b))
        out = shuffle_question(q, share=LEVELS[level], mode="same", seed=case)
        assert not isinstance(out, str), out
        (a2, b2), (a1, b1) = _items(out), _items(q)
        assert Counter(a2) == Counter(a1) and Counter(b2) == Counter(b1)
        assert Counter(zip(a2, b2, strict=True)) == Counter(zip(a1, b1, strict=True))
        assert _outside(out) == _outside(q)
        assert out.model_dump(exclude={"problem"}) == q.model_dump(exclude={"problem"})
        moved = sum(
            x != y for x, y in zip(zip(a1, b1, strict=True), zip(a2, b2, strict=True), strict=True)
        )
        assert moved <= int(n * LEVELS[level])


def test_problem_text_enters_the_seed():
    """Same id and same series but a different problem text (an ID and an OOD question with the
    same id) must get a different permutation; an identical question must get the same one."""
    a = [str(i) for i in range(1, 31)]
    b = [str(100 + i) for i in range(1, 31)]
    q_id = _q(_causality(a, b, "Split one. "))
    q_ood = _q(_causality(a, b, "Split two. "))
    same_id = shuffle_question(q_id, share=1.0, mode="same", seed=42)
    other = shuffle_question(q_ood, share=1.0, mode="same", seed=42)
    again = shuffle_question(q_id.model_copy(), share=1.0, mode="same", seed=42)
    assert isinstance(same_id, Question) and isinstance(other, Question)
    assert _items(same_id) != _items(other)
    assert _items(same_id) == _items(again)


def test_permutation_bounds():
    """Edge lengths: 0 and 1 give the identity; ``p100`` touches every position's slot."""
    rng = random.Random(0)
    assert permutation(0, 1.0, rng) == []
    assert permutation(1, 1.0, rng) == [0]
    assert permutation(1, 0.5, rng) == [0]
    for n in range(2, 30):
        order = permutation(n, 0.5, random.Random(n))
        assert sorted(order) == list(range(n))
        assert sum(i != o for i, o in enumerate(order)) <= n // 2


def test_number_text_is_kept_exactly():
    """Values are moved as text: ``0.10``, ``-0.0`` and ``1.50`` are not re-formatted."""
    a = ["0.10", "-0.0", "1.50", "2", "3.000", "-7"]
    q = _q(_causality(a, list(reversed(a))))
    out = shuffle_question(q, share=1.0, mode="same", seed=1)
    assert isinstance(out, Question)
    assert sorted(re.findall(r"-?\d+(?:\.\d+)?", parse_problem(out).text)) == sorted(
        re.findall(r"-?\d+(?:\.\d+)?", q.problem)
    )
