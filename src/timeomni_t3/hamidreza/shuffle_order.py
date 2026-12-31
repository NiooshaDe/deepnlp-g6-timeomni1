"""Extension A: shuffle the time order.  **Owner: Hamidreza (P4-02 / P4-03).**

Question: does the model use *when* things happen, or only *which* values appear (min, max,
average)?

Levels (``condition.level``):

* ``p50`` – ``n // 2`` positions of each series, chosen at random, swap their values in a
  random order; the other positions keep their values;
* ``p100`` – all positions are permuted at random.

A permutation only reorders values, so each series keeps its multiset of values (mean, range,
spread) and every value keeps its original text (``0.10`` stays ``0.10``). Everything else in
``problem`` stays byte for byte: context, dates, events, stated lengths, question and options.
For forecasting (Task 3) only the input series is shuffled; the gold future is ``response``,
which no transform changes.

Multi-series questions (Causality), ``condition.shuffle_mode``:

* ``same`` (the E4 mode) – one permutation for all series of a question: the values of one
  time step stay together, so only the time order is lost;
* ``independent`` – each series gets its own permutation, which also breaks the alignment
  between series. :func:`shuffle_question` supports it, but :func:`transform` refuses it:
  the shared file and run names (:mod:`timeomni_t3.common.paths`) do not contain
  ``shuffle_mode``, so an ``independent`` run would overwrite the ``same`` files and results.
  It stays disabled until the team agrees how to name it.

Questions with one series get the same output in both modes. The reasons for the default are in
``notes/hamidreza/e4-shuffle-order.md``.

Which lists are shuffled (structure check, :func:`check_structure`): E4 uses the official
TimeOmni-1 test set only, so every question must have exactly the series its task template
expects, at the expected places, and nothing that looks like another number list:

* **Expected series** (:data:`SERIES_SLOTS`): scenario 1 (after ``The input series is:``),
  causality 2 (``The time series of X is: [...], The time series of Y is [...].``), decision 1
  (``... consumption from A to B is [...].``), forecasting 1 (the history in the official
  template, below). Fewer lists → ``expected_series_missing``; more → ``unexpected_series``;
  the right number in other places → ``unsupported_template``.
* **Number grammar:** series hold plain numbers only (the shared parser's scope: integers,
  decimals, negatives). A bracketed list outside the options where some item is a number in a
  wider grammar (exponent, ``+`` sign, ``nan``, ``inf``) but not every item is a plain number
  is rejected: ``non_finite_value`` if an item is ``nan`` / ``inf``, else
  ``unsupported_number_format``. So a list is never shuffled in part, and a question is never
  shuffled with one of its series left out.
* **Harmless brackets** whose items are not numbers (``[station 42]``, ``[01:00–02:00]``) are
  context and stay byte for byte. Option text is never inspected or changed.
* **Stated lengths** (``The input length is:N``…) must equal every series length.

Forecasting (Task 3): the history series is identified positively, from the three official
templates (taxi pickups, taxi dropoffs, electricity load; all 894 forecasting questions of the
test set use one of them)::

    Over the past N hours (from A to B), the total number of taxi pickups per hour was (it is
    the cumulative number of pickups in the preceding one-hour window):
    [v1, …, vN]

    During this time, …

Only N and the two timestamps vary (``2015-05-17 12:00:00`` for taxi, ``2016/6/3 12:00`` for
electricity); every other character of the header is fixed (:data:`_FORECAST_HEADERS`). The
header must be the whole text before the series, the series must be followed by a blank line
and ``During this time,``, and it must hold N values.

All 4,054 questions of the official test set pass these checks (no drop at either level or
seed). **E4 needs zero drops** (:data:`ALLOW_DROPS`): :func:`transform` raises
:class:`~timeomni_t3.common.transforms.TransformError`, listing each rejected id and reason,
instead of returning a smaller file. Excluding questions would need a team decision and a
recorded exclusion policy, which the project does not have yet.

Randomness: each question uses its own ``random.Random`` seeded with ``condition.seed``, the
question id and a hash of the original ``problem``. The output does not depend on the order or
subset of the input, and a question that appears in both the ID and OOD files with the same id
gets a different permutation unless its text is identical. Different seeds give different
permutations in general, but a short series can, by chance, get the same one.

Run: ``t3-transform --config configs/e4_shuffle_order.yaml`` (``--set condition.level=p100``,
``--set condition.seed=43``). Output:
:func:`timeomni_t3.common.paths.transformed_question_path`.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter

from timeomni_t3.common.config import ConfigError, ExperimentConfig
from timeomni_t3.common.schema import FORECAST_TASK, Question
from timeomni_t3.common.transforms import TransformError
from timeomni_t3.shared.problem_parser import ParsedProblem, parse_problem

LEVELS: dict[str, float] = {"p50": 0.5, "p100": 1.0}
"""Share of the positions of each series that are permuted."""

DROP_REASONS: dict[str, str] = {
    "non_finite_value": "a number list outside the options holds nan or inf",
    "unsupported_number_format": (
        "a bracketed list outside the options mixes plain numbers with items the parser does "
        "not read (exponent, '+' sign, empty item, …)"
    ),
    "expected_series_missing": "fewer number lists than the task template has series",
    "unexpected_series": "more number lists than the task template has series",
    "unsupported_template": "the series are not at the places of the official task template",
    "irregular_series_format": "a series' separators are not all the same",
    "length_mismatch": "a stated length differs from a series length",
    "series_lengths_differ": "shuffle_mode 'same' needs series of equal length",
    "forecast_unsupported_format": "forecasting: not one of the official history templates",
    "forecast_length_mismatch": "forecasting: the history does not hold the stated N hours",
}

ALLOW_DROPS = False
"""E4 protocol: every question must be transformed; any rejection stops the transform."""

ENABLED_MODES = ("same",)
"""Modes :func:`transform` runs; see the module docstring for why ``independent`` is off."""

_NAME = r"[^\[\]\n]+"
SERIES_SLOTS: dict[str, tuple[tuple[re.Pattern[str], re.Pattern[str]], ...]] = {
    "scenario_understanding": (
        (re.compile(r"The input series is: ?\Z"), re.compile(r"\.(?=\s|\Z)")),
    ),
    "causality_discovery": (
        (
            re.compile(rf"The time series of {_NAME} is:? \Z"),
            re.compile(r"[,.] The time series of "),
        ),
        (
            re.compile(rf"\][,.] The time series of {_NAME} is:? \Z"),
            re.compile(r"\.(?=\s|\Z)"),
        ),
    ),
    "decision_making": (
        (
            re.compile(rf"consumption from {_NAME} to {_NAME} is \Z"),
            re.compile(r"\.(?=\s|\Z)"),
        ),
    ),
    FORECAST_TASK: ((re.compile(r"\Z"), re.compile(r"")),),  # place: :func:`forecast_problem`
}
"""Per task, one (text right before, text right after) pattern pair per expected series."""

_BRACKETS = re.compile(r"\[([^\[\]]*)\]")
_PLAIN = re.compile(r"-?\d+(?:\.\d+)?")
_NON_FINITE = re.compile(r"[+-]?(?:nan|inf|infinity)", re.I)
_WIDE_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_TEMPLATE_ISSUES = ("options_not_found", "options_not_consecutive", "question_not_found")
_TAXI_TIME = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"  # 2015-05-17 12:00:00
_LOAD_TIME = r"\d{4}/\d{1,2}/\d{1,2} \d{1,2}:\d{2}"  # 2016/6/3 12:00
_FORECAST_HEADERS: tuple[tuple[str, str], ...] = (
    (
        _TAXI_TIME,
        (
            "the total number of taxi pickups per hour was (it is the cumulative number of pickups "
            "in the preceding one-hour window):"
        ),
    ),
    (
        _TAXI_TIME,
        (
            "the total number of taxi dropoffs per hour was (it is the cumulative number of "
            "dropoffs in the preceding one-hour window):"
        ),
    ),
    (
        _LOAD_TIME,
        (
            "the total electricity load per hour was (it is the cumulative number of load in the "
            "preceding one-hour window):"
        ),
    ),
)
"""The official forecasting headers: timestamp format and fixed text after the dates."""
_FORECAST_HEADER = re.compile(
    "|".join(
        rf"Over the past (?P<n{i}>\d+) hours \(from {t} to {t}\), {re.escape(body)}\n"
        for i, (t, body) in enumerate(_FORECAST_HEADERS)
    )
)
_FORECAST_AFTER = "\n\nDuring this time, "


def question_rng(seed: int, question: Question) -> random.Random:
    """The random generator for one question (independent of the other questions)."""
    digest = hashlib.sha256(question.problem.encode("utf-8")).hexdigest()
    return random.Random(f"{seed}:{question.question_id}:{digest}")


def permutation(n: int, share: float, rng: random.Random) -> list[int]:
    """Return ``order`` such that position ``i`` takes the value from position ``order[i]``.

    ``int(n * share)`` positions are chosen at random and permuted among themselves; the other
    positions map to themselves.
    """
    chosen = sorted(rng.sample(range(n), int(n * share)))
    moved = chosen.copy()
    rng.shuffle(moved)
    order = list(range(n))
    for dst, src in zip(chosen, moved, strict=True):
        order[dst] = src
    return order


def forecast_problem(parsed: ParsedProblem) -> str | None:
    """Return why a forecasting question is not supported, or None if its only series is the
    history in the official template (see the module docstring)."""
    (s,) = parsed.series
    text = parsed.text
    header = _FORECAST_HEADER.fullmatch(text, 0, s.start)
    if header is None or not text.startswith(_FORECAST_AFTER, s.end):
        return "forecast_unsupported_format"
    stated = next(v for v in header.groupdict().values() if v is not None)
    if int(stated) != len(s.items):
        return "forecast_length_mismatch"
    return None


def number_format_problem(parsed: ParsedProblem) -> str | None:
    """Return a drop reason if a bracketed list outside the series and the options holds a
    number the parser does not read, next to other numbers (``[1e-5, 2]``, ``[NaN, Inf]``)."""
    for part in (*parsed.context, parsed.question):
        for m in _BRACKETS.finditer(part):
            items = [x.strip() for x in m.group(1).split(",")]
            if all(_PLAIN.fullmatch(x) for x in items):
                continue  # a series; the parser already took every such list
            if any(_NON_FINITE.fullmatch(x) for x in items):
                return "non_finite_value"
            if any(_WIDE_NUMBER.fullmatch(x) for x in items):
                return "unsupported_number_format"
    return None


def check_structure(question: Question, parsed: ParsedProblem) -> str | None:
    """Return why ``question`` cannot be shuffled safely, or None (see the module docstring)."""
    if reason := number_format_problem(parsed):
        return reason
    slots = SERIES_SLOTS.get(question.task_type, ())
    series, text = parsed.series, parsed.text
    if len(series) < len(slots):
        return "expected_series_missing"
    if len(series) > len(slots):
        return "unexpected_series"
    if question.task_type == FORECAST_TASK:
        if reason := forecast_problem(parsed):
            return reason
    elif any(
        not before.search(text, 0, s.start) or not after.match(text, s.end)
        for s, (before, after) in zip(series, slots, strict=True)
    ) or any(i in parsed.issues for i in _TEMPLATE_ISSUES):
        return "unsupported_template"
    for issue in ("irregular_series_format", "length_mismatch"):
        if issue in parsed.issues:
            return issue
    return None


def shuffle_question(question: Question, *, share: float, mode: str, seed: int) -> Question | str:
    """Return the shuffled question, or the drop reason (a key of :data:`DROP_REASONS`)."""
    parsed = parse_problem(question)
    if reason := check_structure(question, parsed):
        return reason
    series = parsed.series
    lengths = {len(s.items) for s in series}
    if mode == "same" and len(lengths) > 1:
        return "series_lengths_differ"
    rng = question_rng(seed, question)
    if mode == "same":
        orders = [permutation(lengths.pop(), share, rng)] * len(series)
    else:
        orders = [permutation(len(s.items), share, rng) for s in series]
    new = [s.format([s.items[i] for i in order]) for s, order in zip(series, orders, strict=True)]
    return question.model_copy(update={"problem": parsed.rebuild(series=new)})


def transform(
    questions: list[Question], *, level: str, seed: int, cfg: ExperimentConfig
) -> tuple[list[Question], dict[str, int]]:
    """Return the questions with their series shuffled at ``level`` and the drop counts per
    reason (always empty: a rejected question raises :class:`TransformError` while
    :data:`ALLOW_DROPS` is False)."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {list(LEVELS)}")
    mode = cfg.condition.shuffle_mode
    if mode not in ENABLED_MODES:
        raise ConfigError(
            f"condition.shuffle_mode={mode!r} is disabled: its files and results would have the "
            "same names as 'same' and overwrite them (see notes/hamidreza/e4-shuffle-order.md)"
        )
    out: list[Question] = []
    drops: Counter[str] = Counter()
    rejected: list[str] = []
    for q in questions:
        result = shuffle_question(q, share=LEVELS[level], mode=mode, seed=seed)
        if not isinstance(result, str):
            out.append(result)
            continue
        drops[result] += 1
        rejected.append(f"{q.question_id} ({result})")
    if rejected and not ALLOW_DROPS:
        shown = ", ".join(rejected[:20]) + (" …" if len(rejected) > 20 else "")
        raise TransformError(
            f"E4 needs every question transformed, but {len(rejected)} of {len(questions)} "
            f"were rejected: {shown}. This split's file is not written; see DROP_REASONS."
        )
    return out, dict(drops)
