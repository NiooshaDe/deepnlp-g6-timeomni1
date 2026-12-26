"""Extension A: remove the text context (E3).  **Owner: Erfaneh (P3-03 / P3-04).**

Question: does the model rely on descriptive text context, or only on the numerical series
and essential task structure?

Levels (``condition.level``):

* ``half`` – remove ``k = max(1, n // 2)`` of the question's ``n`` logical removable context
  units (floor rule), selected deterministically per question with
  ``random.Random(f"{seed}:{question.question_id}")``;
* ``all`` – remove all removable context units for that task.

Every transform applies pure character-span deletion with zero synthetic text rewriting and
asserts that removable spans are mutually disjoint and strictly disjoint from protected
structural spans (numerical series, station bindings, question text, answer options,
forecast horizon, battery specifications, pricing rates/windows, and Task 4's trailing
``Note:``).

Questions the shared parser cannot read safely (:data:`BLOCKING_ISSUES`) are dropped with
``parser_issue:<issue>`` (e.g. ``parser_issue:no_series``), matching
:mod:`timeomni_t3.shared.remove_numbers`. Questions that do not match their task's expected
template or contain no removable context units are dropped with a named reason from
:data:`DROP_REASONS`, never modified partially.

For downstream ``P3-04`` stratified analysis, :func:`plan_question` and :func:`plan_questions`
reconstruct the exact removed/kept unit names, effective removal proportion, and Task 3
event-presence category deterministically from the input questions and ``(level, seed)``
without modifying :class:`~timeomni_t3.common.schema.Question`.

Run: ``t3-transform --config configs/e3_no_context.yaml [--set condition.level=all]``.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.schema import Question
from timeomni_t3.shared.problem_parser import ISSUES, ParsedProblem, parse_problem

LEVELS: tuple[str, ...] = ("half", "all")

BLOCKING_ISSUES: tuple[str, ...] = (
    "no_series",
    "options_not_found",
    "options_not_consecutive",
    "irregular_series_format",
    "question_not_found",
)
"""Parser issues that make context removal unsafe (keys of
:data:`~timeomni_t3.shared.problem_parser.ISSUES`)."""

DROP_REASONS: dict[str, str] = {
    **{
        f"parser_issue:{k}": f"the parser could not read it safely: {ISSUES[k]}"
        for k in BLOCKING_ISSUES
    },
    "unmatched_task_template": "problem text did not match the expected task template safely",
    "no_removable_context": "no removable context units were found for this question",
    "protected_span_violation": "a removable context span overlapped a protected component",
}
"""Named drop reasons returned by :func:`transform`. With several blocking parser issues,
the first issue in :data:`BLOCKING_ISSUES` is counted."""

CONTEXT_RULES: dict[str, str] = {
    "scenario_understanding": (
        "Removable units (2): (1) intro_framing ('You are given a time series.'), "
        "(2) stated_length ('The input length is:<N>.'). Preserved: question, "
        "'The input series is:[...].', and all options."
    ),
    "causality_discovery": (
        "Removable units (3): (1) domain_units_intro (river discharge & m^3/s sentence), "
        "(2) method_framing (causal-discovery purpose sentence), (3) sampling_metadata "
        "(12-hour interval, date range, and stated point count). Preserved: station "
        "identifiers and series bindings, numerical series, original question wording, "
        "and all options."
    ),
    "event_aware_forecasting": (
        "Removable units (3): (1) domain_header (historical domain/window/aggregation line "
        "before the series), (2) past_events (entire past-event block, including explicit "
        "no-event statements), (3) future_events (entire future-event block, including "
        "explicit no-event statements). Preserved: historical series, forecast horizon, "
        "target timestamps, and original forecasting instruction."
    ),
    "decision_making": (
        "Policy 4A removable units (2): (1) role_framing ('You manage a home energy storage "
        "system with a ', pure span deletion keeping lowercase 'battery'), "
        "(2) calendar_dates (both YYYY-MM-DD calendar-date spans in the historical load "
        "sentence treated as one logical unit, preserving 'from 00:00 to 23:00'). Preserved: "
        "battery specifications, 48-hour duration, hourly aggregation, explicit clock "
        "alignment, load series, pricing rates and windows, question, options, and trailing Note."
    ),
}
"""Task name → approved context-removal specification (all four tasks)."""

# ---------------------------------------------------------------- regexes per task

_T1_INTRO = re.compile(r"^You are given a time series\.[ \t]*")
_T1_SERIES_LABEL = re.compile(r"The input series is:")
_T1_LENGTH = re.compile(r"\nThe input length is:\d+\.?")

_T2_DOMAIN_INTRO = re.compile(
    r"^You are given two time series related to river discharge measurements, "
    r"expressed in m\^3/s\.[ \t]*"
)
_T2_METHOD_FRAMING = re.compile(
    r"Through causal discovery methods, we aim to identify potential causal relationships "
    r"between different measuring stations from time-series data alone\.[ \t]*"
)
_T2_STATION_1 = re.compile(r"The time series of [A-Za-z0-9_]+ is:[ \t]*")
_T2_STATION_2 = re.compile(r",[ \t]*The time series of [A-Za-z0-9_]+ is[ \t]*")
_T2_SAMPLING = re.compile(
    r"[ \t]*The data is collected every \d+ hours from \d{4}-\d{2}-\d{2} "
    r"to \d{4}-\d{2}-\d{2} totally \d+ points each series\."
)

_T3_HEADER = re.compile(r"^Over the past \d+ hours [^\n]+:\n")
_T3_PAST = re.compile(
    r"\n\nDuring this time, (?:no significant events took place\.|"
    r"the following significant events took place:\n(?:(?!\n\n).)+)",
    re.DOTALL,
)
_T3_FUTURE = re.compile(
    r"\n\nIn the next \d+ hours, (?:no significant events are scheduled\.|"
    r"the following events are scheduled:\n(?:(?!\n\n).)+)",
    re.DOTALL,
)

_T4_ROLE_FRAMING = re.compile(r"^You manage a home energy storage system with a ")
_T4_BATTERY_SPECS = re.compile(
    r"battery capacity of [^,]+, current charge level of [^,]+, "
    r"maximum charging power of [^,]+, and maximum discharging power of [^.]+\."
)
_T4_LOAD_DATES = re.compile(
    r"(Historical \d+-hour electricity load \(kWh\), covering hourly average consumption from )"
    r"(\d{4}-\d{2}-\d{2} )(\d{2}:\d{2} to )(\d{4}-\d{2}-\d{2} )(\d{2}:\d{2} is )"
)
_T4_PRICING = re.compile(
    r"Tomorrow's 24-hour electricity pricing: Off-peak rate [0-9.]+ \$/kWh \([^)]+\), "
    r"Peak rate [0-9.]+ \$/kWh \([^)]+\)\."
)
_T4_NOTE = re.compile(r"\n[ \t]*Note:.*", re.DOTALL)
_OPTIONS_HEADER = re.compile(r"^[ \t]*Options:[ \t]*$", re.M)


# ---------------------------------------------------------------- data models


@dataclass(frozen=True)
class TextSpan:
    """Half-open character span ``text[start:end]``."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span ({self.start}, {self.end})")


@dataclass(frozen=True)
class ContextUnit:
    """One logical removable context unit composed of one or more disjoint character spans."""

    name: str
    spans: tuple[TextSpan, ...]

    def __post_init__(self) -> None:
        if not self.spans:
            raise ValueError(f"context unit {self.name!r} must have at least one span")
        ordered = sorted(self.spans, key=lambda s: (s.start, s.end))
        for prev, curr in pairwise(ordered):
            if prev.end > curr.start:
                raise ValueError(f"overlapping spans inside context unit {self.name!r}")


@dataclass(frozen=True)
class TaskExtraction:
    """Extracted removable units, protected spans, and optional task metadata."""

    units: tuple[ContextUnit, ...]
    protected: tuple[TextSpan, ...]
    event_presence: str | None = None


@dataclass(frozen=True)
class ContextRemovalPlan:
    """Deterministic per-question removal record for execution and ``P3-04`` analysis."""

    question_id: str
    task_type: str
    level: str
    seed: int
    available_units: tuple[str, ...]
    removed_units: tuple[str, ...]
    kept_units: tuple[str, ...]
    effective_removal_ratio: float
    transformed_problem: str | None
    event_presence: str | None = None
    drop_reason: str | None = None


# ---------------------------------------------------------------- span helpers


def _span_overlaps(a: TextSpan, b: TextSpan) -> bool:
    return a.start < b.end and b.start < a.end


def _validate_spans(
    units: Sequence[ContextUnit], protected: Sequence[TextSpan]
) -> tuple[bool, bool]:
    """Return ``(units_disjoint, no_protected_overlap)``."""
    all_spans = sorted(
        (sp for u in units for sp in u.spans),
        key=lambda s: (s.start, s.end),
    )
    units_disjoint = all(prev.end <= curr.start for prev, curr in pairwise(all_spans))
    no_protected_overlap = not any(
        _span_overlaps(rem, prot) for rem in all_spans for prot in protected
    )
    return units_disjoint, no_protected_overlap


def _delete_spans(text: str, spans: Sequence[TextSpan]) -> str:
    """Apply pure character-span deletion in reverse offset order."""
    out = text
    for sp in sorted(spans, key=lambda s: s.start, reverse=True):
        out = out[: sp.start] + out[sp.end :]
    return out


def _options_span(text: str, *, include_tail: bool = True) -> TextSpan | None:
    """Locate the ``Options:`` block span (optionally stopping before Task 4's ``Note:``)."""
    headers = list(_OPTIONS_HEADER.finditer(text))
    if not headers:
        return None
    start = headers[-1].start()
    if include_tail:
        return TextSpan(start, len(text))
    note = _T4_NOTE.search(text, start)
    end = note.start() if note else len(text)
    return TextSpan(start, end)


def _question_span(text: str, question: str, limit: int) -> TextSpan | None:
    if not question:
        return None
    idx = text.find(question, 0, limit)
    if idx < 0:
        return None
    return TextSpan(idx, idx + len(question))


# ---------------------------------------------------------------- task extractors


def _extract_scenario(text: str, parsed: ParsedProblem) -> TaskExtraction | None:
    if len(parsed.series) != 1:
        return None
    opt = _options_span(text, include_tail=True)
    if opt is None:
        return None
    q_sp = _question_span(text, parsed.question, opt.start)
    if q_sp is None:
        return None

    series = parsed.series[0]
    m_intro = _T1_INTRO.match(text)
    m_label = _T1_SERIES_LABEL.search(text, q_sp.end, series.start + 1)
    m_len = _T1_LENGTH.search(text, series.end, opt.start)
    if not (m_intro and m_label and m_label.end() == series.start and m_len):
        return None

    units = (
        ContextUnit("intro_framing", (TextSpan(m_intro.start(), m_intro.end()),)),
        ContextUnit("stated_length", (TextSpan(m_len.start(), m_len.end()),)),
    )
    series_end = series.end + 1 if text[series.end : series.end + 1] == "." else series.end
    protected = (
        q_sp,
        TextSpan(m_label.start(), series_end),
        opt,
    )
    return TaskExtraction(units=units, protected=protected)


def _extract_causality(text: str, parsed: ParsedProblem) -> TaskExtraction | None:
    if len(parsed.series) != 2:
        return None
    opt = _options_span(text, include_tail=True)
    if opt is None:
        return None
    q_sp = _question_span(text, parsed.question, opt.start)
    if q_sp is None:
        return None

    s1, s2 = parsed.series
    m_domain = _T2_DOMAIN_INTRO.match(text)
    if not m_domain:
        return None
    m_method = _T2_METHOD_FRAMING.match(text, m_domain.end())
    if not m_method:
        return None
    m_st1 = _T2_STATION_1.match(text, m_method.end())
    if not m_st1 or m_st1.end() != s1.start:
        return None
    m_st2 = _T2_STATION_2.match(text, s1.end)
    if not m_st2 or m_st2.end() != s2.start:
        return None
    m_sampling = _T2_SAMPLING.search(text, q_sp.end, opt.start)
    if not m_sampling:
        return None

    s2_end = s2.end + 1 if text[s2.end : s2.end + 1] == "." else s2.end
    units = (
        ContextUnit("domain_units_intro", (TextSpan(m_domain.start(), m_domain.end()),)),
        ContextUnit("method_framing", (TextSpan(m_method.start(), m_method.end()),)),
        ContextUnit("sampling_metadata", (TextSpan(m_sampling.start(), m_sampling.end()),)),
    )
    protected = (
        TextSpan(m_st1.start(), s2_end),
        q_sp,
        opt,
    )
    return TaskExtraction(units=units, protected=protected)


def _classify_task3_events(past_text: str, future_text: str) -> str:
    has_past = "no significant events took place." not in past_text
    has_future = "no significant events are scheduled." not in future_text
    if has_past and has_future:
        return "both"
    if has_future:
        return "future_only"
    if has_past:
        return "past_only"
    return "neither"


def _extract_forecasting(text: str, parsed: ParsedProblem) -> TaskExtraction | None:
    if len(parsed.series) != 1:
        return None
    series = parsed.series[0]
    q_sp = _question_span(text, parsed.question, len(text))
    if q_sp is None or q_sp.start <= series.end:
        return None

    m_header = _T3_HEADER.match(text)
    if not m_header or m_header.end() != series.start:
        return None
    m_past = _T3_PAST.match(text, series.end)
    if not m_past:
        return None
    m_future = _T3_FUTURE.match(text, m_past.end())
    if not m_future or m_future.end() >= q_sp.start:
        return None
    if text[m_future.end() : q_sp.start] != "\n\n":
        return None

    event_presence = _classify_task3_events(m_past.group(0), m_future.group(0))
    units = (
        ContextUnit("domain_header", (TextSpan(m_header.start(), m_header.end()),)),
        ContextUnit("past_events", (TextSpan(m_past.start(), m_past.end()),)),
        ContextUnit("future_events", (TextSpan(m_future.start(), m_future.end()),)),
    )
    protected = (
        TextSpan(series.start, series.end),
        q_sp,
    )
    return TaskExtraction(units=units, protected=protected, event_presence=event_presence)


def _extract_decision(text: str, parsed: ParsedProblem) -> TaskExtraction | None:
    if len(parsed.series) != 1:
        return None
    opt = _options_span(text, include_tail=False)
    if opt is None:
        return None
    m_note = _T4_NOTE.search(text, opt.end)
    if not m_note:
        return None
    q_sp = _question_span(text, parsed.question, opt.start)
    if q_sp is None:
        return None

    series = parsed.series[0]
    m_role = _T4_ROLE_FRAMING.match(text)
    if not m_role:
        return None
    m_specs = _T4_BATTERY_SPECS.match(text, m_role.end())
    if not m_specs:
        return None
    m_load = _T4_LOAD_DATES.search(text, m_specs.end(), series.start + 1)
    if not m_load or m_load.end() != series.start:
        return None
    m_price = _T4_PRICING.search(text, series.end, q_sp.start)
    if not m_price:
        return None

    series_end = series.end + 1 if text[series.end : series.end + 1] == "." else series.end
    units = (
        ContextUnit("role_framing", (TextSpan(m_role.start(), m_role.end()),)),
        ContextUnit(
            "calendar_dates",
            (
                TextSpan(m_load.start(2), m_load.end(2)),
                TextSpan(m_load.start(4), m_load.end(4)),
            ),
        ),
    )
    protected = (
        TextSpan(m_specs.start(), m_specs.end()),
        TextSpan(m_load.start(1), m_load.end(1)),
        TextSpan(m_load.start(3), m_load.end(3)),
        TextSpan(m_load.start(5), series_end),
        TextSpan(m_price.start(), m_price.end()),
        q_sp,
        opt,
        TextSpan(m_note.start(), m_note.end()),
    )
    return TaskExtraction(units=units, protected=protected)


_EXTRACTORS = {
    "scenario_understanding": _extract_scenario,
    "causality_discovery": _extract_causality,
    "event_aware_forecasting": _extract_forecasting,
    "decision_making": _extract_decision,
}


# ---------------------------------------------------------------- public API


def extract_context_units(
    question: Question, parsed: ParsedProblem | None = None
) -> TaskExtraction | None:
    """Extract removable context units and protected spans for ``question``."""
    extractor = _EXTRACTORS.get(question.task_type)
    if extractor is None:
        return None
    parsed_problem = parsed if parsed is not None else parse_problem(question)
    return extractor(question.problem, parsed_problem)


def select_units(
    units: Sequence[ContextUnit], *, level: str, seed: int, question_id: str
) -> tuple[ContextUnit, ...]:
    """Select which removable context units to delete at ``level``.

    Under ``half``, applies the floor rule ``k = max(1, len(units) // 2)`` using a
    per-question RNG seeded with ``f"{seed}:{question_id}"`` so selection is deterministic
    and independent of dataset ordering.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {list(LEVELS)}")
    if not units:
        return ()
    if level == "all":
        return tuple(units)
    k = max(1, len(units) // 2)
    rng = random.Random(f"{seed}:{question_id}")
    chosen_indices = set(rng.sample(range(len(units)), k))
    return tuple(u for idx, u in enumerate(units) if idx in chosen_indices)


def plan_question(question: Question, *, level: str, seed: int) -> ContextRemovalPlan:
    """Compute the deterministic removal plan and transformed text for one question."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {list(LEVELS)}")

    parsed = parse_problem(question)
    blocking = [i for i in BLOCKING_ISSUES if i in parsed.issues]
    if blocking:
        return ContextRemovalPlan(
            question_id=question.question_id,
            task_type=question.task_type,
            level=level,
            seed=seed,
            available_units=(),
            removed_units=(),
            kept_units=(),
            effective_removal_ratio=0.0,
            transformed_problem=None,
            drop_reason=f"parser_issue:{blocking[0]}",
        )

    extraction = extract_context_units(question, parsed)
    if extraction is None:
        return ContextRemovalPlan(
            question_id=question.question_id,
            task_type=question.task_type,
            level=level,
            seed=seed,
            available_units=(),
            removed_units=(),
            kept_units=(),
            effective_removal_ratio=0.0,
            transformed_problem=None,
            drop_reason="unmatched_task_template",
        )
    if not extraction.units:
        return ContextRemovalPlan(
            question_id=question.question_id,
            task_type=question.task_type,
            level=level,
            seed=seed,
            available_units=(),
            removed_units=(),
            kept_units=(),
            effective_removal_ratio=0.0,
            transformed_problem=None,
            event_presence=extraction.event_presence,
            drop_reason="no_removable_context",
        )

    units_disjoint, no_protected_overlap = _validate_spans(extraction.units, extraction.protected)
    if not (units_disjoint and no_protected_overlap):
        return ContextRemovalPlan(
            question_id=question.question_id,
            task_type=question.task_type,
            level=level,
            seed=seed,
            available_units=tuple(u.name for u in extraction.units),
            removed_units=(),
            kept_units=tuple(u.name for u in extraction.units),
            effective_removal_ratio=0.0,
            transformed_problem=None,
            event_presence=extraction.event_presence,
            drop_reason="protected_span_violation",
        )

    chosen = select_units(
        extraction.units, level=level, seed=seed, question_id=question.question_id
    )
    chosen_names = {u.name for u in chosen}
    spans_to_delete = [sp for u in chosen for sp in u.spans]
    new_problem = _delete_spans(question.problem, spans_to_delete)

    return ContextRemovalPlan(
        question_id=question.question_id,
        task_type=question.task_type,
        level=level,
        seed=seed,
        available_units=tuple(u.name for u in extraction.units),
        removed_units=tuple(u.name for u in chosen),
        kept_units=tuple(u.name for u in extraction.units if u.name not in chosen_names),
        effective_removal_ratio=len(chosen) / len(extraction.units),
        transformed_problem=new_problem,
        event_presence=extraction.event_presence,
    )


def plan_questions(
    questions: Sequence[Question], *, level: str, seed: int
) -> list[ContextRemovalPlan]:
    """Compute per-question removal plans for downstream ``P3-04`` stratified analysis."""
    return [plan_question(q, level=level, seed=seed) for q in questions]


def transform(
    questions: list[Question], *, level: str, seed: int, cfg: ExperimentConfig
) -> tuple[list[Question], dict[str, int]]:
    """Return questions with removable text context deleted at ``level`` and drop counts."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {list(LEVELS)}")
    out: list[Question] = []
    drops: Counter[str] = Counter()
    for q in questions:
        plan = plan_question(q, level=level, seed=seed)
        if plan.drop_reason is not None or plan.transformed_problem is None:
            drops[plan.drop_reason or "unmatched_task_template"] += 1
            continue
        out.append(q.model_copy(update={"problem": plan.transformed_problem}))
    return out, dict(drops)
