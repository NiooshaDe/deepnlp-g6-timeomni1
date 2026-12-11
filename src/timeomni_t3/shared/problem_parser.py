"""Find the parts of a question's ``problem`` text.  **Owner: Parsa (P2-01).**

Every transform needs to know where the numbers, the context and the options are. This
parser is reused by the remove-the-numbers transform (P2-02) and by anyone who wants it.

Observed format (official test set, checked on all 4,054 questions on 7 Dec 2026):

* Series are inline ``[v1, v2, …]`` lists of plain numbers (integers, decimals, negatives; no
  ``nan`` and no exponents). Causality discovery has 2 series, every other task 1. Brackets
  that hold anything else are not series (4 OOD scenario questions quote Python code in an
  option).
* Every question states its series length in the text, always equal to the real count:
  ``The input length is:N`` (scenario), ``totally N points each series`` (causality),
  ``Historical N-hour`` (decision), ``Over the past N hours`` (forecasting).
* Choice tasks have an ``Options:`` line followed by the options: ``A. text`` (scenario: 4
  options, causality: 3) or ``A: text`` (decision: 4); decision questions end with a blank
  line and a ``Note:``. Most options fit on one line, but in 9 OOD scenario questions an
  option runs over several lines (some hold a data-generator description with code and blank
  lines, also in the last option).
* Question sentences: ``Please identify … ?`` (scenario, causality), ``Based on the historical
  electricity usage patterns, … :`` (decision), ``Based on the patterns and events provided
  above, …`` (forecasting).

Rules:

1. A **series** is a ``[...]`` list of plain numbers *outside* the options block. Number
   lists inside options (e.g. TSRBench forecasting options) are part of the options.
2. Values keep their **original text** (:attr:`SeriesSpan.items`), so a transform can cut a
   series without reformatting its numbers (``0.10`` stays ``0.10``).
3. Round trip: :meth:`ParsedProblem.rebuild` with no replacements gives back ``problem``
   exactly, and every series is rebuilt from its items with its own separator.
4. Nothing is dropped or changed here: anything unexpected becomes a named issue in
   :attr:`ParsedProblem.issues` (see :data:`ISSUES`) and the caller decides what to do.

Example::

    parsed = parse_problem(question)
    half = [s.format(s.items[: len(s.items) // 2]) for s in parsed.series]
    new_problem = parsed.rebuild(series=half)
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from timeomni_t3.common.schema import CHOICE_TASKS, Question

_BRACKETS = re.compile(r"\[([^\[\]]*)\]")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_OPTIONS_HEADER = re.compile(r"^[ \t]*Options:[ \t]*$", re.M)
_OPTION_LINE = re.compile(r"[ \t]*([A-Z])[.:)][ \t]+(\S.*?)[ \t]*")
_HAS_WORD = re.compile(r"\w")
_NOTE = re.compile(r"[ \t]*Note:")
_FALLBACK_QUESTION = re.compile(r"[^.?!\n]*\?")

QUESTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Please identify[^?\n]*\?"),
    re.compile(r"Based on the historical electricity usage patterns[^:\n]*:"),
    re.compile(r"Based on the patterns and events provided above[^\n]*"),
)
"""Question sentences of the official tasks, tried in order. Fallback: the last sentence
ending in ``?`` before the options."""

LENGTH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"The input length is:\s*(\d+)"),
    re.compile(r"totally (\d+) points each series"),
    re.compile(r"Historical (\d+)-hour"),
    re.compile(r"Over the past (\d+) hours"),
)
"""Sentences that state the series length; group 1 is the number."""

ISSUES: dict[str, str] = {
    "no_series": "no list of numbers outside the options",
    "options_not_found": "choice task without an option block",
    "options_not_consecutive": "option letters are not A, B, C, … in order",
    "length_mismatch": "a stated length differs from a series length",
    "irregular_series_format": "a series' separators are not all the same",
    "question_not_found": "no question sentence found",
}


@dataclass(frozen=True)
class SeriesSpan:
    """One inline series: ``problem[start:end] == "[v1, v2, …]"``.

    Attributes:
        start, end: Character span in ``problem``, brackets included.
        items: Each value exactly as written (``"0.10"``, ``"-3"``).
        sep: The separator between values (``", "`` or ``","``).
    """

    start: int
    end: int
    items: tuple[str, ...]
    sep: str

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(float(x) for x in self.items)

    def format(self, items: Sequence[str]) -> str:
        """Write ``items`` as a list with this series' own separator."""
        return "[" + self.sep.join(items) + "]"


@dataclass(frozen=True)
class LengthMention:
    """A stated series length: ``problem[start:end]`` is the number, e.g. ``62``."""

    start: int
    end: int
    value: int


@dataclass(frozen=True)
class ParsedProblem:
    """The parts of one ``problem``. Spans refer to :attr:`text`.

    Attributes:
        text: The original ``problem``.
        series: Every series, in order of appearance.
        context: Remaining text pieces (no series, question or options), stripped.
        question: The question sentence (``""`` if not found).
        options: Letter → option text (empty for forecasting).
        length_mentions: Sentences that state a series length, in order.
        issues: Named problems (keys of :data:`ISSUES`), in a fixed order.
    """

    text: str
    series: tuple[SeriesSpan, ...]
    context: tuple[str, ...]
    question: str
    options: dict[str, str]
    length_mentions: tuple[LengthMention, ...]
    issues: tuple[str, ...]

    def rebuild(
        self,
        series: Sequence[str] | None = None,
        length_values: Sequence[int] | None = None,
    ) -> str:
        """Return the text with series and/or stated lengths replaced.

        Args:
            series: New text for every series, in order (``None`` keeps them).
            length_values: New number for every length mention, in order (``None`` keeps
                them).

        Raises:
            ValueError: If a replacement list has the wrong length.
        """
        edits: list[tuple[int, int, str]] = []
        if series is not None:
            if len(series) != len(self.series):
                raise ValueError(f"expected {len(self.series)} series, got {len(series)}")
            edits += [(s.start, s.end, new) for s, new in zip(self.series, series, strict=True)]
        if length_values is not None:
            if len(length_values) != len(self.length_mentions):
                raise ValueError(
                    f"expected {len(self.length_mentions)} length values, got {len(length_values)}"
                )
            edits += [
                (m.start, m.end, str(v))
                for m, v in zip(self.length_mentions, length_values, strict=True)
            ]
        out = self.text
        for start, end, new in sorted(edits, reverse=True):
            out = out[:start] + new + out[end:]
        return out


def parse_problem(question: Question) -> ParsedProblem:
    """Split ``question.problem`` into series, context, question and options."""
    return parse_text(question.problem, choice=question.task_type in CHOICE_TASKS)


def parse_text(text: str, *, choice: bool) -> ParsedProblem:
    """Like :func:`parse_problem`, for a bare text. ``choice``: options are expected."""
    issues: set[str] = set()

    opt_span, options = _find_options(text)
    if choice and not options:
        issues.add("options_not_found")
    if options and list(options) != [chr(ord("A") + i) for i in range(len(options))]:
        issues.add("options_not_consecutive")

    series = tuple(
        s for s in _find_series(text) if not (opt_span and opt_span[0] <= s.start < opt_span[1])
    )
    if not series:
        issues.add("no_series")
    if any(s.format(s.items) != text[s.start : s.end] for s in series):
        issues.add("irregular_series_format")

    before_options = opt_span[0] if opt_span else len(text)
    mentions = tuple(
        LengthMention(m.start(1), m.end(1), int(m.group(1)))
        for pattern in LENGTH_PATTERNS
        for m in pattern.finditer(text, 0, before_options)
    )
    mentions = tuple(sorted(mentions, key=lambda m: m.start))
    if any(len(s.items) != m.value for m in mentions for s in series):
        issues.add("length_mismatch")

    q_span = _find_question(text, before_options, series)
    if q_span is None:
        issues.add("question_not_found")

    taken = [(s.start, s.end) for s in series]
    taken += [q_span] if q_span else []
    taken += [opt_span] if opt_span else []
    context = _remaining(text, taken)

    return ParsedProblem(
        text=text,
        series=series,
        context=context,
        question=text[q_span[0] : q_span[1]].strip() if q_span else "",
        options=options,
        length_mentions=mentions,
        issues=tuple(k for k in ISSUES if k in issues),
    )


def _find_series(text: str) -> list[SeriesSpan]:
    found: list[SeriesSpan] = []
    for m in _BRACKETS.finditer(text):
        parts = m.group(1).split(",")
        items = tuple(p.strip() for p in parts)
        if not all(_NUMBER.fullmatch(x) for x in items):
            continue
        # The separator is "," plus the spaces before the second value.
        sep = "," + parts[1][: len(parts[1]) - len(parts[1].lstrip())] if len(parts) > 1 else ", "
        found.append(SeriesSpan(m.start(), m.end(), items, sep))
    return found


def _find_options(text: str) -> tuple[tuple[int, int] | None, dict[str, str]]:
    """The option block (header + options) and its options; ``(None, {})`` if no header.

    An option starts at a line ``X.`` / ``X:`` / ``X)`` whose letter comes after the previous
    option's letter and runs until the next option starts, so it may span several lines (blank
    lines included). The last option runs to the end of the text, unless a blank line is
    followed by a note (``Note: …``, decision making): then it ends at that blank line.
    """
    headers = list(_OPTIONS_HEADER.finditer(text))
    if not headers:
        return None, {}
    header = headers[-1]
    lines: list[tuple[int, str]] = []  # (offset in text, line)
    pos = header.end() + 1
    for line in text[pos:].split("\n"):
        lines.append((pos, line))
        pos += len(line) + 1
    starts: list[tuple[int, str, str]] = []  # (line index, letter, text on that line)
    for i, (_, line) in enumerate(lines):
        m = _OPTION_LINE.fullmatch(line)
        if m and (not starts or m.group(1) > starts[-1][1]):
            starts.append((i, m.group(1), m.group(2)))
        elif not starts and line.strip():
            break
    if not starts:
        return (header.start(), header.end()), {}
    stop = next(
        (
            j
            for j in range(starts[-1][0] + 1, len(lines) - 1)
            if not lines[j][1].strip() and _NOTE.match(lines[j + 1][1])
        ),
        len(lines),
    )
    bounds = [i for i, _, _ in starts[1:]] + [stop]
    options = {
        letter: "\n".join([first] + [line for _, line in lines[i + 1 : nxt]]).rstrip()
        for (i, letter, first), nxt in zip(starts, bounds, strict=True)
    }
    last_offset, last_line = lines[stop - 1]
    return (header.start(), last_offset + len(last_line)), options


def _find_question(text: str, limit: int, series: tuple[SeriesSpan, ...]) -> tuple[int, int] | None:
    for pattern in QUESTION_PATTERNS:
        m = pattern.search(text, 0, limit)
        if m:
            return m.start(), m.end()
    hits = [
        m
        for m in _FALLBACK_QUESTION.finditer(text, 0, limit)
        if not any(s.start <= m.start() < s.end for s in series)
    ]
    return (hits[-1].start(), hits[-1].end()) if hits else None


def _remaining(text: str, taken: list[tuple[int, int]]) -> tuple[str, ...]:
    pieces: list[str] = []
    pos = 0
    for start, end in sorted(taken):
        pieces.append(text[pos:start])
        pos = max(pos, end)
    pieces.append(text[pos:])
    return tuple(p.strip() for p in pieces if _HAS_WORD.search(p))
