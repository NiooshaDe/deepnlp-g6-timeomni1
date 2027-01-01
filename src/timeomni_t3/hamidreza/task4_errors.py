"""P4-01 · What the Task 4 (decision making) answers show, from E0 scored runs.

Builds on :mod:`timeomni_t3.hamidreza.task4_analysis`: the runs are loaded, checked and sampled
there, and scores are never changed here. For each run this module reports

* the Wilson 95 % interval and the standard error of the accuracy;
* **discharge hours** of the chosen option: ``Discharge:{16,19}`` lists two hours, but an answer may
  count the whole interval (a span) or replace a listed hour by another one. Found by a text check.
  An option such as ``{15,16}`` has no hour in between and can't be read as a span, so the two
  readings are also compared for options with a gap only;
* **loads**: whether the loads written for the peak hours are the ones the answer's own forecast
  method gives (last day, or the larger of the two days), and if not, whether they are the right
  values moved by exactly one hour;
* a **reference rule**: forecast the next day from the two given days, add up the load in the
  listed discharge hours, drop options that charge at peak or discharge off-peak, take the
  largest. Three forecasts (mean, last day, larger of the two), with the hours as listed or read
  as a span. Tied options share the point. It is a diagnostic: battery limits are ignored and no
  optimal schedule is computed;
* **error types** of the sampled wrong answers. How an answer reads the hours is recorded once per
  sampled answer in :data:`HOUR_READING`; the rest is recomputed. A sampled answer without an
  entry stays ``not classified``. Each model has its own sample, so adding a model leaves the
  others' samples unchanged;
* **observed against sufficient errors**: an error that is visible in an answer need not explain
  the wrong choice. Sufficient means that correcting the main error alone gives the gold option,
  with the saving taken as the load in the discharge hours.

The checks were designed after reading answers of TimeOmni-1-7B, so they are descriptive. They
follow its answer layout (``Step 1`` … ``Option A:``); what can't be read is counted, not guessed.
For a model outside :data:`TEXT_CHECK_MODELS` the hours and loads are not reported: other layouts
are misread, for example a whole period described in words counts as the listed hours.

Run: ``python -m timeomni_t3.hamidreza.task4_errors --config configs/e0_reproduction.yaml
--set "model.names=[timeomni-1-7b]"`` for the tables in ``notes/hamidreza``. Without ``--set`` both
models are read. Writes ``task4_errors.md`` and ``.json`` next to the ``task4_analysis`` output
(not tracked).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, NamedTuple

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import atomic_write
from timeomni_t3.common.schema import Question, parse_series
from timeomni_t3.hamidreza.task4_analysis import AnalysisError, Answer, load_run, wrong_sample
from timeomni_t3.shared.stats import PairingError

FORECASTS: dict[str, Callable[[float, float], float]] = {
    "mean": lambda first, last: (first + last) / 2,
    "last day": lambda first, last: last,
    "larger": max,
}
TOLERANCE = 0.006  # the loads have two decimals
TEXT_CHECK_MODELS = frozenset({"timeomni-1-7b"})
"""Models whose answer layout the text checks of hours and loads were written for."""
TEXT_CHECKS = ("span", "span_gap", "wrong_with_span", "loads")

SPAN, LISTED, SLIP = "span", "listed", "slip"
SUBSTITUTED = "substituted"
HOUR_READING: dict[tuple[str, str], dict[str, str]] = {
    ("timeomni-1-7b", "id"): {
        **dict.fromkeys(("36", "100", "168", "39", "28", "170", "163", "57", "114", "78"), SPAN),
        **dict.fromkeys(("142", "156", "44", "175"), LISTED),
        "187": SLIP,  # the saving is set to the same 10 kWh for every option
    },
    ("timeomni-1-7b", "ood"): {
        **dict.fromkeys(("136", "202", "270", "267", "232", "257", "238", "249", "263"), SPAN),
        "200": SPAN,
        **dict.fromkeys(("193", "175", "250"), LISTED),
        "16": SLIP,  # loads swapped in one option, then a pick between tied options
        "76": SLIP,  # the option's hours 15,17 copied as 15,16
    },
}
"""How each answer of the 30-answer sample (seed 42, both TimeOmni-1-7B runs) reads the hours of
the option it chose: as a span, as listed, or with a calculation or copying slip."""

ERROR_TYPES = (
    "hour span, decisive",
    "hour span, decisive only with the miscopied loads",
    "hour span, not decisive alone",
    "loads miscopied",
    "calculation or copying slip",
    "consistent with its own forecast, gold differs",
    "not classified",
)

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_LOAD = re.compile(r"from \S+ 00:00.*?\d{2}:00 is (\[.*?\])", re.S)
_PRICES = re.compile(
    r"Off-peak rate [\d.]+ \$/kWh \(hours [^)]*\), Peak rate [\d.]+ \$/kWh \(hours ([^)]*)\)"
)
_OPTION = re.compile(r"(?m)^([A-D]): Charge:\{([^}]*)\}; Discharge:\{([^}]*)\}")
_SECTION = re.compile(r"(?m)^\W*Option ([A-D])\b")
# A whole number from 0 to 23, not part of a decimal such as 3.86.
_CLOCK = r"(?<![\d.])(?:1\d|2[0-3]|0?\d)(?!\d|\.\d)"
_HOUR = re.compile(rf"(?i)\bhour[ \t]+({_CLOCK})")
_ITEM = rf"{_CLOCK}(?:[ \t]*\([^()\n]*\))?"
# "Discharge: 15,16", "Discharge hours: 15, 16", "Discharge {15,16}", "Discharge at 15 (2 kWh), 16"
_DISCHARGE_HOURS = re.compile(
    r"(?i)(?<!total )(?<!after )\bdischarg(?:e|es|ing)\b"
    r"(?:[ \t]+(?:at|during|in))?(?:[ \t]+hours?)?"
    rf"[ \t]*:?[ \t]*(?:hours?[ \t]*)?[{{\[(]?[ \t]*({_ITEM}(?:[ \t]*(?:,|and)[ \t]*{_ITEM})*)"
)
_QUANTITY = re.compile(r"(?i)[ \t]*(?:kwh?\b|hours?\b|h\b|[.,]?\d|[-–+×*=/])")
_AFTER_OPTIONS = re.compile(
    r"(?im)compare savings|now, calculate|best (?:is|saving)|conclusion|highest|final selection"
    r"|^\W*step \d"
)
_SUM = re.compile(r"(\d+\.\d+(?:\s*\+\s*\d+\.\d+)+)\s*=\s*(\d+(?:\.\d+)?)")
_LOAD_LINE = re.compile(r"\s*[-*]?\s*(?:Hour\s*)?(\d{1,2})\s*:\s*(.*)")
_PEAK_LIST = re.compile(r"(?is)peak[^\n]*?\[([^\]]*)\]")


# ---------------------------------------------------------------- the question


class Option(NamedTuple):
    charge: frozenset[int]
    discharge: frozenset[int]


@dataclass(frozen=True)
class Problem:
    """What a Task 4 question states: 48 hourly loads, the peak hours and the options."""

    load: tuple[float, ...]
    peak: frozenset[int]
    options: dict[str, Option]

    @property
    def usable(self) -> list[str]:
        """Options that neither charge at peak nor discharge off-peak."""
        return [
            k
            for k, o in self.options.items()
            if o.discharge <= self.peak and not o.charge & self.peak
        ]

    def forecast(self, method: str) -> list[float]:
        f = FORECASTS[method]
        return [f(self.load[h], self.load[h + 24]) for h in range(24)]


def _hours(text: str) -> frozenset[int]:
    """``"0-14, 20-23"`` or ``"16,19"`` as a set of hours."""
    out: set[int] = set()
    for part in filter(None, (p.strip() for p in text.split(","))):
        first, _, last = part.partition("-")
        out.update(range(int(first), int(last or first) + 1))
    return frozenset(out)


def parse_question(q: Question) -> Problem:
    load, prices = _LOAD.search(q.problem), _PRICES.search(q.problem)
    options = {k: Option(_hours(c), _hours(d)) for k, c, d in _OPTION.findall(q.problem)}
    values = parse_series(load.group(1)) if load else []
    if prices is None or len(values) != 48 or len(options) != 4:
        raise AnalysisError(f"{q.question_id}: not a Task 4 question of the expected form")
    return Problem(tuple(values), _hours(prices.group(1)), options)


def span(hours: frozenset[int]) -> frozenset[int]:
    return frozenset(range(min(hours), max(hours) + 1)) if hours else hours


def best_options(p: Problem, load: Mapping[int, float], *, as_span: bool = False) -> list[str]:
    """The usable option(s) with the largest load in the discharge hours; several if tied."""
    total = {
        k: sum(load[h] for h in (span(d) if as_span else d))
        for k, d in ((k, p.options[k].discharge) for k in p.usable)
    }
    top = max(total.values(), default=0.0)
    return [k for k, v in total.items() if math.isclose(v, top, abs_tol=1e-9)]


# ---------------------------------------------------------------- the answer


def _step1(text: str) -> str:
    return text.partition("Step 2")[0]


def forecast_method(text: str) -> str | None:
    """The forecast an answer says it uses, or None if it isn't one of the two known ones."""
    if "Step 2" not in text:
        return None
    step = _step1(text).lower()
    if "taking the max" in step or "max(" in step:
        return "larger"
    return "last day" if "mirror" in step else None


def stated_loads(text: str, peak: frozenset[int]) -> dict[int, float] | None:
    """The loads an answer writes for the peak hours in step 1; None unless all are readable."""
    step, hours = _step1(text), sorted(peak)
    out: dict[int, float] = {}
    for line in step.splitlines():
        m = _LOAD_LINE.match(line)
        if m and int(m.group(1)) in peak:
            values = _NUMBER.findall(m.group(2).split("=")[-1])
            if values:
                out[int(m.group(1))] = float(values[0])
    if set(out) >= peak:
        return out
    listed = _PEAK_LIST.search(step)
    if listed:
        numbers = [float(v) for v in _NUMBER.findall(listed.group(1))]
        if len(numbers) == len(hours) and numbers != [float(h) for h in hours]:
            return dict(zip(hours, numbers, strict=True))
    return None


def used_hours(text: str, options: Mapping[str, Option]) -> dict[str, frozenset[int]]:
    """The discharge hours an answer counts per option, from its calculation in step 3.

    Only written hours count: ``Hour 16`` rows and lists after "discharge", never energy amounts.
    An option can have several sections, such as the calculation and a later recap. One without
    hours adds nothing. An option is left out if no section shows its hours, or if the sections
    disagree on whether the hours between the listed ones count.
    """
    parts = _SECTION.split(text[max(text.rfind("Step 3"), 0) :])
    found: dict[str, list[set[int]]] = {}
    for letter, section in zip(parts[1::2], parts[2::2], strict=True):
        if letter not in options:
            continue
        section = _AFTER_OPTIONS.split(section)[0]
        hours = {int(h) for h in _HOUR.findall(section)}
        for m in _DISCHARGE_HOURS.finditer(section):
            if not _QUANTITY.match(section, m.end()):
                listed = re.sub(r"\([^()]*\)", "", m.group(1))
                hours |= {int(h) for h in re.findall(_CLOCK, listed)}
        hours -= options[letter].charge - options[letter].discharge  # "Hour 3" of the charging part
        if hours:
            found.setdefault(letter, []).append(hours)
    out = {}
    for letter, sections in found.items():
        between = span(options[letter].discharge) - options[letter].discharge
        if len({bool(hours & between) for hours in sections}) == 1:
            out[letter] = frozenset().union(*sections)
    return out


def hours_read(text: str, letter: str, option: Option) -> str | None:
    """How an answer's calculation uses the listed discharge hours of the option it chose.

    * :data:`SPAN`: every hour from the first to the last listed one, with at least one in between;
    * :data:`LISTED`: all listed hours and none in between;
    * :data:`SUBSTITUTED`: as many hours as listed, but at least one listed hour is replaced by
      another, such as 16,17 for 16,18. At least one listed hour is kept.

    Hours outside the interval don't matter for the first two. Anything else is None: no hours
    shown, a listed hour missing without a replacement, or only part of the hours in between.
    """
    used, listed = used_hours(text, {letter: option}).get(letter), option.discharge
    if used is None:
        return None
    if listed < span(listed) <= used:
        return SPAN
    if listed <= used and not used & (span(listed) - listed):
        return LISTED
    if used & listed and used != listed and len(used) == len(listed):
        return SUBSTITUTED
    return None


def wrong_sums(text: str) -> list[str]:
    """Additions whose written result is off by more than its own rounding."""
    out = []
    for terms, written in _SUM.findall(text):
        total = sum(float(v) for v in _NUMBER.findall(terms))
        decimals = len(written.partition(".")[2])
        if abs(total - float(written)) > 0.5 * 10**-decimals + 1e-9:
            out.append(f"{terms} = {written}, not {total:.2f}")
    return list(dict.fromkeys(out))


def load_copying(p: Problem, method: str, stated: Mapping[int, float]) -> str:
    """``right``, ``one hour off`` or ``other``, against the answer's own forecast method."""

    def matches(first: int, last: int) -> bool:
        def at(h: int) -> float:
            return p.load[min(max(h, 0), 47)]

        f = FORECASTS[method]
        return all(
            abs(stated[h] - f(at(h + first), at(h + 24 + last))) <= TOLERANCE for h in p.peak
        )

    if matches(0, 0):
        return "right"
    moves = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
    return "one hour off" if any(matches(i, j) for i, j in moves) else "other"


@dataclass(frozen=True)
class Reading:
    """One valid answer, read against its question."""

    answer: Answer
    problem: Problem
    letter: str
    hours: str | None  # SPAN, LISTED, SUBSTITUTED or None, see hours_read
    method: str | None
    stated: dict[int, float] | None

    @property
    def loads(self) -> str:
        if self.stated is None or self.method is None:
            return "unreadable"
        return load_copying(self.problem, self.method, self.stated)

    @property
    def has_gap(self) -> bool:
        """Hours lie between the listed discharge hours, so a span differs from the list."""
        listed = self.problem.options[self.letter].discharge
        return span(listed) != listed

    @property
    def gold(self) -> str:
        return self.answer.question.response

    def best_with_stated_loads(self) -> list[str] | None:
        return None if self.stated is None else best_options(self.problem, self.stated)

    def best_with_correct_loads(self) -> list[str] | None:
        if self.method is None:
            return None
        return best_options(self.problem, dict(enumerate(self.problem.forecast(self.method))))

    def follows_own_reading(self) -> bool | None:
        """Is the choice the best option for the hours and loads as the answer wrote them?"""
        text = self.answer.item.pred_rat if self.answer.item else ""
        used, stated = used_hours(text, self.problem.options), self.stated
        if stated is None or any(not used.get(k, frozenset()) for k in self.problem.usable):
            return None
        if any(not used[k] <= set(stated) for k in self.problem.usable):
            return None
        total = {k: sum(stated[h] for h in used[k]) for k in self.problem.usable}
        top = max(total.values(), default=0.0)
        return self.letter in total and math.isclose(total[self.letter], top, abs_tol=1e-9)


def read_answer(a: Answer) -> Reading | None:
    """None for a missing or invalid answer, or one that isn't an option of the question."""
    p = parse_question(a.question)
    if a.item is None or a.letter is None or a.letter not in p.options:
        return None
    text = a.item.pred_rat
    return Reading(
        a,
        p,
        a.letter,
        hours_read(text, a.letter, p.options[a.letter]),
        forecast_method(text),
        stated_loads(text, p.peak),
    )


def error_type(r: Reading, hour_reading: str | None) -> str:
    """The error type of a wrong answer, given how it reads the hours (:data:`HOUR_READING`)."""
    if hour_reading is None:
        return "not classified"
    if hour_reading == SLIP:
        return "calculation or copying slip"
    if hour_reading == SPAN:
        if r.best_with_stated_loads() != [r.gold]:
            return "hour span, not decisive alone"
        if r.best_with_correct_loads() != [r.gold]:
            return "hour span, decisive only with the miscopied loads"
        return "hour span, decisive"
    if r.loads in ("one hour off", "other"):
        return "loads miscopied"
    if r.loads == "right":
        return "consistent with its own forecast, gold differs"
    return "not classified"


def main_error_sufficient(r: Reading, kind: str) -> bool | None:
    """Does correcting only the main error give the gold option? None if there is none to correct.

    The other errors stay as they are: a span or a slip is corrected with the loads the answer
    wrote, miscopied loads with the hours as listed, which is how those answers read them.
    """
    if kind.startswith("hour span") or kind == "calculation or copying slip":
        return r.best_with_stated_loads() == [r.gold]
    if kind == "loads miscopied":
        return r.best_with_correct_loads() == [r.gold]
    return None


# ---------------------------------------------------------------- summaries


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def _share(rows: Sequence[Reading], n: int) -> dict[str, Any]:
    k = sum(r.answer.cls == "correct" for r in rows)
    return {
        "n": len(rows),
        "share": 100 * len(rows) / n if n else None,
        "correct": k,
        "accuracy": 100 * k / len(rows) if rows else None,
    }


def rule_table(answers: Sequence[Answer], readings: Sequence[Reading]) -> dict[str, Any]:
    """The reference rule on all questions, and how often the valid answers agree with it."""
    questions = [(parse_question(a.question), a.question.response) for a in answers]
    out: dict[str, Any] = {}
    for method in FORECASTS:
        for as_span in (False, True):

            def pick(p: Problem, method: str = method, as_span: bool = as_span) -> list[str]:
                return best_options(p, dict(enumerate(p.forecast(method))), as_span=as_span)

            picks = [(pick(p), gold) for p, gold in questions]
            score = sum((gold in best) / len(best) for best, gold in picks if best)
            agree = sum(r.letter in pick(r.problem) for r in readings)
            out[f"{method}, {'span' if as_span else 'listed'}"] = {
                "accuracy": 100 * score / len(picks),
                "ties": sum(len(best) > 1 for best, _ in picks),
                "model_agrees": 100 * agree / len(readings) if readings else None,
            }
    usable = [len(p.usable) for p, _ in questions]
    # No official question lacks a usable option; one that did would count as wrong.
    out["random usable option"] = {"accuracy": 100 * sum(1 / u for u in usable if u) / len(usable)}
    return out


def summarise_run(answers: Sequence[Answer]) -> dict[str, Any]:
    readings = [r for r in map(read_answer, answers) if r is not None]
    valid = sum(a.cls in ("correct", "incorrect") for a in answers)
    correct = sum(a.cls == "correct" for a in answers)
    n = len(readings)
    gap = [r for r in readings if r.has_gap]
    wrong_span = [r for r in readings if r.hours == SPAN and r.answer.cls == "incorrect"]
    exact = Counter(
        "unreadable" if best is None else "yes" if best == [r.gold] else "no"
        for r, best in ((r, r.best_with_stated_loads()) for r in wrong_span)
    )
    p = correct / valid if valid else None
    return {
        "valid": valid,
        "correct": correct,
        "accuracy": None if p is None else 100 * p,
        "standard_error": None if p is None else 100 * math.sqrt(p * (1 - p) / valid),
        "wilson95": None if p is None else wilson(correct, valid),
        "read": n,
        "span": {
            "read as a span": _share([r for r in readings if r.hours == SPAN], n),
            "read as listed": _share([r for r in readings if r.hours == LISTED], n),
            "an hour substituted": _share([r for r in readings if r.hours == SUBSTITUTED], n),
            "not readable": _share([r for r in readings if r.hours is None], n),
        },
        "span_gap": {
            "read as a span": _share([r for r in gap if r.hours == SPAN], len(gap)),
            "read as listed": _share([r for r in gap if r.hours == LISTED], len(gap)),
            "an hour substituted": _share([r for r in gap if r.hours == SUBSTITUTED], len(gap)),
            "not readable": _share([r for r in gap if r.hours is None], len(gap)),
        },
        "wrong_with_span": {
            "n": len(wrong_span),
            "of_wrong": valid - correct,
            "listed hours give gold": exact["yes"],
            "listed hours don't": exact["no"],
            "loads unreadable": exact["unreadable"],
        },
        "loads": {
            k: _share([r for r in readings if r.loads in v], n)
            for k, v in {
                "right": ("right",),
                "wrong": ("one hour off", "other"),
                "wrong, one hour off": ("one hour off",),
                "unreadable": ("unreadable",),
            }.items()
        },
        "rule": rule_table(answers, readings),
    }


def sampled_errors(
    runs: dict[tuple[str, str], list[Answer]], *, k: int, seed: int
) -> list[dict[str, Any]]:
    """``k`` wrong answers per model, drawn by :func:`task4_analysis.wrong_sample`, with an error
    type per answer. One draw per model: a model added later doesn't change the others' samples."""
    drawn: list[dict[str, Any]] = []
    for model in sorted({m for m, _ in runs}):
        own = {key: answers for key, answers in runs.items() if key[0] == model}
        drawn += wrong_sample(own, k=k, seed=seed)
    out = []
    for w in drawn:
        key, qid = (w["model"], w["split"]), w["question_id"]
        a = next(a for a in runs[key] if a.question.question_id == qid)
        r = read_answer(a)
        known = HOUR_READING.get(key, {}).get(qid.split("_")[0])
        fixed = r.best_with_correct_loads() if r else None
        kind = error_type(r, known) if r else "not classified"
        out.append(
            {
                **w,
                "error_type": kind,
                "hour_reading": known,
                "text_check_hours": r.hours if r and key[0] in TEXT_CHECK_MODELS else None,
                "gold_with_listed_hours_and_correct_loads": (
                    None if r is None or known is None or fixed is None else fixed == [r.gold]
                ),
                "observed_span": known == SPAN,
                "observed_loads_miscopied": r is not None and r.loads in ("one hour off", "other"),
                "wrong_sums": wrong_sums(a.item.pred_rat) if a.item else [],
                "choice_follows_own_reading": r.follows_own_reading() if r else None,
                "main_error_sufficient": main_error_sufficient(r, kind) if r else None,
            }
        )
    return out


def analyse(cfg: ExperimentConfig, *, out: Path, allow_missing: bool = False, k: int = 30) -> Path:
    runs = {
        (m, s): load_run(cfg, run_path(cfg, s, m), model=m, split=s, allow_missing=allow_missing)
        for m in cfg.model.names
        for s in cfg.data.splits
    }
    summaries = {f"{m}/{s}": summarise_run(a) for (m, s), a in runs.items()}
    for (m, _), summary in zip(runs, summaries.values(), strict=True):
        if m not in TEXT_CHECK_MODELS:
            summary.update(dict.fromkeys(TEXT_CHECKS))
    result = {
        "runs": summaries,
        "sample": sampled_errors(runs, k=k, seed=cfg.experiment.seed),
        "seed": cfg.experiment.seed,
    }
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / "task4_errors.json", json.dumps(result, indent=1) + "\n")
    path = out / "task4_errors.md"
    atomic_write(path, render(result))
    return path


# ---------------------------------------------------------------- report


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(str(c) for c in row) + " |" for row in rows),
        "",
    ]


def render(result: dict[str, Any]) -> str:
    runs, sample = result["runs"], result["sample"]
    lines = [
        "# Task 4 (decision making): what the answers show",
        "",
        (
            "Written by `python -m timeomni_t3.hamidreza.task4_errors`. Descriptive checks, "
            "designed after reading answers; percentages are of the valid single-letter answers "
            "of a run."
        ),
        "",
        "## Uncertainty of the accuracy",
        "",
    ]
    rows: list[list[Any]] = []
    for name, r in runs.items():
        ci = r["wilson95"]
        interval = "n/a" if ci is None else f"{ci[0]:.1f}–{ci[1]:.1f}"
        rows.append([name, r["valid"], _pct(r["accuracy"]), interval, _pct(r["standard_error"])])
    lines += _table(["run", "valid", "accuracy %", "Wilson 95 %", "standard error"], rows)
    checked = {name: r for name, r in runs.items() if r["span"] is not None}
    skipped = [name for name in runs if name not in checked]
    if skipped:
        lines += [
            (
                f"Hours and loads are not reported for {', '.join(skipped)}: the text checks "
                "follow another answer layout and misread these answers."
            ),
            "",
        ]
    for key, title in (
        ("span", "Discharge hours of the chosen option"),
        ("span_gap", "Discharge hours, only chosen options with a gap between the hours"),
        ("loads", "Loads written for the peak hours"),
    ):
        lines += [f"## {title}", ""]
        rows = [
            [name, k, v["n"], _pct(v["share"]), _pct(v["accuracy"])]
            for name, r in checked.items()
            for k, v in r[key].items()
        ]
        lines += _table(["run", "group", "n", "share %", "accuracy %"], rows)
    lines += ["## Wrong answers that read a span", ""]
    rows = [[name, *r["wrong_with_span"].values()] for name, r in checked.items()]
    lines += _table(
        [
            "run",
            "with a span",
            "of wrong answers",
            "listed hours and its own loads give gold",
            "they do not",
            "loads unreadable",
        ],
        rows,
    )
    lines += ["## Reference rule", ""]
    rows = [
        [name, k, _pct(v["accuracy"]), v.get("ties", ""), _pct(v.get("model_agrees"))]
        for name, r in runs.items()
        for k, v in r["rule"].items()
    ]
    lines += _table(["run", "rule", "accuracy %", "ties", "same answer as the model %"], rows)
    lines += [f"## Error types in the sampled wrong answers (seed {result['seed']})", ""]
    count = Counter((s["error_type"], f"{s['model']}/{s['split']}") for s in sample)
    rows = [
        [t, *(count[t, name] for name in runs)]
        for t in ERROR_TYPES
        if any(count[t, name] for name in runs)
    ]
    lines += _table(["error type", *runs], rows)
    known = [s for s in sample if s["hour_reading"] is not None]
    fixed = Counter(
        f"{s['model']}/{s['split']}" for s in known if s["gold_with_listed_hours_and_correct_loads"]
    )
    same = sum((s["hour_reading"] == SPAN) == (s["text_check_hours"] == SPAN) for s in known)
    by_run = ", ".join(f"{name}: {fixed[name]}" for name in runs)
    lines += [
        (
            f"With the listed hours and correct loads, the answer's own forecast gives the gold "
            f"option in {sum(fixed.values())} of {len(known)} classified answers ({by_run}). The "
            f"text check for spans agrees with the recorded reading in {same} of {len(known)}."
        ),
        "",
    ]
    rows = [
        [f"{s['model']}/{s['split']}", f"`{s['question_id']}`", s["gold"], s["error_type"]]
        for s in sample
    ]
    lines += _table(["run", "question", "gold", "error type"], rows)
    lines += render_sufficiency(known)
    return "\n".join(lines).rstrip() + "\n"


def render_sufficiency(known: Sequence[Mapping[str, Any]]) -> list[str]:
    """Observed errors next to those that explain the choice, for the classified answers."""
    lines = [
        "## Observed and sufficient errors",
        "",
        (
            "Observed: visible in the answer. Sufficient: correcting the main error alone gives "
            "the gold option. Classified answers only."
        ),
        "",
    ]
    for model in sorted({s["model"] for s in known}):
        own = [s for s in known if s["model"] == model]
        groups = [(t, [s for s in own if s["error_type"] == t]) for t in ERROR_TYPES]
        rows: list[list[Any]] = [
            [
                name,
                len(group),
                sum(s["observed_span"] for s in group),
                sum(s["observed_loads_miscopied"] for s in group),
                sum(s["observed_span"] and s["observed_loads_miscopied"] for s in group),
                sum(s["main_error_sufficient"] is True for s in group),
                sum(s["gold_with_listed_hours_and_correct_loads"] is True for s in group),
            ]
            for name, group in [*groups, ("total", own)]
            if group
        ]
        header = [
            f"main error, {model}",
            "n",
            "span",
            "loads miscopied",
            "both",
            "main error sufficient",
            "gold with hours and loads corrected",
        ]
        lines += _table(header, rows)
        enough = Counter(s["split"] for s in own if s["main_error_sufficient"])
        per_split = ", ".join(f"{x}: {enough[x]}" for x in sorted({s["split"] for s in own}))
        lines += [f"Main error sufficient by split: {per_split}.", ""]
        slips = [
            s for s in own if s["wrong_sums"] and s["error_type"] != "calculation or copying slip"
        ]
        other = [s for s in slips if s["choice_follows_own_reading"] is False]
        unread = sum(s["choice_follows_own_reading"] is None for s in slips)
        lines += [
            (
                f"Wrong additions in {len(slips)} answers with another main error. The choice "
                f"doesn't follow from the answer's own hours and loads in {len(other)} of them; "
                f"{unread} can't be checked."
            ),
            "",
        ]
        lines += [
            f"- `{s['question_id']}` ({s['split']}): {'; '.join(s['wrong_sums'])}" for s in other
        ]
        lines += [""] if other else []
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P4-01 Task 4 error analysis (Hamidreza).")
    ap.add_argument("--config", default="configs/e0_reproduction.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=None, help="default: <run dir of the config>/task4_analysis")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--n-wrong", type=int, default=30, help="wrong answers per model")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
        out = Path(args.out) if args.out else cfg.run_dir / "task4_analysis"
        path = analyse(cfg, out=out, allow_missing=args.allow_missing, k=args.n_wrong)
    except (AnalysisError, PairingError) as e:
        print(f"error: {e}")
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
