"""Structure checks of the shuffle transform (#38 v4): which lists may be shuffled.

Regressions for the counterexamples of the independent review of 11 Dec 2026, plus the
official-data hashes that must not change. Only the public API is used, so this file also runs
against earlier versions of the module.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.records import read_questions, write_questions
from timeomni_t3.common.schema import Question
from timeomni_t3.common.transforms import TransformError
from timeomni_t3.hamidreza.shuffle_order import shuffle_question, transform
from timeomni_t3.shared.problem_parser import parse_problem

SYSTEM = "test"
OPTIONS = "\n\nOptions:\nA. a\nB. b"
SCENARIO = (
    "Please identify the scenario that most likely created it? The input series is:"
    "[1, 2, 3, 4, 5, 6].\nThe input length is:6.\n\nOptions:\nA. a\nB. b\nC. c\nD. d\n"
)
CAUSALITY = (
    "The time series of A is: [1, 2, 3, 4], The time series of B is [5, 6, 7, 8]. Please "
    "identify the causal relationships between the two stations? The data is collected every "
    "hour totally 4 points each series." + OPTIONS
)
DECISION = (
    "Historical 4-hour electricity load (kWh), covering hourly average consumption from "
    "2023-07-11 00:00 to 2023-07-11 03:00 is [0.5, 0.7, 1.25, 0.9]. Tomorrow's pricing: peak "
    "0.54 $/kWh. Based on the historical electricity usage patterns, select the strategy:"
    "\n\nOptions:\nA: Charge:{2,3}\nB: Charge:{1,2}\nC: Charge:{0,1}\nD: Charge:{0,3}\n"
)
FORECAST = (
    "Over the past 4 hours (from 2015-05-17 12:00:00 to 2015-05-17 15:00:00), the total "
    "number of taxi pickups per hour was (it is the cumulative number of pickups in the "
    "preceding one-hour window):\n[26, 22, 9, 6]\n\nDuring this time, no significant events "
    "took place.\n\nBased on the patterns and events provided above, please predict the "
    "sequence for the next 2 hours."
)
TEXTS = {
    "scenario_understanding": SCENARIO,
    "causality_discovery": CAUSALITY,
    "decision_making": DECISION,
    "event_aware_forecasting": FORECAST,
}


def _q(problem: str, task: str, qid: str = "q") -> Question:
    gold = "[1, 2]" if task == "event_aware_forecasting" else "A"
    return Question(
        question_id=qid, problem=problem, response=gold, task_type=task, domain="d", system=SYSTEM
    )


def _shuffle(problem: str, task: str = "causality_discovery", seed: int = 0):
    return shuffle_question(_q(problem, task), share=1.0, mode="same", seed=seed)


def _two_series(second: str) -> str:
    """The review's two-series question with ``second`` as series B."""
    return (
        f"The time series of A is: [1, 2, 3]. The time series of B is: {second}. "
        "Please identify direction?" + OPTIONS
    )


# --- Second-series edge cases (v3 shuffled series A and kept B, or dropped harmless text) ----


@pytest.mark.parametrize(
    ("second", "reason"),
    [
        ("[1.1E+1, 21, 31]", "unsupported_number_format"),
        ("[nan, nan, nan]", "non_finite_value"),
        ("[NaN, Inf, -Inf]", "non_finite_value"),  # v3 shuffled A only, no drop reported
        ("[+5, 6, 7]", "unsupported_number_format"),
        ("[.5, 6, 7]", "unsupported_number_format"),
        ("[5, , 7]", "unsupported_number_format"),  # an empty item: a partly parsed list
        ("[[11, 12], [13, 14]]", "unexpected_series"),
        ("[1.1E+1, 21, 31", "expected_series_missing"),  # unclosed; v3 shuffled A only
        # The bracket takes the place of series B, so a required series is missing.
        ("[station 42]", "expected_series_missing"),
        ("[01:00–02:00]", "expected_series_missing"),
    ],
)
def test_invalid_second_series_is_rejected(second, reason):
    assert _shuffle(_two_series(second)) == reason


def test_two_plain_series_are_shuffled_together():
    out = _shuffle(_two_series("[11, 21, 31]"))
    assert isinstance(out, Question)
    a, b = (s.items for s in parse_problem(out).series)
    assert out.problem != _two_series("[11, 21, 31]")
    # same mode: the values of one time step stay together
    assert sorted(zip(a, b, strict=True)) == [("1", "11"), ("2", "21"), ("3", "31")]


# --- harmless brackets in the context stay, byte for byte ------------------------------------


@pytest.mark.parametrize("task", sorted(TEXTS))
@pytest.mark.parametrize("bracket", ["[station 42]", "[01:00–02:00]", "[see note]", "[AAA1]"])
def test_harmless_context_brackets_are_kept(task, bracket):
    text = TEXTS[task]
    anchor = {
        "scenario_understanding": "Please identify",
        "causality_discovery": "The data is collected",
        "decision_making": "Tomorrow's pricing",
        "event_aware_forecasting": "During this time,",
    }[task]
    problem = text.replace(anchor, f"{anchor} {bracket}", 1)
    out = _shuffle(problem, task, seed=3)
    assert isinstance(out, Question), out
    assert bracket in out.problem
    before, after = parse_problem(_q(problem, task)), parse_problem(out)
    assert after.context == before.context and after.question == before.question
    assert after.options == before.options
    assert [Counter(s.items) for s in after.series] == [Counter(s.items) for s in before.series]
    assert out.model_dump(exclude={"problem"}) == _q(problem, task).model_dump(exclude={"problem"})


# --- expected series: number, place, lengths -------------------------------------------------


@pytest.mark.parametrize(
    ("task", "problem", "reason"),
    [
        ("causality_discovery", CAUSALITY.replace(", The time series of B is [5, 6, 7, 8]", ""),
         "expected_series_missing"),
        ("scenario_understanding", SCENARIO.replace("created it?", "created it [2, 3]?"),
         "unexpected_series"),
        ("scenario_understanding", SCENARIO.replace("Please identify", "See [2]. Please identify"),
         "unexpected_series"),  # a one-number bracket is a list to the parser: never ignored
        ("scenario_understanding", SCENARIO.replace("The input series is:", "Series follows "),
         "unsupported_template"),
        ("decision_making", DECISION.replace(" is [0.5", " was [0.5"), "unsupported_template"),
        ("causality_discovery", CAUSALITY.replace("8]. Please", "8], 9, 10. Please"),
         "unsupported_template"),
        ("scenario_understanding", SCENARIO.split("\n\nOptions:")[0], "unsupported_template"),
        ("causality_discovery", CAUSALITY.replace("B. b", "C. b"), "unsupported_template"),
        ("scenario_understanding", SCENARIO.replace("length is:6", "length is:7"),
         "length_mismatch"),
        ("causality_discovery", CAUSALITY.replace("[5, 6, 7, 8]", "[5,6, 7, 8]"),
         "irregular_series_format"),
        ("causality_discovery", CAUSALITY.replace("[5, 6, 7, 8]", "[5, 6, 7]").replace(
            "totally 4", "about 4"), "series_lengths_differ"),
        ("decision_making", DECISION.replace("0.9]", "inf]"), "non_finite_value"),
        ("event_aware_forecasting", FORECAST.replace("9, 6]", "9, 6e0]"),
         "unsupported_number_format"),
        ("event_aware_forecasting", FORECAST.replace("took place.", "took place. [7, 8]"),
         "unexpected_series"),
    ],
)  # fmt: skip
def test_structure_violations_are_rejected(task, problem, reason):
    assert _shuffle(problem, task) == reason


@pytest.mark.parametrize("task", sorted(TEXTS))
def test_official_templates_are_shuffled_and_keep_everything_else(task):
    q = _q(TEXTS[task], task)
    outs = [_shuffle(q.problem, task, seed=seed) for seed in range(5)]
    assert all(isinstance(o, Question) for o in outs)
    assert any(o.problem != q.problem for o in outs)  # a short series can keep its order by chance
    out = next(o for o in outs if o.problem != q.problem)
    before, after = parse_problem(q), parse_problem(out)
    assert (after.context, after.question, after.options) == (
        before.context,
        before.question,
        before.options,
    )
    assert out.model_dump(exclude={"problem"}) == q.model_dump(exclude={"problem"})


def test_options_are_never_inspected():
    # Number lists, exponents and nan inside the options are option text.
    problem = SCENARIO.replace("A. a", "A. [1e-5, nan] and [7, 8]")
    out = _shuffle(problem, "scenario_understanding")
    assert isinstance(out, Question)
    assert "A. [1e-5, nan] and [7, 8]" in out.problem


# --- E4 needs zero drops --------------------------------------------------------------------


def test_any_rejection_stops_the_transform_with_every_id():
    cfg = load_config("configs/e4_shuffle_order.yaml")
    good = _q(SCENARIO, "scenario_understanding", "good")
    bad = [_q(_two_series("[NaN, Inf, -Inf]"), "causality_discovery", f"bad{i}") for i in range(2)]
    with pytest.raises(TransformError, match=r"2 of 3 .*bad0 \(non_finite_value\), bad1"):
        transform([bad[0], good, bad[1]], level="p100", seed=42, cfg=cfg)
    out, drops = transform([good], level="p100", seed=42, cfg=cfg)
    assert len(out) == 1 and drops == {}


# --- official data: outputs must not change (needs data/raw/timeomni) ------------------------

RAW = Path("data/raw/timeomni")
OFFICIAL_SHA256 = {  # write_questions output of the full split; identical for v1–v4
    "id_p50_s42": "94fa7f6f18dd1be3b9e9b3db99241906ddedadfd19614e1806029c11875e2a8d",
    "id_p50_s43": "2f4fa9af3fd1caf3a6a0b83769b4c1a51f0fead9f49ffa0773dd5d8f8c2e6e7e",
    "id_p100_s42": "fb17d73f7c297e667b7e777e80d37307e909c9a3a0c41c5451133faececc19c4",
    "id_p100_s43": "89d002ae43fffd91d47cbaed4d525f44b54b65977c803add0744751a95cfba65",
    "ood_p50_s42": "65c732602a3d50235d792d3e654749b5be56804e56001e32c1537a58c50f6c31",
    "ood_p50_s43": "5b9c9947b063bb1f8aa7d85ca1ca4c2f1d96256508a3d534ab86d29b7bc01ae7",
    "ood_p100_s42": "9e14cf327347f8aaffaf1baef1d76a33b9d3a9508e9c0a0248684c2bf2181c65",
    "ood_p100_s43": "746b867f7ade6e883a428dd50824f4bc3b97c9d013439753a4d50df693067995",
}


@pytest.mark.skipif(not (RAW / "timeomni1_id_test.json").is_file(), reason="no official data")
@pytest.mark.parametrize("key", sorted(OFFICIAL_SHA256))
def test_official_outputs_are_unchanged(key, tmp_path):
    split, level, seed = key.split("_")
    questions = read_questions(RAW / f"timeomni1_{split}_test.json")
    cfg = load_config("configs/e4_shuffle_order.yaml")
    out, drops = transform(questions, level=level, seed=int(seed[1:]), cfg=cfg)
    assert drops == {} and len(out) == len(questions)
    write_questions(tmp_path / "q.json", out)
    assert hashlib.sha256((tmp_path / "q.json").read_bytes()).hexdigest() == OFFICIAL_SHA256[key]
    assert json.loads((tmp_path / "q.json").read_text())[0]["question_id"] == (
        questions[0].question_id
    )
