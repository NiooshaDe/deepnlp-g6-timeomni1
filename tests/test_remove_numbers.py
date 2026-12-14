"""Remove-the-numbers transform: both levels, multi-series, drops with reasons."""

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.schema import Question
from timeomni_t3.common.transforms import run_transform
from timeomni_t3.shared.problem_parser import parse_problem
from timeomni_t3.shared.remove_numbers import OMITTED, cut_series, transform

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"
SCENARIO = (
    "You are given a time series. Please identify the scenario that most likely created it? "
    "The input series is:[39, 58.5, -1, 0.10, 7].\nThe input length is:5.\n\nOptions:\n"
    "A. Daily rainfall, 730 observations.\nB. Hourly noise, 96 samples.\n"
    "C. Orders during a festival, 5 samples.\nD. Taxi pick-ups, [365] daily samples.\n"
)
CAUSALITY = (
    "The time series of AAA1 is: [4.12, 3.8, 3.44, 3.1], The time series of BBB2 is "
    "[7.55,7.31,7,6.98]. Please identify the causal relationships between the two measurement "
    "stations? The data is collected every 12 hours totally 4 points each series.\n\n\n"
    "Options:\nA. AAA1 and BBB2 are not causal.\nB. BBB2 is the cause and AAA1 is the effect.\n"
    "C. AAA1 is the cause and BBB2 is the effect.\n"
)


def _q(
    problem: str, task: str = "scenario_understanding", gold: str = "C", qid: str = "1"
) -> Question:
    return Question(question_id=qid, problem=problem, response=gold, task_type=task, system=SYSTEM)


@pytest.fixture
def cfg():
    return load_config("configs/e2_no_numbers.yaml")


def test_half_keeps_first_half_as_written(cfg):
    (out,), drops = transform([_q(SCENARIO)], level="half", seed=0, cfg=cfg)
    assert drops == {}
    assert out.problem == SCENARIO.replace("[39, 58.5, -1, 0.10, 7]", "[39, 58.5]")
    assert "The input length is:5." in out.problem  # option A: the sentence is kept
    assert "[365]" in out.problem  # a list inside the options is not a series


def test_none_replaces_every_series(cfg):
    (out,), _ = transform(
        [_q(CAUSALITY, "causality_discovery", "B")], level="none", seed=0, cfg=cfg
    )
    assert out.problem.count(OMITTED) == 2
    assert out.problem == CAUSALITY.replace("[4.12, 3.8, 3.44, 3.1]", OMITTED).replace(
        "[7.55,7.31,7,6.98]", OMITTED
    )
    after = parse_problem(out)
    assert after.series == ()
    assert after.options == parse_problem(_q(CAUSALITY, "causality_discovery", "B")).options


def test_half_cuts_each_series_on_its_own(cfg):
    (out,), _ = transform(
        [_q(CAUSALITY, "causality_discovery", "B")], level="half", seed=0, cfg=cfg
    )
    assert [s.items for s in parse_problem(out).series] == [("4.12", "3.8"), ("7.55", "7.31")]
    assert "[7.55,7.31]" in out.problem  # the "," separator of that series is kept


def test_a_single_value_is_never_cut_to_nothing():
    parsed = parse_problem(_q("Value [7]. Please identify it?\n\nOptions:\nA. x\nB. y\n"))
    assert cut_series(parsed, "half") == ["[7]"]


@pytest.mark.parametrize("level", ["half", "none"])
def test_passes_the_common_transform_checks(level):
    cfg = load_config("configs/e2_no_numbers.yaml", [f"condition.level={level}"])
    qs = [
        _q(SCENARIO, qid="1"),
        _q("No numbers. Please identify it?\n\nOptions:\nA. x\nB. y\n", gold="A", qid="2"),
        _q(CAUSALITY, "causality_discovery", "B", qid="3"),
        Question(
            question_id="4",
            problem="Pickups: [1, 2, 3]. Predict 2 hours.",
            response="[4, 5]",
            task_type="event_aware_forecasting",
            system=SYSTEM,
        ),
    ]
    out, drops, counts = run_transform(transform, qs, cfg)
    assert [q.question_id for q in out] == ["1", "3"]
    assert drops == {"parser_issue:no_series": 1, "forecasting_not_supported": 1}
    assert counts == {"changed": 2, "unchanged": 0, "dropped": 2}
    assert [q.response for q in out] == ["C", "B"]


def test_question_with_a_parser_issue_is_dropped_not_half_transformed(cfg):
    # Options under "Choices:" are not found, so at "none" the option series would be removed
    # too. Such a question is dropped and counted, never transformed.
    choices = (
        "Time series: [1.5, 2.5, 3.5, 4.5]\nWhich series is its first difference?\n\n"
        "Choices:\nA: [1.0, 1.0, 1.0]\nB: [2.0, 0.5, 1.0]\n"
    )
    q = _q(choices, "scenario_understanding", "A")
    assert "options_not_found" in parse_problem(q).issues
    for level in ("half", "none"):
        out, drops = transform([q], level=level, seed=0, cfg=cfg)
        assert out == []
        assert drops == {"parser_issue:options_not_found": 1}
    out, drops, counts = run_transform(transform, [q, _q(SCENARIO, qid="2")], cfg)
    assert [x.question_id for x in out] == ["2"]
    assert counts == {"changed": 1, "unchanged": 0, "dropped": 1}


def test_every_drop_reason_is_named():
    from timeomni_t3.shared.problem_parser import ISSUES
    from timeomni_t3.shared.remove_numbers import BLOCKING_ISSUES, DROP_REASONS

    assert "no_series_found" not in DROP_REASONS  # one name only: parser_issue:no_series
    assert set(BLOCKING_ISSUES) <= ISSUES.keys()
    assert {f"parser_issue:{k}" for k in BLOCKING_ISSUES} <= DROP_REASONS.keys()


def test_issues_that_do_not_touch_series_or_options_are_transformed(cfg):
    # TSRBench style: no sentence ending in "?" (question_not_found), and a stated length that
    # differs from the series (length_mismatch). Series and options are found correctly.
    text = (
        "Identify the activity. The input length is:4.\nSeries: [0.5, 1.5, 2.5]\n\n"
        "Options:\nA. Walking\nB. Sitting\n"
    )
    q = _q(text, "scenario_understanding", "B")
    assert set(parse_problem(q).issues) == {"question_not_found", "length_mismatch"}
    (out,), drops = transform([q], level="none", seed=0, cfg=cfg)
    assert drops == {}
    assert out.problem == text.replace("[0.5, 1.5, 2.5]", OMITTED)


def test_input_is_not_changed_and_bad_level_is_refused(cfg):
    q = _q(SCENARIO)
    transform([q], level="none", seed=0, cfg=cfg)
    assert q.problem == SCENARIO
    with pytest.raises(ValueError, match="unknown level"):
        transform([q], level="most", seed=0, cfg=cfg)
    with pytest.raises(ValueError, match="unknown level"):
        cut_series(parse_problem(q), "most")
