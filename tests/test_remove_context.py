"""Remove-the-context transform (E3): all four tasks, both levels, spans, drops, determinism."""

from __future__ import annotations

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.schema import TASKS, Question
from timeomni_t3.common.transforms import run_transform
from timeomni_t3.erfaneh import remove_context
from timeomni_t3.erfaneh.remove_context import (
    BLOCKING_ISSUES,
    CONTEXT_RULES,
    DROP_REASONS,
    ContextUnit,
    TaskExtraction,
    TextSpan,
    extract_context_units,
    plan_question,
    plan_questions,
    select_units,
    transform,
)
from timeomni_t3.shared.problem_parser import ISSUES, parse_problem

CHOICE_SYSTEM = (
    "Output Format:\n<think>Step-by-step reasoning</think>\n"
    "<answer>Single uppercase letter</answer>"
)
FORECAST_SYSTEM = (
    "Output Format:\n<think>Reasoning</think>\n<answer>[Your predicted sequence]</answer>"
)

SCENARIO = (
    "You are given a time series. Please identify the scenario that most likely created it? "
    "The input series is:[11.45, 11.78, 8.42, 30, 22].\n"
    "The input length is:5.\n\n"
    "Options:\n"
    "A. Daily noise complaints over a year.\n"
    "B. Daily avocado sales over six months.\n"
    "C. Daily rainfall measurements, 5 observations.\n"
    "D. Daily stock prices with [365] samples.\n"
)

CAUSALITY = (
    "You are given two time series related to river discharge measurements, expressed in m^3/s. "
    "Through causal discovery methods, we aim to identify potential causal relationships between "
    "different measuring stations from time-series data alone. "
    "The time series of 5QZZ is: [0.02, 0.03, 0.04, 0.03], "
    "The time series of SG2W is [0.27, 0.28, 0.30, 0.31]. "
    "Please identify the causal relationships between the two measurement stations? "
    "The data is collected every 12 hours from 2020-05-01 to 2020-05-02 totally 4 points each "
    "series.\n\n\n"
    "Options:\n"
    "A. SG2W is the cause and 5QZZ is the effect.\n"
    "B. 5QZZ is the cause and SG2W is the effect.\n"
    "C. 5QZZ and SG2W are not causal.\n"
)

FORECAST_BOTH = (
    "Over the past 4 hours (from 2015-05-28 12:00:00 to 2015-05-28 15:00:00), the total number "
    "of taxi dropoffs per hour was (it is the cumulative number of dropoffs in the preceding "
    "one-hour window):\n"
    "[22.0, 11.0, 25.0, 12.0]\n\n"
    "During this time, the following significant events took place:\n"
    "2015-05-28 13:00 Arena Event Alpha\n\n"
    "In the next 2 hours, the following events are scheduled:\n"
    "2015-05-28 17:00 Concert Beta\n\n"
    "Based on the patterns and events provided above, please predict the sequence for the next "
    "2 hours from 2015-05-28 16:00:00 to 2015-05-28 17:00:00."
)

FORECAST_NEITHER = (
    "Over the past 4 hours (from 2015-06-02 00:00:00 to 2015-06-02 03:00:00), the total number "
    "of taxi pickups per hour was (it is the cumulative number of pickups in the preceding "
    "one-hour window):\n"
    "[9, 7, 4, 1]\n\n"
    "During this time, no significant events took place.\n\n"
    "In the next 2 hours, no significant events are scheduled.\n\n"
    "Based on the patterns and events provided above, please predict the sequence for the next "
    "2 hours from 2015-06-02 04:00:00 to 2015-06-02 05:00:00."
)

FORECAST_FUTURE_ONLY = FORECAST_NEITHER.replace(
    "In the next 2 hours, no significant events are scheduled.",
    "In the next 2 hours, the following events are scheduled:\n2015-06-02 05:00 Expo Gamma",
)

FORECAST_PAST_ONLY = FORECAST_NEITHER.replace(
    "During this time, no significant events took place.",
    "During this time, the following significant events took place:\n2015-06-02 01:00 Match Delta",
)

DECISION = (
    "You manage a home energy storage system with a battery capacity of 18kWh, current charge "
    "level of 5kWh, maximum charging power of 5kW, and maximum discharging power of 10kW. "
    "Historical 4-hour electricity load (kWh), covering hourly average consumption from "
    "2023-07-28 00:00 to 2023-07-29 23:00 is [0.79, 0.47, 0.56, 0.54]. "
    "Tomorrow's 24-hour electricity pricing: Off-peak rate 0.22 $/kWh (hours 0-14, 20-23), "
    "Peak rate 0.4 $/kWh (hours 15-19). "
    "Based on the historical electricity usage patterns, predict tomorrow's electricity load "
    "and select the optimal 24-hour battery operation strategy:\n\n"
    "Options:\n"
    "A: Charge:{6,13}; Discharge:{15,18}\n"
    "B: Charge:{5,7}; Discharge:{15,16}\n"
    "C: Charge:{9,10}; Discharge:{5,18}\n"
    "D: Charge:{12,21}; Discharge:{17,19}\n\n"
    "    Note: In the options, Charge:{{2,4}} means charging during hour 2 (02:00–03:00) and "
    "hour 4 (04:00–05:00). \n"
    "    Discharge:{{15,18}} means discharging during hour 15 (15:00–16:00) and hour 18 "
    "(18:00–19:00). \n"
    "    In general, the numbers inside {{ }} denote specific hourly slots (0–23), each "
    "representing the one-hour interval starting at that clock time. If the brackets {{ }} are "
    "empty, it means no charging or discharging is scheduled for that action."
)


def _q(
    problem: str,
    task: str,
    gold: str,
    qid: str = "1",
    *,
    system: str | None = None,
) -> Question:
    return Question(
        question_id=qid,
        problem=problem,
        response=gold,
        task_type=task,
        system=system or (FORECAST_SYSTEM if task == "event_aware_forecasting" else CHOICE_SYSTEM),
    )


@pytest.fixture
def cfg():
    return load_config("configs/e3_no_context.yaml")


# ---------------------------------------------------------------- Task 1


def test_task1_all_removes_intro_and_length_only(cfg):
    q = _q(SCENARIO, "scenario_understanding", "C", qid="t1_1")
    (out,), drops = transform([q], level="all", seed=42, cfg=cfg)
    assert drops == {}
    assert out.problem == (
        "Please identify the scenario that most likely created it? "
        "The input series is:[11.45, 11.78, 8.42, 30, 22].\n\n"
        "Options:\n"
        "A. Daily noise complaints over a year.\n"
        "B. Daily avocado sales over six months.\n"
        "C. Daily rainfall measurements, 5 observations.\n"
        "D. Daily stock prices with [365] samples.\n"
    )
    after = parse_problem(out)
    assert after.issues == ()
    assert after.series[0].items == ("11.45", "11.78", "8.42", "30", "22")
    assert after.options == parse_problem(q).options
    assert after.question == parse_problem(q).question


def test_task1_half_removes_exactly_one_unit_and_is_identifiable(cfg):
    seen_removed: set[tuple[str, ...]] = set()
    for i in range(20):
        q = _q(SCENARIO, "scenario_understanding", "C", qid=f"t1_{i}")
        plan = plan_question(q, level="half", seed=42)
        assert plan.available_units == ("intro_framing", "stated_length")
        assert len(plan.removed_units) == 1
        assert plan.effective_removal_ratio == pytest.approx(0.5)
        assert plan.transformed_problem is not None
        seen_removed.add(plan.removed_units)
        if plan.removed_units == ("intro_framing",):
            assert not plan.transformed_problem.startswith("You are given")
            assert "The input length is:5." in plan.transformed_problem
        else:
            assert plan.transformed_problem.startswith("You are given a time series.")
            assert "The input length is:5." not in plan.transformed_problem
        assert (
            parse_problem(q.model_copy(update={"problem": plan.transformed_problem})).issues == ()
        )
    assert seen_removed == {("intro_framing",), ("stated_length",)}


# ---------------------------------------------------------------- Task 2


def test_task2_all_preserves_station_bindings_question_and_options(cfg):
    q = _q(CAUSALITY, "causality_discovery", "B", qid="t2_1")
    (out,), drops = transform([q], level="all", seed=42, cfg=cfg)
    assert drops == {}
    assert out.problem == (
        "The time series of 5QZZ is: [0.02, 0.03, 0.04, 0.03], "
        "The time series of SG2W is [0.27, 0.28, 0.30, 0.31]. "
        "Please identify the causal relationships between the two measurement stations?\n\n\n"
        "Options:\n"
        "A. SG2W is the cause and 5QZZ is the effect.\n"
        "B. 5QZZ is the cause and SG2W is the effect.\n"
        "C. 5QZZ and SG2W are not causal.\n"
    )
    after = parse_problem(out)
    assert after.issues == ()
    assert [s.items for s in after.series] == [s.items for s in parse_problem(q).series]
    assert after.question == parse_problem(q).question
    assert after.options == parse_problem(q).options


def test_task2_half_uses_floor_rule_one_of_three():
    seen: set[tuple[str, ...]] = set()
    for i in range(30):
        q = _q(CAUSALITY, "causality_discovery", "B", qid=f"t2_{i}")
        plan = plan_question(q, level="half", seed=42)
        assert plan.available_units == ("domain_units_intro", "method_framing", "sampling_metadata")
        assert len(plan.removed_units) == 1
        assert len(plan.kept_units) == 2
        assert plan.effective_removal_ratio == pytest.approx(1 / 3)
        assert plan.transformed_problem is not None
        assert "The time series of 5QZZ is: [0.02, 0.03, 0.04, 0.03]" in plan.transformed_problem
        assert "The time series of SG2W is [0.27, 0.28, 0.30, 0.31]." in plan.transformed_problem
        assert "Please identify the causal relationships between the two measurement stations?" in (
            plan.transformed_problem
        )
        seen.add(plan.removed_units)
    assert seen == {("domain_units_intro",), ("method_framing",), ("sampling_metadata",)}


# ---------------------------------------------------------------- Task 3


@pytest.mark.parametrize(
    ("problem", "expected_presence"),
    [
        (FORECAST_BOTH, "both"),
        (FORECAST_FUTURE_ONLY, "future_only"),
        (FORECAST_PAST_ONLY, "past_only"),
        (FORECAST_NEITHER, "neither"),
    ],
    ids=["both", "future_only", "past_only", "neither"],
)
def test_task3_all_and_event_presence_tracking(cfg, problem, expected_presence):
    q = _q(problem, "event_aware_forecasting", "[19.0, 27.0]", qid=f"t3_{expected_presence}")
    plan = plan_question(q, level="all", seed=42)
    assert plan.event_presence == expected_presence
    assert plan.available_units == ("domain_header", "past_events", "future_events")
    assert plan.removed_units == ("domain_header", "past_events", "future_events")
    assert plan.effective_removal_ratio == pytest.approx(1.0)
    (out,), drops = transform([q], level="all", seed=42, cfg=cfg)
    assert drops == {}
    orig_parsed = parse_problem(q)
    expected_series = q.problem[orig_parsed.series[0].start : orig_parsed.series[0].end]
    assert out.problem == f"{expected_series}\n\n{orig_parsed.question}"
    after = parse_problem(out)
    assert after.issues == ()
    assert after.series[0].items == orig_parsed.series[0].items
    assert after.question == orig_parsed.question


def test_task3_half_removes_one_of_three_blocks():
    seen: set[tuple[str, ...]] = set()
    for i in range(30):
        q = _q(FORECAST_BOTH, "event_aware_forecasting", "[19.0, 27.0]", qid=f"t3_{i}")
        plan = plan_question(q, level="half", seed=42)
        assert len(plan.removed_units) == 1
        assert plan.effective_removal_ratio == pytest.approx(1 / 3)
        assert plan.transformed_problem is not None
        assert "[22.0, 11.0, 25.0, 12.0]" in plan.transformed_problem
        assert "next 2 hours from 2015-05-28 16:00:00 to 2015-05-28 17:00:00." in (
            plan.transformed_problem
        )
        seen.add(plan.removed_units)
        assert (
            parse_problem(q.model_copy(update={"problem": plan.transformed_problem})).issues == ()
        )
    assert seen == {("domain_header",), ("past_events",), ("future_events",)}


# ---------------------------------------------------------------- Task 4 (Policy 4A)


def test_task4_all_policy_4a_pure_span_deletion_and_date_only_removal(cfg):
    q = _q(DECISION, "decision_making", "B", qid="t4_1")
    (out,), drops = transform([q], level="all", seed=42, cfg=cfg)
    assert drops == {}
    # Pure span deletion keeps lowercase "battery" and removes only YYYY-MM-DD dates.
    assert out.problem.startswith(
        "battery capacity of 18kWh, current charge level of 5kWh, maximum charging power of "
        "5kW, and maximum discharging power of 10kW. "
        "Historical 4-hour electricity load (kWh), covering hourly average consumption from "
        "00:00 to 23:00 is [0.79, 0.47, 0.56, 0.54]. "
        "Tomorrow's 24-hour electricity pricing: Off-peak rate 0.22 $/kWh (hours 0-14, 20-23), "
        "Peak rate 0.4 $/kWh (hours 15-19). "
    )
    assert "You manage a home energy storage system" not in out.problem
    assert "2023-07-28" not in out.problem
    assert "2023-07-29" not in out.problem
    assert "from 00:00 to 23:00 is [0.79, 0.47, 0.56, 0.54]." in out.problem
    assert "Note: In the options, Charge:{{2,4}}" in out.problem
    assert "If the brackets {{ }} are empty" in out.problem
    after = parse_problem(out)
    assert after.issues == ()
    assert after.series[0].items == ("0.79", "0.47", "0.56", "0.54")
    assert after.options == parse_problem(q).options
    assert after.question == parse_problem(q).question


def test_task4_half_treats_both_dates_as_one_logical_unit():
    seen: set[tuple[str, ...]] = set()
    for i in range(20):
        q = _q(DECISION, "decision_making", "B", qid=f"t4_{i}")
        plan = plan_question(q, level="half", seed=42)
        assert plan.available_units == ("role_framing", "calendar_dates")
        assert len(plan.removed_units) == 1
        assert plan.effective_removal_ratio == pytest.approx(0.5)
        assert plan.transformed_problem is not None
        seen.add(plan.removed_units)
        if plan.removed_units == ("role_framing",):
            assert plan.transformed_problem.startswith("battery capacity of 18kWh")
            assert "2023-07-28 00:00 to 2023-07-29 23:00" in plan.transformed_problem
        else:
            assert plan.transformed_problem.startswith("You manage a home energy storage system")
            assert "2023-07-28" not in plan.transformed_problem
            assert "2023-07-29" not in plan.transformed_problem
            assert "from 00:00 to 23:00 is [0.79, 0.47, 0.56, 0.54]." in plan.transformed_problem
        assert "Note: In the options, Charge:{{2,4}}" in plan.transformed_problem
    assert seen == {("role_framing",), ("calendar_dates",)}


# ---------------------------------------------------------------- Contract, determinism, drops


@pytest.mark.parametrize("level", ["half", "all"])
def test_passes_common_transform_contract_all_four_tasks(level):
    cfg = load_config("configs/e3_no_context.yaml", [f"condition.level={level}"])
    qs = [
        _q(SCENARIO, "scenario_understanding", "C", qid="1_t1"),
        _q(CAUSALITY, "causality_discovery", "B", qid="2_t2"),
        _q(FORECAST_BOTH, "event_aware_forecasting", "[19.0, 27.0]", qid="3_t3"),
        _q(DECISION, "decision_making", "B", qid="4_t4"),
        _q(
            "No series here. Please identify it?\n\nOptions:\nA. x\nB. y\n",
            "scenario_understanding",
            "A",
            qid="5_bad",
        ),
    ]
    out, drops, counts = run_transform(transform, qs, cfg)
    assert [q.question_id for q in out] == ["1_t1", "2_t2", "3_t3", "4_t4"]
    assert drops == {"parser_issue:no_series": 1}
    assert counts == {"changed": 4, "unchanged": 0, "dropped": 1}
    assert [q.response for q in out] == ["C", "B", "[19.0, 27.0]", "B"]


def test_deterministic_and_order_independent(cfg):
    qs = [
        _q(SCENARIO, "scenario_understanding", "C", qid="q1"),
        _q(CAUSALITY, "causality_discovery", "B", qid="q2"),
        _q(FORECAST_BOTH, "event_aware_forecasting", "[1, 2]", qid="q3"),
        _q(DECISION, "decision_making", "B", qid="q4"),
    ]
    out1, _ = transform(qs, level="half", seed=42, cfg=cfg)
    out2, _ = transform(list(reversed(qs)), level="half", seed=42, cfg=cfg)
    by_id_1 = {q.question_id: q.problem for q in out1}
    by_id_2 = {q.question_id: q.problem for q in out2}
    assert by_id_1 == by_id_2

    plans = plan_questions(qs, level="half", seed=42)
    assert {p.question_id: p.transformed_problem for p in plans} == by_id_1


@pytest.mark.parametrize(
    ("problem", "task", "gold", "expected_drop"),
    [
        (
            "No numbers. Please identify it?\n\nOptions:\nA. x\nB. y\n",
            "scenario_understanding",
            "A",
            "parser_issue:no_series",
        ),
        (
            "Series [1, 2]. Please identify it?\n\nChoices:\nA. x\nB. y\n",
            "scenario_understanding",
            "A",
            "parser_issue:options_not_found",
        ),
        (
            "Series [1, 2]. Please identify it?\n\nOptions:\nA. x\nC. y\n",
            "scenario_understanding",
            "A",
            "parser_issue:options_not_consecutive",
        ),
        (
            "Series [1,2, 3]. Please identify it?\n\nOptions:\nA. x\nB. y\n",
            "scenario_understanding",
            "A",
            "parser_issue:irregular_series_format",
        ),
        (
            "Series [1, 2]. Statement without a question.\n\nOptions:\nA. x\nB. y\n",
            "scenario_understanding",
            "A",
            "parser_issue:question_not_found",
        ),
        (
            "Custom intro. Please identify the scenario? [1, 2, 3].\n\nOptions:\nA. x\nB. y\n",
            "scenario_understanding",
            "A",
            "unmatched_task_template",
        ),
        (
            DECISION.split("\n\n    Note:")[0],
            "decision_making",
            "B",
            "unmatched_task_template",
        ),
        (
            CAUSALITY.replace("expressed in m^3/s.", "in unknown units."),
            "causality_discovery",
            "B",
            "unmatched_task_template",
        ),
        (
            CAUSALITY.replace("The data is collected", "Collected"),
            "causality_discovery",
            "B",
            "unmatched_task_template",
        ),
        (
            FORECAST_BOTH.replace("Over the past 4 hours", "Past 4 hours"),
            "event_aware_forecasting",
            "[1, 2]",
            "unmatched_task_template",
        ),
        (
            FORECAST_BOTH.replace("In the next 2 hours,", "Next 2 hours:"),
            "event_aware_forecasting",
            "[1, 2]",
            "unmatched_task_template",
        ),
        (
            DECISION.replace("Tomorrow's 24-hour electricity pricing:", "Pricing:"),
            "decision_making",
            "B",
            "unmatched_task_template",
        ),
    ],
    ids=[
        "no_series",
        "options_not_found",
        "options_not_consecutive",
        "irregular_series_format",
        "question_not_found",
        "unmatched_t1",
        "missing_t4_note",
        "unmatched_t2_intro",
        "unmatched_t2_sampling",
        "unmatched_t3_header",
        "unmatched_t3_future",
        "unmatched_t4_pricing",
    ],
)
def test_unsafe_or_unmatched_questions_are_dropped_with_named_reasons(
    cfg, problem, task, gold, expected_drop
):
    q = _q(problem, task, gold, qid="bad")
    out, drops = transform([q], level="half", seed=42, cfg=cfg)
    assert out == []
    assert drops == {expected_drop: 1}
    assert expected_drop in DROP_REASONS


def test_non_blocking_length_mismatch_still_transforms(cfg):
    mismatched = SCENARIO.replace("The input length is:5.", "The input length is:99.")
    q = _q(mismatched, "scenario_understanding", "C", qid="mismatch")
    assert parse_problem(q).issues == ("length_mismatch",)
    (out,), drops = transform([q], level="all", seed=42, cfg=cfg)
    assert drops == {}
    assert "The input length is:" not in out.problem


def test_defensive_drop_guards_no_removable_and_protected_overlap(cfg, monkeypatch):
    q = _q(SCENARIO, "scenario_understanding", "C", qid="guard")

    monkeypatch.setattr(
        remove_context,
        "extract_context_units",
        lambda _q, _p=None: TaskExtraction(units=(), protected=()),
    )
    out, drops = transform([q], level="all", seed=42, cfg=cfg)
    assert out == [] and drops == {"no_removable_context": 1}

    monkeypatch.setattr(
        remove_context,
        "extract_context_units",
        lambda _q, _p=None: TaskExtraction(
            units=(ContextUnit("bad", (TextSpan(0, 10),)),),
            protected=(TextSpan(5, 15),),
        ),
    )
    out, drops = transform([q], level="all", seed=42, cfg=cfg)
    assert out == [] and drops == {"protected_span_violation": 1}


def test_constants_and_span_validation():
    assert "no_series_found" not in DROP_REASONS
    assert set(BLOCKING_ISSUES) <= ISSUES.keys()
    assert {f"parser_issue:{k}" for k in BLOCKING_ISSUES} <= DROP_REASONS.keys()
    assert set(CONTEXT_RULES) == set(TASKS)
    assert select_units([], level="half", seed=42, question_id="x") == ()

    with pytest.raises(ValueError, match="invalid span"):
        TextSpan(5, 5)
    with pytest.raises(ValueError, match="at least one span"):
        ContextUnit("empty", ())
    with pytest.raises(ValueError, match="overlapping spans"):
        ContextUnit("overlap", (TextSpan(0, 5), TextSpan(4, 9)))


def test_input_immutability_and_invalid_level_rejected(cfg):
    q = _q(SCENARIO, "scenario_understanding", "C", qid="imm")
    transform([q], level="all", seed=42, cfg=cfg)
    assert q.problem == SCENARIO

    with pytest.raises(ValueError, match="unknown level"):
        transform([q], level="none", seed=42, cfg=cfg)
    with pytest.raises(ValueError, match="unknown level"):
        plan_question(q, level="none", seed=42)
    with pytest.raises(ValueError, match="unknown level"):
        select_units([ContextUnit("u", (TextSpan(0, 1),))], level="none", seed=42, question_id="1")


def test_extract_context_units_works_without_preparsed_problem():
    q = _q(DECISION, "decision_making", "B", qid="t4_direct")
    extraction = extract_context_units(q)
    assert extraction is not None
    assert [u.name for u in extraction.units] == ["role_framing", "calendar_dates"]
    assert len(extraction.units[1].spans) == 2
