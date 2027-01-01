"""P4-01 Task 4 error analysis. Every question and answer here is SYNTHETIC."""

import json

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem
from timeomni_t3.hamidreza import task4_analysis as t4
from timeomni_t3.hamidreza import task4_errors as te
from timeomni_t3.shared import stats

# Peak hours 15-19. Day 1 is flat; day 2 rises, so a move by one hour changes every value.
DAY1 = [1.0] * 24
DAY2 = [float(h) for h in range(24)]
# With day 2 as the forecast: A = 15 + 19 = 34, B = 17 + 18 = 35 (best), C = 15 + 16 = 31,
# D discharges off-peak. As spans: A = 15 + … + 19 = 85 (best), B = 35, C = 31.
OPTIONS = {"A": "15,19", "B": "17,18", "C": "15,16", "D": "11,16"}


def _question(i=0, gold="B", options=None, day1=DAY1, day2=DAY2):
    opts = "\n".join(
        f"{k}: Charge:{{1,2}}; Discharge:{{{v}}}" for k, v in (options or OPTIONS).items()
    )
    return Question(
        question_id=f"{i}_decision_making_test",
        problem=(
            "SYNTHETIC. Historical load from 2023-07-24 00:00 to 2023-07-25 23:00 is "
            f"{[*day1, *day2]}. Pricing: Off-peak rate 0.22 $/kWh (hours 0-14, 20-23), "
            f"Peak rate 0.54 $/kWh (hours 15-19).\n\nOptions:\n{opts}\n"
        ),
        response=gold,
        task_type=t4.TASK,
        domain="energy_battery_arbitrage",
        system="SYNTHETIC",
    )


def _text(letter, hours, loads, method="mirroring the last day", sections=True):
    step1 = "\n".join(f"{h}: {v}" for h, v in loads.items())
    calc = "\n".join(f"Hour {h}: load" for h in hours)
    body = f"Option {letter}:\nCharge: hours 1,2\nDischarge: hours\n{calc}\n" if sections else ""
    return (
        f"Step 1. Forecast by {method}.\n{step1}\nStep 2. Check.\n"
        f"Step 3. Compare.\n{body}<answer>{letter}</answer>"
    )


RIGHT = {h: float(h) for h in range(15, 20)}
LATE = {h: float(h + 1) for h in range(15, 20)}  # right values, one hour early
SPAN_A = [15, 16, 17, 18, 19]


def _answer(letter, hours, loads=RIGHT, q=None, **kw):
    q = q or _question()
    item = ScoredItem(
        **q.model_dump(exclude={"source_category"}),
        pred_rat=_text(letter, hours, loads, **kw),
        reward=float(letter == q.response),
        is_valid=True,
    )
    return t4.Answer(q, item, t4.classify(item))


def _read(*args, **kw):
    r = te.read_answer(_answer(*args, **kw))
    assert r is not None
    return r


# ---------------------------------------------------------------- question and rule


def test_question_is_parsed():
    p = te.parse_question(_question())
    assert len(p.load) == 48 and p.peak == set(range(15, 20))
    assert p.options["A"] == ({1, 2}, {15, 19})
    assert p.usable == ["A", "B", "C"]  # D discharges at hour 11


def test_option_that_charges_at_peak_is_not_usable():
    q = _question()
    q = q.model_copy(update={"problem": q.problem.replace("A: Charge:{1,2}", "A: Charge:{1,15}")})
    assert te.parse_question(q).usable == ["B", "C"]


@pytest.mark.parametrize(("old", "new"), [("Peak rate", "Price"), ("D: ", "E: "), ("[1.0, ", "[")])
def test_unexpected_question_is_an_error(old, new):
    q = _question()
    with pytest.raises(te.AnalysisError, match="0_decision_making_test"):
        te.parse_question(q.model_copy(update={"problem": q.problem.replace(old, new)}))


def test_rule_variants():
    # Day 1 is high at 15 and 19, day 2 at 17 and 18, so each forecast can pick differently.
    day1, day2 = [0.0] * 24, [0.0] * 24
    day1[15], day1[19], day2[17], day2[18], day2[16] = 5.0, 5.0, 4.0, 4.0, 3.0
    p = te.parse_question(_question(day1=day1, day2=day2))
    pick = lambda m, **kw: te.best_options(p, dict(enumerate(p.forecast(m))), **kw)  # noqa: E731
    assert p.forecast("mean")[15] == 2.5
    assert pick("mean") == ["A"] and pick("last day") == ["B"] and pick("larger") == ["A"]
    assert pick("last day", as_span=True) == ["A"]


def test_tied_options_share_the_point():
    q = _question(day1=[1.0] * 24, day2=[1.0] * 24)
    table = te.rule_table([t4.Answer(q, None, "missing")], [])
    assert table["mean, listed"]["ties"] == 1
    assert table["mean, listed"]["accuracy"] == pytest.approx(100 / 3)
    assert table["mean, listed"]["model_agrees"] is None
    assert table["mean, span"]["accuracy"] == 0.0  # as a span, A is larger than the gold B
    assert table["random usable option"]["accuracy"] == pytest.approx(100 / 3)


# ---------------------------------------------------------------- reading an answer


def test_span_is_found_in_the_chosen_option_only():
    assert _read("A", SPAN_A).hours == te.SPAN
    assert _read("A", [15, 19]).hours == te.LISTED
    assert _read("B", [17, 18]).hours == te.LISTED
    assert _read("A", [15, 19], sections=False).hours is None
    listed = _answer("A", [15, 19]).item.pred_rat.replace(
        "Option A:", "Option C:\nDischarge: 15,16,17\nOption A:"
    )
    assert te.hours_read(listed, "A", te.Option(frozenset({1}), frozenset({15, 19}))) == te.LISTED


WIDE = te.Option(frozenset({3, 8}), frozenset({15, 18}))


def _hours(calc, option=WIDE):
    """The hours read for option A from the calculation in step 3, or None."""
    return te.used_hours(f"Step 3. Compare.\n{calc}\n<answer>A</answer>", {"A": option}).get("A")


CALC = "Option A:\nDischarge: hours 15,16,17,18 (each up to 10 kWh)\nHour 15: 0.3\n"
RECAP = "Now, calculate savings for each:\nOption A:\n8.37 kWh × 0.32 = $2.678\n"


def test_later_recap_does_not_remove_the_hours():
    assert _hours(CALC + RECAP) == {15, 16, 17, 18}
    assert _hours(CALC + RECAP + "Highest saving: Option A") == {15, 16, 17, 18}
    assert te.hours_read("Step 3.\n" + CALC + RECAP, "A", WIDE) == te.SPAN
    listed = CALC.replace("15,16,17,18", "15,18")
    assert te.hours_read("Step 3.\n" + listed + RECAP, "A", WIDE) == te.LISTED


def test_recap_alone_is_unknown_and_not_a_correct_reading():
    assert _hours(RECAP) is None
    assert te.hours_read("Step 3.\n" + RECAP, "A", WIDE) is None


def test_sections_that_disagree_or_miss_a_listed_hour_are_unknown():
    span_part, listed = "Option A:\nDischarge: 15,16,17,18\n", "Option A:\nDischarge: 15,18\n"
    for text in (span_part + listed, listed + span_part, "Option A:\nDischarge: 15\n"):
        assert te.hours_read("Step 3.\n" + text, "A", WIDE) is None
    assert te.hours_read("Step 3.\n" + listed + listed, "A", WIDE) == te.LISTED
    assert _hours(listed + "Option A:\nHour 15: 0.3 × 0.32") == {15, 18}


def _reading(listed, written):
    option = te.Option(frozenset({3, 8}), frozenset(listed))
    return te.hours_read(f"Step 3.\nOption A:\nDischarge: {written}\n", "A", option)


@pytest.mark.parametrize(
    ("listed", "written", "reading"),
    [
        ({16, 18}, "16,17,18", te.SPAN),
        ({15, 19}, "15,16,17,18,19", te.SPAN),
        ({16, 18}, "15,16,17,18,19", te.SPAN),  # beyond the interval, but all of it
        ({16, 18}, "16,18", te.LISTED),
        ({15, 16}, "15,16", te.LISTED),
        ({15, 16}, "15,16,19", te.LISTED),  # nothing lies between 15 and 16
        # The layouts of three real answers: the last listed hour is replaced by a neighbour.
        ({16, 18}, "16,17 (each up to 10kWh, but limited by load)", te.SUBSTITUTED),
        ({16, 18}, "16,17\n- Hour 16: min(4.87,10)=4.87kWh\n- Hour 17: 3.28kWh", te.SUBSTITUTED),
        ({15, 17}, "15,16", te.SUBSTITUTED),
        ({16, 18}, "17,18", te.SUBSTITUTED),
        ({16, 18}, "18,19", te.SUBSTITUTED),  # the other hour need not lie in between
        ({15, 16}, "15,17", te.SUBSTITUTED),
        ({16, 18}, "16", None),  # one listed hour, no replacement
        ({16, 18}, "17", None),
        ({16, 18}, "15,19", None),  # no listed hour kept
        ({15, 19}, "15,16,19", None),  # only part of the hours in between
        ({15, 19}, "15,16,17", None),
    ],
)
def test_span_listed_or_substituted_hours(listed, written, reading):
    assert _reading(listed, written) == reading


def test_substitution_is_not_a_span_in_the_summary():
    q = _question(options={**OPTIONS, "A": "15,17"})
    answers = [
        _answer("A", hours, q=q.model_copy(update={"question_id": f"{i}_decision_making_test"}))
        for i, hours in enumerate(([15, 16, 17], [15, 16], [15, 17], [15]))
    ]
    run = te.summarise_run(answers)
    assert {k: v["n"] for k, v in run["span"].items()} == {
        "read as a span": 1,
        "read as listed": 1,
        "an hour substituted": 1,
        "not readable": 1,
    }
    assert run["wrong_with_span"]["n"] == 1


@pytest.mark.parametrize(
    "line",
    [
        "Option A: Discharge {15,16,17} (loads: 0.06, 0.04, 0.0)",
        "Option A: Discharge at 15,16,17 (loads: 1.56, 0.64, 0.1)",
        "Option A:\nDischarge at 15 (0.8 kWh), 16 (0.15 kWh), 17 (0.0 kWh):",
        "Option A:\n- Discharge hours: 15, 16 and 17",
        "Option A:\nDischarge hours:\n- Hour 15: 1.2\n- Hour 16: 0.4\n- Hour 17: 2.9",
        "Option A: Discharge at hour 15 (load=1.0), hour 16 (0.0), hour 17 (0.02):",
    ],
)
def test_layouts_of_hour_lists(line):
    assert _hours(line) == {15, 16, 17}


@pytest.mark.parametrize(
    "line",
    [
        "Total discharge: 3.86+1.31 = 5.17 kWh",
        "Discharge: 3.86 kWh",
        "Discharge: 12.27 kWh",
        "Discharge: 0.54+0.62 = 1.16 kWh",
        "Discharge: 10 kWh",
        "Total discharge: 15 kWh",
        "Energy left after discharge: 15-9.71 = 5.29 kWh",
        "After discharge: 15 - 2.69 = 12.31 kWh",
        "Discharge: 3 × 5 = 15 kWh",
        "Discharge up to 10 kW per hour",
        "Discharge at 24, 25",
        "Total discharge: 16 (kWh)",
        "SoC after discharge: 16 (enough)",
        "Hour 16.5: 2.0",
    ],
)
def test_quantities_are_not_hours(line):
    assert _hours(f"Option A:\n{line}") is None
    assert _hours(f"Option A:\nDischarge: 15,18\n{line}") == {15, 18}


def test_hours_0_to_23_are_read_and_charging_hours_are_not():
    night = te.Option(frozenset({3}), frozenset({0, 23}))
    assert _hours("Option A:\nHour 3: +5 kWh\nDischarge: 0,23", night) == {0, 23}
    assert _hours("Option A:\nHour 3: +5 kWh\nHour 8: +5 kWh") is None


def test_total_before_the_hours_does_not_break_the_comparison():
    # Real layout: "Discharge at" with the hours below it, then a decimal total.
    a = _calc("A", {"A": "15,16,17,18,19", "B": "17,18", "C": "15,16"})
    text = a.answer.item.pred_rat.replace(
        "Discharge: 15,16\n",
        "Discharge at\n- Hour 15: 15.0\n- Hour 16: 16.0\nTotal discharge: 3.86+27.14 = 31.0 kWh\n",
    )
    item = a.answer.item.model_copy(update={"pred_rat": text})
    r = te.read_answer(t4.Answer(a.answer.question, item, a.answer.cls))
    assert te.used_hours(text, r.problem.options)["C"] == {15, 16}
    assert r.follows_own_reading() is True


def test_span_includes_both_ends():
    assert te.span(frozenset({16, 19})) == {16, 17, 18, 19}
    assert te.span(frozenset()) == frozenset()


def test_only_the_calculation_in_step_3_is_read():
    text = "Step 2. Check.\nOption A:\nDischarge: 15,16,17\nStep 3. Compare.\n"
    option = te.Option(frozenset({1}), frozenset({15, 19}))
    assert te.hours_read(text, "A", option) is None
    assert te.hours_read(text + "Option A:\nDischarge: 15,19", "A", option) == te.LISTED


def test_the_last_step_3_counts():
    text = "Step 3. Draft.\nOption A:\nDischarge: 15,16,17,18,19\nStep 3. Compare.\n"
    option = te.Option(frozenset({1}), frozenset({15, 19}))
    assert te.hours_read(text + "Option A:\nDischarge: 15,19", "A", option) == te.LISTED


@pytest.mark.parametrize(
    ("change", "result"),
    [(0.005, "right"), (0.01, "other"), (0.5, "other"), (1.0, "one hour off")],
)
def test_loads_match_to_two_decimals(change, result):
    loads = {h: h + change for h in range(15, 20)}
    assert _read("A", SPAN_A, loads=loads).loads == result


def test_loads_moved_to_an_earlier_hour_are_one_hour_off():
    early = {h: float(h - 1) for h in range(15, 20)}
    assert _read("A", SPAN_A, loads=early).loads == "one hour off"
    two = {h: float(h - 2) for h in range(15, 20)}
    assert _read("A", SPAN_A, loads=two).loads == "other"


def test_forecast_method_and_loads():
    assert _read("A", SPAN_A).method == "last day"
    r = _read("A", SPAN_A, method="taking the maximum of both days")
    assert r.method == "larger" and r.loads == "right"
    assert _read("A", SPAN_A, method="a guess").loads == "unreadable"
    assert _read("A", SPAN_A, loads={15: 15.0}).loads == "unreadable"
    assert _read("A", SPAN_A, loads=LATE).loads == "one hour off"
    assert _read("A", SPAN_A, loads={**RIGHT, 17: 3.0}).loads == "other"
    assert te.forecast_method("no steps, mirror") is None


def test_loads_given_as_a_list():
    peak = frozenset(range(15, 20))
    assert te.stated_loads("Peak loads: [1.5, 2, 3, 4, 5]\nStep 2", peak) == {
        15: 1.5, 16: 2.0, 17: 3.0, 18: 4.0, 19: 5.0,
    }  # fmt: skip
    assert te.stated_loads("Peak hours: [15, 16, 17, 18, 19]\nStep 2", peak) is None


def test_missing_or_other_answers_are_not_read():
    q = _question()
    assert te.read_answer(t4.Answer(q, None, "missing")) is None
    item = _answer("A", SPAN_A).item.model_copy(update={"pred_rat": "<answer>Z</answer>"})
    assert te.read_answer(t4.Answer(q, item, "incorrect")) is None


# ---------------------------------------------------------------- error types


def test_error_types():
    assert te.error_type(_read("A", SPAN_A), te.SPAN) == "hour span, decisive"
    # Miscopied loads make B best (3 + 3), the correct ones C.
    q = _question(options={**OPTIONS, "C": "18,19"})
    r = _read("A", SPAN_A, loads={15: 0.0, 16: 0.0, 17: 9.0, 18: 9.0, 19: 0.0}, q=q)
    assert te.error_type(r, te.SPAN) == "hour span, decisive only with the miscopied loads"
    r = _read("A", SPAN_A, q=q)  # listed hours give C, not the gold B
    assert te.error_type(r, te.SPAN) == "hour span, not decisive alone"
    assert te.error_type(_read("C", [15, 16], loads=LATE), te.LISTED) == "loads miscopied"
    assert (
        te.error_type(_read("C", [15, 16]), te.LISTED)
        == "consistent with its own forecast, gold differs"
    )
    assert te.error_type(_read("C", [15, 16]), te.SLIP) == "calculation or copying slip"


def test_answer_without_a_recorded_reading_is_not_classified():
    assert te.error_type(_read("A", SPAN_A), None) == "not classified"
    unreadable = _read("C", [15, 16], loads={})
    assert te.error_type(unreadable, te.LISTED) == "not classified"


def test_wrong_sums_allow_for_rounding():
    assert te.wrong_sums("1.78+1.31+1.94 = 4.03") == ["1.78+1.31+1.94 = 4.03, not 5.03"]
    assert te.wrong_sums("Total: 1.25 + 2.50 = 3.75 kWh. 2.41+1.91+1.63 = 6.0") == []
    assert te.wrong_sums("2.50+3.38 = 5.8, then 2.50+3.38 = 5.8") == ["2.50+3.38 = 5.8, not 5.88"]
    assert te.wrong_sums("2 + 2 = 5 hours") == []  # whole numbers are hours or battery steps


def _calc(letter, hours):
    """An answer that shows the calculation of all three usable options."""
    a = _answer(letter, [])
    calc = "".join(f"Option {k}:\nDischarge: {v}\n" for k, v in hours.items())
    text = a.item.pred_rat.partition("Step 3")[0] + f"Step 3. Compare.\n{calc}"
    item = a.item.model_copy(
        update={"pred_rat": f"{text}Best is hour 19.\n<answer>{letter}</answer>"}
    )
    return te.read_answer(t4.Answer(a.question, item, a.cls))


def test_choice_against_the_answers_own_hours_and_loads():
    span_a = {"A": "15,16,17,18,19", "B": "17,18", "C": "15,16"}
    r = _calc("A", span_a)
    assert te.used_hours(r.answer.item.pred_rat, r.problem.options)["C"] == {15, 16}
    assert _calc("A", span_a).follows_own_reading() is True
    assert _calc("B", span_a).follows_own_reading() is False
    assert _calc("A", {**span_a, "C": "14,15"}).follows_own_reading() is None  # no load for 14
    assert _read("A", SPAN_A).follows_own_reading() is None  # B and C are not calculated


def test_main_error_sufficient_corrects_one_error_only():
    # With the listed hours, the stated loads give B and the correct ones C.
    q = _question(options={**OPTIONS, "C": "18,19"})
    loads = {15: 0.0, 16: 0.0, 17: 9.0, 18: 9.0, 19: 0.0}
    r = _read("A", SPAN_A, loads=loads, q=q)
    assert te.main_error_sufficient(r, te.error_type(r, te.SPAN)) is True
    assert r.best_with_correct_loads() == ["C"]  # not the gold B: only one error is corrected
    assert te.main_error_sufficient(r, "calculation or copying slip") is True
    assert te.main_error_sufficient(r, "loads miscopied") is False
    assert te.main_error_sufficient(_read("C", [15, 16], loads=LATE), "loads miscopied") is True
    r = _read("A", SPAN_A, q=q)
    assert te.main_error_sufficient(r, te.error_type(r, te.SPAN)) is False
    for kind in ("consistent with its own forecast, gold differs", "not classified"):
        assert te.main_error_sufficient(r, kind) is None


def test_each_model_has_its_own_sample():
    def run():
        return [_answer("A", SPAN_A, q=_question(i)) for i in range(20)]

    first = {("m1", "id"): run(), ("m1", "ood"): run()}
    alone = te.sampled_errors(first, k=6, seed=42)
    both = te.sampled_errors(
        {("m0", "id"): run(), **first, ("m2", "id"): run(), ("m2", "ood"): run()}, k=6, seed=42
    )
    assert len(alone) == 6 and [s for s in both if s["model"] == "m1"] == alone
    assert {m: sum(s["model"] == m for s in both) for m in ("m0", "m1", "m2")} == {
        "m0": 6, "m1": 6, "m2": 6,
    }  # fmt: skip


def test_sufficiency_table_counts_each_error_once():
    base = {
        "model": "m", "split": "id", "question_id": "1", "hour_reading": te.SPAN, "wrong_sums": [],
        "error_type": "hour span, decisive", "observed_span": True,
        "observed_loads_miscopied": True,
        "main_error_sufficient": True, "gold_with_listed_hours_and_correct_loads": True,
        "choice_follows_own_reading": True,
    }  # fmt: skip
    other = {
        **base, "split": "ood", "question_id": "2", "error_type": "loads miscopied",
        "observed_span": False, "main_error_sufficient": False,
        "gold_with_listed_hours_and_correct_loads": False,
        "wrong_sums": ["1.0+1.0 = 3.0, not 2.00"], "choice_follows_own_reading": False,
    }  # fmt: skip
    md = "\n".join(te.render_sufficiency([base, other]))
    assert "| hour span, decisive | 1 | 1 | 1 | 1 | 1 | 1 |" in md
    assert "| loads miscopied | 1 | 0 | 1 | 0 | 0 | 0 |" in md
    assert "| total | 2 | 1 | 2 | 1 | 1 | 1 |" in md
    assert "by split: id: 1, ood: 0" in md
    unread = {**other, "choice_follows_own_reading": None}
    assert "in 0 of them; 1 can't be checked." in "\n".join(te.render_sufficiency([unread]))
    assert "in 1 of them; 0 can't be checked." in md
    assert "Wrong additions in 1 answers" in md and "- `2` (ood): 1.0+1.0 = 3.0, not 2.00" in md
    assert "hour span, not decisive" not in md  # empty groups are left out


def test_recorded_readings_are_the_two_samples_of_fifteen():
    found = {
        (split, reading): sorted(int(q) for q, r in known.items() if r == reading)
        for (_, split), known in te.HOUR_READING.items()
        for reading in (te.SPAN, te.LISTED, te.SLIP)
    }
    assert found == {
        ("id", te.SPAN): [28, 36, 39, 57, 78, 100, 114, 163, 168, 170],
        ("id", te.LISTED): [44, 142, 156, 175],
        ("id", te.SLIP): [187],
        ("ood", te.SPAN): [136, 200, 202, 232, 238, 249, 257, 263, 267, 270],
        ("ood", te.LISTED): [175, 193, 250],
        ("ood", te.SLIP): [16, 76],
    }


# ---------------------------------------------------------------- summary and command


def test_wrong_with_span_leaves_out_right_answers():
    s = te.summarise_run([_answer("A", SPAN_A, q=_question(gold="A")), _answer("A", SPAN_A)])
    assert s["span"]["read as a span"]["n"] == 2
    assert (s["wrong_with_span"]["n"], s["wrong_with_span"]["of_wrong"]) == (1, 1)


def test_readings_compared_for_options_with_a_gap_only():
    # A = {15,19} has a gap, B = {17,18} has none and can only be read as listed.
    answers = [
        _answer("A", SPAN_A),
        _answer("A", [15, 19], q=_question(gold="A")),
        _answer("B", [17, 18]),
        _answer("B", [17, 18]),
    ]
    s = te.summarise_run(answers)
    assert s["span"]["read as listed"]["n"] == 3
    assert {k: (v["n"], v["share"], v["accuracy"]) for k, v in s["span_gap"].items()} == {
        "read as a span": (1, 50.0, 0.0),
        "read as listed": (1, 50.0, 100.0),
        "an hour substituted": (0, 0.0, None),
        "not readable": (0, 0.0, None),
    }


def test_run_summary():
    answers = [
        _answer("A", SPAN_A),
        _answer("A", SPAN_A, loads={}),
        _answer("B", [17, 18]),
        _answer("B", [17, 18], loads=LATE),
        t4.Answer(_question(), None, "missing"),
    ]
    s = te.summarise_run(answers)
    assert (s["valid"], s["correct"], s["accuracy"], s["standard_error"]) == (4, 2, 50.0, 25.0)
    assert s["wilson95"] == pytest.approx((15.0, 85.0), abs=0.05)
    assert s["span"]["read as a span"] == {"n": 2, "share": 50.0, "correct": 0, "accuracy": 0.0}
    assert s["wrong_with_span"] == {
        "n": 2,
        "of_wrong": 2,
        "listed hours give gold": 1,
        "listed hours don't": 0,
        "loads unreadable": 1,
    }
    assert [s["loads"][k]["n"] for k in ("right", "wrong", "wrong, one hour off")] == [2, 1, 1]
    rule = s["rule"]["last day, listed"]
    assert rule == {"accuracy": 100.0, "ties": 0, "model_agrees": 50.0}


def test_run_without_answers_has_no_rates():
    s = te.summarise_run([t4.Answer(_question(), None, "missing")])
    assert s["accuracy"] is None and s["wilson95"] is None
    assert s["span"]["read as a span"]["share"] is None


@pytest.fixture
def sets(tmp_path, monkeypatch):
    """Four questions per split; the first is wrong (span), the others are right."""
    n = 4
    monkeypatch.setattr(t4, "OFFICIAL_N", {"id": n, "ood": n})
    monkeypatch.setitem(te.HOUR_READING, ("timeomni-1-7b", "id"), {"0": te.SPAN})
    monkeypatch.setitem(te.HOUR_READING, ("timeomni-1-7b", "ood"), {})
    qs = [_question(i) for i in range(n)]
    out = [
        f"data.raw_dir={tmp_path / 'raw'}",
        f"output.dir={tmp_path / 'out'}",
        "model.names=[timeomni-1-7b]",
    ]
    cfg = load_config("configs/e0_reproduction.yaml", out)
    for split in ("id", "ood"):
        raw = tmp_path / "raw" / "timeomni" / f"timeomni1_{split}_test.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps([q.model_dump(mode="json") for q in qs]))
        monkeypatch.setitem(stats.OFFICIAL_SHA256, split, stats.file_sha256(raw))
        items = [_answer("A", SPAN_A, q=qs[0]).item]
        items += [_answer("B", [17, 18], q=q).item for q in qs[1:]]
        folder = run_path(cfg, split, "timeomni-1-7b")
        folder.mkdir(parents=True)
        run = RunSettings(
            experiment="E0_reproduction", person="nioosha", extension="reproduction",
            condition="original", level="na", seed=42, benchmark="timeomni", split=split,
            model="timeomni-1-7b", model_id="SYNTHETIC", question_file="SYNTHETIC.json",
            question_sha256="0" * 64, n_questions=n,
        )  # fmt: skip
        (folder / "run.json").write_text(run.model_dump_json())
        summary = {
            t4.TASK: {
                "overall_score": 0.75, "success_rate": 1.0, "valid_score": 0.75,
                "total_samples": n, "valid_samples": n,
            }
        }  # fmt: skip
        (folder / "scores.json").write_text(
            json.dumps([summary, *(x.model_dump(mode="json") for x in items)])
        )
    return [x for s in out for x in ("--set", s)], cfg


def test_command_writes_the_report_and_leaves_scores_alone(sets, capsys):
    args, cfg = sets
    scores = run_path(cfg, "id", "timeomni-1-7b") / "scores.json"
    before = scores.read_bytes()
    assert te.main(args) == 0
    out = cfg.run_dir / "task4_analysis"
    result = json.loads((out / "task4_errors.json").read_text())
    assert [(s["split"], s["error_type"]) for s in result["sample"]] == [
        ("id", "hour span, decisive"),
        ("ood", "not classified"),  # no recorded reading: never guessed
    ]
    assert result["sample"][0]["gold_with_listed_hours_and_correct_loads"] is True
    md = (out / "task4_errors.md").read_text()
    assert "| timeomni-1-7b/id | 1 | 1 | 1 | 0 | 0 |" in md
    assert "in 1 of 1 classified answers" in md
    assert scores.read_bytes() == before and "wrote" in capsys.readouterr().out


def test_hours_and_loads_are_reported_for_checked_models_only(sets, monkeypatch):
    args, cfg = sets
    assert {"timeomni-1-7b"} == te.TEXT_CHECK_MODELS
    monkeypatch.setattr(te, "TEXT_CHECK_MODELS", frozenset())
    assert te.main(args) == 0
    out = cfg.run_dir / "task4_analysis"
    result = json.loads((out / "task4_errors.json").read_text())
    assert all(r[k] is None for r in result["runs"].values() for k in te.TEXT_CHECKS)
    assert {s["text_check_hours"] for s in result["sample"]} == {None}
    md = (out / "task4_errors.md").read_text()
    assert "not reported for timeomni-1-7b/id, timeomni-1-7b/ood" in md
    assert "read as" not in md and "| timeomni-1-7b/id | 4 | 75.0 |" in md  # accuracy stays


def test_command_reports_a_missing_run(sets, capsys):
    args, cfg = sets
    (run_path(cfg, "ood", "timeomni-1-7b") / "scores.json").unlink()
    assert te.main(args) == 1
    assert "not found" in capsys.readouterr().out
