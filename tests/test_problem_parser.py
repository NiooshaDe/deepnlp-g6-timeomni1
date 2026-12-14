"""Problem parser: one hand-written fake question per task, in the official format."""

import pytest

from timeomni_t3.common.schema import Question
from timeomni_t3.shared.problem_parser import ISSUES, parse_problem, parse_text

SCENARIO = (
    "You are given a time series. Please identify the scenario that most likely created it? "
    "The input series is:[39, 58.5, -1, 0.10].\nThe input length is:4.\n\nOptions:\n"
    "A. Daily rainfall over two years, 730 observations.\n"
    "B. Hourly noise at a festival, 96 samples.\n"
    "C. Restaurant orders during a festival, 4 samples.\n"
    "D. Taxi pick-ups over a year, 365 samples.\n"
)
CAUSALITY = (
    "You are given two time series related to river discharge measurements, expressed in "
    "m^3/s. The time series of 5QZZ is: [4.12, 3.8, 3.44], The time series of SG2W is "
    "[7.55, 7.31, 7]. Please identify the causal relationships between the two measurement "
    "stations? The data is collected every 12 hours from 2020-05-01 to 2020-05-02 totally "
    "3 points each series.\n\n\nOptions:\nA. 5QZZ and SG2W are not causal.\n"
    "B. SG2W is the cause and 5QZZ is the effect.\nC. 5QZZ is the cause and SG2W is the effect.\n"
)
DECISION = (
    "You manage a home energy storage system with a battery capacity of 18kWh. Historical "
    "3-hour electricity load (kWh) is [1.42, 3.16, 2.06]. Off-peak rate 0.22 $/kWh (hours "
    "0-14, 20-23), Peak rate 0.54 $/kWh (hours 15-19). Based on the historical electricity "
    "usage patterns, predict tomorrow's electricity load and select the optimal 24-hour "
    "battery operation strategy:\n\nOptions:\nA: Charge:{2,3}; Discharge:{15,16}\n"
    "B: Charge:{10,14}; Discharge:{17,18}\nC: Charge:{1,10}; Discharge:{4,17}\n"
    "D: Charge:{0,3}; Discharge:{16,19}\n\n    Note: Charge:{{2,4}} means hours 2 and 4.\n"
)
FORECAST = (
    "Over the past 4 hours (from 2015-05-17 12:00:00 to 2015-05-17 15:00:00), the total "
    "number of taxi pickups per hour was:\n[26, 22, 9, 6]\n\nDuring this time, no significant "
    "events took place.\n\nBased on the patterns and events provided above, please predict "
    "the sequence for the next 2 hours."
)
SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"


def _question(problem: str, task: str, gold: str) -> Question:
    return Question(
        question_id=f"1_{task}_test", problem=problem, response=gold, task_type=task, system=SYSTEM
    )


CASES = [
    # problem, task, gold, series lengths, options, question start, stated lengths
    (SCENARIO, "scenario_understanding", "C", [4], "ABCD", "Please identify the scenario", [4]),
    (CAUSALITY, "causality_discovery", "B", [3, 3], "ABC", "Please identify the causal", [3]),
    (DECISION, "decision_making", "A", [3], "ABCD", "Based on the historical", [3]),
    (FORECAST, "event_aware_forecasting", "[1, 2]", [4], "", "Based on the patterns", [4]),
]


@pytest.mark.parametrize(
    ("problem", "task", "gold", "lens", "letters", "q_start", "stated"),
    CASES,
    ids=["scenario", "causality", "decision", "forecast"],
)
def test_official_formats(problem, task, gold, lens, letters, q_start, stated):
    p = parse_problem(_question(problem, task, gold))
    assert p.issues == ()
    assert [len(s.items) for s in p.series] == lens
    assert "".join(p.options) == letters
    assert p.question.startswith(q_start)
    assert [m.value for m in p.length_mentions] == stated
    # Round trip: nothing lost, nothing added; every series rebuilds from its own items.
    assert p.rebuild() == problem
    assert all(s.format(s.items) == problem[s.start : s.end] for s in p.series)
    # The question and the options never leak into the context pieces.
    assert not any(p.question in c for c in p.context)
    assert all(text not in " ".join(p.context) for text in p.options.values())


def test_values_keep_their_original_text():
    p = parse_text(SCENARIO, choice=True)
    (s,) = p.series
    assert s.items == ("39", "58.5", "-1", "0.10")
    assert s.values == (39.0, 58.5, -1.0, 0.1)
    assert s.sep == ", "


def test_options_keep_braces_and_the_note_is_context():
    p = parse_text(DECISION, choice=True)
    assert p.options["A"] == "Charge:{2,3}; Discharge:{15,16}"
    assert any(c.startswith("Note:") for c in p.context)


def test_rebuild_cuts_series_and_updates_stated_length():
    p = parse_text(CAUSALITY, choice=True)
    half = [s.format(s.items[: len(s.items) // 2]) for s in p.series]
    out = p.rebuild(series=half, length_values=[1])
    assert "is: [4.12], The time series of SG2W is [7.55]." in out
    assert "totally 1 points each series" in out
    assert out.endswith(CAUSALITY[CAUSALITY.index("Options:") :])  # options untouched


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"series": ["[1]"]}, "2 series"), ({"length_values": [1, 2]}, "1 length values")],
)
def test_rebuild_rejects_wrong_counts(kwargs, match):
    with pytest.raises(ValueError, match=match):
        parse_text(CAUSALITY, choice=True).rebuild(**kwargs)


def test_lists_inside_options_are_not_series():
    text = (
        "Which forecast fits the series [1, 2, 3]?\n\nOptions:\n"
        "A. [4, 5, 6]\nB. production_jumps = [i if (i+1) % 48 == 0 else 0 for i in range(60)]\n"
    )
    p = parse_text(text, choice=True)
    assert [s.items for s in p.series] == [("1", "2", "3")]
    assert p.options["A"] == "[4, 5, 6]"
    assert p.question == "Which forecast fits the series [1, 2, 3]?"


@pytest.mark.parametrize(
    ("text", "choice", "issue"),
    [
        ("No numbers here. Please identify it?\n\nOptions:\nA. x\nB. y\n", True, "no_series"),
        ("Series [1, 2]. Please identify it?", True, "options_not_found"),
        (
            "Series [1, 2]. Please identify it?\n\nOptions:\nA. x\nC. y\n",
            True,
            "options_not_consecutive",
        ),
        ("Series [1, 2, 3]. The input length is:5. Please identify it?", False, "length_mismatch"),
        ("Series [1,2, 3]. Please identify it?", False, "irregular_series_format"),
        ("Series [1, 2]. Nothing is asked.", False, "question_not_found"),
    ],
    ids=list(ISSUES),
)
def test_named_issues(text, choice, issue):
    p = parse_text(text, choice=choice)
    assert issue in p.issues
    assert p.rebuild() == text  # an issue never changes the text


def test_fallback_question_skips_text_inside_series():
    p = parse_text("Look at [1, 2]. Is it rising? Is it noisy? It is a test.", choice=False)
    assert p.question == "Is it noisy?"


def test_single_value_series_uses_default_separator():
    p = parse_text("Value [7]. Is it high?", choice=False)
    assert p.series[0].items == ("7",)
    assert p.series[0].format(["7", "8"]) == "[7, 8]"


def test_option_over_several_lines_with_blank_line_inside():
    text = (
        "Series [1, 2]. Please identify the scenario that most likely created it?\n\n"
        "Options:\nA. First option.\nB. A gym counts visitors.\nThe pandemic reduces visits.\n"
        "<generator>\n    x = [i for i in range(60)]\n    \n</generator>\nC. Third option.\n"
    )
    p = parse_text(text, choice=True)
    assert list(p.options) == ["A", "B", "C"]
    assert p.options["B"].startswith("A gym counts visitors.\nThe pandemic")
    assert p.options["B"].endswith("</generator>")
    assert p.options["C"] == "Third option."
    assert p.issues == ()
    assert p.rebuild() == text


def test_header_without_options_counts_as_no_options():
    p = parse_text("Series [1, 2]. Please identify it?\n\nOptions:\nnothing here\n", choice=True)
    assert p.options == {}
    assert "options_not_found" in p.issues


def test_last_option_keeps_its_blank_lines_without_a_note():
    text = (
        "Series [1, 2]. Please identify it?\n\nOptions:\nA. One.\nB. Two.\n"
        "<generator>\n    x = [1, 2, 3]\n\n    y = 4\n</generator>\n"
    )
    p = parse_text(text, choice=True)
    assert p.options["B"].endswith("</generator>")
    assert [s.items for s in p.series] == [("1", "2")]  # the list in the code is not a series
    assert p.context == ("Series",)
