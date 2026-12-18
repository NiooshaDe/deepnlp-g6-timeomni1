"""Shuffle-the-time-order transform: levels, seeds, multi-series modes, drops."""

import dataclasses
import random
from collections import Counter

import pytest

from timeomni_t3 import cli
from timeomni_t3.common.config import ConfigError, load_config
from timeomni_t3.common.schema import Question
from timeomni_t3.common.transforms import TransformError, check_transform, run_transform
from timeomni_t3.hamidreza.shuffle_order import permutation, shuffle_question, transform
from timeomni_t3.shared.problem_parser import parse_problem

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"
VALUES = [str(10 * i) + ".5" for i in range(1, 21)]  # 20 distinct values, as text
SCENARIO = (
    "You are given a time series. Please identify the scenario that most likely created it? "
    f"The input series is:[{', '.join(VALUES)}, 0.10].\nThe input length is:21.\n\nOptions:\n"
    "A. Daily rainfall, 730 observations.\nB. Hourly noise, [1, 2, 3] samples.\n"
    "C. Orders during a festival, 21 samples.\nD. Taxi pick-ups, 365 daily samples.\n"
)
CAUSALITY = (
    "The time series of AAA1 is: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], The time series of BBB2 is "
    "[11,12,13,14,15,16,17,18,19,20]. Please identify the causal relationships between the "
    "two measurement stations? The data is collected every 12 hours from 2020-05-01 to "
    "2020-05-05 totally 10 points each series.\n\n\nOptions:\nA. AAA1 and BBB2 are not causal."
    "\nB. BBB2 is the cause and AAA1 is the effect.\nC. AAA1 is the cause and BBB2 is the "
    "effect.\n"
)
HISTORY = "[26, 22, 9, 6, 31, 40, 52, 47]"
FORECAST = (
    "Over the past 8 hours (from 2015-05-17 12:00:00 to 2015-05-17 19:00:00), the total "
    "number of taxi pickups per hour was (it is the cumulative number of pickups in the "
    "preceding one-hour window):\n[26, 22, 9, 6, 31, 40, 52, 47]\n\nDuring this time, "
    "no significant events took place.\n\nIn the next 2 hours, the following events are "
    "scheduled:\n2015-05-17 20:30 Concert\n\nBased on the patterns and events provided above, "
    "please predict the sequence for the next 2 hours."
)
LOAD = (
    "Over the past 4 hours (from 2016/6/3 12:00 to 2016/6/3 15:00), the total electricity load "
    "per hour was (it is the cumulative number of load in the preceding one-hour window):\n"
    "[5120.5, 5301.2, 5410.0, 5388.7]\n\nDuring this time, no significant events took place."
    "\n\nBased on the patterns and events provided above, please predict the sequence for the "
    "next 2 hours."
)

DECISION = (
    "You manage a home battery. Historical 4-hour electricity load (kWh), covering hourly "
    "average consumption from 2023-07-11 00:00 to 2023-07-11 03:00 is [0.5, 0.7, 1.25, 0.9]. "
    "Tomorrow's 24-hour electricity pricing: Peak rate 0.54 $/kWh (hours 15-19). Based on the "
    "historical electricity usage patterns, select the optimal strategy:\n\nOptions:\n"
    "A: Charge:{2,3}; Discharge:{15,16}\nB: Charge:{1,2}; Discharge:{17,18}\n"
    "C: Charge:{0,1}; Discharge:{16,19}\nD: Charge:{0,3}; Discharge:{15,19}\n\n"
    "    Note: Charge:{{2,4}} means charging during hour 2 (02:00–03:00)."
)

COUNTEREXAMPLE = (  # the header's fixed text is replaced, so the list is a future target
    "Over the past 3 hours (from 2015-05-17 12:00:00 to 2015-05-17 14:00:00), the total "
    "number of taxi pickups per hour was missing; the forecast for the next 3 hours is:\n"
    "[30, 20, 10]\n\nDuring this time, no significant events took place.\n\nBased on the "
    "patterns and events provided above, please predict the sequence for the next 3 hours."
)


def _q(problem: str, task: str = "scenario_understanding", gold: str = "C", qid: str = "1"):
    return Question(question_id=qid, problem=problem, response=gold, task_type=task, system=SYSTEM)


def _reason(problem: str, task: str) -> str | Question:
    gold = "[30, 20]" if task == "event_aware_forecasting" else "C"
    return shuffle_question(_q(problem, task, gold), share=1.0, mode="same", seed=42)


def _official_rows() -> list[Question]:
    """One question per task in the official templates, 3 ids each."""
    tasks = [
        (SCENARIO, "scenario_understanding", "C"),
        (CAUSALITY, "causality_discovery", "B"),
        (DECISION, "decision_making", "A"),
        (FORECAST, "event_aware_forecasting", "[30, 20]"),
    ]
    return [
        _q(text, task, gold, qid=f"{i}_{task}_test") for text, task, gold in tasks for i in range(3)
    ]


def _series(q: Question) -> list[tuple[str, ...]]:
    return [s.items for s in parse_problem(q).series]


def _outside(q: Question) -> list[str]:
    """The text between and around the series."""
    pieces, pos = [], 0
    for s in parse_problem(q).series:
        pieces.append(q.problem[pos : s.start])
        pos = s.end
    return [*pieces, q.problem[pos:]]


@pytest.fixture
def cfg():
    return load_config("configs/e4_shuffle_order.yaml")


@pytest.mark.parametrize("level", ["p50", "p100"])
def test_only_the_order_of_the_values_changes(cfg, level):
    q = _q(SCENARIO)
    (out,), drops = transform([q], level=level, seed=42, cfg=cfg)
    assert drops == {}
    (before,), (after,) = _series(q), _series(out)
    assert Counter(after) == Counter(before)  # same values, same text ("0.10" stays)
    assert after != before
    assert _outside(out) == _outside(q)  # stated length, question and options untouched
    assert "[1, 2, 3]" in out.problem  # a list inside the options is not a series
    assert parse_problem(out).options == parse_problem(q).options


def test_p50_moves_at_most_half_and_p100_can_move_all(cfg):
    q = _q(SCENARIO)
    n = len(_series(q)[0])
    moved = {}
    for level in ("p50", "p100"):
        counts = []
        for seed in range(200):
            (out,), _ = transform([q], level=level, seed=seed, cfg=cfg)
            counts.append(sum(a != b for a, b in zip(_series(out)[0], _series(q)[0], strict=True)))
        moved[level] = counts
    assert max(moved["p50"]) <= n // 2
    assert sum(moved["p50"]) / 200 == pytest.approx(n // 2 - 1, abs=0.5)  # ~1 fixed point
    assert max(moved["p100"]) == n
    assert sum(moved["p100"]) / 200 == pytest.approx(n - 1, abs=0.5)


def test_permutation_is_a_permutation():
    rng = random.Random(0)
    for n in (1, 2, 7, 48):
        for share in (0.5, 1.0):
            order = permutation(n, share, rng)
            assert sorted(order) == list(range(n))
            assert sum(i != j for i, j in enumerate(order)) <= int(n * share)


def test_same_seed_same_output_other_seed_other_output(cfg):
    q = _q(SCENARIO)
    a, _ = transform([q], level="p100", seed=42, cfg=cfg)
    b, _ = transform([q], level="p100", seed=42, cfg=cfg)
    c, _ = transform([q], level="p100", seed=43, cfg=cfg)
    assert a == b
    assert a != c


def test_output_does_not_depend_on_order_or_subset(cfg):
    qs = [_q(SCENARIO, qid="1"), _q(SCENARIO, qid="2"), _q(CAUSALITY, "causality_discovery")]
    full, _ = transform(qs, level="p50", seed=42, cfg=cfg)
    alone, _ = transform(qs[1:2], level="p50", seed=42, cfg=cfg)
    reverse, _ = transform(qs[::-1], level="p50", seed=42, cfg=cfg)
    assert alone[0] == full[1]
    assert reverse[::-1] == full
    assert full[0].problem != full[1].problem  # same text, different id → different order


def test_same_mode_keeps_time_steps_together(cfg):
    q = _q(CAUSALITY, "causality_discovery", "B")
    (out,), _ = transform([q], level="p100", seed=42, cfg=cfg)
    x, y = _series(out)
    assert [int(b) - int(a) for a, b in zip(x, y, strict=True)] == [10] * 10  # pairs intact
    assert list(x) != sorted(x, key=int)
    assert "[" + ",".join(y) + "]" in out.problem  # each series keeps its separator


def test_independent_mode_breaks_the_alignment():
    q = _q(CAUSALITY, "causality_discovery", "B")
    out = shuffle_question(q, share=1.0, mode="independent", seed=42)
    assert isinstance(out, Question)
    x, y = _series(out)
    assert sorted(x, key=int) == [str(i) for i in range(1, 11)]
    assert sorted(y, key=int) == [str(i) for i in range(11, 21)]
    assert [int(b) - int(a) for a, b in zip(x, y, strict=True)] != [10] * 10


def test_one_series_gives_the_same_output_in_both_modes():
    q = _q(SCENARIO)
    same = shuffle_question(q, share=0.5, mode="same", seed=7)
    assert same == shuffle_question(q, share=0.5, mode="independent", seed=7)


def test_independent_mode_is_refused(cfg):
    # Regression: file and run names do not contain shuffle_mode, so an independent run
    # would overwrite the same-mode files and results.
    # Built directly: once the shared config refuses the mode at load time (proposed for #38's
    # follow-up), this still checks the transform's own guard.
    independent = dataclasses.replace(
        cfg, condition=dataclasses.replace(cfg.condition, shuffle_mode="independent")
    )
    with pytest.raises(ConfigError, match="disabled"):
        transform(
            [_q(CAUSALITY, "causality_discovery", "B")], level="p50", seed=42, cfg=independent
        )


def test_cli_refuses_independent_and_keeps_the_same_mode_file(workspace):
    from timeomni_t3.common.paths import transformed_question_path
    from timeomni_t3.common.records import write_questions

    rows = _official_rows()
    for split in ("id", "ood"):
        write_questions(
            workspace["root"] / "questions" / f"timeomni_{split}_stratified75_seed42.json", rows
        )
    args = ["--config", "configs/e4_shuffle_order.yaml", *workspace["sets"]]
    assert cli.transform_main(args) == 0
    cfg = load_config("configs/e4_shuffle_order.yaml", workspace["overrides"])
    path = transformed_question_path(cfg, "id")
    before = path.read_bytes()
    assert cli.transform_main([*args, "--set", "condition.shuffle_mode=independent"]) == 1
    assert path.read_bytes() == before


def test_forecasting_shuffles_the_history_only(cfg):
    q = _q(FORECAST, "event_aware_forecasting", "[30, 20]")
    (out,), _ = transform([q], level="p100", seed=42, cfg=cfg)
    assert out.response == "[30, 20]"  # the gold future is untouched
    assert Counter(_series(out)[0]) == Counter(_series(q)[0])
    assert _outside(out) == _outside(q)  # dates and events stay as they were
    assert check_transform([q], [out], {}) == {"changed": 1, "unchanged": 0, "dropped": 0}


def test_rejections_have_named_reasons_and_stop_the_transform(cfg):
    no_series = _q("No numbers here. Please identify it?\n\nOptions:\nA. x\nB. y\n", qid="a")
    uneven = _q(
        CAUSALITY.replace("[11,12,13,14,15,16,17,18,19,20]", "[1, 2]").replace("totally 10", "a"),
        "causality_discovery",
        qid="b",
    )
    assert shuffle_question(no_series, share=0.5, mode="same", seed=42) == (
        "expected_series_missing"
    )
    assert shuffle_question(uneven, share=0.5, mode="same", seed=42) == "series_lengths_differ"
    assert isinstance(shuffle_question(uneven, share=0.5, mode="independent", seed=42), Question)
    # E4 needs zero drops: the transform raises and names every rejected id.
    with pytest.raises(TransformError, match=r"2 of 3 .*a \(expected_series_missing\), b \("):
        transform([no_series, _q(SCENARIO, qid="ok"), uneven], level="p50", seed=42, cfg=cfg)


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ("[30, 20]", "unexpected_series"),  # a second plain list, e.g. a leaked future
        ("[1e3, 2]", "unsupported_number_format"),  # a list the parser skips (exponent)
        ("[nan, 4]", "non_finite_value"),  # a list the parser skips (nan)
    ],
)
def test_forecasting_with_another_list_is_rejected(extra, reason):
    # Regression: only the one recognised history series may change in Task 3.
    text = FORECAST.replace("2015-05-17 20:30 Concert", f"2015-05-17 20:30 Concert {extra}")
    assert _reason(text, "event_aware_forecasting") == reason


def test_forecasting_keeps_a_harmless_bracket(cfg):
    # Regression (11 Dec): a bracket without a number list is context, not a drop.
    text = FORECAST.replace("2015-05-17 20:30 Concert", "2015-05-17 20:30 Concert [peak 18:00]")
    (out,), drops = transform([_forecast(text)], level="p100", seed=42, cfg=cfg)
    assert drops == {}
    assert "Concert [peak 18:00]" in out.problem
    assert _outside(out) == _outside(_forecast(text))


def _forecast(problem: str) -> Question:
    return _q(problem, "event_aware_forecasting", "[30, 20]")


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        # history without brackets, future target in brackets
        (
            FORECAST.replace(HISTORY, HISTORY[1:-1]).replace(
                "next 2 hours.", "next 2 hours, e.g. [30, 20, 10]."
            ),
            "forecast_unsupported_format",
        ),
        # only a future array, no history at all
        (
            FORECAST.replace(HISTORY + "\n\n", "")
            .replace("next 2 hours.", "next 2 hours: [30, 20]."),
            "forecast_unsupported_format",
        ),
        # two arrays
        (FORECAST.replace(HISTORY, HISTORY + " and [30, 20]"), "unexpected_series"),
        # history boundary: extra values after the brackets
        (FORECAST.replace(HISTORY, HISTORY + ", 50, 51"), "forecast_unsupported_format"),
        # history boundary: the list is not on its own line after the header
        (
            FORECAST.replace("window):\n" + HISTORY, "window): " + HISTORY),
            "forecast_unsupported_format",
        ),
        # history boundary: text before the header
        ("Note: values are rounded.\n" + FORECAST, "forecast_unsupported_format"),
        # replaced header: the fixed header text is replaced, the list is a future
        (
            COUNTEREXAMPLE,
            "forecast_unsupported_format",
        ),
        # electricity header with the taxi timestamp format
        (
            LOAD.replace("2016/6/3 12:00", "2016-06-03 12:00:00"),
            "forecast_unsupported_format",
        ),
        # the header states 8 hours, the list holds 7 values
        (FORECAST.replace(HISTORY, HISTORY.replace(", 47", "")), "forecast_length_mismatch"),
    ],
    ids=["unbracketed-history", "future-only", "two-arrays", "extra-values", "same-line",
         "text-before", "replaced-header", "load-time-format", "length"],
)  # fmt: skip
def test_forecasting_needs_the_official_history(problem, reason):
    # Regression: a list is shuffled only if it is the history in the official template,
    # never because it is the only list in the text.
    assert problem != FORECAST
    assert _reason(problem, "event_aware_forecasting") == reason


@pytest.mark.parametrize("problem", [FORECAST, LOAD], ids=["taxi", "electricity"])
def test_forecasting_templates_are_supported(cfg, problem):
    (out,), drops = transform([_forecast(problem)], level="p100", seed=42, cfg=cfg)
    assert drops == {}
    assert out.problem != problem


def test_other_tasks_ignore_the_forecasting_guard(cfg):
    q = _q(SCENARIO)  # has a [1, 2, 3] list inside an option
    (out,), drops = transform([q], level="p50", seed=42, cfg=cfg)
    assert drops == {}
    assert out.problem != q.problem


def test_unknown_level_is_refused(cfg):
    with pytest.raises(ValueError, match="unknown level"):
        transform([_q(SCENARIO)], level="half", seed=42, cfg=cfg)


def test_run_transform_uses_the_config_level_and_seed():
    q = _q(SCENARIO)
    cfg = load_config("configs/e4_shuffle_order.yaml", ["condition.level=p100"])
    out, drops, counts = run_transform(transform, [q], cfg)
    assert out == transform([q], level="p100", seed=42, cfg=cfg)[0]
    assert drops == {}
    assert counts == {"changed": 1, "unchanged": 0, "dropped": 0}


def test_cli_writes_the_shuffled_files(workspace):
    from timeomni_t3.common.paths import transformed_question_path
    from timeomni_t3.common.records import read_questions, write_questions

    rows = _official_rows()
    for split in ("id", "ood"):
        write_questions(
            workspace["root"] / "questions" / f"timeomni_{split}_stratified75_seed42.json", rows
        )
    sets = [*workspace["sets"], "--set", "condition.level=p100"]
    assert cli.transform_main(["--config", "configs/e4_shuffle_order.yaml", *sets]) == 0
    cfg = load_config(
        "configs/e4_shuffle_order.yaml", [*workspace["overrides"], "condition.level=p100"]
    )
    for split in ("id", "ood"):
        out = read_questions(transformed_question_path(cfg, split))
        assert [q.question_id for q in out] == [q.question_id for q in rows]
        assert [q.response for q in out] == [q.response for q in rows]


# Lists the parser does not read as series (exponents, nan) are outside its plain-number scope.
# A question holding one outside the options is rejected, never shuffled in part.
@pytest.mark.parametrize(
    ("problem", "task", "reason"),
    [
        (SCENARIO.replace("0.10]", "1e-5]"), "scenario_understanding", "unsupported_number_format"),
        (SCENARIO.replace("0.10]", "nan]"), "scenario_understanding", "non_finite_value"),
        (
            CAUSALITY.replace("[11,12,", "[1.1E+1,12,"),
            "causality_discovery",
            "unsupported_number_format",
        ),
        (
            CAUSALITY.replace("[1, 2, 3,", "[-2.5e3, 2, 3,"),
            "causality_discovery",
            "unsupported_number_format",
        ),
        (
            CAUSALITY.replace("each series.", "each series. Ids: [7E4, 8E2]."),
            "causality_discovery",
            "unsupported_number_format",
        ),
        (
            SCENARIO.replace("identify the scenario", "identify [1e3, 2] the scenario"),
            "scenario_understanding",
            "unsupported_number_format",
        ),
    ],
    ids=[
        "exponent",
        "nan",
        "causality-one-series-exponent",
        "negative-exponent",
        "extra-list",
        "list-in-question-sentence",
    ],
)
def test_lists_outside_the_parser_scope_are_rejected(problem, task, reason):
    assert _reason(problem, task) == reason


@pytest.mark.parametrize(
    "problem",
    [
        SCENARIO,  # option B holds "[1, 2, 3]": inside the options, so not a series
        SCENARIO.replace("0.10]", "-0.10]"),
        SCENARIO.replace("0.10]", "7]"),
        CAUSALITY,
        CAUSALITY.replace("The time series of AAA1", "The time series of Station 2E4T (AAA1)"),
    ],
    ids=["list-in-options", "negative", "integer", "causality", "station-id-with-E"],
)
def test_plain_numbers_and_option_lists_are_still_shuffled(cfg, problem):
    task = "causality_discovery" if problem.startswith("The time") else ("scenario_understanding")
    (out,), drops = transform([_q(problem, task=task)], level="p100", seed=42, cfg=cfg)
    assert drops == {}
    assert out.problem != problem
