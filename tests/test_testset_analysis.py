"""Test-set analysis: rules and the full report on tiny fake questions (no real data)."""

import json

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.schema import Question
from timeomni_t3.parsa import testset_analysis as ta
from timeomni_t3.shared.problem_parser import parse_problem

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"


def _scenario(qid: str, gold: str, option_c: str) -> dict:
    problem = (
        "You are given a time series. Please identify the scenario that most likely created it? "
        "The input series is:[1, 2, 3, 4].\nThe input length is:4.\n\nOptions:\n"
        "A. Daily data over two years, 730 observations.\nB. Hourly data for a week.\n"
        f"C. {option_c}\nD. Monthly data for 10 years, 120 points.\n"
    )
    return {
        "question_id": qid,
        "problem": problem,
        "response": gold,
        "task_type": "scenario_understanding",
        "domain": "Sales",
        "system": SYSTEM,
    }


def _causality(qid: str, gold: str, first: str, second: str, order: str = "NFS") -> dict:
    texts = {
        "N": "AAA1 and BBB2 are not causal.",
        "F": "AAA1 is the cause and BBB2 is the effect.",
        "S": "BBB2 is the cause and AAA1 is the effect.",
    }
    options = "".join(f"{letter}. {texts[k]}\n" for letter, k in zip("ABC", order, strict=True))
    problem = (
        f"You are given two time series. The time series of AAA1 is: {first}, The time series of "
        f"BBB2 is {second}. Please identify the causal relationships between the two measurement "
        f"stations? The data is collected every 12 hours totally 4 points each series.\n\n\n"
        f"Options:\n{options}"
    )
    return {
        "question_id": qid,
        "problem": problem,
        "response": gold,
        "task_type": "causality_discovery",
        "domain": "Hydrology",
        "system": SYSTEM,
    }


def _decision(qid: str, gold: str, option_c: str = "Charge:{1,10}; Discharge:{4,17}") -> dict:
    problem = (
        "You manage a home energy storage system. Historical 2-hour electricity load (kWh) is "
        "[1.5, 2.5]. Tomorrow's 24-hour electricity pricing: Off-peak rate 0.22 $/kWh (hours "
        "0-14, 20-23), Peak rate 0.54 $/kWh (hours 15-19). Based on the historical electricity "
        "usage patterns, predict tomorrow's electricity load and select the optimal 24-hour "
        "battery operation strategy:\n\nOptions:\nA: Charge:{2,3}; Discharge:{15,16}\n"
        f"B: Charge:{{10,14}}; Discharge:{{17,18}}\nC: {option_c}\n"
        "D: Charge:{0,3}; Discharge:{16,19}\n\n    Note: hours are slots.\n"
    )
    return {
        "question_id": qid,
        "problem": problem,
        "response": gold,
        "task_type": "decision_making",
        "domain": "energy",
        "system": SYSTEM,
    }


def _forecast(qid: str) -> dict:
    problem = (
        "Over the past 3 hours, pickups were:\n[5, 6, 7]\n\nBased on the patterns and events "
        "provided above, please predict the next 2 hours."
    )
    return {
        "question_id": qid,
        "problem": problem,
        "response": "[8, 9]",
        "task_type": "event_aware_forecasting",
        "domain": "taxi_pickups",
        "system": SYSTEM,
    }


def _item(d: dict, split: str = "id") -> ta.Item:
    q = Question.model_validate(d)
    return ta.Item(split, q, parse_problem(q))


@pytest.mark.parametrize(
    ("option_c", "gold", "expected"),
    [
        ("Every hour for 4 hours, 4 samples.", "C", 1.0),  # only C states the length
        ("Every hour for 4 hours, 4 samples.", "A", 0.0),
        ("Every hour for a while.", "C", 0.25),  # nobody states it: uniform over all
        ("Data 4.5 units, 40 points, 14 days.", "C", 0.25),  # 4.5 / 40 / 14 are not "4"
    ],
)
def test_length_rule(option_c, gold, expected):
    assert ta.length_rule(_item(_scenario("1", gold, option_c))) == expected


@pytest.mark.parametrize(
    ("option_c", "expected"),
    [
        ("Every hour for 4 hours, 4 samples.", ["C"]),
        ("Every hour for a while.", []),  # no option states it: the rule has nothing to pick
        ("Data 4.5 units, 40 points, 14 days.", []),
    ],
)
def test_length_options(option_c, expected):
    assert ta.length_options(_item(_scenario("1", "C", option_c))) == expected


def test_length_options_not_applicable_without_options():
    assert ta.length_options(_item(_forecast("1"))) is None  # a series, but no options
    assert ta.length_rule(_item(_forecast("1"))) is None


def test_causal_facts_and_mean_rule():
    up = _item(_causality("1", "B", "[1, 1, 7, 7]", "[5, 5, 5, 5]"))  # mean 4 < 5: AAA1 causes
    f = ta.causal_facts(up)
    assert f == ta.CausalFacts(ta.FIRST_CAUSES, "A", ta.FIRST_CAUSES, ta.FIRST_CAUSES)
    # The first half of AAA1 is smaller, the full series is larger: the rules disagree.
    flip = ta.causal_facts(_item(_causality("2", "C", "[1, 1, 20, 20]", "[5, 5, 5, 5]")))
    assert flip is not None
    assert (flip.gold, flip.full_rule, flip.half_rule) == (
        ta.SECOND_CAUSES,
        ta.SECOND_CAUSES,
        ta.FIRST_CAUSES,
    )
    assert (
        ta.causal_facts(_item(_causality("3", "A", "[1, 2]", "[3, 4]", "FSN"))).not_causal_letter
        == "C"
    )


def test_causal_facts_none_when_unreadable():
    d = _causality("1", "A", "[1, 2]", "[3, 4]")
    d["problem"] = d["problem"].replace("are not causal.", "might be linked.")
    assert ta.causal_facts(_item(d)) is None
    assert ta.causal_relation("something else", "AAA1") is None


def test_price_rule():
    assert ta.price_rule(_item(_decision("1", "A"))) == (3, True)  # A, B, D follow the rule
    assert ta.price_rule(_item(_decision("2", "C"))) == (3, False)
    assert ta.price_rule_accuracy(3, True, 4) == pytest.approx(1 / 3)
    assert ta.price_rule_accuracy(0, False, 4) == 0.25
    broken = _decision("3", "A", option_c="Wait and see")
    assert ta.price_rule(_item(broken)) is None
    assert ta._hours("0-14, 20-23") == set(range(15)) | {20, 21, 22, 23}
    assert ta._hours("7") == {7}


def test_token_counter_missing_dir(tmp_path):
    assert ta.load_token_counter(tmp_path) is None


def test_token_counter_with_a_tiny_tokenizer(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"a": 0, "[UNK]": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    count = ta.load_token_counter(tmp_path)
    assert count is not None
    assert count("a a b") == 3


@pytest.fixture
def raw(tmp_path):
    rows = {
        "id": [
            _scenario("1_s", "C", "Every hour for 4 hours, 4 samples."),
            _scenario("2_s", "C", "Every hour for a while."),
            _causality("1_c", "B", "[1, 1, 7, 7]", "[5, 5, 5, 5]"),
            _causality("2_c", "A", "[1, 2, 3, 4]", "[5, 6, 7, 8]"),
            _decision("1_d", "A"),
            _forecast("1_f"),
        ],
        "ood": [
            _scenario("1_s", "A", "Hourly."),
            _causality("1_c", "C", "[9, 9, 9, 9]", "[1, 1, 1, 1]"),
        ],
    }
    d = tmp_path / "raw" / "timeomni"
    d.mkdir(parents=True)
    for split, qs in rows.items():
        (d / f"timeomni1_{split}_test.json").write_text(json.dumps(qs), encoding="utf-8")
    return tmp_path


def test_full_report(raw):
    cfg = load_config("configs/e0_reproduction.yaml", [f"data.raw_dir={raw / 'raw'}"])
    out = ta.analyse(cfg, out=raw / "tables.md", counter=len)  # 1 "token" per character
    text = out.read_text(encoding="utf-8")
    assert "| scenario_understanding | id | 2 | 200 | 0 |" in text
    assert "Parser issues by name: none." in text
    assert "Distinct `domain` values over the whole test set: 4" in text
    assert "Questions that state the series length in the text: 8 of 8." in text
    assert "room < 2048" in text
    assert "| scenario_understanding | id | 25.0 | 100.0 | stated length in option | 62.5 |" in text
    assert "| causality_discovery | id | 33.3 | 50.0 | smaller mean = cause | 50.0 |" in text
    assert "| decision_making | id | 25.0 | 100.0 | price rule | 33.3 |" in text
    assert "not causal: 1, first → second: 1, second → first: 0" in text
    assert "question text" in text  # the header promises counts only
    assert "Please identify" not in text  # ... and keeps it


def test_report_without_tokenizer_and_main(raw, capsys):
    path = raw / "tables.md"
    code = ta.main(
        [
            "--set",
            f"data.raw_dir={raw / 'raw'}",
            "--out",
            str(path),
            "--tokenizer-dir",
            str(raw / "no-tokenizer"),
        ]
    )
    assert code == 0
    assert "wrote" in capsys.readouterr().out
    assert "Skipped: no tokenizer found" in path.read_text(encoding="utf-8")
