"""Task 2 reproduction analysis on tiny fake scored answers (no real data, no model output)."""

import json

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.schema import ScoredItem
from timeomni_t3.nioosha import task2_analysis as t2
from timeomni_t3.parsa.testset_analysis import FIRST_CAUSES, NOT_CAUSAL, SECOND_CAUSES

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"
LOW, HIGH = "[1, 1, 2, 2]", "[5, 5, 6, 6]"


def _scored(qid: str, gold: str, answer: str, *, first=LOW, second=HIGH, order="NFS") -> dict:
    """One scored Task 2 answer. ``order``: what options A, B, C say (Not causal/First/Second)."""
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
    letter = t2.extract_letter(answer)
    return {
        "question_id": qid,
        "problem": problem,
        "pred_rat": answer,
        "response": gold,
        "task_type": "causality_discovery",
        "domain": "Hydrology",
        "system": SYSTEM,
        "reward": 1.0 if letter == gold else 0.0,
        "is_valid": letter is not None,
    }


def _answer(*args, **kwargs) -> t2.Answer:
    a = t2.to_answer(ScoredItem.model_validate(_scored(*args, **kwargs)))
    assert a is not None
    return a


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>x</think>\n<answer>B</answer>", "B"),
        ("<answer> b. </answer>", "B"),
        ("<answer>Option B</answer>", "OPTION B"),  # valid for the official scorer, and wrong
        ("<answer>B</answer> then <answer>C</answer>", "B"),  # the first tag counts
        ("<answer>42</answer>", None),
        ("<answer></answer>", None),
        ("<think>never closes", None),
    ],
)
def test_extract_letter_follows_the_official_scorer(text, expected):
    assert t2.extract_letter(text) == expected


def test_letters_become_relations_whatever_the_option_order():
    a = _answer("1_c", "B", "<answer>B</answer>")
    assert (a.gold, a.predicted, a.rule) == (FIRST_CAUSES, FIRST_CAUSES, FIRST_CAUSES)
    assert a.correct
    assert a.valid
    b = _answer("2_c", "A", "<answer>C</answer>", order="SNF")
    assert (b.gold, b.predicted) == (SECOND_CAUSES, FIRST_CAUSES)
    assert not b.correct
    c = _answer("3_c", "A", "<answer>B</answer>", first=HIGH, second=LOW)
    assert (c.gold, c.rule) == (NOT_CAUSAL, SECOND_CAUSES)


def test_invalid_and_other_answers():
    none = _answer("1_c", "B", "no tag")
    assert none.predicted == t2.INVALID
    assert not none.valid
    other = _answer("2_c", "B", "<answer>D</answer>")
    assert other.predicted == t2.OTHER
    assert other.valid  # the official scorer reads it, and marks it wrong
    assert not other.correct


def test_unreadable_question_is_dropped_and_counted():
    row = _scored("1_c", "B", "<answer>B</answer>")
    row["problem"] = "Two series, no numbers.\n\nOptions:\nA. yes\nB. no\n"
    assert t2.to_answer(ScoredItem.model_validate(row)) is None


@pytest.mark.parametrize(
    ("gold", "answer", "expected"),
    [
        ("B", "<answer>B</answer>", None),
        ("A", "<answer>B</answer>", t2.MISSED_NOT_CAUSAL),
        ("B", "<answer>A</answer>", t2.FALSE_NOT_CAUSAL),
        ("C", "<answer>B</answer>", t2.REVERSED_WITH_RULE),  # the rule says first → second
        ("B", "<answer>C</answer>", t2.REVERSED_AGAINST_RULE),
        ("B", "nothing", t2.NO_ANSWER),
        ("B", "<answer>D</answer>", t2.NO_ANSWER),
    ],
)
def test_error_type(gold, answer, expected):
    assert t2.error_type(_answer("1_c", gold, answer)) == expected


def test_sample_wrong_is_fixed_by_the_seed_and_skips_invalid_answers():
    answers = [_answer(f"{i}_c", "A", "<answer>B</answer>") for i in range(40)]
    answers += [_answer("x_c", "A", "nothing"), _answer("y_c", "A", "<answer>A</answer>")]
    run = t2.Run("m", "id", tuple(answers), 0)
    first, again = t2.sample_wrong(run, 42), t2.sample_wrong(run, 42)
    ids = [a.item.question_id for a in first]
    assert ids == [a.item.question_id for a in again] == sorted(ids)
    assert len(ids) == t2.SAMPLE_SIZE
    assert not {"x_c", "y_c"} & set(ids)
    assert ids != [a.item.question_id for a in t2.sample_wrong(run, 7)]
    assert len(t2.sample_wrong(run, 42, n=100)) == 40


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config("configs/e0_reproduction.yaml", [f"output.dir={tmp_path / 'outputs'}"])
    rows = [
        _scored("1_c", "B", "<answer>B</answer>"),  # correct, same as the rule
        _scored("2_c", "A", "<answer>B</answer>"),  # gold not causal, model gave a direction
        _scored("3_c", "B", "<answer>A</answer>"),  # gold causal, model said not causal
        _scored("4_c", "B", "the model looped"),  # invalid
        {**_scored("5_c", "B", "<answer>B</answer>"), "task_type": "decision_making"},
    ]
    run_dir = run_path(cfg, "id", "timeomni-1-7b")
    run_dir.mkdir(parents=True)
    (run_dir / t2.SCORES_FILE).write_text(json.dumps([{}, *rows]), encoding="utf-8")
    return cfg


def test_load_run_keeps_task_2_only_and_missing_run_is_none(cfg):
    run = t2.load_run(cfg, "id", "timeomni-1-7b")
    assert run is not None
    assert [a.item.question_id for a in run.answers] == ["1_c", "2_c", "3_c", "4_c"]
    assert run.unreadable == 0
    assert t2.load_run(cfg, "ood", "timeomni-1-7b") is None


def test_full_report(cfg, tmp_path):
    out = t2.analyse(cfg, out=tmp_path / "tables.md", counter=len)  # 1 "token" per character
    text = out.read_text(encoding="utf-8")
    # 1 of 3 valid answers is right (33.3 %), paper 69.3, 3 of 4 valid (75 %), 1 of 4 over all.
    assert "| timeomni-1-7b | ID | 4 | 33.3 | 69.3 | -36.0 | 75.0 | 99.8 | 25.0 |" in text
    assert "| timeomni-1-7b | OOD | – | not scored yet |" in text
    assert "| qwen2.5-7b-instruct | ID | – | not scored yet |" in text
    assert "| not causal | 0 | 1 | 0 | 0 | 0 | 1 | 0.0 |" in text
    assert "| first → second | 1 | 1 | 0 | 1 | 0 | 3 | 33.3 |" in text
    # rule accuracy 3 of 4; 2 of 3 valid answers equal the rule, 1 of them correct.
    assert "| timeomni-1-7b, ID | 75.0 | 66.7 | 50.0 | 0.0 | – | 33.3 | 0.0 |" in text
    assert "| timeomni-1-7b, ID | 3 | 1 (33.3 %) | 1 (33.3 %) | 0 (0.0 %) | 0 (0.0 %) | 1 " in text
    assert "| timeomni-1-7b, ID | 1 | 0 | A 1, B 2 | 0 | 0 |" in text
    assert "2 answers (1 × gold not causal" in text
    assert "`2_c`, `3_c`" in text
    assert "Please identify" not in text  # counts and ids only, never question text
    assert "the model looped" not in text  # ... or model output


def test_report_with_no_scored_run_and_main(tmp_path, capsys):
    out = tmp_path / "tables.md"
    code = t2.main(
        [
            "--set",
            f"output.dir={tmp_path / 'none'}",
            "--out",
            str(out),
            "--tokenizer-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert f"wrote {out}" in capsys.readouterr().out
    text = out.read_text(encoding="utf-8")
    assert text.count("not scored yet") == 4
    assert "## 2." not in text


def test_report_without_tokenizer_says_so(cfg, tmp_path):
    out = t2.analyse(cfg, out=tmp_path / "tables.md", tokenizer_dir=tmp_path)
    assert "No tokenizer found" in out.read_text(encoding="utf-8")
