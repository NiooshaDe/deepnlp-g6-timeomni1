"""P4-01 Task 4, both models on the same questions. Every question and answer here is SYNTHETIC."""

import pytest

from timeomni_t3.common.schema import Question, ScoredItem
from timeomni_t3.hamidreza import task4_analysis as t4
from timeomni_t3.hamidreza import task4_compare as tc

MODELS = ("timeomni-1-7b", "qwen2.5-7b-instruct")
# Peak hours 15-19: D discharges at hour 11, so it breaks the price rule.
OPTIONS = {"A": "15,19", "B": "17,18", "C": "15,16", "D": "11,16"}


def _question(i, gold="B", options=OPTIONS):
    opts = "\n".join(f"{k}: Charge:{{1,2}}; Discharge:{{{v}}}" for k, v in options.items())
    return Question(
        question_id=f"{i}_decision_making_test",
        problem=(
            "SYNTHETIC. Historical load from 2023-07-24 00:00 to 2023-07-25 23:00 is "
            f"{[1.0] * 48}. "
            "Pricing: Off-peak rate 0.22 $/kWh (hours 0-14, 20-23), "
            f"Peak rate 0.54 $/kWh (hours 15-19).\n\nOptions:\n{opts}\n"
        ),
        response=gold,
        task_type=t4.TASK,
        domain="energy_battery_arbitrage",
        system="SYNTHETIC",
    )


def _run(letters, text="", **kw):
    out = []
    for i, letter in enumerate(letters):
        q = _question(i, **kw)
        if letter is None:
            out.append(t4.Answer(q, None, "missing"))
            continue
        item = ScoredItem(
            **q.model_dump(exclude={"source_category"}),
            pred_rat=f"{text}<answer>{letter}</answer>",
            reward=float(letter == q.response),
            is_valid=True,
        )
        out.append(t4.Answer(q, item, t4.classify(item)))
    return out


def test_counts_and_exact_mcnemar():
    # gold is B: both, only first (3x), only second (1x), neither
    r = tc.compare_split(_run("BBBBAA"), _run("BAACBC"))
    assert (r["both"], r["only_first"], r["only_second"], r["neither"]) == (1, 3, 1, 1)
    assert r["n"] == 6 and r["difference"] == pytest.approx(100 * 2 / 6)
    assert r["p"] == pytest.approx(2 * (1 + 4) / 2**4)


def test_swapping_the_models_swaps_the_counts():
    a, b = _run("BBBA"), _run("AABA")
    r, s = tc.compare_split(a, b), tc.compare_split(b, a)
    assert (r["only_first"], r["only_second"]) == (s["only_second"], s["only_first"]) == (2, 0)
    assert r["difference"] == -s["difference"] and r["p"] == s["p"]


def test_price_rule_and_random_rate():
    r = tc.compare_split(_run("DDBA"), _run("ABCD"))
    assert r["breaks_rule"] == [2, 1] and r["random_breaks_rule"] == 25.0
    usable = {**OPTIONS, "D": "18,19"}
    r = tc.compare_split(_run("DD", options=usable), _run("AB", options=usable))
    assert r["breaks_rule"] == [0, 0] and r["random_breaks_rule"] == 0.0


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("1.2 + 3.4 = 4.6", True),
        ("2.0 kWh + 1.5 kWh = 3.5 kWh", True),
        ("saving = 0.54", False),
        ("1.2 + 3.4 kWh without a result", False),
        ("hours 16 and 19 fit the peak", False),
    ],
)
def test_written_sum(text, found):
    assert tc.compare_split(_run("B", text), _run("B"))["written_sum"] == [int(found), 0]


def test_missing_answer_is_wrong_and_breaks_no_rule():
    r = tc.compare_split(_run(["B", None]), _run("BB"))
    assert (r["only_first"], r["only_second"]) == (0, 1)
    assert r["breaks_rule"] == [0, 0] and r["written_sum"] == [0, 0]


def test_runs_must_hold_the_same_questions():
    a = _run("BA")
    for other in (a[::-1], a[:1], []):
        with pytest.raises(t4.AnalysisError, match="same questions"):
            tc.compare_split(a, other)
    with pytest.raises(t4.AnalysisError, match="same questions"):
        tc.compare_split([], [])


def _fake_load(monkeypatch, tmp_path):
    answers = {MODELS[0]: _run("BBD"), MODELS[1]: _run("BAA")}
    seen = []

    def load(cfg, path, *, model, split, allow_missing):
        seen.append((split, model, allow_missing))
        return answers[model]

    monkeypatch.setattr(tc, "load_run", load)
    return seen


def test_main_writes_the_table(monkeypatch, tmp_path, capsys):
    seen = _fake_load(monkeypatch, tmp_path)
    assert tc.main(["--out", str(tmp_path)]) == 0
    assert seen == [(s, m, False) for s in ("id", "ood") for m in MODELS]
    text = (tmp_path / "task4_compare.md").read_text(encoding="utf-8")
    assert "| id | 3 | 1 | 0 | 1 | 1 | +33.3 | 1 |" in text
    assert "| ood | timeomni-1-7b | 1 (33.3 %) | 25.0 | 0 |" in text
    assert "wrote" in capsys.readouterr().out


def test_main_needs_two_models(monkeypatch, tmp_path, capsys):
    _fake_load(monkeypatch, tmp_path)
    assert tc.main(["--out", str(tmp_path), "--set", f"model.names=[{MODELS[0]}]"]) == 1
    assert "exactly two models" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
