"""TSAQA feasibility numbers (P1-06) on a few fake rows: no real data, no tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from timeomni_t3.nioosha import tsaqa_check as tc

TF_Q = (
    "Does the time series show an upward trend?\n"
    "Respond ONLY with the letter of the correct choice (T or F).\n\n"
    "Choices:\nT: True.\nF: False.\n"
)
MC_Q = (
    "Classify the given time series.\n"
    "Respond ONLY with the letter of the correct choice (A, B, C).\n\n"
    "Choices:\nA: normal\nB: abnormal\nC: unknown\n"
)
ORDER_Q = (
    "Arrange A, B, C, D in the correct order.\n\nPatches:\n"
    "A: [1, 2]\nB: [3, 4]\nC: [5, 6]\nD: [7, 8]\n"
)


def row(i: int, question: str = TF_Q, answer: str = "T", **kw: str) -> tc.Row:
    fields = {
        "task": "characterization",
        "question_type": "true_or_false",
        "input_ts": f"[{i}.0, 1.5]",
        "meta_info": "Daily page views.",
        "domain": "web",
        "dataset": "wiki_daily_100k",
    } | kw
    return tc.Row(index=i, question=question, answer=answer, **fields)


@pytest.fixture
def rows() -> list[tc.Row]:
    dup = {"input_ts": "[9.0]", "task": "anomaly_detection"}
    return [
        row(0),
        row(1, answer="F", dataset='["saugeenday", "m5"]', domain='["nature", "sales"]'),
        row(2, MC_Q, "B", task="classification", question_type="multiple_choices",
            dataset="UCR_Classification_Wafer", domain="manufacturing"),
        row(3, ORDER_Q, "C,A,B,D", task="temporal_relationship", question_type="ordering"),
        row(4, **dup),
        row(5, **dup),  # same prompt as row 4, same answer: copy
        row(6, MC_Q, "A", task="temporal_relationship", question_type="ordering"),
    ]  # fmt: skip


def test_row_properties(rows: list[tc.Row]) -> None:
    assert [r.kind for r in rows[:4]] == ["tf", "tf", "letter", "order"]
    assert rows[0].stratum == "characterization / true_or_false"
    assert rows[3].stratum == "temporal_relationship / ordering (order)"
    assert rows[6].stratum == "temporal_relationship / ordering (letter)"
    assert rows[0].options == ["F", "T"]
    assert rows[2].options == ["A", "B", "C"]
    assert rows[3].options == ["A", "B", "C", "D"]


def test_atoms_and_instruction() -> None:
    assert tc.atoms('["a", "b", "a"]') == ["a", "b"]
    assert tc.atoms("energy") == ["energy"]
    text, removed = tc.strip_instruction(TF_Q)
    assert removed and "Respond ONLY" not in text and "\n\n\n" not in text
    assert text.endswith("F: False.")
    assert tc.strip_instruction(ORDER_Q) == (ORDER_Q.strip(), False)
    msg = tc.user_message(row(7))
    assert msg.startswith("Time series: [7.0, 1.5]\nContext: Daily page views.\n")
    assert "Respond ONLY" not in msg


def test_baselines() -> None:
    assert tc.nearest_rank([5, 1, 3, 2, 4], 0.95) == 5
    assert tc.nearest_rank([5, 1, 3, 2, 4], 0.5) == 3
    two, three = row(0), row(1, MC_Q, "A")
    assert tc.chance([two, three]) == pytest.approx((1 / 2 + 1 / 3) / 2)
    assert tc.most_common_share([two, row(1), row(2, answer="F")]) == ("T", pytest.approx(2 / 3))


def test_usable_pool_drops_orders_and_duplicates(rows: list[tc.Row]) -> None:
    pool, drops = tc.usable_pool(rows)
    assert [r.index for r in pool] == [0, 1, 2, 4, 6]
    assert drops == {"answer_not_single_letter": 1, "duplicate_copy": 1}
    conflict = [row(10, input_ts="[1.0]"), row(11, answer="F", input_ts="[1.0]")]
    pool, drops = tc.usable_pool(conflict)
    assert pool == [] and drops == {"duplicate_conflicting_answers": 2}


def test_few_shot_totals_never_use_the_question_itself(rows: list[tc.Row]) -> None:
    pool, _ = tc.usable_pool(rows)
    prompt = {r.index: 100 for r in pool}
    user = {r.index: 10 * (r.index + 1) for r in pool}
    totals = tc.few_shot_totals(pool, prompt, user, k=3, per_example=1, seed=42)
    # rows 0 and 1 are the only characterization / true_or_false pair: each gets the other
    assert totals[0] == 100 + user[1] + 1 and totals[1] == 100 + user[0] + 1
    assert totals[2] == 100  # alone in its stratum: no example available


SERIES_Q = (
    "Which of the following choices is most likely the future continuation?\n"
    "Respond ONLY with the letter of the correct choice (A, B, C, or D).\n\n"
    "Choices:\nA: [0.1234, 1.5]\nB: [0.12, 1.5]\nC: [2.1234, 0.5]\nD: [1.1, 2.2]\n"
)


def test_option_series_and_format_rule() -> None:
    r = row(0, SERIES_Q, "A", input_ts="[0.5, -1.2345]")
    assert r.option_series == {
        "A": "[0.1234, 1.5]", "B": "[0.12, 1.5]", "C": "[2.1234, 0.5]", "D": "[1.1, 2.2]"
    }  # fmt: skip
    assert row(1).option_series == {}
    assert tc.max_decimals("[1, 2.25, -0.1234]") == 4 and tc.max_decimals("no numbers") == 0
    assert tc.format_rule_accuracy(r) == 0.5  # A and C have 4 decimals, like the input
    assert tc.format_rule_accuracy(row(0, SERIES_Q, "B", input_ts="[0.5]")) == 0.0
    # no choice formatted like the input: guess among all four
    assert tc.format_rule_accuracy(row(0, SERIES_Q, "D", input_ts="[1.123456]")) == 0.25


def test_shared_series() -> None:
    a = row(0, input_ts="[[1.0, 2.0], [3.0]]", task="comparison")
    b = row(1, input_ts="[1.0, 2.0]")
    c = row(2, input_ts="[5.0]")
    assert a.series_keys == {"[1.0, 2.0]", "[3.0]"}
    assert tc.shared_series([a, b, c]) == {"[1.0, 2.0]": [0, 1]}
    text = tc.describe_shared_series([a, b, c], [a, b, c])
    assert "3 distinct input series in all rows; 1 appear in more than one row" in text
    assert "touching 2 questions (0 share a series with a question of their own stratum)" in text


def test_describe_option_series() -> None:
    pool = [row(0, SERIES_Q, "A", input_ts="[0.5, -1.2345]", task="temporal_relationship",
                question_type="multiple_choices"), row(1)]  # fmt: skip
    text = tc.describe_option_series(pool)
    assert "1 pool questions have choices that are series" in text
    assert "| temporal_relationship / multiple_choices | 1 | 0 | 25.0 | 50.0 |" in text


def test_describe_rows(rows: list[tc.Row]) -> None:
    text = "\n\n".join(tc.describe_rows(rows))
    assert "7 rows." in text
    assert "| answer_not_single_letter | 1 |" in text and "| duplicate_copy | 1 |" in text
    assert "Usable pool: 5 questions." in text
    assert "1 groups, 2 rows in them, 1 extra copies; 0 groups disagree" in text
    assert "| saugeenday | 1 | 1 | similar |" in text
    assert "| similar | 1 | 1 |" in text
    assert "| characterization | 2 | 1 | 50.0 |" in text
    assert "4 after splitting lists; 1 rows mix several domains" in text
    assert (
        "7 input series in 7 rows (0 rows have more than one); 1–2 values each; at most 1" in text
    )
    assert "1 distinct ordering answers" in text
    assert "`Choices:` header in 5 of 5 pool questions, `Options:` in 0." in text
    assert "| F, T | 3 |" in text and "| A, B, C | 2 |" in text
    assert "## Series inside the choices (pool)" in text
    assert "## Series shared between questions" in text
    assert tc.input_series("[[1, 2], [3]]") == [[1.0, 2.0], [3.0]]


def test_describe_tokens_and_report(rows: list[tc.Row], tmp_path: Path) -> None:
    official = [
        ("id", "causality_discovery", "SYS", "x" * 50),
        ("ood", "scenario_understanding", "SYS", "y" * 5000),
        ("id", "event_aware_forecasting", "FORECAST SYS", "z" * 10),
    ]

    def render(system: str, user: str) -> str:
        return f"<{system}>{user}<assistant>"

    def count(texts: list[str]) -> list[int]:
        return [len(t) for t in texts]

    text = tc.report(rows, official, render, [("chars", count), ("same", count)])
    assert "chars vs same: 0 of 5 TSAQA prompts" in text
    assert "## Official TimeOmni-1 test set" in text
    assert "| scenario_understanding | ood | 1 |" in text and "| 1 | 1 | 1 | 1 |" in text
    assert "0 of 5 questions drew an example that shares an input series" in text
    assert "## Few-shot estimate" in text and "## Questions that do not fit" in text
    assert "Skipped" in tc.report(rows, None, None, [])

    with pytest.raises(ValueError, match="one multiple-choice system prompt"):
        tc.choice_system(
            [("id", "decision_making", "A", ""), ("id", "causality_discovery", "B", "")]
        )


def test_file_helpers(tmp_path: Path) -> None:
    for split in ("id", "ood"):
        item = {"task_type": "decision_making", "system": "SYS", "problem": split}
        (tmp_path / f"timeomni1_{split}_test.json").write_text(json.dumps([item]), "utf-8")
    assert tc.load_official(tmp_path) == [
        ("id", "decision_making", "SYS", "id"),
        ("ood", "decision_making", "SYS", "ood"),
    ]
    assert tc.choice_system(tc.load_official(tmp_path)) == "SYS"
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert tc.sha256(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
