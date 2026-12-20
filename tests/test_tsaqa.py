"""TSAQA converter (P1-07): fake rows for every layout, no real data, no tokenizer."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import pytest

from timeomni_t3.common.config import ConfigError, load_config
from timeomni_t3.common.ids import read_ids
from timeomni_t3.common.records import file_sha256, read_questions
from timeomni_t3.nioosha import tsaqa as A
from timeomni_t3.nioosha import tsaqa_check as tc
from timeomni_t3.shared.problem_parser import parse_text
from timeomni_t3.shared.remove_numbers import OMITTED
from timeomni_t3.shared.remove_numbers import transform as remove_numbers

# ---------------------------------------------------------------- fake rows

INSTRUCTION = "Respond ONLY with the letter of the correct choice ({})."
TF_CHOICES = "Choices:\nT: True.\nF: False.\n"
KINDS = ("tf", "classification", "comparison", "transformation", "candidate", "ordering_letter")


def _series(i, n=3, start=0.5):
    return "[" + ", ".join(f"{start + i + 0.125 * j:.4g}" for j in range(n)) + "]"


def _question(text, letters, choices):
    return f"{text}\n{INSTRUCTION.format(letters)}\n\n{choices}"


def row(i, kind="tf", **kw):
    """One small row in the layout of a real stratum; the input series differs per ``i``."""
    fields = {
        "task": "characterization",
        "question_type": "true_or_false",
        "input_ts": _series(i),
        "meta_info": "Daily page views of one article.",
        "question": _question("Does the series show an upward trend?", "T or F", TF_CHOICES),
        "answer": "TF"[i % 2],
        "domain": "web",
        "dataset": "wiki_daily_100k",
    }
    if kind == "classification":
        fields |= {
            "task": "classification",
            "question_type": "multiple_choices",
            "question": _question(
                "Classify the given time series.",
                "A, B, C",
                "Choices:\nA: normal\nB: abnormal\nC: unknown\n",
            ),
            "answer": "ABC"[i % 3],
            "domain": "manufacturing",
        }
    elif kind == "comparison":
        fields |= {
            "task": "comparison",
            "question_type": "multiple_choices",
            "input_ts": f"[{_series(i)}, {_series(i, start=-500.5)}]",
            "meta_info": json.dumps(["Hourly load of one zone.", "Hourly pedestrian counts."]),
            "question": _question(
                "Which time series has the stronger trend?",
                "A, B, C, or D",
                "Choices:\nA: Time series 1\nB: Time series 2\nC: Both\nD: Neither\n",
            ),
            "answer": "ABCD"[i % 4],
            "domain": json.dumps(["energy", "transport"]),
        }
    elif kind in ("transformation", "ordering_letter"):
        options = "".join(f"{k}: {_series(i, start=10.0 * j)}\n" for j, k in enumerate("ABCD", 1))
        fields |= {
            "task": "data_transformation",
            "question_type": "multiple_choices",
            "meta_info": json.dumps(
                ["Daily unit sales.", "ECG.", "Sunspots.", "Daily unit sales."]
            ),
            "question": _question(
                "Which choice is the First Order Difference of the given time series?",
                "A, B, C, or D",
                "Choices:\n" + options,
            ),
            "answer": "ABCD"[i % 4],
            "domain": json.dumps(["sales", "healthcare", "nature", "sales"]),
        }
        if kind == "ordering_letter":
            fields |= {"task": "temporal_relationship", "question_type": "ordering"}
    elif kind == "candidate":
        fields |= {
            "task": "temporal_relationship",
            "meta_info": json.dumps(["River flow.", "River flow."]),
            "question": _question(
                "Is the following patch the future continuation of the given time series?\n"
                + _series(i, start=20.0),
                "T or F",
                TF_CHOICES,
            ),
            "domain": json.dumps(["nature", "nature"]),
        }
    elif kind == "order":  # the gold answer is an ordering: never converted
        fields |= {
            "task": "temporal_relationship",
            "question_type": "ordering",
            "question": "Arrange the patches.\n\nChoices:\nA: [1, 2]\nB: [3, 4]\n",
            "answer": "B,A",
        }
    return tc.Row(index=i, **(fields | kw))


def benchmark(n=14):
    """``n`` rows of every stratum in :data:`KINDS`, with row numbers 0, 1, 2, …"""
    return [row(len(KINDS) * i + j, kind) for i in range(n) for j, kind in enumerate(KINDS)]


def run(rows, **kw):
    settings = {"max_model_len": A.ANSWER_ROOM + 3000, "sample_size": 12, "k": 3, "seed": 42}
    return A.convert_rows(rows, count=len, **(settings | kw))


def _questions(kind, indices):
    return [A.to_question(A.render(row(i, kind))) for i in indices]


# ---------------------------------------------------------------- rendering


def test_true_or_false_question():
    r = A.render(row(7))
    assert r.problem == (
        "Time series: [7.5, 7.625, 7.75]\n"
        "Context: Daily page views of one article.\n"
        "Does the series show an upward trend?\n"
        "Options:\nA. True.\nB. False."
    )
    assert r.answer == "B"  # row 7 has gold F
    assert A.render(row(8)).answer == "A"  # gold T
    assert r.instruction_removed and "Respond ONLY" not in r.problem
    assert (r.n_series, r.option_series) == (1, 0)
    A.check_rendered(r)
    q = A.to_question(r)
    assert q.question_id == "tsaqa_test_000007"
    assert q.task_type == "scenario_understanding"
    assert q.system == A.SYSTEM_PROMPT
    assert (q.source_category, q.domain) == ("characterization/true_or_false", "web")


def test_a_question_without_the_instruction_is_kept_and_not_counted():
    plain = row(1, question="Is there a trend?\n\n" + TF_CHOICES)
    r = A.render(plain)
    assert not r.instruction_removed and "Is there a trend?\nOptions:\nA. True." in r.problem


def test_comparison_has_two_series_each_with_its_context():
    r = A.render(row(3, "comparison"))
    assert r.problem.startswith(
        "Time series 1: [3.5, 3.625, 3.75]\n"
        "Context of time series 1: Hourly load of one zone.\n"
        "Time series 2: [-497.5, -497.4, -497.2]\n"
        "Context of time series 2: Hourly pedestrian counts.\n"
        "Which time series has the stronger trend?\nOptions:\nA. Time series 1\n"
    )
    assert (r.n_series, r.answer, r.domain) == (2, "D", "mixed")
    assert len(r.series_keys) == 2
    A.check_rendered(r)


def test_series_choices_stay_options_and_only_the_first_context_is_shown():
    r = A.render(row(2, "transformation"))
    assert "Context: Daily unit sales.\n" in r.problem
    assert "ECG" not in r.problem and "Sunspots" not in r.problem
    assert (r.n_series, r.option_series) == (1, 4)
    A.check_rendered(r)
    options = parse_text(r.problem, choice=True).options
    assert options["A"] == "[12, 12.12, 12.25]" and list(options) == list("ABCD")
    out, drops = remove_numbers([A.to_question(r)], level="none", seed=0, cfg=None)
    assert drops == {} and out[0].problem.count(OMITTED) == 1
    assert parse_text(out[0].problem, choice=True).options == options  # the choices stay


def test_a_candidate_series_in_the_question_is_a_second_series():
    r = A.render(row(4, "candidate"))
    assert "given time series?\n[24, 24.12, 24.25]\nOptions:\nA. True.\nB. False." in r.problem
    assert (r.n_series, r.option_series, r.domain) == (2, 0, "nature")
    A.check_rendered(r)
    out, drops = remove_numbers([A.to_question(r)], level="none", seed=0, cfg=None)
    assert drops == {} and out[0].problem.count(OMITTED) == 2


def test_categories_and_domains():
    assert A.category(row(0, "classification")) == "classification/multiple_choices"
    assert A.category(row(0, "order")) == "temporal_relationship/ordering"
    assert A.category(row(0, "ordering_letter")) == "temporal_relationship/ordering_letter"
    tf = row(0, "candidate", question_type="ordering")
    assert A.category(tf) == "temporal_relationship/ordering_true_or_false"
    assert A.domain(row(0, domain='["energy", "energy"]')) == "energy"
    assert A.domain(row(0, domain='["energy", "sales"]')) == "mixed"
    assert A.domain(row(0, domain="[not json")) == "[not json"
    assert A.domain(row(0, domain="[1, 2]")) == "[1, 2]"


def test_a_control_character_before_a_choice_is_removed():
    r = A.render(row(0, question="Which period?\n\nChoices:\nA: \x1fPeriod 1\nB: \x1fPeriod 2\n"))
    assert r.problem.endswith("Options:\nA. Period 1\nB. Period 2")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"question": "Is there a trend?\nT: True.\nF: False."}, "no 'Choices:' line"),
        (
            {"question": "Is there a trend?\n\nChoices:\nT: True.\nmaybe"},
            "not written as 'X: text'",
        ),
        ({"question": "Is there a trend?\n\nChoices:\n"}, "not written as 'X: text'"),
        ({"input_ts": "[[1.5, 2.5], [3.5, 4.5]]"}, "2 series but 1 descriptions"),
    ],
)
def test_render_refuses_an_unknown_layout(change, error):
    with pytest.raises(ValueError, match=f"row 5: .*{error}"):
        A.render(row(5, **change))


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"meta_info": "Values lie in [0, 1]."}, "parser finds 2 series, rendered 1"),
        ({"answer": "D"}, "gold 'D' not in"),
        ({"question": "Which?\n\nChoices:\nA: one\nC: two\n", "answer": "A"}, "not_consecutive"),
    ],
)
def test_parser_check_refuses_what_the_shared_tools_would_misread(change, error):
    with pytest.raises(ValueError, match=f"tsaqa_test_000005: .*{error}"):
        A.check_rendered(A.render(row(5, **change)))


def test_identical_options():
    same = "Classify.\n\nChoices:\nA: normal\nB: abnormal\nC: normal\n"
    assert A.identical_options(A.render(row(0, "classification", question=same))) == [["A", "C"]]
    for kind in KINDS:
        assert A.identical_options(A.render(row(0, kind))) == []


# ---------------------------------------------------------------- drops


def test_ordering_answers_and_duplicates_are_dropped_with_a_reason():
    rows = [
        row(0),
        row(1, "order"),
        row(2, input_ts="[9.5]", answer="T"),
        row(3, input_ts="[9.5]", answer="T"),  # same prompt and answer as row 2: copy
        row(4, input_ts="[8.5]", answer="T"),
        row(5, input_ts="[8.5]", answer="F"),  # same prompt as row 4, other answer: both go
        row(6, input_ts="[9.5]", meta_info="Another source."),  # not the same prompt
    ]
    kept, drops = A.usable_rows(rows)
    assert [r.index for r in kept] == [0, 2, 6]
    stratum = "characterization/true_or_false"
    assert drops == {
        "answer_not_single_letter": {"temporal_relationship/ordering": 1},
        "duplicate_copy": {stratum: 1},
        "duplicate_conflicting_answers": {stratum: 2},
    }


def test_identical_options_and_length_drops():
    rows = benchmark(20)
    same = "Classify.\n\nChoices:\nA: normal\nB: normal\n"
    rows[1] = row(1, "classification", question=same, answer="A")
    rows[6] = row(6, input_ts=_series(6, n=700))  # too long on its own
    medium = (12, 24, 36, 48)  # fit, but not with 3 examples
    for i in medium:
        rows[i] = row(i, input_ts=_series(i, n=350))
    res = run(rows)
    stratum = "characterization/true_or_false"
    in_pool = sum(q.question_id in {f"tsaqa_test_{i:06d}" for i in medium} for q in res.pool)
    assert res.drops["identical_options"] == {"classification/multiple_choices": 1}
    assert res.drops["too_long"] == {stratum: 1}
    assert res.drops["too_long_fewshot"] == {stratum: 4 - in_pool} and in_pool < 4
    assert res.drops.keys() <= A.DROP_REASONS.keys()  # every reason is documented
    used = {q.question_id for q in res.sample + res.pool}
    assert "tsaqa_test_000001" not in used and "tsaqa_test_000006" not in used
    assert not {q.question_id for q in res.sample} & {f"tsaqa_test_{i:06d}" for i in medium}
    assert all(A.prompt_tokens(q, len) <= 3000 for q in res.few_shot)
    assert res.available[stratum] == 20 - 1 - 4 - (A.POOL_PER_STRATUM - in_pool)


def test_every_row_is_accounted_for():
    rows = [*benchmark(), row(900, "order"), row(901, "order")]
    res = run(rows)
    dropped = sum(sum(c.values()) for c in res.drops.values())
    assert dropped + len(res.pool) + sum(res.available.values()) == len(rows)
    assert sum(res.instruction_removed.values()) == len(rows) - 2  # all but the ordering rows


# ---------------------------------------------------------------- pool, sample, few-shot


def test_sample_is_stratified_seed_stable_and_apart_from_the_pool():
    res = run(benchmark())
    ids = [q.question_id for q in res.sample]
    assert len(ids) == len(set(ids)) == 12
    assert Counter(q.source_category for q in res.sample) == dict.fromkeys(res.available, 2)
    assert len(res.available) == len(KINDS)
    assert Counter(q.source_category for q in res.pool) == dict.fromkeys(
        res.available, A.POOL_PER_STRATUM
    )
    assert not set(ids) & {q.question_id for q in res.pool}
    # the file cycles through the strata: the first 6 questions are 6 different strata
    assert len({q.source_category for q in res.sample[:6]}) == 6
    assert [q.question_id for q in run(benchmark()).sample] == ids  # same seed, same sample
    assert [q.question_id for q in run(benchmark(), seed=7).sample] != ids


def test_few_shot_is_paired_with_the_sample():
    res = run(benchmark())
    assert [q.question_id for q in res.few_shot] == [q.question_id for q in res.sample]
    pool_problems = {q.problem for q in res.pool}
    for zero, few in zip(res.sample, res.few_shot, strict=True):
        assert few.problem.endswith(f"### Question\n{zero.problem}")
        assert few.problem.count("Correct answer: ") == 3
        assert (few.response, few.system) == (zero.response, zero.system)
        examples = few.problem.split("### Question\n")[0].split("### Example ")[1:]
        assert all(
            e.split("\n", 1)[1].split("\nCorrect answer")[0] in pool_problems for e in examples
        )


def test_build_few_shot_rules():
    pool = _questions("classification", range(8))
    qs = _questions("classification", range(8, 12))
    out = A.build_few_shot(qs, pool, k=3, with_reasoning=False, seed=1)
    assert [q.question_id for q in out] == [q.question_id for q in qs]
    assert out == A.build_few_shot(qs, pool, k=3, with_reasoning=False, seed=1)
    first = out[0].problem.split("### Question")[0]
    assert all(q.problem.startswith(first) for q in out)  # one set of examples per stratum
    assert {first.count(f"Correct answer: {x}") for x in "ABC"} == {1}  # different gold letters
    with pytest.raises(ConfigError, match="no gold reasoning"):
        A.build_few_shot(qs, pool, k=3, with_reasoning=True, seed=1)
    with pytest.raises(ValueError, match="both in the pool"):
        A.build_few_shot(pool[:1], pool, k=3, with_reasoning=False, seed=1)
    with pytest.raises(ValueError, match="no few-shot pool for characterization/true_or_false"):
        A.build_few_shot(_questions("tf", [20]), pool, k=3, with_reasoning=False, seed=1)
    with pytest.raises(ValueError, match="need 3"):
        A.build_few_shot(qs, pool[:2], k=3, with_reasoning=False, seed=1)


def test_series_groups_link_questions_through_shared_series():
    a, b, c = "[1.5, 2.5]", "[3.5, 4.5]", "[5.5, 6.5]"
    rows = [
        row(0, input_ts=a),
        row(1, "comparison", input_ts=f"[{a}, {b}]"),
        row(2, "classification", input_ts=b),
        row(3, input_ts=c),
    ]
    keys = A.series_groups([A.render(r) for r in rows])
    assert keys["tsaqa_test_000000"] == keys["tsaqa_test_000001"] == keys["tsaqa_test_000002"]
    assert keys["tsaqa_test_000003"] != keys["tsaqa_test_000000"]
    again = A.series_groups([A.render(r) for r in reversed(rows)])
    assert again == keys  # the key does not depend on the row order


def test_a_question_sharing_a_series_with_the_pool_is_dropped():
    rows = benchmark()
    # the comparison stratum: only 10 questions, so all of them go to the pool
    rows = [r for r in rows if r.task != "comparison" or r.index < 10 * len(KINDS)]
    shared = next(r for r in rows if r.task == "comparison")
    first_series = shared.input_ts[1:].split("]")[0] + "]"
    others = [r for r in rows if r.task == "classification"][:4]
    for r in others:  # 4 classification questions get that comparison question's first series
        meta = f"Sensor {r.index} of a wafer line."  # another context: not a duplicate prompt
        rows[rows.index(r)] = row(r.index, "classification", input_ts=first_series, meta_info=meta)
    res = run(rows)
    dropped = res.drops["shares_series_with_pool"]
    in_pool = sum(q.question_id in {f"tsaqa_test_{r.index:06d}" for r in others} for q in res.pool)
    assert dropped == {"classification/multiple_choices": 4 - in_pool} and in_pool < 4
    keys = A.series_groups([A.render(r) for r in rows])
    pool_keys = {keys[q.question_id] for q in res.pool}
    assert not pool_keys & {keys[q.question_id] for q in res.sample}
    assert "comparison/multiple_choices" not in res.available


def test_interleave():
    qs = _questions("tf", [5, 1]) + _questions("classification", [4, 2, 0])
    order = [q.question_id[-1] for q in A.interleave(qs)]
    assert order == ["1", "0", "5", "2", "4"]  # characterization, classification, …
    assert A.interleave([]) == []


# ---------------------------------------------------------------- whole run


def _prepare(tmp_path, monkeypatch, rows=None):
    """A fake ``test.parquet`` pinned as the official one; the rows come from ``benchmark``."""
    parquet = tmp_path / "raw" / "tsaqa" / "test.parquet"
    parquet.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_bytes(b"not a real parquet file")
    monkeypatch.setattr(A, "PARQUET_SHA256", file_sha256(parquet))
    monkeypatch.setattr(A, "load_rows", lambda _path: rows or benchmark())
    monkeypatch.setattr(A, "load_token_counter", lambda _dir: len)
    return parquet


def _cfg(tmp_path, size=18):
    return load_config(
        "configs/e5_tsaqa.yaml",
        [
            f"data.raw_dir={tmp_path / 'raw'}",
            f"data.question_dir={tmp_path / 'questions'}",
            f"data.splits_dir={tmp_path / 'splits'}",
            f"data.benchmark_sample_size={size}",
            f"inference.max_model_len={A.ANSWER_ROOM + 3000}",
        ],
    )


def test_convert_writes_ids_sample_and_few_shot(tmp_path, monkeypatch, caplog):
    _prepare(tmp_path, monkeypatch, [*benchmark(), row(900, "order")])
    with caplog.at_level(logging.INFO):
        ids_path, src, fs = A.convert(_cfg(tmp_path))
    assert "dropped answer_not_single_letter: 1" in caplog.text
    assert "answer instruction removed from 84 of 84" in caplog.text
    assert ids_path.name == "tsaqa_test_seed42.txt"
    ids = read_ids(ids_path)
    assert ids == [q.question_id for q in read_questions(src)] and len(ids) == 18
    assert [q.question_id for q in read_questions(fs)] == ids
    before = [file_sha256(p) for p in (ids_path, src, fs)]
    A.convert(_cfg(tmp_path))
    assert [file_sha256(p) for p in (ids_path, src, fs)] == before  # byte-identical


def test_convert_keeps_a_committed_id_list(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    ids_path, src, _fs = A.convert(_cfg(tmp_path))
    first = read_ids(ids_path)
    assert A.convert(_cfg(tmp_path))[0] == ids_path  # same sample: accepted
    assert read_ids(ids_path) == first
    with pytest.raises(ConfigError, match="different sample ids; refusing to overwrite"):
        A.convert(_cfg(tmp_path, size=17))
    assert read_ids(ids_path) == first  # untouched, and the questions too
    assert [q.question_id for q in read_questions(src)] == first
    ids_path.unlink()  # changing the sample on purpose
    A.convert(_cfg(tmp_path, size=17))
    assert len(read_ids(ids_path)) == 17


def test_convert_refuses_another_file(tmp_path, monkeypatch):
    parquet = _prepare(tmp_path, monkeypatch)
    parquet.write_bytes(b"another revision")
    with pytest.raises(ConfigError, match=r"test\.parquet: SHA-256 [0-9a-f]{12}"):
        A.convert(_cfg(tmp_path))
    assert not (tmp_path / "splits").exists()  # nothing written


def test_the_pinned_hash_is_the_download_script_one():
    assert A.PARQUET_SHA256 == tc.PARQUET_SHA256
    script = Path("data/download_tsaqa.sh").read_text(encoding="utf-8")
    assert f'SHA256="{A.PARQUET_SHA256}"' in script
    assert f'REVISION="{A.REVISION}"' in script


def test_convert_needs_the_file_and_the_tokenizer(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(A, "load_token_counter", lambda _dir: None)
    with pytest.raises(ConfigError, match=r"tokenizer\.json"):
        A.convert(cfg)
    monkeypatch.setattr(A, "load_token_counter", lambda _dir: len)
    with pytest.raises(ConfigError, match="not found; download"):
        A.convert(cfg)
