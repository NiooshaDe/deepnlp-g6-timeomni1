"""Benchmark-independent E8 parts (P4-05). Every item here is SYNTHETIC."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.hamidreza import e8_items as E
from timeomni_t3.parsa.tsrbench import (
    few_shot_problem,
    pick_examples,
    split_pool,
    stratified_sample,
)
from timeomni_t3.shared.problem_parser import parse_problem
from timeomni_t3.shared.remove_numbers import transform as remove_numbers

E8 = "configs/e8_uci_har.yaml"  # any Extension B config; the transform only needs one


def item(i=0, category="kind_0", **kw):
    base = E.Item(
        question_id=f"synthetic_{i:03d}",
        series=[("Time series", [i + 0.25, i + 1.5, i - 2.0, i + 0.75])],
        question="Which pattern does the series show?",
        options=["rising", "falling", "flat"],
        gold=i % 3,
        category=category,
        domain="synthetic",
        context="SYNTHETIC sensor, one value per hour",
    )
    return replace(base, **kw)


def words(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------- one item


def test_layout_and_fields():
    q = E.to_question(item(1))
    assert q.problem == (
        "Time series: [1.25, 2.50, -1.00, 1.75]\n"
        "Context: SYNTHETIC sensor, one value per hour\n"
        "Which pattern does the series show?\n"
        "Options:\nA. rising\nB. falling\nC. flat"
    )
    assert (q.response, q.source_category, q.task_type) == ("B", "kind_0", "scenario_understanding")


def test_fixed_decimals():
    assert "[1.2500, 2.5000, -1.0000, 1.7500]" in E.to_question(item(1, decimals=4)).problem


def test_several_series_and_many_options_are_read_back():
    options = [f"class {n}" for n in range(9)]
    many = item(series=[("x", [1, 2]), ("y", [3, 4]), ("z", [5, 6])], options=options, gold=8)
    q = E.to_question(many)
    parsed = parse_problem(q)
    assert [s.items for s in parsed.series] == [("1", "2"), ("3", "4"), ("5", "6")]
    assert q.response == "I" and parsed.options["I"].strip() == "class 8"


def test_context_is_optional():
    assert "Context" not in E.to_question(item(context=" ")).problem


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"series": []}, "no_series"),
        ({"series": [("x", [1.0]), ("y", [])]}, "no_series"),
        ({"series": [("x", [1.0, float("nan")])]}, "non_finite_value"),
        ({"series": [("x", [float("inf"), 1.0])]}, "non_finite_value"),
        ({"question": " "}, "missing_text"),
        ({"options": ["rising", ""]}, "missing_text"),
        ({"category": ""}, "missing_text"),
        ({"options": ["rising"]}, "bad_options"),
        ({"options": [f"o{n}" for n in range(27)]}, "bad_options"),
        ({"gold": 3}, "gold_not_an_option"),
        ({"gold": -1}, "gold_not_an_option"),
        ({"options": ["rising", "rising ", "flat"]}, "identical_options"),
        ({"context": "earlier values [1, 2, 3]"}, "parser_mismatch"),
        ({"options": ["rising", "falling\nC. steady", "flat"]}, "parser_mismatch"),
    ],
)
def test_rejections_are_named(change, reason):
    with pytest.raises(E.Rejected) as e:
        E.to_question(item(**change))
    assert e.value.reason == reason and "synthetic_000" in str(e.value)


def test_every_item_is_converted_or_counted():
    items = [item(0), item(1, gold=9), item(2, "kind_1", gold=9), item(3, series=[])]
    questions, drops = E.to_questions(items)
    assert [q.question_id for q in questions] == ["synthetic_000"]
    assert drops == {
        "gold_not_an_option": Counter(kind_0=1, kind_1=1),
        "no_series": Counter(kind_0=1),
    }
    assert set(drops) <= set(E.DROP_REASONS)


def test_duplicate_ids_are_an_error():
    with pytest.raises(ValueError, match="duplicate question_id 'synthetic_000'"):
        E.to_questions([item(0), item(0)])


# ---------------------------------------------------------------- finished files


def build(k=1, size=12):
    """The whole path with the existing TSRBench helpers: pool, sample, few-shot."""
    questions, _ = E.to_questions(item(i, f"kind_{i % 3}") for i in range(45))
    keys = {q.question_id: q.question_id for q in questions}
    pool, rest = split_pool(questions, keys, per_task=4, seed=42)
    sample = stratified_sample(rest, size=size, seed=42)
    few_shot = []
    for q in sample:
        same = [p for p in pool if p.source_category == q.source_category]
        text = few_shot_problem(q.problem, pick_examples(same, k=k, seed=42))
        few_shot.append(q.model_copy(update={"problem": text}))
    return sample, few_shot, pool


def check(sample, few_shot, pool, *, k=1, limit=10_000):
    E.check_conversion(sample, few_shot, pool, k=k, count=words, limit=limit)


@pytest.mark.parametrize("k", [1, 3])
def test_a_correct_conversion_passes(k):
    sample, few_shot, pool = build(k)
    check(sample, few_shot, pool, k=k)
    assert Counter(q.source_category for q in sample) == dict.fromkeys(
        ("kind_0", "kind_1", "kind_2"), 4
    )
    changed, dropped = remove_numbers(sample, level="none", seed=42, cfg=load_config(E8))
    assert len(changed) == 12 and not dropped


def test_pool_questions_and_series_may_not_be_evaluated():
    sample, few_shot, pool = build()
    with pytest.raises(ValueError, match="also in the few-shot pool"):
        check(sample, few_shot, [*pool, sample[0]])
    twin = sample[0].model_copy(update={"question_id": "other", "source_category": "kind_9"})
    with pytest.raises(ValueError, match="shares a series with the few-shot pool"):
        check(sample, few_shot, [*pool, twin])


def test_few_shot_must_stay_paired():
    sample, few_shot, pool = build()
    for broken in (few_shot[1:], few_shot[::-1]):
        with pytest.raises(ValueError, match="in the same order"):
            check(sample, broken, pool)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda q: {"response": "B" if q.response == "A" else "A"}, "more than the problem text"),
        (lambda q: {"problem": q.problem + "\nThink."}, "does not end with the question"),
        (lambda q: {"problem": q.problem.replace("Correct answer: ", "Answer: ")}, "0 examples"),
    ],
)
def test_changed_few_shot_prompts_are_found(change, message):
    sample, few_shot, pool = build()
    few_shot[0] = few_shot[0].model_copy(update=change(few_shot[0]))
    with pytest.raises(ValueError, match=message):
        check(sample, few_shot, pool)


def test_number_of_examples_and_their_source():
    sample, few_shot, pool = build(k=3)
    with pytest.raises(ValueError, match="3 examples from the pool, expected 1"):
        check(sample, few_shot, pool, k=1)
    with pytest.raises(ValueError, match="0 examples from the pool, expected 3"):
        check(sample, few_shot, [], k=3)


def test_gold_letter_duplicates_and_empty_sample():
    sample, few_shot, pool = build()
    bad = [sample[0].model_copy(update={"response": "Z"}), *sample[1:]]
    with pytest.raises(ValueError, match="gold 'Z' is not an option"):
        check(bad, few_shot, pool)
    with pytest.raises(ValueError, match="more than once"):
        check([*sample, sample[0]], [*few_shot, few_shot[0]], pool)
    with pytest.raises(ValueError, match="the sample is empty"):
        check([], [], pool)


def test_unknown_few_shot_question_is_reported():
    sample, few_shot, pool = build()
    few_shot[0] = few_shot[0].model_copy(update={"question_id": "unknown"})
    with pytest.raises(ValueError, match="in the same order"):
        check(sample, few_shot, pool)


def test_token_limit_covers_both_conditions():
    sample, few_shot, pool = build()
    longest = max(E.prompt_tokens(q, words) for q in sample)
    with pytest.raises(ValueError, match="few-shot prompt has") as e:
        check(sample, few_shot, pool, limit=longest)
    assert "zero-shot" not in str(e.value)
    with pytest.raises(ValueError, match=r"24 problem\(s\)(.|\n)*and 4 more"):
        check(sample, few_shot, pool, limit=1)
