"""Reading multiple-choice answers the way the official scorer does."""

import pytest

from timeomni_t3.common.answers import choice_answer, is_single_letter, not_single_letter
from timeomni_t3.common.schema import ScoredItem


@pytest.mark.parametrize(
    ("text", "answer", "single"),
    [
        ("<think>x</think>\n<answer>B</answer>", "B", True),
        ("<answer> b. </answer>", "B", True),
        ("<answer>(C)</answer>", "C", True),
        ("<answer>Option B</answer>", "OPTION B", False),
        ("<answer>B) rising trend</answer>", "B RISING TREND", False),
        ("<answer>B</answer> or <answer>C</answer>", "B", True),  # the first tag counts
        ("<answer>42</answer>", "", False),  # nothing left: upstream calls it invalid
        ("<answer></answer>", "", False),
        ("<think>never closes", None, False),
    ],
)
def test_choice_answer_follows_upstream(text, answer, single):
    assert choice_answer(text) == answer
    assert is_single_letter(text) is single


def _item(qid: str, task: str, pred: str, *, valid: bool = True) -> ScoredItem:
    return ScoredItem(
        question_id=qid,
        problem="p",
        pred_rat=pred,
        response="B" if task != "event_aware_forecasting" else "[1.0, 2.0]",
        task_type=task,  # type: ignore[arg-type]
        system="s",
        reward=0.0,
        is_valid=valid,
    )


def test_not_single_letter_counts_valid_choice_answers_only():
    items = [
        _item("1", "causality_discovery", "<answer>B</answer>"),
        _item("2", "causality_discovery", "<answer>Option B</answer>"),
        _item("3", "causality_discovery", "<answer>Answer: C</answer>"),
        _item("4", "decision_making", "<answer>A) charge at night</answer>"),
        _item("5", "decision_making", "no answer tag", valid=False),  # invalid: not counted
        _item("6", "event_aware_forecasting", "<answer>[1.0, 2.0]</answer>"),  # a series
    ]
    counts = not_single_letter(items)
    assert counts == {"causality_discovery": 2, "decision_making": 1}
    assert counts["scenario_understanding"] == 0
