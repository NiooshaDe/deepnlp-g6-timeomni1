"""P2-04 Task 1 analysis, on synthetic data (no real model output is used or produced)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from timeomni_t3.common.schema import Question, ScoredItem
from timeomni_t3.parsa import task1_analysis as t1
from timeomni_t3.shared import stats

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"
UPSTREAM_UTILS = Path("third_party/TimeOmni-1/eval/utils.py")


def _question(i: int = 0, gold: str = "B") -> Question:
    return Question(
        question_id=f"{i}_{t1.TASK}_test",
        problem=f"SYNTHETIC {i}. Options:\nA: up\nB: down\nC: flat\nD: noise",
        response=gold,
        task_type=t1.TASK,
        domain="synthetic",
        system=SYSTEM,
    )


def _scored(pred_rat: str, *, gold: str = "B", i: int = 0) -> ScoredItem:
    """A scored item graded the way upstream grades it (via the module's own letter reader)."""
    letter = t1.extract_letter(pred_rat)
    return ScoredItem(
        **_question(i, gold).model_dump(exclude={"source_category"}),
        pred_rat=pred_rat,
        reward=1.0 if letter == gold else 0.0,
        is_valid=letter is not None and not stats.is_empty_output(pred_rat),
    )


# ---------------------------------------- 1. the letter, as upstream reads it

# (model output, letter upstream grades); verified against upstream compute_reward on 18 Dec
LETTER_CASES = [
    ("<answer>B</answer>", "B"),
    ("<answer> b </answer>", "B"),
    ("<answer>B.</answer>", "B"),  # punctuation removed (eval/utils.py line 50)
    ("<answer>(B)</answer>", "B"),
    ("<answer>**B**</answer>", "B"),
    ("<answer>Option B</answer>", "OPTION B"),  # valid, but never equal to a gold letter
    ("<answer>A</answer> then <answer>C</answer>", "A"),  # the first tag (re.search)
    ("<think>x</think>\n<answer>\nC\n</answer>", "C"),
    ("<answer>.</answer>", None),  # nothing left after cleaning: invalid
    ("<answer></answer>", None),
    ("no tag, the answer is B", None),
]


@pytest.mark.parametrize(("pred_rat", "letter"), LETTER_CASES)
def test_letter_is_read_like_upstream(pred_rat, letter):
    assert t1.extract_letter(pred_rat) == letter


@pytest.mark.skipif(not UPSTREAM_UTILS.is_file(), reason="third_party submodule not checked out")
@pytest.mark.parametrize(("pred_rat", "letter"), LETTER_CASES)
def test_letter_agrees_with_upstream_compute_reward(pred_rat, letter):
    spec = importlib.util.spec_from_file_location("upstream_eval_utils", UPSTREAM_UTILS)
    assert spec is not None and spec.loader is not None
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    for gold in "ABCD":
        reward, valid = upstream.compute_reward(pred_rat, gold, "", t1.TASK, "x")
        ours = t1.extract_letter(pred_rat)
        assert valid == (ours is not None)
        assert reward == (1.0 if ours == gold else 0.0)


# ---------------------------------------- 2. empty output, as t3-stats counts it


def test_answer_classes():
    assert t1.classify(None) == "missing"
    assert t1.classify(_scored("")) == "invalid_empty"
    assert t1.classify(_scored("null")) == "invalid_empty"
    # whitespace is scored normally upstream (no stripping before the empty check)
    assert t1.classify(_scored("   ")) == "invalid_unextracted"
    assert t1.classify(_scored("no tag")) == "invalid_unextracted"
    assert t1.classify(_scored("<answer>B.</answer>")) == "correct"
    assert t1.classify(_scored("<answer>Option B</answer>")) == "incorrect"
    assert t1.classify(_scored("<answer>C</answer>")) == "incorrect"


def test_letter_reader_and_reward_disagree_only_on_a_bad_score():
    good = _scored("<answer>B.</answer>")
    assert not t1.disagrees_with_reward(good)
    bad = good.model_copy(update={"reward": 0.0})  # a scorer that ignored the punctuation rule
    assert t1.disagrees_with_reward(bad)
    assert not t1.disagrees_with_reward(_scored(""))  # empty: invalid with reward 0, as upstream
    assert t1.disagrees_with_reward(_scored("").model_copy(update={"is_valid": True}))


# ---------------------------------------- 3. success rate = valid / answered


def test_rates_use_answered_and_all_questions():
    classes = ["correct"] * 3 + ["incorrect"] * 3 + ["invalid_unextracted"] * 2 + ["missing"] * 2
    s = t1.summarise(classes)
    assert s["n"] == 10 and s["answered"] == 8 and s["valid"] == 6 and s["missing"] == 2
    assert s["success_rate"] == pytest.approx(75.0)  # 6 / 8, as get_score.py (missing never seen)
    assert s["acc_valid"] == pytest.approx(50.0)  # 3 / 6: the paper's number
    assert s["acc_all"] == pytest.approx(30.0)  # 3 / 10: an unanswered question counts as wrong
    assert t1.summarise([])["success_rate"] is None
    with pytest.raises(ValueError, match="unknown answer classes"):
        t1.summarise(["correct", "valid"])  # a typo must not vanish from the counts


# ---------------------------------------- 4. Markdown cells


def test_cell_keeps_one_table_row():
    assert t1.cell("a | b") == "a \\| b"
    assert t1.cell("line 1\n\n  line 2\r\nline 3") == "line 1 line 2 line 3"
    assert t1.cell("`code`") == "'code'"  # the cell is printed inside a code span
