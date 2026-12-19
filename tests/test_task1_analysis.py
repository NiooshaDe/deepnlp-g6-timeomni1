"""P2-04 Task 1 analysis, on synthetic data (no real model output is used or produced)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem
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


# ---------------------------------------- 5. loading a scored run folder

E0 = "configs/e0_reproduction.yaml"
PATTERN = ["<answer>B</answer>", "<answer>C</answer>", "", "no tag", "<answer>B.</answer>"]
# classes for gold B:  correct,  incorrect,  invalid_empty,  invalid_unextracted,  correct


def _originals(split: str) -> list[Question]:
    """Synthetic official file: the paper's Task 1 count plus a few questions of another task."""
    n = t1.PAPER_TEST_COUNTS[(t1.TASK, split)]
    other = [
        _question(i).model_copy(
            update={
                "question_id": f"{i}_causality_discovery_test",
                "task_type": "causality_discovery",
            }
        )
        for i in range(3)
    ]
    return [_question(i) for i in range(n)] + other


def _write_run(
    folder: Path,
    items: list[ScoredItem],
    *,
    model: str,
    split: str,
    label: dict[str, object] | None = None,
) -> None:
    """``label`` overrides run.json fields (a mislabelled run) or sets ``max_model_len``."""
    label = dict(label or {})
    max_model_len = label.pop("max_model_len", 16384)
    run = RunSettings(
        experiment="E0_reproduction",
        person="nioosha",
        extension="reproduction",
        condition=label.get("condition", "original"),
        level="na",
        seed=42,
        benchmark="timeomni",
        split=label.get("split", split),
        model=label.get("model", model),
        model_id="synthetic",
        question_file=f"data/raw/timeomni/timeomni1_{split}_test.json",
        question_sha256="0" * 64,
        n_questions=len(items),
        inference={"max_model_len": max_model_len, "batch_size": 8 if split == "id" else 32},
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(run.model_dump_json(), encoding="utf-8")
    summary = {}
    for task in {x.task_type for x in items}:
        xs = [x for x in items if x.task_type == task]
        valid = [x for x in xs if x.is_valid]
        summary[task] = {
            "overall_score": sum(x.reward for x in xs) / len(xs),
            "success_rate": len(valid) / len(xs),
            "valid_score": sum(x.reward for x in valid) / len(valid) if valid else 0.0,
            "total_samples": len(xs),
            "valid_samples": len(valid),
        }
    rows = [summary, *(x.model_dump(mode="json") for x in items)]
    (folder / "scores.json").write_text(json.dumps(rows), encoding="utf-8")


def _items(split: str) -> list[ScoredItem]:
    return [_scored(PATTERN[i % 5], i=i) for i in range(t1.PAPER_TEST_COUNTS[(t1.TASK, split)])] + [
        _scored("<answer>A</answer>", i=i).model_copy(
            update={
                "question_id": f"{i}_causality_discovery_test",
                "task_type": "causality_discovery",
            }
        )
        for i in range(3)
    ]


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """Synthetic official files (pinned in the test) and the two scored TimeOmni-1-7B runs."""
    raw = tmp_path / "raw"
    for split in ("id", "ood"):
        f = raw / "timeomni" / f"timeomni1_{split}_test.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps([q.model_dump(mode="json") for q in _originals(split)]))
        monkeypatch.setitem(stats.OFFICIAL_SHA256, split, stats.file_sha256(f))
    cfg = load_config(E0, [f"data.raw_dir={raw}", f"output.dir={tmp_path / 'out'}"])
    for split in ("id", "ood"):
        _write_run(
            run_path(cfg, split, "timeomni-1-7b"), _items(split), model="timeomni-1-7b", split=split
        )
    return cfg


def test_load_run_reads_every_task1_question(ws):
    run = t1.load_run(ws, "ood", "timeomni-1-7b")
    assert run is not None and run.model == "timeomni-1-7b" and run.split == "ood"
    assert len(run.answers) == 899  # Task 1 only; the other task's 3 answers are ignored
    s = t1.summarise(a.cls for a in run.answers)
    # 899 = 179 rounds of PATTERN + its first 4
    assert (s["correct"], s["incorrect"], s["invalid_empty"], s["invalid_unextracted"]) == (
        359,
        180,
        180,
        180,
    )
    assert run.disagreements == 0 and run.settings.inference["batch_size"] == 32
    assert [a.letter for a in run.answers[:5]] == ["B", "C", None, None, "B"]
    assert t1.load_run(ws, "id", "qwen2.5-7b-instruct") is None  # not scored yet: skipped


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ({"split": "ood"}, "run.json says"),
        ({"model": "qwen2.5-7b-instruct"}, "run.json says"),
        ({"condition": "no_numbers"}, "run.json says"),
        ({"max_model_len": 4096}, "max_model_len 4096"),
    ],
)
def test_load_run_refuses_another_run(ws, label, message):
    _write_run(
        run_path(ws, "id", "timeomni-1-7b"),
        _items("id"),
        model="timeomni-1-7b",
        split="id",
        label=label,
    )
    with pytest.raises(t1.AnalysisError, match=message):
        t1.load_run(ws, "id", "timeomni-1-7b")


def test_load_run_refuses_another_official_file(ws, monkeypatch):
    monkeypatch.setitem(stats.OFFICIAL_SHA256, "id", "f" * 64)
    with pytest.raises(stats.PairingError, match="SHA-256"):
        t1.load_run(ws, "id", "timeomni-1-7b")


def test_load_run_needs_the_papers_question_count(ws, monkeypatch):
    f = Path(ws.data.raw_dir) / "timeomni" / "timeomni1_id_test.json"
    f.write_text(json.dumps([q.model_dump(mode="json") for q in _originals("id")[1:]]))
    monkeypatch.setitem(stats.OFFICIAL_SHA256, "id", stats.file_sha256(f))
    with pytest.raises(t1.AnalysisError, match="199 Task 1 questions, expected 200"):
        t1.load_run(ws, "id", "timeomni-1-7b")


def test_load_run_refuses_an_answer_to_another_question(ws):
    items = _items("id")
    items[0] = items[0].model_copy(update={"problem": "SYNTHETIC changed"})
    _write_run(run_path(ws, "id", "timeomni-1-7b"), items, model="timeomni-1-7b", split="id")
    with pytest.raises(stats.PairingError, match="problem differs"):
        t1.load_run(ws, "id", "timeomni-1-7b")


def test_missing_answers_are_an_error_unless_allowed(ws):
    items = _items("id")
    del items[0]
    _write_run(run_path(ws, "id", "timeomni-1-7b"), items, model="timeomni-1-7b", split="id")
    with pytest.raises(t1.AnalysisError, match="1 of 200 Task 1 questions have no scored answer"):
        t1.load_run(ws, "id", "timeomni-1-7b")
    run = t1.load_run(ws, "id", "timeomni-1-7b", allow_missing=True)
    assert run is not None
    s = t1.summarise(a.cls for a in run.answers)
    assert s["missing"] == 1 and s["n"] == 200 and s["answered"] == 199
    assert run.answers[0].item is None and run.answers[0].letter is None


def test_summary_must_agree_with_the_items(ws):
    folder = run_path(ws, "id", "timeomni-1-7b")
    rows = json.loads((folder / "scores.json").read_text())
    rows[0][t1.TASK]["valid_samples"] += 1
    (folder / "scores.json").write_text(json.dumps(rows))
    with pytest.raises(t1.AnalysisError, match=r"summary in scores\.json disagrees"):
        t1.load_run(ws, "id", "timeomni-1-7b")
    del rows[0][t1.TASK]
    (folder / "scores.json").write_text(json.dumps(rows))
    with pytest.raises(t1.AnalysisError, match=f"no {t1.TASK} summary"):
        t1.load_run(ws, "id", "timeomni-1-7b")


def test_disagreements_with_the_reward_are_counted(ws):
    items = _items("id")
    items[4] = items[4].model_copy(update={"reward": 0.0})  # "B." graded wrong: punctuation kept
    _write_run(run_path(ws, "id", "timeomni-1-7b"), items, model="timeomni-1-7b", split="id")
    run = t1.load_run(ws, "id", "timeomni-1-7b")
    assert run is not None and run.disagreements == 1
