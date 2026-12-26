"""P2-04 Task 1 analysis, on synthetic data (no real model output is used or produced)."""

from __future__ import annotations

import importlib.util
import json
import re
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


# ---------------------------------------- 4. table 1: scores vs paper

README = Path("third_party/TimeOmni-1/README.md")


def _row(table: str, model: str, split: str) -> list[str]:
    """The cells of one data row of a Markdown table."""
    rows = [line for line in table.splitlines() if line.startswith(f"| {model} | {split} |")]
    assert len(rows) == 1, table
    return [c.strip() for c in rows[0].strip("|").split(" | ")]


def _fake_run(classes: list[str], *, split: str = "id", disagreements: int = 0) -> t1.Run:
    """A Run built in memory: only the answer classes and run.json matter for table 1."""
    settings = RunSettings(
        experiment="E0_reproduction",
        person="nioosha",
        extension="reproduction",
        condition="original",
        level="na",
        seed=42,
        benchmark="timeomni",
        split=split,
        model="timeomni-1-7b",
        model_id="synthetic",
        question_file="q.json",
        question_sha256="0" * 64,
        n_questions=len(classes),
        inference={"batch_size": 8},
        runtime_min=12.6,
    )
    answers = tuple(t1.Answer(_question(i), None, c) for i, c in enumerate(classes))
    return t1.Run("timeomni-1-7b", split, settings, answers, disagreements)


def test_std_error_is_the_binomial_one():
    assert t1.std_error(90.0, 200) == pytest.approx(2.1213, abs=1e-4)
    assert t1.std_error(66.6667, 120) == pytest.approx(4.3033, abs=1e-4)
    assert t1.std_error(100.0, 50) == 0.0
    assert t1.std_error(None, 50) is None
    assert t1.std_error(50.0, 0) is None


def test_wilson_interval_stays_wide_in_small_perfect_groups():
    assert t1.wilson_interval(30, 30) == pytest.approx((88.649, 100.0), abs=1e-3)
    assert t1.wilson_interval(0, 30) == pytest.approx((0.0, 11.351), abs=1e-3)
    assert t1.wilson_interval(10, 13) == pytest.approx((49.74, 91.82), abs=0.01)
    assert t1.wilson_interval(0, 0) is None


@pytest.mark.skipif(not README.is_file(), reason="third_party submodule not checked out")
@pytest.mark.parametrize("model", ["timeomni-1-7b", "qwen2.5-7b-instruct"])
def test_paper_values_match_the_upstream_readme(model):
    label = {"timeomni-1-7b": "TimeOmni-1-7B", "qwen2.5-7b-instruct": "Qwen2.5-Instruct-7B"}[model]
    text = README.read_text(encoding="utf-8")
    rows = [
        [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)]
        for r in re.findall(r"<tr>(.*?)</tr>", text, re.DOTALL)
    ]
    matches = [r for r in rows if r and r[0] == label]
    assert len(matches) == 1  # columns 1 and 2: Task 1 ID and OOD, "ACC/SR"
    for split, value in zip(("id", "ood"), matches[0][1:3], strict=True):
        assert value == f"{t1.paper(model, split)[0]:.1f}/{t1.paper(model, split)[1]:.1f}"


def test_scores_table_on_the_synthetic_runs(ws):
    runs = {(m, s): t1.load_run(ws, s, m) for m in ws.model.names for s in ws.data.splits}
    table = t1.section_scores(runs, ws)
    assert table.count("\n| ") == 1 + 4  # header + 2 models × 2 splits, in config order
    head = [c.strip() for c in table.splitlines()[2].strip("|").split(" | ")]
    assert head == list(t1.SCORE_HEADERS)
    order = [tuple(line.split(" | ")[:2]) for line in table.splitlines()[4:8]]
    models = ("| timeomni-1-7b", "| qwen2.5-7b-instruct")
    assert order == [(m, sp) for m in models for sp in ("id", "ood")]
    row = dict(zip(t1.SCORE_HEADERS, _row(table, "timeomni-1-7b", "id"), strict=True))
    # ID: 200 = 40 rounds of PATTERN → 80 correct, 40 incorrect, 40 empty, 40 no tag
    assert row == {
        "model": "timeomni-1-7b",
        "split": "id",
        "status": "scored",
        "n": "200",
        "answered": "200",
        "valid": "120",
        "correct": "80",
        "acc (valid)": "66.7",
        "± SE": "4.3",
        "paper acc": "90.7",
        "gap": "-24.0",
        "gap / SE": "-5.6",
        "success rate": "60.0",
        "paper SR": "97.5",
        "acc (all)": "40.0",
        "reward disagreements": "0",
        "batch size": "8",
        "minutes": "0",
    }
    assert _row(table, "timeomni-1-7b", "ood")[15:17] == ["0", "32"]
    qwen = dict(zip(t1.SCORE_HEADERS, _row(table, "qwen2.5-7b-instruct", "ood"), strict=True))
    assert qwen["status"] == "open (not scored yet)"
    assert (qwen["n"], qwen["paper acc"], qwen["paper SR"]) == ("899", "42.8", "100.0")
    assert {qwen[k] for k in ("valid", "acc (valid)", "± SE", "gap", "batch size")} == {"–"}


def _score(classes: list[str], disagreements: int = 0) -> dict[str, str]:
    cells = t1.score_row("timeomni-1-7b", "id", _fake_run(classes, disagreements=disagreements))
    return dict(zip(t1.SCORE_HEADERS, cells, strict=True))


def test_score_row_signs_and_undefined_values():
    above = _score(["correct"] * 200)
    assert (above["acc (valid)"], above["± SE"], above["gap"]) == ("100.0", "0.0", "+9.3")
    assert above["gap / SE"] == "–"  # SE 0: the ratio is undefined, not infinite
    assert above["minutes"] == "13"
    empty = _score(["invalid_empty"] * 3, disagreements=2)
    assert [empty[k] for k in ("valid", "acc (valid)", "± SE", "gap")] == ["0", "–", "–", "–"]
    assert [empty[k] for k in ("success rate", "acc (all)", "reward disagreements")] == [
        "0.0",
        "0.0",
        "2",
    ]
    missing = _score(["missing"] * 2)
    assert [missing[k] for k in ("answered", "success rate", "acc (all)")] == ["0", "–", "0.0"]


# ---------------------------------------- 5. table 2: the length cue

WITH = "Every hour for 4 hours, 4 samples."  # option C states the series length (4)
WITHOUT = "Every hour for a while."


def _scenario_q(i: int, gold: str, option_c: str | None) -> Question:
    """A Task 1 question that the shared parser reads; ``option_c=None``: no series at all."""
    if option_c is None:
        problem = "SYNTHETIC, no series.\n\nOptions:\nA. one\nB. two\nC. three\nD. four\n"
    else:
        problem = (
            "SYNTHETIC. The input series is:[1, 2, 3, 4].\nThe input length is:4.\n\nOptions:\n"
            "A. Daily data over two years, 730 observations.\nB. Hourly data for a week.\n"
            f"C. {option_c}\nD. Monthly data for 10 years, 120 points.\n"
        )
    return _question(i, gold).model_copy(update={"problem": problem})


def _answer(q: Question, pred_rat: str) -> t1.Answer:
    letter = t1.extract_letter(pred_rat)
    item = ScoredItem(
        **q.model_dump(exclude={"source_category"}),
        pred_rat=pred_rat,
        reward=1.0 if letter == q.response else 0.0,
        is_valid=letter is not None and not stats.is_empty_output(pred_rat),
    )
    return t1.Answer(q, item, t1.classify(item))


def _cells(headers: tuple[str, ...], cells: list[str]) -> dict[str, str]:
    return dict(zip(headers, cells, strict=True))


def test_reference_row_without_a_model():
    qs = [
        _scenario_q(0, "C", WITH),  # rule picks C: right
        _scenario_q(1, "A", WITH),  # rule picks C: wrong
        _scenario_q(2, "C", WITHOUT),  # rule guesses among 4: 0.25
        _scenario_q(3, "B", WITHOUT),
        _scenario_q(4, "A", None),  # not applicable
    ]
    row = _cells(t1.REFERENCE_HEADERS, t1.reference_row("id", [t1.parsed(q) for q in qs]))
    assert row == {
        "split": "id",
        "n": "5",
        "rule n/a": "1",
        "chance": "25.0",
        "most common gold letter": "40.0",
        "with a length option": "2 (50.0 %)",
        "gold among them": "1 (50.0 %)",
        "rule acc (with)": "50.0",
        "rule acc (all)": "37.5",  # (1 + 0 + 0.25 + 0.25) / 4
    }


def test_cue_row_splits_by_the_length_option():
    answers = [
        _answer(_scenario_q(0, "C", WITH), "<answer>C</answer>"),  # picks it, right
        _answer(_scenario_q(1, "A", WITH), "<answer>C</answer>"),  # picks it, wrong
        _answer(_scenario_q(2, "A", WITH), "<answer>A</answer>"),  # ignores it, right
        _answer(_scenario_q(3, "C", WITH), ""),  # empty: not a valid answer
        _answer(_scenario_q(4, "B", WITHOUT), "<answer>B</answer>"),
        _answer(_scenario_q(5, "C", WITHOUT), "<answer>D</answer>"),
        _answer(_scenario_q(6, "A", None), "<answer>A</answer>"),  # rule n/a: left out
    ]
    run = t1.Run("timeomni-1-7b", "id", _fake_run(["correct"]).settings, tuple(answers), 0)
    row = _cells(t1.CUE_HEADERS, t1.cue_row("timeomni-1-7b", "id", run))
    assert row == {
        "model": "timeomni-1-7b",
        "split": "id",
        "status": "scored",
        "with: valid": "3",
        "with: picks a length option": "2 (66.7 %)",
        "with: acc": "66.7",
        "acc if it picks one": "50.0",
        "acc if not": "100.0",
        "without: valid": "2",
        "without: acc": "50.0",
        "rule n/a": "1",
    }


def test_cue_row_open_and_empty_groups():
    row = _cells(t1.CUE_HEADERS, t1.cue_row("qwen2.5-7b-instruct", "ood", None))
    assert row["status"] == "open (not scored yet)"
    assert {v for k, v in row.items() if k not in ("model", "split", "status")} == {"–"}
    only_without = t1.Run(
        "timeomni-1-7b",
        "id",
        _fake_run(["correct"]).settings,
        (_answer(_scenario_q(0, "B", WITHOUT), "<answer>B</answer>"),),
        0,
    )
    row = _cells(t1.CUE_HEADERS, t1.cue_row("timeomni-1-7b", "id", only_without))
    assert row["with: valid"] == "0" and row["with: picks a length option"] == "0 (–)"
    assert row["with: acc"] == row["acc if it picks one"] == row["acc if not"] == "–"
    assert (row["without: valid"], row["without: acc"]) == ("1", "100.0")


def test_length_cue_section_has_both_tables_in_order(ws):
    items = [t1.parsed(_scenario_q(i, "C", WITH)) for i in range(3)]
    runs = {("timeomni-1-7b", "id"): None}
    text = t1.section_length_cue({"id": items, "ood": items}, runs, ws)
    assert text.startswith("## 2. The length cue\n")
    assert "### 2a." in text and "### 2b." in text and text.index("### 2a.") < text.index("### 2b.")
    rows_2b = [line for line in text.split("### 2b.")[1].splitlines() if line.startswith("| ")]
    assert [r.split(" | ")[:2] for r in rows_2b[1:]] == [
        ["| timeomni-1-7b", "id"],
        ["| timeomni-1-7b", "ood"],
        ["| qwen2.5-7b-instruct", "id"],
        ["| qwen2.5-7b-instruct", "ood"],
    ]
    rows_2a = [line for line in text.split("### 2b.")[0].splitlines() if line.startswith("| ")]
    assert [r.split(" | ")[0] for r in rows_2a[1:]] == ["| id", "| ood"]


def _two_length_options(i: int, gold: str) -> Question:
    """3 options, B and C both state the length (4): the rule picks between two."""
    problem = (
        "SYNTHETIC. The input series is:[1, 2, 3, 4].\nThe input length is:4.\n\nOptions:\n"
        "A. Daily data over two years, 730 observations.\nB. Daily data, 4 samples.\n"
        "C. Every hour for 4 hours.\n"
    )
    return _question(i, gold).model_copy(update={"problem": problem})


def test_two_length_options_and_three_choices():
    row = _cells(
        t1.REFERENCE_HEADERS, t1.reference_row("ood", [t1.parsed(_two_length_options(0, "B"))])
    )
    assert (row["chance"], row["with a length option"], row["gold among them"]) == (
        "33.3",
        "1 (100.0 %)",
        "1 (100.0 %)",
    )
    assert row["rule acc (with)"] == row["rule acc (all)"] == "50.0"  # one of the two
    answer = _answer(_two_length_options(0, "C"), "<answer>C</answer>")  # the second one
    run = t1.Run("timeomni-1-7b", "ood", _fake_run(["correct"]).settings, (answer,), 0)
    row = _cells(t1.CUE_HEADERS, t1.cue_row("timeomni-1-7b", "ood", run))
    assert (row["with: picks a length option"], row["acc if it picks one"]) == (
        "1 (100.0 %)",
        "100.0",
    )


# ---------------------------------------- 6. table 3: by domain


def _in(domain: str, q: Question) -> Question:
    return q.model_copy(update={"domain": domain})


def test_domain_table(ws):
    qs = [
        _in("X", _scenario_q(0, "C", WITH)),
        _in("X", _scenario_q(1, "A", WITH)),
        _in("X", _scenario_q(2, "C", WITHOUT)),
        _in("A|B", _scenario_q(3, "B", WITHOUT)),  # a "|" must not split the cell
    ]
    outputs = ["<answer>C</answer>", "<answer>C</answer>", "", "<answer>B</answer>"]
    answers = tuple(_answer(q, o) for q, o in zip(qs, outputs, strict=True))
    run = t1.Run("timeomni-1-7b", "id", _fake_run(["correct"]).settings, answers, 0)
    items = {"id": [t1.parsed(q, "id") for q in qs], "ood": [t1.parsed(qs[0], "ood")]}
    text = t1.section_domains(items, {("timeomni-1-7b", "id"): run}, ws)
    assert text.startswith("## 3. By domain\n")
    headers = t1.domain_headers(ws.model.names)
    assert headers[:4] == ["split", "domain", "n", "with a length option"]
    assert headers[4:] == [
        "timeomni-1-7b: valid",
        "timeomni-1-7b: acc [95 % CI]",
        "timeomni-1-7b: success rate",
        "qwen2.5-7b-instruct: valid",
        "qwen2.5-7b-instruct: acc [95 % CI]",
        "qwen2.5-7b-instruct: success rate",
    ]
    rows = [
        [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        for line in text.splitlines()
        if line.startswith(("| id |", "| ood |"))
    ]
    by = {(r[0], r[1]): dict(zip(headers, r, strict=True)) for r in rows}
    assert list(by) == [
        ("id", "A\\|B"),
        ("id", "X"),
        ("id", "(all)"),
        ("ood", "X"),
        ("ood", "(all)"),
    ]
    x = by[("id", "X")]
    assert [x[h] for h in headers[2:7]] == ["3", "2 (66.7 %)", "2", "50.0 [9.5, 90.5]", "66.7"]
    ab = by[("id", "A\\|B")]
    assert [ab[h] for h in headers[2:7]] == ["1", "0 (0.0 %)", "1", "100.0 [20.7, 100.0]", "100.0"]
    total = by[("id", "(all)")]
    assert [total[h] for h in headers[2:7]] == ["4", "2 (50.0 %)", "3", "66.7 [20.8, 93.9]", "75.0"]
    assert {x[h] for h in headers[7:]} == {"–"}  # Qwen not scored yet
    assert [by[("ood", "X")][h] for h in headers[2:5]] == ["1", "1 (100.0 %)", "–"]  # TimeOmni open


def test_domain_cells_with_no_valid_answer():
    qs = [_in("X", _scenario_q(0, "C", WITH))]
    run = t1.Run("timeomni-1-7b", "id", _fake_run(["correct"]).settings, (_answer(qs[0], ""),), 0)
    assert t1.domain_cells(run, "X") == ["0", "–", "0.0"]
    assert t1.domain_cells(run, None) == ["0", "–", "0.0"]  # None: every domain
    assert t1.domain_cells(None, "X") == ["–", "–", "–"]


# ---------------------------------------- 7. table 4: prompt length


@pytest.mark.parametrize(
    ("tokens", "band"),
    [
        (1, "≤ 2,048"),
        (2048, "≤ 2,048"),
        (2049, "2,049–4,096"),
        (4096, "2,049–4,096"),
        (4097, "> 4,096"),
    ],
)
def test_prompt_band_edges(tokens, band):
    assert t1.prompt_band(tokens) == band


def test_prompt_tokens_count_the_chat_prompt():
    qs = [_scenario_q(0, "C", WITH), _scenario_q(1, "B", WITHOUT)]
    tokens = t1.prompt_tokens([t1.parsed(q, "id") for q in qs], len)  # 1 "token" per character
    assert tokens == {("id", q.question_id): len(t1.prompt_text(q)) for q in qs}


def test_prompt_tokens_keep_the_splits_apart():
    """The real files reuse every ID question id in OOD (200 of 200), with other questions."""
    short, long = _scenario_q(0, "C", WITH), _scenario_q(0, "C", WITH * 50)
    assert short.question_id == long.question_id
    tokens = t1.prompt_tokens([t1.parsed(short, "id"), t1.parsed(long, "ood")], len)
    assert tokens == {
        ("id", short.question_id): len(t1.prompt_text(short)),
        ("ood", long.question_id): len(t1.prompt_text(long)),
    }


def test_prompt_length_tables(ws):
    qs = [
        _scenario_q(0, "C", WITH),  # 1,000 tokens
        _scenario_q(1, "A", WITH),  # 3,000
        _scenario_q(2, "C", WITHOUT),  # 5,000: would not run at 4,096
        _scenario_q(3, "B", WITHOUT),  # 4,000
    ]
    tokens = dict(zip((("id", q.question_id) for q in qs), (1000, 3000, 5000, 4000), strict=True))
    tokens["ood", qs[0].question_id] = 5000  # same id as an ID question, other count
    outputs = ["<answer>C</answer>", "<answer>C</answer>", "", "<answer>B</answer>"]
    answers = tuple(_answer(q, o) for q, o in zip(qs, outputs, strict=True))
    run = t1.Run("timeomni-1-7b", "id", _fake_run(["correct"]).settings, answers, 0)
    items = {"id": [t1.parsed(q, "id") for q in qs], "ood": [t1.parsed(qs[0], "ood")]}
    ood_run = t1.Run(
        "timeomni-1-7b", "ood", run.settings, (_answer(qs[0], "<answer>C</answer>"),), 0
    )
    runs = {("timeomni-1-7b", "id"): run, ("timeomni-1-7b", "ood"): ood_run}
    text = t1.section_prompt_length(items, runs, ws, tokens)
    assert text.startswith("## 4. Prompt length\n")
    part_a, part_b = text.split("### 4b.")
    headers = t1.band_headers(ws.model.names)
    rows = [
        dict(zip(headers, [c.strip() for c in line.strip("|").split(" | ")], strict=True))
        for line in part_a.splitlines()
        if line.startswith(("| id |", "| ood |"))
    ]
    assert [(r["split"], r["prompt tokens"]) for r in rows] == [
        (s, b) for s in ("id", "ood") for b in t1.BANDS
    ]
    got = {r["prompt tokens"]: [r[h] for h in headers[2:7]] for r in rows if r["split"] == "id"}
    assert got == {
        "≤ 2,048": ["1", "1 (100.0 %)", "1", "100.0 [20.7, 100.0]", "100.0"],
        "2,049–4,096": ["2", "1 (50.0 %)", "2", "50.0 [9.5, 90.5]", "100.0"],
        "> 4,096": ["1", "0 (0.0 %)", "0", "–", "0.0"],
    }
    ood_long = next(r for r in rows if r["split"] == "ood" and r["prompt tokens"] == "> 4,096")
    assert [ood_long[h] for h in headers[2:7]] == [
        "1",
        "1 (100.0 %)",
        "1",
        "100.0 [20.7, 100.0]",
        "100.0",
    ]
    bound = [line for line in part_b.splitlines() if line.startswith(("| id |", "| ood |"))]
    assert bound == [
        "| id | 4 | 1 | 75.0 | 97.5 | 100.0 |",  # 3 of 4 could run
        "| ood | 1 | 1 | 0.0 | 98.3 | 100.0 |",
    ]


def test_prompt_length_needs_a_tokenizer(ws):
    text = t1.section_prompt_length({"id": [], "ood": []}, {}, ws, None)
    assert text.startswith("## 4. Prompt length\n") and "Skipped: no tokenizer" in text
    empty = t1.section_prompt_length({"id": [], "ood": []}, {}, ws, {})  # counted, no questions
    assert "### 4a." in empty and "| id | 0 | 0 | – | 97.5 | 100.0 |" in empty


# ---------------------------------------- 8. table 5: answer format and length

FORMAT_CASES = [
    ("<answer>B</answer>", "B", "correct"),
    ("<answer>C</answer>", "B", "incorrect"),
    ("", "B", "empty"),
    ("null", "B", "empty"),
    ("the answer is B", "B", "no answer tag"),
    ("<answer>.</answer>", "B", "tag, no letter"),
    ("<answer>Option B</answer>", "B", "incorrect"),  # valid, never right
]


@pytest.mark.parametrize(("pred_rat", "gold", "outcome"), FORMAT_CASES)
def test_outcome_names_each_kind_of_answer(pred_rat, gold, outcome):
    assert t1.outcome(_answer(_question(0, gold), pred_rat)) == outcome


def test_outcome_of_a_missing_answer():
    assert t1.outcome(t1.Answer(_question(0), None, "missing")) == "missing"


def _format_run(split: str = "id") -> t1.Run:
    """7 answers: one of each case above, plus a missing one (gold B unless stated)."""
    answers = [_answer(_question(i, g), p) for i, (p, g, _) in enumerate(FORMAT_CASES)]
    answers.append(t1.Answer(_question(7, "D"), None, "missing"))
    return t1.Run("timeomni-1-7b", split, _fake_run(["correct"]).settings, tuple(answers), 0)


def test_outcome_cells_count_every_answer_once():
    row = _cells(t1.OUTCOME_HEADERS, t1.outcome_row("timeomni-1-7b", "id", _format_run()))
    assert row == {
        "model": "timeomni-1-7b",
        "split": "id",
        "status": "scored",
        "n": "8",
        "correct": "1",
        "incorrect": "2",
        "empty": "2",
        "no answer tag": "1",
        "tag, no letter": "1",
        "missing": "1",
        "valid, not a letter A–D": "1",
    }
    total = sum(int(row[h]) for h in ("correct", "incorrect", "empty", "no answer tag"))
    assert total + int(row["tag, no letter"]) + int(row["missing"]) == int(row["n"])


def test_letter_cells_predicted_and_gold():
    row = _cells(t1.LETTER_HEADERS, t1.letter_row("timeomni-1-7b", "id", _format_run()))
    # predicted (valid only): B, C, OPTION B; gold: B × 7, D × 1
    assert [row[h] for h in t1.LETTER_HEADERS[3:]] == [
        "0 / 0",
        "1 / 7",
        "1 / 0",
        "0 / 1",
        "1",
    ]
    assert t1.LETTER_HEADERS[3:] == (
        "A pred / gold",
        "B pred / gold",
        "C pred / gold",
        "D pred / gold",
        "other pred",
    )


def test_answer_length_cells():
    run = _format_run()
    # answer tokens per question id; the missing answer has none
    lengths = {0: 10, 1: 5000, 2: 0, 3: 1, 4: 4096, 5: 30, 6: 20}
    tokens = {("timeomni-1-7b", "id", f"{i}_{t1.TASK}_test"): n for i, n in lengths.items()}
    row = _cells(t1.LENGTH_HEADERS, t1.length_row("timeomni-1-7b", "id", run, tokens))
    assert [row[h] for h in t1.LENGTH_HEADERS[3:]] == [
        "7",  # answers with text (the missing one has none)
        "1308",  # mean of 10, 5000, 0, 1, 4096, 30, 20 = 9157 / 7
        "20",
        "5000",
        "2",  # ≥ 4,096: 5000 (incorrect, valid) and 4096 (no tag)
        "1",
        "0",
    ]


def test_answer_tokens_are_keyed_by_model_split_and_id():
    run = _format_run()
    tokens = t1.answer_tokens(
        {("timeomni-1-7b", "id"): run, ("qwen2.5-7b-instruct", "id"): None}, len
    )
    assert len(tokens) == 7  # 7 answers with text, the missing one is left out
    assert tokens["timeomni-1-7b", "id", f"0_{t1.TASK}_test"] == len("<answer>B</answer>")


def test_answer_format_section(ws):
    runs = {("timeomni-1-7b", "id"): _format_run()}
    text = t1.section_answers(runs, ws, None)
    assert text.startswith("## 5. Answer format and length\n")
    assert text.index("### 5a.") < text.index("### 5b.") < text.index("### 5c.")
    assert "Skipped: no tokenizer" in text.split("### 5c.")[1]
    open_rows = [
        line for line in text.splitlines() if line.startswith("| qwen2.5-7b-instruct | ood |")
    ]
    assert len(open_rows) == 2 and all("open (not scored yet)" in r for r in open_rows)
    tokens = t1.answer_tokens(runs, len)
    with_len = t1.section_answers(runs, ws, tokens)
    assert "Skipped" not in with_len and "| timeomni-1-7b | id | scored | 7 |" in with_len
    counted_none = t1.section_answers({}, ws, {})  # a tokenizer, but no scored run yet
    assert (
        "Skipped" not in counted_none
        and "| timeomni-1-7b | id | open (not scored yet) |" in (counted_none.split("### 5c.")[1])
    )


# ---------------------------------------- 9. table 6: wrong answers to read by hand


def _code_option(i: int, gold: str) -> Question:
    """Option B runs over several lines (like the 11 real OOD questions with generator code)."""
    problem = (
        "SYNTHETIC. The input series is:[1, 2, 3, 4].\nThe input length is:4.\n\nOptions:\n"
        "A. Daily data over two years, 730 observations.\n"
        "B. Generated by:\nimport numpy as np\nx = np.random.normal(0, 1, 4)\n"
        "C. Every hour for a while.\nD. Monthly data for 10 years, 120 points.\n"
    )
    return _question(i, gold).model_copy(update={"problem": problem})


def test_multi_line_options():
    assert t1.multi_line_options(t1.parsed(_code_option(0, "B"))) == ["B"]
    assert t1.multi_line_options(t1.parsed(_scenario_q(0, "C", WITH))) == []


def _mixed_run(n: int = 40, split: str = "id") -> t1.Run:
    """n answers, gold C, option C states the length: every 4th correct, every 10th missing."""
    answers = []
    for i in range(n):
        q = _scenario_q(i, "C", WITH)
        if i % 10 == 9:
            answers.append(t1.Answer(q, None, "missing"))
        else:
            answers.append(
                _answer(
                    q,
                    "<answer>C</answer>"
                    if i % 4 == 0
                    else ["<answer>A</answer>", "", "no tag"][i % 3],
                )
            )
    return t1.Run("timeomni-1-7b", split, _fake_run(["correct"]).settings, tuple(answers), 0)


def test_wrong_sample_draws_only_wrong_answers_in_file_order():
    run = _mixed_run()
    wrong = [a for a in run.answers if a.cls not in ("correct", "missing")]
    picked = t1.wrong_sample(run, 15, seed=42)
    assert len(picked) == 15 and set(picked) <= set(wrong)
    order = [run.answers.index(a) for a in picked]
    assert order == sorted(order)  # file order, not draw order
    assert picked == t1.wrong_sample(run, 15, seed=42)  # reproducible
    assert picked != t1.wrong_sample(run, 15, seed=7)
    assert picked != t1.wrong_sample(_mixed_run(split="ood"), 15, seed=42)  # own draw per split
    assert t1.wrong_sample(run, 100, seed=42) == wrong  # fewer wrong answers than asked: all


def test_read_row_cells():
    q_code = _code_option(0, "B")
    picked_len = _answer(_scenario_q(1, "A", WITH), "<answer>C</answer>")
    row = _cells(t1.READ_HEADERS, t1.read_row("timeomni-1-7b", "ood", picked_len))
    assert row == {
        "model": "timeomni-1-7b",
        "split": "ood",
        "question id": f"1_{t1.TASK}_test",
        "domain": "synthetic",
        "gold": "A",
        "predicted": "C",
        "length options": "C",
        "picked a length option": "yes",
        "option spans several lines": "–",
    }
    no_tag = _cells(t1.READ_HEADERS, t1.read_row("timeomni-1-7b", "ood", _answer(q_code, "no tag")))
    assert (no_tag["predicted"], no_tag["picked a length option"]) == ("(no answer tag)", "–")
    assert (no_tag["length options"], no_tag["option spans several lines"]) == (
        "B",
        "B",
    )  # code: (0, 1, 4)
    other = _answer(_scenario_q(2, "C", WITH), "<answer>A</answer>")
    assert t1.read_row("timeomni-1-7b", "id", other)[7] == "no"
    plain = _answer(_scenario_q(3, "C", WITHOUT), "<answer>A</answer>")
    assert t1.read_row("timeomni-1-7b", "id", plain)[6:8] == ["none", "–"]


def test_wrong_answers_section(ws):
    run = _mixed_run()
    text = t1.section_wrong({("timeomni-1-7b", "id"): run}, ws)
    assert text.startswith("## 6. Wrong answers to read\n")
    ids = [
        line.split(" | ")[2]
        for line in text.splitlines()
        if line.startswith("| timeomni-1-7b | id |")
    ]
    assert ids == [
        a.question.question_id for a in t1.wrong_sample(run, t1.READ_PER_RUN, ws.experiment.seed)
    ]
    assert "seed 42" in text and "open (not scored yet)" in text


# ---------------------------------------- 10. the command: all six tables in one file

SECTIONS = [
    "## 1. Scores vs paper",
    "## 2. The length cue",
    "## 3. By domain",
    "## 4. Prompt length",
    "## 5. Answer format and length",
    "## 6. Wrong answers to read",
]


def test_analyse_writes_all_six_tables(ws, tmp_path):
    out = t1.analyse(ws, out=tmp_path / "tables.md", counter=len)  # 1 "token" per character
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# P2-04 · Task 1 reproduction tables (generated)\n")
    positions = [text.index(s) for s in SECTIONS]
    assert positions == sorted(positions)
    assert "Skipped" not in text
    assert "| timeomni-1-7b | ood | scored | 899 |" in text  # table 1, the synthetic runs
    assert "| qwen2.5-7b-instruct | id | open (not scored yet) |" in text
    table_2a = text.split("### 2a.")[1].split("### 2b.")[0]
    assert "| id | 200 |" in table_2a and "| ood | 899 |" in table_2a  # Task 1 only, not +3
    # counts, ids and letters only: no question text, no model output
    assert "SYNTHETIC" not in text  # question text
    cleaned = text.replace("`<answer>…</answer>`", "")  # the 5a footnote names the tag
    for output in filter(None, set(PATTERN)):  # the synthetic model outputs
        assert output not in cleaned


def test_analyse_without_a_tokenizer(ws, tmp_path):
    out = t1.analyse(ws, tokenizer_dir=tmp_path / "none", out=tmp_path / "t.md")
    text = out.read_text(encoding="utf-8")
    assert text.count("Skipped: no tokenizer") == 2  # table 4 and table 5c


def test_a_missing_tokenizers_package_means_no_tokenizer(ws, tmp_path, monkeypatch):
    def no_package(_dir):
        raise ModuleNotFoundError("No module named 'tokenizers'")

    monkeypatch.setattr(t1, "load_token_counter", no_package)
    text = t1.analyse(ws, out=tmp_path / "t.md").read_text(encoding="utf-8")
    assert text.count("Skipped: no tokenizer") == 2


def test_main_writes_the_file_and_reports_errors(ws, tmp_path, capsys):
    sets = ["--set", f"data.raw_dir={ws.data.raw_dir}", "--set", f"output.dir={ws.output.dir}"]
    out = tmp_path / "tables.md"
    args = ["--config", E0, *sets, "--out", str(out), "--tokenizer-dir", str(tmp_path / "none")]
    assert t1.main(args) == 0
    assert out.is_file() and f"wrote {out}" in capsys.readouterr().out
    items = _items("id")
    del items[5]  # one Task 1 answer missing
    _write_run(run_path(ws, "id", "timeomni-1-7b"), items, model="timeomni-1-7b", split="id")
    assert t1.main(args) == 1
    assert "pass --allow-missing" in capsys.readouterr().err
    assert t1.main([*args, "--allow-missing"]) == 0
    assert "| timeomni-1-7b | id | scored | 200 | 199 |" in out.read_text(encoding="utf-8")
