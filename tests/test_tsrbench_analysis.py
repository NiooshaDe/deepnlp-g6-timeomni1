"""P2-08 TSRBench analysis, on synthetic data (no TSRBench text, no real model output)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import condition_question_path, run_path
from timeomni_t3.common.records import file_sha256, write_questions
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem
from timeomni_t3.parsa import tsrbench_analysis as ta
from timeomni_t3.parsa import tsrbench_figure as tf
from timeomni_t3.parsa.tsrbench import NO_FEW_SHOT

CONFIG = "configs/e6_tsrbench.yaml"
T, Q = ta.MODELS
TASKS = sorted([*ta.PUBLISHED, ta.CAUSAL, "time_series_forecasting"])
GOLD = "ABBC"  # gold letters of the four questions of every task: B is the most common one

# Three rivers with means 1.5 < 3.5 < 5.5. Columns = cause, rows = effect.
SMALL_TO_BIG = "[[0, 0, 0], [1, 0, 0], [0, 1, 0]]"  # river 1 -> 2 -> 3
TRANSPOSED = "[[0, 1, 0], [0, 0, 1], [0, 0, 0]]"  # river 3 -> 2 -> 1
OTHER = "[[0, 0, 0], [0, 0, 0], [1, 0, 0]]"  # river 1 -> 3 only


def _question(task: str, i: int, numbers: str = "[1, 2]") -> Question:
    options = "A. up\nB. down\nC. flat\nD. noise"
    if task == ta.EVENT:
        options = "A. Rain\nB. No Rain\nC. Snow"
    problem = f"SYNTHETIC {task} {i}. 'S': {numbers}\nOptions:\n{options}"
    if task == ta.CAUSAL:
        order = {"A": [SMALL_TO_BIG, TRANSPOSED, OTHER], "B": [TRANSPOSED, SMALL_TO_BIG, OTHER]}
        texts = order.get(GOLD[i], [OTHER, TRANSPOSED, SMALL_TO_BIG])
        options = "\n".join(f"{x}. {t}" for x, t in zip("ABC", texts, strict=True))
        series = "'R1': [1, 2]\n'R2': [3, 4]\n'R3': [5, 6]"
        problem = f"SYNTHETIC {task} {i}.\n{series}\nOptions:\n{options}"
    return Question(
        question_id=f"tsrbench_{task}_{i:04d}",
        problem=problem,
        response=GOLD[i],
        task_type="scenario_understanding",
        domain="synthetic",
        system="SYSTEM",
        source_category=task,
    )


def _questions(condition: str) -> list[Question]:
    qs = [_question(t, i) for t in TASKS for i in range(4)]
    if condition == "few_shot":
        qs = [q for q in qs if q.source_category not in NO_FEW_SHOT]
    if condition != "zero_shot":
        qs = [q.model_copy(update={"problem": f"{condition}: {q.problem}"}) for q in qs]
    return qs


def _scored(q: Question, output: str) -> ScoredItem:
    letter = ta.extract_letter(output)
    return ScoredItem(
        **q.model_dump(exclude={"source_category"}),
        pred_rat=output,
        reward=1.0 if letter == q.response else 0.0,
        is_valid=letter is not None,
    )


Output = Callable[[str, str, Question], str]


def _gold(model: str, condition: str, q: Question) -> str:
    return f"<think>x</think><answer>{q.response}</answer>"


def _write_run(cfg, model: str, output: Output, label: dict | None = None) -> None:
    """One scored run folder for ``cfg``'s condition; ``label`` overrides run.json fields."""
    condition = cfg.condition.name
    file = condition_question_path(cfg, "test")
    items = [_scored(q, output(model, condition, q)) for q in _questions(condition)]
    fields: dict[str, object] = {
        "experiment": "E6_tsrbench",
        "person": "parsa",
        "extension": "B",
        "condition": condition,
        "level": cfg.condition.level,
        "seed": 42,
        "benchmark": "tsrbench",
        "split": "test",
        "model": model,
        "model_id": "synthetic",
        "question_file": str(file),
        "question_sha256": file_sha256(file),
        "n_questions": len(items),
        "upstream_commit": "abc",
        "inference": {"max_model_len": 16384, "batch_size": 32},
        "decoding": {"temperature": 0.1},
        "runtime_min": 2.5,
    }
    run = RunSettings.model_validate(fields | (label or {}))
    folder = run_path(cfg, "test", model)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(run.model_dump_json(), encoding="utf-8")
    valid = [x for x in items if x.is_valid]
    line = {
        "overall_score": sum(x.reward for x in items) / len(items),
        "success_rate": len(valid) / len(items),
        "valid_score": sum(x.reward for x in valid) / len(valid) if valid else 0.0,
        "total_samples": len(items),
        "valid_samples": len(valid),
    }
    rows = [{"scenario_understanding": line}, *(x.model_dump(mode="json") for x in items)]
    (folder / "scores.json").write_text(json.dumps(rows), encoding="utf-8")


@pytest.fixture
def cfg(tmp_path):
    base = load_config(
        CONFIG,
        [
            f"data.question_dir={tmp_path / 'questions'}",
            f"output.dir={tmp_path / 'outputs'}",
            "stats.bootstrap_samples=200",
        ],
    )
    for condition in ta.CONDITIONS:
        c = ta.with_condition(base, condition)
        write_questions(condition_question_path(c, "test"), _questions(condition))
    return base


def _write_all(cfg, output: Output = _gold) -> None:
    for condition in ta.CONDITIONS:
        for model in ta.MODELS:
            _write_run(ta.with_condition(cfg, condition), model, output)


def _edit(path: Path, change: Callable[[list], None]) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    change(rows)
    path.write_text(json.dumps(rows), encoding="utf-8")


# ---------------------------------------------------------------- reading an answer


@pytest.mark.parametrize(
    ("output", "letter"),
    [
        ("<answer>B</answer>", "B"),
        ("<answer> (b). </answer>", "B"),
        ("<answer>A</answer> <answer>C</answer>", "A"),
        ("<answer>N/A</answer>", "NA"),
        ("<answer>.</answer>", None),
        ("no tag, B", None),
    ],
)
def test_letter_is_read_like_upstream(output, letter):
    assert ta.extract_letter(output) == letter


# ---------------------------------------------------------------- loading and checking runs


def test_loads_six_checked_runs(cfg):
    _write_all(cfg)
    data = ta.load(cfg)
    assert set(data.runs) == {(m, c) for m in ta.MODELS for c in ta.CONDITIONS}
    assert len(data.questions) == 36
    assert len(data.runs[T, "few_shot"].items) == 28  # no deductive, no forecasting


def test_missing_run_is_named(cfg):
    _write_all(cfg)
    (run_path(ta.with_condition(cfg, "few_shot"), "test", Q) / "scores.json").unlink()
    with pytest.raises(ta.AnalysisError, match=r"qwen.*few_shot.*not scored"):
        ta.load(cfg)


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ({"model": Q}, "model"),
        ({"condition": "few_shot"}, "condition"),
        ({"level": "half"}, "level"),
        ({"split": "id"}, "split"),
        ({"benchmark": "tsaqa"}, "benchmark"),
        ({"question_sha256": "0" * 64}, "question file"),
        ({"n_questions": 5}, "n_questions"),
    ],
)
def test_mislabelled_run_is_refused(cfg, label, message):
    _write_all(cfg)
    _write_run(cfg, T, _gold, label)
    with pytest.raises(ta.AnalysisError, match=message):
        ta.load(cfg)


@pytest.mark.parametrize(
    "label",
    [
        {"inference": {"max_model_len": 16384, "batch_size": 8}},
        {"decoding": {"temperature": 0.7}},
        {"upstream_commit": "other"},
    ],
)
def test_runs_with_different_settings_are_not_compared(cfg, label):
    _write_all(cfg)
    _write_run(cfg, Q, _gold, label)
    with pytest.raises(ta.AnalysisError, match="different settings"):
        ta.load(cfg)


@pytest.mark.parametrize("condition", list(ta.CONDITIONS))
def test_answers_must_match_the_question_file(cfg, condition):
    _write_all(cfg)
    scores = run_path(ta.with_condition(cfg, condition), "test", T) / "scores.json"
    original = scores.read_text(encoding="utf-8")
    _edit(scores, lambda rows: rows[1].update(problem="another question"))
    with pytest.raises(ta.AnalysisError, match="problem differs"):
        ta.load(cfg)
    scores.write_text(original, encoding="utf-8")
    _edit(scores, lambda rows: rows.pop())
    with pytest.raises(ta.AnalysisError, match=r"1 question.* no answer"):
        ta.load(cfg)


def test_reward_that_disagrees_with_the_letter_is_refused(cfg):
    _write_all(cfg)
    scores = run_path(cfg, "test", T) / "scores.json"
    _edit(scores, lambda rows: rows[1].update(reward=0.0))
    with pytest.raises(ta.AnalysisError, match="reward"):
        ta.load(cfg)


# ---------------------------------------------------------------- groups and baselines


def test_groups_keep_causal_apart(cfg):
    _write_all(cfg)
    data = ta.load(cfg)
    size = {name: len(ta.group_ids(data, name)) for name in ta.GROUPS}
    assert size == {
        ta.MAIN: 32,  # 8 tasks
        ta.SHARED: 24,  # 6 tasks
        ta.NO_EVENT: 28,
        ta.NO_WEBSTER: 32,
        ta.CAUSAL_LINE: 4,
    }
    causal = set(ta.group_ids(data, ta.CAUSAL_LINE))
    assert all(ta.CAUSAL in i for i in causal)
    for name in (ta.MAIN, ta.SHARED, ta.NO_EVENT, ta.NO_WEBSTER):
        assert not causal & set(ta.group_ids(data, name))


def test_webster_questions_are_found_by_their_text(cfg):
    _write_all(cfg)
    data = ta.load(cfg)
    i = "tsrbench_numerical_reasoning_0000"
    q = data.questions[i]
    data.questions[i] = q.model_copy(update={"problem": "Using Webster's formula. " + q.problem})
    assert i in ta.group_ids(data, ta.MAIN)
    assert i not in ta.group_ids(data, ta.NO_WEBSTER)


def test_baselines(cfg):
    qs = [_question("numerical_reasoning", i) for i in range(4)]
    assert ta.chance(qs) == pytest.approx(25.0)
    assert ta.top_letter(qs) == pytest.approx(50.0)  # B in 2 of 4
    event = [_question(ta.EVENT, i) for i in range(4)]
    assert ta.chance(event) == pytest.approx(100 / 3)
    other = [q.model_copy(update={"response": "A"}) for q in event]
    # per task: 2 of 4 and 4 of 4, not "the most common letter over all questions"
    assert ta.top_letter(qs + other) == pytest.approx(75.0)


# ---------------------------------------------------------------- the tables


def _mixed(model: str, condition: str, q: Question) -> str:
    """TimeOmni: right, except no answer for question 0 at none. Qwen: always B."""
    if model == Q:
        return "<answer>B</answer>"
    if condition == "no_numbers" and q.question_id.endswith("0000"):
        return "endless"
    return f"<answer>{q.response}</answer>"


def test_score_rows(cfg):
    _write_all(cfg, _mixed)
    rows = ta.score_rows(ta.load(cfg))
    by = {(r[0], r[1], r[2]): r for r in rows}
    t = by[ta.MAIN, ta.LABEL[T], ta.CONDITION_LABEL["no_numbers"]]
    # 32 questions, 8 without an answer: they count as wrong, but not in "valid only"
    assert t[3] == "32" and t[4].startswith("75.0 [") and t[5] == "75.0" and t[6] == "100.0"
    q = by[ta.MAIN, ta.LABEL[Q], ta.CONDITION_LABEL["zero_shot"]]
    assert q[4].startswith("50.0 [") and q[5] == "100.0"
    assert (ta.MAIN, ta.LABEL[T], ta.CONDITION_LABEL["few_shot"]) not in by  # 2 tasks missing
    everything = by[ta.ALL, ta.LABEL[T], ta.CONDITION_LABEL["few_shot"]]
    assert everything[3] == "28"  # causal included, as in results.csv


def test_condition_rows_are_condition_minus_zero_shot(cfg):
    _write_all(cfg, _mixed)
    rows = ta.condition_rows(ta.load(cfg))
    r = next(r for r in rows if r[0] == ta.MAIN and r[1] == ta.LABEL[T])
    assert r[2] == "zero-shot → no numbers" and r[3] == "32"
    assert r[4] == "100.0 → 75.0"
    assert r[5].startswith("-25.0 [")
    assert r[6:8] == ["8", "0"] and r[8] == "0.00781"  # 2 / 2**8
    qwen = next(r for r in rows if r[0] == ta.MAIN and r[1] == ta.LABEL[Q])
    assert qwen[5] == "+0.0 [+0.0, +0.0]" and qwen[8] == "1"


def test_model_rows_are_timeomni_minus_qwen(cfg):
    _write_all(cfg, _mixed)
    data = ta.load(cfg)
    r = next(r for r in ta.model_rows(data) if r[0] == ta.MAIN and r[1] == "zero-shot")
    assert r[3:5] == ["100.0", "50.0"]
    assert r[5].startswith("+50.0 [") and r[6:8] == ["16", "0"]
    g = next(r for r in ta.interaction_rows(data) if r[0] == ta.MAIN)
    # TimeOmni changes by -25, Qwen by 0
    assert g[1] == "zero-shot → no numbers" and g[3:5] == ["-25.0", "+0.0"]
    assert g[5].startswith("-25.0 [")


def test_task_rows_and_published_numbers(cfg):
    _write_all(cfg, _mixed)
    data = ta.load(cfg)
    rows = {r[0]: r for r in ta.task_rows(data)}
    assert list(rows) == TASKS
    r = rows["numerical_reasoning"]
    assert r == [
        "numerical_reasoning", "4", "25.0", "50.0",
        "100.0", "75.0", "100.0", "50.0", "50.0", "50.0",
    ]  # fmt: skip
    assert rows["deductive_reasoning"][6] == ta.NONE  # no few-shot for this task
    pub = {r[0]: r for r in ta.published_rows(data)}
    assert set(pub) == {*ta.PUBLISHED, "mean of the 7 tasks"}
    assert pub["numerical_reasoning"][1:] == ["100.0", "31.5", "50.0", "33.2"]
    assert pub["mean of the 7 tasks"][1:] == ["100.0", "31.5", "50.0", "27.4"]


def test_letter_rows_show_a_default_answer(cfg):
    _write_all(cfg, _mixed)
    rows = {r[0]: r for r in ta.letter_rows(ta.load(cfg))}
    r = rows[ta.EVENT]
    assert r[1] == "A 1, B 2, C 1"
    assert r[2:4] == ["A 1, B 2, C 1", "B 2, C 1, none 1"]
    assert r[4:6] == ["B 4", "B 4"]


# ---------------------------------------------------------------- causal graphs


def test_causal_choice_and_mean_rule():
    q = _question(ta.CAUSAL, 0)
    g = ta.causal_graph(q)
    assert g.means == (1.5, 3.5, 5.5)
    assert [g.kind(x) for x in ("A", "B", "C", None, "NA")] == [
        "gold", "arrows turned around", "other", "no option chosen", "no option chosen",
    ]  # fmt: skip
    assert g.small_to_big("A") == 1.0 and g.small_to_big("B") == 0.0
    # A and C fit the rule equally well: a guess between them is right half of the time
    assert g.rule_choice() == ("A", "C")


def test_causal_rows(cfg):
    def turned(model: str, condition: str, q: Question) -> str:
        if model == T and q.source_category == ta.CAUSAL:
            other = {"A": "B", "B": "A", "C": "B"}[q.response]
            return f"<answer>{other}</answer>"
        return _gold(model, condition, q)

    _write_all(cfg, turned)
    data = ta.load(cfg)
    rows = {(r[0], r[1]): r for r in ta.causal_rows(data)}
    assert rows[ta.LABEL[T], "zero-shot"][2:] == ["0", "4", "0", "0", "0.0", "0"]
    assert rows[ta.LABEL[Q], "zero-shot"][2:] == ["4", "0", "0", "0", "100.0", "4"]
    text = ta.section_causal(data)
    assert "4 of 4" in text  # the turned-around graph is always an option
    assert "50.0 %" in text  # the rule alone, with ties


def test_graph_without_arrows_never_fits_the_rule_best():
    q = _question(ta.CAUSAL, 0)
    empty = "[[0, 0, 0], [0, 0, 0], [0, 0, 0]]"
    g = ta.causal_graph(q.model_copy(update={"problem": q.problem.replace(OTHER, empty)}))
    assert g.small_to_big("C") == 0.0
    assert g.rule_choice() == ("A",)


def test_causal_question_with_a_bad_matrix_is_an_error():
    q = _question(ta.CAUSAL, 0)
    bad = q.model_copy(update={"problem": q.problem.replace("'R3': [5, 6]\n", "")})
    with pytest.raises(ta.AnalysisError, match="2 series"):
        ta.causal_graph(bad)


# ---------------------------------------------------------------- output style


def test_style_rows_count_checklist_and_endless_answers(cfg):
    def styled(model: str, condition: str, q: Question) -> str:
        if model == Q:
            return _gold(model, condition, q)
        if q.question_id.endswith("0000"):
            return "x" * 10_001
        return "Step 1: Trend Consistency\nStep 2: PEAK SYNCHRONY" + _gold(model, condition, q)

    _write_all(cfg, styled)
    rows = {(r[0], r[1]): r for r in ta.style_rows(ta.load(cfg))}
    assert rows[ta.LABEL[T], "zero-shot"][2:] == ["36", "27", "27", "9", "9"]
    assert rows[ta.LABEL[Q], "zero-shot"][2:] == ["36", "0", "0", "0", "0"]


# ---------------------------------------------------------------- the file


def test_file_has_every_table_and_no_question_or_model_text(cfg, tmp_path, capsys):
    _write_all(cfg, lambda m, c, q: "MODEL OUTPUT" + _gold(m, c, q))
    out = tmp_path / "tables.md"
    args = ["--config", CONFIG, "--out", str(out)]
    for key in ("data.question_dir=questions", "output.dir=outputs"):
        name, folder = key.split("=")
        args += ["--set", f"{name}={tmp_path / folder}"]
    args += ["--set", "stats.bootstrap_samples=200"]
    assert ta.main(args) == 0
    text = out.read_text(encoding="utf-8")
    assert [x for x in text.splitlines() if x.startswith("## ")] == [
        f"## {i}. {t}" for i, t in enumerate(ta.SECTION_TITLES, start=1)
    ]
    assert "SYNTHETIC" not in text and "MODEL OUTPUT" not in text and "SYSTEM" not in text
    assert ta.main(args) == 0
    assert out.read_text(encoding="utf-8") == text  # same seed, same file
    (run_path(cfg, "test", T) / "scores.json").unlink()
    assert ta.main(args) == 1
    assert "not scored" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == text  # a failed run never changes the tables


# ---------------------------------------------------------------- the figure


def test_figure_shows_the_numbers_of_the_tables(cfg):
    pytest.importorskip("matplotlib")
    _write_all(cfg, _mixed)
    data = ta.load(cfg)
    table = {(r[1], r[2]): r[4] for r in ta.score_rows(data) if r[0] == ta.SHARED}
    points = tf.points(data)
    shown = {
        (ta.LABEL[p.model], ta.CONDITION_LABEL[p.condition]): (
            f"{p.accuracy:.1f} [{p.low:.1f}, {p.high:.1f}]"
        )
        for p in points
    }
    assert len(points) == 6 and shown == table
    ax = tf.draw(data).axes[0]
    drawn = {c.get_label(): list(c.lines[0].get_ydata()) for c in ax.containers}
    assert drawn == {
        ta.LABEL[m]: pytest.approx([p.accuracy for p in points if p.model == m]) for m in ta.MODELS
    }
    assert [t.get_text() for t in ax.get_xticklabels()] == list(ta.CONDITION_LABEL.values())
    questions = [data.questions[i] for i in ta.group_ids(data, ta.SHARED)]
    text = " ".join(t.get_text() for t in ax.texts).replace("\n", " ")
    assert f"chance {ta.chance(questions):.1f}" in text
    assert f"most common letter {ta.top_letter(questions):.1f}" in text
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["TimeOmni", "Qwen"]
    assert ax.get_ylim()[0] == 0  # the axis starts at zero


def test_figure_file_is_repeatable_and_clean(cfg, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    _write_all(cfg, _mixed)
    out = tmp_path / "figure.svg"
    args = ["--out", str(out), "--set", f"data.question_dir={tmp_path / 'questions'}"]
    args += ["--set", f"output.dir={tmp_path / 'outputs'}", "--set", "stats.bootstrap_samples=200"]
    assert tf.main(args) == 0
    first = out.read_text(encoding="utf-8")
    assert first.lstrip().startswith("<?xml") and first.endswith("</svg>\n")
    assert all(line == line.rstrip() for line in first.split("\n"))  # the pre-commit hook
    assert "SYNTHETIC" not in first
    assert tf.main(args) == 0 and out.read_text(encoding="utf-8") == first
    (run_path(cfg, "test", T) / "scores.json").unlink()
    assert tf.main(args) == 1 and "not scored" in capsys.readouterr().err
