"""P2-05 remove-the-numbers analysis, on synthetic data (no test-set text, no model output).

The small world: Tasks 1, 2 and 4, two splits, 4 questions per task and split. The question ids
are the same in ID and OOD but the questions differ, as in the official files.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import condition_question_path, official_question_path, run_path
from timeomni_t3.common.records import file_sha256, write_questions
from timeomni_t3.common.schema import FORECAST_TASK, Question, RunSettings, ScoredItem
from timeomni_t3.parsa import no_numbers_analysis as na
from timeomni_t3.parsa import no_numbers_figure as nf
from timeomni_t3.shared import stats
from timeomni_t3.shared.remove_numbers import transform

CONFIG = "configs/e2_no_numbers.yaml"
T, Q = na.MODELS
T1, T2, T4 = na.TASKS
GOLD = {"id": "ABBC", "ood": "CCCA"}  # most common letter: B in 2 of 4, C in 3 of 4
BATCH = {"id": 8, "ood": 32}  # as in the real runs


def _question(split: str, task: str, i: int) -> Question:
    options = "A. up\nB. down\nC. none" + ("" if task == T2 else "\nD. both")
    text = f"SYNTHETIC {split} {task} {i}. The series is: [1, 2, 3, 4]."
    return Question(
        question_id=f"{i}_{task}_test",
        problem=f"{text}\n\nOptions:\n{options}\n",
        response=GOLD[split][i],
        task_type=task,
        domain="First" if i == 0 else "Rest",
        system="SYSTEM",
    )


def _sample(split: str) -> list[Question]:
    return [_question(split, t, i) for t in na.TASKS for i in range(4)]


def _official(split: str) -> list[Question]:
    """The sample, one question outside the sample, and one forecasting question."""
    extra = _question(split, T1, 0).model_copy(update={"question_id": f"99_{T1}_test"})
    forecast = Question(
        question_id=f"1_{FORECAST_TASK}_test",
        problem=f"SYNTHETIC {split} forecast [1, 2]",
        response="[3, 4]",
        task_type=FORECAST_TASK,
        domain="First",
        system="SYSTEM",
    )
    return [*_sample(split), extra, forecast]


def _questions(cfg, split: str, level: str) -> list[Question]:
    if level == "original":
        return _official(split)
    return transform(_sample(split), level=level, seed=42, cfg=cfg)[0]


Output = Callable[[str, str, Question], str | None]
"""(split, level, question) → answer letter; None: no answer tag."""


def _gold(split: str, level: str, q: Question) -> str | None:
    return q.response


def _mixed(split: str, level: str, q: Question) -> str | None:
    """Original: all right. Half: the first OOD question is wrong. None: Task 1 all right,
    Task 2 always B, Task 4 right in ID and without an answer in OOD."""
    if level == "half" and split == "ood" and q.question_id.startswith("0_"):
        return "A"
    if level == "none" and q.task_type == T2:
        return "B"
    if level == "none" and q.task_type == T4 and split == "ood":
        return None
    return q.response


def _scored(q: Question, letter: str | None) -> ScoredItem:
    return ScoredItem(
        **q.model_dump(exclude={"source_category"}),
        pred_rat="MODEL OUTPUT" + (f"<answer>{letter}</answer>" if letter else ""),
        reward=float(letter == q.response),
        is_valid=letter is not None,
    )


def _write_run(
    cfg, model: str, split: str, level: str, output: Output, label: dict | None = None
) -> None:
    """One scored run folder; ``label`` overrides ``run.json`` fields."""
    c = na.level_config(cfg, level)
    original = level == "original"
    file = official_question_path(c, split) if original else condition_question_path(c, split)
    items = [_scored(q, output(split, level, q)) for q in _questions(cfg, split, level)]
    fields: dict[str, object] = {
        "experiment": "E0_reproduction" if original else "E2_no_numbers",
        "person": "nioosha" if original else "parsa",
        "extension": "reproduction" if original else "A",
        "condition": "original" if original else "no_numbers",
        "level": "na" if original else level,
        "seed": 42,
        "benchmark": "timeomni",
        "split": split,
        "model": model,
        "model_id": "synthetic",
        "question_file": str(file),
        "question_sha256": file_sha256(file),
        "n_questions": len(items),
        "upstream_commit": "abc",
        "inference": {"max_model_len": 16384, "batch_size": BATCH[split]},
        "decoding": {"temperature": 0.1},
        "runtime_min": 2.5,
    }
    run = RunSettings.model_validate(fields | (label or {}))
    folder = run_path(c, split, model)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(run.model_dump_json(), encoding="utf-8")
    line = {
        "overall_score": 0.0,
        "success_rate": 1.0,
        "valid_score": 0.0,
        "total_samples": len(items),
        "valid_samples": len(items),
    }
    rows = [{T1: line}, *(x.model_dump(mode="json") for x in items)]
    (folder / "scores.json").write_text(json.dumps(rows), encoding="utf-8")


def _write_model(cfg, model: str, output: Output = _gold) -> None:
    for split in na.SPLITS:
        for level in na.LEVELS:
            _write_run(cfg, model, split, level, output)


def _scores(cfg, split: str, level: str) -> Path:
    return run_path(na.level_config(cfg, level), split, T) / "scores.json"


def _edit(path: Path, change: Callable[[list], object]) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    change(rows)
    path.write_text(json.dumps(rows), encoding="utf-8")


def _sets(tmp_path: Path) -> list[str]:
    return [
        f"data.raw_dir={tmp_path / 'raw'}",
        f"data.question_dir={tmp_path / 'questions'}",
        f"output.dir={tmp_path / 'outputs'}",
        "stats.bootstrap_samples=200",
    ]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    base = load_config(CONFIG, _sets(tmp_path))
    for split in na.SPLITS:
        official = official_question_path(base, split)
        write_questions(official, _official(split))
        monkeypatch.setitem(stats.OFFICIAL_SHA256, split, file_sha256(official))
        for level in ("half", "none"):
            path = condition_question_path(na.level_config(base, level), split)
            write_questions(path, _questions(base, split, level))
    return base


def _rows(rows: list[list[str]], *start: str) -> list[list[str]]:
    """The rows that begin with ``start``, without these cells."""
    return [r[len(start) :] for r in rows if r[: len(start)] == list(start)]


# ---------------------------------------------------------------- loading and checks


def test_names_are_fixed():
    assert na.LEVELS == ("original", "half", "none")
    assert na.SPLITS == ("id", "ood")
    assert list(na.TASKS.values()) == ["Task 1", "Task 2", "Task 4"]


def test_loads_only_the_sample_and_keeps_the_splits_apart(cfg):
    _write_model(cfg, T)
    data = na.load(cfg, allow_missing=True)
    assert data.models == (T,)
    for split in na.SPLITS:
        # no forecasting question and nothing outside the sample, though E0 has both
        assert list(data.questions[split]) == [q.question_id for q in _sample(split)]
        for level in na.LEVELS:
            items = data.runs[T, split, level]
            assert items.keys() == data.questions[split].keys()
            assert all(x.response == data.questions[split][i].response for i, x in items.items())
    same_id = f"0_{T1}_test"
    assert data.questions["id"][same_id].response != data.questions["ood"][same_id].response


def test_missing_model_is_an_error_unless_allowed(cfg):
    _write_model(cfg, T)
    with pytest.raises(na.AnalysisError, match=rf"{Q}.*not scored"):
        na.load(cfg)
    assert na.load(cfg, allow_missing=True).models == (T,)
    _write_model(cfg, Q)
    assert na.load(cfg).models == (T, Q)


@pytest.mark.parametrize(
    ("output", "letter"),
    [
        ("<answer> (b). </answer>", "B"),
        ("<answer>A</answer> <answer>C</answer>", "A"),
        ("<answer>A, B</answer>", "A B"),
        ("<answer>.</answer>", None),
        ("no tag, B", None),
    ],
)
def test_letter_is_read_like_upstream(output, letter):
    assert na.extract_letter(output) == letter


def test_no_model_at_all_is_an_error(cfg):
    with pytest.raises(na.AnalysisError, match="no model"):
        na.load(cfg, allow_missing=True)


def test_a_half_finished_model_is_always_an_error(cfg):
    _write_model(cfg, T)
    _scores(cfg, "ood", "none").unlink()
    with pytest.raises(na.AnalysisError, match=r"ood.*none.*not scored"):
        na.load(cfg, allow_missing=True)


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ({"model": Q}, "model"),
        ({"split": "id"}, "split"),
        ({"level": "half"}, "level"),
        ({"condition": "no_context"}, "condition"),
        ({"benchmark": "tsaqa"}, "benchmark"),
        ({"n_questions": 5}, "n_questions"),
        ({"question_sha256": "0" * 64}, "question file"),
    ],
)
def test_mislabelled_run_is_refused(cfg, label, message):
    _write_model(cfg, T)
    _write_run(cfg, T, "ood", "none", _gold, label)
    with pytest.raises(na.AnalysisError, match=message):
        na.load(cfg, allow_missing=True)


@pytest.mark.parametrize(
    "label",
    [
        {"inference": {"max_model_len": 16384, "batch_size": 8}},
        {"decoding": {"temperature": 0.7}},
        {"upstream_commit": "def"},
    ],
)
def test_levels_of_one_split_need_the_same_settings(cfg, label):
    _write_model(cfg, T)  # batch size 8 in ID and 32 in OOD is fine: never compared
    na.load(cfg, allow_missing=True)
    _write_run(cfg, T, "ood", "none", _gold, label)
    with pytest.raises(na.AnalysisError, match="different settings"):
        na.load(cfg, allow_missing=True)


def _write_qwen(cfg, change: dict | None = None) -> None:
    """All Qwen runs with batch size 32 in both splits, as planned for the real runs."""
    settings = {"inference": {"max_model_len": 16384, "batch_size": 32}} | (change or {})
    for split in na.SPLITS:
        for level in na.LEVELS:
            _write_run(cfg, Q, split, level, _gold, settings)


def test_models_may_use_another_batch_size(cfg):
    _write_model(cfg, T)
    _write_qwen(cfg)
    text = na.render(na.load(cfg))
    assert "batch size TimeOmni 8 (ID), 32 (OOD); Qwen 32 (ID), 32 (OOD)" in text


@pytest.mark.parametrize(
    "change",
    [
        {"inference": {"max_model_len": 4096, "batch_size": 32}},
        {"decoding": {"temperature": 0.7}},
        {"upstream_commit": "def"},
    ],
)
def test_models_need_the_same_other_settings(cfg, change):
    _write_model(cfg, T)
    _write_qwen(cfg, change)
    with pytest.raises(na.AnalysisError, match="models used different settings"):
        na.load(cfg)


def test_levels_of_the_second_model_need_the_same_batch_size(cfg):
    _write_model(cfg, T)
    _write_qwen(cfg)
    _write_run(cfg, Q, "id", "none", _gold)  # batch size 8, like TimeOmni
    with pytest.raises(na.AnalysisError, match=f"{Q} / id: the levels used different settings"):
        na.load(cfg)


def test_question_file_must_be_the_transform_of_the_official_questions(cfg):
    path = condition_question_path(na.level_config(cfg, "none"), "id")
    write_questions(path, _questions(cfg, "id", "half"))  # the numbers are still there
    _write_model(cfg, T)
    with pytest.raises(na.AnalysisError, match="t3-transform"):
        na.load(cfg, allow_missing=True)


def test_both_levels_must_have_the_same_questions(cfg):
    path = condition_question_path(na.level_config(cfg, "none"), "id")
    write_questions(path, _questions(cfg, "id", "none")[1:])
    _write_model(cfg, T)
    with pytest.raises(na.AnalysisError, match="same questions"):
        na.load(cfg, allow_missing=True)


def test_official_file_must_be_the_pinned_revision(cfg, monkeypatch):
    _write_model(cfg, T)
    monkeypatch.setitem(stats.OFFICIAL_SHA256, "id", "0" * 64)
    with pytest.raises(na.AnalysisError, match="SHA-256"):
        na.load(cfg, allow_missing=True)


@pytest.mark.parametrize("level", ["original", "none"])
def test_changed_missing_or_misgraded_answers_are_refused(cfg, level):
    _write_model(cfg, T)
    scores = _scores(cfg, "id", level)
    good = scores.read_text(encoding="utf-8")
    for change, message in (
        (lambda rows: rows[1].update(problem="other"), "problem differs"),
        (lambda rows: rows.pop(1), "1 question.* no answer"),
        (lambda rows: rows[1].update(reward=0.0), "reward"),
    ):
        scores.write_text(good, encoding="utf-8")
        _edit(scores, change)
        with pytest.raises(na.AnalysisError, match=message):
            na.load(cfg, allow_missing=True)


# ---------------------------------------------------------------- numbers checked by hand


@pytest.fixture
def data(cfg):
    _write_model(cfg, T, _mixed)
    return na.load(cfg, allow_missing=True)


@pytest.mark.parametrize(
    ("k", "n", "p", "expected"),
    [(0, 2, 0.5, 0.5), (1, 2, 0.5, 1.0), (4, 4, 0.25, 1 / 256), (0, 4, 0.25, 0.578125)],
)
def test_exact_binomial_p(k, n, p, expected):
    assert na.binomial_p(k, n, p) == pytest.approx(expected)


def test_score_rows(data):
    """[task, split, model, level, n, accuracy with interval, success rate, chance, top letter]"""
    rows = na.score_rows(data)
    assert len(rows) == 3 * 3 * 3  # tasks × (ID, OOD, both) × levels
    perfect = "100.0 [100.0, 100.0]"
    assert _rows(rows, "Task 1", "ID", "TimeOmni", "none") == [
        ["4", perfect, "100.0", "25.0", "50.0"]
    ]
    # an answer without a letter is wrong and lowers the success rate
    assert _rows(rows, "Task 4", "OOD", "TimeOmni", "none") == [
        ["4", "0.0 [0.0, 0.0]", "0.0", "25.0", "75.0"]
    ]
    # Task 2 has 3 options; the most common letter is taken per split: (2 + 3) / 8
    (n, accuracy, success, chance, top) = _rows(rows, "Task 2", "both", "TimeOmni", "none")[0]
    assert (n, accuracy.split()[0], success, chance, top) == ("8", "25.0", "100.0", "33.3", "62.5")


def test_change_rows_are_level_minus_original(data):
    """[task, split, model, change, n, accuracy, difference, right→wrong, wrong→right, p]"""
    rows = na.change_rows(data)
    assert len(rows) == 3 * 3 * 2
    row = _rows(rows, "Task 2", "both", "TimeOmni", "original → none")[0]
    assert row[:2] == ["8", "100.0 → 25.0"]
    assert row[2].startswith("-75.0 [-")
    assert row[3:] == ["6", "0", "0.0312"]  # 2 / 2^6
    row = _rows(rows, "Task 2", "OOD", "TimeOmni", "original → half")[0]
    assert row[1] == "100.0 → 75.0" and row[3:] == ["1", "0", "1"]
    row = _rows(rows, "Task 1", "both", "TimeOmni", "original → none")[0]
    assert row[2:] == ["+0.0 [+0.0, +0.0]", "0", "0", "1"]


def test_chance_rows_compare_no_numbers_with_guessing(data):
    """[task, split, model, n, accuracy without numbers, chance, exact p, most common letter]"""
    rows = na.chance_rows(data)
    assert len(rows) == 3 * 3
    assert _rows(rows, "Task 1", "ID", "TimeOmni") == [["4", "100.0", "25.0", "0.00391", "50.0"]]
    assert _rows(rows, "Task 4", "OOD", "TimeOmni") == [["4", "0.0", "25.0", "0.578", "75.0"]]


def test_domain_rows(data):
    """[task, split, domain, n, model, original, half, none]"""
    rows = na.domain_rows(data)
    assert len(rows) == 3 * 2 * 2
    assert _rows(rows, "Task 1", "OOD", "First") == [["1", "TimeOmni", "100.0", "0.0", "100.0"]]
    assert _rows(rows, "Task 1", "OOD", "Rest") == [["3", "TimeOmni", "100.0", "100.0", "100.0"]]
    assert _rows(rows, "Task 2", "ID", "Rest") == [["3", "TimeOmni", "100.0", "100.0", "66.7"]]


def test_letter_rows_show_default_answers(data):
    """[task, split, gold, model, original, half, none]"""
    rows = na.letter_rows(data)
    assert len(rows) == 3 * 2
    assert _rows(rows, "Task 2", "ID") == [
        ["A 1, B 2, C 1", "TimeOmni", "A 1, B 2, C 1", "A 1, B 2, C 1", "B 4"]
    ]
    assert _rows(rows, "Task 4", "OOD") == [
        ["A 1, C 3", "TimeOmni", "A 1, C 3", "A 2, C 2", "none 4"]
    ]


def test_two_models_get_their_own_rows(cfg):
    _write_model(cfg, T, _mixed)
    _write_model(cfg, Q)
    rows = na.change_rows(na.load(cfg))
    assert _rows(rows, "Task 2", "both", "TimeOmni", "original → none")[0][1] == "100.0 → 25.0"
    assert _rows(rows, "Task 2", "both", "Qwen", "original → none")[0][1] == "100.0 → 100.0"


def test_model_rows_are_timeomni_minus_qwen(cfg):
    """[task, split, level, n, TimeOmni, Qwen, difference, only TimeOmni right, only Qwen right,
    p, change of TimeOmni minus change of Qwen]"""
    _write_model(cfg, T)  # always right
    _write_model(cfg, Q, _mixed)
    rows = na.model_rows(na.load(cfg))
    assert len(rows) == 3 * 3 * 3
    row = _rows(rows, "Task 2", "both", "none")[0]
    assert row[:3] == ["8", "100.0", "25.0"]
    assert row[3].startswith("+75.0 [+")
    assert row[4:7] == ["6", "0", "0.0312"]  # 2 / 2^6
    assert row[7].startswith("+75.0 [+")  # TimeOmni +0, Qwen -75
    # at the original level there is no change yet
    zero = "+0.0 [+0.0, +0.0]"
    assert _rows(rows, "Task 2", "both", "original") == [
        ["8", "100.0", "100.0", zero, "0", "0", "1", "–"]
    ]


def test_difference_of_changes_is_not_the_difference_at_the_level(cfg):
    def always_b(split: str, level: str, q: Question) -> str | None:
        return "B"

    _write_model(cfg, T, _mixed)
    _write_model(cfg, Q, always_b)
    row = _rows(na.model_rows(na.load(cfg)), "Task 2", "both", "none")[0]
    # both models always say B without numbers, but only TimeOmni lost something: 100 → 25
    assert row[1:3] == ["25.0", "25.0"] and row[3] == "+0.0 [+0.0, +0.0]"
    assert row[7].startswith("-75.0 [-")


def test_model_comparison_is_open_with_one_model(data):
    assert na.section_models(data) == "Open: needs the runs of both models.\n"


# ---------------------------------------------------------------- the file


def test_file_has_every_table_and_no_question_or_model_text(cfg, tmp_path, capsys):
    out = tmp_path / "tables.md"
    args = ["--out", str(out)]
    for s in _sets(tmp_path):
        args += ["--set", s]
    _write_model(cfg, T, _mixed)
    assert na.main(args) == 1  # Qwen is missing
    assert "not scored" in capsys.readouterr().err and not out.exists()

    assert na.main([*args, "--allow-missing"]) == 0
    text = out.read_text(encoding="utf-8")
    for i, title in enumerate(na.SECTION_TITLES, start=1):
        assert f"## {i}. {title}\n" in text
    assert "Qwen: open" in text  # the gap is visible in the file
    assert "batch size TimeOmni 8 (ID), 32 (OOD)" in text
    assert "SYNTHETIC" not in text and "MODEL OUTPUT" not in text
    assert na.main([*args, "--allow-missing"]) == 0
    assert out.read_text(encoding="utf-8") == text  # same input, same file

    _scores(cfg, "id", "half").unlink()
    assert na.main([*args, "--allow-missing"]) == 1
    assert out.read_text(encoding="utf-8") == text  # an error leaves the old file


# ---------------------------------------------------------------- the figure


def test_figure_shows_the_numbers_of_the_tables(cfg):
    pytest.importorskip("matplotlib")
    _write_model(cfg, T, _mixed)
    _write_model(cfg, Q)
    data = na.load(cfg)
    table = {tuple(r[:4]): r for r in na.score_rows(data) if r[1] != "both"}
    points = nf.points(data)
    assert {
        (p.task, p.split, na.LABEL[p.model], p.level): (
            f"{p.accuracy:.1f} [{p.low:.1f}, {p.high:.1f}]"
        )
        for p in points
    } == {k: r[5] for k, r in table.items()}

    figure = nf.draw(data)
    assert len(figure.axes) == 2 * 3  # one row per model, one panel per task
    for k, ax in enumerate(figure.axes):
        model, task = data.models[k // 3], list(na.TASKS.values())[k % 3]
        assert ax.get_title() == f"{task}, {na.LABEL[model]}"
        drawn = {c.get_label(): list(c.lines[0].get_ydata()) for c in ax.containers}
        assert drawn == {
            split: pytest.approx(
                [p.accuracy for p in points if (p.model, p.task, p.split) == (model, task, split)]
            )
            for split in ("ID", "OOD")
        }
        assert [t.get_text() for t in ax.get_xticklabels()] == list(na.LEVELS)
        chance = table[task, "ID", na.LABEL[model], "none"][7]
        assert f"chance {chance}" in [t.get_text() for t in ax.texts]
        assert ax.get_ylim() == (0, 100)
    assert [t.get_text() for t in figure.legends[0].get_texts()] == ["ID", "OOD"]
    assert "n = 4 per point, 95 % intervals" in figure.get_supxlabel()


def test_chance_text_does_not_cover_a_value(data):
    """At the bottom of the panel and without a box: next to the dashed line it would cover the
    values of a model that is near chance."""
    pytest.importorskip("matplotlib")
    for ax in nf.draw(data).axes:
        (chance,) = [t for t in ax.texts if t.get_text().startswith("chance")]
        assert chance.xy[1] == 0 and chance.get_bbox_patch() is None


def test_figure_file_is_repeatable_and_clean(cfg, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    _write_model(cfg, T, _mixed)
    out = tmp_path / "figure.svg"
    args = ["--out", str(out)]
    for s in _sets(tmp_path):
        args += ["--set", s]
    assert nf.main(args) == 1  # Qwen is missing
    assert "not scored" in capsys.readouterr().err and not out.exists()
    args.append("--allow-missing")
    assert nf.main(args) == 0
    text = out.read_text(encoding="utf-8")
    assert text.endswith("</svg>\n") and "SYNTHETIC" not in text
    assert all(line == line.rstrip() for line in text.split("\n"))  # the pre-commit hook
    assert nf.main(args) == 0 and out.read_text(encoding="utf-8") == text
