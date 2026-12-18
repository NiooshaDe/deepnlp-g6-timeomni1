"""P4-01 Task 4 analysis, on synthetic run folders (no real model output is used or produced)."""

import json
import re
from pathlib import Path

import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem
from timeomni_t3.hamidreza import task4_analysis as t4
from timeomni_t3.shared import stats

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"
E0 = "configs/e0_reproduction.yaml"


def _question(i: int, split: str, task: str = t4.TASK) -> Question:
    gold = "ABCD"[i % 4] if task != "event_aware_forecasting" else "[1, 2]"
    peak, month = ("0.5", "2024-05") if i % 3 else ("0.54", "2023-07")
    return Question(
        question_id=f"{i}_{task}_test",
        problem=(
            f"SYNTHETIC {split} {i}. Load from {month}-14 00:00. "
            f"Peak rate {peak} $/kWh (hours 15-19). Options:\n"
            "A: Charge:{1}; Discharge:{2}\nB: Charge:{2}; Discharge:{3}\n"
            "C: Charge:{3}; Discharge:{4}\nD: Charge:{4}; Discharge:{5}"
        ),
        response=gold,
        task_type=task,
        domain="energy_battery_arbitrage" if task == t4.TASK else "synthetic",
        system=SYSTEM,
    )


def _originals(split: str) -> list[Question]:
    n = t4.OFFICIAL_N[split]
    return [_question(i, split) for i in range(n)] + [
        _question(i, split, "causality_discovery") for i in range(5)
    ]


def _scored(q: Question, cls: str) -> ScoredItem:
    pred = {
        "correct": f"<answer>{q.response}</answer>",
        "incorrect": "<answer>Z</answer>",
        "invalid_empty": "",
        "invalid_unextracted": "I am not sure.",
    }[cls]
    return ScoredItem(
        **q.model_dump(exclude={"source_category"}),
        pred_rat=pred,
        reward=1.0 if cls == "correct" else 0.0,
        is_valid=cls in ("correct", "incorrect"),
    )


def _write_run(
    folder: Path,
    items: list[ScoredItem],
    *,
    model: str,
    split: str,
    label: dict[str, str] | None = None,
) -> None:
    """``label`` overrides what run.json records (to simulate a mislabelled run)."""
    label = label or {}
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
        question_file="data/raw/timeomni/x.json",
        question_sha256="0" * 64,
        n_questions=len(items),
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


PATTERN = ["correct", "correct", "incorrect", "invalid_empty", "invalid_unextracted"]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Synthetic official files (pinned in the test) and four scored E0 runs."""
    raw = tmp_path / "raw"
    for split in ("id", "ood"):
        f = raw / "timeomni" / f"timeomni1_{split}_test.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps([q.model_dump(mode="json") for q in _originals(split)]))
        monkeypatch.setitem(stats.OFFICIAL_SHA256, split, stats.file_sha256(f))
    sets = [f"data.raw_dir={raw}", f"output.dir={tmp_path / 'out'}"]
    cfg = load_config(E0, sets)
    for model in cfg.model.names:
        for split in ("id", "ood"):
            items = [_scored(q, PATTERN[i % 5]) for i, q in enumerate(_originals(split))]
            _write_run(run_path(cfg, split, model), items, model=model, split=split)
    return {"cfg": cfg, "sets": sets, "tmp": tmp_path}


def test_classes_and_rates(workspace):
    cfg = workspace["cfg"]
    answers = t4.load_run(
        cfg, run_path(cfg, "id", "timeomni-1-7b"), model="timeomni-1-7b", split="id",
        allow_missing=False,
    )  # fmt: skip
    s = t4.summarise(answers)
    assert s["n"] == 188
    counts = [sum(PATTERN[i % 5] == c for i in range(188)) for c in t4.CLASSES[:4]]
    assert [s[c] for c in t4.CLASSES[:4]] == counts and s["missing"] == 0
    valid = s["correct"] + s["incorrect"]
    assert s["acc_valid"] == pytest.approx(100 * s["correct"] / valid)
    assert s["acc_all"] == pytest.approx(100 * s["correct"] / 188)
    assert s["success_rate"] == pytest.approx(100 * valid / 188)


def test_missing_answers_are_an_error_unless_allowed(workspace):
    cfg = workspace["cfg"]
    folder = run_path(cfg, "ood", "qwen2.5-7b-instruct")
    items = [_scored(q, "correct") for q in _originals("ood")][3:]
    _write_run(folder, items, model="qwen2.5-7b-instruct", split="ood")
    kw = {"model": "qwen2.5-7b-instruct", "split": "ood"}
    with pytest.raises(t4.AnalysisError, match="3 of 273"):
        t4.load_run(cfg, folder, allow_missing=False, **kw)
    s = t4.summarise(t4.load_run(cfg, folder, allow_missing=True, **kw))
    assert (s["n"], s["missing"], s["acc_valid"]) == (273, 3, 100.0)
    assert s["acc_all"] == pytest.approx(100 * 270 / 273)
    assert s["success_rate"] == 100.0  # valid / answered, as get_score.py


def test_success_rate_uses_answered_questions_as_get_score_does():
    # Parsa's case: 10 questions, 2 missing, 6 valid -> get_score.py reports 6 / 8 = 75 %.
    qs = [_question(i, "id") for i in range(10)]
    cls = ["correct"] * 4 + ["incorrect"] * 2 + ["invalid_empty"] * 2 + ["missing"] * 2
    s = t4.summarise([t4.Answer(q, None, c) for q, c in zip(qs, cls, strict=True)])
    assert (s["n"], s["missing"]) == (10, 2)
    assert s["success_rate"] == pytest.approx(75.0)
    assert s["acc_valid"] == pytest.approx(100 * 4 / 6)
    assert s["acc_all"] == pytest.approx(40.0)


def test_every_answer_missing_gives_no_success_rate_and_no_division_by_zero():
    # --allow-missing with nothing answered: get_score.py would see no item, so the rate is
    # undefined (None), not 0 %; acc_all still divides by all official questions.
    answers = [t4.Answer(_question(i, "id"), None, "missing") for i in range(10)]
    s = t4.summarise(answers)
    assert (s["n"], s["missing"], s["correct"], s["incorrect"]) == (10, 10, 0, 0)
    assert s["success_rate"] is None and s["acc_valid"] is None
    assert s["acc_all"] == 0.0
    for group in t4.breakdown(answers, "domain").values():
        assert group["success_rate"] is None and group["acc_all"] == 0.0
    assert t4.predicted_letters(answers) == {}


def test_run_with_a_task4_summary_but_every_answer_missing_reports_no_success_rate(workspace):
    # Task 4 structure present (summary with 0 samples), every answer missing: --allow-missing
    # counts all 188 as missing and the success rate is undefined, not 0 %.
    cfg = workspace["cfg"]
    folder = run_path(cfg, "id", "timeomni-1-7b")
    others = [_scored(q, "correct") for q in _originals("id") if q.task_type != t4.TASK]
    _write_run(folder, others, model="timeomni-1-7b", split="id")
    rows = json.loads((folder / "scores.json").read_text())
    rows[0][t4.TASK] = {
        "overall_score": 0.0,
        "success_rate": 0.0,
        "valid_score": 0.0,
        "total_samples": 0,
        "valid_samples": 0,
    }
    (folder / "scores.json").write_text(json.dumps(rows))
    with pytest.raises(t4.AnalysisError, match="188 of 188"):
        t4.load_run(cfg, folder, model="timeomni-1-7b", split="id", allow_missing=False)
    s = t4.summarise(
        t4.load_run(cfg, folder, model="timeomni-1-7b", split="id", allow_missing=True)
    )
    assert (s["n"], s["missing"]) == (188, 188)
    assert s["success_rate"] is None and s["acc_valid"] is None and s["acc_all"] == 0.0


def test_run_without_a_task4_summary_is_refused_even_with_allow_missing(workspace):
    # No Task 4 section at all is a structural input problem, not a missing-answer case: the
    # run is refused with a named error whether or not --allow-missing is set.
    cfg = workspace["cfg"]
    folder = run_path(cfg, "id", "timeomni-1-7b")
    others = [_scored(q, "correct") for q in _originals("id") if q.task_type != t4.TASK]
    _write_run(folder, others, model="timeomni-1-7b", split="id")
    with pytest.raises(t4.AnalysisError, match="188 of 188"):
        t4.load_run(cfg, folder, model="timeomni-1-7b", split="id", allow_missing=False)
    with pytest.raises(t4.AnalysisError, match=r"has no decision_making summary.*not a missing"):
        t4.load_run(cfg, folder, model="timeomni-1-7b", split="id", allow_missing=True)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"split": "ood"}, "run.json says"),
        ({"model": "qwen2.5-7b-instruct"}, "run.json says"),
        ({"condition": "shuffle_order"}, "run.json says"),
    ],
)
def test_run_must_be_the_expected_model_and_split(workspace, override, match):
    cfg = workspace["cfg"]
    folder = run_path(cfg, "id", "timeomni-1-7b")
    items = [_scored(q, "correct") for q in _originals("id")]
    _write_run(folder, items, model="timeomni-1-7b", split="id", label=override)
    with pytest.raises(t4.AnalysisError, match=match):
        t4.load_run(cfg, folder, model="timeomni-1-7b", split="id", allow_missing=False)


def test_answers_must_match_the_official_questions(workspace):
    cfg = workspace["cfg"]
    folder = run_path(cfg, "id", "timeomni-1-7b")
    items = [_scored(q, "correct") for q in _originals("id")]
    items[0] = items[0].model_copy(update={"problem": "edited"})
    _write_run(folder, items, model="timeomni-1-7b", split="id")
    with pytest.raises(stats.PairingError, match="problem differs"):
        t4.load_run(cfg, folder, model="timeomni-1-7b", split="id", allow_missing=False)


def test_official_file_must_be_the_pinned_revision(workspace, monkeypatch):
    cfg = workspace["cfg"]
    monkeypatch.setitem(stats.OFFICIAL_SHA256, "id", "0" * 64)
    with pytest.raises(stats.PairingError, match="a9ee07f"):
        t4.load_run(
            cfg, run_path(cfg, "id", "timeomni-1-7b"), model="timeomni-1-7b", split="id",
            allow_missing=False,
        )  # fmt: skip


def test_scores_summary_must_agree_with_its_items(workspace):
    cfg = workspace["cfg"]
    folder = run_path(cfg, "id", "timeomni-1-7b")
    data = json.loads((folder / "scores.json").read_text())
    data[0][t4.TASK]["valid_samples"] += 1
    (folder / "scores.json").write_text(json.dumps(data))
    with pytest.raises(t4.AnalysisError, match="disagrees"):
        t4.load_run(cfg, folder, model="timeomni-1-7b", split="id", allow_missing=False)


def test_wrong_sample_is_reproducible_and_spread_over_runs(workspace):
    cfg = workspace["cfg"]
    runs = {
        (m, s): t4.load_run(cfg, run_path(cfg, s, m), model=m, split=s, allow_missing=False)
        for m in cfg.model.names
        for s in ("id", "ood")
    }
    a = t4.wrong_sample(runs, k=30, seed=42)
    shuffled = {key: list(reversed(v)) for key, v in reversed(list(runs.items()))}
    assert a == t4.wrong_sample(shuffled, k=30, seed=42)  # independent of order
    assert a != t4.wrong_sample(runs, k=30, seed=43)
    per_run = sorted(sum(w["model"] == m and w["split"] == s for w in a) for (m, s) in runs)
    assert per_run == [7, 7, 8, 8]
    assert all(w["predicted"] == "Z" and w["error_type"] == "" for w in a)


def test_cli_writes_the_report_and_never_the_results_csv(workspace, capsys):
    sets = [x for s in workspace["sets"] for x in ("--set", s)]
    assert t4.main(["--config", E0, *sets]) == 0
    out = workspace["cfg"].run_dir / "task4_analysis"
    md = (out / "task4_analysis.md").read_text()
    data = json.loads((out / "task4_analysis.json").read_text())
    assert set(data["runs"]) == {
        f"{m}/{s}" for m in workspace["cfg"].model.names for s in ("id", "ood")
    }
    assert data["runs"]["timeomni-1-7b/id"]["official_acc_valid"] == 47.9
    assert "| timeomni-1-7b/id | 188 |" in md and "month of the load history" in md
    assert not list(workspace["tmp"].rglob("results.csv"))
    assert "wrote" in capsys.readouterr().out


def test_cli_reports_a_missing_run_with_exit_1(workspace, capsys):
    (run_path(workspace["cfg"], "ood", "timeomni-1-7b") / "scores.json").unlink()
    sets = [x for s in workspace["sets"] for x in ("--set", s)]
    assert t4.main(["--config", E0, *sets]) == 1
    assert "not found" in capsys.readouterr().out


def test_official_numbers_match_the_readme():
    readme = Path("README.md").read_text(encoding="utf-8")
    for model, label in (
        ("timeomni-1-7b", "TimeOmni-1-7B"),
        ("qwen2.5-7b-instruct", "Qwen2.5-7B-Instruct"),
    ):
        row = next(line for line in readme.splitlines() if line.startswith(f"| {label} |"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        t4_id, t4_ood = cells[-2], cells[-1]
        for split, cell in (("id", t4_id), ("ood", t4_ood)):
            acc, succ = (float(x) for x in re.findall(r"[\d.]+", cell))
            assert t4.OFFICIAL[(model, split)] == (acc, succ)


def test_predicted_is_empty_without_an_answer_tag():
    q = _question(0, "id")
    assert t4.Answer(q, _scored(q, "invalid_unextracted"), "invalid_unextracted").predicted == ""
    assert t4.Answer(q, None, "missing").predicted == ""
    bare = q.model_copy(update={"problem": "no prices"})
    assert t4.peak_rate(bare) == t4.history_month(bare) == "unknown"


def test_predicted_is_the_first_answer_tag_as_upstream_grades_it():
    q = _question(0, "id")
    item = _scored(q, "incorrect").model_copy(
        update={"pred_rat": "<answer> A </answer> then <answer>B</answer>"}
    )
    assert t4.Answer(q, item, "incorrect").predicted == "A"


@pytest.mark.parametrize(
    ("pred", "cls"),
    [("", "invalid_empty"), ("null", "invalid_empty"), ("  \n", "invalid_unextracted")],
)
def test_only_exactly_empty_outputs_count_as_empty(pred, cls):
    """As upstream get_score.py and stats.is_empty_output: whitespace is scored, not empty."""
    q = _question(0, "id")
    item = _scored(q, "invalid_unextracted").model_copy(update={"pred_rat": pred})
    assert t4.classify(item) == cls


def test_official_file_with_the_wrong_task4_count_is_refused(workspace, monkeypatch):
    cfg = workspace["cfg"]
    monkeypatch.setitem(t4.OFFICIAL_N, "id", 187)
    with pytest.raises(t4.AnalysisError, match="188 official Task 4 questions, expected 187"):
        t4.load_run(
            cfg, run_path(cfg, "id", "timeomni-1-7b"), model="timeomni-1-7b", split="id",
            allow_missing=False,
        )  # fmt: skip


def test_scores_without_a_task4_summary_are_refused(workspace):
    cfg = workspace["cfg"]
    folder = run_path(cfg, "id", "timeomni-1-7b")
    data = json.loads((folder / "scores.json").read_text())
    del data[0][t4.TASK]
    (folder / "scores.json").write_text(json.dumps(data))
    with pytest.raises(t4.AnalysisError, match="no decision_making summary"):
        t4.load_run(cfg, folder, model="timeomni-1-7b", split="id", allow_missing=False)


def test_breakdowns_partition_the_answers(workspace):
    cfg = workspace["cfg"]
    a = t4.load_run(
        cfg, run_path(cfg, "ood", "timeomni-1-7b"), model="timeomni-1-7b", split="ood",
        allow_missing=False,
    )  # fmt: skip
    for key in ("domain", "gold", "peak_rate", "month"):
        groups = t4.breakdown(a, key)
        assert sum(g["n"] for g in groups.values()) == 273
        assert sum(g["correct"] for g in groups.values()) == t4.summarise(a)["correct"]
    assert set(t4.breakdown(a, "peak_rate")) == {"0.5", "0.54"}
    assert set(t4.breakdown(a, "month")) == {"2023-07", "2024-05"}


def _answer(pred: str, cls: str = "incorrect") -> t4.Answer:
    q = _question(1, "id")
    item = _scored(q, cls).model_copy(update={"pred_rat": pred})
    return t4.Answer(q, item, t4.classify(item))


def test_wrong_answer_cells_cannot_break_the_markdown_table():
    w = {"model": "m", "split": "id", "question_id": "q", "gold": "B"}
    w["predicted"] = "A | B\nline two `x`"
    result = {"runs": {}, "wrong_sample": [w], "seed": 42}
    row = t4.render(result).splitlines()[-1]
    assert row == "| m/id | `q` | B | `A \\| B line two 'x'` | |"
    assert len(re.findall(r"(?<!\\)\|", row)) == 6  # five columns


def test_baselines_on_the_synthetic_questions():
    answers = [t4.Answer(q, None, "missing") for q in _originals("id") if q.task_type == t4.TASK]
    b = t4.baselines(answers)
    assert b["chance"] == pytest.approx(25.0)
    # 188 synthetic questions cycle A-D: 47 each, a four-way tie.
    assert b["majority"] == pytest.approx(100 * 47 / 188)
    assert b["majority_letters"] == ["A", "B", "C", "D"]


def test_question_without_options_is_refused():
    q = _question(1, "id").model_copy(update={"problem": "SYNTHETIC no options"})
    with pytest.raises(t4.AnalysisError, match="no answer options"):
        t4.baselines([t4.Answer(q, None, "missing")])


def test_predicted_letters_count_valid_answers_and_flag_non_letters():
    answers = [
        _answer("<answer> b </answer>", "correct"),
        _answer("<answer>Option B</answer>"),
        _answer("<answer>C</answer>"),
        _answer("<answer>B.</answer>", "correct"),
        _answer("<answer>(d)</answer>"),
        _answer("", "invalid_empty"),
        t4.Answer(_question(2, "id"), None, "missing"),
    ]
    # Upstream drops non-letters before comparing, so ``B.`` and ``(d)`` are single letters.
    assert [a.letter for a in answers] == ["B", "other", "C", "B", "D", None, None]
    assert t4.predicted_letters(answers) == {"B": 2, "C": 1, "D": 1, "other": 1}
