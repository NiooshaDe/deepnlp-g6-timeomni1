"""Paired statistics: bootstrap CIs, McNemar, and the per-task comparison report."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from timeomni_t3.common.config import load_config
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem
from timeomni_t3.shared import stats

SYSTEM = "Output Format:\n<think>…</think>\n<answer>…</answer>"


def _item(qid, task, reward, valid, gold="A", pred="<answer>A</answer>"):
    return ScoredItem(
        question_id=qid,
        problem="p",
        pred_rat=pred,
        response=gold,
        task_type=task,
        system=SYSTEM,
        reward=reward,
        is_valid=valid,
    )


def test_identical_inputs_give_zero_difference():
    a = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    assert stats.paired_bootstrap_ci(a, a.copy()) == (0.0, 0.0, 0.0)


def test_all_better_gives_difference_one():
    assert stats.paired_bootstrap_ci(np.zeros(8), np.ones(8), n=200) == (1.0, 1.0, 1.0)


def test_same_seed_same_result_and_ci_contains_the_mean():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 300).astype(float)
    b = np.where(rng.random(300) < 0.2, 1 - a, a)  # flip ~20 % of the answers
    first = stats.paired_bootstrap_ci(a, b, n=2000, seed=7)
    assert first == stats.paired_bootstrap_ci(a, b, n=2000, seed=7)
    assert first != stats.paired_bootstrap_ci(a, b, n=2000, seed=8)
    diff, low, high = first
    assert low <= diff <= high
    assert diff == pytest.approx(float(np.mean(b - a)))


def test_mean_ci_and_input_checks():
    assert stats.mean_ci(np.full(5, 0.4), n=100) == pytest.approx((0.4, 0.4, 0.4))
    with pytest.raises(ValueError, match="shape"):
        stats.paired_bootstrap_ci(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="no items"):
        stats.mean_ci(np.array([]))
    with pytest.raises(ValueError, match="level"):
        stats.mean_ci(np.ones(3), level=1.5)
    with pytest.raises(ValueError, match="at least 1"):
        stats.mean_ci(np.ones(3), n=0)


def test_mcnemar_counts_and_exact_p_values():
    a = np.array([1, 1, 0, 0, 1], dtype=bool)
    b = np.array([0, 1, 1, 1, 1], dtype=bool)
    # 1 right→wrong, 2 wrong→right: p = 2 · (C(3,0) + C(3,1)) / 2³ = 1
    assert stats.mcnemar(a, b) == (1, 2, 1.0)
    # 10 flips, all wrong→right: p = 2 / 2¹⁰
    assert stats.mcnemar(np.zeros(10, bool), np.ones(10, bool)) == (0, 10, 2 / 1024)
    assert stats.mcnemar(a, a) == (0, 0, 1.0)
    with pytest.raises(ValueError, match="shape"):
        stats.mcnemar(a, b[:3])


def test_invalid_penalty_is_mae_of_all_zeros():
    assert stats.invalid_penalty("[1, -3, 2]") == 2.0


def test_pairing_counts_missing_ids_and_refuses_task_mismatch():
    base = [_item("1", "decision_making", 1.0, True), _item("2", "decision_making", 0.0, True)]
    cond = [_item("2", "decision_making", 1.0, True), _item("3", "decision_making", 1.0, True)]
    p = stats.pair_items(base, cond)
    assert [(a.question_id, b.question_id) for a, b in p.pairs] == [("2", "2")]
    assert (p.only_baseline, p.only_condition) == (1, 1)
    with pytest.raises(ValueError, match="task"):
        stats.pair_items(base, [_item("1", "causality_discovery", 1.0, True)])


def test_pairing_refuses_duplicate_ids_and_a_different_gold_answer():
    q = _item("1", "decision_making", 1.0, True)
    with pytest.raises(ValueError, match="baseline: 1 duplicate question_id"):
        stats.pair_items([q, q], [q])
    with pytest.raises(ValueError, match="condition: 1 duplicate question_id"):
        stats.pair_items([q], [q, q])
    # Same id, different gold: e.g. an ID file paired with an OOD file.
    with pytest.raises(ValueError, match="gold response differs"):
        stats.pair_items([q], [_item("1", "decision_making", 1.0, True, gold="B")])


def test_empty_output_matches_upstream_exactly():
    assert stats.is_empty_output("")
    assert stats.is_empty_output("null")
    assert not stats.is_empty_output(" ")  # scored normally upstream → invalid penalty
    assert not stats.is_empty_output("None")


FC = "event_aware_forecasting"


def _runs():
    """Baseline vs condition: 4 choice questions and 3 forecasting questions."""
    base = [
        _item("c1", "causality_discovery", 1.0, True),
        _item("c2", "causality_discovery", 1.0, True),
        _item("c3", "causality_discovery", 0.0, True),
        _item("c4", "causality_discovery", 1.0, True),
        _item("f1", FC, 2.0, True, gold="[10, 10]"),
        _item("f2", FC, 4.0, True, gold="[10, 20]"),
        _item("f3", FC, 1.0, True, gold="[30, 30]"),
    ]
    cond = [
        _item("c1", "causality_discovery", 0.0, True),  # right → wrong
        _item("c2", "causality_discovery", 0.0, False),  # right → invalid (= wrong)
        _item("c3", "causality_discovery", 1.0, True),  # wrong → right
        _item("c4", "causality_discovery", 1.0, True),
        _item("f1", FC, 3.0, True, gold="[10, 10]"),
        _item("f2", FC, 0.0, False, gold="[10, 20]", pred=""),  # empty output: upstream gives 0.0
        _item("f3", FC, 0.0, False, gold="[30, 30]", pred="null"),  # upstream also gives 0.0
    ]
    return base, cond


def test_compare_items_choice_and_forecast():
    base, cond = _runs()
    r = stats.compare_items(base, cond, n=500, seed=1)
    c = r["tasks"]["causality_discovery"]
    assert c["n"] == 4
    assert c["acc_overall"] == [75.0, 50.0]
    assert c["diff"] == -25.0
    assert (c["right_to_wrong"], c["wrong_to_right"]) == (2, 1)
    assert c["success_rate"] == [100.0, 75.0]
    assert c["acc_valid"] == [75.0, pytest.approx(66.67)]
    f = r["tasks"][FC]
    assert f["n_both_valid"] == 1
    assert f["mae_both_valid"] == [2.0, 3.0]
    # The empty output is charged the penalty mean(|[10, 20]|) = 15, not upstream's 0.0.
    assert f["mae_overall"] == [pytest.approx(7 / 3, abs=1e-3), pytest.approx(16.0)]
    assert f["empty_outputs"] == [0, 2]
    assert f["success_rate"] == [100.0, pytest.approx(33.33)]


def test_forecast_without_any_pair_valid_on_both_sides():
    base = [_item("f1", FC, 5.0, False, gold="[4, 6]")]
    cond = [_item("f1", FC, 1.0, True, gold="[4, 6]")]
    f = stats.compare_items(base, cond, n=50)["tasks"][FC]
    assert "mae_both_valid" not in f
    assert f["mae_overall"] == [5.0, 1.0]
    assert "– | – | –" in stats.render_markdown(
        {
            "paired": 1,
            "only_baseline": 0,
            "only_condition": 0,
            "bootstrap_samples": 50,
            "ci_level": 0.95,
            "seed": 42,
            "tasks": {FC: f},
        },
        "a",
        "b",
    )


def _write_scores(path, items):
    summary = {
        t: {
            "overall_score": 0.5,
            "success_rate": 1.0,
            "valid_score": 0.5,
            "total_samples": 1,
            "valid_samples": 1,
        }
        for t in {x.task_type for x in items}
    }
    rows = [summary, *(x.model_dump(mode="json") for x in items)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")


def _write_run(folder, *, benchmark="timeomni", split="id", condition="original", level="na"):
    """A ``run.json`` as ``t3-infer`` writes it (only benchmark, split, condition matter here)."""
    run = RunSettings(
        experiment="E0_test",
        person="parsa",
        extension="reproduction" if condition == "original" else "A",
        condition=condition,
        level=level,
        seed=42,
        benchmark=benchmark,
        split=split,
        model="timeomni-1-7b",
        model_id="anton-hugging/TimeOmni-1-7B",
        question_file="data/questions/q.json",
        question_sha256="0" * 64,
        n_questions=7,
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(run.model_dump_json(), encoding="utf-8")


def _originals(items):
    return [
        Question(
            question_id=x.question_id,
            problem=x.problem,
            response=x.response,
            task_type=x.task_type,
            domain=x.domain,
            system=x.system,
        ).model_dump(mode="json")
        for x in items
    ]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Two run folders (E0 original, E2 no_numbers) on the official ID file, pinned in tests."""
    base, cond = _runs()
    raw = tmp_path / "raw" / "timeomni" / "timeomni1_id_test.json"
    raw.parent.mkdir(parents=True)
    raw.write_text(json.dumps(_originals(base)), encoding="utf-8")
    monkeypatch.setitem(stats.OFFICIAL_SHA256, "id", stats.file_sha256(raw))
    _write_run(tmp_path / "E0")
    _write_run(tmp_path / "E2", condition="no_numbers", level="half")
    _write_scores(tmp_path / "E0" / "scores.json", base)
    _write_scores(tmp_path / "E2" / "scores.json", cond)
    sets = [
        "stats.bootstrap_samples=300",
        f"data.raw_dir={tmp_path / 'raw'}",
        f"data.question_dir={tmp_path / 'questions'}",
    ]
    cfg = load_config("configs/e2_no_numbers.yaml", sets)
    return cfg, tmp_path, base, cond


def test_compare_writes_markdown_and_json(setup):
    cfg, tmp_path, _, _ = setup
    md = stats.compare(cfg, tmp_path / "E0" / "scores.json", tmp_path / "E2" / "scores.json")
    assert md == tmp_path / "E2" / "stats_vs_E0_scores.md"
    text = md.read_text(encoding="utf-8")
    assert "Questions: timeomni / id, checked against" in text
    assert "| causality_discovery | 4 | 100.0 → 75.0 | 75.0 → 50.0 | -25.0 |" in text
    assert "## MAE, event-aware forecasting" in text
    data = json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["bootstrap_samples"] == 300
    assert data["seed"] == 42
    assert data["tasks"]["causality_discovery"]["right_to_wrong"] == 2
    assert (data["benchmark"], data["split"]) == ("timeomni", "id")
    assert data["original_sha256"] == stats.OFFICIAL_SHA256["id"]


def _refused(cfg, tmp_path, match):
    with pytest.raises(stats.PairingError, match=match):
        stats.compare(cfg, tmp_path / "E0" / "scores.json", tmp_path / "E2" / "scores.json")


def test_compare_needs_run_json_and_the_same_benchmark_and_split(setup):
    cfg, tmp_path, _, _ = setup
    _write_run(tmp_path / "E2", split="ood", condition="no_numbers", level="half")
    _refused(cfg, tmp_path, "baseline is timeomni/id, condition is timeomni/ood")
    (tmp_path / "E2" / "run.json").unlink()
    _refused(cfg, tmp_path, "no run.json")


def test_compare_refuses_an_official_file_of_another_revision(setup, monkeypatch):
    cfg, tmp_path, _, _ = setup
    monkeypatch.setitem(stats.OFFICIAL_SHA256, "id", "f" * 64)
    _refused(cfg, tmp_path, "is not dataset revision a9ee07f")
    (tmp_path / "raw" / "timeomni" / "timeomni1_id_test.json").unlink()
    _refused(cfg, tmp_path, "original questions not found")


def test_compare_refuses_answers_that_do_not_belong_to_the_original_questions(setup):
    cfg, tmp_path, base, cond = setup
    path = tmp_path / "E2" / "scores.json"
    # Same id, task and gold, but another domain: a question from another file (e.g. ID vs OOD
    # with equal gold answers, which a gold check alone would miss).
    _write_scores(path, [*cond[:-1], cond[-1].model_copy(update={"domain": "Energy"})])
    _refused(cfg, tmp_path, "f3: domain differs from the original question")
    _write_scores(path, [*cond, _item("x9", "causality_discovery", 1.0, True)])
    _refused(cfg, tmp_path, "x9 is not in the original questions")
    # A condition that keeps the question file must show the original problem byte for byte.
    _write_scores(path, cond)
    _write_scores(tmp_path / "E0" / "scores.json", [base[0].model_copy(update={"problem": "q"})])
    _refused(cfg, tmp_path, "c1: problem differs from the original question")


def test_compare_items_refuses_runs_without_a_common_question():
    base, cond = _runs()
    with pytest.raises(stats.PairingError, match="no question_id in common"):
        stats.compare_items(base[:2], cond[2:], n=10)


def test_extension_b_runs_use_the_converted_benchmark_file(tmp_path):
    base, cond = _runs()
    converted = tmp_path / "questions" / "tsrbench_test.json"
    converted.parent.mkdir(parents=True)
    converted.write_text(json.dumps(_originals(base)), encoding="utf-8")
    for name, condition, level in (("E0", "zero_shot", "na"), ("E2", "no_numbers", "none")):
        _write_run(tmp_path / name, benchmark="tsrbench", split="test", condition=condition,
                   level=level)  # fmt: skip
    _write_scores(tmp_path / "E0" / "scores.json", base)
    _write_scores(tmp_path / "E2" / "scores.json", cond)
    # t3-stats takes benchmark and split from run.json; the config only gives the folders.
    sets = ["stats.bootstrap_samples=50", f"data.question_dir={tmp_path / 'questions'}"]
    cfg = load_config("configs/e2_no_numbers.yaml", sets)
    md = stats.compare(cfg, tmp_path / "E0" / "scores.json", tmp_path / "E2" / "scores.json")
    data = json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["original_questions"] == str(converted)
    assert data["paired"] == 7


def test_official_sha256_is_the_same_as_in_the_download_script():
    script = Path("data/download_timeomni.sh").read_text(encoding="utf-8")
    found = dict(re.findall(r'^(ID|OOD)_SHA256="([0-9a-f]{64})"$', script, flags=re.MULTILINE))
    assert {k.lower(): v for k, v in found.items()} == stats.OFFICIAL_SHA256
