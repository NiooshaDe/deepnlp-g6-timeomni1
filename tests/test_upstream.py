"""The upstream wrappers, run against a fake upstream with the same arguments and formats."""

import json
import random
from pathlib import Path

import pytest

from timeomni_t3 import cli
from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import official_question_path, run_path
from timeomni_t3.common.records import read_predictions, read_questions, write_questions
from timeomni_t3.common.results import read_results
from timeomni_t3.common.schema import FORECAST_TASK, TASKS, Question
from timeomni_t3.common.upstream import (
    UpstreamError,
    inference_commands,
    limited_questions,
    pick_limited,
    prediction_files,
    require_upstream,
)

E0 = "configs/e0_reproduction.yaml"


def test_missing_upstream_explains_the_submodule(tmp_path):
    cfg = load_config(E0, [f"upstream.dir={tmp_path / 'nothing'}"])
    with pytest.raises(UpstreamError, match="git submodule update --init"):
        require_upstream(cfg)


def test_commands_mirror_the_upstream_run_script():
    cfg = load_config(E0, ["inference.gpu_ids=[2, 3]", "inference.enforce_eager=true"])
    run_dir = Path("outputs/x")
    cmds = inference_commands(
        cfg, model="timeomni-1-7b", question_file=Path("q.json"), run_dir=run_dir, script=None
    )
    assert [c.env["CUDA_VISIBLE_DEVICES"] for c in cmds] == ["2", "3"]
    argv = cmds[1].argv
    assert Path(argv[1]).as_posix().endswith("eval/inference.py")
    opts = dict(zip(argv[2::2], argv[3::2], strict=False))
    assert opts["--model_dir"] == "anton-hugging/TimeOmni-1-7B"
    assert opts["--proc_total"] == "2" and opts["--proc_id"] == "1"
    assert opts["--max_model_len"] == "16384" and opts["--output_path"].endswith("outputs.json")
    assert argv[-1] == "--enforce_eager"
    assert prediction_files(run_dir, 2) == [run_dir / "outputs0.json", run_dir / "outputs1.json"]


def test_reproduction_end_to_end(workspace):
    sets = workspace["sets"]
    assert cli.infer_main(["--config", E0, *sets, "--set", "inference.gpu_ids=[0, 1]"]) == 0
    cfg = load_config(E0, [*workspace["overrides"], "inference.gpu_ids=[0, 1]"])
    run_dir = run_path(cfg, "ood", "qwen2.5-7b-instruct")
    preds = read_predictions(prediction_files(run_dir, 2))
    assert len(preds) == workspace["n"]
    settings = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert settings["model_id"] == "Qwen/Qwen2.5-7B-Instruct" and settings["prefill"] is False
    assert settings["decoding"]["temperature"] == 0.1 and settings["runtime_min"] >= 0

    assert cli.score_main(["--config", E0, *sets, "--set", "inference.gpu_ids=[0, 1]"]) == 0
    rows = read_results(workspace["root"] / "results.csv")
    assert len(rows) == 2 * 2 * 4  # models × splits × tasks
    acc = next(r for r in rows if r.task == "causality_discovery")
    mae = next(r for r in rows if r.task == "event_aware_forecasting")
    assert (acc.metric, acc.score, acc.score_all, acc.success_rate) == ("acc", 100.0, 100.0, 100.0)
    assert mae.metric == "mae" and mae.n == 3

    # scoring twice would duplicate rows: refused
    assert cli.score_main(["--config", E0, *sets, "--set", "inference.gpu_ids=[0, 1]"]) == 1


def test_finished_run_is_not_restarted(workspace):
    args = ["--config", E0, *workspace["sets"], "--set", "model.names=[timeomni-1-7b]"]
    assert cli.infer_main(args) == 0
    assert cli.infer_main(args) == 0
    cfg = load_config(E0, workspace["overrides"])
    calls = (run_path(cfg, "id", "timeomni-1-7b") / "calls.log").read_text().splitlines()
    assert len(calls) == 1


def test_resume_with_other_settings_is_refused(workspace, capsys):
    args = ["--config", E0, *workspace["sets"], "--set", "model.names=[timeomni-1-7b]"]
    assert cli.infer_main(args) == 0
    assert cli.infer_main([*args, "--set", "inference.max_model_len=8192"]) == 1
    assert "different settings (decoding, inference)" in capsys.readouterr().err


def test_test_run_uses_a_small_copy_and_no_csv_rows(workspace):
    args = ["--config", E0, *workspace["sets"], "--set", "inference.limit=5"]
    assert cli.infer_main(args) == 0
    cfg = load_config(E0, [*workspace["overrides"], "inference.limit=5"])
    small = read_questions(Path(cfg.data.question_dir) / "timeomni1_id_test_first5.json")
    assert len(small) == 5 and len({q.task_type for q in small}) == 4
    assert run_path(cfg, "id", "timeomni-1-7b").name.endswith("_first5")
    assert cli.score_main(args) == 0
    assert not (workspace["root"] / "results.csv").exists()


def test_score_before_inference_fails(workspace, capsys):
    assert cli.score_main(["--config", E0, *workspace["sets"]]) == 1
    assert "run t3-infer first" in capsys.readouterr().err


def test_missing_question_file_says_how_to_make_it(workspace, capsys):
    sets = [*workspace["sets"], "--set", f"data.raw_dir={workspace['root'] / 'none'}"]
    assert cli.infer_main(["--config", E0, *sets]) == 1
    assert "download_timeomni.sh" in capsys.readouterr().err


def _q(qid: str, task: str, category: str | None = None) -> Question:
    return Question(
        question_id=qid,
        problem="p",
        response="[1, 2]" if task == FORECAST_TASK else "A",
        task_type=task,
        system="s",
        source_category=category,
    )


def _old_pick(questions: list[Question], n: int) -> list[Question]:
    """``limited_questions`` before it used ``source_category`` (main at 2a6d67e)."""
    by_task: dict[str, list[Question]] = {}
    for q in questions:
        by_task.setdefault(q.task_type, []).append(q)
    picked: list[Question] = []
    while len(picked) < n and any(by_task.values()):
        for qs in by_task.values():
            if qs and len(picked) < n:
                picked.append(qs.pop(0))
    return picked


def test_limit_picks_the_same_timeomni_questions_as_before():
    questions = [_q(f"{i}_{t}", t) for t in TASKS for i in range(7)]
    random.Random(0).shuffle(questions)  # tasks mixed in file order
    for n in (1, 5, 20, 28, 40):
        old = [q.question_id for q in _old_pick(list(questions), n)]
        assert [q.question_id for q in pick_limited(questions, n)] == old


@pytest.mark.parametrize("split", ["id", "ood"])
def test_e0_test_run_on_the_official_files_keeps_its_question_ids(split, tmp_path):
    cfg = load_config(E0, ["inference.limit=20", f"data.question_dir={tmp_path}"])
    official = official_question_path(cfg, split)
    if not official.is_file():
        pytest.skip(f"{official} not downloaded (bash data/download_timeomni.sh)")
    tasks = sorted(TASKS)
    expected = [f"{i}_{t}_test" for i in range(1, 6) for t in tasks]  # ids picked at 2a6d67e
    picked = read_questions(limited_questions(cfg, official))
    assert [q.question_id for q in picked] == expected


def test_test_run_on_a_converted_benchmark_takes_every_category(tmp_path):
    categories = [f"cat{c}" for c in range(9)]
    rows = [
        _q(f"b_{c}_{i:04d}", "scenario_understanding", c) for c in categories for i in range(10)
    ]
    source = tmp_path / "bench_test.json"
    write_questions(source, sorted(rows, key=lambda q: q.question_id))
    cfg = load_config(
        "configs/e6_tsrbench.yaml", ["inference.limit=20", f"data.question_dir={tmp_path}"]
    )
    picked = read_questions(limited_questions(cfg, source))
    assert len(picked) == 20
    assert [q.source_category for q in picked[:9]] == categories
    per_category = [sum(q.source_category == c for q in picked) for c in categories]
    assert set(per_category) == {2, 3}
    assert len(_old_pick(rows, 20)) == 20
    assert {q.source_category for q in _old_pick(rows, 20)} == {"cat0", "cat1"}
