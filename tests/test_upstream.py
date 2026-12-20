"""The upstream wrappers, run against a fake upstream with the same arguments and formats."""

import json
from pathlib import Path

import pytest

from timeomni_t3 import cli
from timeomni_t3.common.config import load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import read_predictions, read_questions
from timeomni_t3.common.results import read_results
from timeomni_t3.common.upstream import (
    UpstreamError,
    inference_commands,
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


def test_valid_answers_that_are_not_one_letter_are_counted(workspace, capsys):
    args = ["--config", E0, *workspace["sets"], "--set", "model.names=[timeomni-1-7b]"]
    args += ["--set", "data.splits=[id]"]
    assert cli.infer_main(args) == 0
    cfg = load_config(E0, workspace["overrides"])
    out = run_path(cfg, "id", "timeomni-1-7b") / "outputs0.json"
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    first = next(r for r in rows if r["task_type"] == "causality_discovery")
    first["pred_rat"] = f"<think>fake</think><answer>Option {first['response']}</answer>"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    assert cli.score_main(args) == 0
    table = {r.task: r for r in read_results(workspace["root"] / "results.csv")}
    assert table["causality_discovery"].not_single_letter == 1
    assert table["decision_making"].not_single_letter == 0
    assert table["event_aware_forecasting"].not_single_letter == 0
    assert "1 valid answer(s) are not a single letter" in capsys.readouterr().err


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
