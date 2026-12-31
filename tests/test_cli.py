import json
from pathlib import Path

import pytest

from timeomni_t3 import cli
from timeomni_t3.common.records import write_questions
from timeomni_t3.common.schema import Question
from timeomni_t3.registry import CONVERTERS, TRANSFORMS, resolve

MAINS = [
    cli.sample_main,
    cli.transform_main,
    cli.convert_main,
    cli.infer_main,
    cli.score_main,
    cli.stats_main,
]


@pytest.mark.parametrize("main", MAINS, ids=lambda f: f.__name__)
def test_help(main, capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    assert "--config" in capsys.readouterr().out


REQUIRED_ARGS = {cli.stats_main: ["--baseline", "a.json", "--condition", "b.json"]}


@pytest.mark.parametrize("main", MAINS, ids=lambda f: f.__name__)
def test_dry_run_every_command_every_config(main, capsys):
    for path in sorted(Path("configs").glob("e*.yaml")):
        extra = REQUIRED_ARGS.get(main, [])
        assert main(["--config", str(path), "--dry-run", *extra]) == 0, path
        json.loads(capsys.readouterr().out)


def test_dry_run_applies_overrides(capsys):
    rc = cli.infer_main(
        ["--config", "configs/e0_reproduction.yaml", "--set", "inference.limit=20", "--dry-run"]
    )
    assert rc == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["inference"]["limit"] == 20 and cfg["condition"]["name"] == "original"


def test_config_error_exits_1(capsys):
    assert cli.infer_main(["--config", "configs/e0_reproduction.yaml", "--set", "x.y=1"]) == 1
    assert "unknown key" in capsys.readouterr().err


def test_registries_resolve():
    for target in [*TRANSFORMS.values(), *CONVERTERS.values()]:
        assert callable(resolve(target))


@pytest.fixture
def sample_files(workspace, question_dict, forecast_dict):
    """Fake shared-sample and converted-benchmark question files."""
    from conftest import make_questions

    qdir = workspace["root"] / "questions"
    rows = [Question.model_validate(r) for r in make_questions(question_dict, forecast_dict)]
    for split in ("id", "ood"):
        write_questions(qdir / f"timeomni_{split}_stratified75_seed42.json", rows)
    for bench in CONVERTERS:
        write_questions(qdir / f"{bench}_test.json", rows[:3])
    return workspace


@pytest.mark.parametrize(
    ("main", "config", "extra"),
    [
        (cli.convert_main, "e5_tsaqa", []),
        (cli.convert_main, "e7_chatts", []),
        (cli.convert_main, "e8_mmts_bench", []),
        (cli.infer_main, "e1_no_reasoning", []),
    ],
    ids=["tsaqa", "chatts", "mmts", "prefill"],
)
def test_stubs_exit_2(sample_files, main, config, extra):
    args = ["--config", f"configs/{config}.yaml", *sample_files["sets"], *extra]
    assert main(args) == 2


@pytest.mark.parametrize(
    "extra",
    [[], ["--set", "condition.level=all"]],
    ids=["no-context-half", "no-context-all"],
)
def test_no_context_transform_writes_files(workspace, extra):
    from test_remove_context import (
        CAUSALITY,
        CHOICE_SYSTEM,
        DECISION,
        FORECAST_BOTH,
        FORECAST_SYSTEM,
        SCENARIO,
    )

    from timeomni_t3.common.config import load_config
    from timeomni_t3.common.paths import transformed_question_path
    from timeomni_t3.common.records import read_questions

    rows = [
        Question(
            question_id="1_scenario_understanding_test",
            problem=SCENARIO,
            response="C",
            task_type="scenario_understanding",
            domain="Environmental and Climate Data",
            system=CHOICE_SYSTEM,
        ),
        Question(
            question_id="1_causality_discovery_test",
            problem=CAUSALITY,
            response="B",
            task_type="causality_discovery",
            domain="Hydrology",
            system=CHOICE_SYSTEM,
        ),
        Question(
            question_id="1_event_aware_forecasting_test",
            problem=FORECAST_BOTH,
            response="[19.0, 27.0]",
            task_type="event_aware_forecasting",
            domain="taxi_dropoffs",
            system=FORECAST_SYSTEM,
        ),
        Question(
            question_id="1_decision_making_test",
            problem=DECISION,
            response="B",
            task_type="decision_making",
            domain="energy_battery_arbitrage",
            system=CHOICE_SYSTEM,
        ),
    ]
    qdir = workspace["root"] / "questions"
    for split in ("id", "ood"):
        write_questions(qdir / f"timeomni_{split}_stratified75_seed42.json", rows)

    sets = [*workspace["sets"], *extra]
    assert cli.transform_main(["--config", "configs/e3_no_context.yaml", *sets]) == 0
    cfg = load_config("configs/e3_no_context.yaml", workspace["overrides"] + extra[1::2])
    for split in ("id", "ood"):
        out = read_questions(transformed_question_path(cfg, split))
        assert [q.question_id for q in out] == [q.question_id for q in rows]
        assert all(a.problem != b.problem for a, b in zip(rows, out, strict=True))


@pytest.mark.parametrize(
    ("config", "extra", "splits"),
    [
        ("e2_no_numbers", [], ("id", "ood")),
        ("e2_no_numbers", ["--set", "condition.level=none"], ("id", "ood")),
        (
            "e5_tsaqa",
            ["--set", "condition.name=no_numbers", "--set", "condition.level=none"],
            ("test",),
        ),
    ],
    ids=["no-numbers-half", "no-numbers-none", "b-no-numbers"],
)
def test_no_numbers_transform_writes_files(sample_files, config, extra, splits):
    from timeomni_t3.common.config import load_config
    from timeomni_t3.common.paths import transformed_question_path
    from timeomni_t3.common.records import read_questions

    sets = [*sample_files["sets"], *extra]
    assert cli.transform_main(["--config", f"configs/{config}.yaml", *sets]) == 0
    cfg = load_config(f"configs/{config}.yaml", sample_files["overrides"] + extra[1::2])
    for split in splits:
        out = read_questions(transformed_question_path(cfg, split))
        assert out
        assert all(q.task_type != "event_aware_forecasting" for q in out)


def test_sample_cli_build_rebuild_and_validation(workspace, capsys):
    base = ["--config", "configs/e1_no_reasoning.yaml", *workspace["sets"],
            "--set", "data.per_task_split=2"]  # fmt: skip
    assert cli.sample_main(base) == 0

    id_file = workspace["root"] / "questions" / "timeomni_id_stratified2_seed42.json"
    ood_file = workspace["root"] / "questions" / "timeomni_ood_stratified2_seed42.json"
    ids_file = workspace["root"] / "splits" / "timeomni_stratified2_seed42.txt"
    assert id_file.is_file() and ood_file.is_file() and ids_file.is_file()

    before = (id_file.read_bytes(), ood_file.read_bytes())
    id_file.unlink()
    ood_file.unlink()
    assert cli.sample_main([*base, "--rebuild"]) == 0
    assert (id_file.read_bytes(), ood_file.read_bytes()) == before

    id_file.unlink()
    ood_file.unlink()
    assert cli.sample_main([*base, "--rebuild", "--set", "data.splits=[id]"]) == 0
    assert id_file.read_bytes() == before[0] and not ood_file.exists()

    assert cli.sample_main(["--config", "configs/e0_reproduction.yaml", *workspace["sets"]]) == 1
    assert "data.sample=stratified" in capsys.readouterr().err


def test_transform_refuses_conditions_without_a_file(workspace, capsys):
    assert cli.transform_main(["--config", "configs/e0_reproduction.yaml", *workspace["sets"]]) == 1
    assert "does not change the question file" in capsys.readouterr().err


def test_stats_validates_inputs_and_writes_a_report(
    tmp_path, question_dict, prediction_dict, monkeypatch, capsys
):
    from timeomni_t3.common.manifest import write_manifest
    from timeomni_t3.common.schema import RunSettings
    from timeomni_t3.shared import stats

    raw = tmp_path / "raw" / "timeomni" / "timeomni1_id_test.json"
    raw.parent.mkdir(parents=True)
    raw.write_text(json.dumps([question_dict]), encoding="utf-8")
    monkeypatch.setitem(stats.OFFICIAL_SHA256, "id", stats.file_sha256(raw))
    summary = {"causality_discovery": {"overall_score": 1.0, "success_rate": 1.0,
                                       "valid_score": 1.0, "total_samples": 1,
                                       "valid_samples": 1}}  # fmt: skip
    files = []
    for name, condition, level, ext in (("a", "original", "na", "reproduction"),
                                        ("b", "no_numbers", "half", "A")):  # fmt: skip
        run = RunSettings(experiment="E0_test", person="parsa", extension=ext,
                          condition=condition, level=level, seed=42, benchmark="timeomni",
                          split="id", model="timeomni-1-7b", model_id="m",
                          question_file="q.json", question_sha256="0" * 64,
                          n_questions=1)  # fmt: skip
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(run.model_dump_json(), encoding="utf-8")
        path = tmp_path / name / "scores.json"
        path.write_text(json.dumps([summary, {**prediction_dict, "reward": 1.0, "is_valid": True}]))
        (tmp_path / name / "outputs0.json").write_text(json.dumps(prediction_dict) + "\n")
        write_manifest(tmp_path / name)
        files.append(str(path))
    args = ["--config", "configs/e0_reproduction.yaml", "--set", f"data.raw_dir={tmp_path / 'raw'}",
            "--baseline", files[0], "--condition"]  # fmt: skip
    assert cli.stats_main([*args, files[1]]) == 0
    assert (tmp_path / "b" / "stats_vs_a_scores.md").is_file()
    assert cli.stats_main([*args, str(tmp_path / "missing.json")]) == 1
    # A refused pairing is an expected error: exit 1 with a message, no traceback.
    run_b = tmp_path / "b" / "run.json"
    run_b.write_text(run_b.read_text().replace('"split":"id"', '"split":"ood"'), encoding="utf-8")
    capsys.readouterr()
    # An edited run.json no longer matches the manifest of its run folder.
    assert cli.stats_main([*args, files[1]]) == 1
    assert "run.json changed after the run was scored" in capsys.readouterr().err
    write_manifest(tmp_path / "b")  # a run that really is OOD
    assert cli.stats_main([*args, files[1]]) == 1
    assert "baseline is timeomni/id, condition is timeomni/ood" in capsys.readouterr().err
