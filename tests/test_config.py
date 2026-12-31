from pathlib import Path

import pytest

from timeomni_t3.common.config import ConfigError, load_config
from timeomni_t3.common.paths import (
    benchmark_question_path,
    condition_question_path,
    official_question_path,
    run_path,
    sample_ids_path,
    source_question_path,
)
from timeomni_t3.common.schema import MODELS, NEW_BENCHMARKS, PEOPLE

CONFIGS = sorted(Path("configs").glob("e*.yaml"))


def test_there_is_one_config_per_experiment():
    assert [p.name.split("_")[0] for p in CONFIGS] == [f"e{i}" for i in range(9)]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_example_configs_load(path):
    cfg = load_config(path)
    assert cfg.experiment.seed == 42
    assert cfg.experiment.id == path.name.split("_")[0].upper()
    assert cfg.experiment.person in PEOPLE
    assert sorted(cfg.model.names) == sorted(MODELS)  # always both models
    assert cfg.inference.limit == 0
    for split in cfg.data.splits:
        assert split in condition_question_path(cfg, split).name or cfg.data.sample == "full"
        assert run_path(cfg, split, cfg.model.names[0]).parent == cfg.run_dir


@pytest.mark.parametrize("path", CONFIGS[5:], ids=lambda p: p.name)
def test_benchmark_configs_belong_to_their_owner(path):
    cfg = load_config(path)
    assert NEW_BENCHMARKS[cfg.data.benchmark] == cfg.experiment.person


def test_extension_a_configs_share_the_sample():
    samples = {sample_ids_path(load_config(p)) for p in CONFIGS[1:5]}
    assert len(samples) == 1


def test_overrides():
    cfg = load_config(
        "configs/e0_reproduction.yaml",
        [
            "inference.limit=20",
            "inference.gpu_ids=[0, 1]",
            "output.dir=/content/drive/MyDrive/t3",
            "model.names=[timeomni-1-7b]",
        ],
    )
    assert cfg.inference.limit == 20 and cfg.proc_total == 2
    assert cfg.run_dir == Path("/content/drive/MyDrive/t3/E0_reproduction")
    assert cfg.model.names == ["timeomni-1-7b"]


@pytest.mark.parametrize(
    ("path", "override", "match"),
    [
        ("e0_reproduction", "inference.max_modle_len=1", "unknown key"),
        ("e0_reproduction", "inference.enforce_eager=maybe", "true/false"),
        ("e0_reproduction", "model.names=[gpt-4]", "model.names"),
        ("e0_reproduction", "inference.dtype=fp8", "not one of"),
        ("e0_reproduction", "no_equals_sign", "key.sub=value"),
        ("e0_reproduction", "data.splits=[test]", "data.splits"),
        ("e0_reproduction", "inference.gpu_memory_utilization=0", "gpu_memory_utilization"),
        ("e0_reproduction", "inference.max_model_len=40000", "max_model_len"),
        ("e1_no_reasoning", "condition.name=original", "never re-run"),
        ("e1_no_reasoning", "data.sample=full", "stratified"),
        ("e1_no_reasoning", "condition.level=half", "condition.level"),
        ("e2_no_numbers", "data.tasks=[event_aware_forecasting]", "no_numbers excludes"),
        ("e5_tsaqa", "data.benchmark=timeomni", "data.splits"),
        ("e5_tsaqa", "condition.extension=A", "condition.name"),
    ],
)
def test_bad_values_rejected(path, override, match):
    with pytest.raises(ConfigError, match=match):
        load_config(f"configs/{path}.yaml", [override])


def test_few_shot_does_not_fit_in_the_upstream_default_context():
    with pytest.raises(ConfigError, match="max_model_len"):
        load_config(
            "configs/e5_tsaqa.yaml", ["condition.name=few_shot", "inference.max_model_len=4096"]
        )


def test_few_shot_with_the_config_context_is_fine():
    cfg = load_config("configs/e5_tsaqa.yaml", ["condition.name=few_shot"])
    assert condition_question_path(cfg, "test").name == "tsaqa_test_fewshot3.json"


@pytest.mark.parametrize(("value", "kind"), [("7", "int"), ("off", "bool"), ("null", "NoneType")])
def test_unquoted_string_gets_a_quoting_hint(value, kind):
    with pytest.raises(ConfigError) as e:
        load_config("configs/e0_reproduction.yaml", [f"experiment.name={value}"])
    assert kind in str(e.value)
    assert f"--set 'experiment.name=\"{value}\"'" in str(e.value)


def test_quoted_string_is_accepted():
    cfg = load_config("configs/e0_reproduction.yaml", ['experiment.id="7"'])
    assert cfg.experiment.id == "7"


def test_paths_keep_the_split_and_condition():
    cfg = load_config("configs/e4_shuffle_order.yaml", ["condition.seed=43"])
    assert source_question_path(cfg, "ood").name == "timeomni_ood_stratified75_seed42.json"
    assert condition_question_path(cfg, "ood").name == (
        "timeomni_ood_stratified75_seed42__shuffle_order_p50_s43.json"
    )
    assert run_path(cfg, "ood", "timeomni-1-7b").name == (
        "timeomni_ood_timeomni-1-7b_shuffle_order_p50_s43"
    )


def test_extension_b_source_file_is_the_converted_benchmark():
    for path in CONFIGS:
        cfg = load_config(str(path))
        if cfg.data.benchmark == "timeomni":
            continue
        source = source_question_path(cfg, "test")
        assert source == benchmark_question_path(cfg, cfg.data.benchmark, "test")
        assert source.name == f"{cfg.data.benchmark}_test.json"


def test_reproduction_reads_the_official_files_and_test_runs_get_their_own_dir():
    cfg = load_config("configs/e0_reproduction.yaml", ["inference.limit=20"])
    assert condition_question_path(cfg, "id") == official_question_path(cfg, "id")
    assert official_question_path(cfg, "id").name == "timeomni1_id_test.json"
    assert run_path(cfg, "id", "qwen2.5-7b-instruct").name.endswith("_first20")
