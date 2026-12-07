"""Unit and integration tests for the shared stratified sampler (P3-01)."""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from pathlib import Path

import pytest
from conftest import make_questions

from timeomni_t3.common.config import ConfigError, load_config
from timeomni_t3.common.ids import format_key, parse_key, read_ids
from timeomni_t3.common.paths import sample_ids_path, source_question_path
from timeomni_t3.common.records import read_questions
from timeomni_t3.common.schema import OFFICIAL_SPLITS, TASKS, Question
from timeomni_t3.shared.sampler import build_sample, materialize_sample, stratified_sample

E1 = "configs/e1_no_reasoning.yaml"
E2 = "configs/e2_no_numbers.yaml"


def _make_split_questions(
    question_dict: dict, forecast_dict: dict, n: int = 6
) -> dict[str, list[Question]]:
    rows = make_questions(question_dict, forecast_dict, n=n)
    return {
        "id": [Question.model_validate(r) for r in rows],
        "ood": [Question.model_validate(r) for r in rows],
    }


def test_stratified_sample_counts_and_balance(question_dict, forecast_dict):
    by_split = _make_split_questions(question_dict, forecast_dict, n=6)
    pairs = stratified_sample(by_split, per_task_split=4, seed=42)

    assert len(pairs) == 4 * len(TASKS) * 2
    assert len(set(pairs)) == len(pairs)
    assert pairs == sorted(pairs)

    lookup = {s: {q.question_id: q for q in qs} for s, qs in by_split.items()}
    cell_counts = Counter((s, lookup[s][qid].task_type) for s, qid in pairs)
    for split in ("id", "ood"):
        for task in TASKS:
            assert cell_counts[(split, task)] == 4


def test_stratified_sample_deterministic_and_seed_sensitive(question_dict, forecast_dict):
    by_split = _make_split_questions(question_dict, forecast_dict, n=10)
    run_a = stratified_sample(by_split, per_task_split=4, seed=42)
    run_b = stratified_sample(by_split, per_task_split=4, seed=42)
    run_other = stratified_sample(by_split, per_task_split=4, seed=43)

    assert run_a == run_b
    assert run_a != run_other


def test_stratified_sample_independent_of_input_order(question_dict, forecast_dict):
    by_split = _make_split_questions(question_dict, forecast_dict, n=8)
    expected = stratified_sample(by_split, per_task_split=4, seed=42)

    rng = random.Random(999)
    reordered = {
        "ood": rng.sample(by_split["ood"], len(by_split["ood"])),
        "id": rng.sample(by_split["id"], len(by_split["id"])),
    }
    assert stratified_sample(reordered, per_task_split=4, seed=42) == expected


def test_stratified_sample_rejects_invalid_inputs(question_dict, forecast_dict):
    by_split = _make_split_questions(question_dict, forecast_dict, n=3)

    with pytest.raises(ConfigError, match="per_task_split"):
        stratified_sample(by_split, per_task_split=0, seed=42)

    with pytest.raises(ConfigError, match="must not be empty"):
        stratified_sample({}, per_task_split=1, seed=42)

    with pytest.raises(ConfigError, match="only 3 available"):
        stratified_sample(by_split, per_task_split=4, seed=42)

    missing_task = {
        "id": [q for q in by_split["id"] if q.task_type != "decision_making"],
        "ood": by_split["ood"],
    }
    with pytest.raises(ConfigError, match="id/decision_making"):
        stratified_sample(missing_task, per_task_split=1, seed=42)

    with_dup = {"id": [*by_split["id"], by_split["id"][0]], "ood": by_split["ood"]}
    with pytest.raises(ConfigError, match="duplicate question_id"):
        stratified_sample(with_dup, per_task_split=2, seed=42)


def test_build_and_materialize_preserve_fields_and_reconstruct_exactly(workspace, caplog):
    cfg = load_config(E1, [*workspace["overrides"], "data.per_task_split=2"])
    written = build_sample(cfg)

    ids_file = sample_ids_path(cfg)
    assert ids_file.is_file()
    keys = read_ids(ids_file)
    assert len(keys) == 2 * len(TASKS) * 2
    assert len({parse_key(k) for k in keys}) == len(keys)

    expected_paths = [source_question_path(cfg, s) for s in ("id", "ood")]
    assert written == expected_paths
    first_bytes = {p: p.read_bytes() for p in written}

    for split, path in zip(("id", "ood"), written, strict=True):
        raw_by_id = {
            q.question_id: q
            for q in read_questions(
                workspace["root"] / "raw" / "timeomni" / f"timeomni1_{split}_test.json"
            )
        }
        sampled = read_questions(path)
        assert len(sampled) == 2 * len(TASKS)
        assert Counter(q.task_type for q in sampled) == dict.fromkeys(TASKS, 2)
        for q in sampled:
            assert q == raw_by_id[q.question_id]
        raw_json = json.loads(path.read_text(encoding="utf-8"))
        assert all("source_category" not in row for row in raw_json)

    for path in written:
        path.unlink()
    with caplog.at_level(logging.INFO, logger="timeomni_t3.shared.sampler"):
        rebuilt = materialize_sample(cfg)
    assert rebuilt == expected_paths
    for path in rebuilt:
        assert path.read_bytes() == first_bytes[path]
    assert "skipped" not in caplog.text

    # A 3-task Extension A config (E2) still rebuilds the full 4-task shared sample.
    cfg_e2 = load_config(E2, [*workspace["overrides"], "data.per_task_split=2"])
    for path in expected_paths:
        path.unlink()
    rebuilt_e2 = materialize_sample(cfg_e2)
    assert rebuilt_e2 == expected_paths
    for path in rebuilt_e2:
        assert path.read_bytes() == first_bytes[path]


def test_materialize_single_split_override_skips_unselected_and_logs(workspace, caplog):
    cfg_both = load_config(E1, [*workspace["overrides"], "data.per_task_split=2"])
    written = build_sample(cfg_both)
    id_path, ood_path = written
    first_bytes = {id_path: id_path.read_bytes(), ood_path: ood_path.read_bytes()}

    for path in written:
        path.unlink()
    cfg_id = load_config(E1, [*workspace["overrides"], "data.per_task_split=2", "data.splits=[id]"])
    with caplog.at_level(logging.INFO, logger="timeomni_t3.shared.sampler"):
        rebuilt_id = materialize_sample(cfg_id)
    assert rebuilt_id == [id_path]
    assert id_path.read_bytes() == first_bytes[id_path]
    assert not ood_path.exists()
    assert f"skipped {2 * len(TASKS)} sample ID(s)" in caplog.text

    id_path.unlink()
    (workspace["root"] / "raw" / "timeomni" / "timeomni1_id_test.json").unlink()
    caplog.clear()
    cfg_ood = load_config(
        E1, [*workspace["overrides"], "data.per_task_split=2", "data.splits=[ood]"]
    )
    with caplog.at_level(logging.INFO, logger="timeomni_t3.shared.sampler"):
        rebuilt_ood = materialize_sample(cfg_ood)
    assert rebuilt_ood == [ood_path]
    assert ood_path.read_bytes() == first_bytes[ood_path]
    assert not id_path.exists()
    assert f"skipped {2 * len(TASKS)} sample ID(s)" in caplog.text


def test_materialize_single_split_still_validates_unknown_and_missing_splits(workspace):
    cfg_both = load_config(E1, [*workspace["overrides"], "data.per_task_split=2"])
    written = build_sample(cfg_both)
    ids_file = sample_ids_path(cfg_both)
    valid_lines = read_ids(ids_file)
    for path in written:
        path.unlink()

    cfg_id = load_config(E1, [*workspace["overrides"], "data.per_task_split=2", "data.splits=[id]"])

    bad_split = [*valid_lines, "test:0_causality_discovery_test"]
    ids_file.write_text("".join(f"{line}\n" for line in bad_split), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown split"):
        materialize_sample(cfg_id)
    for split in ("id", "ood"):
        assert not source_question_path(cfg_both, split).exists()

    ood_only = [line for line in valid_lines if line.startswith("ood:")]
    ids_file.write_text("".join(f"{line}\n" for line in ood_only), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"no sample IDs found for split\(s\) \['id'\]"):
        materialize_sample(cfg_id)
    for split in ("id", "ood"):
        assert not source_question_path(cfg_both, split).exists()


def test_build_and_materialize_missing_files_fail_loudly(workspace):
    cfg = load_config(E1, [*workspace["overrides"], "data.per_task_split=2"])

    with pytest.raises(FileNotFoundError, match="t3-sample"):
        materialize_sample(cfg)

    raw_id = workspace["root"] / "raw" / "timeomni" / "timeomni1_id_test.json"
    raw_id.unlink()
    with pytest.raises(FileNotFoundError, match=r"download_timeomni\.sh"):
        build_sample(cfg)


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        ([], "empty"),
        (["malformed_key_without_colon"], "expected <split>:<question_id>"),
        (["test:0_causality_discovery_test"], "unknown split"),
        (["id:0_causality_discovery_test", "id:0_causality_discovery_test"], "duplicate"),
        (["id:0_causality_discovery_test"], r"no sample IDs found for split\(s\) \['ood'\]"),
    ],
)
def test_materialize_rejects_bad_id_lists(workspace, lines, match):
    cfg = load_config(E1, [*workspace["overrides"], "data.per_task_split=2"])
    ids_file = sample_ids_path(cfg)
    ids_file.parent.mkdir(parents=True, exist_ok=True)
    ids_file.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    with pytest.raises(ConfigError, match=match):
        materialize_sample(cfg)
    for split in ("id", "ood"):
        assert not source_question_path(cfg, split).exists()


def test_materialize_no_partial_outputs_when_second_split_invalid(workspace):
    cfg = load_config(E1, [*workspace["overrides"], "data.per_task_split=2"])
    written = build_sample(cfg)
    ids_file = sample_ids_path(cfg)
    valid_lines = read_ids(ids_file)
    for path in written:
        path.unlink()

    # Case 1: valid ID split, unknown question_id in OOD split → neither split written.
    bad_missing = [*valid_lines[:-1], "ood:does_not_exist"]
    ids_file.write_text("".join(f"{line}\n" for line in bad_missing), encoding="utf-8")
    with pytest.raises(ConfigError, match="not found in official test set"):
        materialize_sample(cfg)
    for split in ("id", "ood"):
        assert not source_question_path(cfg, split).exists()

    # Case 2: valid ID split, unbalanced OOD task counts (3 + 1 instead of 2 + 2) → neither written.
    id_lines = [line for line in valid_lines if line.startswith("id:")]
    unbalanced_ood = [
        "ood:0_scenario_understanding_test",
        "ood:1_scenario_understanding_test",
        "ood:2_scenario_understanding_test",
        "ood:0_causality_discovery_test",
        "ood:0_event_aware_forecasting_test",
        "ood:1_event_aware_forecasting_test",
        "ood:0_decision_making_test",
        "ood:1_decision_making_test",
    ]
    ids_file.write_text(
        "".join(f"{line}\n" for line in [*id_lines, *unbalanced_ood]), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="unbalanced sample counts"):
        materialize_sample(cfg)
    for split in ("id", "ood"):
        assert not source_question_path(cfg, split).exists()


def test_build_sample_preserves_matching_id_list_and_refuses_different_overwrite(
    workspace, monkeypatch
):
    cfg = load_config(E1, [*workspace["overrides"], "data.per_task_split=2"])
    build_sample(cfg)
    ids_file = sample_ids_path(cfg)
    original_bytes = ids_file.read_bytes()

    # Identical re-run preserves the existing ID list without calling write_ids.
    def _forbid_write(*_args, **_kwargs):
        raise AssertionError("write_ids must not be called when existing IDs match")

    monkeypatch.setattr("timeomni_t3.shared.sampler.write_ids", _forbid_write)
    build_sample(cfg)
    assert ids_file.read_bytes() == original_bytes

    # If the existing ID list differs, refuse to overwrite and point to --rebuild.
    different_lines = [*read_ids(ids_file)[:-1], "ood:999_decision_making_test"]
    different_text = "".join(f"{line}\n" for line in different_lines)
    ids_file.write_text(different_text, encoding="utf-8")
    with pytest.raises(ConfigError, match="--rebuild"):
        build_sample(cfg)
    assert ids_file.read_text(encoding="utf-8") == different_text


def test_committed_shared_id_list_is_valid_and_balanced():
    ids_file = Path("data/splits/timeomni_stratified75_seed42.txt")
    assert ids_file.is_file()

    raw_keys = read_ids(ids_file)
    pairs = [parse_key(line) for line in raw_keys]
    assert len(pairs) == 600
    assert len(set(pairs)) == 600
    assert [format_key(split, qid) for split, qid in pairs] == raw_keys

    split_counts = Counter(split for split, _ in pairs)
    assert split_counts == dict.fromkeys(OFFICIAL_SPLITS, 300)

    cell_counts: Counter[tuple[str, str]] = Counter()
    for split, qid in pairs:
        matched_tasks = [task for task in TASKS if qid.endswith(f"_{task}_test")]
        assert len(matched_tasks) == 1, f"unexpected question_id format: {qid!r}"
        cell_counts[(split, matched_tasks[0])] += 1

    for split in OFFICIAL_SPLITS:
        for task in TASKS:
            assert cell_counts[(split, task)] == 75
