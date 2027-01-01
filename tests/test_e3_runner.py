"""Synthetic tests for P3-04 E3 execution plan, batch-size matching, resume, and provenance."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
from test_remove_context import (
    CAUSALITY,
    CHOICE_SYSTEM,
    DECISION,
    FORECAST_BOTH,
    FORECAST_SYSTEM,
    SCENARIO,
)

from timeomni_t3.common.ids import write_ids
from timeomni_t3.common.paths import (
    condition_question_path,
    official_question_path,
    run_path,
    sample_ids_path,
    source_question_path,
)
from timeomni_t3.common.records import file_sha256, write_jsonl, write_questions
from timeomni_t3.common.schema import MODELS, TASKS, Prediction, Question, RunSettings
from timeomni_t3.common.upstream import DECODING, RUN_FILE, SCORES_FILE, run_settings
from timeomni_t3.erfaneh import e3_runner
from timeomni_t3.erfaneh.e3_runner import (
    E0_MATCHED_BATCH_SIZES,
    E3_RUN_PLAN,
    EXPECTED_UPSTREAM_COMMIT,
    RECOMMENDED_EXECUTION_ORDER,
    REQUIRED_E0_RUN_DIRNAMES,
    E3RunSpec,
    E3ValidationError,
    build_infer_command,
    build_score_command,
    canonical_questions_sha256,
    check_resume_safety,
    expected_batch_size,
    expected_upstream_order,
    format_shell_command,
    load_e0_baseline_run,
    load_e3_config,
    main,
    spec_by_id,
    validate_e3_question_set,
    verify_against_e0_settings,
    verify_all_e0_baselines_present,
    verify_completed_run,
)
from timeomni_t3.erfaneh.remove_context import transform


def _synthetic_questions(per_task: int = 2) -> list[Question]:
    templates = (
        ("scenario_understanding", SCENARIO, "C", "Environmental and Climate Data", CHOICE_SYSTEM),
        ("causality_discovery", CAUSALITY, "B", "Hydrology", CHOICE_SYSTEM),
        (
            "event_aware_forecasting",
            FORECAST_BOTH,
            "[19.0, 27.0]",
            "taxi_dropoffs",
            FORECAST_SYSTEM,
        ),
        ("decision_making", DECISION, "B", "energy_battery_arbitrage", CHOICE_SYSTEM),
    )
    rows: list[Question] = []
    for task, problem, gold, domain, system in templates:
        for i in range(1, per_task + 1):
            rows.append(
                Question(
                    question_id=f"{i}_{task}_test",
                    problem=problem,
                    response=gold,
                    task_type=task,
                    domain=domain,
                    system=system,
                )
            )
    return rows


def _make_e0_run(spec: E3RunSpec, *, batch_size: int | None = None, **updates: Any) -> RunSettings:
    bs = spec.batch_size if batch_size is None else batch_size
    base: dict[str, Any] = {
        "experiment": "E0_reproduction",
        "person": "nioosha",
        "extension": "reproduction",
        "condition": "original",
        "level": "na",
        "seed": 42,
        "benchmark": "timeomni",
        "split": spec.split,
        "model": spec.model,
        "model_id": MODELS[spec.model],
        "question_file": f"data/raw/timeomni/timeomni1_{spec.split}_test.json",
        "question_sha256": "a" * 64,
        "n_questions": 1606 if spec.split == "id" else 2448,
        "prefill": False,
        "upstream_commit": EXPECTED_UPSTREAM_COMMIT,
        "inference": {
            "max_model_len": 16384,
            "batch_size": bs,
            "dtype": "auto",
            "gpu_memory_utilization": 0.9,
            "parallel_size": 1,
            "proc_total": 1,
            "language_model_only": False,
        },
        "decoding": {**DECODING, "max_tokens": 16384},
        "runtime_min": 120.0,
    }
    base.update(updates)
    return RunSettings.model_validate(base)


def _setup_synthetic_workspace(tmp_path: Path, *, per_task: int = 2) -> dict[str, Path]:
    raw_dir = tmp_path / "raw"
    q_dir = tmp_path / "questions"
    splits_dir = tmp_path / "splits"
    out_dir = tmp_path / "outputs"
    e0_dir = out_dir / "E0_reproduction"

    id_qs = _synthetic_questions(per_task=per_task)
    ood_qs = _synthetic_questions(per_task=per_task)

    ids: list[str] = []
    for split, qs in (("id", id_qs), ("ood", ood_qs)):
        cfg_half = load_e3_config(
            spec_by_id(f"timeomni_{split}_half"),
            raw_dir=raw_dir,
            question_dir=q_dir,
            splits_dir=splits_dir,
            output_dir=out_dir,
            extra_overrides=[f"data.per_task_split={per_task}"],
        )
        write_questions(official_question_path(cfg_half, split), qs)
        write_questions(source_question_path(cfg_half, split), qs)
        ids.extend(f"{split}:{q.question_id}" for q in qs)

        for level in ("half", "all"):
            cfg_lvl = load_e3_config(
                spec_by_id(f"timeomni_{split}_{level}"),
                raw_dir=raw_dir,
                question_dir=q_dir,
                splits_dir=splits_dir,
                output_dir=out_dir,
                extra_overrides=[f"data.per_task_split={per_task}"],
            )
            mod, drops = transform(qs, level=level, seed=42, cfg=cfg_lvl)
            assert not drops
            write_questions(condition_question_path(cfg_lvl, split), mod)

    cfg_ids = load_e3_config(
        spec_by_id("timeomni_id_half"),
        raw_dir=raw_dir,
        question_dir=q_dir,
        splits_dir=splits_dir,
        output_dir=out_dir,
        extra_overrides=[f"data.per_task_split={per_task}"],
    )
    write_ids(sample_ids_path(cfg_ids), ids)

    # Create matching synthetic E0 baseline folders with run.json, outputs0.json, scores.json.
    for (model, split), bs in E0_MATCHED_BATCH_SIZES.items():
        spec = E3RunSpec(f"{model}_{split}", model, split, "half", bs)
        e0_run_dir = e0_dir / REQUIRED_E0_RUN_DIRNAMES[(model, split)]
        e0_run_dir.mkdir(parents=True, exist_ok=True)
        (e0_run_dir / RUN_FILE).write_text(
            _make_e0_run(spec, batch_size=bs).model_dump_json(indent=2), encoding="utf-8"
        )
        (e0_run_dir / "outputs0.json").write_text("", encoding="utf-8")
        (e0_run_dir / SCORES_FILE).write_text("[]", encoding="utf-8")

    return {
        "raw_dir": raw_dir,
        "question_dir": q_dir,
        "splits_dir": splits_dir,
        "output_dir": out_dir,
        "e0_dir": e0_dir,
    }


def _materialize_run(
    ws: dict[str, Path],
    spec: E3RunSpec,
    *,
    per_task: int = 2,
    n_written: int | None = None,
    write_scores: bool = False,
    runtime_min: float = 12.5,
) -> Path:
    cfg = load_e3_config(
        spec,
        raw_dir=ws["raw_dir"],
        question_dir=ws["question_dir"],
        splits_dir=ws["splits_dir"],
        output_dir=ws["output_dir"],
        extra_overrides=[f"data.per_task_split={per_task}"],
    )
    qfile = condition_question_path(cfg, spec.split)
    qs = expected_upstream_order(read_questions := e3_runner.read_questions(qfile))
    _ = read_questions
    count = len(qs) if n_written is None else n_written

    rdir = run_path(cfg, spec.split, spec.model)
    rdir.mkdir(parents=True, exist_ok=True)
    rs = run_settings(cfg, split=spec.split, model=spec.model, question_file=qfile, prefill=False)
    rs = rs.model_copy(
        update={"upstream_commit": EXPECTED_UPSTREAM_COMMIT, "runtime_min": runtime_min}
    )
    (rdir / RUN_FILE).write_text(rs.model_dump_json(indent=2), encoding="utf-8")

    preds = [
        Prediction(
            question_id=q.question_id,
            problem=q.problem,
            pred_rat=f"<think>ok</think><answer>{q.response}</answer>",
            response=q.response,
            task_type=q.task_type,
            domain=q.domain,
            system=q.system,
        )
        for q in qs[:count]
    ]
    if count > 0:
        write_jsonl(rdir / "outputs0.json", preds)

    if write_scores:
        summary: dict[str, dict[str, Any]] = {}
        scored_items: list[dict[str, Any]] = []
        by_task: dict[str, list[float]] = {t: [] for t in TASKS}
        for p in preds:
            reward = 0.0 if p.task_type == "event_aware_forecasting" else 1.0
            by_task[p.task_type].append(reward)
            scored_items.append({**p.model_dump(mode="json"), "reward": reward, "is_valid": True})
        for t, rewards in by_task.items():
            mean_r = sum(rewards) / len(rewards) if rewards else 0.0
            summary[t] = {
                "overall_score": mean_r,
                "success_rate": 1.0 if rewards else 0.0,
                "valid_score": mean_r,
                "total_samples": len(rewards),
                "valid_samples": len(rewards),
            }
        summary["overall"] = {
            "overall_score": 0.75,
            "success_rate": 1.0,
            "valid_score": 0.75,
            "total_samples": len(preds),
            "valid_samples": len(preds),
        }
        (rdir / SCORES_FILE).write_text(json.dumps([summary, *scored_items]), encoding="utf-8")
    return rdir


# ---------------------------------------------------------------- Plan & batch-size matching


def test_eight_run_plan_and_batch_size_contract():
    assert len(E3_RUN_PLAN) == 8
    assert set(RECOMMENDED_EXECUTION_ORDER) == {s.run_id for s in E3_RUN_PLAN}
    seen_tuples = {(s.model, s.split, s.level) for s in E3_RUN_PLAN}
    assert len(seen_tuples) == 8
    assert expected_batch_size("timeomni-1-7b", "id") == 8
    assert expected_batch_size("timeomni-1-7b", "ood") == 32
    assert expected_batch_size("qwen2.5-7b-instruct", "id") == 32
    assert expected_batch_size("qwen2.5-7b-instruct", "ood") == 32

    for spec in E3_RUN_PLAN:
        assert spec_by_id(spec.run_id) == spec
        assert spec.batch_size == E0_MATCHED_BATCH_SIZES[(spec.model, spec.split)]
        assert spec.seed == 42
        cfg = load_e3_config(spec)
        assert verify_against_e0_settings(cfg, spec, e0_run=_make_e0_run(spec)) == []
        assert run_path(cfg, spec.split, spec.model).name == spec.expected_run_dirname

    with pytest.raises(E3ValidationError, match="unknown E3 run_id"):
        spec_by_id("unknown_run")
    with pytest.raises(E3ValidationError, match="no E0 batch-size entry"):
        expected_batch_size("unknown-model", "id")


def test_batch_size_and_setting_mismatch_rejected_unless_approved(tmp_path):
    spec = spec_by_id("timeomni_id_half")
    bad_cfg = load_e3_config(spec, extra_overrides=["inference.batch_size=32"])
    with pytest.raises(E3ValidationError, match=r"inference\.batch_size"):
        verify_against_e0_settings(bad_cfg, spec, e0_run=_make_e0_run(spec))

    # Empty approval reason still fails.
    with pytest.raises(E3ValidationError, match=r"inference\.batch_size"):
        verify_against_e0_settings(
            bad_cfg,
            spec,
            e0_run=_make_e0_run(spec),
            approved_overrides={"inference.batch_size": "   "},
        )

    # Explicitly documented override reason is allowed and audited.
    notes = verify_against_e0_settings(
        bad_cfg,
        spec,
        e0_run=_make_e0_run(spec),
        approved_overrides={"inference.batch_size": "team-approved ablation test"},
    )
    assert len(notes) == 2  # checked against both locked table and E0 run.json
    assert "team-approved ablation test" in notes[0]

    # Smoke-test limit and config-scope deviations are rejected.
    lim_cfg = load_e3_config(spec, extra_overrides=["inference.limit=20"])
    with pytest.raises(E3ValidationError, match=r"inference\.limit"):
        verify_against_e0_settings(lim_cfg, spec)

    wrong_tasks = load_e3_config(spec, extra_overrides=["data.tasks=[scenario_understanding]"])
    with pytest.raises(E3ValidationError, match=r"data\.tasks"):
        verify_against_e0_settings(wrong_tasks, spec)

    bad_spec = E3RunSpec("bad_bs", "timeomni-1-7b", "id", "half", 32)
    with pytest.raises(E3ValidationError, match=r"spec\.batch_size"):
        verify_against_e0_settings(load_e3_config(spec), bad_spec)

    # Mismatched E0 decoding / max_model_len / prefill / upstream_commit / model / split rejected.
    cfg = load_e3_config(spec)
    with pytest.raises(E3ValidationError, match=r"decoding\.temperature"):
        verify_against_e0_settings(
            cfg,
            spec,
            e0_run=_make_e0_run(
                spec, decoding={**DECODING, "temperature": 0.5, "max_tokens": 16384}
            ),
        )
    with pytest.raises(E3ValidationError, match="prefill"):
        verify_against_e0_settings(cfg, spec, e0_run=_make_e0_run(spec, prefill=True))
    with pytest.raises(E3ValidationError, match="upstream_commit"):
        verify_against_e0_settings(cfg, spec, e0_run=_make_e0_run(spec, upstream_commit="deadbeef"))
    with pytest.raises(E3ValidationError, match="e0_run mismatch"):
        verify_against_e0_settings(cfg, spec, e0_run=_make_e0_run(spec_by_id("timeomni_ood_half")))
    with pytest.raises(E3ValidationError, match="not an E0 reproduction run"):
        verify_against_e0_settings(
            cfg,
            spec,
            e0_run=_make_e0_run(spec, extension="A", condition="no_context", level="half"),
        )
    with pytest.raises(E3ValidationError, match="failed to load E3 config"):
        load_e3_config(spec, config_path=tmp_path / "missing.yaml")
    with pytest.raises(E3ValidationError, match="failed to load E0 baseline run"):
        load_e0_baseline_run(spec, e0_dir=tmp_path / "missing_e0")


def test_command_builders_emit_exact_single_split_single_model_commands():
    for spec in E3_RUN_PLAN:
        infer_argv = build_infer_command(
            spec, output_dir="/content/drive/MyDrive/out", cache_dir="/content/hf"
        )
        score_argv = build_score_command(
            spec, output_dir="/content/drive/MyDrive/out", no_append=True
        )
        infer_str = format_shell_command(infer_argv)
        score_str = format_shell_command(score_argv)
        assert infer_argv[0] == "t3-infer"
        assert score_argv[0] == "t3-score"
        assert f"model.names=[{spec.model}]" in infer_str
        assert f"data.splits=[{spec.split}]" in infer_str
        assert f"condition.level={spec.level}" in infer_str
        assert f"inference.batch_size={spec.batch_size}" in infer_str
        assert "inference.limit=0" in infer_str
        assert "--no-append" in score_argv
        assert f"inference.batch_size={spec.batch_size}" in score_str


# ---------------------------------------------------------------- Upstream shuffle order


def test_expected_upstream_order_matches_global_random_seed_42():
    qs = _synthetic_questions(per_task=4)
    isolated = expected_upstream_order(qs)
    ref = list(qs)
    random.seed(42)
    random.shuffle(ref)
    assert [q.question_id for q in isolated] == [q.question_id for q in ref]


# ---------------------------------------------------------------- Question integrity


def test_validate_e3_question_set_passes_and_detects_corruption(tmp_path):
    ws = _setup_synthetic_workspace(tmp_path, per_task=2)
    spec = spec_by_id("timeomni_id_half")
    cfg = load_e3_config(
        spec,
        raw_dir=ws["raw_dir"],
        question_dir=ws["question_dir"],
        splits_dir=ws["splits_dir"],
        output_dir=ws["output_dir"],
        extra_overrides=["data.per_task_split=2"],
    )
    e3_path = condition_question_path(cfg, "id")
    rep = validate_e3_question_set(
        cfg,
        spec,
        expected_official_sha256=file_sha256(official_question_path(cfg, "id")),
        expected_sample_sha256=file_sha256(source_question_path(cfg, "id")),
        expected_question_sha256=file_sha256(e3_path),
        expected_split_list_sha256=file_sha256(sample_ids_path(cfg)),
        expected_per_task=2,
    )
    assert rep.n_questions == 8
    assert rep.post_transform_parser_issues == 0
    assert rep.question_sha256 == rep.canonical_sha256
    assert rep.canonical_sha256 == canonical_questions_sha256(e3_runner.read_questions(e3_path))

    # Wrong official / split / sample / question SHA-256 fail clearly.
    with pytest.raises(E3ValidationError, match="official id SHA-256 mismatch"):
        validate_e3_question_set(cfg, spec, expected_official_sha256="0" * 64, expected_per_task=2)
    with pytest.raises(E3ValidationError, match="split list SHA-256 mismatch"):
        validate_e3_question_set(
            cfg, spec, expected_split_list_sha256="0" * 64, expected_per_task=2
        )
    with pytest.raises(E3ValidationError, match="SHA-256"):
        validate_e3_question_set(cfg, spec, expected_sample_sha256="0" * 64, expected_per_task=2)
    with pytest.raises(E3ValidationError, match="SHA-256"):
        validate_e3_question_set(cfg, spec, expected_question_sha256="0" * 64, expected_per_task=2)

    # Missing file and bad expected count fail clearly.
    with pytest.raises(E3ValidationError, match="expected 12 IDs"):
        validate_e3_question_set(cfg, spec, expected_per_task=3)

    # Mutating a transformed question (gold answer or problem) fails clearly.
    mod_qs = e3_runner.read_questions(e3_path)
    tampered = [mod_qs[0].model_copy(update={"response": "A"}), *mod_qs[1:]]
    write_questions(e3_path, tampered)
    with pytest.raises(E3ValidationError, match="differ from deterministic transform output"):
        validate_e3_question_set(cfg, spec, expected_per_task=2)

    # Missing E3 question file fails clearly.
    e3_path.unlink()
    with pytest.raises(E3ValidationError, match="E3 transformed question file not found"):
        validate_e3_question_set(cfg, spec, expected_per_task=2)


# ---------------------------------------------------------------- Resume & completeness guards


def test_resume_guard_fresh_aligned_partial_batch_complete_and_failure_modes(tmp_path):
    # Use per_task=4 (16 questions total) so bs=8 has an exact aligned boundary at 8
    # and unsafe partial-batch checkpoints at e.g. 3 or 11.
    ws = _setup_synthetic_workspace(tmp_path, per_task=4)
    spec = spec_by_id("timeomni_id_half")  # batch_size=8
    cfg = load_e3_config(
        spec,
        raw_dir=ws["raw_dir"],
        question_dir=ws["question_dir"],
        splits_dir=ws["splits_dir"],
        output_dir=ws["output_dir"],
        extra_overrides=["data.per_task_split=4"],
    )
    e0_run = load_e0_baseline_run(spec, e0_dir=ws["e0_dir"])

    # 1. Fresh run directory (does not exist yet)
    rep_fresh = check_resume_safety(cfg, spec, e0_run=e0_run)
    assert rep_fresh.status == "fresh" and rep_fresh.completed == 0 and rep_fresh.expected == 16

    # 2a. Aligned completed-batch checkpoint (8/16 with bs=8, 8 % 8 == 0) -> safe resumable
    rdir = _materialize_run(ws, spec, per_task=4, n_written=8, write_scores=False)
    rep_part = check_resume_safety(cfg, spec, e0_run=e0_run)
    assert rep_part.status == "resumable" and rep_part.completed == 8
    assert rep_part.outputs_sha256 is not None

    # Incomplete run fails verify_completed_run
    with pytest.raises(E3ValidationError, match="run is incomplete"):
        verify_completed_run(cfg, spec, e0_run=e0_run)

    # 2b. Unsafe partial-batch checkpoint (11/16 with bs=8, 11 % 8 == 3 != 0):
    #     must fail explicitly WITHOUT modifying or deleting outputs0.json.
    rdir = _materialize_run(ws, spec, per_task=4, n_written=11, write_scores=False)
    out_file = rdir / "outputs0.json"
    before_bytes = out_file.read_bytes()
    with pytest.raises(E3ValidationError, match="unsafe partial-batch checkpoint"):
        check_resume_safety(cfg, spec, e0_run=e0_run)
    assert out_file.is_file() and out_file.read_bytes() == before_bytes

    # 2c. Complete run whose total is NOT a multiple of batch_size (e.g. 16/16 with bs=32,
    #     mirroring 300/300 with bs=32) is accepted as complete.
    spec_bs32 = spec_by_id("qwen_ood_half")
    cfg_bs32 = load_e3_config(
        spec_bs32,
        raw_dir=ws["raw_dir"],
        question_dir=ws["question_dir"],
        splits_dir=ws["splits_dir"],
        output_dir=ws["output_dir"],
        extra_overrides=["data.per_task_split=4"],
    )
    e0_bs32 = load_e0_baseline_run(spec_bs32, e0_dir=ws["e0_dir"])
    _materialize_run(ws, spec_bs32, per_task=4, n_written=16, write_scores=False)
    rep_complete_non_mult = check_resume_safety(cfg_bs32, spec_bs32, e0_run=e0_bs32)
    assert rep_complete_non_mult.status == "complete" and rep_complete_non_mult.completed == 16

    # Restore valid aligned 8-line file for remaining corruption tests.
    rdir = _materialize_run(ws, spec, per_task=4, n_written=8, write_scores=False)
    out_file = rdir / "outputs0.json"
    saved_valid = out_file.read_text(encoding="utf-8")

    # 3. Malformed trailing JSON line (e.g., mid-write disconnect) -> rejected
    out_file.write_text(saved_valid + '{"truncated":', encoding="utf-8")
    with pytest.raises(E3ValidationError, match="malformed JSON line"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    # 4. Blank line corrupting line-count resume -> rejected
    out_file.write_text(saved_valid + "\n\n", encoding="utf-8")
    with pytest.raises(E3ValidationError, match="blank line"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    # 5. Wrong order / swapped lines -> rejected
    lines = saved_valid.splitlines()
    out_file.write_text("\n".join([lines[1], lines[0], *lines[2:]]) + "\n", encoding="utf-8")
    with pytest.raises(E3ValidationError, match="does not match expected shuffled question"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    # 6. Orphan outputs0.json without run.json (Issue #38 bug) -> rejected
    out_file.write_text(saved_valid, encoding="utf-8")
    saved_run_json = (rdir / RUN_FILE).read_text(encoding="utf-8")
    (rdir / RUN_FILE).unlink()
    with pytest.raises(E3ValidationError, match=r"without run\.json"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    # 7. Mismatched batch_size inside run.json -> rejected
    (rdir / RUN_FILE).write_text(
        saved_run_json.replace('"batch_size": 8', '"batch_size": 32'), encoding="utf-8"
    )
    with pytest.raises(E3ValidationError, match=r"run\.json metadata mismatch"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    # 8. Unreadable run.json, non-dict JSONL line, invalid Prediction schema, excess lines
    (rdir / RUN_FILE).write_text("{bad json", encoding="utf-8")
    with pytest.raises(E3ValidationError, match=r"unreadable run\.json"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    (rdir / RUN_FILE).write_text(saved_run_json, encoding="utf-8")
    out_file.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(E3ValidationError, match="expected JSON object"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    out_file.write_text('{"question_id": "x"}\n', encoding="utf-8")
    with pytest.raises(E3ValidationError, match="invalid Prediction record"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    out_file.write_text("\n".join([lines[0]] * 17) + "\n", encoding="utf-8")
    with pytest.raises(E3ValidationError, match="exceeding expected"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    # 9. run.json exists without outputs0.json yet -> resumable with 0 completed
    out_file.unlink()
    rep_zero = check_resume_safety(cfg, spec, e0_run=e0_run)
    assert (
        rep_zero.status == "resumable"
        and rep_zero.completed == 0
        and rep_zero.outputs_sha256 is None
    )


def test_verify_all_e0_baselines_present_checks_all_four_folders_and_files(tmp_path):
    ws = _setup_synthetic_workspace(tmp_path, per_task=2)
    loaded = verify_all_e0_baselines_present(ws["e0_dir"])
    assert set(loaded) == set(REQUIRED_E0_RUN_DIRNAMES)

    # Missing scores.json in one E0 folder must fail explicitly.
    qwen_ood_scores = (
        ws["e0_dir"] / REQUIRED_E0_RUN_DIRNAMES[("qwen2.5-7b-instruct", "ood")] / SCORES_FILE
    )
    qwen_ood_scores.unlink()
    with pytest.raises(E3ValidationError, match="missing required E0 baseline"):
        verify_all_e0_baselines_present(ws["e0_dir"])

    # Missing E0 root fails explicitly.
    with pytest.raises(E3ValidationError, match="E0 baseline root directory not found"):
        verify_all_e0_baselines_present(tmp_path / "no_such_e0_dir")


def test_uninitialized_submodule_and_cross_platform_question_file_provenance(tmp_path, monkeypatch):
    """Simulate CI (actions/checkout@v4 without submodules) where upstream_commit() walks up
    to the parent repo HEAD instead of returning the submodule SHA."""
    ws = _setup_synthetic_workspace(tmp_path, per_task=2)
    spec = spec_by_id("timeomni_id_half")
    empty_upstream = tmp_path / "empty_submodule"
    empty_upstream.mkdir()
    cfg = load_e3_config(
        spec,
        raw_dir=ws["raw_dir"],
        question_dir=ws["question_dir"],
        splits_dir=ws["splits_dir"],
        output_dir=ws["output_dir"],
        extra_overrides=[
            "data.per_task_split=2",
            f"upstream.dir={empty_upstream.as_posix()}",
        ],
    )
    e0_run = load_e0_baseline_run(spec, e0_dir=ws["e0_dir"])
    rdir = _materialize_run(ws, spec, per_task=2, n_written=8, write_scores=True)

    # Simulate upstream.upstream_commit returning the parent repo SHA when submodule is empty.
    from timeomni_t3.common import upstream as upstream_mod

    parent_sha = "50398a4ca8b0d6a3573ff7b111ffb012e72e70e5"
    monkeypatch.setattr(upstream_mod, "upstream_commit", lambda _cfg: parent_sha)
    monkeypatch.setattr(e3_runner, "upstream_commit", lambda _cfg: parent_sha)

    # 1. With uninitialized submodule (no .git inside), valid run.json (b0f8aca...) still passes.
    rep = verify_completed_run(cfg, spec, require_scores=True, e0_run=e0_run)
    assert rep.n_questions == 8 and rep.batch_size == 8

    # 2. Cross-platform Windows backslash question_file in run.json still verifies cleanly.
    run_json = rdir / RUN_FILE
    saved_run = run_json.read_text(encoding="utf-8")
    obj = json.loads(saved_run)
    obj["question_file"] = r"data\questions\\" + Path(obj["question_file"]).name
    run_json.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    rep_win = verify_completed_run(cfg, spec, require_scores=True, e0_run=e0_run)
    assert rep_win.n_questions == 8

    # 3. Wrong upstream_commit in run.json is STILL rejected even when submodule is uninitialized.
    obj_bad = json.loads(saved_run)
    obj_bad["upstream_commit"] = parent_sha
    run_json.write_text(json.dumps(obj_bad, indent=2), encoding="utf-8")
    with pytest.raises(E3ValidationError, match="upstream_commit"):
        check_resume_safety(cfg, spec, e0_run=e0_run)

    # 4. Initialized submodule (.git exists) at a wrong commit is rejected.
    run_json.write_text(saved_run, encoding="utf-8")
    (empty_upstream / ".git").write_text("gitdir: ../.git/modules/fake\n", encoding="utf-8")
    with pytest.raises(E3ValidationError, match="checked-out upstream submodule commit"):
        check_resume_safety(cfg, spec, e0_run=e0_run)


def test_verify_completed_run_catches_stale_scores_and_passes_when_valid(tmp_path):
    ws = _setup_synthetic_workspace(tmp_path, per_task=2)
    spec = spec_by_id("qwen_ood_all")
    cfg = load_e3_config(
        spec,
        raw_dir=ws["raw_dir"],
        question_dir=ws["question_dir"],
        splits_dir=ws["splits_dir"],
        output_dir=ws["output_dir"],
        extra_overrides=["data.per_task_split=2"],
    )
    e0_run = load_e0_baseline_run(spec, e0_dir=ws["e0_dir"])
    rdir = _materialize_run(ws, spec, per_task=2, n_written=8, write_scores=True)

    rep = verify_completed_run(cfg, spec, require_scores=True, e0_run=e0_run)
    assert rep.batch_size == 32
    assert rep.n_questions == 8
    assert rep.scores_sha256 is not None
    assert rep.valid_by_task == dict.fromkeys(TASKS, 2)
    assert rep.empty_by_task == dict.fromkeys(TASKS, 0)

    # Stale scores.json (pred_rat changed vs outputs0.json) -> rejected (Issue #38 guard)
    scores_path = rdir / SCORES_FILE
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    saved_scores = json.dumps(data)
    data[1]["pred_rat"] = "<think>stale</think><answer>Z</answer>"
    scores_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(E3ValidationError, match=r"stale/mismatched scores\.json"):
        verify_completed_run(cfg, spec, require_scores=True, e0_run=e0_run)

    # Wrong item count in scores.json -> rejected
    bad_len = json.loads(saved_scores)
    scores_path.write_text(json.dumps(bad_len[:-1]), encoding="utf-8")
    with pytest.raises(E3ValidationError, match=r"scores\.json has 7 item"):
        verify_completed_run(cfg, spec, require_scores=True, e0_run=e0_run)

    # Wrong summary count -> rejected
    bad_sum = json.loads(saved_scores)
    bad_sum[0]["scenario_understanding"]["valid_samples"] = 1
    scores_path.write_text(json.dumps(bad_sum), encoding="utf-8")
    with pytest.raises(E3ValidationError, match="summary mismatch"):
        verify_completed_run(cfg, spec, require_scores=True, e0_run=e0_run)

    # Missing scores.json when required -> rejected
    scores_path.unlink()
    with pytest.raises(E3ValidationError, match=r"scores\.json not found"):
        verify_completed_run(cfg, spec, require_scores=True, e0_run=e0_run)
    # Without require_scores, completed inference still verifies cleanly.
    rep_no_scores = verify_completed_run(cfg, spec, require_scores=False, e0_run=e0_run)
    assert rep_no_scores.scores_sha256 is None


# ---------------------------------------------------------------- CLI entry points


def test_cli_commands_preflight_check_resume_verify_run_and_verify_all(
    tmp_path, monkeypatch, capsys
):
    rc = main(["commands", "--recommended-order", "--output-dir", str(tmp_path / "out")])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("t3-infer") == 8
    assert out.count("t3-score") == 8
    assert "--no-append" in out

    ws = _setup_synthetic_workspace(tmp_path, per_task=2)
    # Synthetic E3 config with per_task_split=2 so CLI subcommands run end-to-end.
    syn_cfg = tmp_path / "e3_syn.yaml"
    syn_cfg.write_text(
        Path("configs/e3_no_context.yaml")
        .read_text(encoding="utf-8")
        .replace("per_task_split: 75", "per_task_split: 2"),
        encoding="utf-8",
    )

    # Patch expected SHA-256 constants and expected_per_task to match the synthetic workspace.
    off_shas = {
        sp: file_sha256(ws["raw_dir"] / "timeomni" / f"timeomni1_{sp}_test.json")
        for sp in ("id", "ood")
    }
    smp_shas = {
        sp: file_sha256(ws["question_dir"] / f"timeomni_{sp}_stratified2_seed42.json")
        for sp in ("id", "ood")
    }
    e3_shas = {
        (sp, lv): file_sha256(
            ws["question_dir"] / f"timeomni_{sp}_stratified2_seed42__no_context_{lv}_s42.json"
        )
        for sp in ("id", "ood")
        for lv in ("half", "all")
    }
    split_sha = file_sha256(ws["splits_dir"] / "timeomni_stratified2_seed42.txt")
    monkeypatch.setattr(e3_runner, "OFFICIAL_SHA256", off_shas)
    monkeypatch.setattr(e3_runner, "EXPECTED_SAMPLE_SHA256", smp_shas)
    monkeypatch.setattr(e3_runner, "EXPECTED_E3_QUESTION_SHA256", e3_shas)
    monkeypatch.setattr(e3_runner, "EXPECTED_SPLIT_LIST_SHA256", split_sha)
    orig_validate = e3_runner.validate_e3_question_set

    def _validate_2(*args: Any, **kwargs: Any) -> Any:
        kwargs["expected_per_task"] = 2
        return orig_validate(*args, **kwargs)

    monkeypatch.setattr(e3_runner, "validate_e3_question_set", _validate_2)

    common_args = [
        "--config",
        str(syn_cfg),
        "--output-dir",
        str(ws["output_dir"]),
        "--raw-dir",
        str(ws["raw_dir"]),
        "--question-dir",
        str(ws["question_dir"]),
        "--splits-dir",
        str(ws["splits_dir"]),
        "--e0-dir",
        str(ws["e0_dir"]),
    ]

    assert main(["preflight", *common_args]) == 0
    preflight_json = json.loads(capsys.readouterr().out)
    assert preflight_json["status"] == "ok" and len(preflight_json["question_sets"]) == 4

    assert main(["check-resume", "--run-id", "timeomni_id_half", *common_args]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "fresh"

    for spec in E3_RUN_PLAN:
        _materialize_run(ws, spec, per_task=2, n_written=8, write_scores=True)

    assert (
        main(["verify-run", "--run-id", "timeomni_id_half", "--require-scores", *common_args]) == 0
    )
    ver_one = json.loads(capsys.readouterr().out)
    assert ver_one["batch_size"] == 8 and ver_one["n_questions"] == 8

    assert main(["verify-all", "--require-scores", *common_args]) == 0
    ver_all = json.loads(capsys.readouterr().out)
    assert ver_all["status"] == "ok" and ver_all["total_runs"] == 8

    rc_err = main(
        [
            "verify-run",
            "--run-id",
            "timeomni_id_half",
            "--config",
            str(syn_cfg),
            "--output-dir",
            str(tmp_path / "empty_out"),
            "--question-dir",
            str(ws["question_dir"]),
        ]
    )
    assert rc_err == 1
    assert "E3 validation error" in capsys.readouterr().err


# ---------------------------------------------------------------- Notebook hygiene & contract


def test_colab_notebook_structure_stripped_outputs_and_contract():
    nb_path = Path("notebooks/e3_no_context_colab.ipynb")
    assert nb_path.is_file(), "E3 Colab reproducibility notebook must exist"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) >= 12

    full_text = "\n".join("".join(c["source"]) for c in cells)
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == [], "notebook code outputs must be stripped before commit"
            assert cell.get("execution_count") is None, "execution_count must be null before commit"

    # Required reproducibility & hygiene invariants
    assert "NVIDIA L4" in full_text
    assert "vllm==0.35.0" in full_text
    assert "transformers==5.24.1" in full_text
    assert EXPECTED_UPSTREAM_COMMIT in full_text
    assert "download_timeomni.sh" in full_text
    assert "t3-sample" in full_text and "--rebuild" in full_text
    assert "t3-transform" in full_text
    assert "--no-append" in full_text
    assert "check-resume" in full_text
    assert "verify-run" in full_text
    assert "verify-all" in full_text
    assert "results/results.csv" in full_text

    # All 8 E3 run IDs and all 4 required E0 baseline folder names must appear in the notebook
    for spec in E3_RUN_PLAN:
        assert spec.run_id in full_text, f"missing run_id {spec.run_id} in notebook"
    for dirname in REQUIRED_E0_RUN_DIRNAMES.values():
        assert dirname in full_text, f"missing E0 baseline folder check {dirname} in notebook"
    assert "partial-batch" in full_text.lower()
    assert "batch composition" in full_text.lower()

    # No credentials, HF tokens, or local Windows/user paths
    for forbidden in ("hf_", "ghp_", "C:\\Users", "/Users/", "sk-"):
        assert forbidden not in full_text, f"forbidden string {forbidden!r} found in notebook"
