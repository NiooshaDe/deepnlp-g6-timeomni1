"""P3-04 · E3 (Remove the Context) execution plan, provenance checks, and resume guards.

Wraps (without duplicating) the merged E3 transform (:mod:`timeomni_t3.erfaneh.remove_context`)
and shared CLI entry points (``t3-sample``, ``t3-transform``, ``t3-infer``, ``t3-score``) to
enforce the team's Issue #32 / #38 / #39 execution contract before and after Colab L4 GPU runs:

* Exact E0-matched batch sizes per model and split (TimeOmni ID=8, OOD=32; Qwen ID=32, OOD=32).
  Matching E0's ``inference.batch_size`` controls the batch-size hyperparameter, but does **not**
  guarantee identical per-question batch composition between E0 and E3 because E0 runs on the full
  official splits (1,606 ID / 2,448 OOD) whereas E3 runs on the 300-question stratified splits.
* Hard failure if any E3 inference, decoding, or provenance setting differs from the paired E0
  baseline without an explicitly documented override reason.
* Preflight integrity verification of official datasets, committed split list, reconstructed
  sample files, materialized E3 ``half`` / ``all`` question files, and all four E0 baseline
  folders when ``--e0-dir`` is supplied.
* Safe resume verification before calling ``t3-infer``: rejects orphan ``outputs0.json``
  without ``run.json``, malformed/truncated JSONL lines, duplicate IDs, wrong prefix ordering
  under upstream's ``random.seed(42); random.shuffle(test_data)``, partial-batch checkpoints
  (``0 < completed < expected`` with ``completed % batch_size != 0``) that would silently shift
  all subsequent batch boundaries on restart, or question mismatches — without ever silently
  deleting or truncating existing outputs.
* Post-run and post-score completeness verification: confirms ``run.json`` metadata,
  all 300 predictions, fresh ``scores.json`` consistency with ``outputs0.json``, and SHA-256
  digests for archival.

Usage::

    python -m timeomni_t3.erfaneh.e3_runner commands --output-dir outputs --cache-dir .hf
    python -m timeomni_t3.erfaneh.e3_runner preflight
    python -m timeomni_t3.erfaneh.e3_runner check-resume --run-id timeomni_id_half
    python -m timeomni_t3.erfaneh.e3_runner verify-run --run-id timeomni_id_half --require-scores
    python -m timeomni_t3.erfaneh.e3_runner verify-all --require-scores
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shlex
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError

from timeomni_t3.common.config import ConfigError, ExperimentConfig, load_config
from timeomni_t3.common.ids import read_ids
from timeomni_t3.common.paths import (
    condition_question_path,
    official_question_path,
    run_path,
    sample_ids_path,
    source_question_path,
)
from timeomni_t3.common.records import (
    RecordError,
    file_sha256,
    read_questions,
    read_scores,
)
from timeomni_t3.common.schema import (
    MODELS,
    TASKS,
    Prediction,
    Question,
    RunSettings,
)
from timeomni_t3.common.upstream import (
    DECODING,
    RUN_FILE,
    SCORES_FILE,
    UpstreamError,
    load_run_settings,
    prediction_files,
    run_settings,
    upstream_commit,
)
from timeomni_t3.erfaneh.remove_context import plan_question, transform
from timeomni_t3.shared.problem_parser import parse_problem
from timeomni_t3.shared.stats import OFFICIAL_SHA256, is_empty_output

E3_CONFIG_PATH = Path("configs/e3_no_context.yaml")
E0_CONFIG_PATH = Path("configs/e0_reproduction.yaml")

EXPECTED_UPSTREAM_COMMIT = "b0f8acae935cc0e2e1c3ee07be5b0e08e582f1dd"
EXPECTED_SPLIT_LIST_SHA256 = "73e0811d2f90cab9794e1a2587b14e6c0c6ea59af839982688490cfe867b3050"
EXPECTED_SAMPLE_SHA256: dict[str, str] = {
    "id": "20dff7d7344de7f612645556309f8aa62f24f3b47d4085893792db52ad9ed314",
    "ood": "85c3eb418e6dd9a57d4e33a9c94cd380be6f63b7684b39a40548cbbffbf4491b",
}
EXPECTED_E3_QUESTION_SHA256: dict[tuple[str, str], str] = {
    ("id", "half"): "72b006b49696c60df2bb62ba74d8c3ddb22c58b025a26ea4c7c84cd4c480e429",
    ("id", "all"): "08d355d5e72ff6026a3b853bc16f0a245a2d47a0dfc0e6b6dfedc1f5b7bd8a5e",
    ("ood", "half"): "41ea45920ce48b57c945ac3061a505828774f9ccf02c639cc51e7c644c33f484",
    ("ood", "all"): "66030a8c82afc6bcb52696d29e4b5ec40c1ead898419a327ce193ca54a491298",
}

E0_MATCHED_BATCH_SIZES: dict[tuple[str, str], int] = {
    ("timeomni-1-7b", "id"): 8,
    ("timeomni-1-7b", "ood"): 32,
    ("qwen2.5-7b-instruct", "id"): 32,
    ("qwen2.5-7b-instruct", "ood"): 32,
}

REQUIRED_E0_RUN_DIRNAMES: dict[tuple[str, str], str] = {
    (model, split): f"timeomni_{split}_{model}_original_na_s42"
    for (model, split) in E0_MATCHED_BATCH_SIZES
}
REQUIRED_E0_ARTIFACTS: tuple[str, ...] = (RUN_FILE, "outputs0.json", SCORES_FILE)

EXPECTED_INFERENCE_COMMON: dict[str, Any] = {
    "max_model_len": 16384,
    "dtype": "auto",
    "gpu_memory_utilization": 0.9,
    "parallel_size": 1,
    "proc_total": 1,
    "language_model_only": False,
}
EXPECTED_DECODING: dict[str, Any] = {
    **DECODING,
    "max_tokens": 16384,
}
EXPECTED_PREFILL = False
EXPECTED_SEED = 42
EXPECTED_PER_TASK_SPLIT = 75
EXPECTED_N_QUESTIONS = EXPECTED_PER_TASK_SPLIT * len(TASKS)

_RECORD_MATCH_FIELDS: tuple[str, ...] = (
    "question_id",
    "problem",
    "response",
    "task_type",
    "domain",
    "system",
)


class E3ValidationError(ValueError):
    """Raised when an E3 run configuration, question file, resume state, or artifact is unsafe."""


@dataclass(frozen=True)
class E3RunSpec:
    """One of the eight required E3 full-sample inference runs."""

    run_id: str
    model: str
    split: str
    level: str
    batch_size: int
    seed: int = EXPECTED_SEED

    @property
    def model_id(self) -> str:
        return MODELS[self.model]

    @property
    def expected_run_dirname(self) -> str:
        return f"timeomni_{self.split}_{self.model}_no_context_{self.level}_s{self.seed}"


E3_RUN_PLAN: tuple[E3RunSpec, ...] = (
    E3RunSpec("timeomni_id_half", "timeomni-1-7b", "id", "half", 8),
    E3RunSpec("timeomni_id_all", "timeomni-1-7b", "id", "all", 8),
    E3RunSpec("timeomni_ood_half", "timeomni-1-7b", "ood", "half", 32),
    E3RunSpec("timeomni_ood_all", "timeomni-1-7b", "ood", "all", 32),
    E3RunSpec("qwen_id_half", "qwen2.5-7b-instruct", "id", "half", 32),
    E3RunSpec("qwen_id_all", "qwen2.5-7b-instruct", "id", "all", 32),
    E3RunSpec("qwen_ood_half", "qwen2.5-7b-instruct", "ood", "half", 32),
    E3RunSpec("qwen_ood_all", "qwen2.5-7b-instruct", "ood", "all", 32),
)

RECOMMENDED_EXECUTION_ORDER: tuple[str, ...] = (
    "timeomni_ood_all",
    "timeomni_ood_half",
    "timeomni_id_all",
    "timeomni_id_half",
    "qwen_id_all",
    "qwen_id_half",
    "qwen_ood_all",
    "qwen_ood_half",
)

_SPEC_BY_ID: dict[str, E3RunSpec] = {spec.run_id: spec for spec in E3_RUN_PLAN}


@dataclass(frozen=True)
class QuestionValidationReport:
    """Preflight integrity report for one E3 ``(split, level)`` question file."""

    split: str
    level: str
    n_questions: int
    task_counts: dict[str, int]
    official_sha256: str
    sample_sha256: str
    question_sha256: str
    canonical_sha256: str
    post_transform_parser_issues: int


@dataclass(frozen=True)
class ResumeCheckReport:
    """Pre-inference safety check for one E3 run directory."""

    run_id: str
    run_dir: str
    status: str  # "fresh" | "resumable" | "complete"
    completed: int
    expected: int
    question_sha256: str
    outputs_sha256: str | None


@dataclass(frozen=True)
class RunVerificationReport:
    """Post-run (and optional post-score) completeness and provenance report."""

    run_id: str
    run_dir: str
    model: str
    model_id: str
    split: str
    level: str
    batch_size: int
    n_questions: int
    runtime_min: float
    question_sha256: str
    outputs_sha256: str
    scores_sha256: str | None
    valid_by_task: dict[str, int] | None
    empty_by_task: dict[str, int] | None


def spec_by_id(run_id: str) -> E3RunSpec:
    """Return the :class:`E3RunSpec` for ``run_id`` or raise :class:`E3ValidationError`."""
    spec = _SPEC_BY_ID.get(run_id)
    if spec is None:
        valid = ", ".join(_SPEC_BY_ID)
        raise E3ValidationError(f"unknown E3 run_id {run_id!r}; expected one of: {valid}")
    return spec


def expected_batch_size(model: str, split: str) -> int:
    """Return the mandatory E0-matched batch size for ``(model, split)``."""
    key = (model, split)
    if key not in E0_MATCHED_BATCH_SIZES:
        raise E3ValidationError(f"no E0 batch-size entry for {key!r}")
    return E0_MATCHED_BATCH_SIZES[key]


def canonical_questions_sha256(questions: Sequence[Question]) -> str:
    """Deterministic SHA-256 matching :func:`timeomni_t3.common.records.write_questions`."""
    rows = [q.model_dump(mode="json", exclude_none=True) for q in questions]
    payload = json.dumps(rows, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def expected_upstream_order(questions: Sequence[Question]) -> list[Question]:
    """Return questions in the exact order upstream ``eval/inference.py`` processes them.

    Upstream executes ``random.seed(42); random.shuffle(test_data)`` before slicing by
    ``cur_test_length``. Using an isolated ``random.Random(42)`` reproduces the exact
    CPython Fisher-Yates permutation without mutating process-global RNG state.
    """
    ordered = list(questions)
    random.Random(42).shuffle(ordered)
    return ordered


def _config_overrides(
    spec: E3RunSpec,
    *,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    raw_dir: str | Path | None = None,
    question_dir: str | Path | None = None,
    splits_dir: str | Path | None = None,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    overrides = [
        f"model.names=[{spec.model}]",
        f"data.splits=[{spec.split}]",
        f"condition.level={spec.level}",
        f"condition.seed={spec.seed}",
        f"inference.batch_size={spec.batch_size}",
        "inference.limit=0",
    ]
    if output_dir is not None:
        overrides.append(f"output.dir={Path(output_dir).as_posix()}")
    if cache_dir is not None:
        overrides.append(f"model.cache_dir={Path(cache_dir).as_posix()}")
    if raw_dir is not None:
        overrides.append(f"data.raw_dir={Path(raw_dir).as_posix()}")
    if question_dir is not None:
        overrides.append(f"data.question_dir={Path(question_dir).as_posix()}")
    if splits_dir is not None:
        overrides.append(f"data.splits_dir={Path(splits_dir).as_posix()}")
    overrides.extend(extra_overrides)
    return overrides


def load_e3_config(
    spec: E3RunSpec,
    *,
    config_path: str | Path = E3_CONFIG_PATH,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    raw_dir: str | Path | None = None,
    question_dir: str | Path | None = None,
    splits_dir: str | Path | None = None,
    extra_overrides: Sequence[str] = (),
) -> ExperimentConfig:
    """Load and validate the single-run E3 :class:`ExperimentConfig` for ``spec``."""
    overrides = _config_overrides(
        spec,
        output_dir=output_dir,
        cache_dir=cache_dir,
        raw_dir=raw_dir,
        question_dir=question_dir,
        splits_dir=splits_dir,
        extra_overrides=extra_overrides,
    )
    try:
        return load_config(config_path, overrides)
    except (ConfigError, OSError) as exc:
        raise E3ValidationError(f"failed to load E3 config for {spec.run_id}: {exc}") from exc


def _check_setting(
    mismatches: list[str],
    approved_notes: list[str],
    *,
    field: str,
    actual: Any,
    expected: Any,
    approved_overrides: Mapping[str, str],
) -> None:
    if actual == expected:
        return
    reason = approved_overrides.get(field, "").strip()
    if reason:
        approved_notes.append(
            f"{field}: {actual!r} != baseline {expected!r} (approved override: {reason})"
        )
        return
    mismatches.append(f"{field}: got {actual!r}, expected {expected!r}")


def verify_against_e0_settings(
    cfg: ExperimentConfig,
    spec: E3RunSpec,
    *,
    e0_run: RunSettings | None = None,
    expected_upstream_commit: str | None = EXPECTED_UPSTREAM_COMMIT,
    approved_overrides: Mapping[str, str] | None = None,
) -> list[str]:
    """Verify every E3 execution setting against the locked E0 baseline contract.

    Raises :class:`E3ValidationError` if any setting differs from the corresponding E0
    baseline without an explicitly documented, non-empty reason in ``approved_overrides``.
    Returns a list of approved-override audit notes (empty when all settings match exactly).
    """
    overrides = approved_overrides or {}
    mismatches: list[str] = []
    notes: list[str] = []

    if cfg.experiment.id != "E3" or cfg.experiment.name != "no_context":
        mismatches.append(
            f"experiment: got {cfg.experiment.id}_{cfg.experiment.name}, expected E3_no_context"
        )
    if cfg.condition.extension != "A" or cfg.condition.name != "no_context":
        mismatches.append(
            f"condition: got {cfg.condition.extension}/{cfg.condition.name}, expected A/no_context"
        )
    if cfg.condition.level != spec.level:
        mismatches.append(f"condition.level: got {cfg.condition.level!r}, expected {spec.level!r}")
    if cfg.condition.seed != spec.seed:
        mismatches.append(f"condition.seed: got {cfg.condition.seed}, expected {spec.seed}")
    if cfg.model.names != [spec.model]:
        mismatches.append(f"model.names: got {cfg.model.names!r}, expected [{spec.model!r}]")
    if cfg.data.benchmark != "timeomni" or cfg.data.sample != "stratified":
        mismatches.append(
            f"data: got {cfg.data.benchmark}/{cfg.data.sample}, expected timeomni/stratified"
        )
    if cfg.data.splits != [spec.split]:
        mismatches.append(f"data.splits: got {cfg.data.splits!r}, expected [{spec.split!r}]")
    if tuple(cfg.data.tasks) != TASKS:
        mismatches.append(f"data.tasks: got {cfg.data.tasks!r}, expected {list(TASKS)!r}")
    if cfg.inference.limit != 0:
        mismatches.append(
            f"inference.limit: got {cfg.inference.limit}, expected 0 (no smoke-test truncation)"
        )

    ref_bs = expected_batch_size(spec.model, spec.split)
    if spec.batch_size != ref_bs:
        mismatches.append(f"spec.batch_size: got {spec.batch_size}, expected E0-matched {ref_bs}")

    inf_actual: dict[str, Any] = {
        "inference.batch_size": cfg.inference.batch_size,
        "inference.max_model_len": cfg.inference.max_model_len,
        "inference.dtype": cfg.inference.dtype,
        "inference.gpu_memory_utilization": cfg.inference.gpu_memory_utilization,
        "inference.parallel_size": cfg.inference.parallel_size,
        "inference.proc_total": cfg.proc_total,
        "inference.language_model_only": cfg.inference.language_model_only,
        "inference.enforce_eager": cfg.inference.enforce_eager,
    }
    inf_expected: dict[str, Any] = {
        "inference.batch_size": ref_bs,
        "inference.max_model_len": EXPECTED_INFERENCE_COMMON["max_model_len"],
        "inference.dtype": EXPECTED_INFERENCE_COMMON["dtype"],
        "inference.gpu_memory_utilization": EXPECTED_INFERENCE_COMMON["gpu_memory_utilization"],
        "inference.parallel_size": EXPECTED_INFERENCE_COMMON["parallel_size"],
        "inference.proc_total": EXPECTED_INFERENCE_COMMON["proc_total"],
        "inference.language_model_only": EXPECTED_INFERENCE_COMMON["language_model_only"],
        "inference.enforce_eager": False,
    }
    for key, exp_val in inf_expected.items():
        _check_setting(
            mismatches,
            notes,
            field=key,
            actual=inf_actual[key],
            expected=exp_val,
            approved_overrides=overrides,
        )

    if expected_upstream_commit is not None:
        _check_setting(
            mismatches,
            notes,
            field="upstream.commit",
            actual=cfg.upstream.commit,
            expected=expected_upstream_commit,
            approved_overrides=overrides,
        )

    if e0_run is not None:
        if e0_run.condition != "original" or e0_run.extension != "reproduction":
            mismatches.append(
                f"e0_run is not an E0 reproduction run ({e0_run.extension}/{e0_run.condition})"
            )
        if e0_run.model != spec.model or e0_run.split != spec.split:
            mismatches.append(
                f"e0_run mismatch: got {e0_run.model}/{e0_run.split}, "
                f"expected {spec.model}/{spec.split}"
            )
        _check_setting(
            mismatches,
            notes,
            field="model_id",
            actual=MODELS[spec.model],
            expected=e0_run.model_id,
            approved_overrides=overrides,
        )
        _check_setting(
            mismatches,
            notes,
            field="prefill",
            actual=EXPECTED_PREFILL,
            expected=e0_run.prefill,
            approved_overrides=overrides,
        )
        if e0_run.upstream_commit is not None:
            _check_setting(
                mismatches,
                notes,
                field="upstream_commit",
                actual=cfg.upstream.commit,
                expected=e0_run.upstream_commit,
                approved_overrides=overrides,
            )
        for key, exp_val in e0_run.inference.items():
            actual_val = inf_actual.get(f"inference.{key}")
            _check_setting(
                mismatches,
                notes,
                field=f"inference.{key}",
                actual=actual_val,
                expected=exp_val,
                approved_overrides=overrides,
            )
        for key, exp_val in e0_run.decoding.items():
            actual_dec = cfg.inference.max_model_len if key == "max_tokens" else DECODING.get(key)
            _check_setting(
                mismatches,
                notes,
                field=f"decoding.{key}",
                actual=actual_dec,
                expected=exp_val,
                approved_overrides=overrides,
            )

    if mismatches:
        joined = "; ".join(mismatches)
        raise E3ValidationError(f"{spec.run_id}: E3/E0 setting mismatch(es): {joined}")
    return notes


def load_e0_baseline_run(
    spec: E3RunSpec,
    *,
    e0_dir: str | Path = Path("outputs/E0_reproduction"),
) -> RunSettings:
    """Load the paired E0 ``run.json`` for ``(spec.model, spec.split)``."""
    dirname = REQUIRED_E0_RUN_DIRNAMES[(spec.model, spec.split)]
    run_dir = Path(e0_dir) / dirname
    try:
        return load_run_settings(run_dir)
    except (OSError, ValueError, ValidationError, UpstreamError) as exc:
        raise E3ValidationError(f"failed to load E0 baseline run.json at {run_dir}: {exc}") from exc


def verify_all_e0_baselines_present(
    e0_dir: str | Path = Path("outputs/E0_reproduction"),
) -> dict[tuple[str, str], RunSettings]:
    """Verify all four required E0 baseline folders and core artifacts exist before GPU runs."""
    base = Path(e0_dir)
    if not base.is_dir():
        raise E3ValidationError(f"E0 baseline root directory not found: {base}")

    missing: list[str] = []
    loaded: dict[tuple[str, str], RunSettings] = {}
    for (model, split), dirname in REQUIRED_E0_RUN_DIRNAMES.items():
        rdir = base / dirname
        if not rdir.is_dir():
            missing.append(rdir.as_posix())
            continue
        for fname in REQUIRED_E0_ARTIFACTS:
            if not (rdir / fname).is_file():
                missing.append((rdir / fname).as_posix())
        if (rdir / RUN_FILE).is_file():
            try:
                loaded[(model, split)] = load_run_settings(rdir)
            except (OSError, ValueError, ValidationError, UpstreamError) as exc:
                raise E3ValidationError(
                    f"failed to load E0 baseline run.json at {rdir}: {exc}"
                ) from exc
    if missing:
        raise E3ValidationError(
            "missing required E0 baseline folder(s) or artifact(s): " + ", ".join(missing)
        )
    return loaded


def build_infer_command(
    spec: E3RunSpec,
    *,
    config_path: str | Path = E3_CONFIG_PATH,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    """Build the exact ``t3-infer`` argv for one E3 run after verifying E0 batch matching."""
    cfg = load_e3_config(
        spec,
        config_path=config_path,
        output_dir=output_dir,
        cache_dir=cache_dir,
        extra_overrides=extra_overrides,
    )
    verify_against_e0_settings(cfg, spec)
    argv = ["t3-infer", "--config", Path(config_path).as_posix()]
    for ov in _config_overrides(
        spec, output_dir=output_dir, cache_dir=cache_dir, extra_overrides=extra_overrides
    ):
        argv.extend(["--set", ov])
    return argv


def build_score_command(
    spec: E3RunSpec,
    *,
    config_path: str | Path = E3_CONFIG_PATH,
    output_dir: str | Path | None = None,
    no_append: bool = True,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    """Build the exact ``t3-score`` argv for one E3 run (defaults to ``--no-append``)."""
    cfg = load_e3_config(
        spec,
        config_path=config_path,
        output_dir=output_dir,
        extra_overrides=extra_overrides,
    )
    verify_against_e0_settings(cfg, spec)
    argv = ["t3-score", "--config", Path(config_path).as_posix()]
    for ov in _config_overrides(spec, output_dir=output_dir, extra_overrides=extra_overrides):
        argv.extend(["--set", ov])
    if no_append:
        argv.append("--no-append")
    return argv


def format_shell_command(argv: Sequence[str]) -> str:
    """Format an argv list as a readable POSIX shell command (for Colab / Linux logs)."""
    return " ".join(shlex.quote(tok) for tok in argv)


def validate_e3_question_set(
    cfg: ExperimentConfig,
    spec: E3RunSpec,
    *,
    expected_official_sha256: str | None = None,
    expected_sample_sha256: str | None = None,
    expected_question_sha256: str | None = None,
    expected_split_list_sha256: str | None = None,
    expected_per_task: int = EXPECTED_PER_TASK_SPLIT,
) -> QuestionValidationReport:
    """Verify official dataset, split list, sample, and transformed E3 question integrity."""
    split = spec.split
    level = spec.level
    official_path = official_question_path(cfg, split)
    ids_path = sample_ids_path(cfg)
    sample_path = source_question_path(cfg, split)
    e3_path = condition_question_path(cfg, split)

    for label, path in (
        ("official test file", official_path),
        ("committed split list", ids_path),
        ("stratified sample file", sample_path),
        ("E3 transformed question file", e3_path),
    ):
        if not path.is_file():
            raise E3ValidationError(f"{label} not found: {path}")

    off_sha = file_sha256(official_path)
    if expected_official_sha256 is not None and off_sha != expected_official_sha256:
        raise E3ValidationError(
            f"official {split} SHA-256 mismatch: got {off_sha}, expected {expected_official_sha256}"
        )

    split_sha = file_sha256(ids_path)
    if expected_split_list_sha256 is not None and split_sha != expected_split_list_sha256:
        raise E3ValidationError(
            f"split list SHA-256 mismatch: got {split_sha}, expected {expected_split_list_sha256}"
        )

    try:
        official_qs = read_questions(official_path)
        sample_qs = read_questions(sample_path)
        e3_qs = read_questions(e3_path)
        split_entries = read_ids(ids_path)
    except (RecordError, ValueError, OSError) as exc:
        raise E3ValidationError(f"failed to read E3 question inputs: {exc}") from exc

    expected_split_ids = [
        entry.split(":", 1)[1]
        for entry in split_entries
        if ":" in entry and entry.split(":", 1)[0] == split
    ]
    if len(expected_split_ids) != len(set(expected_split_ids)):
        raise E3ValidationError(f"duplicate question IDs in {ids_path} for split {split}")

    expected_total = expected_per_task * len(TASKS)
    if len(expected_split_ids) != expected_total:
        raise E3ValidationError(
            f"{ids_path}: expected {expected_total} IDs for split {split}, "
            f"found {len(expected_split_ids)}"
        )

    sample_ids = [q.question_id for q in sample_qs]
    if sample_ids != expected_split_ids:
        raise E3ValidationError(
            f"{sample_path}: sample IDs do not match {ids_path} for split {split}"
        )

    official_by_id = {q.question_id: q for q in official_qs}
    for q in sample_qs:
        off_q = official_by_id.get(q.question_id)
        if off_q is None:
            raise E3ValidationError(
                f"{sample_path}: {q.question_id} not found in official {official_path}"
            )
        if q != off_q:
            raise E3ValidationError(
                f"{sample_path}: {q.question_id} differs from official dataset record"
            )

    task_counts = Counter(q.task_type for q in sample_qs)
    expected_task_counts = dict.fromkeys(TASKS, expected_per_task)
    if dict(task_counts) != expected_task_counts:
        raise E3ValidationError(
            f"{sample_path}: task counts {dict(task_counts)} != expected {expected_task_counts}"
        )

    fresh_qs, drops = transform(sample_qs, level=level, seed=spec.seed, cfg=cfg)
    if drops:
        raise E3ValidationError(f"unexpected E3 transform drops for {split}/{level}: {drops}")
    if e3_qs != fresh_qs:
        raise E3ValidationError(
            f"{e3_path}: materialized questions differ from deterministic transform output"
        )

    # Order-independence determinism verification.
    rev_qs, rev_drops = transform(list(reversed(sample_qs)), level=level, seed=spec.seed, cfg=cfg)
    if rev_drops:
        raise E3ValidationError(f"unexpected drops in reversed determinism check: {rev_drops}")
    rev_by_id = {q.question_id: q for q in rev_qs}
    if [rev_by_id[q.question_id] for q in sample_qs] != fresh_qs:
        raise E3ValidationError(f"non-deterministic transform output for {split}/{level}")

    parser_issues = 0
    for orig, mod in zip(sample_qs, e3_qs, strict=True):
        if orig.question_id != mod.question_id:
            raise E3ValidationError(
                f"question_id mismatch: {orig.question_id} vs {mod.question_id}"
            )
        if (
            orig.response != mod.response
            or orig.task_type != mod.task_type
            or orig.domain != mod.domain
            or orig.system != mod.system
            or orig.source_category != mod.source_category
        ):
            raise E3ValidationError(
                f"{orig.question_id}: non-problem field mutated by E3 transform"
            )
        if orig.problem == mod.problem:
            raise E3ValidationError(f"{orig.question_id}: problem text was not modified")
        plan = plan_question(orig, level=level, seed=spec.seed)
        if plan.transformed_problem != mod.problem:
            raise E3ValidationError(
                f"{orig.question_id}: transformed problem differs from plan_question()"
            )
        p_orig = parse_problem(orig)
        p_mod = parse_problem(mod)
        if p_mod.issues:
            parser_issues += 1
        if [s.items for s in p_orig.series] != [s.items for s in p_mod.series]:
            raise E3ValidationError(
                f"{orig.question_id}: numeric time-series values changed under E3 transform"
            )
        if p_orig.options != p_mod.options:
            raise E3ValidationError(f"{orig.question_id}: option block changed under E3 transform")

    if parser_issues:
        raise E3ValidationError(f"{e3_path}: found {parser_issues} post-transform parser issue(s)")

    sample_sha = file_sha256(sample_path)
    if expected_sample_sha256 is not None and sample_sha != expected_sample_sha256:
        raise E3ValidationError(
            f"{sample_path}: SHA-256 {sample_sha} != expected {expected_sample_sha256}"
        )

    q_sha = file_sha256(e3_path)
    canon_sha = canonical_questions_sha256(e3_qs)
    if expected_question_sha256 is not None and q_sha != expected_question_sha256:
        raise E3ValidationError(
            f"{e3_path}: SHA-256 {q_sha} != expected {expected_question_sha256}"
        )

    return QuestionValidationReport(
        split=split,
        level=level,
        n_questions=len(e3_qs),
        task_counts=dict(sorted(task_counts.items())),
        official_sha256=off_sha,
        sample_sha256=sample_sha,
        question_sha256=q_sha,
        canonical_sha256=canon_sha,
        post_transform_parser_issues=parser_issues,
    )


def _read_and_verify_predictions_prefix(
    output_file: Path, expected_ordered: Sequence[Question]
) -> list[Prediction]:
    """Parse every line of ``outputs0.json`` strictly and check exact prefix alignment."""
    raw_lines = output_file.read_text(encoding="utf-8").splitlines()
    if any(not line.strip() for line in raw_lines):
        raise E3ValidationError(
            f"{output_file}: contains blank line(s), which corrupts upstream line-count resume"
        )
    if len(raw_lines) > len(expected_ordered):
        raise E3ValidationError(
            f"{output_file}: has {len(raw_lines)} line(s), exceeding expected "
            f"{len(expected_ordered)} question(s)"
        )

    preds: list[Prediction] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(raw_lines, start=1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise E3ValidationError(
                f"{output_file}:{line_no}: malformed JSON line ({exc.msg}); "
                "refusing unsafe line-count resume"
            ) from exc
        if not isinstance(obj, dict):
            raise E3ValidationError(
                f"{output_file}:{line_no}: expected JSON object, got {type(obj).__name__}"
            )
        try:
            pred = Prediction.model_validate(obj)
        except ValidationError as exc:
            raise E3ValidationError(
                f"{output_file}:{line_no}: invalid Prediction record ({exc})"
            ) from exc
        if pred.question_id in seen_ids:
            raise E3ValidationError(
                f"{output_file}:{line_no}: duplicate question_id {pred.question_id!r}"
            )
        seen_ids.add(pred.question_id)

        exp_q = expected_ordered[line_no - 1]
        for field in _RECORD_MATCH_FIELDS:
            if getattr(pred, field) != getattr(exp_q, field):
                raise E3ValidationError(
                    f"{output_file}:{line_no}: field {field!r} does not match expected "
                    f"shuffled question {exp_q.question_id!r} (got {pred.question_id!r})"
                )
        preds.append(pred)
    return preds


def _checked_out_submodule_commit(cfg: ExperimentConfig) -> str | None:
    """Return the upstream submodule commit only if ``cfg.upstream.dir`` has its own ``.git``.

    When the submodule is uninitialized (e.g., ``actions/checkout@v4`` without submodules or a
    CPU-only clone), ``git -C third_party/TimeOmni-1 rev-parse HEAD`` walks up to the parent
    repository's ``.git`` and returns the parent commit SHA instead of the submodule SHA.
    Checking for ``<upstream.dir>/.git`` prevents that false parent-repo inheritance.
    """
    up_dir = Path(cfg.upstream.dir)
    if not (up_dir / ".git").exists():
        return None
    return upstream_commit(cfg)


def _basename_cross_platform(path_str: str) -> str:
    return PurePosixPath(path_str.replace("\\", "/")).name


def _verify_run_settings_match(
    actual: RunSettings,
    expected: RunSettings,
    *,
    expected_upstream_commit: str | None,
) -> None:
    actual_id = actual.identity()
    expected_id = expected.identity()
    # Compare question_file by normalized POSIX basename across Windows & Linux/macOS,
    # while requiring exact match on question_sha256 and all other identity fields.
    mismatches: list[str] = []
    for key, exp_val in expected_id.items():
        act_val = actual_id.get(key)
        if key == "question_file":
            if _basename_cross_platform(str(act_val)) != _basename_cross_platform(str(exp_val)):
                mismatches.append(f"question_file: {act_val!r} != {exp_val!r}")
            continue
        if key == "upstream_commit" and expected_upstream_commit is None:
            continue
        if act_val != exp_val:
            mismatches.append(f"{key}: {act_val!r} != {exp_val!r}")
    if expected_upstream_commit is not None and actual.upstream_commit != expected_upstream_commit:
        mismatches.append(
            f"upstream_commit: {actual.upstream_commit!r} != {expected_upstream_commit!r}"
        )
    if mismatches:
        raise E3ValidationError(
            "run.json metadata mismatch; refusing unsafe resume or verification: "
            + "; ".join(mismatches)
        )


def check_resume_safety(
    cfg: ExperimentConfig,
    spec: E3RunSpec,
    *,
    expected_upstream_commit: str | None = EXPECTED_UPSTREAM_COMMIT,
    e0_run: RunSettings | None = None,
    approved_overrides: Mapping[str, str] | None = None,
) -> ResumeCheckReport:
    """Inspect a run directory before ``t3-infer`` to guarantee safe start or resume.

    Closes the resume gaps documented in Issue #38 without modifying shared ``common/`` code:
    - Refuses any run directory that has ``outputs*.json`` without ``run.json``.
    - Verifies ``run.json`` matches the exact E3 + E0-matched configuration (including
      ``inference.batch_size``, ``question_sha256``, ``upstream_commit``, and ``decoding``).
    - Parses every line of ``outputs0.json`` as a valid :class:`Prediction` and checks exact
      1-to-1 prefix alignment with upstream's deterministic ``random.Random(42)`` order.
    """
    verify_against_e0_settings(
        cfg,
        spec,
        e0_run=e0_run,
        expected_upstream_commit=expected_upstream_commit,
        approved_overrides=approved_overrides,
    )
    qfile = condition_question_path(cfg, spec.split)
    if not qfile.is_file():
        raise E3ValidationError(f"E3 question file not found: {qfile}")
    questions = read_questions(qfile)
    expected_ordered = expected_upstream_order(questions)
    q_sha = file_sha256(qfile)

    run_dir = run_path(cfg, spec.split, spec.model)
    run_json_path = run_dir / RUN_FILE
    shards = prediction_files(run_dir, cfg.proc_total)
    existing_shards = [p for p in shards if p.is_file()]

    if not run_dir.exists() or (not run_json_path.is_file() and not existing_shards):
        return ResumeCheckReport(
            run_id=spec.run_id,
            run_dir=run_dir.as_posix(),
            status="fresh",
            completed=0,
            expected=len(questions),
            question_sha256=q_sha,
            outputs_sha256=None,
        )

    if not run_json_path.is_file() and existing_shards:
        raise E3ValidationError(
            f"{run_dir}: found prediction file(s) {[p.name for p in existing_shards]} "
            "without run.json; refusing unsafe orphan resume"
        )

    try:
        actual_settings = load_run_settings(run_dir)
    except (OSError, ValueError, ValidationError, UpstreamError) as exc:
        raise E3ValidationError(f"{run_dir}: unreadable run.json ({exc})") from exc

    checked_out = _checked_out_submodule_commit(cfg)
    if (
        expected_upstream_commit is not None
        and checked_out is not None
        and checked_out != expected_upstream_commit
    ):
        raise E3ValidationError(
            f"checked-out upstream submodule commit {checked_out!r} "
            f"!= expected {expected_upstream_commit!r}"
        )

    expected_settings = run_settings(
        cfg, split=spec.split, model=spec.model, question_file=qfile, prefill=EXPECTED_PREFILL
    )
    if expected_upstream_commit is not None:
        expected_settings = expected_settings.model_copy(
            update={"upstream_commit": expected_upstream_commit}
        )
    _verify_run_settings_match(
        actual_settings,
        expected_settings,
        expected_upstream_commit=expected_upstream_commit,
    )

    if cfg.proc_total != 1:
        raise E3ValidationError(f"E3 resume guard requires proc_total=1, got {cfg.proc_total}")
    out_file = shards[0]
    if not out_file.is_file():
        return ResumeCheckReport(
            run_id=spec.run_id,
            run_dir=run_dir.as_posix(),
            status="resumable",
            completed=0,
            expected=len(questions),
            question_sha256=q_sha,
            outputs_sha256=None,
        )

    preds = _read_and_verify_predictions_prefix(out_file, expected_ordered)
    completed = len(preds)
    expected_n = len(questions)
    if 0 < completed < expected_n and completed % cfg.inference.batch_size != 0:
        bs = cfg.inference.batch_size
        rem = completed % bs
        prev_boundary = completed - rem
        raise E3ValidationError(
            f"{out_file}: unsafe partial-batch checkpoint ({completed}/{expected_n} answers "
            f"with batch_size={bs}; {rem} answer(s) past aligned batch boundary {prev_boundary}). "
            "Resuming from an incomplete batch would shift every subsequent batch boundary and "
            "silently alter vLLM batch composition. Existing outputs were NOT modified or deleted; "
            "explicitly archive/inspect this run directory and decide whether to restart cleanly "
            "before re-running inference."
        )
    status = "complete" if completed == expected_n else "resumable"
    return ResumeCheckReport(
        run_id=spec.run_id,
        run_dir=run_dir.as_posix(),
        status=status,
        completed=completed,
        expected=expected_n,
        question_sha256=q_sha,
        outputs_sha256=file_sha256(out_file),
    )


def verify_completed_run(
    cfg: ExperimentConfig,
    spec: E3RunSpec,
    *,
    require_scores: bool = False,
    expected_upstream_commit: str | None = EXPECTED_UPSTREAM_COMMIT,
    e0_run: RunSettings | None = None,
    approved_overrides: Mapping[str, str] | None = None,
) -> RunVerificationReport:
    """Verify post-run completeness, ``run.json`` metadata, and optional ``scores.json``."""
    resume_report = check_resume_safety(
        cfg,
        spec,
        expected_upstream_commit=expected_upstream_commit,
        e0_run=e0_run,
        approved_overrides=approved_overrides,
    )
    if resume_report.status != "complete":
        raise E3ValidationError(
            f"{spec.run_id}: run is incomplete ({resume_report.completed}/{resume_report.expected} "
            f"answers in {resume_report.run_dir})"
        )
    assert resume_report.outputs_sha256 is not None

    run_dir = run_path(cfg, spec.split, spec.model)
    settings = load_run_settings(run_dir)
    if settings.inference.get("batch_size") != spec.batch_size:
        raise E3ValidationError(
            f"{spec.run_id}: run.json inference.batch_size={settings.inference.get('batch_size')} "
            f"!= required {spec.batch_size}"
        )

    qfile = condition_question_path(cfg, spec.split)
    questions = read_questions(qfile)
    expected_ordered = expected_upstream_order(questions)
    out_file = prediction_files(run_dir, cfg.proc_total)[0]
    preds = _read_and_verify_predictions_prefix(out_file, expected_ordered)

    scores_path = run_dir / SCORES_FILE
    scores_sha: str | None = None
    valid_by_task: dict[str, int] | None = None
    empty_by_task: dict[str, int] | None = None

    if require_scores or scores_path.is_file():
        if not scores_path.is_file():
            raise E3ValidationError(f"{spec.run_id}: scores.json not found at {scores_path}")
        try:
            summary, scored_items = read_scores(scores_path)
        except (RecordError, ValueError, OSError) as exc:
            raise E3ValidationError(
                f"{spec.run_id}: invalid scores.json at {scores_path}: {exc}"
            ) from exc

        if len(scored_items) != len(preds):
            raise E3ValidationError(
                f"{spec.run_id}: scores.json has {len(scored_items)} item(s), expected {len(preds)}"
            )
        pred_by_id = {p.question_id: p for p in preds}
        for item in scored_items:
            pred = pred_by_id.get(item.question_id)
            if pred is None:
                raise E3ValidationError(
                    f"{spec.run_id}: scores.json contains unexpected id {item.question_id!r}"
                )
            for field in (*_RECORD_MATCH_FIELDS, "pred_rat"):
                if getattr(item, field) != getattr(pred, field):
                    raise E3ValidationError(
                        f"{spec.run_id}: stale/mismatched scores.json on {item.question_id!r} "
                        f"(field {field!r} differs from outputs0.json)"
                    )

        expected_task_counts = Counter(q.task_type for q in questions)
        valid_counts: Counter[str] = Counter()
        empty_counts: Counter[str] = Counter()
        for item in scored_items:
            if item.is_valid:
                valid_counts[item.task_type] += 1
            if is_empty_output(item.pred_rat):
                empty_counts[item.task_type] += 1
        for task, exp_n in expected_task_counts.items():
            ts = summary.get(task)
            if ts is None or ts.total_samples != exp_n or ts.valid_samples != valid_counts[task]:
                raise E3ValidationError(
                    f"{spec.run_id}: scores.json summary mismatch for task {task!r}"
                )

        scores_sha = file_sha256(scores_path)
        valid_by_task = {t: valid_counts[t] for t in TASKS if t in expected_task_counts}
        empty_by_task = {t: empty_counts[t] for t in TASKS if t in expected_task_counts}

    return RunVerificationReport(
        run_id=spec.run_id,
        run_dir=run_dir.as_posix(),
        model=spec.model,
        model_id=spec.model_id,
        split=spec.split,
        level=spec.level,
        batch_size=spec.batch_size,
        n_questions=settings.n_questions,
        runtime_min=round(settings.runtime_min, 2),
        question_sha256=settings.question_sha256,
        outputs_sha256=resume_report.outputs_sha256,
        scores_sha256=scores_sha,
        valid_by_task=valid_by_task,
        empty_by_task=empty_by_task,
    )


# ---------------------------------------------------------------- CLI


def _add_common_path_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=E3_CONFIG_PATH)
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--cache-dir", type=Path, default=Path(".hf"))
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--question-dir", type=Path, default=Path("data/questions"))
    p.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    p.add_argument(
        "--e0-dir",
        type=Path,
        default=None,
        help="optional path to outputs/E0_reproduction for live E0 run.json cross-check",
    )


def _cmd_commands(args: argparse.Namespace) -> int:
    specs = (
        tuple(spec_by_id(r) for r in RECOMMENDED_EXECUTION_ORDER)
        if args.recommended_order
        else E3_RUN_PLAN
    )
    for idx, spec in enumerate(specs, start=1):
        infer_cmd = format_shell_command(
            build_infer_command(
                spec,
                config_path=args.config,
                output_dir=args.output_dir,
                cache_dir=args.cache_dir,
            )
        )
        score_cmd = format_shell_command(
            build_score_command(
                spec,
                config_path=args.config,
                output_dir=args.output_dir,
                no_append=True,
            )
        )
        print(
            f"# {idx}. {spec.run_id} "
            f"({spec.model} | {spec.split.upper()} | {spec.level} | bs={spec.batch_size})"
        )
        print(infer_cmd)
        print(score_cmd)
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    reports: list[dict[str, Any]] = []
    checked_pairs: set[tuple[str, str]] = set()
    e0_baselines = verify_all_e0_baselines_present(args.e0_dir) if args.e0_dir else None
    for spec in E3_RUN_PLAN:
        cfg = load_e3_config(
            spec,
            config_path=args.config,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            raw_dir=args.raw_dir,
            question_dir=args.question_dir,
            splits_dir=args.splits_dir,
        )
        e0_run = e0_baselines[(spec.model, spec.split)] if e0_baselines is not None else None
        verify_against_e0_settings(cfg, spec, e0_run=e0_run)

        pair = (spec.split, spec.level)
        if pair not in checked_pairs:
            qrep = validate_e3_question_set(
                cfg,
                spec,
                expected_official_sha256=OFFICIAL_SHA256[spec.split],
                expected_sample_sha256=EXPECTED_SAMPLE_SHA256[spec.split],
                expected_question_sha256=EXPECTED_E3_QUESTION_SHA256[pair],
                expected_split_list_sha256=EXPECTED_SPLIT_LIST_SHA256,
            )
            reports.append(asdict(qrep))
            checked_pairs.add(pair)

    print(json.dumps({"status": "ok", "question_sets": reports}, indent=2))
    return 0


def _cmd_check_resume(args: argparse.Namespace) -> int:
    spec = spec_by_id(args.run_id)
    cfg = load_e3_config(
        spec,
        config_path=args.config,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        raw_dir=args.raw_dir,
        question_dir=args.question_dir,
        splits_dir=args.splits_dir,
    )
    e0_run = load_e0_baseline_run(spec, e0_dir=args.e0_dir) if args.e0_dir else None
    rep = check_resume_safety(cfg, spec, e0_run=e0_run)
    print(json.dumps(asdict(rep), indent=2))
    return 0


def _cmd_verify_run(args: argparse.Namespace) -> int:
    spec = spec_by_id(args.run_id)
    cfg = load_e3_config(
        spec,
        config_path=args.config,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        raw_dir=args.raw_dir,
        question_dir=args.question_dir,
        splits_dir=args.splits_dir,
    )
    e0_run = load_e0_baseline_run(spec, e0_dir=args.e0_dir) if args.e0_dir else None
    rep = verify_completed_run(cfg, spec, require_scores=args.require_scores, e0_run=e0_run)
    print(json.dumps(asdict(rep), indent=2))
    return 0


def _cmd_verify_all(args: argparse.Namespace) -> int:
    reports: list[dict[str, Any]] = []
    for spec in E3_RUN_PLAN:
        cfg = load_e3_config(
            spec,
            config_path=args.config,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            raw_dir=args.raw_dir,
            question_dir=args.question_dir,
            splits_dir=args.splits_dir,
        )
        e0_run = load_e0_baseline_run(spec, e0_dir=args.e0_dir) if args.e0_dir else None
        rep = verify_completed_run(cfg, spec, require_scores=args.require_scores, e0_run=e0_run)
        reports.append(asdict(rep))
    total_min = round(sum(r["runtime_min"] for r in reports), 2)
    print(
        json.dumps(
            {
                "status": "ok",
                "total_runs": len(reports),
                "total_runtime_min": total_min,
                "runs": reports,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m timeomni_t3.erfaneh.e3_runner",
        description="E3 (Remove the Context) execution plan, resume guard, and verification CLI.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_cmd = sub.add_parser("commands", help="Print the exact 8-run t3-infer / t3-score commands.")
    _add_common_path_args(p_cmd)
    p_cmd.add_argument(
        "--recommended-order",
        action="store_true",
        help="Order runs by recommended GPU execution schedule (fastest/lowest risk first).",
    )
    p_cmd.set_defaults(handler=_cmd_commands)

    p_pre = sub.add_parser("preflight", help="Validate official files, split list, and E3 inputs.")
    _add_common_path_args(p_pre)
    p_pre.set_defaults(handler=_cmd_preflight)

    p_res = sub.add_parser("check-resume", help="Verify a run directory is safe to start/resume.")
    _add_common_path_args(p_res)
    p_res.add_argument("--run-id", required=True, choices=list(_SPEC_BY_ID))
    p_res.set_defaults(handler=_cmd_check_resume)

    p_ver = sub.add_parser("verify-run", help="Verify one completed E3 run and optional scores.")
    _add_common_path_args(p_ver)
    p_ver.add_argument("--run-id", required=True, choices=list(_SPEC_BY_ID))
    p_ver.add_argument("--require-scores", action="store_true")
    p_ver.set_defaults(handler=_cmd_verify_run)

    p_all = sub.add_parser("verify-all", help="Verify all eight E3 runs.")
    _add_common_path_args(p_all)
    p_all.add_argument("--require-scores", action="store_true")
    p_all.set_defaults(handler=_cmd_verify_all)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.handler(args))
    except E3ValidationError as exc:
        print(f"E3 validation error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
