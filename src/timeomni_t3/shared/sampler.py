"""Shared stratified sampler for the official TimeOmni-1 test set (P3-01, owner: Erfaneh).

Builds and rebuilds a reproducible stratified sample with ``cfg.data.per_task_split`` (75)
questions per task × split (75 × 4 tasks × 2 splits = 600) using ``cfg.experiment.seed`` (42).
Only the committed ``<split>:<question_id>`` list in ``data/splits/`` is tracked in Git;
question JSON files in ``data/questions/`` are rebuilt locally via ``t3-sample --rebuild``.
"""

from __future__ import annotations

import logging
import random
from collections import Counter
from pathlib import Path

from timeomni_t3.common.config import ConfigError, ExperimentConfig
from timeomni_t3.common.ids import format_key, parse_key, read_ids, write_ids
from timeomni_t3.common.paths import (
    official_question_path,
    sample_ids_path,
    source_question_path,
)
from timeomni_t3.common.records import read_questions, write_questions
from timeomni_t3.common.schema import OFFICIAL_SPLITS, TASKS, Question

log = logging.getLogger(__name__)


def _require_raw_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; download the official test set first "
            "(bash data/download_timeomni.sh)"
        )
    return path


def stratified_sample(
    questions_by_split: dict[str, list[Question]], per_task_split: int, seed: int
) -> list[tuple[str, str]]:
    """Return sorted ``(split, question_id)`` pairs with ``per_task_split`` items per cell.

    Splits, tasks, and per-cell question IDs are sorted before drawing with a local
    ``random.Random(seed)``, making the selection deterministic and independent of input order.
    """
    if per_task_split < 1:
        raise ConfigError(f"per_task_split must be >= 1, got {per_task_split}")
    if not questions_by_split:
        raise ConfigError("questions_by_split must not be empty")

    rng = random.Random(seed)
    selected: list[tuple[str, str]] = []
    for split in sorted(questions_by_split):
        by_task: dict[str, list[str]] = {task: [] for task in TASKS}
        seen_ids: set[str] = set()
        for q in questions_by_split[split]:
            if q.question_id in seen_ids:
                raise ConfigError(f"{split}: duplicate question_id {q.question_id!r}")
            seen_ids.add(q.question_id)
            by_task[q.task_type].append(q.question_id)
        for task in TASKS:
            ids = sorted(by_task[task])
            if len(ids) < per_task_split:
                raise ConfigError(
                    f"{split}/{task}: requested {per_task_split} questions, "
                    f"but only {len(ids)} available"
                )
            selected.extend((split, qid) for qid in rng.sample(ids, per_task_split))
    return sorted(selected)


def build_sample(cfg: ExperimentConfig) -> list[Path]:
    """Sample from the official test set, write the committed ID list, and materialize JSONs."""
    questions_by_split = {
        split: read_questions(_require_raw_file(official_question_path(cfg, split)))
        for split in sorted(cfg.data.splits)
    }
    pairs = stratified_sample(questions_by_split, cfg.data.per_task_split, cfg.experiment.seed)
    formatted = [format_key(split, qid) for split, qid in pairs]
    ids_path = sample_ids_path(cfg)
    if ids_path.is_file():
        if read_ids(ids_path) != formatted:
            raise ConfigError(
                f"{ids_path} already exists with different sample IDs; refusing to overwrite "
                "a committed ID list (run with --rebuild to materialize from it instead)"
            )
        log.info("sample ID list %s already matches (%d ids), preserving", ids_path, len(formatted))
    else:
        write_ids(ids_path, formatted)
        log.info("wrote %d sample ids to %s", len(formatted), ids_path)
    return materialize_sample(cfg)


def materialize_sample(cfg: ExperimentConfig) -> list[Path]:
    """Rebuild per-split sample JSON files from the committed ID list and verify cell counts."""
    ids_path = sample_ids_path(cfg)
    if not ids_path.is_file():
        raise FileNotFoundError(
            f"{ids_path} not found; run `t3-sample --config <cfg>` to build the ID list first"
        )

    raw_keys = read_ids(ids_path)
    if not raw_keys:
        raise ConfigError(f"{ids_path}: sample ID list is empty")

    valid_splits = set(OFFICIAL_SPLITS)
    selected_splits = set(cfg.data.splits)
    ids_by_split: dict[str, list[str]] = {split: [] for split in cfg.data.splits}
    seen_pairs: set[tuple[str, str]] = set()
    skipped = 0
    for line in raw_keys:
        try:
            split, qid = parse_key(line)
        except ValueError as e:
            raise ConfigError(f"{ids_path}: {e}") from e
        if split not in valid_splits:
            raise ConfigError(
                f"{ids_path}: unknown split {split!r}; expected one of {list(OFFICIAL_SPLITS)}"
            )
        pair = (split, qid)
        if pair in seen_pairs:
            raise ConfigError(f"{ids_path}: duplicate sample key {format_key(split, qid)!r}")
        seen_pairs.add(pair)
        if split not in selected_splits:
            skipped += 1
            continue
        ids_by_split[split].append(qid)

    missing_splits = [split for split in cfg.data.splits if not ids_by_split[split]]
    if missing_splits:
        raise ConfigError(f"{ids_path}: no sample IDs found for split(s) {missing_splits}")
    if skipped:
        log.info(
            "%s: skipped %d sample ID(s) from unselected split(s) (selected: %s)",
            ids_path,
            skipped,
            cfg.data.splits,
        )

    # Validate every split before writing any file so an error never leaves partial outputs.
    prepared: list[tuple[Path, list[Question], Counter[str]]] = []
    for split in cfg.data.splits:
        requested_ids = sorted(ids_by_split[split])

        raw_questions = read_questions(_require_raw_file(official_question_path(cfg, split)))
        by_id = {q.question_id: q for q in raw_questions}
        missing = [qid for qid in requested_ids if qid not in by_id]
        if missing:
            raise ConfigError(
                f"{split}: {len(missing)} sample ID(s) not found in official test set "
                f"(first 5: {missing[:5]})"
            )

        selected = [by_id[qid] for qid in requested_ids]
        counts: Counter[str] = Counter(q.task_type for q in selected)
        unbalanced = {
            task: counts.get(task, 0)
            for task in TASKS
            if counts.get(task, 0) != cfg.data.per_task_split
        }
        if unbalanced:
            raise ConfigError(
                f"{split}: unbalanced sample counts {unbalanced}; "
                f"expected {cfg.data.per_task_split} per task"
            )

        prepared.append((source_question_path(cfg, split), selected, counts))

    written: list[Path] = []
    for out_path, selected, counts in prepared:
        write_questions(out_path, selected)
        summary = ", ".join(f"{task}={counts[task]}" for task in TASKS)
        log.info("materialized %s (%d questions: %s)", out_path, len(selected), summary)
        written.append(out_path)
    return written
