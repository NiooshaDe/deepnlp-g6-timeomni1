"""Bind the files of a run folder to each other: ``manifest.json`` (issue #58).

``t3-stats`` compares two ``scores.json`` files question by question. ``run.json`` says which
questions a run answered, but nothing says that the ``scores.json`` in a run folder was made
from the answers in that folder: a scores file copied from another level's folder pairs
without an error, because both levels come from the same original questions.

So ``t3-score`` writes ``manifest.json`` next to ``scores.json`` when it has scored a run::

    {"run": "<run folder name>",
     "settings_sha256": "<hash of run.json without the runtime>",
     "question_sha256": "<the question file's hash, from run.json>",
     "files": {"outputs0.json": "<sha256>", "scores.json": "<sha256>"}}

and ``t3-stats`` (and ``t3-score`` when it scores a run again) refuse a run folder whose files
no longer match it. A manifest is written only by ``t3-score``; to accept changed files on
purpose, delete ``manifest.json`` and score the run again.

The manifest is a separate file and not a field of ``RunSettings``: ``run.json`` is written
before the answers exist, and the shared contract stays unchanged.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from timeomni_t3.common.records import atomic_write, file_sha256, short_error
from timeomni_t3.common.schema import RunSettings

log = logging.getLogger(__name__)

MANIFEST_FILE = "manifest.json"
RUN_FILE = "run.json"
SCORES_FILE = "scores.json"


class ManifestError(RuntimeError):
    pass


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run: str
    settings_sha256: str
    question_sha256: str
    files: dict[str, str]


def settings_sha256(settings: RunSettings) -> str:
    """Hash of the run settings that identify a run (the runtime is left out: it grows)."""
    text = json.dumps(settings.identity(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _settings(run_dir: Path) -> RunSettings:
    path = run_dir / RUN_FILE
    if not path.is_file():
        raise ManifestError(f"{path} not found: every scores.json needs the run.json of its run")
    try:
        return RunSettings.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as e:
        raise ManifestError(f"{path}: {short_error(e)}") from e


def _answer_files(run_dir: Path) -> list[Path]:
    """``outputs0.json``, ``outputs1.json``, … in process order."""
    files = [p for p in run_dir.glob("outputs*.json") if p.stem[len("outputs") :].isdigit()]
    return sorted(files, key=lambda p: int(p.stem[len("outputs") :]))


def build_manifest(run_dir: Path) -> Manifest:
    """Hash the answers and the scores of a scored run folder."""
    settings = _settings(run_dir)
    scores = run_dir / SCORES_FILE
    answers = _answer_files(run_dir)
    if not scores.is_file() or not answers:
        raise ManifestError(f"{run_dir}: needs outputs*.json and {SCORES_FILE} (run t3-score)")
    return Manifest(
        run=run_dir.name,
        settings_sha256=settings_sha256(settings),
        question_sha256=settings.question_sha256,
        files={p.name: file_sha256(p) for p in [*answers, scores]},
    )


def write_manifest(run_dir: Path) -> Path:
    """Called by ``t3-score`` after ``get_score.py`` has written ``scores.json``."""
    path = run_dir / MANIFEST_FILE
    atomic_write(path, build_manifest(run_dir).model_dump_json(indent=2) + "\n")
    return path


def read_manifest(run_dir: Path) -> Manifest:
    path = run_dir / MANIFEST_FILE
    if not path.is_file():
        raise ManifestError(
            f"{path} not found: this run was scored before manifests existed, or the file was "
            "removed. Score it again (`t3-score … --no-append` if its rows are already in the "
            "results table)."
        )
    try:
        return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as e:
        raise ManifestError(f"{path}: {short_error(e)}") from e


def _how_to_accept(run_dir: Path) -> str:
    return f"If the change is on purpose, delete {run_dir / MANIFEST_FILE} and score the run again."


def check_run_identity(run_dir: Path, manifest: Manifest) -> None:
    """The folder and its ``run.json`` are the ones the manifest was written for."""
    if manifest.run != run_dir.name:
        raise ManifestError(
            f"{run_dir}: its manifest was written for the run folder {manifest.run!r}. "
            "Files were copied between run folders."
        )
    if settings_sha256(_settings(run_dir)) != manifest.settings_sha256:
        raise ManifestError(
            f"{run_dir / RUN_FILE} changed after the run was scored. {_how_to_accept(run_dir)}"
        )


def check_answers_unchanged(run_dir: Path) -> None:
    """Before scoring a run again: its answers must be the ones scored last time.

    A run folder without a manifest (never scored, or scored before manifests existed) passes.
    """
    if not (run_dir / MANIFEST_FILE).is_file():
        return
    manifest = read_manifest(run_dir)
    check_run_identity(run_dir, manifest)
    for name, expected in manifest.files.items():
        if name == SCORES_FILE:
            continue  # about to be written again
        _check_file(run_dir, name, expected, required=True)


def check_manifest(run_dir: Path) -> Manifest:
    """Before using a ``scores.json``: it belongs to this run folder and to its answers.

    ``scores.json`` must be there and match. The answer files are checked when they are there;
    a folder that holds only the scores (a copy sent to a teammate) passes with a warning.
    """
    manifest = read_manifest(run_dir)
    check_run_identity(run_dir, manifest)
    if SCORES_FILE not in manifest.files:
        raise ManifestError(f"{run_dir / MANIFEST_FILE}: no entry for {SCORES_FILE}")
    for name, expected in manifest.files.items():
        _check_file(run_dir, name, expected, required=name == SCORES_FILE)
    return manifest


def _check_file(run_dir: Path, name: str, expected: str, *, required: bool) -> None:
    path = run_dir / name
    if not path.is_file():
        if required:
            raise ManifestError(f"{path} not found, but {MANIFEST_FILE} lists it")
        log.warning("%s is not here: its hash could not be checked against the manifest", path)
        return
    found = file_sha256(path)
    if found != expected:
        raise ManifestError(
            f"{path} does not match its run: SHA-256 {found[:12]}…, the manifest has "
            f"{expected[:12]}…. {_how_to_accept(run_dir)}"
        )
