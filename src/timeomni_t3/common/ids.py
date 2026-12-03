"""Committed id lists: the shared stratified sample and the Extension B samples.

Question files are data and are never committed, so a sample is committed as an id list in
``data/splits/`` (one ``<split>:<question_id>`` per line). Everyone rebuilds the same question
file from it, and every condition is run on exactly the same questions.

Writing the list is done once, by the sample's owner, with a fixed seed. Never rewrite a list
after results exist: add a new file name instead.
"""

from __future__ import annotations

from pathlib import Path


def format_key(split: str, question_id: str) -> str:
    """``("id", "1_causality_discovery_test")`` → ``"id:1_causality_discovery_test"``."""
    if ":" in split or not split.strip() or not question_id.strip():
        raise ValueError(f"bad key: split={split!r}, question_id={question_id!r}")
    return f"{split}:{question_id}"


def parse_key(line: str) -> tuple[str, str]:
    """Inverse of :func:`format_key`."""
    split, sep, qid = line.strip().partition(":")
    if not sep or not split or not qid:
        raise ValueError(f"expected <split>:<question_id>, got {line!r}")
    return split, qid


def write_ids(path: str | Path, ids: list[str]) -> None:
    """Write one id per line (parent directories are created)."""
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")


def read_ids(path: str | Path) -> list[str]:
    """Read an id list; surrounding whitespace is stripped and blank lines are skipped."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]
