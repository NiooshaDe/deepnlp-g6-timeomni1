"""Read / write / validate question, prediction and score files.

The formats mirror upstream TimeOmni-1 so its scripts run on our files unchanged:

* question files are **JSON arrays** (``timeomni1_id_test.json``);
* upstream ``eval/inference.py`` writes **JSONL** (one :class:`Prediction` per line);
* upstream ``eval/get_score.py`` writes a JSON array ``[{task: TaskScore…}, ScoredItem…]``.

Readers accept both a JSON array and JSONL. Every error names ``path:row:`` (row = line for
JSONL, 1-based item for arrays) and the field. Writers are atomic.

Example::

    from timeomni_t3.common import Question, read_questions, write_questions

    qs = read_questions("data/raw/timeomni/timeomni1_id_test.json")   # validated
    write_questions("data/questions/copy.json", qs)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from timeomni_t3.common.schema import Prediction, Question, ScoredItem, TaskScore

T = TypeVar("T", bound=BaseModel)


class RecordError(ValueError):
    """A record in a file is malformed or violates the contract."""

    def __init__(self, path: Path | str, row: int, message: str):
        self.path = Path(path)
        self.row = row
        super().__init__(f"{path}:{row}: {message}")


def _raw_rows(path: Path) -> Iterator[tuple[int, Any]]:
    """Yield ``(row, obj)`` from a JSON array or a JSONL file (blank lines skipped)."""
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise RecordError(path, e.lineno, f"invalid JSON: {e.msg}") from e
        yield from enumerate(data, start=1)
        return
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            yield line_no, json.loads(line)
        except json.JSONDecodeError as e:
            raise RecordError(path, line_no, f"invalid JSON: {e.msg}") from e


def iter_records(path: str | Path, model: type[T]) -> Iterator[T]:
    """Yield validated records one by one."""
    path = Path(path)
    for row, obj in _raw_rows(path):
        if not isinstance(obj, dict):
            raise RecordError(path, row, f"expected an object, got {type(obj).__name__}")
        try:
            yield model.model_validate(obj)
        except ValidationError as e:
            raise RecordError(path, row, short_error(e)) from e


def read_records(path: str | Path, model: type[T], *, unique_ids: bool = True) -> list[T]:
    """Read a whole file. By default also checks that ``question_id`` is unique in it."""
    records = list(iter_records(path, model))
    if unique_ids:
        _check_unique(path, records)
    return records


def read_questions(path: str | Path) -> list[Question]:
    return read_records(path, Question)


def read_predictions(paths: Iterable[str | Path]) -> list[Prediction]:
    """Read the per-process files of one run (``outputs0.json``, ``outputs1.json``…)."""
    records: list[Prediction] = []
    last: str | Path = ""
    for p in paths:
        records.extend(iter_records(p, Prediction))
        last = p
    _check_unique(last, records)
    return records


def read_scores(path: str | Path) -> tuple[dict[str, TaskScore], list[ScoredItem]]:
    """Read a ``get_score.py`` output: per-task summaries (incl. ``overall``) and items."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        raise RecordError(path, 1, "expected [ {task: summary, …}, item, … ]")
    summary: dict[str, TaskScore] = {}
    for task, obj in data[0].items():
        try:
            summary[task] = TaskScore.model_validate(obj)
        except ValidationError as e:
            raise RecordError(path, 1, f"{task}: {short_error(e)}") from e
    items = []
    for row, obj in enumerate(data[1:], start=2):
        try:
            items.append(ScoredItem.model_validate(obj))
        except ValidationError as e:
            raise RecordError(path, row, short_error(e)) from e
    _check_unique(path, items)
    return summary, items


def write_questions(path: str | Path, questions: Iterable[Question]) -> int:
    """Write questions as a JSON array (upstream reads them with ``json.load``)."""
    rows = [q.model_dump(mode="json", exclude_none=True) for q in questions]
    atomic_write(Path(path), json.dumps(rows, ensure_ascii=False))
    return len(rows)


def write_jsonl(path: str | Path, records: Iterable[BaseModel]) -> int:
    """Write one compact JSON object per line (UTF-8). Returns the count."""
    lines = [json.dumps(r.model_dump(mode="json"), ensure_ascii=False) for r in records]
    atomic_write(Path(path), "".join(f"{line}\n" for line in lines))
    return len(lines)


def detect_model(path: str | Path) -> type[Question] | type[Prediction] | type[ScoredItem]:
    """Guess the record type from the first record: a ``get_score.py`` summary or ``reward``
    ⇒ scored, ``pred_rat`` ⇒ prediction, otherwise question.

    Invalid JSON raises :class:`RecordError` with ``path:row``, like the readers.
    """
    first: Any = next((obj for _, obj in _raw_rows(Path(path))), {})
    if not isinstance(first, dict):
        return Question
    is_summary = bool(first) and "question_id" not in first
    if "reward" in first or (is_summary and all(isinstance(v, dict) for v in first.values())):
        return ScoredItem
    return Prediction if "pred_rat" in first else Question


def validate_file(path: str | Path, model: type[BaseModel] | None = None) -> int:
    """Validate a file fully; return the number of records or raise :class:`RecordError`."""
    model = model or detect_model(path)
    if model is ScoredItem:
        return len(read_scores(path)[1])
    return len(read_records(path, model))


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    """Write to ``<path>.tmp`` and rename, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _check_unique(path: str | Path, records: list[Any]) -> None:
    seen: set[str] = set()
    for i, r in enumerate(records, start=1):
        if r.question_id in seen:
            raise RecordError(path, i, f"duplicate question_id {r.question_id!r}")
        seen.add(r.question_id)


def short_error(e: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(x) for x in err['loc']) or '<root>'}: {err['msg']}" for err in e.errors()
    )
