"""The shared results table, ``results/results.csv`` (committed).

Every scored run adds rows here: one per model × condition × level × seed × task × split,
with the score on valid answers (``score``) and on all answers (``score_all``). The columns
are :data:`~timeomni_t3.common.schema.RESULT_COLUMNS`; each row is a validated
:class:`~timeomni_t3.common.schema.ResultRow`.

Rows are never overwritten silently: appending a row whose key already exists is an error.
If a run was redone on purpose, delete the old row in the same PR and say why.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from timeomni_t3.common.records import atomic_write, short_error
from timeomni_t3.common.schema import RESULT_COLUMNS, ResultRow


class ResultsError(ValueError):
    pass


def read_results(path: str | Path) -> list[ResultRow]:
    """Read and validate the table. A missing file is an empty table."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != RESULT_COLUMNS:
            raise ResultsError(
                f"{path}: header {reader.fieldnames} != expected {list(RESULT_COLUMNS)}"
            )
        rows = []
        for line_no, raw in enumerate(reader, start=2):
            try:
                rows.append(ResultRow.model_validate(raw))
            except ValidationError as e:
                raise ResultsError(f"{path}:{line_no}: {short_error(e)}") from e
    _check_unique(path, rows)
    return rows


def append_results(path: str | Path, rows: Iterable[ResultRow]) -> int:
    """Append rows (atomic rewrite of the whole file); return how many were added."""
    existing = read_results(path)
    new = list(rows)
    _check_unique(path, existing + new)
    write_results(path, existing + new)
    return len(new)


def write_results(path: str | Path, rows: Iterable[ResultRow]) -> int:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=RESULT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    n = 0
    for r in rows:
        writer.writerow(r.model_dump(mode="json"))
        n += 1
    atomic_write(Path(path), buf.getvalue())
    return n


def _check_unique(path: str | Path, rows: list[ResultRow]) -> None:
    seen: set[tuple[Any, ...]] = set()
    for r in rows:
        if r.key in seen:
            raise ResultsError(
                f"{path}: a row for {dict(zip(RESULT_COLUMNS[:9], r.key, strict=False))}, "
                f"metric {r.metric} already exists. Delete the old row on purpose if you re-ran."
            )
        seen.add(r.key)
