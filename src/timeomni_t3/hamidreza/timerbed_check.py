"""Recompute the TimerBed counts in ``notes/hamidreza/mmts-bench-feasibility.md``.

Standard library only (``tokenizers`` for the optional token counts). Run from the repository
root, with the three test files of TimerBed commit ``e688d84`` in one folder:

    python -m timeomni_t3.hamidreza.timerbed_check data/raw/timerbed [tokenizer.json]

It prints, per file, the SHA-256, the number of items, the items per class label, the
``@problemName`` header, the rows written in scientific notation and, with a tokenizer, the token
counts of the raw series (the data line without its label; no question, options, chat template
or output budget).
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

FILES = ("HAR_TEST.ts", "CTU_TEST.ts", "TEE_TEST.ts")
_SCI = re.compile(r"\d[eE][+-]?\d")


def series_rows(path: Path) -> list[tuple[str, str]]:
    """``(series, label)`` per data line of a ``.ts`` file (headers and comments skipped)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith(("@", "#")):
            series, label = line.rsplit(":", 1)
            rows.append((series, label.strip()))
    return rows


def header(path: Path, key: str) -> str | None:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.split(maxsplit=1)[:1] == [key]:
            return line.split(maxsplit=1)[1].strip() if " " in line else ""
    return None


def check_file(path: Path) -> dict[str, Any]:
    rows = series_rows(path)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "items": len(rows),
        "per_class": dict(sorted(Counter(label for _, label in rows).items())),
        "problem_name": header(path, "@problemName"),
        "scientific_notation_rows": sum(bool(_SCI.search(s)) for s, _ in rows),
    }


def tokens(tokenizer: str, path: Path) -> dict[str, float]:
    from tokenizers import Tokenizer  # type: ignore[import-not-found,unused-ignore]

    encode = Tokenizer.from_file(tokenizer).encode
    n = [len(encode(s).ids) for s, _ in series_rows(path)]
    return {"mean": round(statistics.mean(n)), "median": statistics.median(n), "max": max(n)}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (1, 2):
        print("usage: timerbed_check FOLDER [TOKENIZER_JSON]", file=sys.stderr)
        return 2
    folder = Path(args[0])
    missing = [str(folder / f) for f in FILES if not (folder / f).is_file()]
    if len(args) == 2 and not Path(args[1]).is_file():
        missing.append(args[1])
    if missing:
        print(f"error: not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    report: dict[str, Any] = {}
    for f in FILES:
        report[f] = check_file(folder / f)
        if len(args) == 2:
            report[f]["series_tokens"] = tokens(args[1], folder / f)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
