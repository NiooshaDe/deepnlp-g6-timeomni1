"""P4-01 · Both models on the same Task 4 (decision making) questions, from E0 scored runs.

The runs are loaded and checked by :mod:`timeomni_t3.hamidreza.task4_analysis`, the questions are
read by :mod:`timeomni_t3.hamidreza.task4_errors`. Scores are never changed. For each split:

* the questions only one model gets right, the accuracy difference and the exact McNemar test
  (``shared.stats``). The test treats questions as independent, although some share load history;
* how often each model picks an option that charges at peak or discharges off-peak, next to the
  rate of a random pick;
* in how many answers a text search finds a written sum such as ``1.2 + 3.4 = 4.6``. It describes
  the text only: an answer without a written sum may still have compared amounts.

The answers' reading of the discharge hours is not compared. That text check follows the answer
layout of TimeOmni-1-7B and misses answers that describe a whole period in words.

Run: ``python -m timeomni_t3.hamidreza.task4_compare --config configs/e0_reproduction.yaml``.
Writes ``task4_compare.md`` next to the ``task4_analysis`` output (not tracked).
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import atomic_write
from timeomni_t3.hamidreza.task4_analysis import AnalysisError, Answer, load_run
from timeomni_t3.hamidreza.task4_errors import parse_question
from timeomni_t3.shared.stats import PairingError, mcnemar

_SUM = re.compile(r"[0-9.]+[^=+]{0,8}[+][^=]{1,80}=")


def _correct(a: Answer) -> bool:
    return a.predicted == a.question.response


def _text(a: Answer) -> str:
    return a.item.pred_rat if a.item else ""


def compare_split(first: Sequence[Answer], second: Sequence[Answer]) -> dict[str, Any]:
    """Compare two runs of the same questions in the same order; a missing answer is wrong."""
    ids = [a.question.question_id for a in first]
    if not ids or ids != [a.question.question_id for a in second]:
        raise AnalysisError("the two runs do not hold the same questions in the same order")
    n = len(ids)
    problems = [parse_question(a.question) for a in first]
    x = np.array([_correct(a) for a in first], dtype=bool)
    y = np.array([_correct(a) for a in second], dtype=bool)
    only_first, only_second, p = mcnemar(x, y)
    return {
        "n": n,
        "only_first": only_first,
        "only_second": only_second,
        "both": int(np.sum(x & y)),
        "neither": int(np.sum(~x & ~y)),
        "difference": 100 * (only_first - only_second) / n,
        "p": p,
        "random_breaks_rule": 100 * sum(1 - len(q.usable) / len(q.options) for q in problems) / n,
        "breaks_rule": [
            sum(
                a.predicted in q.options and a.predicted not in q.usable
                for a, q in zip(run, problems, strict=True)
            )
            for run in (first, second)
        ],
        "written_sum": [sum(bool(_SUM.search(_text(a))) for a in run) for run in (first, second)],
    }


def render(result: dict[str, dict[str, Any]], first: str, second: str) -> str:
    note = (
        "Written by `python -m timeomni_t3.hamidreza.task4_compare`. Descriptive, except for the "
        "exact McNemar test, which treats the questions as independent."
    )
    head = (
        f"| split | n | only {first} right | only {second} right | both | neither "
        "| difference, points | McNemar p |"
    )
    lines = ["# Task 4 (decision making): both models on the same questions", "", note, "", head]
    lines.append("|---|---|---|---|---|---|---|---|")
    for split, r in result.items():
        lines.append(
            f"| {split} | {r['n']} | {r['only_first']} | {r['only_second']} | {r['both']} "
            f"| {r['neither']} | {r['difference']:+.1f} | {r['p']:.2g} |"
        )
    head = (
        "| split | model | picks an option that breaks the price rule | random pick % "
        "| answers with a written sum |"
    )
    lines += ["", head, "|---|---|---|---|---|"]
    for split, r in result.items():
        for i, model in enumerate((first, second)):
            k = r["breaks_rule"][i]
            lines.append(
                f"| {split} | {model} | {k} ({100 * k / r['n']:.1f} %) "
                f"| {r['random_breaks_rule']:.1f} | {r['written_sum'][i]} |"
            )
    return "\n".join(lines) + "\n"


def analyse(cfg: ExperimentConfig, *, out: Path, allow_missing: bool = False) -> Path:
    if len(cfg.model.names) != 2:
        raise AnalysisError("the comparison needs exactly two models in model.names")
    first, second = cfg.model.names
    result = {
        split: compare_split(
            *(
                load_run(
                    cfg, run_path(cfg, split, m), model=m, split=split, allow_missing=allow_missing
                )
                for m in (first, second)
            )
        )
        for split in cfg.data.splits
    }
    path = out / "task4_compare.md"
    atomic_write(path, render(result, first, second))
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P4-01 Task 4, both models (Hamidreza).")
    ap.add_argument("--config", default="configs/e0_reproduction.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=None, help="default: <run dir of the config>/task4_analysis")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
        out = Path(args.out) if args.out else cfg.run_dir / "task4_analysis"
        path = analyse(cfg, out=out, allow_missing=args.allow_missing)
    except (AnalysisError, PairingError) as e:
        print(f"error: {e}")
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
