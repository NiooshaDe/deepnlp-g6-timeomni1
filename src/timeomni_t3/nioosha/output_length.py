"""Output length (tokens) and runtime of a finished run. Owner: Nioosha (P1-04).

The inference scripts do not store the output length: an extra field in an output line
would break the ``Prediction`` contract. It is counted afterwards from ``pred_rat`` with the
model's tokenizer, so it works for every run (original and prefilled) and changes nothing.

* Tokens are counted on the whole ``pred_rat``. In a prefilled run this includes the prefill
  (the script reports how many tokens the prefill is, so they can be subtracted).
* TimeOmni-1-7B and Qwen2.5-7B-Instruct share one vocabulary, so the Qwen2.5 tokenizer files
  serve both models.
* Runtime is not measured here: ``t3-infer`` writes ``runtime_min`` to ``run.json``.

Usage::

    python -m timeomni_t3.nioosha.output_length --run-dir outputs/E1_no_reasoning/<run>
"""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from timeomni_t3.common.records import read_predictions
from timeomni_t3.common.schema import TASKS, Prediction
from timeomni_t3.common.upstream import load_run_settings, prediction_files
from timeomni_t3.nioosha.prefill import PREFILL
from timeomni_t3.parsa.testset_analysis import (
    DEFAULT_TOKENIZER_DIR,
    TokenCounter,
    load_token_counter,
)

ALL = "all"


@dataclass(frozen=True)
class LengthStats:
    """Output length of one group of answers, in tokens."""

    n: int
    mean: float
    median: float
    max: int


def output_lengths(preds: Iterable[Prediction], count: TokenCounter) -> dict[str, LengthStats]:
    """Token statistics of ``pred_rat`` per task (in TimeOmni order), then for all answers."""
    by_task: dict[str, list[int]] = {}
    for p in preds:
        by_task.setdefault(p.task_type, []).append(count(p.pred_rat))
    groups = {t: by_task[t] for t in TASKS if t in by_task}
    if groups:
        groups[ALL] = [n for lens in groups.values() for n in lens]
    return {
        name: LengthStats(len(lens), statistics.fmean(lens), statistics.median(lens), max(lens))
        for name, lens in groups.items()
    }


def render(run_dir: Path, count: TokenCounter) -> str:
    """Markdown summary of one run directory: runtime and output length per task."""
    settings = load_run_settings(run_dir)
    proc_total = int(settings.inference.get("proc_total", 1))
    stats = output_lengths(read_predictions(prediction_files(run_dir, proc_total)), count)
    lines = [
        f"Run: `{run_dir.name}` ({settings.model}, {settings.condition}/{settings.level})",
        f"Runtime: {settings.runtime_min:.1f} min for {settings.n_questions} questions (run.json)",
    ]
    if settings.prefill:
        lines.append(f"Prefill: {count(PREFILL)} tokens, included in every count below")
    lines += ["", "| Task | Answers | Mean tokens | Median | Max |", "|---|---|---|---|---|"]
    lines += [
        f"| {name} | {s.n} | {s.mean:.1f} | {s.median:g} | {s.max} |" for name, s in stats.items()
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Output length (tokens) and runtime of a run.")
    ap.add_argument("--run-dir", type=Path, required=True, help="folder with run.json")
    ap.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR)
    args = ap.parse_args(argv)
    count = load_token_counter(args.tokenizer_dir)
    if count is None:
        ap.error(f"{args.tokenizer_dir}/tokenizer.json not found (tokenizer files only)")
    print(render(args.run_dir, count), end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
