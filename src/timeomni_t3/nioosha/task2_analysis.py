"""Reproduction analysis of Task 2, Causality Discovery.  **Owner: Nioosha (P1-03).**

Reads the scored reproduction runs (``scores.json`` in each E0 run folder) and writes Markdown
tables (counts only, never question text or model output) to
``notes/nioosha/p1-03-task2-tables.md``:

1. our accuracy and success rate next to the paper's, per model × split;
2. gold relation × predicted relation (the options are shuffled per question, so letters are
   turned into "not causal", "first → second", "second → first");
3. how often the model gives the same answer as the no-model rule "the series with the smaller
   mean is the cause" (Parsa's P2-01 baseline), and its accuracy with and without the rule;
4. error types of the wrong answers;
5. answer format and length;
6. the ids of a fixed sample of wrong answers to read by hand (seed from the config).

A run that is not scored yet is listed as missing and skipped, so the tables can be written
before every run is finished.

Run (needs the scored runs in ``output.dir``; the tokenizer is optional)::

    python -m timeomni_t3.nioosha.task2_analysis --config configs/e0_reproduction.yaml

The predicted letter is taken from ``pred_rat`` the same way as upstream ``eval/utils.py``
(``extract_answer`` + letters only); section 5 counts how often that disagrees with the
``reward`` in ``scores.json`` (expected: 0).
"""

from __future__ import annotations

import argparse
import random
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import atomic_write, read_scores
from timeomni_t3.common.schema import ScoredItem
from timeomni_t3.parsa.testset_analysis import (
    FIRST_CAUSES,
    NOT_CAUSAL,
    SECOND_CAUSES,
    causal_relation,
    load_token_counter,
    mean_rule,
)
from timeomni_t3.shared.problem_parser import parse_text

TASK = "causality_discovery"
SCORES_FILE = "scores.json"
DEFAULT_OUT = "notes/nioosha/p1-03-task2-tables.md"
DEFAULT_TOKENIZER_DIR = ".hf/tokenizers/qwen2.5-7b-instruct"
SAMPLE_SIZE = 30
LONG_ANSWER_TOKENS = 4096

RELATIONS = (NOT_CAUSAL, FIRST_CAUSES, SECOND_CAUSES)
INVALID, OTHER = "invalid", "other text"

# Paper, Task 2: accuracy on valid answers / success rate, %.
OFFICIAL: dict[tuple[str, str], tuple[float, float]] = {
    ("timeomni-1-7b", "id"): (69.3, 99.8),
    ("timeomni-1-7b", "ood"): (64.0, 99.8),
    ("qwen2.5-7b-instruct", "id"): (21.6, 99.8),
    ("qwen2.5-7b-instruct", "ood"): (26.3, 100.0),
}

# Error types (wrong valid answers, and invalid answers).
MISSED_NOT_CAUSAL = "gold not causal, model gave a direction"
FALSE_NOT_CAUSAL = "gold causal, model said not causal"
REVERSED_WITH_RULE = "direction reversed, same as the mean rule"
REVERSED_AGAINST_RULE = "direction reversed, against the mean rule"
NO_ANSWER = "no valid answer"
ERROR_TYPES = (
    MISSED_NOT_CAUSAL,
    FALSE_NOT_CAUSAL,
    REVERSED_WITH_RULE,
    REVERSED_AGAINST_RULE,
    NO_ANSWER,
)

TokenCounter = Callable[[str], int]

# Same two steps as upstream eval/utils.py (extract_answer, then letters and spaces only).
_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_NOT_LETTERS = re.compile(r"[^a-zA-Z\s]")
_FIRST_NAME = re.compile(r"The time series of (\S+) is:? \[")


@dataclass(frozen=True)
class Answer:
    """One scored Task 2 answer with letters turned into relations."""

    item: ScoredItem
    gold: str
    predicted: str  # a relation, INVALID or OTHER
    rule: str  # what the smaller-mean rule answers (never NOT_CAUSAL)
    letter: str | None  # extracted answer text, upper case (None if nothing was extracted)

    @property
    def correct(self) -> bool:
        return self.predicted == self.gold

    @property
    def valid(self) -> bool:
        return self.predicted != INVALID


@dataclass(frozen=True)
class Run:
    model: str
    split: str
    answers: tuple[Answer, ...]
    unreadable: int  # Task 2 questions whose series or options could not be parsed


# ---------------------------------------------------------------- reading


def extract_letter(pred_rat: str) -> str | None:
    """The answer as the official scorer compares it (upper case), or None if invalid."""
    m = _ANSWER.search(pred_rat)
    if not m:
        return None
    text = _NOT_LETTERS.sub("", m.group(1).strip()).strip().upper()
    return text or None


def to_answer(item: ScoredItem) -> Answer | None:
    """Turn gold and predicted letters into relations; None if the question is unreadable."""
    parsed = parse_text(item.problem, choice=True)
    names = _FIRST_NAME.findall(item.problem)
    if len(parsed.series) != 2 or len(names) != 2 or not parsed.options:
        return None
    relations = {k: causal_relation(v, names[0]) for k, v in parsed.options.items()}
    gold = relations.get(item.response.strip().upper())
    if gold is None:
        return None
    letter = extract_letter(item.pred_rat)
    predicted = INVALID if letter is None else relations.get(letter) or OTHER
    first, second = (s.values for s in parsed.series)
    return Answer(item, gold, predicted, mean_rule(first, second), letter)


def load_run(cfg: ExperimentConfig, split: str, model: str) -> Run | None:
    """The Task 2 answers of one scored run; None if the run has no ``scores.json`` yet."""
    path = run_path(cfg, split, model) / SCORES_FILE
    if not path.is_file():
        return None
    _, items = read_scores(path)
    answers = [to_answer(i) for i in items if i.task_type == TASK]
    kept = tuple(a for a in answers if a is not None)
    return Run(model, split, kept, len(answers) - len(kept))


def error_type(a: Answer) -> str | None:
    """The error type of a wrong or invalid answer; None for a correct one."""
    if a.correct:
        return None
    if a.predicted in (INVALID, OTHER):
        return NO_ANSWER
    if a.gold == NOT_CAUSAL:
        return MISSED_NOT_CAUSAL
    if a.predicted == NOT_CAUSAL:
        return FALSE_NOT_CAUSAL
    return REVERSED_WITH_RULE if a.predicted == a.rule else REVERSED_AGAINST_RULE


def sample_wrong(run: Run, seed: int, n: int = SAMPLE_SIZE) -> list[Answer]:
    """A fixed sample of wrong (valid) answers to read by hand, in question-id order."""
    wrong = sorted(
        (a for a in run.answers if a.valid and not a.correct), key=lambda a: a.item.question_id
    )
    picked = random.Random(seed).sample(wrong, min(n, len(wrong)))
    return sorted(picked, key=lambda a: a.item.question_id)


# ---------------------------------------------------------------- helpers


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _cell(x: object) -> str:
    return f"{x:.1f}" if isinstance(x, float) else str(x)


def _pct(part: float, whole: float) -> float | str:
    return 100 * part / whole if whole else "–"


def _name(run: Run) -> str:
    return f"{run.model}, {run.split.upper()}"


# ---------------------------------------------------------------- sections


def section_scores(runs: list[Run], missing: list[tuple[str, str]]) -> str:
    rows = []
    for r in runs:
        n = len(r.answers) + r.unreadable
        valid = [a for a in r.answers if a.valid]
        right = sum(a.correct for a in r.answers)
        paper = OFFICIAL.get((r.model, r.split))
        acc = _pct(right, len(valid))
        gap = acc - paper[0] if paper and isinstance(acc, float) else "–"
        rows.append(
            [
                r.model,
                r.split.upper(),
                n,
                acc,
                paper[0] if paper else "–",
                f"{gap:+.1f}" if isinstance(gap, float) else gap,
                _pct(len(valid), n),
                paper[1] if paper else "–",
                _pct(right, n),
            ]
        )
    rows += [[m, s.upper(), "–", "not scored yet", *["–"] * 5] for s, m in missing]
    text = _table(
        [
            "model",
            "split",
            "questions",
            "accuracy (valid), %",
            "paper",
            "gap",
            "success rate, %",
            "paper",
            "accuracy (all), %",
        ],
        rows,
    )
    return (
        "## 1. Our scores and the paper's\n\n"
        "Accuracy (valid) counts only answers the official scorer could read, as the paper "
        "does; accuracy (all) counts an unreadable answer as wrong. Chance is 33.3 % "
        "(3 options).\n\n" + text
    )


def section_confusion(runs: list[Run]) -> str:
    parts = ["## 2. Gold relation and predicted relation\n\nRows: gold. Columns: model answer."]
    for r in runs:
        counts = Counter((a.gold, a.predicted) for a in r.answers)
        columns = [*RELATIONS, INVALID, OTHER]
        rows = []
        for gold in RELATIONS:
            total = sum(counts[(gold, c)] for c in columns)
            rows.append(
                [
                    gold,
                    *(counts[(gold, c)] for c in columns),
                    total,
                    _pct(counts[(gold, gold)], total),
                ]
            )
        n = len(r.answers)
        said = [sum(counts[(g, c)] for g in RELATIONS) for c in columns]
        rows.append(["**all**", *said, n, _pct(sum(a.correct for a in r.answers), n)])
        rows.append(["share of answers, %", *(_pct(x, n) for x in said), "", ""])
        parts.append(
            f"### {_name(r)}\n\n"
            + _table(["gold \\ answer", *columns, "total", "correct, %"], rows)
        )
    return "\n\n".join(parts)


def section_rule(runs: list[Run]) -> str:
    rows = []
    for r in runs:
        valid = [a for a in r.answers if a.valid]
        same = [a for a in valid if a.predicted == a.rule]
        other_direction = [a for a in valid if a.predicted in RELATIONS[1:] and a not in same]
        not_causal = [a for a in valid if a.predicted == NOT_CAUSAL]
        rows.append(
            [
                _name(r),
                _pct(sum(a.rule == a.gold for a in r.answers), len(r.answers)),
                _pct(len(same), len(valid)),
                _pct(sum(a.correct for a in same), len(same)),
                _pct(len(other_direction), len(valid)),
                _pct(sum(a.correct for a in other_direction), len(other_direction)),
                _pct(len(not_causal), len(valid)),
                _pct(sum(a.correct for a in not_causal), len(not_causal)),
            ]
        )
    return (
        "## 3. The model and the smaller-mean rule\n\n"
        'The rule answers "the series with the smaller mean is the cause" for every question '
        'and never "not causal". Shares are of the valid answers.\n\n'
        + _table(
            [
                "run",
                "rule accuracy, %",
                "same as rule, %",
                "… correct, %",
                "other direction, %",
                "… correct, %",
                "not causal, %",
                "… correct, %",
            ],
            rows,
        )
    )


def section_errors(runs: list[Run]) -> str:
    rows = []
    for r in runs:
        counts = Counter(t for a in r.answers if (t := error_type(a)))
        total = sum(counts.values())
        rows.append(
            [
                _name(r),
                total,
                *(f"{counts[t]} ({_cell(_pct(counts[t], total))} %)" for t in ERROR_TYPES),
            ]
        )
    return (
        "## 4. Error types\n\nEvery answer that is not correct, by type "
        "(share of the run's errors).\n\n" + _table(["run", "errors", *ERROR_TYPES], rows)
    )


def section_format(runs: list[Run], counter: TokenCounter | None) -> str:
    rows = []
    for r in runs:
        letters = Counter(a.letter for a in r.answers if a.letter)
        single = sum(n for k, n in letters.items() if len(k) == 1)
        disagree = sum(a.correct != (a.item.reward == 1.0) for a in r.answers)
        row: list[object] = [
            _name(r),
            sum(not a.valid for a in r.answers),
            sum(letters.values()) - single,
            ", ".join(f"{k} {letters[k]}" for k in sorted(letters) if len(k) == 1),
            disagree,
            r.unreadable,
        ]
        if counter:
            lengths = [counter(a.item.pred_rat) for a in r.answers]
            row += [
                statistics.fmean(lengths) if lengths else "–",
                int(statistics.median(lengths)) if lengths else "–",
                max(lengths, default="–"),
                sum(x >= LONG_ANSWER_TOKENS for x in lengths),
            ]
        rows.append(row)
    headers = [
        "run",
        "invalid",
        "valid, not a single letter",
        "answer letters",
        "differs from official reward",
        "unreadable questions",
    ]
    if counter:
        headers += [
            "answer tokens, mean",
            "median",
            "max",
            f"answers ≥ {LONG_ANSWER_TOKENS:,} tokens",
        ]
    note = "" if counter else "\n\nNo tokenizer found: answer lengths are not counted."
    return "## 5. Answer format and length\n\n" + _table(headers, rows) + note


def section_sample(runs: list[Run], seed: int) -> str:
    parts = [
        (
            f"## 6. Wrong answers to read by hand\n\nUp to {SAMPLE_SIZE} wrong valid answers "
            f"per run, drawn with seed {seed}. Ids only: the answers are in the run folder."
        )
    ]
    for r in runs:
        picked = sample_wrong(r, seed)
        types = Counter(error_type(a) for a in picked)
        summary = "; ".join(f"{types[t]} × {t}" for t in ERROR_TYPES if types[t])
        ids = ", ".join(f"`{a.item.question_id}`" for a in picked)
        parts.append(f"### {_name(r)}\n\n{len(picked)} answers ({summary}).\n\n{ids}")
    return "\n\n".join(parts)


def render(
    runs: list[Run], missing: list[tuple[str, str]], counter: TokenCounter | None, seed: int
) -> str:
    head = (
        "# Task 2 · Causality Discovery: reproduction tables (P1-03)\n\n"
        "Written by `python -m timeomni_t3.nioosha.task2_analysis`; do not edit by hand. "
        "All Task 2 questions are in one domain (Hydrology), so there is no breakdown by "
        "domain: the breakdowns are ID vs OOD and gold relation."
    )
    sections = [head, section_scores(runs, missing)]
    if runs:
        sections += [
            section_confusion(runs),
            section_rule(runs),
            section_errors(runs),
            section_format(runs, counter),
            section_sample(runs, seed),
        ]
    return "\n\n".join(sections) + "\n"


# ---------------------------------------------------------------- entry points


def analyse(
    cfg: ExperimentConfig,
    *,
    tokenizer_dir: str | Path = DEFAULT_TOKENIZER_DIR,
    out: str | Path = DEFAULT_OUT,
    counter: TokenCounter | None = None,
) -> Path:
    """Write the tables for every scored run of the config; return their path."""
    runs, missing = [], []
    for model in cfg.model.names:
        for split in cfg.data.splits:
            run = load_run(cfg, split, model)
            if run is None:
                missing.append((split, model))
            else:
                runs.append(run)
    counter = counter or load_token_counter(tokenizer_dir)
    path = Path(out)
    atomic_write(path, render(runs, missing, counter, cfg.condition.seed))
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P1-03 Task 2 reproduction analysis (Nioosha).")
    ap.add_argument("--config", default="configs/e0_reproduction.yaml")
    ap.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    path = analyse(
        load_config(args.config, args.set), tokenizer_dir=args.tokenizer_dir, out=args.out
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
