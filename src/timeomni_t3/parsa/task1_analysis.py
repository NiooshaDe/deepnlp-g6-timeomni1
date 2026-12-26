"""Reproduction analysis of Task 1, Scenario Understanding (P2-04, owner: Parsa).

Reads the scored reproduction runs (``scores.json`` in each E0 run folder) and writes Markdown
tables (counts and ids only, never question text or model output) to
``notes/parsa/p2-04-task1-tables.md``. Issue #23 asks for: our accuracy and success rate next to
the official ones, the gap explained, a breakdown by domain and ID vs OOD, and error types from
about 30 wrong answers.

Grading follows upstream exactly, so these tables and ``get_score.py`` count the same answers:

* the letter is the first ``<answer>`` tag, letters and spaces only, upper case
  (``eval/utils.py`` ``extract_answer`` + ``compute_reward``); nothing left → no valid answer;
* an output that is exactly ``""`` or ``"null"`` is empty and never scored
  (``get_score.py`` lines 72–74, :func:`timeomni_t3.shared.stats.is_empty_output`);
* success rate = valid answers / answered questions, as ``get_score.py`` computes it (a missing
  answer is not in its file). ``acc_all`` counts every official question, missing ones included,
  so the denominator can't shrink silently.

Before a run is used, :func:`load_run` checks that it is the run it claims to be: ``run.json``
names the TimeOmni benchmark, the ``original`` condition, the expected model and split and the
config's ``max_model_len``; the official file matches revision ``a9ee07f`` (SHA-256); it has the
paper's number of Task 1 questions (200 ID, 899 OOD); every answer belongs to its original
question with the problem unchanged; and ``scores.json``'s own Task 1 summary agrees with its
items. A run without ``scores.json`` is not scored yet and is skipped.

Every answer falls in exactly one class: ``correct``, ``incorrect`` (valid, wrong letter),
``invalid_empty``, ``invalid_unextracted`` (no letter after cleaning) or ``missing``.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import atomic_write, read_scores
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem, TaskScore
from timeomni_t3.parsa.testset_analysis import (
    DEFAULT_TOKENIZER_DIR,
    PAPER_ACC,
    PAPER_TEST_COUNTS,
    Item,
    TokenCounter,
    length_options,
    length_rule,
    load_items,
    load_token_counter,
    prompt_text,
)
from timeomni_t3.shared import stats
from timeomni_t3.shared.problem_parser import parse_problem

TASK = "scenario_understanding"
SCORES_FILE = "scores.json"

CLASSES = ("correct", "incorrect", "invalid_empty", "invalid_unextracted", "missing")
VALID = ("correct", "incorrect")

PAPER_SR: dict[tuple[str, str], float] = {
    ("timeomni-1-7b", "id"): 97.5,
    ("timeomni-1-7b", "ood"): 98.3,
    ("qwen2.5-7b-instruct", "id"): 100.0,
    ("qwen2.5-7b-instruct", "ood"): 100.0,
}
"""Task 1 success rate in percent, paper Table 1 (= upstream README results table)."""

_PAPER_COLUMN = {"timeomni-1-7b": 0, "qwen2.5-7b-instruct": 1}  # order inside PAPER_ACC

# upstream eval/utils.py: extract_answer (line 26) and the letters-only cleaning (line 50)
_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_NOT_LETTERS = re.compile(r"[^a-zA-Z\s]")


def extract_letter(pred_rat: str) -> str | None:
    """The answer upstream grades: first tag, letters and spaces only, upper case; None if none."""
    m = _ANSWER.search(pred_rat)
    if m is None:
        return None
    content = _NOT_LETTERS.sub("", m.group(1).strip())
    return content.strip().upper() or None


def classify(item: ScoredItem | None) -> str:
    if item is None:
        return "missing"
    if not item.is_valid:
        return "invalid_empty" if stats.is_empty_output(item.pred_rat) else "invalid_unextracted"
    return "correct" if item.reward == 1.0 else "incorrect"


def disagrees_with_reward(item: ScoredItem) -> bool:
    """True if ``scores.json``'s reward differs from the letter read here (expected: never)."""
    if stats.is_empty_output(item.pred_rat):  # upstream: reward 0, invalid, never graded
        return item.is_valid or item.reward != 0.0
    letter = extract_letter(item.pred_rat)
    valid = letter is not None
    correct = valid and letter == item.response.strip().upper()
    return item.is_valid != valid or (item.reward == 1.0) != correct


def summarise(classes: Iterable[str]) -> dict[str, Any]:
    """Counts per class plus the three rates in percent (None when undefined)."""
    c = Counter(classes)
    unknown = set(c) - set(CLASSES)
    if unknown:
        raise ValueError(f"unknown answer classes: {sorted(unknown)}")
    n = sum(c.values())
    answered = n - c["missing"]
    valid = c["correct"] + c["incorrect"]
    return {
        "n": n,
        "answered": answered,
        "valid": valid,
        **{k: c[k] for k in CLASSES},
        "acc_valid": 100 * c["correct"] / valid if valid else None,
        "acc_all": 100 * c["correct"] / n if n else None,
        "success_rate": 100 * valid / answered if answered else None,
    }


def cell(text: str) -> str:
    """Text made safe for one Markdown table cell that is printed inside a code span."""
    text = re.sub(r"\s*[\r\n]+\s*", " ", text)
    return text.replace("`", "'").replace("|", "\\|")


class AnalysisError(ValueError):
    """A run folder that can't be analysed as it is."""


@dataclass(frozen=True)
class Answer:
    """One official Task 1 question and what the run did with it."""

    question: Question
    item: ScoredItem | None  # None: missing
    cls: str

    @property
    def letter(self) -> str | None:
        return None if self.item is None else extract_letter(self.item.pred_rat)


@dataclass(frozen=True)
class Run:
    model: str
    split: str
    settings: RunSettings
    answers: tuple[Answer, ...]  # one per official Task 1 question, in file order
    disagreements: int  # answers whose reward in scores.json differs from the letter read here


def load_run(
    cfg: ExperimentConfig, split: str, model: str, *, allow_missing: bool = False
) -> Run | None:
    """The checked Task 1 answers of one scored run; None if it has no ``scores.json`` yet."""
    scores = run_path(cfg, split, model) / SCORES_FILE
    if not scores.is_file():
        return None
    settings = stats.read_run(scores)
    expected = {"benchmark": "timeomni", "condition": "original", "split": split, "model": model}
    wrong = {k: getattr(settings, k) for k, v in expected.items() if getattr(settings, k) != v}
    if wrong:
        raise AnalysisError(f"{scores}: run.json says {wrong}, expected {expected}")
    limit = settings.inference.get("max_model_len")
    if limit != cfg.inference.max_model_len:
        raise AnalysisError(
            f"{scores}: run used max_model_len {limit}, the config says "
            f"{cfg.inference.max_model_len}"
        )
    _, _, originals = stats.load_originals(cfg, settings)  # checks the SHA-256
    questions = [q for q in originals.values() if q.task_type == TASK]
    n_expected = PAPER_TEST_COUNTS[(TASK, split)]
    if len(questions) != n_expected:
        raise AnalysisError(
            f"{split}: {len(questions)} Task 1 questions, expected {n_expected} (paper Table 3)"
        )
    summary, items = read_scores(scores)
    task_items = [x for x in items if x.task_type == TASK]
    stats.check_against_originals(task_items, originals, side=str(scores), unchanged_problem=True)
    _check_summary(summary.get(TASK), task_items, scores)
    by_id = {x.question_id: x for x in task_items}
    answers = tuple(
        Answer(q, by_id.get(q.question_id), classify(by_id.get(q.question_id))) for q in questions
    )
    n_missing = sum(a.cls == "missing" for a in answers)
    if n_missing and not allow_missing:
        raise AnalysisError(
            f"{scores}: {n_missing} of {len(questions)} Task 1 questions have no scored answer "
            "(pass --allow-missing to count them as missing)"
        )
    return Run(model, split, settings, answers, sum(map(disagrees_with_reward, task_items)))


def _check_summary(s: TaskScore | None, items: Sequence[ScoredItem], path: Path) -> None:
    """``scores.json``'s own Task 1 line must agree with its items."""
    if s is None:
        raise AnalysisError(f"{path}: scores.json has no {TASK} summary")
    n, valid = len(items), [x for x in items if x.is_valid]
    valid_score = sum(x.reward for x in valid) / len(valid) if valid else 0.0
    ok = (
        s.total_samples == n
        and s.valid_samples == len(valid)
        and math.isclose(s.success_rate, len(valid) / n if n else 0.0, abs_tol=1e-9)
        and math.isclose(s.valid_score, valid_score, abs_tol=1e-9)
    )
    if not ok:
        raise AnalysisError(f"{path}: the {TASK} summary in scores.json disagrees with its items")


# ---------------------------------------------------------------- table 1: scores vs paper

SCORE_HEADERS = (
    "model",
    "split",
    "status",
    "n",
    "answered",
    "valid",
    "correct",
    "acc (valid)",
    "± SE",
    "paper acc",
    "gap",
    "gap / SE",
    "success rate",
    "paper SR",
    "acc (all)",
    "reward disagreements",
    "batch size",
    "minutes",
)
NONE = "–"


def paper(model: str, split: str) -> tuple[float, float]:
    """Task 1 (accuracy on valid answers, success rate) in percent, paper Table 1."""
    return PAPER_ACC[(TASK, split)][_PAPER_COLUMN[model]], PAPER_SR[(model, split)]


def std_error(pct: float | None, n: int) -> float | None:
    """Binomial standard error, in points, of a percentage measured on ``n`` answers."""
    if pct is None or n <= 0:
        return None
    p = pct / 100
    return 100 * math.sqrt(p * (1 - p) / n)


def wilson_interval(correct: int, n: int) -> tuple[float, float] | None:
    """95 % Wilson interval, in percent, of ``correct`` out of ``n``.

    Unlike the standard error it does not shrink to zero at 0 % or 100 % in a small group.
    """
    if n <= 0:
        return None
    z = 1.959964
    p, z2 = correct / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def _num(x: float | None, fmt: str = ".1f") -> str:
    return NONE if x is None else format(x, fmt)


def score_row(model: str, split: str, run: Run | None) -> list[str]:
    """One row of table 1 (cells in :data:`SCORE_HEADERS` order); an unscored run is "open"."""
    acc_p, sr_p = paper(model, split)
    if run is None:
        row = dict.fromkeys(SCORE_HEADERS, NONE)
        row.update(
            model=model,
            split=split,
            status="open (not scored yet)",
            n=str(PAPER_TEST_COUNTS[(TASK, split)]),
            **{"paper acc": _num(acc_p), "paper SR": _num(sr_p)},
        )
        return [cell(row[h]) for h in SCORE_HEADERS]
    s = summarise(a.cls for a in run.answers)
    acc = s["acc_valid"]
    se = std_error(acc, s["valid"])
    gap = None if acc is None else acc - acc_p
    ratio = None if gap is None or not se else gap / se
    cells = [
        model,
        split,
        "scored",
        str(s["n"]),
        str(s["answered"]),
        str(s["valid"]),
        str(s["correct"]),
        _num(acc),
        _num(se),
        _num(acc_p),
        _num(gap, "+.1f"),
        _num(ratio, "+.1f"),
        _num(s["success_rate"]),
        _num(sr_p),
        _num(s["acc_all"]),
        str(run.disagreements),
        str(run.settings.inference.get("batch_size", NONE)),
        f"{run.settings.runtime_min:.0f}",
    ]
    return [cell(c) for c in cells]


def section_scores(runs: Mapping[tuple[str, str], Run | None], cfg: ExperimentConfig) -> str:
    """Table 1: our Task 1 scores next to the paper's, one row per model and split."""
    rows = [score_row(m, s, runs.get((m, s))) for m in cfg.model.names for s in cfg.data.splits]
    lines = [
        "| " + " | ".join(SCORE_HEADERS) + " |",
        "|" + "---|" * len(SCORE_HEADERS),
        *("| " + " | ".join(r) + " |" for r in rows),
    ]
    return (
        "## 1. Scores vs paper\n\n"
        + "\n".join(lines)
        + "\n\nSE: binomial standard error of our accuracy on valid answers, "
        "100·√(p(1−p)/valid), in points; the paper value is taken as exact. A gap beyond about "
        "±2 SE is more than the choice of questions alone explains. The SE does not "
        "measure how much a repeated run on the same questions would vary. Success rate = valid / "
        "answered (upstream `get_score.py`); acc (all) counts every official question. Batch size "
        "and minutes come from `run.json`; it records no vLLM version.\n"
    )


# ---------------------------------------------------------------- table 2: the length cue

REFERENCE_HEADERS = (
    "split",
    "n",
    "rule n/a",
    "chance",
    "most common gold letter",
    "with a length option",
    "gold among them",
    "rule acc (with)",
    "rule acc (all)",
)
CUE_HEADERS = (
    "model",
    "split",
    "status",
    "with: valid",
    "with: picks a length option",
    "with: acc",
    "acc if it picks one",
    "acc if not",
    "without: valid",
    "without: acc",
    "rule n/a",
)


def parsed(q: Question, split: str = "") -> Item:
    """A question with its parsed series and options (the shared parser, as in P2-01)."""
    return Item(split, q, parse_problem(q))


def _pct(k: int, n: int) -> float | None:
    return 100 * k / n if n else None


def _count(k: int, n: int) -> str:
    """``k (share of n %)``."""
    pct = _pct(k, n)
    return f"{k} ({NONE if pct is None else f'{pct:.1f} %'})"


def _mean_pct(xs: Sequence[float]) -> float | None:
    return 100 * sum(xs) / len(xs) if xs else None


def reference_row(split: str, items: Sequence[Item]) -> list[str]:
    """Table 2a: what the questions alone give, without a model. Shares are of the questions
    the rule applies to; "most common gold letter" is of all questions."""
    applicable = [(i, length_options(i)) for i in items]
    ok = [(i, hits) for i, hits in applicable if hits is not None]
    with_opt = [(i, hits) for i, hits in ok if hits]
    gold_in = sum(i.question.response in hits for i, hits in with_opt)
    golds = Counter(i.question.response for i in items)
    rule_with = [r for i, _ in with_opt if (r := length_rule(i)) is not None]
    rule_all = [r for i, _ in ok if (r := length_rule(i)) is not None]
    cells = [
        split,
        str(len(items)),
        str(len(items) - len(ok)),
        _num(_mean_pct([1 / len(i.parsed.options) for i, _ in ok])),
        _num(_pct(golds.most_common(1)[0][1], len(items)) if items else None),
        _count(len(with_opt), len(ok)),
        _count(gold_in, len(with_opt)),
        _num(_mean_pct(rule_with)),
        _num(_mean_pct(rule_all)),
    ]
    return [cell(c) for c in cells]


def cue_row(model: str, split: str, run: Run | None) -> list[str]:
    """Table 2b: does the model pick the option that states the length? Valid answers only,
    split by whether the question has such an option."""
    if run is None:
        row = dict.fromkeys(CUE_HEADERS, NONE)
        row.update(model=model, split=split, status="open (not scored yet)")
        return [cell(row[h]) for h in CUE_HEADERS]
    with_opt: list[tuple[Answer, list[str]]] = []
    without: list[Answer] = []
    not_applicable = 0
    for a in run.answers:
        hits = length_options(parsed(a.question, split))
        if hits is None:
            not_applicable += 1
        elif a.cls in VALID:
            if hits:
                with_opt.append((a, hits))
            else:
                without.append(a)
    picks = [a for a, hits in with_opt if a.letter in hits]
    others = [a for a, hits in with_opt if a.letter not in hits]

    def acc(xs: Sequence[Answer]) -> str:
        return _num(_pct(sum(a.cls == "correct" for a in xs), len(xs)))

    cells = [
        model,
        split,
        "scored",
        str(len(with_opt)),
        _count(len(picks), len(with_opt)),
        acc([a for a, _ in with_opt]),
        acc(picks),
        acc(others),
        str(len(without)),
        acc(without),
        str(not_applicable),
    ]
    return [cell(c) for c in cells]


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *("| " + " | ".join(r) + " |" for r in rows),
    ]
    return "\n".join(lines)


def section_length_cue(
    items: Mapping[str, Sequence[Item]],
    runs: Mapping[tuple[str, str], Run | None],
    cfg: ExperimentConfig,
) -> str:
    """Table 2: the "stated length" rule from P2-01, without a model (2a) and per run (2b).
    ``items``: the official Task 1 questions per split."""
    ref = [reference_row(s, items[s]) for s in cfg.data.splits]
    cue = [cue_row(m, s, runs.get((m, s))) for m in cfg.model.names for s in cfg.data.splits]
    return (
        "## 2. The length cue\n\n"
        "Every Task 1 question states the length of its series. The rule from P2-01 picks the "
        "option whose text contains that number as a whole number (uniformly among several; "
        "a uniform guess when no option contains it).\n\n"
        "### 2a. Without a model\n\n"
        + _md_table(REFERENCE_HEADERS, ref)
        + "\n\nShares and rule accuracies are of the questions the rule applies to (one "
        "series, parsed options); rule accuracies are expected values.\n\n"
        "### 2b. The model and the length option (valid answers)\n\n"
        + _md_table(CUE_HEADERS, cue)
        + "\n\n*with*: questions where at least one option states the length; *without*: "
        "none does, so the cue can't help. A model that leans on the cue is much better on "
        "*with* than on *without*.\n"
    )


# ---------------------------------------------------------------- table 3: by domain

ALL = "(all)"


def domain_headers(models: Sequence[str]) -> list[str]:
    cols = ("valid", "acc [95 % CI]", "success rate")
    return ["split", "domain", "n", "with a length option"] + [
        f"{m}: {c}" for m in models for c in cols
    ]


def group_cells(run: Run | None, keep: Callable[[Answer], bool]) -> list[str]:
    """valid, accuracy [Wilson interval], success rate of one run on what ``keep`` selects."""
    if run is None:
        return [NONE] * 3
    s = summarise(a.cls for a in run.answers if keep(a))
    acc, ci = s["acc_valid"], wilson_interval(s["correct"], s["valid"])
    both = NONE if acc is None or ci is None else f"{acc:.1f} [{ci[0]:.1f}, {ci[1]:.1f}]"
    return [str(s["valid"]), both, _num(s["success_rate"])]


def domain_cells(run: Run | None, domain: str | None) -> list[str]:
    """:func:`group_cells` for one domain (None: all domains)."""
    return group_cells(run, lambda a: domain is None or a.question.domain == domain)


def section_domains(
    items: Mapping[str, Sequence[Item]],
    runs: Mapping[tuple[str, str], Run | None],
    cfg: ExperimentConfig,
) -> str:
    """Table 3: n, the length-option share and each model's scores per domain and split."""
    rows = []
    for split in cfg.data.splits:
        domains: list[str | None] = [*sorted({i.question.domain for i in items[split]}), None]
        for d in domains:
            group = [i for i in items[split] if d is None or i.question.domain == d]
            hits = [h for i in group if (h := length_options(i)) is not None]
            model_cells = [
                c for m in cfg.model.names for c in domain_cells(runs.get((m, split)), d)
            ]
            cells = [
                split,
                ALL if d is None else d,
                str(len(group)),
                _count(sum(bool(h) for h in hits), len(hits)),
                *model_cells,
            ]
            rows.append([cell(c) for c in cells])
    return (
        "## 3. By domain\n\n"
        + _md_table(domain_headers(cfg.model.names), rows)
        + "\n\nDescriptive only: some domains are small (95 % CI = Wilson interval of the "
        "accuracy on valid answers, also in table 4). *with a length option*: share of the "
        f"questions where at least one option states the series length (table 2). "
        f"The {ALL} rows repeat table 1.\n"
    )


# ---------------------------------------------------------------- table 4: prompt length

UPSTREAM_DEFAULT_LEN = 4096
"""Upstream's default ``max_model_len``: prompt and answer together."""
BANDS = ("≤ 2,048", "2,049–4,096", "> 4,096")


def prompt_band(tokens: int) -> str:
    """≤ 2,048: room for a full 2,048-token answer even at 4,096; > 4,096: can't run at 4,096."""
    if tokens <= UPSTREAM_DEFAULT_LEN // 2:
        return BANDS[0]
    return BANDS[1] if tokens <= UPSTREAM_DEFAULT_LEN else BANDS[2]


def prompt_tokens(items: Iterable[Item], count: TokenCounter) -> dict[tuple[str, str], int]:
    """Prompt tokens per (split, question id): system + user in the chat template, as P2-01
    counts. The split is part of the key: the official files reuse every ID id in OOD."""
    return {(i.split, i.question.question_id): count(prompt_text(i.question)) for i in items}


def _in_band(
    tokens: Mapping[tuple[str, str], int], split: str, band: str
) -> Callable[[Answer], bool]:
    def keep(a: Answer) -> bool:
        return prompt_band(tokens[split, a.question.question_id]) == band

    return keep


def band_headers(models: Sequence[str]) -> list[str]:
    return [*domain_headers(models)[:1], "prompt tokens", *domain_headers(models)[2:]]


def section_prompt_length(
    items: Mapping[str, Sequence[Item]],
    runs: Mapping[tuple[str, str], Run | None],
    cfg: ExperimentConfig,
    tokens: Mapping[tuple[str, str], int] | None,
) -> str:
    """Table 4: scores by prompt length (4a) and the success rate possible at 4,096 (4b)."""
    head = "## 4. Prompt length\n\n"
    if tokens is None:
        return head + "Skipped: no tokenizer found (see the module docstring).\n"
    rows, bound = [], []
    for split in cfg.data.splits:
        for band in BANDS:
            group = [
                i
                for i in items[split]
                if prompt_band(tokens[split, i.question.question_id]) == band
            ]
            hits = [h for i in group if (h := length_options(i)) is not None]
            in_band = _in_band(tokens, split, band)
            model_cells = [
                c for m in cfg.model.names for c in group_cells(runs.get((m, split)), in_band)
            ]
            cells = [split, band, str(len(group)), _count(sum(map(bool, hits)), len(hits))]
            rows.append([cell(c) for c in [*cells, *model_cells]])
        n = len(items[split])
        too_long = sum(
            tokens[split, i.question.question_id] > UPSTREAM_DEFAULT_LEN for i in items[split]
        )
        papers = [_num(paper(m, split)[1]) for m in cfg.model.names]
        bound.append([split, str(n), str(too_long), _num(_pct(n - too_long, n)), *papers])
    bound_headers = [
        "split",
        "n",
        f"prompts > {UPSTREAM_DEFAULT_LEN:,}",
        f"max success rate at {UPSTREAM_DEFAULT_LEN:,}",
        *(f"paper SR: {m}" for m in cfg.model.names),
    ]
    return (
        head
        + f"Prompt = system + user message in the Qwen2.5 chat template (as in P2-01). Our runs "
        f"use `max_model_len` {cfg.inference.max_model_len:,}; upstream's default is "
        f"{UPSTREAM_DEFAULT_LEN:,} for prompt and answer together.\n\n"
        "### 4a. Scores by prompt length\n\n"
        + _md_table(band_headers(cfg.model.names), rows)
        + "\n\n≤ 2,048: room for a 2,048-token answer (the training cap) even at 4,096; "
        "> 4,096: the prompt alone exceeds 4,096 and could not run there.\n\n"
        f"### 4b. Success rate possible at {UPSTREAM_DEFAULT_LEN:,}\n\n"
        + _md_table(bound_headers, bound)
        + f"\n\nA prompt over {UPSTREAM_DEFAULT_LEN:,} tokens can't get an answer at that limit, "
        "so a paper success rate above the maximum means the paper used a larger limit.\n"
    )


# ---------------------------------------------------------------- table 5: answer format, length

LETTERS = ("A", "B", "C", "D")
"""Every official Task 1 question has exactly these 4 options (checked on both files, 19 Dec)."""
RUNAWAY = 4096
"""Answers this long or longer count as runaway, as in the run sheet (#60)."""
OUTCOMES = ("correct", "incorrect", "empty", "no answer tag", "tag, no letter", "missing")
OUTCOME_HEADERS = (
    "model",
    "split",
    "status",
    "n",
    *OUTCOMES,
    "valid, not a letter A–D",
)
LETTER_HEADERS = (
    "model",
    "split",
    "status",
    *(f"{x} pred / gold" for x in LETTERS),
    "other pred",
)
LENGTH_HEADERS = (
    "model",
    "split",
    "status",
    "answered",
    "mean tokens",
    "median",
    "max",
    f"≥ {RUNAWAY:,}",
    "of them valid",
    "of them correct",
)


def outcome(a: Answer) -> str:
    """One of :data:`OUTCOMES`: the answer class, with "no letter" split by its reason."""
    if a.cls == "invalid_empty":
        return "empty"
    if a.cls == "invalid_unextracted":
        assert a.item is not None
        return "tag, no letter" if _ANSWER.search(a.item.pred_rat) else "no answer tag"
    return a.cls


def _open_row(headers: Sequence[str], model: str, split: str) -> list[str]:
    row = dict.fromkeys(headers, NONE)
    row.update(model=model, split=split, status="open (not scored yet)")
    return [cell(row[h]) for h in headers]


def outcome_row(model: str, split: str, run: Run | None) -> list[str]:
    if run is None:
        return _open_row(OUTCOME_HEADERS, model, split)
    c = Counter(outcome(a) for a in run.answers)
    odd = sum(a.cls in VALID and a.letter not in LETTERS for a in run.answers)
    cells = [model, split, "scored", str(len(run.answers)), *(str(c[o]) for o in OUTCOMES)]
    return [cell(x) for x in [*cells, str(odd)]]


def letter_row(model: str, split: str, run: Run | None) -> list[str]:
    """Predicted letter (valid answers) / gold letter (every question), per letter."""
    if run is None:
        return _open_row(LETTER_HEADERS, model, split)
    pred = Counter(a.letter for a in run.answers if a.cls in VALID)
    gold = Counter(a.question.response.strip().upper() for a in run.answers)
    other = sum(n for x, n in pred.items() if x not in LETTERS)
    cells = [model, split, "scored", *(f"{pred[x]} / {gold[x]}" for x in LETTERS), str(other)]
    return [cell(x) for x in cells]


def answer_tokens(
    runs: Mapping[tuple[str, str], Run | None], count: TokenCounter
) -> dict[tuple[str, str, str], int]:
    """Answer tokens per (model, split, question id), counted from ``pred_rat`` as in #60."""
    return {
        (model, split, a.question.question_id): count(a.item.pred_rat)
        for (model, split), run in runs.items()
        if run is not None
        for a in run.answers
        if a.item is not None
    }


def length_row(
    model: str, split: str, run: Run | None, tokens: Mapping[tuple[str, str, str], int]
) -> list[str]:
    if run is None:
        return _open_row(LENGTH_HEADERS, model, split)
    pairs = [
        (a, tokens[model, split, a.question.question_id]) for a in run.answers if a.item is not None
    ]
    n = [t for _, t in pairs]
    long = [a for a, t in pairs if t >= RUNAWAY]
    cells = [
        model,
        split,
        "scored",
        str(len(n)),
        _num(statistics.fmean(n) if n else None, ".0f"),
        _num(statistics.median(n) if n else None, ".0f"),
        str(max(n)) if n else NONE,
        str(len(long)),
        str(sum(a.cls in VALID for a in long)),
        str(sum(a.cls == "correct" for a in long)),
    ]
    return [cell(x) for x in cells]


def section_answers(
    runs: Mapping[tuple[str, str], Run | None],
    cfg: ExperimentConfig,
    tokens: Mapping[tuple[str, str, str], int] | None,
) -> str:
    """Table 5: how the answers end (5a), which letters (5b) and how long they are (5c)."""
    keys = [(m, s) for m in cfg.model.names for s in cfg.data.splits]
    outcomes = [outcome_row(m, s, runs.get((m, s))) for m, s in keys]
    letters = [letter_row(m, s, runs.get((m, s))) for m, s in keys]
    if tokens is None:
        lengths = "Skipped: no tokenizer found (see the module docstring)."
    else:
        lengths = _md_table(
            LENGTH_HEADERS, [length_row(m, s, runs.get((m, s)), tokens) for m, s in keys]
        ) + (
            f"\n\nAnswer tokens are counted from `pred_rat` with the Qwen2.5 tokenizer, as in the "
            f"run sheet (#60); ≥ {RUNAWAY:,} is its runaway count (there: all tasks, here: Task 1)."
        )
    return (
        "## 5. Answer format and length\n\n"
        "### 5a. How the answers end\n\n"
        + _md_table(OUTCOME_HEADERS, outcomes)
        + '\n\n*empty*: `""` or `"null"`, never scored; *no answer tag*: no '
        "`<answer>…</answer>`; *tag, no letter*: nothing left after upstream's cleaning. "
        '*valid, not a letter A–D* (e.g. "OPTION B") counts as valid but can never be '
        "correct.\n\n"
        "### 5b. Letters\n\n"
        + _md_table(LETTER_HEADERS, letters)
        + "\n\nPredicted: valid answers only; gold: every question.\n\n"
        "### 5c. Answer length\n\n" + lengths + "\n"
    )


# ---------------------------------------------------------------- table 6: wrong answers to read

READ_PER_RUN = 20
READ_HEADERS = (
    "model",
    "split",
    "question id",
    "domain",
    "gold",
    "predicted",
    "length options",
    "picked a length option",
    "option spans several lines",
)


def multi_line_options(item: Item) -> list[str]:
    """Letters of options whose text runs over several lines (11 real OOD questions, 0 ID)."""
    return [k for k, v in item.parsed.options.items() if "\n" in v.strip()]


def wrong_sample(run: Run, k: int, seed: int) -> list[Answer]:
    """Up to ``k`` wrong answers (incorrect or invalid; missing ones have nothing to read),
    drawn with ``seed``, the model and the split; returned in question-file order."""
    pool = [a for a in run.answers if a.cls not in ("correct", "missing")]
    if k >= len(pool):
        return pool
    rng = random.Random(f"{seed}/{run.model}/{run.split}")
    return [pool[i] for i in sorted(rng.sample(range(len(pool)), k))]


def read_row(model: str, split: str, a: Answer) -> list[str]:
    item = parsed(a.question, split)
    hits = length_options(item)
    valid = a.cls in VALID
    picked = NONE if not valid or not hits else ("yes" if a.letter in hits else "no")
    cells = [
        model,
        split,
        a.question.question_id,
        a.question.domain,
        a.question.response.strip().upper(),
        str(a.letter) if valid else f"({outcome(a)})",
        NONE if hits is None else (", ".join(hits) or "none"),
        picked,
        ", ".join(multi_line_options(item)) or NONE,
    ]
    return [cell(c) for c in cells]


def section_wrong(runs: Mapping[tuple[str, str], Run | None], cfg: ExperimentConfig) -> str:
    """Table 6: the wrong answers to read by hand for the error types (ids only)."""
    seed = cfg.experiment.seed
    rows = []
    for m in cfg.model.names:
        for s in cfg.data.splits:
            run = runs.get((m, s))
            if run is None:
                rows.append([m, s, "open (not scored yet)", *[NONE] * (len(READ_HEADERS) - 3)])
            else:
                rows.extend(read_row(m, s, a) for a in wrong_sample(run, READ_PER_RUN, seed))
    return (
        "## 6. Wrong answers to read\n\n"
        + _md_table(READ_HEADERS, rows)
        + f"\n\nUp to {READ_PER_RUN} wrong answers per run (incorrect or invalid; missing ones "
        f"have nothing to read), drawn with seed {seed} plus the model and split, listed in "
        "question-file order. Ids and letters only: read the question and the answer in the run "
        "folder. *option spans several lines*: e.g. a data-generator description with code, "
        "which can state the length.\n"
    )


# ---------------------------------------------------------------- the command

DEFAULT_OUT = "notes/parsa/p2-04-task1-tables.md"


def token_counter(tokenizer_dir: str | Path) -> TokenCounter | None:
    """The Qwen2.5 token counter, or None without ``tokenizer.json`` or the ``tokenizers``
    package (then tables 4 and 5c say "skipped")."""
    try:
        return load_token_counter(tokenizer_dir)
    except ModuleNotFoundError:
        return None


def render(
    cfg: ExperimentConfig,
    runs: Mapping[tuple[str, str], Run | None],
    items: Mapping[str, Sequence[Item]],
    counter: TokenCounter | None,
) -> str:
    all_items = [i for s in cfg.data.splits for i in items[s]]
    prompts = None if counter is None else prompt_tokens(all_items, counter)
    answers = None if counter is None else answer_tokens(runs, counter)
    sections = [
        section_scores(runs, cfg),
        section_length_cue(items, runs, cfg),
        section_domains(items, runs, cfg),
        section_prompt_length(items, runs, cfg, prompts),
        section_answers(runs, cfg, answers),
        section_wrong(runs, cfg),
    ]
    return (
        "# P2-04 · Task 1 reproduction tables (generated)\n\n"
        "Generated by `python -m timeomni_t3.parsa.task1_analysis`; do not edit by hand "
        "(interpretation: `p2-04-task1-analysis.md`). Counts, ids and letters only: no question "
        "text, no model output.\n\n" + "\n".join(sections)
    )


def analyse(
    cfg: ExperimentConfig,
    *,
    tokenizer_dir: str | Path = DEFAULT_TOKENIZER_DIR,
    out: str | Path = DEFAULT_OUT,
    counter: TokenCounter | None = None,
    allow_missing: bool = False,
) -> Path:
    """Load and check every scored run, write the six tables; return their path."""
    runs = {
        (m, s): load_run(cfg, s, m, allow_missing=allow_missing)
        for m in cfg.model.names
        for s in cfg.data.splits
    }
    official = load_items(cfg)
    items = {
        s: [i for i in official if i.split == s and i.question.task_type == TASK]
        for s in cfg.data.splits
    }
    counter = counter or token_counter(tokenizer_dir)
    path = Path(out)
    atomic_write(path, render(cfg, runs, items, counter))
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2-04 Task 1 reproduction analysis (Parsa).")
    ap.add_argument("--config", default="configs/e0_reproduction.yaml")
    ap.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument(
        "--allow-missing", action="store_true", help="count unanswered questions as missing"
    )
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    try:
        path = analyse(
            load_config(args.config, args.set),
            tokenizer_dir=args.tokenizer_dir,
            out=args.out,
            allow_missing=args.allow_missing,
        )
    except AnalysisError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
