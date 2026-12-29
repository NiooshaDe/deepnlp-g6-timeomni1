"""Analysis of the TSRBench runs, Extension B (P2-08, owner: Parsa).

Reads the six scored E6 runs (2 models × zero-shot, no numbers, few-shot) and writes Markdown
tables to ``notes/parsa/p2-08-tsrbench-tables.md``: counts, letters and percentages only. TSRBench
has no stated license, so question text and model output never go into the file.

Rules (decided in P2-07, ``notes/parsa/p2-07-tsrbench-counts.md``):

* accuracy counts an invalid answer as wrong; the valid-only accuracy is shown next to it, and is
  used only for the comparison with the published numbers;
* the causal task is on its own line, outside every average (likely overlap with TimeOmni's
  training data);
* comparisons are paired, with :mod:`timeomni_t3.shared.stats`. Few-shot exists for 7 of the 9
  tasks, so it is compared on the 6 shared tasks (and causal) only;
* every accuracy is next to two baselines: chance (mean of 1 / number of options) and always
  answering the most common gold letter of each task.

:func:`load` refuses runs that can't be compared: a wrong label in ``run.json``, another question
file (SHA-256), missing or changed questions, a reward that disagrees with the answer letter, or
six runs that did not use the same inference and decoding settings.

Run: ``python -m timeomni_t3.parsa.tsrbench_analysis``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import condition_question_path, run_path
from timeomni_t3.common.records import atomic_write, file_sha256, read_questions, read_scores
from timeomni_t3.common.schema import Condition, Level, Question, RunSettings, ScoredItem
from timeomni_t3.parsa.tsrbench import NO_FEW_SHOT
from timeomni_t3.shared import stats
from timeomni_t3.shared.problem_parser import parse_problem

DEFAULT_OUT = "notes/parsa/p2-08-tsrbench-tables.md"
SPLIT = "test"
NONE = "–"

MODELS = ("timeomni-1-7b", "qwen2.5-7b-instruct")
LABEL = {"timeomni-1-7b": "TimeOmni", "qwen2.5-7b-instruct": "Qwen"}
CONDITIONS = {"zero_shot": "na", "no_numbers": "none", "few_shot": "na"}
"""Condition → level."""
CONDITION_LABEL = {
    "zero_shot": "zero-shot",
    "no_numbers": "no numbers",
    "few_shot": "few-shot",
}

CAUSAL = "causal_reasoning"
EVENT = "event_prediction"

PUBLISHED: dict[str, tuple[float, float]] = {
    "deductive_reasoning": (22.8, 24.0),
    "etiological_reasoning": (28.0, 15.1),
    "event_prediction": (49.4, 37.5),
    "inductive_reasoning": (34.0, 28.0),
    "numerical_reasoning": (31.5, 33.2),
    "quantitative_decision": (30.3, 25.7),
    "temporal_relation_reasoning": (24.4, 28.1),
}
"""TSRBench paper v2 (arXiv 2601.18744), Table 2, text input: (TimeOmni-1-7B, Qwen2.5-7B) in
percent, valid answers only. Causal is on its own line and the official script can't run
forecasting (P2-07), so these 7 tasks are the comparison."""

MAIN = "8 tasks"
SHARED = "6 tasks with few-shot"
NO_EVENT = "8 tasks without event prediction"
NO_WEBSTER = "8 tasks without Webster questions"
CAUSAL_LINE = "causal"
ALL = "all, as in results.csv"

GROUPS: dict[str, Callable[[Question], bool]] = {
    MAIN: lambda q: q.source_category != CAUSAL,
    SHARED: lambda q: q.source_category not in {CAUSAL, *NO_FEW_SHOT},
    NO_EVENT: lambda q: q.source_category not in {CAUSAL, EVENT},
    NO_WEBSTER: lambda q: q.source_category != CAUSAL and "Webster" not in q.problem,
    CAUSAL_LINE: lambda q: q.source_category == CAUSAL,
}
"""Question groups of the tables. Webster: the formula written in these numerical questions gives
none of their options."""

LONG_ANSWER = 10_000  # characters: an answer that repeats itself without end

# upstream eval/utils.py: first <answer> tag (extract_answer), then letters and spaces only
_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_NOT_LETTERS = re.compile(r"[^a-zA-Z\s]")

Floats = npt.NDArray[np.float64]


class AnalysisError(ValueError):
    """The runs can't be analysed as they are."""


def extract_letter(pred_rat: str) -> str | None:
    """The answer upstream grades, upper case; None if there is no valid answer."""
    m = _ANSWER.search(pred_rat)
    return None if m is None else _NOT_LETTERS.sub("", m.group(1)).strip().upper() or None


# ---------------------------------------------------------------- loading


@dataclass(frozen=True)
class Run:
    settings: RunSettings
    items: dict[str, ScoredItem]


@dataclass(frozen=True)
class Data:
    cfg: ExperimentConfig
    questions: dict[str, Question]  # zero-shot questions, in file order
    runs: dict[tuple[str, str], Run]  # (model, condition)

    def item(self, model: str, condition: str, qid: str) -> ScoredItem:
        return self.runs[model, condition].items[qid]


def with_condition(cfg: ExperimentConfig, condition: str) -> ExperimentConfig:
    name, level = cast(Condition, condition), cast(Level, CONDITIONS[condition])
    return replace(cfg, condition=replace(cfg.condition, name=name, level=level))


def load_run(cfg: ExperimentConfig, model: str, originals: Mapping[str, Question]) -> Run:
    """The checked answers of one run; ``cfg`` has the condition (:func:`with_condition`)."""
    condition = cfg.condition.name
    name = f"{model} / {condition}"
    scores = run_path(cfg, SPLIT, model) / "scores.json"
    if not scores.is_file():
        raise AnalysisError(f"{name}: not scored yet, no {scores}")
    run = stats.read_run(scores)
    file = condition_question_path(cfg, SPLIT)
    questions = {q.question_id: q for q in read_questions(file)}
    expected = {
        "model": model,
        "condition": condition,
        "level": cfg.condition.level,
        "benchmark": cfg.data.benchmark,
        "split": SPLIT,
        "n_questions": len(questions),
    }
    wrong = {k: getattr(run, k) for k, v in expected.items() if getattr(run, k) != v}
    if wrong:
        raise AnalysisError(f"{name}: run.json says {wrong}, expected {expected}")
    if run.question_sha256 != file_sha256(file):
        raise AnalysisError(f"{name}: the run used another question file than {file}")
    _, items = read_scores(scores)
    try:
        stats.check_against_originals(items, questions, side=name, unchanged_problem=True)
        stats.check_against_originals(
            items, dict(originals), side=name, unchanged_problem=condition == "zero_shot"
        )
    except stats.PairingError as e:
        raise AnalysisError(str(e)) from e
    by_id = {x.question_id: x for x in items}
    missing = len(questions.keys() - by_id.keys())
    if missing:
        raise AnalysisError(f"{name}: {missing} question(s) have no answer")
    for x in items:
        letter = extract_letter(x.pred_rat)
        if (x.is_valid, x.reward) != (letter is not None, float(letter == x.response)):
            raise AnalysisError(f"{name}: {x.question_id}: reward disagrees with the letter")
    return Run(run, by_id)


def load(cfg: ExperimentConfig) -> Data:
    """All six runs, checked one by one and against each other."""
    source = condition_question_path(with_condition(cfg, "zero_shot"), SPLIT)
    questions = {q.question_id: q for q in read_questions(source)}
    runs = {
        (m, c): load_run(with_condition(cfg, c), m, questions) for c in CONDITIONS for m in MODELS
    }
    settings = {
        json.dumps([r.settings.inference, r.settings.decoding, r.settings.upstream_commit])
        for r in runs.values()
    }
    if len(settings) > 1:
        raise AnalysisError(f"the runs used different settings: {sorted(settings)}")
    return Data(cfg, questions, runs)


# ---------------------------------------------------------------- groups and baselines


def group_ids(data: Data, group: str) -> list[str]:
    return [i for i, q in data.questions.items() if GROUPS[group](q)]


def tasks(data: Data) -> list[str]:
    return sorted({str(q.source_category) for q in data.questions.values()})


def task_ids(data: Data, task: str) -> list[str]:
    return [i for i, q in data.questions.items() if q.source_category == task]


def has_condition(data: Data, ids: Iterable[str], condition: str) -> bool:
    """False if a question of ``ids`` was not asked in this condition (few-shot: 7 tasks)."""
    return set(ids) <= data.runs[MODELS[0], condition].items.keys()


def chance(questions: Sequence[Question]) -> float:
    """Expected accuracy of a random option, in percent."""
    return 100 * float(np.mean([1 / len(parse_problem(q).options) for q in questions]))


def top_letter(questions: Sequence[Question]) -> float:
    """Accuracy of always answering the most common gold letter **of each task**, in percent."""
    by_task: dict[str | None, Counter[str]] = {}
    for q in questions:
        by_task.setdefault(q.source_category, Counter())[q.response] += 1
    return 100 * sum(max(c.values()) for c in by_task.values()) / len(questions)


def correct(data: Data, model: str, condition: str, ids: Iterable[str]) -> Floats:
    return np.array([data.item(model, condition, i).reward for i in ids])


def valid(data: Data, model: str, condition: str, ids: Iterable[str]) -> npt.NDArray[np.bool_]:
    return np.array([data.item(model, condition, i).is_valid for i in ids])


def valid_only(data: Data, model: str, condition: str, ids: Sequence[str]) -> float | None:
    """Accuracy on valid answers in percent (the published numbers); None without any."""
    ok = valid(data, model, condition, ids)
    return 100 * float(correct(data, model, condition, ids)[ok].mean()) if ok.any() else None


# ---------------------------------------------------------------- formatting


def pct(x: float | None) -> str:
    return NONE if x is None else f"{x:.1f}"


def signed(x: float) -> str:
    return f"{round(x, 1) + 0.0:+.1f}"  # + 0.0: never "-0.0"


def p_value(p: float) -> str:
    return f"{p:.3g}"


def _bootstrap(data: Data) -> dict[str, Any]:
    cfg = data.cfg
    return {
        "n": cfg.stats.bootstrap_samples,
        "level": cfg.stats.ci_level,
        "seed": cfg.experiment.seed,
    }


def diff_cell(data: Data, a: Floats, b: Floats) -> str:
    """Mean of ``b - a`` in points with its paired bootstrap interval."""
    d, low, high = stats.paired_bootstrap_ci(a, b, **_bootstrap(data))
    return f"{signed(100 * d)} [{signed(100 * low)}, {signed(100 * high)}]"


def flips(a: Floats, b: Floats) -> list[str]:
    """Only ``a`` right, only ``b`` right, exact McNemar p."""
    only_a, only_b, p = stats.mcnemar(a == 1.0, b == 1.0)
    return [str(only_a), str(only_b), p_value(p)]


def md_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(x) + " |" for x in lines) + "\n"


# ---------------------------------------------------------------- 1. scores


def score_rows(data: Data) -> list[list[str]]:
    rows = []
    for group in (*GROUPS, ALL):
        for condition in CONDITIONS:
            ids = (
                list(data.runs[MODELS[0], condition].items)
                if group == ALL
                else group_ids(data, group)
            )
            if not has_condition(data, ids, condition):
                continue
            questions = [data.questions[i] for i in ids]
            for model in MODELS:
                x = correct(data, model, condition, ids)
                acc, low, high = stats.mean_ci(x, **_bootstrap(data))
                rows.append(
                    [
                        group,
                        LABEL[model],
                        CONDITION_LABEL[condition],
                        str(len(ids)),
                        f"{pct(100 * acc)} [{pct(100 * low)}, {pct(100 * high)}]",
                        pct(100 * float(valid(data, model, condition, ids).mean())),
                        pct(valid_only(data, model, condition, ids)),
                        pct(chance(questions)),
                        pct(top_letter(questions)),
                    ]
                )
    return rows


def section_scores(data: Data) -> str:
    headers = (
        "questions", "model", "condition", "n", "accuracy [95 % CI]", "success rate",
        "accuracy, valid only", "chance", "most common letter",
    )  # fmt: skip
    note = (
        f'The rows "{ALL}" cover the same questions as `results/results.csv`, including the '
        "causal task, so they are not the average we report. The `score` in that file is the "
        'column "accuracy, valid only": it leaves out invalid answers, while our main accuracy '
        "counts them as wrong.\n\n"
    )
    return note + md_table(headers, score_rows(data))


# ---------------------------------------------------------------- 2. conditions


def _changes(data: Data, group: str) -> list[tuple[str, list[str]]]:
    """The comparisons with zero-shot that a group allows."""
    ids = group_ids(data, group)
    return [(c, ids) for c in ("no_numbers", "few_shot") if has_condition(data, ids, c)]


def _change_label(condition: str) -> str:
    return f"{CONDITION_LABEL['zero_shot']} → {CONDITION_LABEL[condition]}"


def condition_rows(data: Data) -> list[list[str]]:
    rows = []
    for group in GROUPS:
        for condition, ids in _changes(data, group):
            for model in MODELS:
                a = correct(data, model, "zero_shot", ids)
                b = correct(data, model, condition, ids)
                rows.append(
                    [
                        group,
                        LABEL[model],
                        _change_label(condition),
                        str(len(ids)),
                        f"{pct(100 * float(a.mean()))} → {pct(100 * float(b.mean()))}",
                        diff_cell(data, a, b),
                        *flips(a, b),
                    ]
                )
    return rows


def section_conditions(data: Data) -> str:
    headers = (
        "questions", "model", "change", "n", "accuracy", "difference [95 % CI]",
        "right → wrong", "wrong → right", "McNemar p",
    )  # fmt: skip
    return md_table(headers, condition_rows(data))


# ---------------------------------------------------------------- 3. models


def model_rows(data: Data) -> list[list[str]]:
    timeomni, qwen = MODELS
    rows = []
    for group in GROUPS:
        ids = group_ids(data, group)
        for condition in CONDITIONS:
            if not has_condition(data, ids, condition):
                continue
            t, q = (correct(data, m, condition, ids) for m in (timeomni, qwen))
            rows.append(
                [
                    group,
                    CONDITION_LABEL[condition],
                    str(len(ids)),
                    pct(100 * float(t.mean())),
                    pct(100 * float(q.mean())),
                    diff_cell(data, q, t),
                    *flips(t, q),
                ]
            )
    return rows


def interaction_rows(data: Data) -> list[list[str]]:
    """Does a condition change one model more than the other?"""
    rows = []
    for group in GROUPS:
        for condition, ids in _changes(data, group):
            t, q = (
                correct(data, m, condition, ids) - correct(data, m, "zero_shot", ids)
                for m in MODELS
            )
            rows.append(
                [
                    group,
                    _change_label(condition),
                    str(len(ids)),
                    signed(100 * float(t.mean())),
                    signed(100 * float(q.mean())),
                    diff_cell(data, q, t),
                ]
            )
    return rows


def section_models(data: Data) -> str:
    models = (
        "questions", "condition", "n", "TimeOmni", "Qwen", "TimeOmni − Qwen [95 % CI]",
        "only TimeOmni right", "only Qwen right", "McNemar p",
    )  # fmt: skip
    changes = (
        "questions", "change", "n", "TimeOmni changes by", "Qwen changes by",
        "TimeOmni − Qwen [95 % CI]",
    )  # fmt: skip
    return (
        md_table(models, model_rows(data))
        + "\nDoes a condition change one model more than the other?\n\n"
        + md_table(changes, interaction_rows(data))
    )


# ---------------------------------------------------------------- 4. question types


def task_rows(data: Data) -> list[list[str]]:
    rows = []
    for task in tasks(data):
        ids = task_ids(data, task)
        questions = [data.questions[i] for i in ids]
        rows.append(
            [
                task,
                str(len(ids)),
                pct(chance(questions)),
                pct(top_letter(questions)),
                *(
                    pct(100 * float(correct(data, m, c, ids).mean()))
                    if has_condition(data, ids, c)
                    else NONE
                    for m in MODELS
                    for c in CONDITIONS
                ),
            ]
        )
    return rows


def published_rows(data: Data) -> list[list[str]]:
    """Zero-shot accuracy on valid answers next to the TSRBench paper."""
    ours = {
        t: [valid_only(data, m, "zero_shot", task_ids(data, t)) for m in MODELS] for t in PUBLISHED
    }
    rows = [
        [t, pct(a), pct(PUBLISHED[t][0]), pct(b), pct(PUBLISHED[t][1])]
        for t, (a, b) in ours.items()
    ]
    mean = [f"mean of the {len(PUBLISHED)} tasks"]
    for k in range(len(MODELS)):
        values = [v[k] for v in ours.values()]
        known = [v for v in values if v is not None]
        mean += [
            pct(float(np.mean(known)) if len(known) == len(values) else None),
            pct(float(np.mean([p[k] for p in PUBLISHED.values()]))),
        ]
    return [*rows, mean]


def _letters(letters: Iterable[str | None]) -> str:
    count = Counter(x or "none" for x in letters)
    return ", ".join(f"{x} {count[x]}" for x in sorted(count))


def letter_rows(data: Data) -> list[list[str]]:
    """Which letters were chosen: shows a model that always gives the same answer."""
    return [
        [
            task,
            _letters(data.questions[i].response for i in task_ids(data, task)),
            *(
                _letters(extract_letter(data.item(m, c, i).pred_rat) for i in task_ids(data, task))
                for m in MODELS
                for c in ("zero_shot", "no_numbers")
            ),
        ]
        for task in tasks(data)
    ]


def section_tasks(data: Data) -> str:
    cells = [f"{LABEL[m]} {CONDITION_LABEL[c]}" for m in MODELS for c in CONDITIONS]
    letters = [f"{LABEL[m]} {CONDITION_LABEL[c]}" for m in MODELS for c in list(CONDITIONS)[:2]]
    return (
        "About 39 questions per task (± 15 points): no conclusions for single tasks.\n\n"
        + md_table(("task", "n", "chance", "most common letter", *cells), task_rows(data))
        + "\nChosen letters (none = no valid answer):\n\n"
        + md_table(("task", "gold", *letters), letter_rows(data))
    )


def section_published(data: Data) -> str:
    headers = ("task", "TimeOmni, ours", "TimeOmni, paper", "Qwen, ours", "Qwen, paper")
    return (
        "Zero-shot, valid answers only. A loose check: other prompt, other questions "
        "(P2-06).\n\n" + md_table(headers, published_rows(data))
    )


# ---------------------------------------------------------------- 6. causal graphs


KINDS = ("gold", "arrows turned around", "other", "no option chosen")


@dataclass(frozen=True)
class CausalGraph:
    """A causal question: 0/1 matrices as options (columns = cause, rows = effect)."""

    gold: str
    options: dict[str, npt.NDArray[np.int64]]
    means: tuple[float, ...]  # mean of every river, in matrix order

    def kind(self, letter: str | None) -> str:
        """One of :data:`KINDS`."""
        if letter is None or letter not in self.options:
            return "no option chosen"
        chosen, gold = self.options[letter], self.options[self.gold]
        if np.array_equal(chosen, gold):
            return "gold"
        return "arrows turned around" if np.array_equal(chosen, gold.T) else "other"

    def small_to_big(self, letter: str) -> float:
        """Share of the arrows that go from a smaller to a bigger river (by mean)."""
        effect, cause = np.nonzero(self.options[letter])
        if len(effect) == 0:
            return 0.0
        means = np.array(self.means)
        return float((means[cause] < means[effect]).mean())

    def rule_choice(self) -> tuple[str, ...]:
        """The option(s) that fit "small rivers flow into big rivers" best."""
        share = {x: self.small_to_big(x) for x in self.options}
        return tuple(x for x in share if share[x] == max(share.values()))


def causal_graph(q: Question) -> CausalGraph:
    parsed = parse_problem(q)
    options = {x: np.array(json.loads(text)) for x, text in parsed.options.items()}
    k = len(parsed.series)
    if any(m.shape != (k, k) for m in options.values()):
        raise AnalysisError(f"{q.question_id}: {k} series, but not every option is {k} × {k}")
    means = tuple(float(np.mean(s.values)) for s in parsed.series)
    return CausalGraph(q.response, options, means)


def causal_rows(data: Data) -> list[list[str]]:
    graphs = {i: causal_graph(data.questions[i]) for i in task_ids(data, CAUSAL)}
    rows = []
    for m in MODELS:
        for c in CONDITIONS:
            letters = {i: extract_letter(data.item(m, c, i).pred_rat) for i in graphs}
            kinds = Counter(g.kind(letters[i]) for i, g in graphs.items())
            shares = [
                g.small_to_big(x)
                for i, g in graphs.items()
                if (x := letters[i]) is not None and x in g.options
            ]
            fits = sum(letters[i] in g.rule_choice() for i, g in graphs.items())
            rows.append(
                [
                    LABEL[m],
                    CONDITION_LABEL[c],
                    *(str(kinds[k]) for k in KINDS),
                    pct(100 * float(np.mean(shares)) if shares else None),
                    str(fits),
                ]
            )
    return rows


def section_causal(data: Data) -> str:
    graphs = [causal_graph(data.questions[i]) for i in task_ids(data, CAUSAL)]
    n = len(graphs)
    turned = sum(any(g.kind(x) == "arrows turned around" for x in g.options) for g in graphs)
    gold = 100 * float(np.mean([g.small_to_big(g.gold) for g in graphs]))
    choices = [g.rule_choice() for g in graphs]
    rule = 100 * float(
        np.mean([(g.gold in c) / len(c) for g, c in zip(graphs, choices, strict=True)])
    )
    ties = sum(len(c) > 1 for c in choices)
    headers = (
        "model", "condition", *KINDS, "arrows small → big, %", "fits the river rule best",
    )  # fmt: skip
    return (
        f"The gold graph with all arrows turned around is an option in {turned} of {n} questions. "
        f'River rule: "small rivers flow into big rivers" (mean of the series). It holds for '
        f"{pct(gold)} % of the gold arrows (mean over questions) and alone finds the gold graph in "
        f"{pct(rule)} % ({ties} questions have ties, counted as a random guess between them).\n\n"
        + md_table(headers, causal_rows(data))
    )


# ---------------------------------------------------------------- 7. output style


def style_rows(data: Data) -> list[list[str]]:
    rows = []
    for m in MODELS:
        for c in CONDITIONS:
            items = data.runs[m, c].items.values()
            texts = [x.pred_rat.lower() for x in items]
            counts = (
                len(texts),
                sum("trend consistency" in t for t in texts),
                sum("peak synchrony" in t or "key fluctuation alignment" in t for t in texts),
                sum(not x.is_valid for x in items),
                sum(len(t) > LONG_ANSWER for t in texts),
            )
            rows.append([LABEL[m], CONDITION_LABEL[c], *map(str, counts)])
    return rows


def section_style(data: Data) -> str:
    headers = (
        "model", "condition", "answers", '"Trend Consistency"', '"Peak Synchrony"',
        "no valid answer", f"over {LONG_ANSWER:,} characters",
    )  # fmt: skip
    return (
        "Answers that name a step of TimeOmni's checklist (text search; "
        '"Key Fluctuation Alignment" counts as "Peak Synchrony").\n\n'
        + md_table(headers, style_rows(data))
    )


# ---------------------------------------------------------------- the file

SECTIONS: dict[str, Callable[[Data], str]] = {
    "Scores and baselines": section_scores,
    "Conditions, paired": section_conditions,
    "TimeOmni and Qwen, paired": section_models,
    "Question types": section_tasks,
    "Published results": section_published,
    "Causal graphs": section_causal,
    "Output style": section_style,
}
SECTION_TITLES = tuple(SECTIONS)


def render(data: Data) -> str:
    first = data.runs[MODELS[0], "zero_shot"].settings
    s = data.cfg.stats
    intro = (
        "# P2-08 · TSRBench tables (generated)\n\n"
        "Generated by `python -m timeomni_t3.parsa.tsrbench_analysis`; do not edit by hand. "
        "Counts, letters and percentages only: no question text, no model output.\n\n"
        f"Runs: batch size {first.inference.get('batch_size')}, `max_model_len` "
        f"{first.inference.get('max_model_len')}, the same for all six. Accuracy in percent, "
        f"invalid = wrong. Intervals: paired bootstrap, {s.bootstrap_samples:,} resamples, seed "
        f"{data.cfg.experiment.seed}. The p-values are not corrected for many tests.\n"
    )
    parts = [intro]
    for k, (title, section) in enumerate(SECTIONS.items(), start=1):
        parts.append(f"## {k}. {title}\n\n{section(data)}")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2-08 TSRBench analysis (Parsa).")
    ap.add_argument("--config", default="configs/e6_tsrbench.yaml")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    try:
        text = render(load(load_config(args.config, args.set)))
    except AnalysisError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    atomic_write(Path(args.out), text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
