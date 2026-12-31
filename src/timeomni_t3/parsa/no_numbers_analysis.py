"""Analysis of the remove-the-numbers runs, Extension A (P2-05, owner: Parsa).

Compares three levels on the same questions (Tasks 1, 2 and 4 of the shared sample): ``original``
(the E0 answers to these questions, not run again), ``half`` and ``none`` (E2). Writes Markdown
tables to ``notes/parsa/p2-05-no-numbers-tables.md``: counts, letters and percentages only, no
question text and no model output.

Rules:

* accuracy counts an invalid answer as wrong;
* changes are paired (same questions), with :mod:`timeomni_t3.shared.stats`;
* ID and OOD use the same question ids for different questions, so everything is keyed by
  (split, id);
* baselines: chance (mean of 1 / number of options) and always answering the most common gold
  letter of the task in its split.

:func:`load` refuses runs that can't be compared: a wrong label in ``run.json``, another question
file (SHA-256), a question file that is not the ``t3-transform`` output of the official questions,
missing or changed questions, a reward that disagrees with the answer letter, or different
settings. The levels of one model and split must have used exactly the same settings; between the
models only the batch size may differ (ID: TimeOmni 8, Qwen 32), and the file names it.
ID and OOD may differ: they are never compared with each other.

Run: ``python -m timeomni_t3.parsa.no_numbers_analysis [--allow-missing]``. A model without any
run is an error; with ``--allow-missing`` it is left out and named "open" in the file.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import condition_question_path, run_path
from timeomni_t3.common.records import atomic_write, file_sha256, read_questions, read_scores
from timeomni_t3.common.schema import Question, RunSettings, ScoredItem
from timeomni_t3.shared import stats
from timeomni_t3.shared.problem_parser import parse_problem
from timeomni_t3.shared.remove_numbers import transform

DEFAULT_OUT = "notes/parsa/p2-05-no-numbers-tables.md"

MODELS = ("timeomni-1-7b", "qwen2.5-7b-instruct")
LABEL = {"timeomni-1-7b": "TimeOmni", "qwen2.5-7b-instruct": "Qwen"}
SPLITS = ("id", "ood")
LEVELS = ("original", "half", "none")
TASKS = {
    "scenario_understanding": "Task 1",
    "causality_discovery": "Task 2",
    "decision_making": "Task 4",
}
SPLIT_GROUPS: dict[str, tuple[str, ...]] = {"ID": ("id",), "OOD": ("ood",), "both": SPLITS}

# upstream eval/utils.py: first <answer> tag (extract_answer), then letters and spaces only
_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_NOT_LETTERS = re.compile(r"[^a-zA-Z\s]")

Floats = npt.NDArray[np.float64]
Key = tuple[str, str]
"""(split, question id)"""


class AnalysisError(ValueError):
    """The runs can't be analysed as they are."""


def extract_letter(pred_rat: str) -> str | None:
    """The answer upstream grades, upper case; None if there is no valid answer."""
    m = _ANSWER.search(pred_rat)
    return None if m is None else _NOT_LETTERS.sub("", m.group(1)).strip().upper() or None


# ---------------------------------------------------------------- loading


@dataclass(frozen=True)
class Data:
    cfg: ExperimentConfig
    models: tuple[str, ...]  # models with all runs
    questions: dict[str, dict[str, Question]]  # split → id → official question, sample order
    runs: dict[tuple[str, str, str], dict[str, ScoredItem]]  # (model, split, level) → id → answer
    settings: dict[tuple[str, str, str], RunSettings]

    def items(self, model: str, level: str, keys: Iterable[Key]) -> list[ScoredItem]:
        return [self.runs[model, split, level][qid] for split, qid in keys]


def level_config(cfg: ExperimentConfig, level: str) -> ExperimentConfig:
    """The E2 config at ``level``, or the E0 reproduction config for ``original``."""
    if level == "original":
        return replace(
            cfg,
            experiment=replace(cfg.experiment, id="E0", name="reproduction"),
            condition=replace(cfg.condition, name="original", level="na"),
        )
    if level == "half":
        return replace(cfg, condition=replace(cfg.condition, name="no_numbers", level="half"))
    return replace(cfg, condition=replace(cfg.condition, name="no_numbers", level="none"))


def scores_path(cfg: ExperimentConfig, model: str, split: str, level: str) -> Path:
    return run_path(level_config(cfg, level), split, model) / "scores.json"


def complete_models(cfg: ExperimentConfig, *, allow_missing: bool) -> tuple[str, ...]:
    """The models with all runs. A model with only some of its runs is always an error."""
    found = []
    for model in MODELS:
        runs = [(split, level) for split in SPLITS for level in LEVELS]
        missing = [r for r in runs if not scores_path(cfg, model, *r).is_file()]
        if not missing:
            found.append(model)
        elif not (allow_missing and len(missing) == len(runs)):
            split, level = missing[0]
            raise AnalysisError(
                f"{model} / {split} / {level}: not scored yet, no "
                f"{scores_path(cfg, model, split, level)}"
            )
    return tuple(found)


@dataclass(frozen=True)
class _Source:
    """The question file of one split and level: what a run must have answered."""

    questions: dict[str, Question]
    sha256: str


def _sources(cfg: ExperimentConfig, split: str, scores: Path) -> dict[str, _Source]:
    """The checked question files of one split. ``scores`` is any run: ``load_originals`` needs
    its settings to find the official file, but the split comes from us, not from its label."""
    run = stats.read_run(scores).model_copy(update={"split": split, "benchmark": "timeomni"})
    _, digest, official = stats.load_originals(cfg, run)
    sources = {"original": _Source(official, digest)}
    ids: list[str] | None = None
    for level in LEVELS[1:]:
        c = level_config(cfg, level)
        file = condition_question_path(c, split)
        questions = read_questions(file)
        own = [q.question_id for q in questions]
        if ids is not None and own != ids:
            raise AnalysisError(f"{split}: half and none don't have the same questions")
        ids = own
        expected, _ = transform(
            [official[i] for i in own if i in official], level=level, seed=c.condition.seed, cfg=c
        )
        if questions != expected:
            raise AnalysisError(
                f"{file}: not the t3-transform output of the official questions; make it again"
            )
        sources[level] = _Source({q.question_id: q for q in questions}, file_sha256(file))
    return sources


def _load_run(
    cfg: ExperimentConfig, model: str, split: str, level: str, source: _Source
) -> tuple[RunSettings, dict[str, ScoredItem]]:
    name = f"{model} / {split} / {level}"
    scores = scores_path(cfg, model, split, level)
    run = stats.read_run(scores)
    condition = level_config(cfg, level).condition
    expected = {
        "model": model,
        "split": split,
        "condition": condition.name,
        "level": condition.level,
        "benchmark": "timeomni",
        "n_questions": len(source.questions),
    }
    wrong = {k: getattr(run, k) for k, v in expected.items() if getattr(run, k) != v}
    if wrong:
        raise AnalysisError(f"{name}: run.json says {wrong}, expected {expected}")
    if run.question_sha256 != source.sha256:
        raise AnalysisError(f"{name}: the run used another question file")
    _, items = read_scores(scores)
    stats.check_against_originals(items, source.questions, side=name, unchanged_problem=True)
    by_id = {x.question_id: x for x in items}
    missing = len(source.questions.keys() - by_id.keys())
    if missing:
        raise AnalysisError(f"{name}: {missing} question(s) have no answer")
    for x in items:
        if x.task_type not in TASKS:
            continue  # E0 also has the forecasting task
        letter = extract_letter(x.pred_rat)
        if (x.is_valid, x.reward) != (letter is not None, float(letter == x.response)):
            raise AnalysisError(f"{name}: {x.question_id}: reward disagrees with the letter")
    return run, by_id


def load(cfg: ExperimentConfig, *, allow_missing: bool = False) -> Data:
    """All runs, checked one by one and, within a split, against each other."""
    models = complete_models(cfg, allow_missing=allow_missing)
    if not models:
        raise AnalysisError("no model is scored yet")
    data = Data(cfg, models, {}, {}, {})
    try:
        for split in SPLITS:
            sources = _sources(cfg, split, scores_path(cfg, models[0], split, "original"))
            ids = list(sources["half"].questions)
            data.questions[split] = {i: sources["original"].questions[i] for i in ids}
            shared = set()
            for model in models:
                used = set()
                for level in LEVELS:
                    run, items = _load_run(cfg, model, split, level, sources[level])
                    data.runs[model, split, level] = {i: items[i] for i in ids}
                    data.settings[model, split, level] = run
                    used.add(json.dumps([run.inference, run.decoding, run.upstream_commit]))
                    other = {k: v for k, v in run.inference.items() if k != "batch_size"}
                    shared.add(json.dumps([other, run.decoding, run.upstream_commit]))
                if len(used) > 1:
                    raise AnalysisError(
                        f"{model} / {split}: the levels used different settings: {sorted(used)}"
                    )
            if len(shared) > 1:
                raise AnalysisError(
                    f"{split}: the models used different settings: {sorted(shared)}"
                )
    except stats.PairingError as e:
        raise AnalysisError(str(e)) from e
    return data


# ---------------------------------------------------------------- groups and baselines


@dataclass(frozen=True)
class Group:
    """The questions of one task in one split, or in both."""

    task: str
    split: str
    keys: list[Key]


def groups(data: Data, *, both: bool = True) -> Iterator[Group]:
    for task, task_label in TASKS.items():
        for split_label, splits in SPLIT_GROUPS.items():
            if len(splits) > 1 and not both:
                continue
            keys = [(s, i) for s in splits for i, q in data.questions[s].items()
                    if q.task_type == task]  # fmt: skip
            yield Group(task_label, split_label, keys)


def correct(data: Data, model: str, level: str, keys: Iterable[Key]) -> Floats:
    return np.array([x.reward for x in data.items(model, level, keys)], dtype=float)


def chance(data: Data, keys: Sequence[Key]) -> float:
    """Expected share of right answers of a random option."""
    questions = [data.questions[s][i] for s, i in keys]
    return float(np.mean([1 / len(parse_problem(q).options) for q in questions]))


def top_letter(data: Data, keys: Sequence[Key]) -> float:
    """Share of right answers when always giving the most common gold letter **of the split**."""
    by_split: dict[str, Counter[str]] = {}
    for s, i in keys:
        by_split.setdefault(s, Counter())[data.questions[s][i].response] += 1
    return sum(max(c.values()) for c in by_split.values()) / len(keys)


def binomial_p(k: int, n: int, p: float) -> float:
    """Exact two-sided p-value of ``k`` right answers in ``n`` if each is right with chance ``p``:
    the total probability of all results that are at most as likely as ``k``."""
    pmf = [math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(n + 1)]
    return min(1.0, sum(x for x in pmf if x <= pmf[k] * (1 + 1e-9)))


# ---------------------------------------------------------------- formatting


def pct(share: float) -> str:
    return f"{100 * share:.1f}"


def signed(share: float) -> str:
    return f"{round(100 * share, 1) + 0.0:+.1f}"  # + 0.0: never "-0.0"


def _bootstrap(data: Data) -> dict[str, Any]:
    s = data.cfg.stats
    return {"n": s.bootstrap_samples, "level": s.ci_level, "seed": data.cfg.experiment.seed}


def md_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(x) + " |" for x in lines) + "\n"


# ---------------------------------------------------------------- 1. scores


def score_rows(data: Data) -> list[list[str]]:
    rows = []
    for g in groups(data):
        baselines = [pct(chance(data, g.keys)), pct(top_letter(data, g.keys))]
        for model in data.models:
            for level in LEVELS:
                acc, low, high = stats.mean_ci(
                    correct(data, model, level, g.keys), **_bootstrap(data)
                )
                valid = float(np.mean([x.is_valid for x in data.items(model, level, g.keys)]))
                rows.append(
                    [
                        g.task,
                        g.split,
                        LABEL[model],
                        level,
                        str(len(g.keys)),
                        f"{pct(acc)} [{pct(low)}, {pct(high)}]",
                        pct(valid),
                        *baselines,
                    ]
                )
    return rows


def section_scores(data: Data) -> str:
    headers = (
        "task", "split", "model", "level", "n", "accuracy [95 % CI]", "success rate", "chance",
        "most common letter",
    )  # fmt: skip
    return md_table(headers, score_rows(data))


# ---------------------------------------------------------------- 2. changes


def change_rows(data: Data) -> list[list[str]]:
    rows = []
    for g in groups(data):
        for model in data.models:
            before = correct(data, model, "original", g.keys)
            for level in LEVELS[1:]:
                after = correct(data, model, level, g.keys)
                diff, low, high = stats.paired_bootstrap_ci(before, after, **_bootstrap(data))
                worse, better, p = stats.mcnemar(before == 1.0, after == 1.0)
                rows.append(
                    [
                        g.task,
                        g.split,
                        LABEL[model],
                        f"original → {level}",
                        str(len(g.keys)),
                        f"{pct(float(before.mean()))} → {pct(float(after.mean()))}",
                        f"{signed(diff)} [{signed(low)}, {signed(high)}]",
                        str(worse),
                        str(better),
                        f"{p:.3g}",
                    ]
                )
    return rows


def section_changes(data: Data) -> str:
    headers = (
        "task", "split", "model", "change", "n", "accuracy", "difference [95 % CI]",
        "right → wrong", "wrong → right", "McNemar p",
    )  # fmt: skip
    return md_table(headers, change_rows(data))


# ---------------------------------------------------------------- 3. against guessing


def chance_rows(data: Data) -> list[list[str]]:
    rows = []
    for g in groups(data):
        share, n = chance(data, g.keys), len(g.keys)
        for model in data.models:
            right = int(correct(data, model, "none", g.keys).sum())
            rows.append(
                [
                    g.task,
                    g.split,
                    LABEL[model],
                    str(n),
                    pct(right / n),
                    pct(share),
                    f"{binomial_p(right, n, share):.3g}",
                    pct(top_letter(data, g.keys)),
                ]
            )
    return rows


def section_chance(data: Data) -> str:
    headers = (
        "task", "split", "model", "n", "accuracy at `none`", "chance", "p against chance",
        "most common letter",
    )  # fmt: skip
    return "Exact two-sided binomial test.\n\n" + md_table(headers, chance_rows(data))


# ---------------------------------------------------------------- 4. domains


def domain_rows(data: Data) -> list[list[str]]:
    rows = []
    for g in groups(data, both=False):
        by_domain: dict[str, list[Key]] = {}
        for s, i in g.keys:
            by_domain.setdefault(data.questions[s][i].domain, []).append((s, i))
        for domain, keys in sorted(by_domain.items()):
            for model in data.models:
                acc = [pct(float(correct(data, model, lv, keys).mean())) for lv in LEVELS]
                rows.append([g.task, g.split, domain, str(len(keys)), LABEL[model], *acc])
    return rows


def section_domains(data: Data) -> str:
    headers = ("task", "split", "domain", "n", "model", *LEVELS)
    return (
        "Accuracy in percent. Descriptive only: most domains are small, and Tasks 2 and 4 have "
        "one domain each.\n\n" + md_table(headers, domain_rows(data))
    )


# ---------------------------------------------------------------- 5. letters


def _letters(letters: Iterable[str | None]) -> str:
    count = Counter(x or "none" for x in letters)
    return ", ".join(f"{x} {count[x]}" for x in sorted(count))


def letter_rows(data: Data) -> list[list[str]]:
    rows = []
    for g in groups(data, both=False):
        gold = _letters(data.questions[s][i].response for s, i in g.keys)
        for model in data.models:
            chosen = (
                _letters(extract_letter(x.pred_rat) for x in data.items(model, lv, g.keys))
                for lv in LEVELS
            )
            rows.append([g.task, g.split, gold, LABEL[model], *chosen])
    return rows


def section_letters(data: Data) -> str:
    headers = ("task", "split", "gold", "model", *LEVELS)
    return (
        '"none 1" = one answer without a valid letter; "A B" = two letters, graded as wrong.\n\n'
        + md_table(headers, letter_rows(data))
    )


# ---------------------------------------------------------------- 6. between the models


def _difference(before: Floats, after: Floats, data: Data) -> str:
    diff, low, high = stats.paired_bootstrap_ci(before, after, **_bootstrap(data))
    return f"{signed(diff)} [{signed(low)}, {signed(high)}]"


def model_rows(data: Data) -> list[list[str]]:
    """TimeOmni minus Qwen on the same questions, at each level and in the change from original."""
    rows = []
    for g in groups(data):
        first = [correct(data, m, "original", g.keys) for m in MODELS]
        for level in LEVELS:
            timeomni, qwen = (correct(data, m, level, g.keys) for m in MODELS)
            only_qwen, only_timeomni, p = stats.mcnemar(qwen == 1.0, timeomni == 1.0)
            changes = (
                "–"
                if level == "original"
                else _difference(qwen - first[1], timeomni - first[0], data)
            )
            rows.append(
                [
                    g.task,
                    g.split,
                    level,
                    str(len(g.keys)),
                    pct(float(timeomni.mean())),
                    pct(float(qwen.mean())),
                    _difference(qwen, timeomni, data),
                    str(only_timeomni),
                    str(only_qwen),
                    f"{p:.3g}",
                    changes,
                ]
            )
    return rows


def section_models(data: Data) -> str:
    if data.models != MODELS:
        return "Open: needs the runs of both models.\n"
    headers = (
        "task", "split", "level", "n", "TimeOmni", "Qwen", "TimeOmni - Qwen [95 % CI]",
        "only TimeOmni right", "only Qwen right", "McNemar p",
        "difference of the changes [95 % CI]",
    )  # fmt: skip
    return (
        "The last column is the change of TimeOmni from the original questions minus the change of "
        "Qwen: below 0 means that TimeOmni loses more.\n\n" + md_table(headers, model_rows(data))
    )


# ---------------------------------------------------------------- the file

SECTIONS: dict[str, Callable[[Data], str]] = {
    "Scores and baselines": section_scores,
    "Changes from the original questions, paired": section_changes,
    "Without numbers against guessing": section_chance,
    "Domains": section_domains,
    "Chosen letters": section_letters,
    "TimeOmni against Qwen, paired": section_models,
}
SECTION_TITLES = tuple(SECTIONS)


def render(data: Data) -> str:
    s = data.cfg.stats
    batch = "; ".join(
        f"{LABEL[m]} "
        + ", ".join(
            f"{data.settings[m, split, 'original'].inference.get('batch_size')} ({split.upper()})"
            for split in SPLITS
        )
        for m in data.models
    )
    missing = [f"{LABEL[m]}: open, its runs are missing.\n" for m in MODELS if m not in data.models]
    intro = (
        "# P2-05 · Remove the numbers: tables (generated)\n\n"
        "Generated by `python -m timeomni_t3.parsa.no_numbers_analysis`; do not edit by hand. "
        "Counts, letters and percentages only: no question text, no model output.\n\n"
        "Levels: `original` (E0 answers to the same questions), `half` (first half of every "
        "series), `none` (no series). Accuracy in percent, invalid = wrong. Intervals: "
        f"bootstrap, {s.bootstrap_samples:,} resamples, seed {data.cfg.experiment.seed}. The "
        "p-values are not corrected for many tests.\n\n"
        f"Runs: batch size {batch}, the same for all levels of a split.\n"
    )
    parts = ["\n".join([intro, *missing])]
    for k, (title, section) in enumerate(SECTIONS.items(), start=1):
        parts.append(f"## {k}. {title}\n\n{section(data)}")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2-05 remove-the-numbers analysis (Parsa).")
    ap.add_argument("--config", default="configs/e2_no_numbers.yaml")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument(
        "--allow-missing", action="store_true", help="leave out a model that has no runs yet"
    )
    args = ap.parse_args(argv)
    try:
        data = load(load_config(args.config, args.set), allow_missing=args.allow_missing)
    except AnalysisError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    atomic_write(Path(args.out), render(data))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
