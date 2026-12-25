"""Extension B: TSRBench → TimeOmni questions (P2-07, owner: Parsa).

Source: TSRBench (arXiv 2601.18744, ICML 2026), Hugging Face ``umd-zhou-lab/TSRBench`` at
revision :data:`REVISION` (every file's SHA-256 is pinned in :data:`FILE_SHA256`), downloaded
to ``data/raw/tsrbench/`` (gitignored; never commit the data, the license is not stated).
Feasibility: ``notes/parsa/p2-06-tsrbench-go-no-go.md``;
decisions and counts: ``notes/parsa/p2-07-tsrbench-counts.md``.

Decisions (10 Dec 2026):

1. **Numbers.** Each series is printed with a fixed number of decimals: at least 2 (like the
   official TSRBench text pipeline, ``f"{v:.2f}"``) and enough that one rounding step is at most
   1 % of the series' standard deviation (at most 6). A series whose values are all whole
   numbers is printed as integers. Never an exponent, so the shared parser always finds the
   series. Series inside the options use the decimals of the question's input series, so every
   option has the same number format (in the raw forecasting data the gold option has clean
   values and most distractors have float noise such as ``18519.300000000003``).
2. **Length.** A question is dropped as ``too_long`` if its prompt (system + user, Qwen chat
   template) is longer than ``inference.max_model_len`` − :data:`ANSWER_ROOM`. With 16,384 this
   removes the whole ECG task and all abductive questions, keeps only the Elbe Flood part of
   causal reasoning, and the short temporal-relation questions.
3. **Few-shot** (``k`` solved examples, answer only: TSRBench has no reasoning traces) for every
   task except :data:`NO_FEW_SHOT`. The pool is split off first (questions that share a series
   stay on the same side); each task uses the same ``k`` examples for all its questions. A
   question whose few-shot prompt is too long is dropped from the sample as ``too_long_fewshot``,
   so zero-shot, few-shot and no-numbers stay paired.

The 4 TimeSeriesExam tasks (all of ``perception/``) are dropped as ``timeseriesexam_overlap``
(team rule: TimeOmni-1 Appendix K already covers TimeSeriesExam). A question whose options are
not all different after formatting is dropped as ``identical_options`` (before the length check).

``t3-convert`` refuses to overwrite a committed id list with a different sample; delete the file
to change the sample on purpose (same rule as ``t3-sample``).

Every question gets ``task_type = "scenario_understanding"`` (the official scorer only accepts
the 4 TimeOmni task names; it accepts any option letter) and TimeOmni's choice-task system
prompt; the TSRBench task is kept in ``source_category``.

Run: ``t3-convert --config configs/e6_tsrbench.yaml`` (needs ``tokenizers`` and
``.hf/tokenizers/qwen2.5-7b-instruct/tokenizer.json``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from timeomni_t3.common.config import ConfigError, ExperimentConfig
from timeomni_t3.common.ids import read_ids, write_ids
from timeomni_t3.common.paths import few_shot_question_path, sample_ids_path, source_question_path
from timeomni_t3.common.records import file_sha256, write_questions
from timeomni_t3.common.schema import Question
from timeomni_t3.parsa.testset_analysis import (
    CHAT_TEMPLATE,
    DEFAULT_TOKENIZER_DIR,
    load_token_counter,
)
from timeomni_t3.shared.problem_parser import parse_text

log = logging.getLogger(__name__)

DATASET = "umd-zhou-lab/TSRBench"
REVISION = "de20bef327be628cb79fc8f93965ba904470f3fc"

SYSTEM_PROMPT = (
    "Output Format:\n"
    "<think>Your step-by-step reasoning process that justifies your answer</think>\n"
    "<answer>Your final answer(Note: Only output a single uppercase letter of the correct "
    "option)</answer>"
)
"""TimeOmni's system prompt for its 3 choice tasks (identical in all 3, checked 10 Dec)."""

TASK_TYPE = "scenario_understanding"
ANSWER_ROOM = 2048
"""Tokens kept free for the answer: the RL response cap in training (paper Appendix H)."""

TASK_FILES: dict[str, str] = {
    "abductive_reasoning": "reasoning/abductive_reasoning.jsonl",
    "causal_reasoning": "reasoning/causal_reasoning.jsonl",
    "deductive_reasoning": "reasoning/deductive_reasoning.jsonl",
    "etiological_reasoning": "reasoning/etiological_reasoning.jsonl",
    "inductive_reasoning": "reasoning/inductive_reasoning.jsonl",
    "numerical_reasoning": "reasoning/numerical_reasoning.jsonl",
    "temporal_relation_reasoning": "reasoning/temporal_relation_reasoning.jsonl",
    "event_prediction": "prediction/event_prediction.jsonl",
    "time_series_forecasting": "prediction/time_series_forecasting.jsonl",
    "qualitative_decision": "decision/qualitative_decision.jsonl",
    "quantitative_decision": "decision/quantitative_decision.jsonl",
}
"""TSRBench task (our ``source_category``) → file under ``data/raw/tsrbench/``."""

DROPPED_FILES: dict[str, str] = {"perception/perception.jsonl": "timeseriesexam_overlap"}

FILE_SHA256: dict[str, str] = {
    "reasoning/abductive_reasoning.jsonl": (
        "4eb3ef5269a06e14e1a7a33db0797e5b39d4366a46d052d5561f8eda2f8400f3"
    ),
    "reasoning/causal_reasoning.jsonl": (
        "6b64686b14eaad15f3fad355910939cc925ecc2009ab174357b9ddc8032da9c7"
    ),
    "reasoning/deductive_reasoning.jsonl": (
        "992512dc85aa0b88c4919968a2f15b9fde55d3fda1dfe7f85125dba249836712"
    ),
    "reasoning/etiological_reasoning.jsonl": (
        "1f3dce8abe67f8b0df609022dacf0c899f86baed2baca59a16b30fe95f7cc989"
    ),
    "reasoning/inductive_reasoning.jsonl": (
        "44dbc25e307a71de4ca32a046dcca272dfc9d90a05538858e590ea42a347ce6d"
    ),
    "reasoning/numerical_reasoning.jsonl": (
        "3afb173538bf919fbd05a319d12f933d44f3e35c22ba4c5d7fda634b6789bb7b"
    ),
    "reasoning/temporal_relation_reasoning.jsonl": (
        "c39f182046e962f8fb022dfa53ccf1d5ea863e1484f692a3e0319976136c774c"
    ),
    "prediction/event_prediction.jsonl": (
        "ab21af890047f5ce1a63148a2524476292d66c5e14874cc75e6f2e65a20643f1"
    ),
    "prediction/time_series_forecasting.jsonl": (
        "3989e00637156234692bc5a98ae26bc11b7ea4ab6ebca1ed8889a5b13d3b91dc"
    ),
    "decision/qualitative_decision.jsonl": (
        "0114656d1d048d14da7830b4afee91126ef2d4ca86cf4f774e1949a66f22c280"
    ),
    "decision/quantitative_decision.jsonl": (
        "ed42aa982cc5d4840628c45bcb29d79225abdcc613ff86954a80aa65f90a3489"
    ),
    "perception/perception.jsonl": (
        "a47e933f62dd6cf7ddaf9556f264daca4f5ae5ed639dd3164d0b6d2b81e0303c"
    ),
}
"""SHA-256 of every file at :data:`REVISION`, the dropped ones included (their counts are
reported). Checked on 19 Dec against the ETags Hugging Face recorded at download: SHA-256 for the
2 LFS files, git blob SHA-1 for the other 10; all 12 matched."""

NO_FEW_SHOT: frozenset[str] = frozenset({"deductive_reasoning", "time_series_forecasting"})
"""Tasks without a few-shot condition: their 4 options are series, so a 3-shot prompt is about
4 × 6,300 (deductive) or 4 × 5,900 (forecasting, median) tokens and never fits."""

POOL_PER_TASK = 10
"""Few-shot pool size per task, split off before sampling (never evaluated)."""

DROP_REASONS: dict[str, str] = {
    "timeseriesexam_overlap": "TimeSeriesExam task (perception), covered by TimeOmni App. K",
    "identical_options": "two or more options have the same text after formatting",
    "too_long": "prompt longer than max_model_len minus the answer room",
    "too_long_fewshot": "few-shot prompt longer than max_model_len minus the answer room",
}

FORECAST_EXTRA_NAMES = ("High", "Low", "Open")
"""Forecasting items have 4 series but only the name ``Closing Price``: the other 3 are the daily
high, low and open (checked 10 Dec: series 2 is the maximum and series 3 the minimum at every
step in all 720 items; alphabetical order Close, High, Low, Open)."""

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_TEXT_LIST = re.compile(r"\[([^\[\]]*)\]")
_RANGE_BEFORE = re.compile(r"\brange\s+\Z", re.IGNORECASE)
_LETTER_PREFIX = re.compile(r"^([A-Z])\)\s*")

TokenCounter = Callable[[str], int]


# ---------------------------------------------------------------- numbers


def _is_number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def is_numeric_series(values: object) -> bool:
    """A non-empty list of numbers (numeric strings count: temporal relation stores them so)."""
    if not isinstance(values, list) or not values:
        return False
    return all(_is_number(v) or (isinstance(v, str) and _NUMBER.fullmatch(v)) for v in values)


def _floats(values: Sequence[Any]) -> list[float]:
    return [float(v) for v in values]


def series_decimals(values: Sequence[Any]) -> int:
    """At least 2, enough for 1 % of the standard deviation, at most 6.

    ``math.fsum``, not ``sum``: ``sum`` of floats rounds differently before Python 3.12, so the
    same series could get other decimals (and the question file another SHA-256).
    """
    xs = _floats(values)
    if min(xs) == max(xs):  # constant: the mean can be off by one rounding step, so sd > 0
        return 2
    mean = math.fsum(xs) / len(xs)
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / len(xs))
    if sd == 0:
        return 2
    return min(6, max(2, math.ceil(-math.log10(sd / 100))))


def _whole(values: Sequence[Any]) -> bool:
    return all(float(v).is_integer() for v in values)


def format_series(values: Sequence[Any], decimals: int | None = None) -> str:
    """``[v1, v2, …]`` like TimeOmni's own data; see decision 1 in the module docstring."""
    if _whole(values):
        return "[" + ", ".join(str(int(float(v))) for v in values) + "]"
    d = series_decimals(values) if decimals is None else decimals
    return "[" + ", ".join(f"{x:.{d}f}" for x in _floats(values)) + "]"


def format_text_series(values: Sequence[Any]) -> str:
    """A list that is not numeric (e.g. time stamps), written as is."""
    return "[" + ", ".join(str(v) for v in values) + "]"


def protect_text_lists(text: str) -> str:
    """Rewrite a range *inside the question text* so the parser does not take it for a series:
    ``range [-20, 20]`` → ``range from -20 to 20``. Any other number list is an error, never a
    silent rewrite; lists with text (formulas, time stamps) stay. Scan of all 3,425 kept items
    (19 Dec): 560 have a list, the only number list is ``range [-20, 20]`` (150 etiological)."""

    def repl(m: re.Match[str]) -> str:
        items = [x.strip() for x in m.group(1).split(",")]
        if not all(_NUMBER.fullmatch(x) for x in items):
            return m.group(0)
        if len(items) != 2 or not _RANGE_BEFORE.search(text, 0, m.start()):
            raise ValueError(f"number list in the question text: {m.group(0)!r}")
        return f"from {items[0]} to {items[1]}"

    return _TEXT_LIST.sub(repl, text)


# ---------------------------------------------------------------- one item → text


@dataclass(frozen=True)
class Rendered:
    """One TSRBench item as TimeOmni text, before it becomes a :class:`Question`."""

    category: str
    index: int
    problem: str
    answer: str
    domain: str
    n_series: int
    series_key: str  # hash of the input series (pool and sample never share one)

    @property
    def question_id(self) -> str:
        return f"tsrbench_{self.category}_{self.index:04d}"


def _series_key(series: object) -> str:
    return hashlib.sha256(json.dumps(series, sort_keys=True).encode()).hexdigest()[:16]


def _option_text(value: Any, letter: str, decimals: int) -> str:
    if isinstance(value, str) and value.lstrip().startswith("["):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return str(value)
    if is_numeric_series(value):
        return format_series(value, None if _whole(value) else decimals)
    if isinstance(value, list):  # causal: 0/1 adjacency matrix
        return json.dumps(value).replace(".0,", ",").replace(".0]", "]")
    text = str(value).strip()
    m = _LETTER_PREFIX.match(text)  # quantitative decision repeats its letter: "A) SMA…"
    return text[m.end() :] if m and m.group(1) == letter else text


def _options_block(items: list[tuple[str, Any]], decimals: int) -> str:
    return "Options:\n" + "\n".join(f"{k}. {_option_text(v, k, decimals)}" for k, v in items)


def render(category: str, index: int, item: dict[str, Any]) -> Rendered:
    """Write one raw TSRBench item as a TimeOmni ``problem`` (no system prompt)."""
    if category == "abductive_reasoning":
        return _render_abductive(index, item)
    series: list[list[Any]] = item["timeseries"]
    names: list[str] = list(item.get("name_of_series") or [])
    if not names:  # 50 numerical-reasoning items have no names
        names = [f"Series {i + 1}" for i in range(len(series))]
    elif category == "time_series_forecasting" and len(names) == 1 and len(series) == 4:
        names += FORECAST_EXTRA_NAMES
    lines, decs, n_numeric = [], [], 0
    for name, values in zip(names, series, strict=True):
        if is_numeric_series(values):
            n_numeric += 1
            if not _whole(values):
                decs.append(series_decimals(values))
            lines.append(f"'{name}': {format_series(values)}")
        else:
            lines.append(f"'{name}': {format_text_series(values)}")
    choices = item["choices"]
    items = (
        sorted(choices.items())
        if isinstance(choices, dict)
        else [(chr(65 + i), v) for i, v in enumerate(choices)]
    )
    problem = (
        protect_text_lists(str(item["question"]).strip())
        + "\nHere are the time series:\n"
        + "\n".join(lines)
        + "\n"
        + _options_block(items, max(decs, default=2))
    )
    return Rendered(
        category,
        index,
        problem,
        str(item["answer"]).strip(),
        str(item.get("domain") or "tsrbench"),
        n_numeric,
        _series_key(series),
    )


def _render_abductive(index: int, item: dict[str, Any]) -> Rendered:
    """Like the official abductive prompt (past and future events, win probabilities), with the
    win probabilities as two series instead of a table so the shared tools can find them."""
    ctx, mcq, ts = item["context"], item["multiple_choice_question"], item["numerical_time_series"]
    past = "\n".join(
        f"- {t}: {e}" for t, e in zip(ctx["history_times"], ctx["history_events"], strict=True)
    )
    future = "\n".join(
        f"- {t}: {e}" for t, e in zip(ctx["future_times"], ctx["future_events"], strict=True)
    )
    times = ctx["history_times"] + ctx["future_times"]
    win_a = ts["wp_Team A"]["history"] + ts["wp_Team A"]["future"]
    win_b = ts["wp_Team B"]["history"] + ts["wp_Team B"]["future"]
    items = [(chr(65 + i), v) for i, v in enumerate(mcq["choices"])]
    problem = (
        "You are an expert in basketball game analysis. Your task is to perform abductive "
        "reasoning.\nGiven a sequence of past events, future events, and corresponding time "
        "series data from a game, determine the most plausible event that occurred in between "
        "to link them.\n\n"
        f"Past Events (History):\n{past}\n\n... [A CRITICAL EVENT HAPPENED HERE] ...\n\n"
        f"Future Events:\n{future}\n\n"
        "Time Series Data (Win Probability):\n"
        f"'Time': {format_text_series(times)}\n"
        f"'Team A win probability': {format_series(win_a)}\n"
        f"'Team B win probability': {format_series(win_b)}\n\n"
        f"{protect_text_lists(str(mcq['question']).strip())}\n" + _options_block(items, 2)
    )
    return Rendered(
        "abductive_reasoning",
        index,
        problem,
        str(mcq["answer"]).strip(),
        "Basketball",
        2,
        _series_key(ts),
    )


def check_rendered(r: Rendered) -> None:
    """The shared parser must find exactly the rendered input series and options, and the gold
    letter must be one of them (else remove-the-numbers would touch the wrong text)."""
    parsed = parse_text(r.problem, choice=True)
    if len(parsed.series) != r.n_series:
        raise ValueError(
            f"{r.question_id}: parser finds {len(parsed.series)} series, rendered {r.n_series}"
        )
    if r.answer not in parsed.options:
        raise ValueError(f"{r.question_id}: gold {r.answer!r} not in {sorted(parsed.options)}")


def identical_options(r: Rendered) -> list[list[str]]:
    """Groups of option letters with the same text after formatting (empty list: all differ).

    Such a question can't be answered fairly: the model may pick the gold's text under another
    letter. In TSRBench @ ``de20bef`` it happens only for 3 causal items, where the options are
    already identical strings in the source data; the number format adds no new case.
    """
    by_text: dict[str, list[str]] = defaultdict(list)
    for letter, text in sorted(parse_text(r.problem, choice=True).options.items()):
        by_text[text.strip()].append(letter)
    return [letters for letters in by_text.values() if len(letters) > 1]


def to_question(r: Rendered) -> Question:
    return Question(
        question_id=r.question_id,
        problem=r.problem,
        response=r.answer,
        task_type=TASK_TYPE,
        domain=r.domain,
        system=SYSTEM_PROMPT,
        source_category=r.category,
    )


def prompt_tokens(q: Question, count: TokenCounter) -> int:
    return count(CHAT_TEMPLATE.format(system=q.system, user=q.problem))


# ---------------------------------------------------------------- few-shot


def few_shot_problem(problem: str, examples: Sequence[Question]) -> str:
    """``problem`` after ``examples`` (answer only: TSRBench has no reasoning traces)."""
    parts = [f"Here are {len(examples)} solved examples, then the question to answer."]
    for i, ex in enumerate(examples, 1):
        parts.append(f"### Example {i}\n{ex.problem}\nCorrect answer: {ex.response}")
    parts.append(f"### Question\n{problem}")
    return "\n\n".join(parts)


def pick_examples(pool: Sequence[Question], *, k: int, seed: int) -> list[Question]:
    """``k`` short examples (the shorter half of the pool), different gold letters if possible."""
    if len(pool) < k:
        raise ValueError(f"few-shot pool has {len(pool)} questions, need {k}")
    rng = random.Random(seed)
    short = sorted(pool, key=lambda q: (len(q.problem), q.question_id))[: max(k, len(pool) // 2)]
    rng.shuffle(short)
    chosen: list[Question] = []
    for q in short:  # first pass: new letters only
        if len(chosen) < k and q.response not in {c.response for c in chosen}:
            chosen.append(q)
    for q in short:
        if len(chosen) < k and q not in chosen:
            chosen.append(q)
    return sorted(chosen, key=lambda q: q.question_id)


def build_few_shot(
    questions: list[Question], pool: list[Question], *, k: int, with_reasoning: bool, seed: int
) -> list[Question]:
    """Prepend ``k`` solved examples from ``pool`` (same TSRBench task, never the question
    itself) to each ``problem``; ids, gold answers and system prompt stay unchanged. Tasks in
    :data:`NO_FEW_SHOT` are left out."""
    if with_reasoning:
        raise ConfigError("TSRBench has no reasoning traces: set few_shot_with_reasoning: false")
    by_task: dict[str | None, list[Question]] = defaultdict(list)
    for q in pool:
        by_task[q.source_category].append(q)
    examples = {
        task: pick_examples(items, k=k, seed=seed)
        for task, items in by_task.items()
        if task not in NO_FEW_SHOT
    }
    pool_ids = {q.question_id for q in pool}
    out = []
    for q in questions:
        if q.source_category in NO_FEW_SHOT:
            continue
        if q.question_id in pool_ids:
            raise ValueError(f"{q.question_id} is both in the pool and evaluated")
        problem = few_shot_problem(q.problem, examples[q.source_category])
        out.append(q.model_copy(update={"problem": problem}))
    return out


# ---------------------------------------------------------------- pool and sample


def split_pool(
    questions: Sequence[Question], keys: dict[str, str], *, per_task: int, seed: int
) -> tuple[list[Question], list[Question]]:
    """Per task, move ``per_task`` questions to the few-shot pool; questions that share a
    series (same ``keys`` value) always go to the same side. Returns (pool, rest)."""
    rng = random.Random(seed)
    pool: list[Question] = []
    rest: list[Question] = []
    by_task: dict[str | None, list[Question]] = defaultdict(list)
    for q in questions:
        by_task[q.source_category].append(q)
    for task in sorted(by_task, key=str):
        groups: dict[str, list[Question]] = defaultdict(list)
        for q in by_task[task]:
            groups[keys[q.question_id]].append(q)
        order = sorted(groups)
        rng.shuffle(order)
        taken = 0
        for g in order:
            if taken < per_task:
                pool.extend(groups[g])
                taken += len(groups[g])
            else:
                rest.extend(groups[g])
    return pool, rest


def stratified_sample(questions: Sequence[Question], *, size: int, seed: int) -> list[Question]:
    """Equal share per task (the remainder goes to the first tasks in name order); a task with
    too few questions gives its unused share to the others."""
    rng = random.Random(seed)
    by_task: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        by_task[str(q.source_category)].append(q)
    tasks = sorted(by_task)
    quota = dict.fromkeys(tasks, 0)
    left = min(size, len(questions))
    while left:
        open_tasks = [t for t in tasks if quota[t] < len(by_task[t])]
        for t in open_tasks[:left]:
            quota[t] += 1
        left -= min(left, len(open_tasks))
    chosen: list[Question] = []
    for t in tasks:
        items = sorted(by_task[t], key=lambda q: q.question_id)
        chosen.extend(rng.sample(items, quota[t]))
    return sorted(chosen, key=lambda q: q.question_id)


# ---------------------------------------------------------------- whole benchmark


@dataclass(frozen=True)
class Conversion:
    """Result of :func:`convert_items`."""

    sample: list[Question]
    few_shot: list[Question]
    pool: list[Question]
    drops: dict[str, Counter[str]]  # reason → per-task counts
    available: Counter[str]  # per task: questions left after every drop (before sampling)


def convert_items(
    raw: dict[str, list[dict[str, Any]]],
    *,
    count: TokenCounter,
    max_model_len: int,
    sample_size: int,
    k: int,
    seed: int,
    dropped: dict[str, int] | None = None,
) -> Conversion:
    """Convert ``raw`` (task → items), drop, split the pool, sample, build few-shot."""
    limit = max_model_len - ANSWER_ROOM
    drops: dict[str, Counter[str]] = defaultdict(Counter)
    for reason, n in (dropped or {}).items():
        drops[reason]["perception"] += n
    kept: list[Question] = []
    keys: dict[str, str] = {}
    for task in sorted(raw):
        for i, item in enumerate(raw[task]):
            r = render(task, i, item)
            check_rendered(r)
            if identical_options(r):
                drops["identical_options"][task] += 1
                continue
            q = to_question(r)
            if prompt_tokens(q, count) > limit:
                drops["too_long"][task] += 1
                continue
            kept.append(q)
            keys[q.question_id] = r.series_key
    pool, rest = split_pool(kept, keys, per_task=POOL_PER_TASK, seed=seed)
    fits: list[Question] = []
    for fs in build_few_shot(rest, pool, k=k, with_reasoning=False, seed=seed):
        if prompt_tokens(fs, count) > limit:
            drops["too_long_fewshot"][str(fs.source_category)] += 1
        else:
            fits.append(fs)
    fits_ids = {q.question_id for q in fits}
    candidates = [q for q in rest if q.source_category in NO_FEW_SHOT or q.question_id in fits_ids]
    sample = stratified_sample(candidates, size=sample_size, seed=seed)
    chosen = {q.question_id for q in sample}
    few_shot = [q for q in fits if q.question_id in chosen]
    available = Counter(str(q.source_category) for q in candidates)
    return Conversion(sample, few_shot, pool, dict(drops), available)


_DOWNLOAD_HINT = "--revision, see notes/parsa/p2-07-tsrbench-counts.md"


def check_files(raw_dir: Path) -> None:
    """Refuse a missing file or one whose SHA-256 is not the pinned one (:data:`FILE_SHA256`)."""
    for rel, expected in sorted(FILE_SHA256.items()):
        path = raw_dir / rel
        if not path.is_file():
            raise ConfigError(f"{path} not found; download {DATASET} ({_DOWNLOAD_HINT})")
        found = file_sha256(path)
        if found != expected:
            raise ConfigError(
                f"{path}: SHA-256 {found[:12]}…, expected {expected[:12]}… (revision "
                f"{REVISION[:7]}); download again ({_DOWNLOAD_HINT})"
            )


def load_raw(raw_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Read every task file; count the dropped files' items by reason."""
    raw: dict[str, list[dict[str, Any]]] = {}
    for task, rel in TASK_FILES.items():
        path = raw_dir / rel
        if not path.is_file():
            raise ConfigError(f"{path} not found; download {DATASET} ({_DOWNLOAD_HINT})")
        lines = path.read_text(encoding="utf-8").splitlines()
        raw[task] = [json.loads(line) for line in lines if line.strip()]
    dropped: Counter[str] = Counter()
    for rel, reason in DROPPED_FILES.items():
        path = raw_dir / rel
        if not path.is_file():  # its items must still be counted as dropped
            raise ConfigError(f"{path} not found; download {DATASET} ({_DOWNLOAD_HINT})")
        text = path.read_text(encoding="utf-8")
        dropped[reason] += sum(1 for line in text.splitlines() if line.strip())
    return raw, dict(dropped)


def convert(cfg: ExperimentConfig) -> list[Path]:
    """Convert, sample and write the question files; return the written paths."""
    raw_dir = Path(cfg.data.raw_dir) / "tsrbench"
    count = load_token_counter(DEFAULT_TOKENIZER_DIR)
    if count is None:
        raise ConfigError(f"{DEFAULT_TOKENIZER_DIR}/tokenizer.json not found (needs tokenizers)")
    check_files(raw_dir)
    raw, dropped = load_raw(raw_dir)
    result = convert_items(
        raw,
        count=count,
        max_model_len=cfg.inference.max_model_len,
        sample_size=cfg.data.benchmark_sample_size,
        k=cfg.condition.few_shot_k,
        seed=cfg.experiment.seed,
        dropped=dropped,
    )
    for reason, per_task in sorted(result.drops.items()):
        log.info(
            "dropped %s: %d %s", reason, sum(per_task.values()), dict(sorted(per_task.items()))
        )
    log.info("available after drops: %s", dict(sorted(result.available.items())))
    log.info(
        "sample per task: %s",
        dict(sorted(Counter(str(q.source_category) for q in result.sample).items())),
    )
    split = cfg.data.splits[0]
    ids_path = sample_ids_path(cfg)
    ids = [q.question_id for q in result.sample]
    if ids_path.is_file() and read_ids(ids_path) != ids:
        raise ConfigError(
            f"{ids_path} already exists with different sample ids; refusing to overwrite a "
            "committed id list (delete it first to change the sample on purpose)"
        )
    write_ids(ids_path, ids)
    src = source_question_path(cfg, split)
    write_questions(src, result.sample)
    fs = few_shot_question_path(cfg, split)
    write_questions(fs, result.few_shot)
    return [ids_path, src, fs]
