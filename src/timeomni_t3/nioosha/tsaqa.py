"""Extension B: TSAQA → TimeOmni questions (P1-07, owner: Nioosha).

Source: TSAQA (arXiv 2601.23204), Hugging Face ``TSAQA/TSAQA-Benchmark`` at revision
:data:`REVISION`, file ``data/raw/tsaqa/test.parquet`` (42,000 questions, MIT; downloaded by
``data/download_tsaqa.sh``, never committed). Its SHA-256 is pinned in :data:`PARQUET_SHA256`:
question ids are row numbers of that file, so another file is refused.
Feasibility: ``notes/nioosha/tsaqa-feasibility.md``;
decisions and counts: ``notes/nioosha/p1-07-tsaqa-conversion.md``.

The converter follows the TSRBench one (:mod:`timeomni_t3.parsa.tsrbench`) and reuses its
pool split, sampler, few-shot text and token count.

Decisions (the ones marked *proposed* are to be confirmed in review):

1. **Text.** ``Time series: [v1, v2, …]``, ``Context: …``, the question, then an ``Options:``
   line with ``A. text``, ``B. text``, … like TimeOmni's own questions. The series is
   ``input_ts`` exactly as stored (z-scored, at most 4 decimals), not ``raw_ts``. A
   ``comparison`` question has two series, written ``Time series 1`` / ``Time series 2`` (the
   questions use these names), each followed by its own context.
2. **Context** (*proposed*). ``meta_info`` is one description, or a JSON list of them. In
   ``comparison`` the list has one description per series. In ``data_transformation`` and
   ``temporal_relationship`` only the first entry describes the input series; the others
   describe the sources of the wrong choices, so only the first is shown.
3. **Answer instruction** (*proposed*). The benchmark's "Respond ONLY with the letter of the
   correct choice (…)" sentence is removed: it contradicts TimeOmni's system prompt (reasoning
   first, then the answer). The removals are counted.
4. **True-or-false letters** (*proposed*). ``T: True.`` / ``F: False.`` become ``A. True.`` /
   ``B. False.`` (:data:`TF_LETTERS`), and the gold answer is mapped the same way. The
   official scorer accepts any letter, but the shared parser only accepts ``A``, ``B``, … in
   order, and the remove-the-numbers transform drops a question whose letters it rejects.
5. **Ids.** TSAQA has no id field: the id is the row number in ``test.parquet``
   (``tsaqa_test_000123``).
6. **Drops** (:data:`DROP_REASONS`), in this order: ordering answers, duplicate prompts,
   identical options, ``too_long``, questions that share a series with the few-shot pool,
   ``too_long_fewshot``. The length rule is TSRBench's: prompt (system + user, Qwen chat
   template) longer than ``inference.max_model_len`` − :data:`ANSWER_ROOM`.
7. **Strata.** ``source_category`` is ``task/question_type``; the ``ordering`` questions are
   split by their answer (a letter, true-or-false, or an ordering, which is dropped). The
   sample takes an equal share per stratum (*proposed*). ``domain`` is the question's domain
   if it has exactly one, else ``mixed`` (the field mixes plain strings and JSON lists).
8. **Few-shot.** :data:`POOL_PER_STRATUM` questions per stratum are split off first and never
   evaluated. Questions that share an input series stay on the same side, and a question that
   still shares a series with a pool question of another stratum is dropped. Every question of
   a stratum gets the same ``k`` short examples, answers only (TSAQA has no gold reasoning). A
   question whose few-shot prompt is too long is dropped from every condition, so zero-shot,
   few-shot and no-numbers use the same questions.
9. **File order.** The sample cycles through the strata (first question of each stratum, then
   the second, …), so a ``--set inference.limit=20`` test run sees every stratum.

Not decided here (team): how remove-the-numbers treats the series inside the choices of
``data_transformation`` and ``temporal_relationship``. They are written under ``Options:``, so
the shared parser reads them as options and the transform keeps them. In the true-or-false
versions of these two tasks the candidate series is part of the question text, so the parser
reads it as a second series and the transform removes it.

Every question is checked with the shared parser (:func:`check_rendered`). ``t3-convert``
refuses to overwrite a committed id list with a different sample; delete the file to change
the sample on purpose (same rule as ``t3-sample``).

Every question gets ``task_type = "scenario_understanding"`` (the official scorer only accepts
the 4 TimeOmni task names) and TimeOmni's choice-task system prompt.

Run: ``t3-convert --config configs/e5_tsaqa.yaml`` (needs ``pyarrow``, ``tokenizers`` and
``.hf/tokenizers/qwen2.5-7b-instruct/tokenizer.json``).
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from timeomni_t3.common.config import ConfigError, ExperimentConfig
from timeomni_t3.common.ids import read_ids, write_ids
from timeomni_t3.common.paths import few_shot_question_path, sample_ids_path, source_question_path
from timeomni_t3.common.records import file_sha256, write_questions
from timeomni_t3.common.schema import Question
from timeomni_t3.nioosha.tsaqa_check import (
    CHOICES_HEADER,
    DATASET_REPO,
    DATASET_REVISION,
    Row,
    duplicate_groups,
    load_rows,
    strip_instruction,
)
from timeomni_t3.nioosha.tsaqa_check import PARQUET_SHA256 as _PINNED_SHA256
from timeomni_t3.parsa.testset_analysis import DEFAULT_TOKENIZER_DIR, load_token_counter
from timeomni_t3.parsa.tsrbench import (
    ANSWER_ROOM,
    SYSTEM_PROMPT,
    TASK_TYPE,
    TokenCounter,
    few_shot_problem,
    pick_examples,
    prompt_tokens,
    split_pool,
    stratified_sample,
)
from timeomni_t3.shared.problem_parser import parse_text
from timeomni_t3.shared.remove_numbers import BLOCKING_ISSUES

log = logging.getLogger(__name__)

DATASET = DATASET_REPO
REVISION = DATASET_REVISION
PARQUET_SHA256 = _PINNED_SHA256
"""SHA-256 of ``test.parquet`` at :data:`REVISION` (same value as ``data/download_tsaqa.sh``)."""
PARQUET_NAME = "tsaqa/test.parquet"

POOL_PER_STRATUM = 10
"""Few-shot pool size per stratum, split off before sampling (never evaluated)."""

TF_LETTERS: dict[str, str] = {"T": "A", "F": "B"}
"""True-or-false option letters → the letters we write (decision 4)."""

ORDERING_KINDS: dict[str, str] = {
    "order": "ordering",
    "letter": "ordering_letter",
    "tf": "ordering_true_or_false",
}
"""``ordering`` questions by gold answer: an ordering (dropped), one letter, or T / F."""

DROP_REASONS: dict[str, str] = {
    "answer_not_single_letter": "the gold answer is an ordering such as C,A,B,D",
    "duplicate_copy": "same prompt and gold answer as an earlier row (the first row is kept)",
    "duplicate_conflicting_answers": "same prompt as another row, different gold answers",
    "identical_options": "two or more options have the same text",
    "too_long": "prompt longer than max_model_len minus the answer room",
    "shares_series_with_pool": "shares an input series with a few-shot pool question",
    "too_long_fewshot": "few-shot prompt longer than max_model_len minus the answer room",
}

_SERIES = re.compile(r"\[[^\[\]]*\]")
_NUMBER_LIST = re.compile(r"\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)*\s*\]")
_CHOICE_LINE = re.compile(r"([A-Z]):\s+(\S.*)")
"""One choice. ``\\s+`` also takes an invisible control character before the text (1 row)."""


# ---------------------------------------------------------------- one row → text


@dataclass(frozen=True)
class Rendered:
    """One TSAQA row as TimeOmni text, before it becomes a :class:`Question`."""

    index: int  # row number in test.parquet
    category: str
    problem: str
    answer: str
    domain: str
    n_series: int  # series outside the options: the input series + a candidate in the question
    option_series: int  # options that are a series
    series_keys: frozenset[str]  # the input series (pool and sample never share one)
    instruction_removed: bool

    @property
    def question_id(self) -> str:
        return f"tsaqa_test_{self.index:06d}"


def category(row: Row) -> str:
    """``task/question_type``, our ``source_category`` and sampling stratum."""
    qtype = row.question_type
    if qtype == "ordering":
        qtype = ORDERING_KINDS[row.kind]
    return f"{row.task}/{qtype}"


def _json_list(value: str) -> list[str]:
    """A JSON list of strings → its items; anything else → ``[value]``."""
    if value.startswith("["):
        try:
            items = json.loads(value)
        except json.JSONDecodeError:
            return [value]
        if isinstance(items, list) and items and all(isinstance(x, str) for x in items):
            return [str(x) for x in items]
    return [value]


def domain(row: Row) -> str:
    """The row's domain if it names exactly one, else ``mixed``."""
    distinct = set(_json_list(row.domain))
    return distinct.pop() if len(distinct) == 1 else "mixed"


def _choices(text: str, where: str) -> list[tuple[str, str]]:
    """``A: text`` lines under ``Choices:`` → (letter, text); any other layout is an error."""
    lines = [line.strip() for line in text.strip().splitlines()]
    matches = [_CHOICE_LINE.fullmatch(line) for line in lines]
    if not lines or not all(matches):
        raise ValueError(f"{where}: a choice is not written as 'X: text'")
    return [(m.group(1), m.group(2).strip()) for m in matches if m]


def render(row: Row) -> Rendered:
    """Write one TSAQA row as a TimeOmni ``problem`` (no system prompt)."""
    where = f"row {row.index}"
    text, removed = strip_instruction(row.question)
    head, header, tail = text.rpartition(CHOICES_HEADER)
    if not header:
        raise ValueError(f"{where}: no '{CHOICES_HEADER}' line")
    choices = _choices(tail, where)
    answer = row.answer.strip()
    if [k for k, _ in choices] == list(TF_LETTERS):
        choices = [(TF_LETTERS[k], v) for k, v in choices]
        answer = TF_LETTERS.get(answer, answer)
    series = _SERIES.findall(row.input_ts)
    contexts = _json_list(row.meta_info)
    if len(series) == 1:
        lines = [f"Time series: {series[0]}", f"Context: {contexts[0]}"]
    elif len(series) == len(contexts):
        lines = []
        for i, (values, context) in enumerate(zip(series, contexts, strict=True), 1):
            lines += [f"Time series {i}: {values}", f"Context of time series {i}: {context}"]
    else:
        raise ValueError(f"{where}: {len(series)} series but {len(contexts)} descriptions")
    question = head.strip()
    candidates = sum(1 for line in question.splitlines() if _NUMBER_LIST.fullmatch(line.strip()))
    options = "\n".join(f"{k}. {v}" for k, v in choices)
    return Rendered(
        index=row.index,
        category=category(row),
        problem="\n".join([*lines, question, "Options:", options]),
        answer=answer,
        domain=domain(row),
        n_series=len(series) + candidates,
        option_series=sum(1 for _, v in choices if _NUMBER_LIST.fullmatch(v)),
        series_keys=row.series_keys,
        instruction_removed=removed,
    )


def check_rendered(r: Rendered) -> None:
    """The shared parser must find exactly the rendered series and options, the gold letter
    must be one of them, and remove-the-numbers must accept the question."""
    parsed = parse_text(r.problem, choice=True)
    if len(parsed.series) != r.n_series:
        raise ValueError(
            f"{r.question_id}: parser finds {len(parsed.series)} series, rendered {r.n_series}"
        )
    if r.answer not in parsed.options:
        raise ValueError(f"{r.question_id}: gold {r.answer!r} not in {sorted(parsed.options)}")
    blocking = [i for i in BLOCKING_ISSUES if i in parsed.issues]
    if blocking:
        raise ValueError(f"{r.question_id}: parser issue {blocking[0]}")


def identical_options(r: Rendered) -> list[list[str]]:
    """Groups of option letters with the same text (empty list: all options differ)."""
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


# ---------------------------------------------------------------- few-shot, pool, order


def build_few_shot(
    questions: list[Question], pool: list[Question], *, k: int, with_reasoning: bool, seed: int
) -> list[Question]:
    """Prepend ``k`` solved examples from ``pool`` (same stratum, never the question itself) to
    each ``problem``; ids, gold answers and system prompt stay unchanged. Every question of a
    stratum gets the same examples."""
    if with_reasoning:
        raise ConfigError("TSAQA has no gold reasoning: set few_shot_with_reasoning: false")
    by_stratum: dict[str | None, list[Question]] = defaultdict(list)
    for q in pool:
        by_stratum[q.source_category].append(q)
    examples = {s: pick_examples(items, k=k, seed=seed) for s, items in by_stratum.items()}
    pool_ids = {q.question_id for q in pool}
    out = []
    for q in questions:
        if q.question_id in pool_ids:
            raise ValueError(f"{q.question_id} is both in the pool and evaluated")
        if q.source_category not in examples:
            raise ValueError(f"{q.question_id}: no few-shot pool for {q.source_category}")
        problem = few_shot_problem(q.problem, examples[q.source_category])
        out.append(q.model_copy(update={"problem": problem}))
    return out


def series_groups(rendered: Sequence[Rendered]) -> dict[str, str]:
    """Question id → a key that is equal for questions linked by a shared input series
    (directly, or through other questions)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rendered:
        first, *others = (find(key) for key in sorted(r.series_keys))
        for other in others:
            parent[other] = first
    smallest: dict[str, str] = {}
    for key in sorted(parent):
        smallest.setdefault(find(key), key)
    return {r.question_id: smallest[find(min(r.series_keys))] for r in rendered}


def interleave(questions: Sequence[Question]) -> list[Question]:
    """Cycle through the strata (name order), each in id order: decision 9."""
    by_stratum: dict[str, list[Question]] = defaultdict(list)
    for q in sorted(questions, key=lambda q: q.question_id):
        by_stratum[str(q.source_category)].append(q)
    queues = [by_stratum[s] for s in sorted(by_stratum)]
    out = []
    for i in range(max(map(len, queues), default=0)):
        out += [queue[i] for queue in queues if i < len(queue)]
    return out


# ---------------------------------------------------------------- whole benchmark


@dataclass(frozen=True)
class Conversion:
    """Result of :func:`convert_rows`."""

    sample: list[Question]
    few_shot: list[Question]
    pool: list[Question]
    drops: dict[str, Counter[str]]  # reason → per-stratum counts
    available: Counter[str]  # per stratum: questions left after every drop (before sampling)
    instruction_removed: Counter[str]  # per stratum, over the questions kept after the drops


def usable_rows(rows: Sequence[Row]) -> tuple[list[Row], dict[str, Counter[str]]]:
    """Drop ordering answers, then duplicate prompts: of a group of rows with the same prompt
    the first is kept, unless their gold answers differ (then the whole group goes)."""
    drops: dict[str, Counter[str]] = defaultdict(Counter)
    kept = []
    for r in rows:
        if r.kind == "order":
            drops["answer_not_single_letter"][category(r)] += 1
        else:
            kept.append(r)
    remove: set[int] = set()
    for group in duplicate_groups(kept):
        conflict = len({r.answer for r in group}) > 1
        reason = "duplicate_conflicting_answers" if conflict else "duplicate_copy"
        for r in group if conflict else group[1:]:
            remove.add(r.index)
            drops[reason][category(r)] += 1
    return [r for r in kept if r.index not in remove], drops


def convert_rows(
    rows: Sequence[Row],
    *,
    count: TokenCounter,
    max_model_len: int,
    sample_size: int,
    k: int,
    seed: int,
) -> Conversion:
    """Convert ``rows``, drop, split the pool, sample, build few-shot."""
    limit = max_model_len - ANSWER_ROOM
    usable, drops = usable_rows(rows)
    kept: list[Question] = []
    rendered: list[Rendered] = []
    for row in usable:
        r = render(row)
        check_rendered(r)
        if identical_options(r):
            drops["identical_options"][r.category] += 1
            continue
        q = to_question(r)
        if prompt_tokens(q, count) > limit:
            drops["too_long"][r.category] += 1
            continue
        kept.append(q)
        rendered.append(r)
    keys = series_groups(rendered)
    pool, rest = split_pool(kept, keys, per_task=POOL_PER_STRATUM, seed=seed)
    pool_keys = {keys[q.question_id] for q in pool}
    apart: list[Question] = []
    for q in rest:  # a pool question of another stratum has the same series
        if keys[q.question_id] in pool_keys:
            drops["shares_series_with_pool"][str(q.source_category)] += 1
        else:
            apart.append(q)
    fits: dict[str, Question] = {}
    for fs in build_few_shot(apart, pool, k=k, with_reasoning=False, seed=seed):
        if prompt_tokens(fs, count) > limit:
            drops["too_long_fewshot"][str(fs.source_category)] += 1
        else:
            fits[fs.question_id] = fs
    candidates = [q for q in apart if q.question_id in fits]
    sample = interleave(stratified_sample(candidates, size=sample_size, seed=seed))
    final = {q.question_id for q in pool} | {q.question_id for q in candidates}
    result = Conversion(
        sample=sample,
        few_shot=[fits[q.question_id] for q in sample],
        pool=pool,
        drops=dict(drops),
        available=Counter(str(q.source_category) for q in candidates),
        instruction_removed=Counter(
            r.category for r in rendered if r.instruction_removed and r.question_id in final
        ),
    )
    accounted = sum(sum(c.values()) for c in drops.values()) + len(pool) + len(candidates)
    if accounted != len(rows):  # every row is dropped with a reason, in the pool or available
        raise ValueError(f"{accounted} rows accounted for, {len(rows)} read")
    return result


_DOWNLOAD_HINT = "bash data/download_tsaqa.sh"


def check_file(path: Path) -> None:
    """Refuse a missing file or one whose SHA-256 is not the pinned one."""
    if not path.is_file():
        raise ConfigError(f"{path} not found; download {DATASET} ({_DOWNLOAD_HINT})")
    found = file_sha256(path)
    if found != PARQUET_SHA256:
        raise ConfigError(
            f"{path}: SHA-256 {found[:12]}…, expected {PARQUET_SHA256[:12]}… (revision "
            f"{REVISION[:7]}); download again ({_DOWNLOAD_HINT})"
        )


def convert(cfg: ExperimentConfig) -> list[Path]:
    """Convert, sample and write the question files; return the written paths."""
    parquet = Path(cfg.data.raw_dir) / PARQUET_NAME
    count = load_token_counter(DEFAULT_TOKENIZER_DIR)
    if count is None:
        raise ConfigError(f"{DEFAULT_TOKENIZER_DIR}/tokenizer.json not found (needs tokenizers)")
    check_file(parquet)
    rows = load_rows(parquet)
    result = convert_rows(
        rows,
        count=count,
        max_model_len=cfg.inference.max_model_len,
        sample_size=cfg.data.benchmark_sample_size,
        k=cfg.condition.few_shot_k,
        seed=cfg.experiment.seed,
    )
    log.info("read %d rows", len(rows))
    for reason, per_stratum in sorted(result.drops.items()):
        log.info(
            "dropped %s: %d %s",
            reason,
            sum(per_stratum.values()),
            dict(sorted(per_stratum.items())),
        )
    log.info("few-shot pool: %d", len(result.pool))
    log.info("available after drops: %s", dict(sorted(result.available.items())))
    log.info(
        "answer instruction removed from %d of %d pool and available questions",
        sum(result.instruction_removed.values()),
        len(result.pool) + sum(result.available.values()),
    )
    log.info(
        "sample per stratum: %s",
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
