"""Extension B: ChatTime TSQA → TimeOmni questions (P3-06, owner: Erfaneh).

Source: ChatTime TSQA (AAAI 2025, arXiv 2412.11376), Hugging Face ``ChengsenWang/TSQA``
(Apache-2.0) at revision :data:`REVISION`, downloaded to ``data/raw/chattime_tsqa/``
(gitignored). Decisions and counts: ``notes/erfaneh/p3-06-chattime-tsqa-counts.md``.

Run: ``t3-convert --config configs/e7_chattime_tsqa.yaml`` (needs ``tokenizers`` and
``.hf/tokenizers/qwen2.5-7b-instruct/tokenizer.json``).
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import itertools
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
from timeomni_t3.parsa.tsrbench import (
    ANSWER_ROOM,
    SYSTEM_PROMPT,
    few_shot_problem,
    format_series,
)
from timeomni_t3.shared.problem_parser import ParsedProblem, parse_text
from timeomni_t3.shared.remove_numbers import BLOCKING_ISSUES

log = logging.getLogger(__name__)

DATASET = "ChengsenWang/TSQA"
REVISION = "5f9565d441f7e5fa6c3635f0686386065c662f6d"
CSV_FILE = "TSQA.csv"
FILE_SHA256: dict[str, str] = {
    CSV_FILE: "49759d7713a3a98478ff4e30f71324c449b9b88255578c1facd651fe97a7fdce",
}

TASK_TYPE = "scenario_understanding"
DOMAIN = "chattime_tsqa"
EXCLUDED_LENGTHS: frozenset[int] = frozenset({512})
POOL_PER_STRATUM = 2
SERIES_DECIMALS = 2  # all eligible ChatTime TSQA series are z-scored (sd = 1.0)

TASK_CATEGORIES: dict[str, str] = {
    "Trend": "trend",
    "Volatility": "volatility",
    "Seasonality": "seasonality",
    "Outliers": "outliers",
}

DROP_REASONS: dict[str, str] = {
    "malformed_row": "missing fields, unparseable series/options, or non-finite values",
    "sequence_length_512_excluded": "512-point series excluded under E7 context budget protocol",
    "identical_options": "two or more options have the same text after formatting",
    "too_long": "prompt longer than max_model_len minus the answer room",
    "too_long_fewshot": "few-shot prompt longer than max_model_len minus the answer room",
}

_RAW_OPTION = re.compile(r"^\(([a-z])\)\s+(.+)$")
_RAW_ANSWER = re.compile(r"^\(([a-z])\)$")
_CONFLICTING_INSTRUCTION = re.compile(r"^Only answer \(a\), \(b\), or \(c\)\.?$", re.IGNORECASE)
_NEG_ZERO = re.compile(r"(?<=[\[ ])-0(\.0+)?(?=[,\]])")
_DOWNLOAD_HINT = "see data/README.md for the pinned hf download command"

TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class Rendered:
    """One converted ChatTime TSQA item before sampling."""

    row_index: int
    category: str
    label: str
    length: int
    problem: str
    answer: str
    raw_series_key: str
    formatted_series_key: str
    stripped_instruction: bool

    @property
    def question_id(self) -> str:
        return f"chattime_tsqa_{self.category}_{self.row_index:05d}"

    @property
    def stratum(self) -> tuple[str, str, int]:
        return (self.category, self.label, self.length)


@dataclass(frozen=True)
class Conversion:
    """Result of :func:`convert_rows`."""

    sample: list[Question]
    few_shot: list[Question]
    pool: list[Question]
    drops: dict[str, Counter[str]]
    available: Counter[str]
    stripped_instructions: int


# ---------------------------------------------------------------- formatting & parsing


def format_plain_series(values: Sequence[float]) -> str:
    """Plain fixed-decimal list via :func:`format_series`, normalizing ``-0.00`` to ``0.00``.

    Uses fixed :data:`SERIES_DECIMALS` (2) because all eligible series are z-scored (``sd = 1.0``),
    avoiding Python 3.10 vs. 3.12 ``sum()`` drift at the ``ceil(-log10(sd / 100)) = 2.0`` boundary.
    """
    return _NEG_ZERO.sub(r"0\1", format_series(values, decimals=SERIES_DECIMALS))


def _series_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _parse_series(raw: str) -> list[float]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("series must be a non-empty JSON list")
    out: list[float] = []
    for x in parsed:
        if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
            raise ValueError(f"non-finite or non-numeric series value: {x!r}")
        out.append(float(x))
    return out


def _parse_raw_question(text: str) -> tuple[str, list[tuple[str, str]], bool]:
    stem_lines: list[str] = []
    options: list[tuple[str, str]] = []
    stripped = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _CONFLICTING_INSTRUCTION.fullmatch(line):
            stripped = True
            continue
        m = _RAW_OPTION.fullmatch(line)
        if m:
            options.append((m.group(1), m.group(2).strip()))
        else:
            stem_lines.append(line)
    if not stem_lines or len(options) < 2:
        raise ValueError("could not extract question stem and options")
    return "\n".join(stem_lines), options, stripped


def shuffle_options(
    option_texts: Sequence[str], gold_index: int, *, seed: int, row_index: int
) -> tuple[list[tuple[str, str]], str]:
    """Deterministically shuffle options by ``(seed, row_index)`` and remap the gold letter."""
    order = list(range(len(option_texts)))
    random.Random(seed * 1_000_003 + row_index).shuffle(order)
    shuffled = [(chr(ord("A") + pos), option_texts[idx]) for pos, idx in enumerate(order)]
    new_gold_pos = order.index(gold_index)
    new_letter = shuffled[new_gold_pos][0]
    if shuffled[new_gold_pos][1] != option_texts[gold_index]:  # pragma: no cover
        raise AssertionError("gold option text mismatch after shuffling")
    return shuffled, new_letter


def render_row(row_index: int, row: dict[str, Any], *, seed: int) -> Rendered:
    """Convert one raw CSV row into a :class:`Rendered` item with shuffled A/B/C options."""
    task_raw = str(row.get("Task") or "").strip()
    if task_raw not in TASK_CATEGORIES:
        raise ValueError(f"unknown Task {task_raw!r}")
    category = TASK_CATEGORIES[task_raw]
    label = str(row.get("Label") or "").strip()
    if not label:
        raise ValueError("blank Label")

    values = _parse_series(str(row.get("Series") or ""))
    size_str = str(row.get("Size") or "").strip()
    if size_str and int(size_str) != len(values):
        raise ValueError(f"Size {size_str} != len(Series) {len(values)}")

    stem, raw_options, stripped = _parse_raw_question(str(row.get("Question") or ""))
    ans_match = _RAW_ANSWER.fullmatch(str(row.get("Answer") or "").strip())
    if not ans_match:
        raise ValueError(f"unexpected Answer {row.get('Answer')!r}")
    raw_letters = [letter for letter, _ in raw_options]
    if ans_match.group(1) not in raw_letters:
        raise ValueError(f"Answer {ans_match.group(1)!r} not in options {raw_letters}")
    gold_index = raw_letters.index(ans_match.group(1))

    option_texts = [text for _, text in raw_options]
    shuffled, new_letter = shuffle_options(option_texts, gold_index, seed=seed, row_index=row_index)
    formatted_series = format_plain_series(values)
    options_block = "Options:\n" + "\n".join(f"{k}. {v}" for k, v in shuffled)
    problem = f"{stem}\nHere is the time series:\n{formatted_series}\n{options_block}"

    return Rendered(
        row_index=row_index,
        category=category,
        label=label,
        length=len(values),
        problem=problem,
        answer=new_letter,
        raw_series_key=_series_hash(json.dumps(values)),
        formatted_series_key=_series_hash(formatted_series),
        stripped_instruction=stripped,
    )


def has_identical_options(problem_or_parsed: str | ParsedProblem) -> bool:
    """True if two or more formatted options have the same text."""
    parsed = (
        parse_text(problem_or_parsed, choice=True)
        if isinstance(problem_or_parsed, str)
        else problem_or_parsed
    )
    opts = [v.strip() for v in parsed.options.values()]
    return len(set(opts)) != len(opts)


def check_rendered(r: Rendered) -> ParsedProblem:
    """Ensure the shared parser finds exactly 1 plain-decimal series and clean A/B/C options."""
    parsed = parse_text(r.problem, choice=True)
    blocking = [issue for issue in BLOCKING_ISSUES if issue in parsed.issues]
    if blocking:
        raise ValueError(f"{r.question_id}: blocking parser issues {blocking}")
    if len(parsed.series) != 1:
        raise ValueError(f"{r.question_id}: parser finds {len(parsed.series)} series, expected 1")
    if r.answer not in parsed.options:
        raise ValueError(f"{r.question_id}: gold {r.answer!r} not in {sorted(parsed.options)}")
    return parsed


def to_question(r: Rendered) -> Question:
    return Question(
        question_id=r.question_id,
        problem=r.problem,
        response=r.answer,
        task_type=TASK_TYPE,
        domain=DOMAIN,
        system=SYSTEM_PROMPT,
        source_category=r.category,
    )


def _prompt_text(q: Question) -> str:
    return CHAT_TEMPLATE.format(system=q.system, user=q.problem)


def prompt_tokens(q: Question, count: TokenCounter) -> int:
    return count(_prompt_text(q))


def _load_batch_counter(tokenizer_dir: str | Path) -> Callable[[Sequence[str]], list[int]] | None:
    path = Path(tokenizer_dir) / "tokenizer.json"
    if not path.is_file():
        return None
    tokenizers = importlib.import_module("tokenizers")
    tok = tokenizers.Tokenizer.from_file(str(path))

    def count_batch(texts: Sequence[str]) -> list[int]:
        out: list[int] = []
        chunk = 512
        for i in range(0, len(texts), chunk):
            encs = tok.encode_batch(list(texts[i : i + chunk]), add_special_tokens=False)
            out.extend(len(e.ids) for e in encs)
        return out

    return count_batch


# ---------------------------------------------------------------- series-disjoint pool & few-shot


def _series_clusters(items: Sequence[Rendered]) -> list[list[Rendered]]:
    """Group items sharing either raw or formatted series so no series crosses pool/eval."""
    parent = list(range(len(items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_raw: dict[str, int] = {}
    seen_fmt: dict[str, int] = {}
    for i, item in enumerate(items):
        if item.raw_series_key in seen_raw:
            union(i, seen_raw[item.raw_series_key])
        else:
            seen_raw[item.raw_series_key] = i
        if item.formatted_series_key in seen_fmt:
            union(i, seen_fmt[item.formatted_series_key])
        else:
            seen_fmt[item.formatted_series_key] = i

    grouped: dict[int, list[Rendered]] = defaultdict(list)
    for i, item in enumerate(items):
        grouped[find(i)].append(item)
    return [sorted(c, key=lambda x: x.question_id) for c in grouped.values()]


def split_pool(
    items: Sequence[Rendered], *, per_stratum: int, seed: int
) -> tuple[list[Rendered], list[Rendered]]:
    """Reserve ``per_stratum`` items per ``(category, label, length)`` in a globally
    series-disjoint few-shot pool. Returns ``(pool, rest)``."""
    rng = random.Random(seed)
    clusters = sorted(_series_clusters(items), key=lambda c: c[0].question_id)
    by_stratum: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for cid, cluster in enumerate(clusters):
        for s in sorted({x.stratum for x in cluster}):
            by_stratum[s].append(cid)

    pool_cids: set[int] = set()
    stratum_taken: Counter[tuple[str, str, int]] = Counter()
    for stratum in sorted(by_stratum):
        cids = [cid for cid in by_stratum[stratum] if cid not in pool_cids]
        rng.shuffle(cids)
        for cid in cids:
            if stratum_taken[stratum] >= per_stratum:
                break
            pool_cids.add(cid)
            for item in clusters[cid]:
                stratum_taken[item.stratum] += 1

    pool = sorted(
        (x for cid in pool_cids for x in clusters[cid]),
        key=lambda x: x.question_id,
    )
    rest = sorted(
        (x for cid, cluster in enumerate(clusters) if cid not in pool_cids for x in cluster),
        key=lambda x: x.question_id,
    )
    _assert_disjoint(pool, rest)
    return pool, rest


def _assert_disjoint(pool: Sequence[Rendered], other: Sequence[Rendered]) -> None:
    if {x.question_id for x in pool} & {x.question_id for x in other}:
        raise ValueError("question_id overlap between few-shot pool and evaluation set")
    if {x.raw_series_key for x in pool} & {x.raw_series_key for x in other}:
        raise ValueError("raw series overlap between few-shot pool and evaluation set")
    if {x.formatted_series_key for x in pool} & {x.formatted_series_key for x in other}:
        raise ValueError("formatted series overlap between few-shot pool and evaluation set")


def _problem_series_key(q: Question) -> tuple[tuple[str, ...], ...]:
    return tuple(s.items for s in parse_text(q.problem, choice=True).series)


def pick_examples(
    pool: Sequence[Question],
    *,
    k: int,
    seed: int,
    meta: dict[str, Rendered] | None = None,
) -> list[Question]:
    """Select ``k`` deterministic demonstrations maximizing label, letter, and length diversity.

    For pools of size <= 24 (18 per category here), exhaustive search with lexicographic
    ``question_id`` tie-breaking is seed-independent; ``seed`` is used only for the greedy
    fallback when ``len(pool) > 24``.
    """
    if len(pool) < k:
        raise ValueError(f"few-shot pool has {len(pool)} questions, need {k}")
    candidates = sorted(pool, key=lambda q: q.question_id)

    if len(candidates) <= 24:
        best = max(
            itertools.combinations(candidates, k),
            key=lambda combo: (
                len({meta[q.question_id].label for q in combo}) if meta else 0,
                len({q.response for q in combo}),
                len({meta[q.question_id].length for q in combo}) if meta else 0,
                -sum(len(q.problem) for q in combo),
                tuple(q.question_id for q in sorted(combo, key=lambda x: x.question_id)),
            ),
        )
        return sorted(best, key=lambda q: q.question_id)

    random.Random(seed).shuffle(candidates)

    chosen: list[Question] = []
    for q in candidates:
        if len(chosen) < k and q.response not in {c.response for c in chosen}:
            chosen.append(q)
    for q in candidates:
        if len(chosen) < k and q not in chosen:
            chosen.append(q)
    return sorted(chosen, key=lambda q: q.question_id)


def build_few_shot(
    questions: list[Question],
    pool: list[Question],
    *,
    k: int,
    with_reasoning: bool,
    seed: int,
    meta: dict[str, Rendered] | None = None,
) -> list[Question]:
    """Prepend ``k`` solved examples from ``pool`` (same ``source_category``) inside ``problem``;
    ``system``, ids, and gold answers stay unchanged."""
    if with_reasoning:
        raise ConfigError(
            "ChatTime TSQA has no reasoning traces: set few_shot_with_reasoning: false"
        )
    pool_ids = {q.question_id for q in pool}
    if meta is not None:
        pool_fmt = {meta[q.question_id].formatted_series_key for q in pool}
        pool_raw = {meta[q.question_id].raw_series_key for q in pool}
    else:
        pool_series = {_problem_series_key(q) for q in pool}
    by_cat: dict[str | None, list[Question]] = defaultdict(list)
    for q in pool:
        by_cat[q.source_category].append(q)
    examples = {
        cat: pick_examples(items, k=k, seed=seed, meta=meta) for cat, items in by_cat.items()
    }
    out: list[Question] = []
    for q in questions:
        if q.question_id in pool_ids:
            raise ValueError(f"{q.question_id} is both in the pool and evaluated")
        if meta is not None:
            r = meta[q.question_id]
            if r.formatted_series_key in pool_fmt or r.raw_series_key in pool_raw:
                raise ValueError(f"{q.question_id} shares a series with the few-shot pool")
        elif _problem_series_key(q) in pool_series:
            raise ValueError(f"{q.question_id} shares a series with the few-shot pool")
        if q.source_category not in examples:
            raise ValueError(f"no few-shot pool for category {q.source_category!r}")
        problem = few_shot_problem(q.problem, examples[q.source_category])
        out.append(q.model_copy(update={"problem": problem}))
    return out


# ---------------------------------------------------------------- stratified sampling


def stratified_sample(items: Sequence[Rendered], *, size: int, seed: int) -> list[Rendered]:
    """Balanced draw across ``(category, label, length)`` strata (36 strata × 10 = 360)."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str, int], list[Rendered]] = defaultdict(list)
    for item in items:
        by_stratum[item.stratum].append(item)
    strata = sorted(by_stratum)
    quota = dict.fromkeys(strata, 0)
    left = min(size, len(items))
    while left:
        open_strata = [s for s in strata if quota[s] < len(by_stratum[s])]
        for s in open_strata[:left]:
            quota[s] += 1
        left -= min(left, len(open_strata))
    chosen: list[Rendered] = []
    for s in strata:
        group = sorted(by_stratum[s], key=lambda x: x.question_id)
        chosen.extend(rng.sample(group, quota[s]))
    return sorted(chosen, key=lambda x: x.question_id)


# ---------------------------------------------------------------- end-to-end conversion


def convert_rows(
    rows: Sequence[dict[str, Any]],
    *,
    count: TokenCounter,
    max_model_len: int,
    sample_size: int,
    k: int,
    seed: int,
    pool_per_stratum: int = POOL_PER_STRATUM,
    batch_count: Callable[[Sequence[str]], list[int]] | None = None,
) -> Conversion:
    """Convert raw CSV rows, filter, split a series-disjoint pool, sample, and build few-shot."""
    limit = max_model_len - ANSWER_ROOM
    drops: dict[str, Counter[str]] = defaultdict(Counter)
    rendered_ok: list[Rendered] = []
    stripped_count = 0

    for idx, row in enumerate(rows):
        cat_hint = TASK_CATEGORIES.get(str(row.get("Task") or "").strip(), "unknown")
        try:
            r = render_row(idx, row, seed=seed)
        except (ValueError, json.JSONDecodeError):
            drops["malformed_row"][cat_hint] += 1
            continue
        if r.stripped_instruction:
            stripped_count += 1
        if r.length in EXCLUDED_LENGTHS:
            drops["sequence_length_512_excluded"][r.category] += 1
            continue
        try:
            parsed = check_rendered(r)
        except ValueError:
            drops["malformed_row"][r.category] += 1
            continue
        if has_identical_options(parsed):
            drops["identical_options"][r.category] += 1
            continue
        rendered_ok.append(r)

    zs_qs = [to_question(r) for r in rendered_ok]
    zs_texts = [_prompt_text(q) for q in zs_qs]
    zs_lengths = batch_count(zs_texts) if batch_count is not None else [count(t) for t in zs_texts]
    kept: list[Rendered] = []
    for r, n_tok in zip(rendered_ok, zs_lengths, strict=True):
        if n_tok > limit:
            drops["too_long"][r.category] += 1
        else:
            kept.append(r)

    pool_rendered, rest_rendered = split_pool(kept, per_stratum=pool_per_stratum, seed=seed)
    meta = {r.question_id: r for r in (*pool_rendered, *rest_rendered)}
    pool_qs = [to_question(r) for r in pool_rendered]
    rest_qs = [to_question(r) for r in rest_rendered]
    fs_all = build_few_shot(rest_qs, pool_qs, k=k, with_reasoning=False, seed=seed, meta=meta)

    fs_texts = [_prompt_text(q) for q in fs_all]
    fs_lengths = batch_count(fs_texts) if batch_count is not None else [count(t) for t in fs_texts]
    fits_fs: dict[str, Question] = {}
    for fs, n_tok in zip(fs_all, fs_lengths, strict=True):
        if n_tok > limit:
            drops["too_long_fewshot"][str(fs.source_category)] += 1
        else:
            fits_fs[fs.question_id] = fs

    candidates = [r for r in rest_rendered if r.question_id in fits_fs]
    sample_rendered = stratified_sample(candidates, size=sample_size, seed=seed)
    _assert_disjoint(pool_rendered, sample_rendered)

    sample = [to_question(r) for r in sample_rendered]
    few_shot = [fits_fs[r.question_id] for r in sample_rendered]
    available = Counter(r.category for r in candidates)
    return Conversion(sample, few_shot, pool_qs, dict(drops), available, stripped_count)


def check_files(raw_dir: Path) -> Path:
    """Refuse a missing CSV or one whose SHA-256 differs from :data:`FILE_SHA256`."""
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
    return raw_dir / CSV_FILE


def load_raw(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def convert(cfg: ExperimentConfig) -> list[Path]:
    """Convert, sample, and write the ChatTime TSQA question files and committed id list."""
    if cfg.condition.few_shot_with_reasoning:
        raise ConfigError(
            "ChatTime TSQA has no reasoning traces: set few_shot_with_reasoning: false"
        )
    count = load_token_counter(DEFAULT_TOKENIZER_DIR)
    if count is None:
        raise ConfigError(f"{DEFAULT_TOKENIZER_DIR}/tokenizer.json not found (needs tokenizers)")
    batch_count = (
        _load_batch_counter(DEFAULT_TOKENIZER_DIR)
        if getattr(count, "__module__", "") == load_token_counter.__module__
        else None
    )
    csv_path = check_files(Path(cfg.data.raw_dir) / "chattime_tsqa")
    rows = load_raw(csv_path)
    result = convert_rows(
        rows,
        count=count,
        max_model_len=cfg.inference.max_model_len,
        sample_size=cfg.data.benchmark_sample_size,
        k=cfg.condition.few_shot_k,
        seed=cfg.experiment.seed,
        batch_count=batch_count,
    )
    for reason, per_cat in sorted(result.drops.items()):
        log.info("dropped %s: %d %s", reason, sum(per_cat.values()), dict(sorted(per_cat.items())))
    log.info("stripped conflicting instruction on %d row(s)", result.stripped_instructions)
    log.info(
        "few-shot pool: %d, available after drops: %s", len(result.pool), dict(result.available)
    )
    log.info(
        "sample per category: %s",
        dict(sorted(Counter(str(q.source_category) for q in result.sample).items())),
    )

    split = cfg.data.splits[0]
    ids_path = sample_ids_path(cfg)
    ids = [q.question_id for q in result.sample]
    if ids_path.is_file():
        if read_ids(ids_path) != ids:
            raise ConfigError(
                f"{ids_path} already exists with different sample ids; refusing to overwrite a "
                "committed id list (delete it first to change the sample on purpose)"
            )
    else:
        write_ids(ids_path, ids)
    src = source_question_path(cfg, split)
    write_questions(src, result.sample)
    fs = few_shot_question_path(cfg, split)
    write_questions(fs, result.few_shot)
    return [ids_path, src, fs]
