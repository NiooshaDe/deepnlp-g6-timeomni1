"""TSAQA feasibility numbers (P1-06).  **Owner: Nioosha.**

Prints, as Markdown, every count used in ``notes/nioosha/tsaqa-feasibility.md``. It reads
TSAQA's ``test.parquet`` (pinned revision, see :data:`DATASET_REVISION`) and, for the token
section, the official TimeOmni-1 test set and the Qwen2.5 tokenizer. Nothing is written to
disk, and no question text is printed: only counts, names and lengths.

This is the feasibility check, not the conversion (P1-07). The prompt built here
(:func:`user_message`) is the *planned* conversion: series + context + question, with the
benchmark's own "Respond ONLY with the letter …" sentence removed, under TimeOmni's exact
multiple-choice system prompt. Its exact wording is decided in P1-07; it changes the counts
by a few tokens.

Run (CPU only; ``pyarrow`` comes with the ``bench`` extra, the tokenizer files are not
model weights)::

    bash data/download_tsaqa.sh && bash data/download_timeomni.sh
    hf download Qwen/Qwen2.5-7B-Instruct tokenizer.json tokenizer_config.json \\
        --revision a09a35458c702b33eeacc393d103063234e8bc28 \\
        --local-dir .hf/tokenizers/qwen2.5-7b-instruct
    hf download anton-hugging/TimeOmni-1-7B tokenizer.json tokenizer_config.json \\
        --revision 22ae9bf80572bd309d5926b66d608754c53172a0 \\
        --local-dir .hf/tokenizers/timeomni-1-7b
    uv pip install -e ".[bench]" tokenizers jinja2
    python -m timeomni_t3.nioosha.tsaqa_check

Upstream generation limit (``third_party/TimeOmni-1/eval/inference.py``): ``max_model_len``
(default 4,096) is passed to vLLM and is also ``max_tokens``. vLLM's ``max_model_len`` covers
prompt + output, so the room left for reasoning and answer is ``max_model_len - prompt``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATASET_REPO = "TSAQA/TSAQA-Benchmark"
DATASET_REVISION = "883dcb0f96e0d1c8fd3806f35548ff1f2058a9cd"
PARQUET_SHA256 = "08946f6c3e5ee636eda60f5bc920fbda45c7d50ac083286431aba896f4531594"

DEFAULT_PARQUET = "data/raw/tsaqa/test.parquet"
DEFAULT_OFFICIAL_DIR = "data/raw/timeomni"
DEFAULT_TOKENIZER_DIR = ".hf/tokenizers/qwen2.5-7b-instruct"
DEFAULT_CHECK_TOKENIZER_DIR = ".hf/tokenizers/timeomni-1-7b"

COLUMNS = ("task", "question_type", "input_ts", "meta_info", "question", "answer", "domain",
           "dataset")  # fmt: skip
"""Columns read from the parquet file (``raw_ts``, the full-precision copy, is not used)."""

CHOICE_TASKS = ("scenario_understanding", "causality_discovery", "decision_making")
OFFICIAL_SPLITS = ("id", "ood")
OFFICIAL_TASKS = ("scenario_understanding", "causality_discovery", "event_aware_forecasting",
                  "decision_making")  # fmt: skip

MAX_MODEL_LEN = 4096
"""Upstream default ``MAX_MODEL_LEN`` (prompt + output)."""
FEW_SHOT_LEN = 16384
"""``inference.max_model_len`` planned for few-shot runs (``configs/e5_tsaqa.yaml``)."""
ROOMS = (512, 1024, 2048)
"""Output-room thresholds; 2,048 is the response cap used in TimeOmni-1's RL training."""
K_SHOT = 3
SEED = 42

INSTRUCTION = re.compile(r"Respond ONLY with the letter of the correct choice \([^)\n]*\)\.?")
"""The benchmark's answer instruction, which contradicts TimeOmni's system prompt."""
OPTION_LINE = re.compile(r"(?m)^([A-Z]): ")
CHOICES_HEADER = "Choices:"
OPTION_SERIES = re.compile(r"(?m)^([A-Z]): (\[[^\n]*\])[ \t]*$")
"""A choice whose text is a series (``A: [v1, v2, …]``)."""

SAME, SIMILAR, UNRELATED = "same", "similar", "unrelated"
SOURCE_OVERLAP: dict[str, tuple[str, str]] = {
    "saugeenday": (SIMILAR, "river discharge (Saugeen River, Canada) vs CausalRivers"),
    "uber_tlc_hourly": (SIMILAR, "NYC ride-hail pickups per TLC zone vs NYC taxi drop-offs"),
    "bdg-2_rat": (SIMILAR, "building electricity use vs CityLearn building load"),
    "gfc12_load": (SIMILAR, "zone electricity load vs CityLearn building load"),
    "australian_electricity_demand": (SIMILAR, "state electricity demand vs CityLearn load"),
    "UCR_Classification_ItalyPowerDemand": (SIMILAR, "electricity demand vs CityLearn load"),
    "UCR_Classification_PowerCons": (SIMILAR, "household power use vs CityLearn load"),
}
"""TSAQA sources that resemble a TimeOmni-1 *training* source (Merrill et al. 2024,
CausalRivers, NYC taxi near the Barclays Center, CityLearn). Every other source is unrelated;
none is the same dataset."""

Renderer = Callable[[str, str], str]
"""(system, user) → the prompt text the model sees (chat template + generation prompt)."""
BatchCounter = Callable[[Sequence[str]], list[int]]
"""Token counts for a batch of already-rendered prompts (no extra special tokens)."""


@dataclass(frozen=True)
class Row:
    """One TSAQA question; ``index`` is its row number in ``test.parquet`` (the future id)."""

    index: int
    task: str
    question_type: str
    input_ts: str
    meta_info: str
    question: str
    answer: str
    domain: str
    dataset: str

    @property
    def kind(self) -> str:
        """``order`` (e.g. ``C,A,B,D``), ``tf`` (``T`` / ``F``) or ``letter`` (``A``–``D``)."""
        if "," in self.answer:
            return "order"
        return "tf" if self.answer in ("T", "F") else "letter"

    @property
    def stratum(self) -> str:
        """``task / question_type``; ``ordering`` rows are split by answer kind."""
        base = f"{self.task} / {self.question_type}"
        if self.question_type == "ordering":
            return base + {"order": " (order)", "tf": " (T/F)", "letter": " (letter)"}[self.kind]
        return base

    @property
    def options(self) -> list[str]:
        return sorted(set(OPTION_LINE.findall(self.question)))

    @property
    def option_series(self) -> dict[str, str]:
        """Letter → series text, for the choices that are series (after ``Choices:``)."""
        _, _, choices = self.question.rpartition(CHOICES_HEADER)
        return dict(OPTION_SERIES.findall(choices))

    @property
    def series_keys(self) -> frozenset[str]:
        """The input series (two for ``comparison``), as canonical JSON."""
        return frozenset(json.dumps(s) for s in input_series(self.input_ts))

    @property
    def prompt_key(self) -> tuple[str, ...]:
        """Everything the model sees: equal keys are duplicate questions."""
        return (self.task, self.question_type, self.input_ts, self.meta_info, self.question)


# ---------------------------------------------------------------- pure helpers


def atoms(value: str) -> list[str]:
    """``'["a", "b", "a"]'`` → ``["a", "b"]``; a plain string → ``[value]``."""
    items = json.loads(value) if value.startswith("[") else [value]
    return list(dict.fromkeys(str(x) for x in items))


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def input_series(value: str) -> list[list[float]]:
    """``input_ts`` as a list of series: ``[1, 2]`` → one series, ``[[1], [2]]`` → two."""
    data = json.loads(value)
    if data and isinstance(data[0], list):
        return [[float(x) for x in s] for s in data]
    return [[float(x) for x in data]]


def max_decimals(text: str) -> int:
    """Most decimals of any number in ``text`` (0 if none has decimals)."""
    return max((len(v.split(".")[1]) if "." in v else 0 for v in _NUMBER.findall(text)),
               default=0)  # fmt: skip


def format_rule_accuracy(row: Row) -> float:
    """Expected accuracy of a no-model rule that only looks at the number format: guess at
    random among the choices written with the same most decimals as the input series (all
    choices if none is). For questions whose choices are series."""
    options = row.option_series
    target = max_decimals(row.input_ts)
    same = [k for k, v in options.items() if max_decimals(v) == target] or list(options)
    return 1 / len(same) if row.answer in same else 0.0


def shared_series(rows: Iterable[Row]) -> dict[str, list[int]]:
    """Series (canonical JSON) that appear in two or more rows → those rows' indices."""
    seen: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        for key in r.series_keys:
            seen[key].append(r.index)
    return {k: v for k, v in seen.items() if len(v) > 1}


def strip_instruction(question: str) -> tuple[str, bool]:
    """Remove the benchmark's answer instruction (and its line); report whether it was there."""
    text, n = INSTRUCTION.subn("", question)
    text = re.sub(r"\n[ \t]*\n[ \t]*\n", "\n\n", text)
    return text.strip(), n > 0


def user_message(row: Row) -> str:
    """Planned user message: series + context + question (answer instruction removed)."""
    question, _ = strip_instruction(row.question)
    return f"Time series: {row.input_ts}\nContext: {row.meta_info}\n{question}"


def nearest_rank(values: Sequence[float], q: float) -> float:
    """Nearest-rank quantile (``q`` in 0–1) of a non-empty sequence."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def chance(rows: Sequence[Row]) -> float:
    """Expected accuracy of a uniform random guess among each question's own options."""
    return sum(1 / len(r.options) for r in rows) / len(rows)


def most_common_share(rows: Sequence[Row]) -> tuple[str, float]:
    """Most common gold answer and its share (the "always this letter" baseline)."""
    answer, n = Counter(r.answer for r in rows).most_common(1)[0]
    return answer, n / len(rows)


def by(rows: Iterable[Row], key: Callable[[Row], str]) -> dict[str, list[Row]]:
    out: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return dict(sorted(out.items()))


def duplicate_groups(rows: Iterable[Row]) -> list[list[Row]]:
    """Groups of two or more rows with the same prompt, in row order."""
    groups = by(rows, lambda r: json.dumps(r.prompt_key))
    return sorted((g for g in groups.values() if len(g) > 1), key=lambda g: g[0].index)


def usable_pool(rows: Sequence[Row]) -> tuple[list[Row], Counter[str]]:
    """Drop ordering answers, then duplicates: a duplicate group whose gold answers disagree is
    dropped whole, otherwise its first row (lowest row number) is kept. Returns the pool and
    the drop counts by named reason."""
    drops: Counter[str] = Counter()
    kept = []
    for r in rows:
        if r.kind == "order":
            drops["answer_not_single_letter"] += 1
        else:
            kept.append(r)
    remove: set[int] = set()
    for group in duplicate_groups(kept):
        if len({r.answer for r in group}) > 1:
            remove |= {r.index for r in group}
            drops["duplicate_conflicting_answers"] += len(group)
        else:
            remove |= {r.index for r in group[1:]}
            drops["duplicate_copy"] += len(group) - 1
    return [r for r in kept if r.index not in remove], drops


def few_shot_totals(
    pool: Sequence[Row], prompt_tokens: dict[int, int], user_tokens: dict[int, int],
    *, k: int, per_example: int, seed: int,
) -> dict[int, int]:  # fmt: skip
    """Estimated few-shot prompt length per question: its own prompt + ``k`` examples drawn
    from the same stratum (never itself), each costing its user-message tokens +
    ``per_example`` (the answer line). Counts are added, not re-tokenized (± a few tokens)."""
    return {
        i: prompt_tokens[i] + sum(user_tokens[e.index] + per_example for e in examples)
        for i, examples in few_shot_draw(pool, k=k, seed=seed).items()
    }


def few_shot_draw(pool: Sequence[Row], *, k: int, seed: int) -> dict[int, list[Row]]:
    """For each question, ``k`` examples from its own stratum (never itself), seeded."""
    rng = random.Random(seed)
    strata = by(pool, lambda r: r.stratum)
    draws = {}
    for r in pool:
        others = [o for o in strata[r.stratum] if o.index != r.index]
        draws[r.index] = rng.sample(others, min(k, len(others)))
    return draws


# ---------------------------------------------------------------- Markdown


def table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def _cell(x: object) -> str:
    if isinstance(x, float):
        return f"{x:.1f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def pct(x: float) -> float:
    return 100 * x


# ---------------------------------------------------------------- sections


def describe_rows(rows: Sequence[Row]) -> list[str]:
    """Counts that need no tokenizer: types, answers, options, baselines, domains, duplicates,
    usable pool, instruction removal and sources."""
    out = [f"## Rows\n\n{len(rows):,} rows."]
    tasks = sorted({r.task for r in rows})
    qtypes = sorted({r.question_type for r in rows})
    cnt = Counter((r.task, r.question_type) for r in rows)
    out.append("## task × question_type\n\n" + table(
        ["task", *qtypes, "total"],
        [[t, *(cnt[t, q] for q in qtypes), sum(cnt[t, q] for q in qtypes)] for t in tasks]
        + [["total", *(sum(cnt[t, q] for t in tasks) for q in qtypes), len(rows)]],
    ))  # fmt: skip

    strata = by(rows, lambda r: r.stratum)
    sizes = sorted({len(r.options) for r in rows})
    out.append("## Strata: answers, options, baselines (all rows)\n\n" + table(
        ["stratum", "n", *(f"{s} options" for s in sizes), "chance %",
         "most common answer", "share %"],
        [[s, len(g), *(sum(len(r.options) == n for r in g) for n in sizes), pct(chance(g)),
          *_mc(g)] for s, g in strata.items()],
    ))  # fmt: skip

    groups = duplicate_groups(rows)
    loose = len(rows) - len({(r.task, r.question_type, r.input_ts, r.question) for r in rows})
    out.append(
        "## Duplicates (same task, question_type, input_ts, meta_info and question)\n\n"
        f"{len(groups)} groups, {sum(len(g) for g in groups)} rows in them, "
        f"{sum(len(g) - 1 for g in groups)} extra copies; "
        f"{sum(len({r.answer for r in g}) > 1 for g in groups)} groups disagree on the gold "
        f"answer. Ignoring meta_info: {loose} extra copies.\n\n"
        + table(["stratum", "groups", "rows", "conflicting groups"], [
            [s, len(gs), sum(len(g) for g in gs), sum(len({r.answer for r in g}) > 1 for g in gs)]
            for s, gs in _group_by_stratum(groups).items()
        ])
    )  # fmt: skip

    pool, drops = usable_pool(rows)
    pool_strata = by(pool, lambda r: r.stratum)
    out.append(
        "## Usable pool\n\n"
        + table(["drop reason", "rows"], [[k, v] for k, v in sorted(drops.items())])
        + f"\n\nUsable pool: {len(pool):,} questions. Chance over the pool: "
        f"{pct(chance(pool)):.1f} %.\n\n"
        + table(["stratum", "n", *(f"{s} options" for s in sizes), "chance %",
                 "most common answer", "share %"],
                [[s, len(g), *(sum(len(r.options) == n for r in g) for n in sizes),
                  pct(chance(g)), *_mc(g)] for s, g in pool_strata.items()])
    )  # fmt: skip

    letters = Counter(", ".join(r.options) for r in pool)
    out.append(
        "## Option letters and header (pool)\n\n"
        f"`{CHOICES_HEADER}` header in {sum(CHOICES_HEADER in r.question for r in pool):,} of "
        f"{len(pool):,} pool questions, `Options:` in "
        f"{sum('Options:' in r.question for r in pool):,}.\n\n"
        + table(["option letters", "pool questions"], letters.most_common())
    )
    out.append(describe_option_series(pool))
    out.append(describe_shared_series(rows, pool))

    removed = Counter(m for r in rows for m in INSTRUCTION.findall(r.question))
    pool_removed = sum(strip_instruction(r.question)[1] for r in pool)
    out.append(
        "## Answer instruction\n\n"
        + table(["sentence", "rows"], [[f"`{k}`", v] for k, v in removed.most_common()])
        + f"\n\nRemoved in {pool_removed:,} of {len(pool):,} pool questions."
    )

    series = [s for r in rows for s in input_series(r.input_ts)]
    decimals = max(len(v.split(".")[1]) if "." in v else 0
                   for r in rows for v in _NUMBER.findall(r.input_ts))  # fmt: skip
    orders = {r.answer for r in rows if r.kind == "order"}
    out.append(
        f"## Series\n\n{len(series):,} input series in {len(rows):,} rows "
        f"({sum(len(input_series(r.input_ts)) > 1 for r in rows):,} rows have more than one); "
        f"{min(map(len, series))}–{max(map(len, series))} values each; at most {decimals} "
        f"decimals. {len(orders)} distinct ordering answers."
    )

    domain_atoms = Counter(a for r in rows for a in atoms(r.domain))
    mixed = sum(len(atoms(r.domain)) > 1 for r in rows)
    out.append(
        f"## Domains\n\n{len({r.domain for r in rows}):,} distinct raw values, "
        f"{len(domain_atoms)} after splitting lists; {mixed:,} rows mix several domains.\n\n"
        + table(["domain", "rows"], domain_atoms.most_common())
    )

    out.append(describe_sources(rows, pool))
    return out


def describe_option_series(pool: Sequence[Row]) -> str:
    """Pool questions whose choices are series, and whether the number format hints at the
    gold choice."""
    with_series = [r for r in pool if r.option_series]
    lines = []
    for s, g in by(with_series, lambda r: r.stratum).items():
        target = [max_decimals(r.input_ts) for r in g]
        same = sum(all(max_decimals(v) == t for v in r.option_series.values())
                   for r, t in zip(g, target, strict=True))  # fmt: skip
        lines.append([s, len(g), same, pct(chance(g)),
                      pct(sum(map(format_rule_accuracy, g)) / len(g))])  # fmt: skip
    return (
        f"## Series inside the choices (pool)\n\n{len(with_series):,} pool questions have "
        "choices that are series. Format rule: guess among the choices with the input "
        "series' most decimals.\n\n"
        + table(["stratum", "n", "all choices formatted like the input", "chance %",
                 "format rule %"], lines)
    )  # fmt: skip


def describe_shared_series(rows: Sequence[Row], pool: Sequence[Row]) -> str:
    """Series that appear in more than one question (the same values, not just the source)."""
    every = {k for r in rows for k in r.series_keys}
    shared_all = shared_series(rows)
    shared_pool = shared_series(pool)
    touched = {i for v in shared_pool.values() for i in v}
    within: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in pool:
        for key in r.series_keys:
            within[r.stratum, key].append(r.index)
    touched_within = {i for v in within.values() if len(v) > 1 for i in v}
    return (
        f"## Series shared between questions\n\n{len(every):,} distinct input series in all "
        f"rows; {len(shared_all):,} appear in more than one row. In the pool: "
        f"{len(shared_pool):,} series in more than one question, touching {len(touched):,} "
        f"questions ({len(touched_within):,} share a series with a question of their own "
        "stratum).\n\n"
        + table(["stratum", "pool questions sharing a series"],
                sorted(Counter(r.stratum for r in pool if r.index in touched).items()))
    )  # fmt: skip


def _mc(rows: Sequence[Row]) -> list[object]:
    answer, share = most_common_share(rows)
    return [answer, pct(share)]


def _group_by_stratum(groups: Sequence[list[Row]]) -> dict[str, list[list[Row]]]:
    out: dict[str, list[list[Row]]] = defaultdict(list)
    for g in groups:
        out[g[0].stratum].append(g)
    return dict(sorted(out.items()))


def describe_sources(rows: Sequence[Row], pool: Sequence[Row]) -> str:
    """Rows (and pool rows) that contain each source, with its overlap label, overall and per
    task. A row with several series counts once for each distinct source in it."""
    overall = Counter(a for r in rows for a in atoms(r.dataset))
    in_pool = Counter(a for r in pool for a in atoms(r.dataset))
    per_task: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        for a in atoms(r.dataset):
            per_task[a][r.task] += 1
    lines = [[s, n, in_pool[s], *_overlap(s),
              ", ".join(f"{t} {c:,}" for t, c in sorted(per_task[s].items()))]
             for s, n in overall.most_common()]  # fmt: skip
    label_rows = Counter(_row_label(r) for r in rows)
    pool_labels = Counter(_row_label(r) for r in pool)
    task_share = [[t, len(g), sum(_row_label(r) == SIMILAR for r in g),
                   pct(sum(_row_label(r) == SIMILAR for r in g) / len(g))]
                  for t, g in by(pool, lambda r: r.task).items()]  # fmt: skip
    return (
        f"## Sources (`dataset` column)\n\n{len(overall)} distinct sources.\n\n"
        + table(["row has a source that is …", "rows", "pool rows"],
                [[k, label_rows[k], pool_labels[k]] for k in (SAME, SIMILAR, UNRELATED)])
        + "\n\n"
        + table(["task", "pool rows", "with a similar source", "%"], task_share)
        + "\n\n"
        + table(["source", "rows", "pool rows", "vs TimeOmni-1 training", "why", "per task"],
                lines)
    )  # fmt: skip


def _overlap(source: str) -> tuple[str, str]:
    return SOURCE_OVERLAP.get(source, (UNRELATED, ""))


def _row_label(row: Row) -> str:
    labels = {_overlap(a)[0] for a in atoms(row.dataset)}
    return next(x for x in (SAME, SIMILAR, UNRELATED) if x in labels)


def token_stats(values: Sequence[int], limit: int) -> list[object]:
    """median, p95, max, n over ``limit``, and n with less than each room left in ``limit``."""
    return [
        int(statistics.median(values)), int(nearest_rank(values, 0.95)), max(values),
        sum(v > limit for v in values), *(sum(limit - v < room for v in values) for room in ROOMS),
    ]  # fmt: skip


def token_headers(limit: int) -> list[str]:
    return ["median", "p95", "max", f"> {limit:,}", *(f"room < {r:,}" for r in ROOMS)]


def describe_tokens(
    pool: Sequence[Row], official: Sequence[tuple[str, str, str, str]], system: str,
    render: Renderer, counters: Sequence[tuple[str, BatchCounter]],
) -> list[str]:  # fmt: skip
    """Token sections: TSAQA zero-shot (both tokenizers), the official test set measured the
    same way, the two options for questions that do not fit, and the few-shot estimate."""
    (name, count), *checks = counters
    prompts = [render(system, user_message(r)) for r in pool]
    tokens = count(prompts)
    out = []
    for check_name, check in checks:
        other = check(prompts)
        diff = sum(a != b for a, b in zip(tokens, other, strict=True))
        out.append(f"## Tokenizer check\n\n{name} vs {check_name}: {diff} of {len(prompts):,} "
                   "TSAQA prompts have different token counts.")  # fmt: skip
    prompt_tokens = {r.index: t for r, t in zip(pool, tokens, strict=True)}

    strata = by(pool, lambda r: r.stratum)
    out.append(
        f"## TSAQA zero-shot prompt tokens ({name}, chat template + generation prompt)\n\n"
        f"Room = {MAX_MODEL_LEN:,} − prompt (prompt and output share `max_model_len`).\n\n"
        + table(["stratum", "n", *token_headers(MAX_MODEL_LEN)],
                [[s, len(g), *token_stats([prompt_tokens[r.index] for r in g], MAX_MODEL_LEN)]
                 for s, g in strata.items()]
                + [["**pool**", len(pool), *token_stats(tokens, MAX_MODEL_LEN)]])
    )  # fmt: skip

    off_prompts = [render(sys_, prob) for _, _, sys_, prob in official]
    off_tokens = count(off_prompts)
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for (split, task, _, _), t in zip(official, off_tokens, strict=True):
        groups[task, split].append(t)
    out.append(
        "## Official TimeOmni-1 test set, measured the same way (system + problem)\n\n"
        + table(["task", "split", "n", *token_headers(MAX_MODEL_LEN)],
                [[t, s, len(groups[t, s]), *token_stats(groups[t, s], MAX_MODEL_LEN)]
                 for t in OFFICIAL_TASKS for s in OFFICIAL_SPLITS if groups[t, s]]
                + [["**all**", "", len(off_tokens), *token_stats(off_tokens, MAX_MODEL_LEN)]])
    )  # fmt: skip

    need = max(tokens) + max(ROOMS)
    fit_rows = [[room, sum(MAX_MODEL_LEN - t < room for t in tokens), max(tokens) + room]
                for room in ROOMS]  # fmt: skip
    out.append(
        "## Questions that do not fit in 4,096\n\n"
        "Option 2 drops the pool questions with less room than the threshold (reason "
        "`too_long`); option 1 instead raises `max_model_len` to at least the last column.\n\n"
        + table(["minimum room", "pool questions dropped (option 2)",
                 "max_model_len that fits all (option 1)"], fit_rows)
        + f"\n\n{FEW_SHOT_LEN:,} leaves at least {FEW_SHOT_LEN - max(tokens):,} tokens for "
        f"every question (needed for 2,048 room: {need:,})."
    )  # fmt: skip

    user_tokens = dict(zip((r.index for r in pool), count([user_message(r) for r in pool]),
                           strict=True))  # fmt: skip
    per_example = count(["\n<answer>A</answer>\n\n"])[0]
    totals = few_shot_totals(pool, prompt_tokens, user_tokens, k=K_SHOT,
                             per_example=per_example, seed=SEED)  # fmt: skip
    draws = few_shot_draw(pool, k=K_SHOT, seed=SEED)
    keys = {r.index: r.series_keys for r in pool}
    leaks = sum(any(keys[e.index] & keys[i] for e in ex) for i, ex in draws.items())
    worst = {s: max(prompt_tokens[r.index] for r in g) + K_SHOT * (max(
        user_tokens[r.index] for r in g) + per_example) for s, g in strata.items()}  # fmt: skip
    out.append(
        f"## Few-shot estimate ({K_SHOT} examples from the same stratum, answers only, "
        f"seed {SEED})\n\n"
        f"Each example costs its user-message tokens + {per_example} for the answer line; "
        "worst case = the longest question + 3 × the longest example of the stratum. "
        f"{leaks:,} of {len(pool):,} questions drew an example that shares an input series "
        "with them.\n\n"
        + table(["stratum", "n", *token_headers(FEW_SHOT_LEN), "worst case"],
                [[s, len(g), *token_stats([totals[r.index] for r in g], FEW_SHOT_LEN), worst[s]]
                 for s, g in strata.items()]
                + [["**pool**", len(pool), *token_stats(list(totals.values()), FEW_SHOT_LEN),
                    max(worst.values())]])
    )  # fmt: skip
    return out


# ---------------------------------------------------------------- I/O


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path: Path) -> list[Row]:  # pragma: no cover - needs pyarrow and the real file
    pq = importlib.import_module("pyarrow.parquet")
    data: dict[str, list[Any]] = pq.read_table(str(path), columns=list(COLUMNS)).to_pydict()
    return [Row(i, *(str(data[c][i]) for c in COLUMNS)) for i in range(len(data["task"]))]


def load_official(official_dir: Path) -> list[tuple[str, str, str, str]]:
    """(split, task_type, system, problem) for every official test question."""
    out = []
    for split in OFFICIAL_SPLITS:
        items = json.loads((official_dir / f"timeomni1_{split}_test.json").read_text("utf-8"))
        out += [(split, q["task_type"], q["system"], q["problem"]) for q in items]
    return out


def choice_system(official: Sequence[tuple[str, str, str, str]]) -> str:
    """TimeOmni's multiple-choice system prompt; it must be the same for all choice tasks."""
    systems = {s for _, task, s, _ in official if task in CHOICE_TASKS}
    if len(systems) != 1:
        raise ValueError(f"expected one multiple-choice system prompt, found {len(systems)}")
    return systems.pop()


def load_counter(tokenizer_dir: Path) -> BatchCounter:  # pragma: no cover - needs tokenizers
    tok = importlib.import_module("tokenizers").Tokenizer.from_file(
        str(tokenizer_dir / "tokenizer.json")
    )

    def count(texts: Sequence[str]) -> list[int]:
        return [len(e.ids) for e in tok.encode_batch(list(texts), add_special_tokens=False)]

    return count


def load_renderer(tokenizer_dir: Path) -> Renderer:  # pragma: no cover - needs jinja2
    """The model's own chat template (``tokenizer_config.json``), rendered like
    ``apply_chat_template(..., add_generation_prompt=True)``."""
    config = json.loads((tokenizer_dir / "tokenizer_config.json").read_text("utf-8"))
    sandbox = importlib.import_module("jinja2.sandbox")
    env = sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    template = env.from_string(config["chat_template"])

    def render(system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return str(template.render(messages=messages, add_generation_prompt=True))

    return render


def report(
    rows: Sequence[Row], official: Sequence[tuple[str, str, str, str]] | None,
    render: Renderer | None, counters: Sequence[tuple[str, BatchCounter]],
) -> str:  # fmt: skip
    """All sections; the token sections need the official set, a renderer and a counter."""
    sections = describe_rows(rows)
    if official is not None and render is not None and counters:
        pool, _ = usable_pool(rows)
        sections += describe_tokens(pool, official, choice_system(official), render, counters)
    else:
        sections.append("## Tokens\n\nSkipped: official test set or tokenizer missing.")
    return "\n\n".join(sections) + "\n"


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - real files only
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--parquet", type=Path, default=Path(DEFAULT_PARQUET))
    p.add_argument("--official-dir", type=Path, default=Path(DEFAULT_OFFICIAL_DIR))
    p.add_argument("--tokenizer-dir", type=Path, default=Path(DEFAULT_TOKENIZER_DIR))
    p.add_argument("--check-tokenizer-dir", type=Path, default=Path(DEFAULT_CHECK_TOKENIZER_DIR))
    args = p.parse_args(argv)

    digest = sha256(args.parquet)
    status = "matches" if digest == PARQUET_SHA256 else "DOES NOT MATCH"
    print(f"# TSAQA feasibility numbers\n\n`{args.parquet}` SHA-256 `{digest}` ({status} the "
          f"pinned revision `{DATASET_REVISION}` of `{DATASET_REPO}`).\n")  # fmt: skip
    rows = load_rows(args.parquet)
    official = None
    if (args.official_dir / "timeomni1_id_test.json").is_file():
        official = load_official(args.official_dir)
    render, counters = None, []
    if (args.tokenizer_dir / "tokenizer.json").is_file():
        render = load_renderer(args.tokenizer_dir)
        counters.append((args.tokenizer_dir.name, load_counter(args.tokenizer_dir)))
        if (args.check_tokenizer_dir / "tokenizer.json").is_file():
            check = load_counter(args.check_tokenizer_dir)
            counters.append((args.check_tokenizer_dir.name, check))
    print(report(rows, official, render, counters))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
