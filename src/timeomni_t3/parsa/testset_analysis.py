"""Test-set analysis of the official TimeOmni-1 test set.  **Owner: Parsa (P2-01).**

Reads ``data/raw/timeomni/timeomni1_{id,ood}_test.json`` and writes Markdown tables (counts and
domain names only, never question text) to ``notes/parsa/p2-01-testset-tables.md``:

1. questions per task × split vs the paper's Table 3, and parser issues;
2. domains per task × split;
3. series lengths;
4. prompt tokens (Qwen2.5 chat template, system + user, as upstream ``llm.chat`` sends them)
   and how much room is left for the answer inside ``inference.max_model_len`` (prompt and
   output share it);
5. gold-letter balance and options per question;
6. no-model baselines: chance, always the most common letter, and one simple rule per task
   (Task 1: the option that contains the stated length; Task 2: "smaller mean is the cause";
   Task 4: "charge off-peak, discharge at peak"), next to the paper's accuracies;
7. Task 2 details: gold relation, position of the "not causal" option, and whether the mean
   rule gives the same answer on the first half of the series (the "half" level of P2-02).

Run (needs the downloaded test set and ``tokenizer.json`` of Qwen2.5-7B-Instruct; TimeOmni-1-7B
has the same tokenizer and chat template, checked 7 Dec 2026)::

    python -m timeomni_t3.parsa.testset_analysis --config configs/e0_reproduction.yaml \\
        --tokenizer-dir .hf/tokenizers/qwen2.5-7b-instruct

Without a tokenizer the token section says so and everything else is still written.
"""

from __future__ import annotations

import argparse
import importlib
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import official_question_path
from timeomni_t3.common.records import atomic_write, read_questions
from timeomni_t3.common.schema import CHOICE_TASKS, OFFICIAL_SPLITS, TASKS, Question
from timeomni_t3.shared.problem_parser import ParsedProblem, parse_problem

TokenCounter = Callable[[str], int]

CHAT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
"""Qwen2.5 chat template for one system + one user message (what upstream sends)."""

DEFAULT_TOKENIZER_DIR = ".hf/tokenizers/qwen2.5-7b-instruct"
DEFAULT_OUT = "notes/parsa/p2-01-testset-tables.md"
ROOM_LIMITS = (2048, 1024)
"""Answer room thresholds: 2048 = the RL response cap in training (paper Appendix H)."""

PAPER_TEST_COUNTS: dict[tuple[str, str], int] = {
    ("scenario_understanding", "id"): 200,
    ("scenario_understanding", "ood"): 899,
    ("causality_discovery", "id"): 800,
    ("causality_discovery", "ood"): 800,
    ("event_aware_forecasting", "id"): 418,
    ("event_aware_forecasting", "ood"): 476,
    ("decision_making", "id"): 188,
    ("decision_making", "ood"): 273,
}
"""Paper Table 3."""

PAPER_ACC: dict[tuple[str, str], tuple[float, float]] = {
    ("scenario_understanding", "id"): (90.7, 48.5),
    ("scenario_understanding", "ood"): (87.7, 42.8),
    ("causality_discovery", "id"): (69.3, 21.6),
    ("causality_discovery", "ood"): (64.0, 26.3),
    ("decision_making", "id"): (47.9, 25.5),
    ("decision_making", "ood"): (58.9, 24.9),
}
"""Paper Table 1, accuracy on valid answers: (TimeOmni-1-7B, Qwen2.5-7B-Instruct)."""

_NAME = re.compile(r"The time series of (\S+) is:? \[")
_NOT_CAUSAL = re.compile(r"(\S+) and (\S+) are not causal\.")
_CAUSE = re.compile(r"(\S+) is the cause and (\S+) is the effect\.")
_PRICES = re.compile(
    r"Off-peak rate [\d.]+ \$/kWh \(hours ([^)]*)\), Peak rate [\d.]+ \$/kWh \(hours ([^)]*)\)"
)
_PLAN = re.compile(r"Charge:\{([\d,\s]*)\}; Discharge:\{([\d,\s]*)\}")

NOT_CAUSAL, FIRST_CAUSES, SECOND_CAUSES = "not causal", "first → second", "second → first"


@dataclass(frozen=True)
class Item:
    split: str
    question: Question
    parsed: ParsedProblem


# ---------------------------------------------------------------- loading


def load_items(cfg: ExperimentConfig) -> list[Item]:
    """Read and parse both official files."""
    return [
        Item(split, q, parse_problem(q))
        for split in OFFICIAL_SPLITS
        for q in read_questions(official_question_path(cfg, split))
    ]


def load_token_counter(tokenizer_dir: str | Path) -> TokenCounter | None:
    """Count tokens with ``tokenizer.json`` (the ``tokenizers`` package); None if absent."""
    path = Path(tokenizer_dir) / "tokenizer.json"
    if not path.is_file():
        return None
    tokenizers = importlib.import_module("tokenizers")  # comes with transformers
    tok = tokenizers.Tokenizer.from_file(str(path))

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids)

    return count


def prompt_text(q: Question) -> str:
    return CHAT_TEMPLATE.format(system=q.system, user=q.problem)


# ---------------------------------------------------------------- helpers


def _groups(
    items: Iterable[Item], tasks: Sequence[str] = TASKS
) -> list[tuple[str, str, list[Item]]]:
    out = []
    for task in tasks:
        for split in OFFICIAL_SPLITS:
            group = [i for i in items if i.question.task_type == task and i.split == split]
            if group:
                out.append((task, split, group))
    return out


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def _cell(x: object) -> str:
    return f"{x:.1f}" if isinstance(x, float) else str(x)


def _pct(part: float, whole: float) -> float | str:
    return 100 * part / whole if whole else "–"


def _p95(values: Sequence[int]) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]


# ---------------------------------------------------------------- task-specific rules


def length_options(item: Item) -> list[str] | None:
    """Task 1: the option letters whose text contains the series length as a whole number
    (``[]`` if none does). None if not applicable (not exactly one series, or no options)."""
    p = item.parsed
    if len(p.series) != 1 or not p.options:
        return None
    n = len(p.series[0].items)
    word = re.compile(rf"(?<![\d.]){n}(?!\d|\.\d)")
    return [k for k, v in p.options.items() if word.search(v.replace(",", ""))]


def length_rule(item: Item) -> float | None:
    """Task 1: expected accuracy of "pick an option that contains the stated length"
    (uniform among them; uniform among all options if none does). None if not applicable."""
    hits = length_options(item)
    if hits is None:
        return None
    pool = hits or list(item.parsed.options)
    return (item.question.response in pool) / len(pool)


def causal_relation(option: str, first: str) -> str | None:
    if _NOT_CAUSAL.fullmatch(option):
        return NOT_CAUSAL
    m = _CAUSE.fullmatch(option)
    if not m:
        return None
    return FIRST_CAUSES if m.group(1) == first else SECOND_CAUSES


def mean_rule(first: Sequence[float], second: Sequence[float]) -> str:
    """Template step 3: the series with the smaller mean is the cause (never "not causal")."""
    return FIRST_CAUSES if statistics.fmean(first) < statistics.fmean(second) else SECOND_CAUSES


@dataclass(frozen=True)
class CausalFacts:
    gold: str
    not_causal_letter: str
    full_rule: str
    half_rule: str


def causal_facts(item: Item) -> CausalFacts | None:
    """Task 2: gold relation, letter of "not causal", mean rule on full and half series."""
    p = item.parsed
    names = _NAME.findall(item.question.problem)
    if len(p.series) != 2 or len(names) != 2 or not p.options:
        return None
    relations = {k: causal_relation(v, names[0]) for k, v in p.options.items()}
    gold = relations.get(item.question.response)
    not_causal = [k for k, r in relations.items() if r == NOT_CAUSAL]
    if gold is None or len(not_causal) != 1:
        return None
    a, b = (s.values for s in p.series)
    half_a, half_b = a[: max(1, len(a) // 2)], b[: max(1, len(b) // 2)]
    return CausalFacts(gold, not_causal[0], mean_rule(a, b), mean_rule(half_a, half_b))


def _hours(spec: str) -> set[int]:
    hours: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.strip().partition("-")
        hours.update(range(int(lo), int(hi or lo) + 1))
    return hours


def price_rule(item: Item) -> tuple[int, bool] | None:
    """Task 4: (number of options that charge only off-peak and discharge only at peak,
    whether the gold option is one of them). None if the text cannot be read."""
    m = _PRICES.search(item.question.problem)
    if not m or not item.parsed.options:
        return None
    off, peak = _hours(m.group(1)), _hours(m.group(2))
    ok: list[str] = []
    for letter, text in item.parsed.options.items():
        plan = _PLAN.search(text)
        if not plan:
            return None
        charge = {int(x) for x in plan.group(1).split(",") if x.strip()}
        discharge = {int(x) for x in plan.group(2).split(",") if x.strip()}
        if charge <= off and discharge <= peak:
            ok.append(letter)
    return len(ok), item.question.response in ok


def price_rule_accuracy(k: int, gold_ok: bool, n_options: int) -> float:
    """Expected accuracy of "pick uniformly among the options that follow the price rule"."""
    if k == 0:
        return 1 / n_options
    return gold_ok / k


# ---------------------------------------------------------------- sections


def section_overview(items: list[Item]) -> str:
    rows = [
        (t, s, len(g), PAPER_TEST_COUNTS.get((t, s), "–"), sum(bool(i.parsed.issues) for i in g))
        for t, s, g in _groups(items)
    ]
    issues = Counter(x for i in items for x in i.parsed.issues)
    return (
        "## 1. Questions and parser check\n\n"
        + _table(["task", "split", "questions", "paper Table 3", "with parser issues"], rows)
        + f"\n\nParser issues by name: {dict(issues) if issues else 'none'}.\n"
    )


def section_domains(items: list[Item]) -> str:
    rows = []
    for t, s, g in _groups(items):
        c = Counter(i.question.domain for i in g)
        top = ", ".join(f"{d} ({n})" for d, n in c.most_common(6))
        rows.append((t, s, len(c), top + (", …" if len(c) > 6 else "")))
    all_domains = {i.question.domain for i in items}
    per_task = ", ".join(
        f"{t} {len({i.question.domain for i in items if i.question.task_type == t})}" for t in TASKS
    )
    return (
        "## 2. Domains\n\n"
        + _table(["task", "split", "distinct domains", "most common (count)"], rows)
        + f"\n\nDistinct `domain` values over the whole test set: {len(all_domains)} "
        f"(per task: {per_task}). The paper says TSR-Suite covers 10 domains.\n"
    )


def section_lengths(items: list[Item]) -> str:
    rows = []
    for t, s, g in _groups(items):
        lens = [len(x.items) for i in g for x in i.parsed.series]
        if lens:
            rows.append(
                (
                    t,
                    s,
                    len(lens),
                    min(lens),
                    statistics.median(lens),
                    statistics.fmean(lens),
                    max(lens),
                )
            )
    stated = sum(bool(i.parsed.length_mentions) for i in items)
    return (
        "## 3. Series lengths (values per series)\n\n"
        + _table(["task", "split", "series", "min", "median", "mean", "max"], rows)
        + f"\n\nQuestions that state the series length in the text: {stated} of {len(items)}.\n"
    )


def section_tokens(items: list[Item], counter: TokenCounter | None, max_model_len: int) -> str:
    head = "## 4. Prompt tokens and room for the answer\n\n"
    if counter is None:
        return head + "Skipped: no tokenizer found (see the module docstring).\n"
    rows = []
    for t, s, g in _groups(items):
        n = [counter(prompt_text(i.question)) for i in g]
        room = [max_model_len - x for x in n]
        rows.append(
            (
                t,
                s,
                min(n),
                statistics.median(n),
                statistics.fmean(n),
                _p95(n),
                max(n),
                sum(r < ROOM_LIMITS[0] for r in room),
                sum(r < ROOM_LIMITS[1] for r in room),
                sum(r <= 0 for r in room),
            )
        )
    return (
        head + f"Prompt = system + user message in the Qwen2.5 chat template. Upstream sets "
        f"`max_tokens = max_model_len` = {max_model_len}, and vLLM caps prompt + answer at "
        f"{max_model_len}, so the room for the answer is {max_model_len} − prompt.\n\n"
        + _table(
            [
                "task",
                "split",
                "min",
                "median",
                "mean",
                "p95",
                "max",
                f"room < {ROOM_LIMITS[0]}",
                f"room < {ROOM_LIMITS[1]}",
                "prompt ≥ limit",
            ],
            rows,
        )
        + "\n"
    )


def section_letters(items: list[Item]) -> str:
    rows = []
    for t, s, g in _groups(items, CHOICE_TASKS):
        c = Counter(i.question.response for i in g)
        k = Counter(len(i.parsed.options) for i in g).most_common(1)[0][0]
        letters = sorted({x for i in g for x in i.parsed.options} | set(c))
        top, n_top = c.most_common(1)[0]
        rows.append(
            (
                t,
                s,
                len(g),
                k,
                " ".join(f"{x}:{c.get(x, 0)}" for x in letters),
                f"{top} ({_cell(_pct(n_top, len(g)))} %)",
            )
        )
    return (
        "## 5. Gold letters\n\n"
        + _table(
            ["task", "split", "questions", "options", "gold letter counts", "most common"], rows
        )
        + "\n"
    )


def section_baselines(items: list[Item]) -> str:
    rows = []
    for t, s, g in _groups(items, CHOICE_TASKS):
        k = Counter(len(i.parsed.options) for i in g).most_common(1)[0][0]
        majority = Counter(i.question.response for i in g).most_common(1)[0][1]
        rule_name, scores = "–", []
        if t == "scenario_understanding":
            rule_name, scores = "stated length in option", [length_rule(i) for i in g]
        elif t == "causality_discovery":
            facts = [causal_facts(i) for i in g]
            rule_name = "smaller mean = cause"
            scores = [None if f is None else float(f.full_rule == f.gold) for f in facts]
        elif t == "decision_making":
            rule_name = "price rule"
            res = [price_rule(i) for i in g]
            scores = [None if r is None else price_rule_accuracy(*r, k) for r in res]
        valid = [x for x in scores if x is not None]
        tim, qwen = PAPER_ACC.get((t, s), ("–", "–"))
        rows.append(
            (
                t,
                s,
                _pct(1, k),
                _pct(majority, len(g)),
                rule_name,
                _pct(sum(valid), len(valid)),
                len(g) - len(valid),
                tim,
                qwen,
            )
        )
    return (
        "## 6. No-model baselines (accuracy, %)\n\n"
        "Rules use no model. *Most common letter* is computed on the same questions (an upper "
        "bound for that strategy). Rule accuracies are expected values (uniform choice among "
        "the options the rule keeps). Paper columns: Table 1, valid answers only.\n\n"
        + _table(
            [
                "task",
                "split",
                "chance",
                "most common letter",
                "rule",
                "rule acc.",
                "rule n/a",
                "TimeOmni (paper)",
                "Qwen (paper)",
            ],
            rows,
        )
        + "\n"
    )


def section_causality(items: list[Item]) -> str:
    rows = []
    for _, s, g in _groups(items, ("causality_discovery",)):
        facts = [f for f in (causal_facts(i) for i in g) if f is not None]
        gold = Counter(f.gold for f in facts)
        pos = Counter(f.not_causal_letter for f in facts)
        causal = [f for f in facts if f.gold != NOT_CAUSAL]
        rows.append(
            (
                s,
                len(g),
                len(g) - len(facts),
                ", ".join(
                    f"{r}: {gold.get(r, 0)}" for r in (NOT_CAUSAL, FIRST_CAUSES, SECOND_CAUSES)
                ),
                ", ".join(f"{x}: {n}" for x, n in sorted(pos.items())),
                _pct(sum(f.full_rule == f.gold for f in causal), len(causal)),
                _pct(sum(f.half_rule == f.full_rule for f in facts), len(facts)),
            )
        )
    return (
        "## 7. Task 2 (causality discovery) details\n\n"
        + _table(
            [
                "split",
                "questions",
                "not parsed",
                "gold relation",
                '"not causal" is option',
                "mean rule right (causal gold only, %)",
                "half series = full series rule (%)",
            ],
            rows,
        )
        + "\n"
    )


def render(items: list[Item], counter: TokenCounter | None, max_model_len: int) -> str:
    sections = [
        section_overview(items),
        section_domains(items),
        section_lengths(items),
        section_tokens(items, counter, max_model_len),
        section_letters(items),
        section_baselines(items),
        section_causality(items),
    ]
    return (
        "# P2-01 · Test-set tables (generated)\n\n"
        "Generated by `python -m timeomni_t3.parsa.testset_analysis`; do not edit by hand "
        "(interpretation: `p2-01-testset-analysis.md`). Counts only, no question text.\n\n"
        + "\n".join(sections)
    )


def analyse(
    cfg: ExperimentConfig,
    *,
    tokenizer_dir: str | Path = DEFAULT_TOKENIZER_DIR,
    out: str | Path = DEFAULT_OUT,
    counter: TokenCounter | None = None,
) -> Path:
    """Write the analysis tables; return their path."""
    items = load_items(cfg)
    counter = counter or load_token_counter(tokenizer_dir)
    path = Path(out)
    atomic_write(path, render(items, counter, cfg.inference.max_model_len))
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2-01 test-set analysis (Parsa).")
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
