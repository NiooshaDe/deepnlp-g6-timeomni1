"""Paired statistics for every comparison.  **Owner: Parsa (P2-03).**

Every condition runs on the *same* question ids as its baseline (the reproduction outputs
for Extension A; zero-shot for Extension B), so comparisons are **paired**: the same question
is answered under both conditions, and we look at the per-question differences.

* :func:`paired_bootstrap_ci` – mean of ``b - a`` and its percentile bootstrap CI: resample
  the questions with replacement ``n`` times, average the differences each time, and take the
  middle ``level`` share of those averages.
* :func:`mcnemar` – exact McNemar test on the questions whose answer flipped
  (right → wrong vs wrong → right); two-sided binomial p-value, valid for small counts.
* :func:`mean_ci` – the same bootstrap CI for one condition's score.
* :func:`compare` – everything above per task for two ``scores.json`` files of ``t3-score``.

How invalid answers enter (decided 7 Dec 2026):

* **Accuracy (choice tasks): invalid = wrong.** This is upstream's ``reward`` as it is
  (0.0 for an invalid answer). Valid-only sets differ between conditions, so a valid-only
  comparison would not be paired. The valid-only accuracy (the paper's ACC) is reported next to
  it, together with both success rates.
* **MAE (event-aware forecasting):** two numbers. (1) MAE on the questions that are **valid in
  both** runs (paired, closest to the paper's valid-only MAE) and (2) **overall** MAE where an
  invalid answer costs upstream's penalty: the MAE of predicting all zeros. The penalty is
  **recomputed from the gold answer**, because upstream gives an *empty* output reward 0.0 for
  every task (``get_score.py``), which for forecasting would mean a perfect MAE. Empty outputs
  are counted and reported.

Knobs: ``stats.bootstrap_samples``, ``stats.ci_level``, ``experiment.seed`` (the bootstrap uses
``np.random.default_rng(seed)``, so results are repeatable).

Run: ``t3-stats --config <config> --baseline <scores.json> --condition <scores.json>``. Writes
``stats_vs_<baseline>.md`` and ``.json`` next to the condition file. Both files must belong to
the same benchmark and split (question ids repeat between ID and OOD). Pairing is checked, and
any failure raises :class:`PairingError` (``t3-stats`` exits 1):

* each ``scores.json`` needs the ``run.json`` of its run folder; both runs must have the same
  ``benchmark`` and ``split`` there, so the key is ``(split, question_id)``;
* the **original questions** are looked up in the source file: the official test file
  (``data/raw/timeomni/timeomni1_<split>_test.json``, whose SHA-256 must be dataset revision
  ``a9ee07f``, :data:`OFFICIAL_SHA256`) or, for Extension B, the converted benchmark file
  (``data/questions/<benchmark>_<split>.json``);
* every scored answer must belong to an original question: same ``question_id``, and the fields
  no transform changes (``response``, ``task_type``, ``domain``, ``system``) are equal; for a
  condition that does not change the question file (:data:`UNCHANGED_PROBLEM`) the ``problem``
  must also be byte for byte the original;
* no duplicate ``question_id`` in either file, and at least one matched question.

This catches honest mistakes (wrong split, benchmark, file or dataset revision). It does not
prove that a ``scores.json`` was produced by its own run (copied or edited files): binding
outputs and scores to their run is a separate pipeline issue (``common/upstream.py``).

Many comparisons (tasks × splits × levels × models) are reported together: read p-values with
care, and prefer the CI of the difference.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.paths import benchmark_question_path, official_question_path
from timeomni_t3.common.records import atomic_write, file_sha256, read_questions, read_scores
from timeomni_t3.common.schema import (
    FORECAST_TASK,
    TASKS,
    Question,
    RunSettings,
    ScoredItem,
    parse_series,
)
from timeomni_t3.common.upstream import RUN_FILE

_CHUNK = 1000  # bootstrap resamples drawn at once (keeps memory small)

OFFICIAL_SHA256: dict[str, str] = {
    "id": "d57492e653b3f5b37899c5bf4338d1bb545e7801ef79db9bd58921dd802378bd",
    "ood": "425c6b5ec0b512bc78a22124a0d00f2e114109d37523e5f376b9c84343850fc2",
}
"""SHA-256 of the official test files at dataset revision ``a9ee07f`` (the same values as
``data/download_timeomni.sh``, PR #56; a test keeps the two equal)."""
UNCHANGED_PROBLEM: tuple[str, ...] = ("original", "no_reasoning", "zero_shot")
"""Conditions that give the model the source questions unchanged (``no_reasoning`` changes the
inference, not the file)."""
SAME_FIELDS: tuple[str, ...] = ("response", "task_type", "domain", "system")
"""Question fields that no transform, conversion or few-shot file changes."""


class PairingError(ValueError):
    """The two runs can't be paired: different questions, files or splits."""


# ---------------------------------------------------------------- building blocks


def _bootstrap_means(
    x: npt.NDArray[np.float64], n: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    m = len(x)
    means = np.empty(n)
    for start in range(0, n, _CHUNK):
        k = min(_CHUNK, n - start)
        idx = rng.integers(0, m, size=(k, m))
        means[start : start + k] = x[idx].mean(axis=1)
    return means


def _ci(x: npt.NDArray[np.float64], n: int, level: float, seed: int) -> tuple[float, float, float]:
    if len(x) == 0:
        raise ValueError("no items to resample")
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    means = _bootstrap_means(x, n, np.random.default_rng(seed))
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(x.mean()), float(low), float(high)


def paired_bootstrap_ci(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    *,
    n: int = 10000,
    level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(mean(b - a), low, high)`` by resampling items with replacement."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ in shape: {a.shape} vs {b.shape}")
    return _ci(b - a, n, level, seed)


def mcnemar(
    a_correct: npt.NDArray[np.bool_], b_correct: npt.NDArray[np.bool_]
) -> tuple[int, int, float]:
    """Return ``(right→wrong, wrong→right, p_value)`` for two paired 0/1 arrays.

    Exact two-sided test: under "no effect" each flip goes either way with probability 1/2.
    """
    a, b = np.asarray(a_correct, dtype=bool), np.asarray(b_correct, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ in shape: {a.shape} vs {b.shape}")
    worse = int(np.sum(a & ~b))
    better = int(np.sum(~a & b))
    flips = worse + better
    if flips == 0:
        return worse, better, 1.0
    tail = sum(math.comb(flips, k) for k in range(min(worse, better) + 1))
    return worse, better, min(1.0, 2 * tail / 2**flips)


def mean_ci(
    x: npt.NDArray[np.float64], *, n: int = 10000, level: float = 0.95, seed: int = 42
) -> tuple[float, float, float]:
    """Return ``(mean, low, high)`` for one condition's per-item scores."""
    return _ci(np.asarray(x, dtype=float), n, level, seed)


def invalid_penalty(response: str) -> float:
    """Upstream's MAE penalty for an invalid forecast: the MAE of predicting all zeros."""
    return float(np.mean(np.abs(parse_series(response))))


# ---------------------------------------------------------------- comparing two runs


@dataclass(frozen=True)
class Pairing:
    """The two runs joined on ``question_id``."""

    pairs: list[tuple[ScoredItem, ScoredItem]]
    only_baseline: int
    only_condition: int


def _check_unique_ids(items: Sequence[ScoredItem], side: str) -> None:
    dup = sorted(q for q, k in Counter(x.question_id for x in items).items() if k > 1)
    if dup:
        shown = ", ".join(dup[:5]) + (" …" if len(dup) > 5 else "")
        raise PairingError(f"{side}: {len(dup)} duplicate question_id(s): {shown}")


def pair_items(baseline: Sequence[ScoredItem], condition: Sequence[ScoredItem]) -> Pairing:
    """Join on ``question_id`` (baseline order).

    Raises :class:`PairingError` if either side has a duplicate id, or if a pair differs in task
    or gold ``response``. Both sides must come from the same split (see :func:`compare`).
    """
    _check_unique_ids(baseline, "baseline")
    _check_unique_ids(condition, "condition")
    cond = {x.question_id: x for x in condition}
    pairs = []
    for a in baseline:
        b = cond.get(a.question_id)
        if b is None:
            continue
        if a.task_type != b.task_type:
            raise PairingError(f"{a.question_id}: task {a.task_type!r} vs {b.task_type!r}")
        if a.response != b.response:
            raise PairingError(
                f"{a.question_id}: gold response differs between the two files "
                "(different split or different questions?)"
            )
        pairs.append((a, b))
    base_ids = {x.question_id for x in baseline}
    return Pairing(pairs, len(base_ids) - len(pairs), len(cond.keys() - base_ids))


def is_empty_output(pred_rat: str) -> bool:
    """Upstream ``get_score.py`` lines 72–74: ``""`` or ``"null"`` gets reward 0.0, unscored.

    Only these exact values (no stripping): a whitespace-only output is scored normally and
    gets the invalid penalty.
    """
    return pred_rat in ("", "null")


def _pct(x: float) -> float:
    return round(100 * x, 2)


def choice_row(
    pairs: Sequence[tuple[ScoredItem, ScoredItem]], *, n: int, level: float, seed: int
) -> dict[str, Any]:
    """Accuracy comparison for one choice task (invalid = wrong)."""
    a = np.array([x.reward for x, _ in pairs])
    b = np.array([y.reward for _, y in pairs])
    va = np.array([x.is_valid for x, _ in pairs])
    vb = np.array([y.is_valid for _, y in pairs])
    diff, lo, hi = paired_bootstrap_ci(a, b, n=n, level=level, seed=seed)
    acc_a, a_lo, a_hi = mean_ci(a, n=n, level=level, seed=seed)
    acc_b, b_lo, b_hi = mean_ci(b, n=n, level=level, seed=seed)
    worse, better, p = mcnemar(a == 1.0, b == 1.0)
    return {
        "n": len(pairs),
        "success_rate": [_pct(va.mean()), _pct(vb.mean())],
        "acc_valid": [
            _pct(a[va].mean()) if va.any() else None,
            _pct(b[vb].mean()) if vb.any() else None,
        ],
        "acc_overall": [_pct(acc_a), _pct(acc_b)],
        "acc_overall_ci": [[_pct(a_lo), _pct(a_hi)], [_pct(b_lo), _pct(b_hi)]],
        "diff": _pct(diff),
        "diff_ci": [_pct(lo), _pct(hi)],
        "right_to_wrong": worse,
        "wrong_to_right": better,
        "mcnemar_p": round(p, 6),
    }


def forecast_row(
    pairs: Sequence[tuple[ScoredItem, ScoredItem]], *, n: int, level: float, seed: int
) -> dict[str, Any]:
    """MAE comparison for event-aware forecasting (lower is better)."""

    def overall(x: ScoredItem) -> float:
        return x.reward if x.is_valid else invalid_penalty(x.response)

    both = [(x, y) for x, y in pairs if x.is_valid and y.is_valid]
    row: dict[str, Any] = {
        "n": len(pairs),
        "n_both_valid": len(both),
        "success_rate": [
            _pct(float(np.mean([x.is_valid for x, _ in pairs]))),
            _pct(float(np.mean([y.is_valid for _, y in pairs]))),
        ],
        "empty_outputs": [
            sum(is_empty_output(x.pred_rat) for x, _ in pairs),
            sum(is_empty_output(y.pred_rat) for _, y in pairs),
        ],
    }
    a_all = np.array([overall(x) for x, _ in pairs])
    b_all = np.array([overall(y) for _, y in pairs])
    d, lo, hi = paired_bootstrap_ci(a_all, b_all, n=n, level=level, seed=seed)
    row.update(
        mae_overall=[round(a_all.mean(), 3), round(b_all.mean(), 3)],
        mae_overall_diff=round(d, 3),
        mae_overall_diff_ci=[round(lo, 3), round(hi, 3)],
    )
    if both:
        a = np.array([x.reward for x, _ in both])
        b = np.array([y.reward for _, y in both])
        d, lo, hi = paired_bootstrap_ci(a, b, n=n, level=level, seed=seed)
        row.update(
            mae_both_valid=[round(a.mean(), 3), round(b.mean(), 3)],
            mae_both_valid_diff=round(d, 3),
            mae_both_valid_diff_ci=[round(lo, 3), round(hi, 3)],
        )
    return row


def compare_items(
    baseline: Sequence[ScoredItem],
    condition: Sequence[ScoredItem],
    *,
    n: int = 10000,
    level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Per-task comparison of two scored runs of the same split."""
    pairing = pair_items(baseline, condition)
    if not pairing.pairs:
        raise PairingError(
            "the two runs have no question_id in common: nothing to compare "
            f"({pairing.only_baseline} only in baseline, "
            f"{pairing.only_condition} only in condition)"
        )
    tasks: dict[str, Any] = {}
    for task in TASKS:
        pairs = [(a, b) for a, b in pairing.pairs if a.task_type == task]
        if not pairs:
            continue
        row = forecast_row if task == FORECAST_TASK else choice_row
        tasks[task] = row(pairs, n=n, level=level, seed=seed)
    return {
        "paired": len(pairing.pairs),
        "only_baseline": pairing.only_baseline,
        "only_condition": pairing.only_condition,
        "bootstrap_samples": n,
        "ci_level": level,
        "seed": seed,
        "tasks": tasks,
    }


def _fmt_ci(ci: Sequence[float]) -> str:
    return f"[{ci[0]}, {ci[1]}]"


def render_markdown(result: dict[str, Any], baseline: str, condition: str) -> str:
    level = round(100 * result["ci_level"])
    intro = (
        f"Paired questions: {result['paired']} (only in baseline: {result['only_baseline']}, "
        f"only in condition: {result['only_condition']}). Bootstrap: "
        f"{result['bootstrap_samples']} resamples, {level} % CI, seed {result['seed']}. "
        "Differences are condition − baseline."
    )
    if "original_questions" in result:
        intro += (
            f" Questions: {result['benchmark']} / {result['split']}, checked against "
            f"`{result['original_questions']}` (SHA-256 {result['original_sha256'][:12]}…)."
        )
    lines = [f"# Paired comparison: `{condition}` vs `{baseline}`", "", intro, ""]
    choice = {t: r for t, r in result["tasks"].items() if t != FORECAST_TASK}
    if choice:
        header = (
            "| task | n | SR base → cond | acc base → cond | diff | "
            f"{level} % CI | right→wrong | wrong→right | McNemar p | acc valid-only base → cond |"
        )
        lines += ["## Accuracy (%; invalid = wrong)", "", header, "|---" * 10 + "|"]
        for t, r in choice.items():
            row = (
                f"| {t} | {r['n']} | {r['success_rate'][0]} → {r['success_rate'][1]} | "
                f"{r['acc_overall'][0]} → {r['acc_overall'][1]} | {r['diff']} | "
                f"{_fmt_ci(r['diff_ci'])} | {r['right_to_wrong']} | {r['wrong_to_right']} | "
                f"{r['mcnemar_p']} | {r['acc_valid'][0]} → {r['acc_valid'][1]} |"
            )
            lines.append(row)
        lines.append("")
    if FORECAST_TASK in result["tasks"]:
        r = result["tasks"][FORECAST_TASK]
        both = "– | – | –"
        if "mae_both_valid" in r:
            both = (
                f"{r['mae_both_valid'][0]} → {r['mae_both_valid'][1]} | "
                f"{r['mae_both_valid_diff']} | {_fmt_ci(r['mae_both_valid_diff_ci'])}"
            )
        header = (
            "| n | both valid | SR base → cond | empty outputs base / cond | "
            f"MAE both valid base → cond | diff | {level} % CI | "
            f"MAE overall base → cond | diff | {level} % CI |"
        )
        row = (
            f"| {r['n']} | {r['n_both_valid']} | "
            f"{r['success_rate'][0]} → {r['success_rate'][1]} | "
            f"{r['empty_outputs'][0]} / {r['empty_outputs'][1]} | {both} | "
            f"{r['mae_overall'][0]} → {r['mae_overall'][1]} | {r['mae_overall_diff']} | "
            f"{_fmt_ci(r['mae_overall_diff_ci'])} |"
        )
        note = (
            "Overall MAE: an invalid answer costs the MAE of predicting all zeros "
            "(recomputed from the gold answer)."
        )
        lines += [
            "## MAE, event-aware forecasting (lower is better)",
            "",
            header,
            "|---" * 10 + "|",
            row,
            "",
            note,
            "",
        ]
    return "\n".join(lines)


def read_run(scores: Path) -> RunSettings:
    """The ``run.json`` next to a ``scores.json`` (same run folder)."""
    path = Path(scores).parent / RUN_FILE
    if not path.is_file():
        raise PairingError(f"{scores}: no {RUN_FILE} in its folder, so its split is unknown")
    return RunSettings.model_validate_json(path.read_text(encoding="utf-8"))


def original_question_path(cfg: ExperimentConfig, run: RunSettings) -> Path:
    """The source questions of a run: the official test file, or the converted benchmark."""
    if run.benchmark == "timeomni":
        return official_question_path(cfg, run.split)
    return benchmark_question_path(cfg, run.benchmark, run.split)


def load_originals(
    cfg: ExperimentConfig, run: RunSettings
) -> tuple[Path, str, dict[str, Question]]:
    """Read and check a run's source questions; return ``(path, sha256, {id: question})``."""
    path = original_question_path(cfg, run)
    if not path.is_file():
        raise PairingError(f"original questions not found: {path}")
    digest = file_sha256(path)
    if run.benchmark == "timeomni" and digest != OFFICIAL_SHA256.get(run.split):
        raise PairingError(
            f"{path}: SHA-256 {digest} is not dataset revision a9ee07f; "
            "run bash data/download_timeomni.sh"
        )
    return path, digest, {q.question_id: q for q in read_questions(path)}


def check_against_originals(
    items: Sequence[ScoredItem],
    originals: dict[str, Question],
    *,
    side: str,
    unchanged_problem: bool,
) -> None:
    """Every scored answer must belong to one original question (see the module docstring)."""
    for x in items:
        o = originals.get(x.question_id)
        if o is None:
            raise PairingError(f"{side}: {x.question_id} is not in the original questions")
        for field in SAME_FIELDS:
            if getattr(x, field) != getattr(o, field):
                raise PairingError(
                    f"{side}: {x.question_id}: {field} differs from the original question "
                    "(different split, benchmark or file?)"
                )
        if unchanged_problem and x.problem != o.problem:
            raise PairingError(
                f"{side}: {x.question_id}: problem differs from the original question, but "
                "this condition does not change the question file"
            )


def compare(cfg: ExperimentConfig, baseline: Path, condition: Path) -> Path:
    """Compare two ``scores.json`` files per task; write a summary next to ``condition``."""
    baseline, condition = Path(baseline), Path(condition)
    base_run, cond_run = read_run(baseline), read_run(condition)
    if (base_run.benchmark, base_run.split) != (cond_run.benchmark, cond_run.split):
        raise PairingError(
            f"baseline is {base_run.benchmark}/{base_run.split}, condition is "
            f"{cond_run.benchmark}/{cond_run.split}: only runs on the same benchmark and split "
            "can be paired"
        )
    source, digest, originals = load_originals(cfg, base_run)
    _, base_items = read_scores(baseline)
    _, cond_items = read_scores(condition)
    for side, run, items in (
        ("baseline", base_run, base_items),
        ("condition", cond_run, cond_items),
    ):
        check_against_originals(
            items, originals, side=side, unchanged_problem=run.condition in UNCHANGED_PROBLEM
        )
    result = compare_items(
        base_items,
        cond_items,
        n=cfg.stats.bootstrap_samples,
        level=cfg.stats.ci_level,
        seed=cfg.experiment.seed,
    )
    result |= {
        "baseline": str(baseline),
        "condition": str(condition),
        "benchmark": base_run.benchmark,
        "split": base_run.split,
        "original_questions": str(source),
        "original_sha256": digest,
    }
    name = f"{baseline.parent.name}_{baseline.stem}".replace(" ", "_")
    out = condition.parent / f"stats_vs_{name}.md"
    atomic_write(out, render_markdown(result, str(baseline), str(condition)))
    atomic_write(out.with_suffix(".json"), json.dumps(result, indent=2) + "\n")
    return out
