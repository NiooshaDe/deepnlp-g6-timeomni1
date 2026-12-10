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
the same split (question ids repeat between ID and OOD). Pairing is checked: a duplicate
``question_id`` in either file, or a pair whose task or gold ``response`` differs, raises
``ValueError`` (a transform never changes the gold answer, so this only catches wrong files).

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
from timeomni_t3.common.records import atomic_write, read_scores
from timeomni_t3.common.schema import FORECAST_TASK, TASKS, ScoredItem, parse_series

_CHUNK = 1000  # bootstrap resamples drawn at once (keeps memory small)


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
        raise ValueError(f"{side}: {len(dup)} duplicate question_id(s): {shown}")


def pair_items(baseline: Sequence[ScoredItem], condition: Sequence[ScoredItem]) -> Pairing:
    """Join on ``question_id`` (baseline order).

    Raises ``ValueError`` if either side has a duplicate id, or if a pair differs in task or
    gold ``response`` (e.g. an ID file compared with an OOD file: the ids repeat there).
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
            raise ValueError(f"{a.question_id}: task {a.task_type!r} vs {b.task_type!r}")
        if a.response != b.response:
            raise ValueError(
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


def compare(cfg: ExperimentConfig, baseline: Path, condition: Path) -> Path:
    """Compare two ``scores.json`` files per task; write a summary next to ``condition``."""
    baseline, condition = Path(baseline), Path(condition)
    _, base_items = read_scores(baseline)
    _, cond_items = read_scores(condition)
    result = compare_items(
        base_items,
        cond_items,
        n=cfg.stats.bootstrap_samples,
        level=cfg.stats.ci_level,
        seed=cfg.experiment.seed,
    )
    result |= {"baseline": str(baseline), "condition": str(condition)}
    name = f"{baseline.parent.name}_{baseline.stem}".replace(" ", "_")
    out = condition.parent / f"stats_vs_{name}.md"
    atomic_write(out, render_markdown(result, str(baseline), str(condition)))
    atomic_write(out.with_suffix(".json"), json.dumps(result, indent=2) + "\n")
    return out
