"""P3-02: Task 3 event-aware forecasting reproduction analysis.

Validates E0 run provenance, completeness, and upstream scoring consistency.
Reports MAE, success rate, invalid-answer reasons, subgroup metrics,
and a deterministic sample of poor forecasts.

Upstream-faithful and corrected metrics are reported separately.
Incomplete or pending runs are explicitly marked as partial.

Full inspection reports remain under gitignored outputs/.
Optional Markdown tables contain only aggregate metrics and question IDs.

Usage:
    python -m timeomni_t3.erfaneh.task3_analysis --help
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import RecordError, atomic_write, read_scores
from timeomni_t3.common.schema import (
    FORECAST_TASK,
    Question,
    RunSettings,
    ScoredItem,
    TaskScore,
    parse_series,
)
from timeomni_t3.common.upstream import SCORES_FILE
from timeomni_t3.shared import stats
from timeomni_t3.shared.problem_parser import parse_text

TASK = FORECAST_TASK

# Published Task 3 results from Paper Table 1 & README.md: (valid MAE ↓, success rate % ↑).
OFFICIAL: dict[tuple[str, str], tuple[float, float]] = {
    ("timeomni-1-7b", "id"): (14.30, 93.8),
    ("timeomni-1-7b", "ood"): (145.53, 82.3),
    ("qwen2.5-7b-instruct", "id"): (23.28, 53.1),
    ("qwen2.5-7b-instruct", "ood"): (146.12, 55.5),
}
OFFICIAL_N: dict[str, int] = {"id": 418, "ood": 476}
CANONICAL_E0_RUNS: tuple[tuple[str, str], ...] = (
    ("timeomni-1-7b", "id"),
    ("timeomni-1-7b", "ood"),
    ("qwen2.5-7b-instruct", "id"),
    ("qwen2.5-7b-instruct", "ood"),
)

CLASSES: tuple[str, ...] = (
    "valid",
    "invalid_empty",
    "invalid_missing_answer_tag",
    "invalid_missing_list",
    "invalid_parse_error",
    "invalid_wrong_length",
    "invalid_non_numeric",
    "missing",
)
INVALID_CLASSES: tuple[str, ...] = CLASSES[1:-1]

# Upstream eval/utils.py regexes (first match via re.search).
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_LIST_RE = re.compile(r"\[(.*?)\]", re.DOTALL)
_INLINE_ARITH_RE = re.compile(r"\d\s*[+\-*/]\s*\d[^,\]]*=")

# Task 3 prompt metadata regexes (verified on all 894 official Task 3 questions).
_HISTORY_RE = re.compile(r"^Over the past (\d+) hours\b")
_DATE_RE = re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})")
_PAST_NONE_RE = re.compile(r"During this time,\s+no significant events took place\.")
_PAST_SOME_RE = re.compile(r"During this time,\s+the following significant events took place:")
_FUTURE_NONE_RE = re.compile(r"In the next \d+ hours,\s+no significant events are scheduled\.")
_FUTURE_SOME_RE = re.compile(r"In the next \d+ hours,\s+the following events are scheduled:")

EVENT_GROUPS: tuple[str, ...] = ("both", "future_only", "past_only", "neither")
OVERLAP_CLUSTER_K = 24
PHASE_MIN_R_FIRST = 0.5
PHASE_MIN_R_MARGIN = 0.2
_BOOTSTRAP_CHUNK = 1000


class AnalysisError(ValueError):
    """Raised when a run cannot be analysed safely (bad provenance, config, or consistency)."""


@dataclass(frozen=True)
class UpstreamEval:
    """Result of mirroring upstream ``eval/get_score.py`` + ``eval/utils.py`` on one item."""

    cls: str
    is_valid: bool
    upstream_reward: float
    corrected_error: float
    pred_len: int | None
    gt_len: int
    pred_values: tuple[float, ...] | None
    raw_answer: str
    unclosed_think: bool = False
    inline_arithmetic: bool = False


@dataclass(frozen=True)
class Answer:
    """One official Task 3 question paired with its scored item and upstream classification."""

    question: Question
    item: ScoredItem | None
    eval: UpstreamEval
    domain: str
    history_hours: int | None
    horizon_hours: int
    event_presence: str
    gold_mean: float
    target_day: str | None = None
    history_values: tuple[float, ...] = ()
    gold_values: tuple[float, ...] = ()
    seasonal_naive_pred: tuple[float, ...] | None = None
    seasonal_naive_mae: float | None = None

    @property
    def cls(self) -> str:
        return self.eval.cls

    @property
    def horizon_label(self) -> str:
        return f"{self.horizon_hours}h"

    @property
    def history_horizon_label(self) -> str:
        hist = str(self.history_hours) if self.history_hours is not None else "?"
        return f"H{hist}->T{self.horizon_hours}"


@dataclass(frozen=True)
class LoadedRun:
    """One loaded model × split reproduction run (complete, incomplete, or pending)."""

    model: str
    split: str
    status: str
    run_settings: RunSettings | None
    answers: tuple[Answer, ...]
    official_sha256: str | None


def extract_history_hours(problem: str) -> int | None:
    """Return the stated historical window length in hours, or ``None`` if absent."""
    m = _HISTORY_RE.match(problem)
    return int(m.group(1)) if m else None


def extract_target_day(problem: str) -> str | None:
    """Return normalized ``YYYY-MM-DD`` target start date from the forecasting instruction."""
    lines = [ln.strip() for ln in problem.splitlines() if ln.strip()]
    if not lines:
        return None
    m = _DATE_RE.search(lines[-1])
    if not m:
        return None
    year, month, day = (int(g) for g in m.groups())
    return f"{year:04d}-{month:02d}-{day:02d}"


def extract_history_values(problem: str) -> tuple[float, ...]:
    """Extract the numerical historical series from ``problem`` via the shared parser."""
    parsed = parse_text(problem, choice=False)
    if not parsed.series:
        return ()
    return parsed.series[0].values


def seasonal_naive_forecast(history: Sequence[float], horizon: int) -> tuple[float, ...] | None:
    """Return the 24h seasonal-naive forecast ("same hours yesterday") for ``horizon`` <= 24.

    History ends at ``t0 - 1h`` and target covers ``t0 .. t0 + horizon - 1h``, so the same
    clock hours 24 hours earlier are ``history[-24 : len(history) - 24 + horizon]``:
    ``history[-24:-12]`` for 12h targets (12:00–23:00) and ``history[-24:]`` for 24h targets.
    """
    if horizon <= 0 or horizon > 24 or len(history) < 24:
        return None
    start = len(history) - 24
    return tuple(float(x) for x in history[start : start + horizon])


def pearson_r(a: Sequence[float], b: Sequence[float]) -> float:
    """Pearson correlation coefficient, returning ``0.0`` when either sequence has zero variance."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def is_half_day_phase_shifted(seq: Sequence[float], history: Sequence[float]) -> bool:
    """Check the OOD half-day phase-alignment rule: ``r_first > r_last + 0.2 and r_first > 0.5``."""
    if len(seq) != 24 or len(history) < 48:
        return False
    r_first = pearson_r(seq, history[:24])
    r_last = pearson_r(seq, history[-24:])
    return r_first > r_last + PHASE_MIN_R_MARGIN and r_first > PHASE_MIN_R_FIRST


def classify_event_presence(problem: str) -> str:
    """Classify Task 3 event presence into ``both``, ``future_only``, ``past_only``, ``neither``."""
    has_past = (
        False if _PAST_NONE_RE.search(problem) else True if _PAST_SOME_RE.search(problem) else None
    )
    has_future = (
        False
        if _FUTURE_NONE_RE.search(problem)
        else True
        if _FUTURE_SOME_RE.search(problem)
        else None
    )
    if has_past is None or has_future is None:
        return "unknown"
    if has_past and has_future:
        return "both"
    if has_future:
        return "future_only"
    if has_past:
        return "past_only"
    return "neither"


def evaluate_upstream(question: Question, item: ScoredItem | None) -> UpstreamEval:
    """Mirror upstream ``get_score.py`` + ``utils.py`` Task 3 scoring and classify failures."""
    gt = parse_series(question.response)
    gt_len = len(gt)
    penalty = stats.invalid_penalty(question.response)

    if item is None:
        return UpstreamEval(
            cls="missing",
            is_valid=False,
            upstream_reward=math.nan,
            corrected_error=penalty,
            pred_len=None,
            gt_len=gt_len,
            pred_values=None,
            raw_answer="",
        )

    pred_rat = item.pred_rat
    # Upstream get_score.py lines 72-74: exact "" or "null" gets reward 0.0 and is_valid=False.
    if stats.is_empty_output(pred_rat):
        return UpstreamEval(
            cls="invalid_empty",
            is_valid=False,
            upstream_reward=0.0,
            corrected_error=penalty,
            pred_len=None,
            gt_len=gt_len,
            pred_values=None,
            raw_answer="",
        )

    m_ans = _ANSWER_RE.search(pred_rat)
    if not m_ans:
        unclosed_think = "<think>" in pred_rat and "</think>" not in pred_rat
        return UpstreamEval(
            cls="invalid_missing_answer_tag",
            is_valid=False,
            upstream_reward=penalty,
            corrected_error=penalty,
            pred_len=None,
            gt_len=gt_len,
            pred_values=None,
            raw_answer="",
            unclosed_think=unclosed_think,
        )

    ans_text = m_ans.group(1).strip()
    m_list = _LIST_RE.search(ans_text)
    if not m_list:
        return UpstreamEval(
            cls="invalid_missing_list",
            is_valid=False,
            upstream_reward=penalty,
            corrected_error=penalty,
            pred_len=None,
            gt_len=gt_len,
            pred_values=None,
            raw_answer=ans_text,
        )

    raw_list = m_list.group(0).strip()
    try:
        parsed_val = ast.literal_eval(raw_list)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return UpstreamEval(
            cls="invalid_parse_error",
            is_valid=False,
            upstream_reward=penalty,
            corrected_error=penalty,
            pred_len=None,
            gt_len=gt_len,
            pred_values=None,
            raw_answer=ans_text,
            inline_arithmetic=bool(_INLINE_ARITH_RE.search(raw_list)),
        )

    pred_list = list(parsed_val) if isinstance(parsed_val, list | tuple) else [parsed_val]
    if len(pred_list) != gt_len or len(pred_list) == 0:
        return UpstreamEval(
            cls="invalid_wrong_length",
            is_valid=False,
            upstream_reward=penalty,
            corrected_error=penalty,
            pred_len=len(pred_list),
            gt_len=gt_len,
            pred_values=None,
            raw_answer=ans_text,
        )

    try:
        pred_floats = tuple(float(x) for x in pred_list)
    except (ValueError, TypeError, OverflowError):
        return UpstreamEval(
            cls="invalid_non_numeric",
            is_valid=False,
            upstream_reward=penalty,
            corrected_error=penalty,
            pred_len=len(pred_list),
            gt_len=gt_len,
            pred_values=None,
            raw_answer=ans_text,
        )

    mae = float(np.mean(np.abs(np.asarray(pred_floats) - np.asarray(gt))))
    return UpstreamEval(
        cls="valid",
        is_valid=True,
        upstream_reward=mae,
        corrected_error=mae,
        pred_len=len(pred_floats),
        gt_len=gt_len,
        pred_values=pred_floats,
        raw_answer=ans_text,
    )


def _check_config(cfg: ExperimentConfig) -> None:
    if cfg.inference.limit > 0:
        raise AnalysisError(
            f"smoke-test config (inference.limit={cfg.inference.limit}) cannot be used for "
            "Task 3 reproduction analysis"
        )
    if (
        cfg.data.benchmark != "timeomni"
        or cfg.data.sample != "full"
        or cfg.condition.extension != "reproduction"
        or cfg.condition.name != "original"
        or cfg.condition.level != "na"
    ):
        raise AnalysisError(
            "expected the full TimeOmni-1 E0 reproduction config "
            "(benchmark='timeomni', sample='full', extension='reproduction', "
            "condition='original', level='na')"
        )


def _check_summary(summary: TaskScore | None, items: Sequence[ScoredItem], run_dir: Path) -> None:
    """Verify ``scores.json``'s Task 3 summary agrees with its scored Task 3 items."""
    if summary is None:
        raise AnalysisError(
            f"{run_dir}: scores.json has no {TASK} summary, so its Task 3 result cannot be "
            "verified (--allow-missing covers missing answers, not a missing Task 3 section)"
        )
    n = len(items)
    valid = [x for x in items if x.is_valid]
    exp_sr = len(valid) / n if n else 0.0
    exp_valid = sum(x.reward for x in valid) / len(valid) if valid else 0.0
    exp_overall = sum(x.reward for x in items) / n if n else 0.0
    ok = (
        summary.total_samples == n
        and summary.valid_samples == len(valid)
        and math.isclose(summary.success_rate, exp_sr, abs_tol=1e-9)
        and math.isclose(summary.valid_score, exp_valid, rel_tol=1e-9, abs_tol=1e-9)
        and math.isclose(summary.overall_score, exp_overall, rel_tol=1e-9, abs_tol=1e-9)
    )
    if not ok:
        raise AnalysisError(
            f"{run_dir}: the {TASK} summary in scores.json disagrees with its items"
        )


def _build_answer(q: Question, item: ScoredItem | None, run_dir: Path) -> Answer:
    ev = evaluate_upstream(q, item)
    if item is not None:
        if ev.is_valid != item.is_valid:
            raise AnalysisError(
                f"{run_dir}: {q.question_id}: upstream validity mismatch "
                f"(expected {ev.is_valid}, got {item.is_valid})"
            )
        if not math.isclose(ev.upstream_reward, item.reward, rel_tol=1e-9, abs_tol=1e-9):
            raise AnalysisError(
                f"{run_dir}: {q.question_id}: upstream reward mismatch "
                f"(expected {ev.upstream_reward}, got {item.reward})"
            )
    history_vals = extract_history_values(q.problem)
    gold_vals = tuple(parse_series(q.response))
    sn_pred = seasonal_naive_forecast(history_vals, ev.gt_len)
    sn_mae = (
        float(np.mean(np.abs(np.asarray(sn_pred, dtype=float) - np.asarray(gold_vals))))
        if sn_pred is not None
        else None
    )
    return Answer(
        question=q,
        item=item,
        eval=ev,
        domain=q.domain or "(none)",
        history_hours=extract_history_hours(q.problem),
        horizon_hours=ev.gt_len,
        event_presence=classify_event_presence(q.problem),
        gold_mean=stats.invalid_penalty(q.response),
        target_day=extract_target_day(q.problem),
        history_values=history_vals,
        gold_values=gold_vals,
        seasonal_naive_pred=sn_pred,
        seasonal_naive_mae=sn_mae,
    )


def load_run(
    cfg: ExperimentConfig,
    run_dir: Path,
    *,
    model: str,
    split: str,
    allow_pending: bool = False,
    allow_missing: bool = False,
) -> LoadedRun:
    """Validate provenance, completeness, and upstream scoring for one E0 run."""
    scores_path = run_dir / SCORES_FILE
    if not scores_path.is_file():
        if allow_pending:
            return LoadedRun(model, split, "pending", None, (), None)
        raise AnalysisError(
            f"{scores_path} not found: score the run first (t3-score), "
            "or pass --allow-pending for an explicit partial report"
        )

    run = stats.read_run(scores_path)
    got = (
        run.benchmark,
        run.extension,
        run.condition,
        run.level,
        run.model,
        run.split,
        run.prefill,
    )
    expected_meta = ("timeomni", "reproduction", "original", "na", model, split, False)
    if got != expected_meta:
        raise AnalysisError(
            f"{run_dir}: run.json says benchmark/extension/condition/level/model/split/prefill = "
            f"{got}, expected {expected_meta}"
        )

    _, orig_sha, originals = stats.load_originals(cfg, run)
    if run.question_sha256 != orig_sha:
        raise AnalysisError(
            f"{run_dir}: run.json question_sha256 ({run.question_sha256[:12]}…) disagrees with "
            f"pinned official {split} file ({orig_sha[:12]}…)"
        )
    if run.n_questions != len(originals):
        raise AnalysisError(
            f"{run_dir}: run.json recorded {run.n_questions} questions, expected full official "
            f"{split} split ({len(originals)}); smoke-test or subset runs are not allowed"
        )

    summary, items = read_scores(scores_path)
    stats.check_against_originals(items, originals, side=str(run_dir), unchanged_problem=True)

    expected_qs = [q for q in originals.values() if q.task_type == TASK]
    if len(expected_qs) != OFFICIAL_N[split]:
        raise AnalysisError(
            f"{split}: {len(expected_qs)} official Task 3 questions, expected {OFFICIAL_N[split]}"
        )

    task_items = [x for x in items if x.task_type == TASK]
    _check_summary(summary.get(TASK), task_items, run_dir)

    by_id = {x.question_id: x for x in task_items}
    answers = tuple(_build_answer(q, by_id.get(q.question_id), run_dir) for q in expected_qs)

    n_missing = sum(a.cls == "missing" for a in answers)
    if n_missing and not allow_missing:
        raise AnalysisError(
            f"{run_dir}: {n_missing} of {len(expected_qs)} Task 3 questions have no scored answer "
            "(pass --allow-missing to mark this run incomplete and report them as missing)"
        )
    status = "complete" if n_missing == 0 else "incomplete"
    return LoadedRun(model, split, status, run, answers, orig_sha)


def summarise(
    answers: Sequence[Answer],
    *,
    bootstrap_samples: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute upstream-faithful and corrected Task 3 metrics for a slice of answers."""
    counts = Counter(a.cls for a in answers)
    n = len(answers)
    missing = counts["missing"]
    answered = [a for a in answers if a.cls != "missing"]
    valid = [a for a in answers if a.cls == "valid"]
    n_answered = len(answered)
    n_valid = len(valid)
    n_invalid = n_answered - n_valid

    valid_maes = np.array([a.eval.upstream_reward for a in valid], dtype=float)
    upstream_all = np.array([a.eval.upstream_reward for a in answered], dtype=float)
    corrected_answered = np.array([a.eval.corrected_error for a in answered], dtype=float)
    corrected_all = np.array([a.eval.corrected_error for a in answers], dtype=float)

    valid_mae: float | None = None
    valid_mae_ci: list[float] | None = None
    median_valid_mae: float | None = None
    p90_valid_mae: float | None = None
    if n_valid > 0:
        v_mean, v_lo, v_hi = stats.mean_ci(
            valid_maes, n=bootstrap_samples, level=ci_level, seed=seed
        )
        valid_mae = v_mean
        valid_mae_ci = [v_lo, v_hi]
        median_valid_mae = float(np.median(valid_maes))
        p90_valid_mae = float(np.quantile(valid_maes, 0.90))

    upstream_overall_mae: float | None = None
    corrected_overall_mae: float | None = None
    corrected_overall_mae_ci: list[float] | None = None
    empty_output_mae_shift: float | None = None
    if n_answered > 0:
        upstream_overall_mae = float(upstream_all.mean())
        c_mean, c_lo, c_hi = stats.mean_ci(
            corrected_answered, n=bootstrap_samples, level=ci_level, seed=seed
        )
        corrected_overall_mae = c_mean
        corrected_overall_mae_ci = [c_lo, c_hi]
        empty_output_mae_shift = corrected_overall_mae - upstream_overall_mae

    corrected_overall_mae_all = float(corrected_all.mean()) if n > 0 else None
    gold_mean = float(np.mean([a.gold_mean for a in answers])) if n > 0 else None
    success_rate = 100.0 * n_valid / n_answered if n_answered > 0 else None

    return {
        "n": n,
        "answered": n_answered,
        "valid": n_valid,
        "invalid": n_invalid,
        "missing": missing,
        **{cls: counts[cls] for cls in CLASSES},
        "success_rate": success_rate,
        "valid_mae": valid_mae,
        "valid_mae_ci": valid_mae_ci,
        "median_valid_mae": median_valid_mae,
        "p90_valid_mae": p90_valid_mae,
        "upstream_overall_mae": upstream_overall_mae,
        "corrected_overall_mae": corrected_overall_mae,
        "corrected_overall_mae_ci": corrected_overall_mae_ci,
        "corrected_overall_mae_all": corrected_overall_mae_all,
        "empty_output_mae_shift": empty_output_mae_shift,
        "gold_mean": gold_mean,
    }


def invalid_details(answers: Sequence[Answer]) -> dict[str, Any]:
    """Detailed invalid-answer diagnostics, including wrong-length sub-counts."""
    wrong_len = [a for a in answers if a.cls == "invalid_wrong_length"]
    too_short = sum(
        a.eval.pred_len is not None and a.eval.pred_len < a.eval.gt_len for a in wrong_len
    )
    too_long = sum(
        a.eval.pred_len is not None and a.eval.pred_len > a.eval.gt_len for a in wrong_len
    )
    off_by_one = sum(
        a.eval.pred_len is not None and abs(a.eval.pred_len - a.eval.gt_len) == 1 for a in wrong_len
    )
    pair_counts = Counter(
        (a.eval.pred_len, a.eval.gt_len) for a in wrong_len if a.eval.pred_len is not None
    )
    sorted_pairs = {
        f"{p_len} vs {g_len}": count
        for (p_len, g_len), count in sorted(
            pair_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )
    }
    unclosed_think = sum(
        a.cls == "invalid_missing_answer_tag" and a.eval.unclosed_think for a in answers
    )
    inline_arith = sum(a.cls == "invalid_parse_error" and a.eval.inline_arithmetic for a in answers)
    return {
        "wrong_length_total": len(wrong_len),
        "wrong_length_too_short": too_short,
        "wrong_length_too_long": too_long,
        "wrong_length_off_by_one": off_by_one,
        "wrong_length_pairs": sorted_pairs,
        "missing_tag_unclosed_think": unclosed_think,
        "parse_error_inline_arithmetic": inline_arith,
    }


def _group_key(a: Answer, by: str) -> str:
    if by == "domain":
        return a.domain
    if by == "horizon":
        return a.horizon_label
    if by == "history_horizon":
        return a.history_horizon_label
    if by == "event_presence":
        return a.event_presence
    raise ValueError(f"unknown breakdown key {by!r}")


def breakdown(
    answers: Sequence[Answer],
    by: str,
    *,
    bootstrap_samples: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute :func:`summarise` partitioned by domain, horizon, history→horizon, or events."""
    groups: dict[str, list[Answer]] = {}
    for a in answers:
        groups.setdefault(_group_key(a, by), []).append(a)
    if by == "event_presence":
        order = [g for g in EVENT_GROUPS if g in groups] + sorted(set(groups) - set(EVENT_GROUPS))
    else:
        order = sorted(groups)
    return {
        g: summarise(groups[g], bootstrap_samples=bootstrap_samples, ci_level=ci_level, seed=seed)
        for g in order
    }


def _rank(seed: int, *parts: str) -> str:
    return hashlib.sha256(":".join([str(seed), *parts]).encode("utf-8")).hexdigest()


def poor_sample(
    runs: Sequence[LoadedRun], *, k: int = 30, seed: int = 42, quantile: float = 0.75
) -> list[dict[str, Any]]:
    """Select about ``k`` poor valid forecasts **per model** deterministically across splits.

    Grouping by model ensures adding a second model (e.g., ``qwen2.5-7b-instruct``) never
    perturbs the previously sampled forecasts of ``timeomni-1-7b`` (15 ID + 15 OOD per model
    for ``k = 30``). Within each run, candidates are valid forecasts in the upper MAE tail
    (``MAE >= quantile`` of valid MAE for that run, falling back to all valid forecasts when
    fewer than the run's quota fall in the tail) ranked by
    ``sha256(f"{seed}:{model}:{split}:{question_id}")``.
    """
    active = sorted(
        (r for r in runs if r.status != "pending"),
        key=lambda r: (r.model, r.split),
    )
    if not active or k <= 0:
        return []
    by_model: dict[str, list[LoadedRun]] = defaultdict(list)
    for r in active:
        by_model[r.model].append(r)

    selected: list[dict[str, Any]] = []
    for model in sorted(by_model):
        model_runs = by_model[model]
        quotas = [k // len(model_runs) + (i < k % len(model_runs)) for i in range(len(model_runs))]
        for run, quota in zip(model_runs, quotas, strict=True):
            valid = [a for a in run.answers if a.cls == "valid"]
            if not valid or quota <= 0:
                continue
            threshold = float(np.quantile([a.eval.upstream_reward for a in valid], quantile))
            tail = [a for a in valid if a.eval.upstream_reward >= threshold]
            pool = tail if len(tail) >= quota else valid
            ranked = sorted(
                pool,
                key=lambda a: _rank(seed, run.model, run.split, a.question.question_id),
            )
            chosen = sorted(
                ranked[:quota],
                key=lambda a: (-a.eval.upstream_reward, a.question.question_id),
            )
            for a in chosen:
                pred_vals = a.eval.pred_values or ()
                pred_mean = float(np.mean(pred_vals)) if pred_vals else None
                selected.append(
                    {
                        "model": run.model,
                        "split": run.split,
                        "run_status": run.status,
                        "question_id": a.question.question_id,
                        "domain": a.domain,
                        "horizon": a.horizon_label,
                        "history_horizon": a.history_horizon_label,
                        "event_presence": a.event_presence,
                        "mae": a.eval.upstream_reward,
                        "tail_threshold_mae": threshold,
                        "gold_mean": a.gold_mean,
                        "pred_mean": pred_mean,
                        "gold": a.question.response,
                        "predicted": a.eval.raw_answer,
                        "error_type": "",
                    }
                )
    return selected


def cluster_bootstrap_ci(
    values_by_cluster: Sequence[Sequence[float]],
    *,
    n: int = 10000,
    level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Question-weighted cluster bootstrap CI: ``(mean, low, high)``.

    Resamples ``C`` clusters with replacement ``n`` times and computes the pooled question-level
    mean ``sum(cluster_sums) / sum(cluster_sizes)`` on each draw so the estimand matches per-item
    MAE rather than an unweighted average of cluster means.
    """
    non_empty = [vs for vs in values_by_cluster if len(vs) > 0]
    if not non_empty:
        raise ValueError("no clusters to resample")
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    c_sums = np.array([float(np.sum(vs)) for vs in non_empty], dtype=float)
    c_lens = np.array([len(vs) for vs in non_empty], dtype=float)
    m = len(non_empty)
    rng = np.random.default_rng(seed)
    means = np.empty(n, dtype=float)
    for start in range(0, n, _BOOTSTRAP_CHUNK):
        k = min(_BOOTSTRAP_CHUNK, n - start)
        idx = rng.integers(0, m, size=(k, m))
        means[start : start + k] = c_sums[idx].sum(axis=1) / c_lens[idx].sum(axis=1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    point = float(c_sums.sum() / c_lens.sum())
    return point, float(lo), float(hi)


def assign_clusters(
    answers: Sequence[Answer],
    split: str,
    *,
    overlap_k: int = OVERLAP_CLUSTER_K,
) -> list[list[int]]:
    """Group dependent Task 3 answers into deterministic clusters (indices into ``answers``).

    * ``id``: groups sharing the same target calendar date (``YYYY-MM-DD``; 43 target days on the
      official ID split). Falls back to ``question_id`` if a synthetic prompt has no date.
    * ``ood``: connected components sharing any contiguous ``overlap_k``-value window across the
      combined ``history + gold`` hourly sequence (94 groups on the 400 valid OOD forecasts; 82 on
      all 476 official OOD forecasts).
    """
    if not answers:
        return []
    if split == "id":
        by_day: dict[str, list[int]] = defaultdict(list)
        for i, a in enumerate(answers):
            key = a.target_day if a.target_day is not None else a.question.question_id
            by_day[key].append(i)
        return [by_day[k] for k in sorted(by_day)]

    n = len(answers)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(u: int, v: int) -> None:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[rv] = ru

    seen: dict[tuple[float, ...], int] = {}
    for i, a in enumerate(answers):
        traj = a.history_values + a.gold_values
        if len(traj) < overlap_k:
            continue
        for j in range(len(traj) - overlap_k + 1):
            gram = traj[j : j + overlap_k]
            prev = seen.get(gram)
            if prev is not None:
                _union(i, prev)
            else:
                seen[gram] = i

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[_find(i)].append(i)
    return sorted(
        groups.values(),
        key=lambda grp: min(answers[i].question.question_id for i in grp),
    )


def _width_ratio(
    cluster_ci: Sequence[float] | None, item_ci: Sequence[float] | None
) -> float | None:
    if cluster_ci is None or item_ci is None:
        return None
    item_w = item_ci[1] - item_ci[0]
    if item_w <= 0.0:
        return None
    return (cluster_ci[1] - cluster_ci[0]) / item_w


def clustered_uncertainty(
    answers: Sequence[Answer],
    *,
    split: str,
    summary: dict[str, Any],
    bootstrap_samples: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute clustered bootstrap CIs alongside preserved item-level CIs."""
    rule = (
        "target calendar day (YYYY-MM-DD)"
        if split == "id"
        else f"shared {OVERLAP_CLUSTER_K}-consecutive-value window (history + gold)"
    )
    valid = [a for a in answers if a.cls == "valid"]
    answered = [a for a in answers if a.cls != "missing"]

    valid_clusters = assign_clusters(valid, split)
    answered_clusters = assign_clusters(answered, split)

    valid_cl_ci: list[float] | None = None
    if valid_clusters:
        _, vlo, vhi = cluster_bootstrap_ci(
            [[valid[i].eval.upstream_reward for i in g] for g in valid_clusters],
            n=bootstrap_samples,
            level=ci_level,
            seed=seed,
        )
        valid_cl_ci = [vlo, vhi]

    overall_cl_ci: list[float] | None = None
    if answered_clusters:
        _, olo, ohi = cluster_bootstrap_ci(
            [[answered[i].eval.corrected_error for i in g] for g in answered_clusters],
            n=bootstrap_samples,
            level=ci_level,
            seed=seed,
        )
        overall_cl_ci = [olo, ohi]

    return {
        "cluster_rule": rule,
        "n_clusters_valid": len(valid_clusters),
        "n_clusters_answered": len(answered_clusters),
        "valid_mae_item_ci": summary["valid_mae_ci"],
        "valid_mae_cluster_ci": valid_cl_ci,
        "valid_ci_width_ratio": _width_ratio(valid_cl_ci, summary["valid_mae_ci"]),
        "corrected_overall_mae_item_ci": summary["corrected_overall_mae_ci"],
        "corrected_overall_mae_cluster_ci": overall_cl_ci,
        "overall_ci_width_ratio": _width_ratio(overall_cl_ci, summary["corrected_overall_mae_ci"]),
    }


def _baseline_slice(
    subset: Sequence[Answer],
    *,
    split: str,
    use_corrected: bool,
    bootstrap_samples: int,
    ci_level: float,
    seed: int,
) -> dict[str, Any]:
    if not subset:
        return {
            "n": 0,
            "n_clusters": 0,
            "model_mae": None,
            "baseline_mae": None,
            "baseline_item_ci": None,
            "baseline_cluster_ci": None,
            "diff_mae": None,
            "diff_item_ci": None,
            "diff_cluster_ci": None,
            "model_wins": 0,
            "ties": 0,
            "baseline_wins": 0,
            "model_win_rate_pct": None,
            "tie_rate_pct": None,
            "baseline_win_rate_pct": None,
            "mean_pearson_model": None,
            "mean_pearson_baseline": None,
        }

    m_vals = np.array(
        [a.eval.corrected_error if use_corrected else a.eval.upstream_reward for a in subset],
        dtype=float,
    )
    b_vals = np.array([float(a.seasonal_naive_mae or 0.0) for a in subset], dtype=float)
    diffs = m_vals - b_vals

    b_mean, b_lo, b_hi = stats.mean_ci(b_vals, n=bootstrap_samples, level=ci_level, seed=seed)
    d_mean, d_lo, d_hi = stats.mean_ci(diffs, n=bootstrap_samples, level=ci_level, seed=seed)

    clusters = assign_clusters(subset, split)
    _, bc_lo, bc_hi = cluster_bootstrap_ci(
        [[float(b_vals[i]) for i in g] for g in clusters],
        n=bootstrap_samples,
        level=ci_level,
        seed=seed,
    )
    _, dc_lo, dc_hi = cluster_bootstrap_ci(
        [[float(diffs[i]) for i in g] for g in clusters],
        n=bootstrap_samples,
        level=ci_level,
        seed=seed,
    )

    ties = int(
        sum(
            math.isclose(float(m), float(b), rel_tol=1e-9, abs_tol=1e-9)
            for m, b in zip(m_vals, b_vals, strict=True)
        )
    )
    m_wins = int(
        sum(
            not math.isclose(float(m), float(b), rel_tol=1e-9, abs_tol=1e-9) and float(m) < float(b)
            for m, b in zip(m_vals, b_vals, strict=True)
        )
    )
    b_wins = int(len(subset) - m_wins - ties)

    mean_r_model: float | None = None
    mean_r_base: float | None = None
    if not use_corrected:
        mean_r_model = float(
            np.mean([pearson_r(a.eval.pred_values or (), a.gold_values) for a in subset])
        )
        mean_r_base = float(
            np.mean([pearson_r(a.seasonal_naive_pred or (), a.gold_values) for a in subset])
        )

    n = len(subset)
    return {
        "n": n,
        "n_clusters": len(clusters),
        "model_mae": float(m_vals.mean()),
        "baseline_mae": b_mean,
        "baseline_item_ci": [b_lo, b_hi],
        "baseline_cluster_ci": [bc_lo, bc_hi],
        "diff_mae": d_mean,
        "diff_item_ci": [d_lo, d_hi],
        "diff_cluster_ci": [dc_lo, dc_hi],
        "model_wins": m_wins,
        "ties": ties,
        "baseline_wins": b_wins,
        "model_win_rate_pct": 100.0 * m_wins / n,
        "tie_rate_pct": 100.0 * ties / n,
        "baseline_win_rate_pct": 100.0 * b_wins / n,
        "mean_pearson_model": mean_r_model,
        "mean_pearson_baseline": mean_r_base,
    }


def seasonal_naive_comparison(
    answers: Sequence[Answer],
    *,
    split: str,
    bootstrap_samples: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare the model against the 24h seasonal-naive baseline on identical question sets."""
    mutually_valid = [a for a in answers if a.cls == "valid" and a.seasonal_naive_mae is not None]
    all_answered = [a for a in answers if a.cls != "missing" and a.seasonal_naive_mae is not None]
    return {
        "mutually_valid": _baseline_slice(
            mutually_valid,
            split=split,
            use_corrected=False,
            bootstrap_samples=bootstrap_samples,
            ci_level=ci_level,
            seed=seed,
        ),
        "all_answered": _baseline_slice(
            all_answered,
            split=split,
            use_corrected=True,
            bootstrap_samples=bootstrap_samples,
            ci_level=ci_level,
            seed=seed,
        ),
    }


def phase_alignment_diagnostic(answers: Sequence[Answer]) -> dict[str, Any]:
    """Reproducible half-day phase-alignment diagnostic for 24h half-day-offset histories.

    Applies to valid forecasts where ``horizon == 24`` and ``len(history) >= 48`` with
    ``len(history) % 24 == 12`` (e.g., OOD ``H60->T24`` where ``history[:24]`` starts at 12:00
    and ``history[-24:]`` starts at 00:00). Flags sequences satisfying
    ``r_first > r_last + 0.2 and r_first > 0.5`` for both model predictions and gold targets.
    """
    eligible = [
        a
        for a in answers
        if a.cls == "valid"
        and a.horizon_hours == 24
        and len(a.history_values) >= 48
        and len(a.history_values) % 24 == 12
    ]
    n = len(eligible)
    criterion = f"r_first > r_last + {PHASE_MIN_R_MARGIN} and r_first > {PHASE_MIN_R_FIRST}"
    if n == 0:
        return {
            "applicable": False,
            "criterion": criterion,
            "n_evaluated": 0,
            "model_flagged": 0,
            "model_flagged_pct": None,
            "gold_flagged": 0,
            "gold_flagged_pct": None,
            "mean_r_model_vs_gold": None,
            "mean_r_sn24_vs_gold": None,
        }
    model_flagged = sum(
        is_half_day_phase_shifted(a.eval.pred_values or (), a.history_values) for a in eligible
    )
    gold_flagged = sum(is_half_day_phase_shifted(a.gold_values, a.history_values) for a in eligible)
    mean_r_model = float(
        np.mean([pearson_r(a.eval.pred_values or (), a.gold_values) for a in eligible])
    )
    mean_r_sn24 = float(
        np.mean([pearson_r(a.seasonal_naive_pred or (), a.gold_values) for a in eligible])
    )
    return {
        "applicable": True,
        "criterion": criterion,
        "n_evaluated": n,
        "model_flagged": model_flagged,
        "model_flagged_pct": 100.0 * model_flagged / n,
        "gold_flagged": gold_flagged,
        "gold_flagged_pct": 100.0 * gold_flagged / n,
        "mean_r_model_vs_gold": mean_r_model,
        "mean_r_sn24_vs_gold": mean_r_sn24,
    }


def _paired_slice(
    pairs: Sequence[tuple[Answer, Answer]],
    *,
    split: str,
    use_corrected: bool,
    bootstrap_samples: int,
    ci_level: float,
    seed: int,
) -> dict[str, Any]:
    """Paired MAE comparison for ``(model_a, model_b)`` on identical questions (``a − b``)."""
    if not pairs:
        return {
            "n": 0,
            "n_clusters": 0,
            "timeomni_mae": None,
            "qwen_mae": None,
            "diff_mae": None,
            "diff_item_ci": None,
            "diff_cluster_ci": None,
            "timeomni_wins": 0,
            "ties": 0,
            "qwen_wins": 0,
            "timeomni_win_rate_pct": None,
            "tie_rate_pct": None,
            "qwen_win_rate_pct": None,
            "mean_pearson_timeomni": None,
            "mean_pearson_qwen": None,
        }

    a_vals = np.array(
        [a.eval.corrected_error if use_corrected else a.eval.upstream_reward for a, _ in pairs],
        dtype=float,
    )
    b_vals = np.array(
        [b.eval.corrected_error if use_corrected else b.eval.upstream_reward for _, b in pairs],
        dtype=float,
    )
    diffs = a_vals - b_vals
    d_mean, d_lo, d_hi = stats.mean_ci(diffs, n=bootstrap_samples, level=ci_level, seed=seed)
    clusters = assign_clusters([a for a, _ in pairs], split)
    _, dc_lo, dc_hi = cluster_bootstrap_ci(
        [[float(diffs[i]) for i in g] for g in clusters],
        n=bootstrap_samples,
        level=ci_level,
        seed=seed,
    )

    ties = int(
        sum(
            math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-9)
            for x, y in zip(a_vals, b_vals, strict=True)
        )
    )
    a_wins = int(
        sum(
            not math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-9) and float(x) < float(y)
            for x, y in zip(a_vals, b_vals, strict=True)
        )
    )
    b_wins = int(len(pairs) - a_wins - ties)

    mean_r_a: float | None = None
    mean_r_b: float | None = None
    if not use_corrected:
        mean_r_a = float(
            np.mean([pearson_r(a.eval.pred_values or (), a.gold_values) for a, _ in pairs])
        )
        mean_r_b = float(
            np.mean([pearson_r(b.eval.pred_values or (), b.gold_values) for _, b in pairs])
        )

    n = len(pairs)
    return {
        "n": n,
        "n_clusters": len(clusters),
        "timeomni_mae": float(a_vals.mean()),
        "qwen_mae": float(b_vals.mean()),
        "diff_mae": d_mean,
        "diff_item_ci": [d_lo, d_hi],
        "diff_cluster_ci": [dc_lo, dc_hi],
        "timeomni_wins": a_wins,
        "ties": ties,
        "qwen_wins": b_wins,
        "timeomni_win_rate_pct": 100.0 * a_wins / n,
        "tie_rate_pct": 100.0 * ties / n,
        "qwen_win_rate_pct": 100.0 * b_wins / n,
        "mean_pearson_timeomni": mean_r_a,
        "mean_pearson_qwen": mean_r_b,
    }


def cross_model_comparison(
    runs: Sequence[LoadedRun],
    *,
    bootstrap_samples: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Paired ``TimeOmni-1-7B`` vs ``Qwen2.5-7B-Instruct`` comparison per split.

    Matches identical ``question_id``s and verifies equal gold ``response``s. Reports both
    the full common answered set (corrected overall MAE) and the mutually valid intersection,
    plus validity overlap / McNemar test, model-specific valid-subset selection checks, and
    any inference batch-size mismatch between the two runs.
    """
    by_key = {(r.model, r.split): r for r in runs if r.status != "pending"}
    out: dict[str, dict[str, Any]] = {}
    for split in ("id", "ood"):
        r_to = by_key.get(("timeomni-1-7b", split))
        r_qw = by_key.get(("qwen2.5-7b-instruct", split))
        if r_to is None or r_qw is None:
            continue

        to_map = {a.question.question_id: a for a in r_to.answers if a.cls != "missing"}
        qw_map = {a.question.question_id: a for a in r_qw.answers if a.cls != "missing"}
        common_ids = sorted(set(to_map) & set(qw_map))
        pairs: list[tuple[Answer, Answer]] = []
        for qid in common_ids:
            a, b = to_map[qid], qw_map[qid]
            if a.question.response != b.question.response:
                raise AnalysisError(
                    f"cross-model pairing ({split}, {qid}): gold response differs between models"
                )
            pairs.append((a, b))

        to_v = np.array([a.cls == "valid" for a, _ in pairs], dtype=bool)
        qw_v = np.array([b.cls == "valid" for _, b in pairs], dtype=bool)
        both_valid = [(a, b) for a, b in pairs if a.cls == "valid" and b.cls == "valid"]
        to_only = [a for a, b in pairs if a.cls == "valid" and b.cls != "valid"]
        qw_only = [b for a, b in pairs if a.cls != "valid" and b.cls == "valid"]
        neither = sum(a.cls != "valid" and b.cls != "valid" for a, b in pairs)

        _, _, mcnemar_p = stats.mcnemar(qw_v, to_v) if pairs else (0, 0, 1.0)
        n_common = len(pairs)
        sr_to = 100.0 * float(to_v.mean()) if n_common else None
        sr_qw = 100.0 * float(qw_v.mean()) if n_common else None
        delta_sr_pp = (sr_to - sr_qw) if sr_to is not None and sr_qw is not None else None

        def _mean_sn(xs: Sequence[Answer]) -> float | None:
            vals = [x.seasonal_naive_mae for x in xs if x.seasonal_naive_mae is not None]
            return float(np.mean(vals)) if vals else None

        bs_to = r_to.run_settings.inference.get("batch_size") if r_to.run_settings else None
        bs_qw = r_qw.run_settings.inference.get("batch_size") if r_qw.run_settings else None

        out[split] = {
            "split": split,
            "n_common": n_common,
            "both_valid": len(both_valid),
            "timeomni_only_valid": len(to_only),
            "qwen_only_valid": len(qw_only),
            "neither_valid": neither,
            "timeomni_sr_pct": sr_to,
            "qwen_sr_pct": sr_qw,
            "delta_sr_pp": delta_sr_pp,
            "validity_mcnemar_p": mcnemar_p,
            "batch_sizes": {"timeomni-1-7b": bs_to, "qwen2.5-7b-instruct": bs_qw},
            "batch_size_mismatch": bs_to is not None and bs_qw is not None and bs_to != bs_qw,
            "full_common": _paired_slice(
                pairs,
                split=split,
                use_corrected=True,
                bootstrap_samples=bootstrap_samples,
                ci_level=ci_level,
                seed=seed,
            ),
            "mutually_valid": _paired_slice(
                both_valid,
                split=split,
                use_corrected=False,
                bootstrap_samples=bootstrap_samples,
                ci_level=ci_level,
                seed=seed,
            ),
            "selection_check": {
                "timeomni_valid_on_both": (
                    float(np.mean([a.eval.upstream_reward for a, _ in both_valid]))
                    if both_valid
                    else None
                ),
                "timeomni_valid_on_to_only": (
                    float(np.mean([a.eval.upstream_reward for a in to_only])) if to_only else None
                ),
                "qwen_valid_on_both": (
                    float(np.mean([b.eval.upstream_reward for _, b in both_valid]))
                    if both_valid
                    else None
                ),
                "qwen_valid_on_qw_only": (
                    float(np.mean([b.eval.upstream_reward for b in qw_only])) if qw_only else None
                ),
                "sn24_on_timeomni_valid": _mean_sn([a for a, _ in pairs if a.cls == "valid"]),
                "sn24_on_qwen_valid": _mean_sn([b for _, b in pairs if b.cls == "valid"]),
                "sn24_on_both_valid": _mean_sn([a for a, _ in both_valid]),
            },
        }
    return out


def _build_run_record(
    run: LoadedRun, *, bootstrap_samples: int, ci_level: float, seed: int
) -> dict[str, Any]:
    official_mae, official_sr = OFFICIAL[(run.model, run.split)]
    base: dict[str, Any] = {
        "model": run.model,
        "split": run.split,
        "status": run.status,
        "official_mae": official_mae,
        "official_success_rate": official_sr,
        "official_n": OFFICIAL_N[run.split],
    }
    if run.status == "pending":
        return {
            **base,
            "official_comparison_eligible": False,
            "delta_mae": None,
            "delta_success_rate_pp": None,
            "summary": None,
            "clustered_ci": None,
            "seasonal_naive": None,
            "phase_alignment": None,
            "invalid_details": None,
            "by_domain": {},
            "by_horizon": {},
            "by_history_horizon": {},
            "by_event_presence": {},
        }

    s = summarise(run.answers, bootstrap_samples=bootstrap_samples, ci_level=ci_level, seed=seed)
    eligible = run.status == "complete"
    delta_mae = s["valid_mae"] - official_mae if eligible and s["valid_mae"] is not None else None
    delta_sr_pp = (
        s["success_rate"] - official_sr if eligible and s["success_rate"] is not None else None
    )
    return {
        **base,
        "official_comparison_eligible": eligible,
        "delta_mae": delta_mae,
        "delta_success_rate_pp": delta_sr_pp,
        "official_sha256": run.official_sha256,
        "max_model_len": (
            run.run_settings.inference.get("max_model_len") if run.run_settings else None
        ),
        "batch_size": (run.run_settings.inference.get("batch_size") if run.run_settings else None),
        "runtime_min": run.run_settings.runtime_min if run.run_settings else None,
        "summary": s,
        "clustered_ci": clustered_uncertainty(
            run.answers,
            split=run.split,
            summary=s,
            bootstrap_samples=bootstrap_samples,
            ci_level=ci_level,
            seed=seed,
        ),
        "seasonal_naive": seasonal_naive_comparison(
            run.answers,
            split=run.split,
            bootstrap_samples=bootstrap_samples,
            ci_level=ci_level,
            seed=seed,
        ),
        "phase_alignment": phase_alignment_diagnostic(run.answers),
        "invalid_details": invalid_details(run.answers),
        "by_domain": breakdown(
            run.answers, "domain", bootstrap_samples=bootstrap_samples, ci_level=ci_level, seed=seed
        ),
        "by_horizon": breakdown(
            run.answers,
            "horizon",
            bootstrap_samples=bootstrap_samples,
            ci_level=ci_level,
            seed=seed,
        ),
        "by_history_horizon": breakdown(
            run.answers,
            "history_horizon",
            bootstrap_samples=bootstrap_samples,
            ci_level=ci_level,
            seed=seed,
        ),
        "by_event_presence": breakdown(
            run.answers,
            "event_presence",
            bootstrap_samples=bootstrap_samples,
            ci_level=ci_level,
            seed=seed,
        ),
    }


def compute_analysis(
    cfg: ExperimentConfig,
    *,
    allow_pending: bool = False,
    allow_missing: bool = False,
    k: int = 30,
) -> dict[str, Any]:
    """Load, validate, and compute the structured Task 3 reproduction analysis dictionary."""
    _check_config(cfg)
    loaded: list[LoadedRun] = []
    for model in cfg.model.names:
        for split in cfg.data.splits:
            loaded.append(
                load_run(
                    cfg,
                    run_path(cfg, split, model),
                    model=model,
                    split=split,
                    allow_pending=allow_pending,
                    allow_missing=allow_missing,
                )
            )

    configured_keys = {(r.model, r.split) for r in loaded}
    pending_runs = [f"{r.model}/{r.split}" for r in loaded if r.status == "pending"]
    incomplete_runs = [f"{r.model}/{r.split}" for r in loaded if r.status == "incomplete"]
    unconfigured_runs = [f"{m}/{s}" for m, s in CANONICAL_E0_RUNS if (m, s) not in configured_keys]
    is_final = not (pending_runs or incomplete_runs or unconfigured_runs)

    b_samples = cfg.stats.bootstrap_samples
    ci_level = cfg.stats.ci_level
    seed = cfg.experiment.seed

    return {
        "task": TASK,
        "report_status": "complete" if is_final else "partial",
        "is_final": is_final,
        "pending_runs": pending_runs,
        "incomplete_runs": incomplete_runs,
        "unconfigured_runs": unconfigured_runs,
        "bootstrap_samples": b_samples,
        "ci_level": ci_level,
        "seed": seed,
        "runs": {
            f"{r.model}/{r.split}": _build_run_record(
                r, bootstrap_samples=b_samples, ci_level=ci_level, seed=seed
            )
            for r in loaded
        },
        "cross_model": cross_model_comparison(
            loaded, bootstrap_samples=b_samples, ci_level=ci_level, seed=seed
        ),
        "poor_sample": poor_sample(loaded, k=k, seed=seed),
    }


def analyse(
    cfg: ExperimentConfig,
    *,
    out: Path,
    tables_out: Path | None = None,
    allow_pending: bool = False,
    allow_missing: bool = False,
    k: int = 30,
) -> Path:
    """Run Task 3 reproduction analysis and write report artifacts (never modifies results CSV)."""
    result = compute_analysis(cfg, allow_pending=allow_pending, allow_missing=allow_missing, k=k)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / "task3_analysis.json", json.dumps(result, indent=2) + "\n")
    report_path = out / "task3_analysis.md"
    atomic_write(report_path, render(result, include_raw=True))
    if tables_out is not None:
        atomic_write(tables_out, render(result, include_raw=False))
    return report_path


def _fmt(v: float | None, digits: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _signed(v: float | None, digits: int = 2) -> str:
    return "–" if v is None else f"{v:+.{digits}f}"


def _ci_str(ci: Sequence[float] | None, digits: int = 2) -> str:
    if ci is None:
        return "n/a"
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def _cell(text: str) -> str:
    """Escape model text so it cannot break a Markdown table row."""
    cleaned = re.sub(r"\s*[\r\n]+\s*", " ", text)
    return cleaned.replace("`", "'").replace("|", "\\|")


def _status_banner(result: dict[str, Any]) -> str:
    if result["is_final"]:
        return (
            "**Status: COMPLETE** — all four canonical E0 reproduction runs "
            "(TimeOmni-1-7B and Qwen2.5-7B-Instruct, ID and OOD) are verified and complete."
        )
    parts = []
    if result["pending_runs"]:
        parts.append("pending runs: " + ", ".join(f"`{r}`" for r in result["pending_runs"]))
    if result["incomplete_runs"]:
        parts.append("incomplete runs: " + ", ".join(f"`{r}`" for r in result["incomplete_runs"]))
    if result["unconfigured_runs"]:
        parts.append(
            "excluded from config: " + ", ".join(f"`{r}`" for r in result["unconfigured_runs"])
        )
    return (
        "**Status: PARTIAL (not final)** — "
        + "; ".join(parts)
        + ". Official comparison deltas are restricted to complete runs only."
    )


def render(result: dict[str, Any], *, include_raw: bool = False) -> str:
    """Render Markdown tables. ``include_raw=False`` guarantees zero raw prompts/outputs."""
    level_pct = round(100 * result["ci_level"])
    lines = [
        "# Task 3 · Event-Aware Forecasting: reproduction tables (P3-02)",
        "",
        _status_banner(result),
        "",
        (
            "Generated by `python -m timeomni_t3.erfaneh.task3_analysis`; do not edit by hand. "
            "Raw ID (taxi counts) and OOD (electricity load) MAEs are on different scales and "
            "are not directly comparable."
        ),
        "",
        "## 1. Published comparison (upstream-faithful, complete runs only)",
        "",
        (
            "`valid_mae` (lower is better) and `success_rate` (`valid / answered`, %) match "
            "upstream `get_score.py` and the paper's Table 1; `Δ SR (pp)` is the success-rate "
            "difference in percentage points (`ours − paper`). Incomplete or pending runs are "
            "excluded from official deltas."
        ),
        "",
        (
            "| run | status | n (official) | answered | valid | valid MAE | paper MAE | Δ MAE "
            "| success % | paper SR % | Δ SR (pp) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in result["runs"].items():
        if r["status"] == "pending":
            lines.append(
                f"| {name} | pending (not scored yet) | {r['official_n']} | – | – | – "
                f"| {r['official_mae']:.2f} | – | – | {r['official_success_rate']:.1f} | – |"
            )
            continue
        s = r["summary"]
        status_txt = (
            "complete"
            if r["official_comparison_eligible"]
            else f"incomplete ({s['answered']}/{s['n']})"
        )
        d_mae = _signed(r["delta_mae"], 2) if r["official_comparison_eligible"] else "excluded"
        d_sr = (
            _signed(r["delta_success_rate_pp"], 1)
            if r["official_comparison_eligible"]
            else "excluded"
        )
        lines.append(
            f"| {name} | {status_txt} | {s['n']} | {s['answered']} | {s['valid']} "
            f"| {_fmt(s['valid_mae'], 2)} | {r['official_mae']:.2f} | {d_mae} "
            f"| {_fmt(s['success_rate'], 1)} | {r['official_success_rate']:.1f} | {d_sr} |"
        )

    scored_runs = [(name, r) for name, r in result["runs"].items() if r["status"] != "pending"]
    if not scored_runs:
        return "\n".join(lines) + "\n"

    lines += [
        "",
        "## 2. Upstream-faithful vs corrected overall MAE",
        "",
        (
            "Upstream `get_score.py` assigns `reward = 0.0` (`is_valid = False`) to empty / "
            '`"null"` outputs, which artificially lowers `upstream_overall_mae`. '
            "`corrected_overall_mae` recomputes the all-zeros MAE penalty "
            "(`stats.invalid_penalty`) "
            f"for every invalid answer. Bootstrap CIs use {result['bootstrap_samples']:,} "
            f"resamples ({level_pct}% CI, seed {result['seed']})."
        ),
        "",
        (
            f"| run | valid MAE ({level_pct}% CI) | median / p90 valid MAE | gold mean "
            "| upstream overall MAE | empty outputs | empty MAE shift "
            f"| corrected overall MAE ({level_pct}% CI) | corrected overall (all official) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in scored_runs:
        s = r["summary"]
        med_p90 = f"{_fmt(s['median_valid_mae'], 2)} / {_fmt(s['p90_valid_mae'], 2)}"
        lines.append(
            f"| {name} | {_fmt(s['valid_mae'], 2)} {_ci_str(s['valid_mae_ci'], 2)} | {med_p90} "
            f"| {_fmt(s['gold_mean'], 2)} | {_fmt(s['upstream_overall_mae'], 2)} "
            f"| {s['invalid_empty']} | {_signed(s['empty_output_mae_shift'], 2)} "
            f"| {_fmt(s['corrected_overall_mae'], 2)} {_ci_str(s['corrected_overall_mae_ci'], 2)} "
            f"| {_fmt(s['corrected_overall_mae_all'], 2)} |"
        )

    lines += [
        "",
        f"### 2b. Item-level vs clustered bootstrap {level_pct}% CIs",
        "",
        (
            "Question-weighted cluster bootstrap resamples dependent groups with replacement "
            "(ID: target calendar day; OOD: connected components sharing 24 consecutive values "
            "across `history + gold`). Item-level CIs are preserved alongside clustered CIs."
        ),
        "",
        (
            f"| run | cluster rule | valid clusters | valid item {level_pct}% CI "
            f"| valid cluster {level_pct}% CI | width ratio "
            f"| overall clusters | overall item {level_pct}% CI "
            f"| overall cluster {level_pct}% CI | width ratio |"
        ),
        "|---|---|---:|---|---|---:|---:|---|---|---:|",
    ]
    for name, r in scored_runs:
        cl = r.get("clustered_ci")
        if not cl:
            continue
        vr = (
            f"{cl['valid_ci_width_ratio']:.2f}×"
            if cl["valid_ci_width_ratio"] is not None
            else "n/a"
        )
        or_ = (
            f"{cl['overall_ci_width_ratio']:.2f}×"
            if cl["overall_ci_width_ratio"] is not None
            else "n/a"
        )
        lines.append(
            f"| {name} | {cl['cluster_rule']} | {cl['n_clusters_valid']} "
            f"| {_ci_str(cl['valid_mae_item_ci'], 2)} | {_ci_str(cl['valid_mae_cluster_ci'], 2)} "
            f"| {vr} | {cl['n_clusters_answered']} "
            f"| {_ci_str(cl['corrected_overall_mae_item_ci'], 2)} "
            f"| {_ci_str(cl['corrected_overall_mae_cluster_ci'], 2)} | {or_} |"
        )

    lines += [
        "",
        '## 3. 24-hour seasonal-naive ("same hours yesterday") baseline comparison',
        "",
        (
            "Baseline predicts the same clock hours 24 hours earlier using only the question's "
            "historical series (`hist[-24:-12]` for 12h targets; `hist[-24:]` for 24h targets). "
            "`Δ MAE = model − baseline` (positive favors the baseline). Shown separately for "
            "mutually valid questions and all answered questions (invalid model answers use the "
            "all-zeros penalty)."
        ),
        "",
        (
            f"| run | subset | n | clusters | model MAE | baseline MAE "
            f"| Δ MAE (model − base) | item {level_pct}% CI | cluster {level_pct}% CI "
            "| model wins % | ties % | base wins % | mean r (model / base) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for name, r in scored_runs:
        sn = r.get("seasonal_naive")
        if not sn:
            continue
        for key, label in (("mutually_valid", "mutually valid"), ("all_answered", "all answered")):
            sl = sn[key]
            r_txt = (
                f"{sl['mean_pearson_model']:.2f} / {sl['mean_pearson_baseline']:.2f}"
                if sl["mean_pearson_model"] is not None and sl["mean_pearson_baseline"] is not None
                else "–"
            )
            lines.append(
                f"| {name} | {label} | {sl['n']} | {sl['n_clusters']} "
                f"| {_fmt(sl['model_mae'], 2)} | {_fmt(sl['baseline_mae'], 2)} "
                f"| {_signed(sl['diff_mae'], 2)} | {_ci_str(sl['diff_item_ci'], 2)} "
                f"| {_ci_str(sl['diff_cluster_ci'], 2)} | {_fmt(sl['model_win_rate_pct'], 1)} "
                f"| {_fmt(sl['tie_rate_pct'], 1)} | {_fmt(sl['baseline_win_rate_pct'], 1)} "
                f"| {r_txt} |"
            )

    cross_model = result.get("cross_model") or {}
    if cross_model:
        lines += [
            "",
            "## 4. Paired cross-model comparison (`TimeOmni-1-7B` vs `Qwen2.5-7B-Instruct`)",
            "",
            (
                "Paired on identical `question_id`s with verified identical gold answers. "
                "`Δ MAE = TimeOmni − Qwen` (negative favors `TimeOmni-1-7B`). Shown separately "
                "for the full common answered set (corrected overall MAE) and the mutually valid "
                "intersection. Note: ID runs used different batch sizes (`TimeOmni` 8 vs `Qwen` "
                "32); OOD used batch size 32 for both."
            ),
            "",
            (
                f"| split | subset | n | clusters | TimeOmni MAE | Qwen MAE "
                f"| Δ MAE (TO − QW) | item {level_pct}% CI | cluster {level_pct}% CI "
                "| TO wins % | ties % | QW wins % | mean r (TO / QW) |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|",
        ]
        for split, cm in cross_model.items():
            for key, label in (
                ("mutually_valid", "mutually valid"),
                ("full_common", "full common (overall)"),
            ):
                sl = cm[key]
                r_txt = (
                    f"{sl['mean_pearson_timeomni']:.2f} / {sl['mean_pearson_qwen']:.2f}"
                    if sl["mean_pearson_timeomni"] is not None
                    and sl["mean_pearson_qwen"] is not None
                    else "–"
                )
                lines.append(
                    f"| {split.upper()} | {label} | {sl['n']} | {sl['n_clusters']} "
                    f"| {_fmt(sl['timeomni_mae'], 2)} | {_fmt(sl['qwen_mae'], 2)} "
                    f"| {_signed(sl['diff_mae'], 2)} | {_ci_str(sl['diff_item_ci'], 2)} "
                    f"| {_ci_str(sl['diff_cluster_ci'], 2)} "
                    f"| {_fmt(sl['timeomni_win_rate_pct'], 1)} | {_fmt(sl['tie_rate_pct'], 1)} "
                    f"| {_fmt(sl['qwen_win_rate_pct'], 1)} | {r_txt} |"
                )
        lines += [
            "",
            "### 4b. Validity overlap & model-specific valid-subset check",
            "",
            (
                "| split | both valid | TO-only valid | QW-only valid | neither | Δ SR (pp) "
                "| McNemar p | TO MAE (both / TO-only) | QW MAE (both / QW-only) "
                "| 24h naive MAE (TO-valid / QW-valid / both) | batch sizes (TO / QW) |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|",
        ]
        for split, cm in cross_model.items():
            sc = cm["selection_check"]
            bs = cm["batch_sizes"]
            p_str = (
                f"{cm['validity_mcnemar_p']:.2e}"
                if cm["validity_mcnemar_p"] < 1e-4
                else f"{cm['validity_mcnemar_p']:.4f}"
            )
            to_pair = (
                f"{_fmt(sc['timeomni_valid_on_both'], 2)} / "
                f"{_fmt(sc['timeomni_valid_on_to_only'], 2)}"
            )
            qw_pair = (
                f"{_fmt(sc['qwen_valid_on_both'], 2)} / {_fmt(sc['qwen_valid_on_qw_only'], 2)}"
            )
            sn_triple = (
                f"{_fmt(sc['sn24_on_timeomni_valid'], 2)} / "
                f"{_fmt(sc['sn24_on_qwen_valid'], 2)} / "
                f"{_fmt(sc['sn24_on_both_valid'], 2)}"
            )
            lines.append(
                f"| {split.upper()} | {cm['both_valid']} | {cm['timeomni_only_valid']} "
                f"| {cm['qwen_only_valid']} | {cm['neither_valid']} "
                f"| {_signed(cm['delta_sr_pp'], 1)} | {p_str} "
                f"| {to_pair} | {qw_pair} | {sn_triple} "
                f"| {bs['timeomni-1-7b']} / {bs['qwen2.5-7b-instruct']} |"
            )

    phase_rows = [
        (name, r["phase_alignment"])
        for name, r in scored_runs
        if r.get("phase_alignment") and r["phase_alignment"]["applicable"]
    ]
    if phase_rows:
        lines += [
            "",
            "## 5. OOD half-day phase-alignment diagnostic",
            "",
            (
                "Evaluated on valid 24h forecasts whose history is offset by 12 hours (`H = 60h`: "
                "`hist[:24]` starts at 12:00, `hist[-24:]` starts at 00:00). Flags sequences "
                "satisfying `r_first > r_last + 0.2 and r_first > 0.5` for both model predictions "
                "and gold targets (descriptive only, non-causal)."
            ),
            "",
            (
                "| run | valid evaluated | model flagged (%) | gold flagged (%) "
                "| mean r (model vs gold) | mean r (24h baseline vs gold) |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, pa in phase_rows:
            m_txt = f"{pa['model_flagged']} ({_fmt(pa['model_flagged_pct'], 1)}%)"
            g_txt = f"{pa['gold_flagged']} ({_fmt(pa['gold_flagged_pct'], 1)}%)"
            lines.append(
                f"| {name} | {pa['n_evaluated']} | {m_txt} | {g_txt} "
                f"| {_fmt(pa['mean_r_model_vs_gold'], 2)} "
                f"| {_fmt(pa['mean_r_sn24_vs_gold'], 2)} |"
            )

    lines += [
        "",
        "## 6. Invalid-answer classification",
        "",
        "Mutually exclusive partition of all non-valid official Task 3 questions.",
        "",
        (
            "| run | invalid total | empty | missing `<answer>` (unclosed `<think>`) "
            "| missing `[...]` | parse error (inline arith.) | wrong length "
            "(short / long / ±1) | non-numeric | missing |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in scored_runs:
        s = r["summary"]
        d = r["invalid_details"]
        wl_detail = (
            f"{s['invalid_wrong_length']} "
            f"({d['wrong_length_too_short']} / {d['wrong_length_too_long']} / "
            f"{d['wrong_length_off_by_one']})"
        )
        lines.append(
            f"| {name} | {s['invalid']} | {s['invalid_empty']} "
            f"| {s['invalid_missing_answer_tag']} ({d['missing_tag_unclosed_think']}) "
            f"| {s['invalid_missing_list']} "
            f"| {s['invalid_parse_error']} ({d['parse_error_inline_arithmetic']}) "
            f"| {wl_detail} | {s['invalid_non_numeric']} | {s['missing']} |"
        )

    lines += [
        "",
        "### Wrong-length breakdown (`predicted vs gold`)",
        "",
        "| run | length pairs (count) |",
        "|---|---|",
    ]
    for name, r in scored_runs:
        pairs = r["invalid_details"]["wrong_length_pairs"]
        desc = ", ".join(f"`{k}` ({v})" for k, v in pairs.items()) if pairs else "none"
        lines.append(f"| {name} | {desc} |")

    for key, title in (
        ("by_domain", "7. Breakdown by domain"),
        ("by_horizon", "8. Breakdown by forecast horizon"),
        ("by_history_horizon", "9. Breakdown by (history → horizon)"),
        ("by_event_presence", "10. Breakdown by event presence (past × future)"),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            (
                f"| run | group | n | valid | invalid | success % | valid MAE ({level_pct}% CI) "
                "| median MAE | corrected overall MAE | gold mean |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, r in scored_runs:
            for g, s in r[key].items():
                lines.append(
                    f"| {name} | `{g}` | {s['n']} | {s['valid']} | {s['invalid']} "
                    f"| {_fmt(s['success_rate'], 1)} "
                    f"| {_fmt(s['valid_mae'], 2)} {_ci_str(s['valid_mae_ci'], 2)} "
                    f"| {_fmt(s['median_valid_mae'], 2)} "
                    f"| {_fmt(s['corrected_overall_mae'], 2)} | {_fmt(s['gold_mean'], 2)} |"
                )

    lines += [
        "",
        f"## 11. Poor valid forecasts for qualitative analysis (seed {result['seed']})",
        "",
        (
            "Deterministic sample from the upper MAE quartile (top 25% of valid MAE per run), "
            "spread evenly across each model's splits (30 per model: 15 ID, 15 OOD) and ranked "
            "by SHA-256 of `seed:model:split:question_id`."
            + (
                " Full outputs and gold sequences are included here (gitignored)."
                if include_raw
                else " Counts, metrics, and question IDs only (no raw prompts or outputs)."
            )
        ),
        "",
    ]
    if include_raw:
        lines += [
            (
                "| run | question_id | domain | horizon | events | MAE | gold mean | pred mean "
                "| gold (trunc) | predicted (trunc) | error type |"
            ),
            "|---|---|---|---|---|---:|---:|---:|---|---|---|",
        ]
        for w in result["poor_sample"]:
            lines.append(
                f"| {w['model']}/{w['split']} | `{w['question_id']}` | `{w['domain']}` "
                f"| `{w['history_horizon']}` | `{w['event_presence']}` | {w['mae']:.2f} "
                f"| {w['gold_mean']:.2f} | {_fmt(w['pred_mean'], 2)} "
                f"| `{_cell(w['gold'][:48])}` | `{_cell(w['predicted'][:48])}` | |"
            )
    else:
        lines += [
            (
                "| run | question_id | domain | horizon | events | MAE | gold mean | pred mean "
                "| error type |"
            ),
            "|---|---|---|---|---|---:|---:|---:|---|",
        ]
        for w in result["poor_sample"]:
            lines.append(
                f"| {w['model']}/{w['split']} | `{w['question_id']}` | `{w['domain']}` "
                f"| `{w['history_horizon']}` | `{w['event_presence']}` | {w['mae']:.2f} "
                f"| {w['gold_mean']:.2f} | {_fmt(w['pred_mean'], 2)} | |"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P3-02 Task 3 reproduction analysis (Erfaneh).")
    ap.add_argument("--config", default="configs/e0_reproduction.yaml")
    ap.add_argument("--out", default=None, help="default: <run dir of the config>/task3_analysis")
    ap.add_argument(
        "--tables-out",
        default=None,
        help="optional data-safe Markdown tables output (counts, metrics, and IDs only)",
    )
    ap.add_argument(
        "--allow-pending",
        action="store_true",
        help="skip unscored runs and mark the report PARTIAL",
    )
    ap.add_argument(
        "--allow-missing",
        action="store_true",
        help="allow missing Task 3 answers inside an existing scored run (marks run incomplete)",
    )
    ap.add_argument("--n-poor", type=int, default=30)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
        path = analyse(
            cfg,
            out=Path(args.out) if args.out else cfg.run_dir / "task3_analysis",
            tables_out=Path(args.tables_out) if args.tables_out else None,
            allow_pending=args.allow_pending,
            allow_missing=args.allow_missing,
            k=args.n_poor,
        )
    except (AnalysisError, stats.PairingError, RecordError) as e:
        print(f"error: {e}")
        return 1
    print(f"wrote {path}")
    if args.tables_out:
        print(f"wrote {args.tables_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
