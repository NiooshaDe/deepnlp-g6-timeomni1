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
from collections import Counter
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
_PAST_NONE_RE = re.compile(r"During this time,\s+no significant events took place\.")
_PAST_SOME_RE = re.compile(r"During this time,\s+the following significant events took place:")
_FUTURE_NONE_RE = re.compile(r"In the next \d+ hours,\s+no significant events are scheduled\.")
_FUTURE_SOME_RE = re.compile(r"In the next \d+ hours,\s+the following events are scheduled:")

EVENT_GROUPS: tuple[str, ...] = ("both", "future_only", "past_only", "neither")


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
    return Answer(
        question=q,
        item=item,
        eval=ev,
        domain=q.domain or "(none)",
        history_hours=extract_history_hours(q.problem),
        horizon_hours=ev.gt_len,
        event_presence=classify_event_presence(q.problem),
        gold_mean=stats.invalid_penalty(q.response),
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
    """Select about ``k`` poor valid forecasts deterministically across available runs.

    Within each available run, candidates are valid forecasts in the upper MAE tail
    (``MAE >= quantile`` of valid MAE for that run, falling back to all valid forecasts when
    fewer than the run's quota fall in the tail). Candidates are ranked by
    ``sha256(f"{seed}:{model}:{split}:{question_id}")`` so selection is independent of input
    file order and reproducible across machines.
    """
    active = sorted(
        (r for r in runs if r.status != "pending"),
        key=lambda r: (r.model, r.split),
    )
    if not active or k <= 0:
        return []
    quotas = [k // len(active) + (i < k % len(active)) for i in range(len(active))]
    selected: list[dict[str, Any]] = []
    for run, quota in zip(active, quotas, strict=True):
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
        "runtime_min": run.run_settings.runtime_min if run.run_settings else None,
        "summary": s,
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

    result: dict[str, Any] = {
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
        "poor_sample": poor_sample(loaded, k=k, seed=seed),
    }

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
        "## 3. Invalid-answer classification",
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
        ("by_domain", "4. Breakdown by domain"),
        ("by_horizon", "5. Breakdown by forecast horizon"),
        ("by_history_horizon", "6. Breakdown by (history → horizon)"),
        ("by_event_presence", "7. Breakdown by event presence (past × future)"),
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
        f"## 8. Poor valid forecasts for qualitative analysis (seed {result['seed']})",
        "",
        (
            "Deterministic sample from the upper MAE quartile (top 25% of valid MAE per run), "
            "spread evenly across available runs and ranked by SHA-256 of "
            "`seed:model:split:question_id`."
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
