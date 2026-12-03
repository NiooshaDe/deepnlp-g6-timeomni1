"""Paired statistics for every comparison.  **Stub – owner: Parsa (P2-03, due ~21 Dec).**

Every condition runs on the *same* question ids as its baseline (the reproduction outputs
for Extension A; zero-shot for Extension B), so comparisons are **paired**:

* Accuracy: paired bootstrap 95 % CI of the difference, and McNemar's test (counts of
  right→wrong and wrong→right flips).
* MAE (Task 3): paired bootstrap 95 % CI of the difference.
* A CI for a single condition's score.

Input: two ``scores.json`` files from ``t3-score`` (``read_scores`` gives per-item
``reward`` / ``is_valid``), joined on ``question_id`` (same split). Report how many ids are
missing on either side. Decide and document whether invalid answers count as wrong
(accuracy) and how they enter MAE; report it next to the success rate.

Knobs: ``stats.bootstrap_samples``, ``stats.ci_level``, ``experiment.seed`` (use
``np.random.default_rng(seed)``), ``stats.baseline_run_dir``.

Test it on the reproduction outputs (TimeOmni-1 vs base Qwen); document usage in the README.
Tests to add: ``tests/test_stats.py`` (identical inputs → CI around 0, McNemar counts on a
hand-made example, determinism with a fixed seed).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from timeomni_t3.common.config import ExperimentConfig


def paired_bootstrap_ci(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    *,
    n: int = 10000,
    level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(mean(b - a), low, high)`` by resampling items with replacement."""
    raise NotImplementedError("paired bootstrap not implemented yet (Parsa)")


def mcnemar(
    a_correct: npt.NDArray[np.bool_], b_correct: npt.NDArray[np.bool_]
) -> tuple[int, int, float]:
    """Return ``(right→wrong, wrong→right, p_value)`` for two paired 0/1 arrays."""
    raise NotImplementedError("McNemar's test not implemented yet (Parsa)")


def mean_ci(
    x: npt.NDArray[np.float64], *, n: int = 10000, level: float = 0.95, seed: int = 42
) -> tuple[float, float, float]:
    """Return ``(mean, low, high)`` for one condition's per-item scores."""
    raise NotImplementedError("single-condition CI not implemented yet (Parsa)")


def compare(cfg: ExperimentConfig, baseline: Path, condition: Path) -> Path:
    """Compare two ``scores.json`` files per task; write a summary next to ``condition``."""
    raise NotImplementedError("comparison report not implemented yet (Parsa)")
