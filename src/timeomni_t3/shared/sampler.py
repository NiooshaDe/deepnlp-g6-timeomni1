"""The shared stratified sample.  **Stub – owner: Erfaneh (P3-01, due ~5 Dec).**

Why: upstream ``SAMPLE_N`` draws at random from a whole split, so small tasks get few
questions (Decision Making is 188 of 1,606 ID questions → ~23 in a random 200). Every
Extension A run uses this sample instead, and the "original" condition is read from the
reproduction outputs for the same ids.

Input: ``data/raw/timeomni/timeomni1_{id,ood}_test.json`` (see ``data/README.md``).

To implement:

1. :func:`stratified_sample`: for every task × split, sort the question ids, then draw
   ``cfg.data.per_task_split`` (75) of them with ``random.Random(cfg.experiment.seed)``
   (42). 75 × 4 tasks × 2 splits = 600 questions. Fail loudly if a cell has fewer questions
   than requested.
2. :func:`build_sample`: write the ids with
   :func:`timeomni_t3.common.ids.write_ids` (``format_key(split, question_id)`` per line) to
   :func:`timeomni_t3.common.paths.sample_ids_path` – this list is **committed** – and then
   call :func:`materialize_sample`.
3. :func:`materialize_sample`: rebuild the per-split question files
   (:func:`~timeomni_t3.common.paths.source_question_path` with ``data.sample=stratified``)
   from the committed id list, in the official JSON format, ids kept. Teammates only run
   this step.
4. Verify and log the counts per task and split.

Knobs: ``data.per_task_split``, ``experiment.seed``, ``data.raw_dir``, ``data.splits_dir``,
``data.question_dir``.

Tests to add: ``tests/test_sampler.py`` with fake questions: counts per cell, determinism,
independence of input order, a different seed gives a different sample, too-small cell fails.
"""

from __future__ import annotations

from pathlib import Path

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.schema import Question


def stratified_sample(
    questions_by_split: dict[str, list[Question]], per_task_split: int, seed: int
) -> list[tuple[str, str]]:
    """Step 1: return sorted ``(split, question_id)`` pairs, ``per_task_split`` per cell."""
    raise NotImplementedError("stratified sampler not implemented yet (Erfaneh)")


def build_sample(cfg: ExperimentConfig) -> list[Path]:
    """Steps 2–4: write the committed id list and the question files; return the paths."""
    raise NotImplementedError("sample builder not implemented yet (Erfaneh)")


def materialize_sample(cfg: ExperimentConfig) -> list[Path]:
    """Step 3: rebuild the sample question files from the committed id list."""
    raise NotImplementedError("sample rebuild from ids not implemented yet (Erfaneh)")
