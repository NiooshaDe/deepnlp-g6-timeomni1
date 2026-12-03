"""Extension B: ChatTS eval sets → TimeOmni questions.  **Stub – owner: Erfaneh (P3-05 / P3-06).**

Source: the ChatTS evaluation sets (VLDB 2025, arXiv 2412.03104), released on GitHub. Check
the license and whether the ChatTS paper or repo already reports TimeOmni-1 results (P3-05).
If the feasibility check fails, switch to a backup (``time_mqa``, ``tsaia``, ``tsexam_agent``),
tell the team, and register the new converter in :mod:`timeomni_t3.registry`.

Downloads go to ``data/raw/chatts/`` (gitignored); only the id list is committed.

To implement :func:`convert`:

1. Feasibility note (go / no-go, license, size, categories) in ``notes/erfaneh/``.
2. Map each item to :class:`~timeomni_t3.common.schema.Question`: ``problem`` = series as
   ``[v1, v2, …]`` + context + question + options A, B, … (as many as the question has,
   written like TimeOmni's); ``system`` =
   TimeOmni's exact choice-task system prompt; ``response`` = gold letter; ``task_type`` =
   ``scenario_understanding`` (the official scorer only accepts the 4 TimeOmni task names);
   ``domain``; the benchmark's own category in ``source_category``; keep the original id.
3. Count every item you cannot convert by a named reason, and log the counts.
4. Check 10 converted questions by eye (gold letter right, series written like TimeOmni's).
5. Split off a **few-shot pool** first, then sample ``cfg.data.benchmark_sample_size`` (~350)
   evaluated questions with ``cfg.experiment.seed``, stratified by ``source_category``. The
   pool and the evaluated sample never overlap. Commit the evaluated ids with
   :func:`timeomni_t3.common.ids.write_ids` at :func:`timeomni_t3.common.paths.sample_ids_path`.
6. Write the evaluated questions to
   :func:`~timeomni_t3.common.paths.source_question_path` (split ``test``) and the few-shot
   version (:func:`build_few_shot`) to :func:`~timeomni_t3.common.paths.few_shot_question_path`.
7. 20-question test run: ``t3-infer --config configs/e7_chatts.yaml --set inference.limit=20``.

Runs (P3-07): ``zero_shot``, ``few_shot`` (raise ``inference.max_model_len``) and
``no_numbers`` (Parsa's transform via ``t3-transform``) × both models.

Tests to add: ``tests/test_chatts.py`` with two or three fake benchmark items.
"""

from __future__ import annotations

from pathlib import Path

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.schema import Question


def convert(cfg: ExperimentConfig) -> list[Path]:
    """Steps 2–6: convert, sample and write the question files; return the written paths."""
    raise NotImplementedError(
        "ChatTS evaluation sets conversion not implemented yet – see module docstring (Erfaneh)"
    )


def build_few_shot(
    questions: list[Question], pool: list[Question], *, k: int, with_reasoning: bool, seed: int
) -> list[Question]:
    """Prepend ``k`` solved examples from ``pool`` (never the question itself) to each
    ``problem``; ids, gold answers and system prompt stay unchanged."""
    raise NotImplementedError(
        "ChatTS evaluation sets few-shot prompts not implemented yet (Erfaneh)"
    )
