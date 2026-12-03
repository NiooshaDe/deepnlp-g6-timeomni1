"""Test-set analysis.  **Stub – owner: Parsa (P2-01, due ~12 Dec).**

Input: the official test set (``data/raw/timeomni/timeomni1_{id,ood}_test.json``).

To implement :func:`analyse`:

1. Domains per task and split (15 values in the data vs 10 in the paper?).
2. Question lengths in tokens (Qwen tokenizer) per task and split; how many come close to
   ``inference.max_model_len`` (4,096 by default; prompt and output share it).
3. Answer-letter balance (A, B, …) per task, options per question, most common gold letter.
4. ID vs OOD differences.
5. Use :func:`timeomni_t3.shared.problem_parser.parse_problem` (written here) and report
   questions it cannot parse.

Output: Markdown tables and short notes in ``notes/parsa/``; figures in ``report/figures/``.
Needs the ``[analysis]`` extra (and ``transformers`` for the tokenizer).
"""

from __future__ import annotations

from pathlib import Path

from timeomni_t3.common.config import ExperimentConfig


def analyse(cfg: ExperimentConfig) -> Path:
    """Steps 1–5: write the analysis notes; return their path."""
    raise NotImplementedError("test-set analysis not implemented yet (Parsa)")
