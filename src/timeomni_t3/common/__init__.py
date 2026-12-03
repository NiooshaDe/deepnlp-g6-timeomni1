"""Shared plumbing (whole-team review): contract, file I/O, config, paths, seeding, logging,
the results table and the upstream wrappers."""

from timeomni_t3.common.records import (
    RecordError,
    read_predictions,
    read_questions,
    read_records,
    read_scores,
    validate_file,
    write_jsonl,
    write_questions,
)
from timeomni_t3.common.results import append_results, read_results
from timeomni_t3.common.schema import (
    Prediction,
    Question,
    ResultRow,
    RunSettings,
    ScoredItem,
    TaskScore,
)

__all__ = [
    "Prediction",
    "Question",
    "RecordError",
    "ResultRow",
    "RunSettings",
    "ScoredItem",
    "TaskScore",
    "append_results",
    "read_predictions",
    "read_questions",
    "read_records",
    "read_results",
    "read_scores",
    "validate_file",
    "write_jsonl",
    "write_questions",
]
