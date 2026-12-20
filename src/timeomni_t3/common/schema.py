"""The unified contract between team members and the upstream TimeOmni-1 scripts.

Record types, who writes them and who reads them:

* :class:`Question` – one test question in the **official TimeOmni-1 format**. Files are
  JSON arrays, exactly like ``timeomni1_id_test.json`` / ``timeomni1_ood_test.json``. Written
  by the official download, the stratified sampler (Erfaneh), the Extension A transforms
  (Parsa, Erfaneh, Hamidreza) and the Extension B converters (one per person). Read by the
  upstream ``eval/inference.py`` through ``t3-infer``, so field names and types mirror
  upstream and must not change.
* :class:`Prediction` – one model answer: a JSONL line written by the upstream
  ``eval/inference.py`` (or by Nioosha's prefill copy, in the same format). Read by
  ``eval/get_score.py`` through ``t3-score``.
* :class:`ScoredItem` – a :class:`Prediction` plus ``reward`` / ``is_valid``, as written by
  ``get_score.py`` after its per-task :class:`TaskScore` summary. Read by the statistics
  script (Parsa).
* :class:`RunSettings` – the ``run.json`` that ``t3-infer`` writes next to every run's outputs.
  Upstream resumes by *counting lines*, so a run directory is never reused with different
  settings.
* :class:`ResultRow` – one row of the shared ``results/results.csv``, appended by ``t3-score``.

**Join key:** ``(split, question_id)``. Upstream ids look like ``1_causality_discovery_test``
and repeat between the ID and OOD files, so the split is part of the key. It comes from the
file a record was read from (see :mod:`timeomni_t3.common.paths`), not from the record.

Do not add fields casually: changing this file changes the interface between team members
and must keep the upstream scripts working. Changes need a PR reviewed by the whole team.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------- enumerations

TaskType = Literal[
    "scenario_understanding", "causality_discovery", "event_aware_forecasting", "decision_making"
]
TASKS: tuple[str, ...] = (
    "scenario_understanding",
    "causality_discovery",
    "event_aware_forecasting",
    "decision_making",
)
"""The only task names upstream ``get_score.py`` accepts. Converted benchmark questions use
one of them too (multiple choice → ``scenario_understanding``)."""
CHOICE_TASKS: tuple[str, ...] = ("scenario_understanding", "causality_discovery", "decision_making")
FORECAST_TASK = "event_aware_forecasting"

Split = Literal["id", "ood", "test"]
SPLITS: tuple[str, ...] = ("id", "ood", "test")
OFFICIAL_SPLITS: tuple[str, ...] = ("id", "ood")
"""TimeOmni-1 has an in-distribution and an out-of-distribution file; converted benchmarks
use ``test``."""

Benchmark = Literal[
    "timeomni", "tsaqa", "tsrbench", "chatts", "mmts_bench", "time_mqa", "tsaia", "tsexam_agent"
]
BENCHMARKS: tuple[str, ...] = (
    "timeomni",
    "tsaqa",
    "tsrbench",
    "chatts",
    "mmts_bench",
    "time_mqa",
    "tsaia",
    "tsexam_agent",
)
NEW_BENCHMARKS: dict[str, str] = {
    "tsaqa": "nioosha",
    "tsrbench": "parsa",
    "chatts": "erfaneh",
    "mmts_bench": "hamidreza",
}
"""Extension B benchmark → owner. ``time_mqa``, ``tsaia`` and ``tsexam_agent`` are the agreed
backups if a feasibility check fails. Never added: MTBench, TimeSeriesExam, CaTS-Bench (the
paper's Appendix K) and Merrill et al. 2024 (the source of Task 1's data)."""

Person = Literal["nioosha", "parsa", "erfaneh", "hamidreza"]
PEOPLE: tuple[str, ...] = ("nioosha", "parsa", "erfaneh", "hamidreza")

ModelLabel = Literal["timeomni-1-7b", "qwen2.5-7b-instruct"]
MODELS: dict[str, str] = {
    "timeomni-1-7b": "anton-hugging/TimeOmni-1-7B",
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
}
"""Short label (used in file names and the results CSV) → Hugging Face model id. Every run
uses both: the fine-tuned model and its untrained base."""

Extension = Literal["reproduction", "A", "B"]
EXTENSIONS: tuple[str, ...] = ("reproduction", "A", "B")

Condition = Literal[
    "original",
    "no_reasoning",
    "no_numbers",
    "no_context",
    "shuffle_order",
    "zero_shot",
    "few_shot",
]
CONDITIONS_BY_EXTENSION: dict[str, tuple[str, ...]] = {
    "reproduction": ("original",),
    "A": ("no_reasoning", "no_numbers", "no_context", "shuffle_order"),
    "B": ("zero_shot", "few_shot", "no_numbers"),
}
"""Extension A never re-runs ``original``: that condition comes from the reproduction
outputs for the same question ids."""

Level = Literal["na", "none", "short", "half", "all", "p50", "p100"]
LEVELS_BY_CONDITION: dict[str, tuple[str, ...]] = {
    "original": ("na",),
    "no_reasoning": ("none", "short"),
    "no_numbers": ("half", "none"),
    "no_context": ("half", "all"),
    "shuffle_order": ("p50", "p100"),
    "zero_shot": ("na",),
    "few_shot": ("na",),
}
"""Levels per condition, named as in the team plan: reasoning ``none`` (prefilled, ``short``
only if time is left); numbers kept ``half`` / ``none``; context removed ``half`` / ``all``;
time order shuffled at 50 % / 100 % of positions (``p50`` / ``p100``). ``na`` = no level."""

Metric = Literal["acc", "mae"]
METRICS: tuple[str, ...] = ("acc", "mae")
"""What ``score`` and ``score_all`` measure: accuracy in percent (Tasks 1, 2, 4) or MAE
(Task 3). Each row has both variants: ``score`` on extractable answers only (what the paper
reports) and ``score_all`` on all answers, with upstream's penalty for invalid ones."""

RESULT_COLUMNS: tuple[str, ...] = (
    "person",
    "model",
    "benchmark",
    "extension",
    "condition",
    "level",
    "seed",
    "task",
    "split",
    "n",
    "metric",
    "score",
    "score_all",
    "success_rate",
    "not_single_letter",
    "runtime_min",
)

_LETTERS = re.compile(r"[A-Za-z]+")


class _Strict(BaseModel):
    # No whitespace stripping: question texts are passed to the model byte for byte.
    model_config = ConfigDict(extra="forbid", frozen=True)


def _not_blank(v: str, name: str) -> str:
    if not v.strip():
        raise ValueError(f"{name} must not be blank")
    return v


def parse_series(text: str) -> list[float]:
    """Parse a forecast written as ``"[30, 20, 20.5]"`` like upstream does (``ast``)."""
    value = ast.literal_eval(text.strip())
    if not isinstance(value, list | tuple) or not value:
        raise ValueError("expected a non-empty list like [1, 2, 3]")
    if any(isinstance(x, bool) or not isinstance(x, int | float) for x in value):
        raise ValueError("every forecast value must be a number")
    return [float(x) for x in value]


# ---------------------------------------------------------------- records


class Question(_Strict):
    """One question, in the official TimeOmni-1 test-set format.

    Attributes:
        question_id: Unique within one file, e.g. ``1_causality_discovery_test``. Kept by every
            sample, transform and conversion so conditions can be paired.
        problem: User message: series written as ``[v1, v2, …]`` + context + question +
            option letters A, B, … (choice tasks; as many as the question has).
        response: Gold answer as a string: a letter (``"B"``) for choice tasks, a list
            (``"[30, 20, 20]"``) for event-aware forecasting.
        task_type: One of the four TimeOmni task names.
        domain: Data domain (``Hydrology``, ``taxi_pickups``…); the benchmark name for
            converted questions if it has no domain. Upstream treats a missing one as ``""``.
        system: System prompt that fixes the ``<think>`` / ``<answer>`` output format.
        source_category: Extension B only: the benchmark's own question category. Upstream
            ignores it, so it never changes what the model sees.
    """

    question_id: str
    problem: str
    response: str
    task_type: TaskType
    domain: str = ""
    system: str
    source_category: str | None = None

    @field_validator("question_id", "problem", "system")
    @classmethod
    def _required_text(cls, v: str, info: ValidationInfo) -> str:
        return _not_blank(v, info.field_name or "field")

    @model_validator(mode="after")
    def _gold_answer_matches_task(self) -> Question:
        if self.task_type == FORECAST_TASK:
            try:
                parse_series(self.response)
            except (ValueError, SyntaxError) as e:
                raise ValueError(f"response: forecast gold answer is not a list ({e})") from e
        elif not _LETTERS.fullmatch(self.response.strip()):
            raise ValueError(f"response: expected an option letter, got {self.response!r}")
        return self


class Prediction(_Strict):
    """One model answer: a line of upstream ``eval/inference.py`` output.

    Attributes:
        question_id, problem, response, task_type, domain, system: Copied from the
            :class:`Question` (the run directory says which model / condition produced it).
        pred_rat: The model's full output (reasoning + ``<answer>…</answer>``). For prefilled
            runs it starts with the prefill, so ``get_score.py`` finds the answer tag.
    """

    question_id: str = Field(min_length=1)
    problem: str
    pred_rat: str
    response: str
    task_type: TaskType
    domain: str = ""
    system: str


class ScoredItem(Prediction):
    """A :class:`Prediction` scored by upstream ``get_score.py``.

    Attributes:
        reward: 1.0 / 0.0 for choice tasks; MAE for forecasting (the all-zeros MAE penalty if
            invalid).
        is_valid: Whether an answer could be extracted (counts toward the success rate).
    """

    reward: float
    is_valid: bool


class TaskScore(_Strict):
    """Per-task summary at the top of a ``get_score.py`` output (fractions, not percent).

    Attributes:
        overall_score: Mean reward over all answers.
        success_rate: Share of valid answers.
        valid_score: Mean reward over valid answers only (what the paper reports).
        total_samples: Number of questions.
        valid_samples: Number of valid answers.
    """

    overall_score: float
    success_rate: float = Field(ge=0, le=1)
    valid_score: float
    total_samples: int = Field(ge=0)
    valid_samples: int = Field(ge=0)

    @model_validator(mode="after")
    def _valid_le_total(self) -> TaskScore:
        if self.valid_samples > self.total_samples:
            raise ValueError("valid_samples > total_samples")
        return self


class RunSettings(_Strict):
    """Everything that defines one inference run (``<run dir>/run.json``).

    Attributes:
        experiment: ``<E-id>_<name>`` of the config.
        person, extension, condition, level, seed: As in the config / results CSV
            (``seed`` = ``condition.seed``, the transform seed).
        benchmark, split: Which question set.
        model: Short model label; ``model_id``: the Hugging Face id actually loaded.
        question_file: Path of the questions given to the model; ``question_sha256``: its hash,
            so a changed file is never mixed into an existing run.
        n_questions: Number of questions in that file.
        prefill: True when Nioosha's prefill script produced the outputs.
        upstream_commit: Commit of ``third_party/TimeOmni-1`` (None if unknown).
        inference: vLLM / upstream arguments (max_model_len, batch_size, dtype…).
        decoding: Sampling settings, fixed inside upstream ``eval/inference.py``.
        runtime_min: Wall-clock minutes spent so far (summed over resumed attempts).
    """

    experiment: str = Field(min_length=1)
    person: Person
    extension: Extension
    condition: Condition
    level: Level
    seed: int
    benchmark: Benchmark
    split: Split
    model: ModelLabel
    model_id: str = Field(min_length=1)
    question_file: str = Field(min_length=1)
    question_sha256: str = Field(min_length=64, max_length=64)
    n_questions: int = Field(ge=1)
    prefill: bool = False
    upstream_commit: str | None = None
    inference: dict[str, Any] = Field(default_factory=dict)
    decoding: dict[str, Any] = Field(default_factory=dict)
    runtime_min: float = Field(default=0.0, ge=0)

    def identity(self) -> dict[str, Any]:
        """The settings that must match to resume a run (everything except timing)."""
        return self.model_dump(mode="json", exclude={"runtime_min"})


class ResultRow(_Strict):
    """One row of ``results/results.csv``: one model × condition × task × split.

    Attributes:
        person: Who ran it (reproduction rows: Nioosha).
        model: Short model label.
        benchmark: ``timeomni`` or the Extension B benchmark.
        extension: ``reproduction``, ``A`` or ``B``.
        condition, level: See :data:`CONDITIONS_BY_EXTENSION` / :data:`LEVELS_BY_CONDITION`.
        seed: ``condition.seed`` (shuffle runs use two seeds).
        task: TimeOmni task name.
        split: ``id`` / ``ood`` (TimeOmni-1) or ``test`` (converted benchmarks).
        n: Number of questions scored.
        metric: ``acc`` (accuracy in percent, 0–100) or ``mae`` (lower is better).
        score: On valid answers only, as in the paper's tables (upstream ``valid_score``).
        score_all: On all answers (upstream ``overall_score``): an invalid answer counts as
            wrong, or as the all-zeros forecast for MAE.
        success_rate: Share of valid answers, in percent.
        not_single_letter: Valid answers that are not a single letter (``Option B``,
            ``B) rising``): the official scorer accepts them as valid and marks them wrong, so
            the success rate hides them. Always 0 for the forecasting task.
        runtime_min: Inference wall-clock minutes for the whole run file.
    """

    person: Person
    model: ModelLabel
    benchmark: Benchmark
    extension: Extension
    condition: Condition
    level: Level
    seed: int = Field(ge=0)
    task: TaskType
    split: Split
    n: int = Field(ge=1)
    metric: Metric
    score: float = Field(ge=0)
    score_all: float = Field(ge=0)
    success_rate: float = Field(ge=0, le=100)
    not_single_letter: int = Field(ge=0)
    runtime_min: float = Field(ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> ResultRow:
        if self.condition not in CONDITIONS_BY_EXTENSION[self.extension]:
            raise ValueError(
                f"condition {self.condition!r} is not part of extension {self.extension!r}"
            )
        if self.level not in LEVELS_BY_CONDITION[self.condition]:
            raise ValueError(
                f"level {self.level!r} not allowed for {self.condition!r}; "
                f"expected one of {list(LEVELS_BY_CONDITION[self.condition])}"
            )
        is_mae = self.metric.startswith("mae")
        if is_mae != (self.task == FORECAST_TASK):
            raise ValueError(f"metric {self.metric!r} does not fit task {self.task!r}")
        if not is_mae and max(self.score, self.score_all) > 100:
            raise ValueError("accuracy is in percent and must be <= 100")
        if not is_mae and self.score_all > self.score + 1e-3:
            raise ValueError(
                "score_all (all answers) cannot be above score (valid answers only): "
                "an invalid answer counts as wrong"
            )
        if self.not_single_letter > self.n:
            raise ValueError("not_single_letter cannot be above n")
        if is_mae and self.not_single_letter:
            raise ValueError("not_single_letter is for multiple-choice tasks; use 0 for MAE")
        official = self.benchmark == "timeomni"
        if official != (self.split in OFFICIAL_SPLITS):
            raise ValueError(f"split {self.split!r} does not fit benchmark {self.benchmark!r}")
        return self

    @property
    def key(self) -> tuple[Any, ...]:
        """Everything except the measured values: one row per key."""
        return (*tuple(getattr(self, c) for c in RESULT_COLUMNS[:9]), self.metric)


RECORD_TYPES: dict[str, type[_Strict]] = {
    "question": Question,
    "prediction": Prediction,
    "scored": ScoredItem,
}
