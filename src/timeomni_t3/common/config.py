"""Experiment configs: one YAML file per experiment → typed, nested dataclasses.

Everything that depends on the machine or on cost is a config key, never a constant in code::

    inference.max_model_len           4096 (upstream default; few-shot runs need ~16384)
    inference.batch_size              8 on a Colab L4 (vLLM max_num_seqs)
    inference.gpu_memory_utilization  0.9
    inference.gpu_ids                 [0]  (one upstream process per GPU)
    inference.limit                   0 = all questions; 20 for a timing / test run
    model.cache_dir                   .hf locally; a Drive folder on Colab
    output.dir                        outputs locally; a Drive folder on Colab

Any key can be overridden on the command line (values are parsed as YAML)::

    t3-infer --config configs/e0_reproduction.yaml --set inference.limit=20 \
             --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs

A string that YAML would read as a number or a boolean must be quoted:
``--set 'experiment.id="7"'``.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import yaml

DEFAULT_SEED = 42


@dataclass
class ExperimentSection:
    id: str = "E0"
    name: str = "unnamed"
    seed: int = DEFAULT_SEED  # Python / numpy RNGs and the stratified sample
    person: Literal["nioosha", "parsa", "erfaneh", "hamidreza"] = "nioosha"
    notes: str = ""


@dataclass
class ModelSection:
    # Short labels from schema.MODELS; every run uses both models.
    names: list[str] = field(default_factory=lambda: ["timeomni-1-7b", "qwen2.5-7b-instruct"])
    cache_dir: str = ".hf"  # Hugging Face cache (HF_HUB_CACHE); a Drive folder on Colab


@dataclass
class DataSection:
    benchmark: Literal[
        "timeomni",
        "tsaqa",
        "tsrbench",
        "chatts",
        "mmts_bench",
        "time_mqa",
        "tsaia",
        "tsexam_agent",
        "uci_har",
    ] = "timeomni"
    splits: list[str] = field(default_factory=lambda: ["id", "ood"])
    tasks: list[str] = field(
        default_factory=lambda: [
            "scenario_understanding",
            "causality_discovery",
            "event_aware_forecasting",
            "decision_making",
        ]
    )
    raw_dir: str = "data/raw"  # downloads (gitignored)
    question_dir: str = "data/questions"  # samples, transformed and converted copies (gitignored)
    splits_dir: str = "data/splits"  # committed id lists
    sample: Literal["full", "stratified"] = "full"
    per_task_split: int = 75  # stratified: questions per task × split (75 × 4 × 2 = 600)
    benchmark_sample_size: int = 350  # Extension B: questions per benchmark


@dataclass
class ConditionSection:
    extension: Literal["reproduction", "A", "B"] = "reproduction"
    name: Literal[
        "original",
        "no_reasoning",
        "no_numbers",
        "no_context",
        "shuffle_order",
        "zero_shot",
        "few_shot",
    ] = "original"
    level: Literal["na", "none", "short", "half", "all", "p50", "p100"] = "na"
    seed: int = DEFAULT_SEED  # transform seed (shuffle_order runs two seeds)
    shuffle_mode: Literal["same", "independent"] = "same"  # multi-series questions (P4-02)
    few_shot_k: int = 3
    few_shot_with_reasoning: bool = False


@dataclass
class InferenceSection:
    max_model_len: int = 4096  # prompt + output; the model supports 32768
    batch_size: int = 8
    gpu_memory_utilization: float = 0.9
    dtype: Literal["auto", "bfloat16", "float16"] = "auto"
    parallel_size: int = 1  # tensor parallel GPUs per process
    gpu_ids: list[int] = field(default_factory=lambda: [0])
    enforce_eager: bool = False
    language_model_only: bool = False
    limit: int = 0  # 0 = every question; N = only the first N (timing / test runs)
    python_bin: str = "python"  # interpreter with the [infer] extra installed


@dataclass
class UpstreamSection:
    dir: str = "third_party/TimeOmni-1"
    commit: str = "b0f8acae935cc0e2e1c3ee07be5b0e08e582f1dd"


@dataclass
class StatsSection:
    bootstrap_samples: int = 10000
    ci_level: float = 0.95
    baseline_run_dir: str = "outputs/E0_reproduction"  # the "original" condition


@dataclass
class ResultsSection:
    csv: str = "results/results.csv"
    score: Literal["valid", "overall"] = "valid"  # valid = what the paper reports


@dataclass
class LoggingSection:
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


@dataclass
class OutputSection:
    dir: str = "outputs"


@dataclass
class ExperimentConfig:
    experiment: ExperimentSection = field(default_factory=ExperimentSection)
    model: ModelSection = field(default_factory=ModelSection)
    data: DataSection = field(default_factory=DataSection)
    condition: ConditionSection = field(default_factory=ConditionSection)
    inference: InferenceSection = field(default_factory=InferenceSection)
    upstream: UpstreamSection = field(default_factory=UpstreamSection)
    stats: StatsSection = field(default_factory=StatsSection)
    results: ResultsSection = field(default_factory=ResultsSection)
    logging: LoggingSection = field(default_factory=LoggingSection)
    output: OutputSection = field(default_factory=OutputSection)

    @property
    def run_dir(self) -> Path:
        """``<output.dir>/<E-id>_<name>``: where this experiment writes answers and scores."""
        return Path(self.output.dir) / f"{self.experiment.id}_{self.experiment.name}"

    @property
    def proc_total(self) -> int:
        """Number of upstream inference processes (one per GPU id)."""
        return len(self.inference.gpu_ids)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class ConfigError(ValueError):
    pass


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load a YAML config, apply ``a.b=c`` overrides, return a validated dataclass."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    texts: dict[str, str] = {}
    for ov in overrides or []:
        _apply_override(raw, ov, texts)
    cfg = cast(ExperimentConfig, _build(ExperimentConfig, raw, where=str(path), texts=texts))
    _sanity_check(cfg)
    return cfg


def parse_config_dict(raw: dict[str, Any]) -> ExperimentConfig:
    cfg = cast(ExperimentConfig, _build(ExperimentConfig, raw, where="<dict>"))
    _sanity_check(cfg)
    return cfg


def _apply_override(raw: dict[str, Any], override: str, texts: dict[str, str]) -> None:
    """Set ``a.b=value`` in the raw mapping; remember the typed text for error messages."""
    if "=" not in override:
        raise ConfigError(f"override must look like key.sub=value, got {override!r}")
    key, value = override.split("=", 1)
    parts = key.strip().split(".")
    node = raw
    for p in parts[:-1]:
        node = node.setdefault(p, {})
        if not isinstance(node, dict):
            raise ConfigError(f"cannot override {key}: {p} is not a section")
    node[parts[-1]] = yaml.safe_load(value)
    texts[".".join(parts)] = value


def _build(cls: Any, data: Any, where: str, texts: dict[str, str] | None = None) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping for {cls.__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)} in {cls.__name__}")
    kwargs = {}
    for name, value in data.items():
        tp = hints[name]
        sub = f"{where}:{name}"
        kwargs[name] = (
            _build(tp, value, sub, texts)
            if dataclasses.is_dataclass(tp)
            else _coerce(tp, value, sub, texts or {})
        )
    return cls(**kwargs)


def _quote_hint(where: str, value: Any, texts: dict[str, str]) -> str:
    """Explain how to pass a string that YAML parsed as a number / boolean / null."""
    if isinstance(value, bool | int | float) or value is None:
        key = ".".join(where.split(":")[1:])
        typed = texts.get(key, str(value)).strip()
        return f" (YAML read it as {type(value).__name__}; quote it: --set '{key}=\"{typed}\"')"
    return ""


def _coerce(tp: Any, value: Any, where: str, texts: dict[str, str]) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is Literal:
        if value not in args:
            raise ConfigError(f"{where}: {value!r} not one of {list(args)}")
        return value
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        return _coerce(inner[0], value, where, texts)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        return [_coerce(args[0], v, where, texts) for v in value] if args else value
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true/false, got {value!r}")
        return value
    if tp is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if tp is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if tp is str:
        if isinstance(value, str):
            return value
        hint = _quote_hint(where, value, texts)
        raise ConfigError(f"{where}: expected a string, got {value!r}{hint}")
    if tp is Any:
        return value
    raise ConfigError(f"{where}: expected {getattr(tp, '__name__', tp)}, got {value!r}")


def _sanity_check(cfg: ExperimentConfig) -> None:
    from timeomni_t3.common.schema import (
        CONDITIONS_BY_EXTENSION,
        FORECAST_TASK,
        LEVELS_BY_CONDITION,
        MODELS,
        OFFICIAL_SPLITS,
        TASKS,
    )

    d, c, inf = cfg.data, cfg.condition, cfg.inference

    bad = [m for m in cfg.model.names if m not in MODELS]
    if bad or not cfg.model.names:
        raise ConfigError(f"model.names: unknown or empty {bad}; expected from {list(MODELS)}")
    allowed_splits = OFFICIAL_SPLITS if d.benchmark == "timeomni" else ("test",)
    bad = [s for s in d.splits if s not in allowed_splits]
    if bad or not d.splits:
        raise ConfigError(
            f"data.splits: {d.splits} invalid for {d.benchmark}; use {list(allowed_splits)}"
        )
    bad = [t for t in d.tasks if t not in TASKS]
    if bad or not d.tasks:
        raise ConfigError(f"data.tasks: unknown or empty {bad}; expected from {list(TASKS)}")
    if d.per_task_split < 1 or d.benchmark_sample_size < 1:
        raise ConfigError("data.per_task_split and data.benchmark_sample_size must be >= 1")

    if c.name not in CONDITIONS_BY_EXTENSION[c.extension]:
        hint = (
            " (the original condition comes from the reproduction outputs and is never re-run)"
            if c.name == "original"
            else ""
        )
        raise ConfigError(
            f"condition.name {c.name!r} is not part of extension {c.extension!r}; "
            f"expected one of {list(CONDITIONS_BY_EXTENSION[c.extension])}{hint}"
        )
    if c.level not in LEVELS_BY_CONDITION[c.name]:
        raise ConfigError(
            f"condition.level {c.level!r} not allowed for {c.name!r}; "
            f"expected one of {list(LEVELS_BY_CONDITION[c.name])}"
        )
    if c.extension in ("reproduction", "A") and d.benchmark != "timeomni":
        raise ConfigError(f"extension {c.extension!r} runs on data.benchmark=timeomni")
    if c.extension == "A" and d.sample != "stratified":
        raise ConfigError("extension A uses the shared stratified sample: data.sample=stratified")
    if c.extension == "B" and d.benchmark == "timeomni":
        raise ConfigError("extension B needs a new benchmark in data.benchmark")
    if c.name == "no_numbers" and FORECAST_TASK in d.tasks:
        raise ConfigError(f"no_numbers excludes {FORECAST_TASK}: remove it from data.tasks")
    if c.name == "few_shot" and inf.max_model_len <= 4096:
        raise ConfigError(
            "few_shot prompts add several thousand tokens: raise inference.max_model_len "
            "(e.g. 16384; the model supports 32768)"
        )
    if c.few_shot_k < 1:
        raise ConfigError("condition.few_shot_k must be >= 1")

    if not 1 <= inf.max_model_len <= 32768:
        raise ConfigError("inference.max_model_len must be in 1..32768")
    if inf.batch_size < 1 or inf.parallel_size < 1:
        raise ConfigError("inference.batch_size and inference.parallel_size must be >= 1")
    if not 0 < inf.gpu_memory_utilization <= 1:
        raise ConfigError("inference.gpu_memory_utilization must be in (0, 1]")
    if not inf.gpu_ids or any(g < 0 for g in inf.gpu_ids):
        raise ConfigError("inference.gpu_ids must be a non-empty list of GPU indices")
    if inf.limit < 0:
        raise ConfigError("inference.limit must be >= 0 (0 = all questions)")

    if cfg.stats.bootstrap_samples < 1 or not 0 < cfg.stats.ci_level < 1:
        raise ConfigError("stats.bootstrap_samples must be >= 1 and stats.ci_level in (0, 1)")
