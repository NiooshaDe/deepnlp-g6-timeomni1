"""Where every file lives. All stages resolve paths here, so names never drift.

::

    data/raw/timeomni/timeomni1_{id,ood}_test.json        official test set (download)
    data/splits/timeomni_stratified75_seed42.txt          shared sample ids (COMMITTED)
    data/questions/timeomni_{split}_stratified75_seed42.json   sample, rebuilt from the ids
    data/questions/<stem>__<condition>_<level>_s<seed>.json    Extension A / B transformed copy
    data/questions/<benchmark>_test.json                   converted + sampled benchmark
    data/questions/<benchmark>_test_fewshot3.json         same questions with 3 examples
    data/splits/<benchmark>_test_seed42.txt               benchmark sample ids (COMMITTED)
    <output.dir>/<E-id>_<name>/<benchmark>_<split>_<model>_<condition>_<level>_s<seed>/
        run.json  outputs{0..}.json  scores.json          one inference run
        (``_first<N>`` is appended for ``inference.limit = N`` test runs)

The split is part of every file name: question ids repeat between the ID and OOD files.
"""

from __future__ import annotations

from pathlib import Path

from timeomni_t3.common.config import ExperimentConfig

TRANSFORM_CONDITIONS: tuple[str, ...] = ("no_numbers", "no_context", "shuffle_order")
"""Conditions that change the question file (``t3-transform``). ``no_reasoning`` changes the
inference instead (prefill); ``few_shot`` files are written by the benchmark converters."""


def official_question_path(cfg: ExperimentConfig, split: str) -> Path:
    """Upstream's own file name, so the official scripts and ours read the same file."""
    return Path(cfg.data.raw_dir) / "timeomni" / f"timeomni1_{split}_test.json"


def sample_ids_path(cfg: ExperimentConfig) -> Path:
    if cfg.data.benchmark == "timeomni":
        name = f"timeomni_stratified{cfg.data.per_task_split}_seed{cfg.experiment.seed}.txt"
    else:
        name = f"{cfg.data.benchmark}_test_seed{cfg.experiment.seed}.txt"
    return Path(cfg.data.splits_dir) / name


def benchmark_question_path(cfg: ExperimentConfig, benchmark: str, split: str) -> Path:
    """A converted external benchmark (Extension B), before any condition is applied.

    ``benchmark`` is a parameter (not ``cfg.data.benchmark``) because ``t3-stats`` takes it from
    each run's ``run.json``; the config only gives the folder.
    """
    return Path(cfg.data.question_dir) / f"{benchmark}_{split}.json"


def source_question_path(cfg: ExperimentConfig, split: str) -> Path:
    """The unmodified questions of this benchmark / sample (input of every transform)."""
    d = cfg.data
    if d.benchmark != "timeomni":
        return benchmark_question_path(cfg, d.benchmark, split)
    if d.sample == "full":
        return official_question_path(cfg, split)
    name = f"timeomni_{split}_stratified{d.per_task_split}_seed{cfg.experiment.seed}.json"
    return Path(d.question_dir) / name


def few_shot_question_path(cfg: ExperimentConfig, split: str) -> Path:
    c = cfg.condition
    suffix = "_cot" if c.few_shot_with_reasoning else ""
    name = f"{cfg.data.benchmark}_{split}_fewshot{c.few_shot_k}{suffix}.json"
    return Path(cfg.data.question_dir) / name


def transformed_question_path(cfg: ExperimentConfig, split: str) -> Path:
    c = cfg.condition
    stem = source_question_path(cfg, split).stem
    return Path(cfg.data.question_dir) / f"{stem}__{c.name}_{c.level}_s{c.seed}.json"


def condition_question_path(cfg: ExperimentConfig, split: str) -> Path:
    """The question file the model actually sees for this config's condition."""
    if cfg.condition.name in TRANSFORM_CONDITIONS:
        return transformed_question_path(cfg, split)
    if cfg.condition.name == "few_shot":
        return few_shot_question_path(cfg, split)
    return source_question_path(cfg, split)


def run_path(cfg: ExperimentConfig, split: str, model: str) -> Path:
    c = cfg.condition
    name = f"{cfg.data.benchmark}_{split}_{model}_{c.name}_{c.level}_s{c.seed}"
    if cfg.inference.limit:
        name += f"_first{cfg.inference.limit}"
    return cfg.run_dir / name
