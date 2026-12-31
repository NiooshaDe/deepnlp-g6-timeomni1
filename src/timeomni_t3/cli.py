"""Command-line entry points (installed by ``pyproject.toml``).

    t3-sample    --config CFG [--rebuild]   official test set → shared stratified sample
    t3-transform --config CFG               questions → modified copy (no_numbers, no_context,
                                            shuffle_order)
    t3-convert   --config CFG               new benchmark → TimeOmni questions (+ few-shot)
    t3-infer     --config CFG [--show-commands]   questions → model answers (upstream
                                            eval/inference.py, or the prefill copy)
    t3-score     --config CFG [--no-append] [--show-commands]   answers → scores.json
                                            (upstream get_score.py) + rows in results.csv
    t3-stats     --config CFG --baseline S --condition S   two scores.json → paired stats

Common flags: ``--set key.sub=value`` (repeatable) to override the config, ``--dry-run`` to
print the resolved config and exit. Exit codes: 0 ok, 1 error, 2 stage not implemented yet.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from timeomni_t3.common.config import ConfigError, ExperimentConfig, load_config
from timeomni_t3.common.logging import setup_logging
from timeomni_t3.common.manifest import ManifestError
from timeomni_t3.common.records import RecordError
from timeomni_t3.common.results import ResultsError
from timeomni_t3.common.seed import set_seed
from timeomni_t3.common.transforms import TransformError
from timeomni_t3.common.upstream import UpstreamError
from timeomni_t3.shared.stats import PairingError

log = logging.getLogger("timeomni_t3")

_EXPECTED_ERRORS = (
    ConfigError,
    RecordError,
    ResultsError,
    TransformError,
    UpstreamError,
    ManifestError,
    PairingError,
    FileNotFoundError,
)


def _parser(prog: str, description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=description)
    p.add_argument("--config", required=True, type=Path, help="experiment YAML in configs/")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set inference.limit=20 (repeatable)",
    )
    p.add_argument("--dry-run", action="store_true", help="print resolved config and exit")
    return p


def _run(
    args: argparse.Namespace, job: str, fn: Callable[[ExperimentConfig, argparse.Namespace], object]
) -> int:
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1
    setup_logging(cfg.logging.level)
    if args.dry_run:
        print(json.dumps(cfg.to_dict(), indent=2))
        return 0
    set_seed(cfg.experiment.seed)
    log.info(
        "%s: %s_%s (seed %d)", job, cfg.experiment.id, cfg.experiment.name, cfg.experiment.seed
    )
    try:
        fn(cfg, args)
    except NotImplementedError as e:
        log.error("not implemented yet: %s", e)
        return 2
    except _EXPECTED_ERRORS as e:
        log.error("%s", e)
        return 1
    return 0


def _require(path: Path, how: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; {how}")
    return path


def _how_to_make(cfg: ExperimentConfig, *, source: bool = False) -> str:
    """Which command creates the missing question file."""
    from timeomni_t3.common.paths import TRANSFORM_CONDITIONS

    if cfg.condition.name in TRANSFORM_CONDITIONS and not source:
        return "run t3-transform --config <this config> first"
    if cfg.data.benchmark != "timeomni":
        return "run t3-convert --config <this config> first"
    if cfg.data.sample == "stratified":
        return "run t3-sample --config <this config> --rebuild first"
    return "download the test set first (bash data/download_timeomni.sh)"


# ---------------------------------------------------------------- t3-sample


def _sample(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from timeomni_t3.shared import sampler

    if cfg.data.benchmark != "timeomni" or cfg.data.sample != "stratified":
        raise ConfigError("t3-sample needs data.benchmark=timeomni and data.sample=stratified")
    paths = sampler.materialize_sample(cfg) if args.rebuild else sampler.build_sample(cfg)
    for p in paths:
        log.info("wrote %s", p)


def sample_main(argv: list[str] | None = None) -> int:
    p = _parser("t3-sample", "Build the shared stratified sample of the official test set.")
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="only rebuild the question files from the committed id list",
    )
    return _run(p.parse_args(argv), "sample", _sample)


# ---------------------------------------------------------------- t3-transform


def _transform(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from timeomni_t3.common.paths import (
        TRANSFORM_CONDITIONS,
        source_question_path,
        transformed_question_path,
    )
    from timeomni_t3.common.records import read_questions, write_questions
    from timeomni_t3.common.transforms import run_transform
    from timeomni_t3.registry import TRANSFORMS, resolve

    name = cfg.condition.name
    if name not in TRANSFORM_CONDITIONS:
        raise ConfigError(
            f"condition {name!r} does not change the question file; "
            f"t3-transform handles {list(TRANSFORM_CONDITIONS)}"
        )
    fn = resolve(TRANSFORMS[name])
    for split in cfg.data.splits:
        src = _require(source_question_path(cfg, split), _how_to_make(cfg, source=True))
        questions = read_questions(src)
        kept = [q for q in questions if q.task_type in cfg.data.tasks]
        if len(kept) < len(questions):
            skipped = len(questions) - len(kept)
            log.info("%s: %d question(s) skipped (task not in data.tasks)", split, skipped)
        out, drops, counts = run_transform(fn, kept, cfg)
        dst = transformed_question_path(cfg, split)
        write_questions(dst, out)
        log.info("wrote %s: %s, drops %s", dst, counts, drops or "none")


def transform_main(argv: list[str] | None = None) -> int:
    p = _parser("t3-transform", "Write a modified copy of the questions for one condition.")
    return _run(p.parse_args(argv), "transform", _transform)


# ---------------------------------------------------------------- t3-convert


def _convert(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from timeomni_t3.registry import CONVERTERS, resolve

    bench = cfg.data.benchmark
    if bench not in CONVERTERS:
        raise ConfigError(f"no converter for {bench!r}; registered: {sorted(CONVERTERS)}")
    for p in resolve(CONVERTERS[bench])(cfg):
        log.info("wrote %s", p)


def convert_main(argv: list[str] | None = None) -> int:
    p = _parser("t3-convert", "Convert a new benchmark into TimeOmni question files.")
    return _run(p.parse_args(argv), "convert", _convert)


# ---------------------------------------------------------------- t3-infer


def _infer(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from timeomni_t3.common import upstream
    from timeomni_t3.common.paths import condition_question_path, run_path

    script = None
    if cfg.condition.name == "no_reasoning":
        from timeomni_t3.nioosha.prefill import prefill_script

        script = prefill_script()
    for split in cfg.data.splits:
        qfile = condition_question_path(cfg, split)
        for model in cfg.model.names:
            if args.show_commands:
                run_dir = run_path(cfg, split, model)
                for cmd in upstream.inference_commands(
                    cfg, model=model, question_file=qfile, run_dir=run_dir, script=script
                ):
                    env = " ".join(f"{k}={v}" for k, v in cmd.env.items())
                    print(f"{env} {' '.join(cmd.argv)}")
                continue
            _require(qfile, _how_to_make(cfg))
            run_dir = upstream.run_inference(
                cfg, split=split, model=model, question_file=qfile, script=script
            )
            log.info("answers in %s", run_dir)


def infer_main(argv: list[str] | None = None) -> int:
    p = _parser("t3-infer", "Run both models on the condition's questions (upstream vLLM).")
    p.add_argument(
        "--show-commands", action="store_true", help="print the upstream commands, don't run"
    )
    return _run(p.parse_args(argv), "infer", _infer)


# ---------------------------------------------------------------- t3-score


def _score(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from timeomni_t3.common import upstream
    from timeomni_t3.common.paths import run_path
    from timeomni_t3.common.results import append_results

    rows = []
    for split in cfg.data.splits:
        for model in cfg.model.names:
            run_dir = run_path(cfg, split, model)
            if args.show_commands:
                print(" ".join(upstream.score_command(cfg, model=model, run_dir=run_dir).argv))
                continue
            log.info("scored %s", upstream.run_score(cfg, split=split, model=model))
            rows.extend(upstream.result_rows(cfg, run_dir))
    if args.show_commands:
        return
    if cfg.inference.limit:
        log.info(
            "test run (inference.limit=%d): not adding rows to the results table",
            cfg.inference.limit,
        )
    elif args.no_append:
        log.info("--no-append: %d row(s) not added", len(rows))
    else:
        n = append_results(cfg.results.csv, rows)
        log.info("added %d row(s) to %s", n, cfg.results.csv)


def score_main(argv: list[str] | None = None) -> int:
    p = _parser("t3-score", "Score finished runs with upstream get_score.py; add CSV rows.")
    p.add_argument("--no-append", action="store_true", help="don't add rows to results.csv")
    p.add_argument(
        "--show-commands", action="store_true", help="print the upstream commands, don't run"
    )
    return _run(p.parse_args(argv), "score", _score)


# ---------------------------------------------------------------- t3-stats


def _stats(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    from timeomni_t3.common.manifest import check_manifest
    from timeomni_t3.common.records import read_scores
    from timeomni_t3.shared.stats import compare

    for f in (args.baseline, args.condition):
        check_manifest(_require(f, "run t3-score first").parent)
        _, items = read_scores(f)
        log.info("%s: %d scored answers", f, len(items))
    log.info("wrote %s", compare(cfg, args.baseline, args.condition))


def stats_main(argv: list[str] | None = None) -> int:
    p = _parser("t3-stats", "Paired bootstrap CIs and McNemar's test between two runs.")
    p.add_argument("--baseline", type=Path, required=True, help="scores.json of the baseline")
    p.add_argument("--condition", type=Path, required=True, help="scores.json to compare")
    return _run(p.parse_args(argv), "stats", _stats)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(infer_main())
