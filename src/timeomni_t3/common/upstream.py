"""Wrappers around the upstream TimeOmni-1 scripts (``third_party/TimeOmni-1``, pinned).

The upstream code runs **unmodified**. These functions translate the config into the same
arguments that upstream ``eval/run-timeomini_test.sh`` passes, and run the scripts as
subprocesses:

* ``eval/inference.py`` (vLLM batch generation) → ``<run dir>/outputs{proc}.json`` (JSONL);
* ``eval/get_score.py`` (answer extraction + metrics) → ``<run dir>/scores.json``.

They never reimplement generation or scoring. A run that needs changed upstream code (the
prefill for "no reasoning") uses a separate patched copy with the same command-line
arguments, passed as ``script`` (see :mod:`timeomni_t3.nioosha.prefill`).

Upstream resumes an interrupted run by *counting the lines* already written, not by question
id. Pointing a new condition at an old output file would silently mix the two, so every run
directory has a ``run.json`` (:class:`~timeomni_t3.common.schema.RunSettings`) and is never
reused with different settings.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from timeomni_t3.common.config import ExperimentConfig
from timeomni_t3.common.manifest import check_answers_unchanged, write_manifest
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import (
    atomic_write,
    file_sha256,
    read_questions,
    read_scores,
    write_questions,
)
from timeomni_t3.common.schema import (
    FORECAST_TASK,
    MODELS,
    Question,
    ResultRow,
    RunSettings,
    TaskScore,
)

log = logging.getLogger(__name__)

DECODING: dict[str, object] = {
    "temperature": 0.1,
    "top_p": 0.001,
    "repetition_penalty": 1.05,
    "max_tokens": "inference.max_model_len",
}
"""Sampling settings hard-coded in upstream ``eval/inference.py``, recorded in every run.json."""

RUN_FILE = "run.json"
SCORES_FILE = "scores.json"


class UpstreamError(RuntimeError):
    pass


@dataclass(frozen=True)
class Command:
    """One subprocess: arguments plus the environment variables it adds."""

    argv: list[str]
    env: dict[str, str]


def require_upstream(cfg: ExperimentConfig) -> Path:
    """Return the upstream folder, or explain how to get it."""
    root = Path(cfg.upstream.dir)
    for rel in ("eval/inference.py", "eval/get_score.py"):
        if not (root / rel).is_file():
            raise UpstreamError(
                f"{root / rel} not found. Fetch the pinned upstream code with "
                f"`git submodule update --init {root}`."
            )
    return root


def upstream_commit(cfg: ExperimentConfig) -> str | None:
    """The checked-out upstream commit, or None if it cannot be read."""
    try:
        res = subprocess.run(
            ["git", "-C", cfg.upstream.dir, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def prediction_files(run_dir: Path, proc_total: int) -> list[Path]:
    """Upstream writes ``<output_path minus .json><proc_id>.json``: outputs0.json, …"""
    return [run_dir / f"outputs{i}.json" for i in range(proc_total)]


def inference_commands(
    cfg: ExperimentConfig, *, model: str, question_file: Path, run_dir: Path, script: Path | None
) -> list[Command]:
    """One command per GPU process, as ``eval/run-timeomini_test.sh`` builds them."""
    inf = cfg.inference
    script = script or Path(cfg.upstream.dir) / "eval" / "inference.py"
    cmds = []
    for proc_id, gpu in enumerate(inf.gpu_ids):
        argv = [
            inf.python_bin,
            str(script),
            "--model_dir", MODELS[model],
            "--test_file", str(question_file),
            "--output_path", str(run_dir / "outputs.json"),
            "--proc_total", str(cfg.proc_total),
            "--proc_id", str(proc_id),
            "--batch_size", str(inf.batch_size),
            "--parallel_size", str(inf.parallel_size),
            "--max_model_len", str(inf.max_model_len),
            "--gpu_memory_utilization", str(inf.gpu_memory_utilization),
            "--dtype", inf.dtype,
        ]  # fmt: skip
        if inf.language_model_only:
            argv.append("--language_model_only")
        if inf.enforce_eager:
            argv.append("--enforce_eager")
        env = {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "HF_HUB_CACHE": str(Path(cfg.model.cache_dir).resolve()),
        }
        cmds.append(Command(argv, env))
    return cmds


def score_command(cfg: ExperimentConfig, *, model: str, run_dir: Path) -> Command:
    script = Path(cfg.upstream.dir) / "eval" / "get_score.py"
    argv = [
        cfg.inference.python_bin,
        str(script),
        "--input_path", str(run_dir / "outputs.json"),
        "--output_path", str(run_dir / SCORES_FILE),
        "--proc_total", str(cfg.proc_total),
        "--model_name", model,
    ]  # fmt: skip
    return Command(argv, {})


def pick_limited(questions: Sequence[Question], n: int) -> list[Question]:
    """``n`` questions, cycling through the groups in file order (the first question of each
    group, then the second, …), so a test run touches every group.

    A group is a task **and** a ``source_category``. TimeOmni questions have no category, so
    they group by task exactly as before. A converted benchmark (Extension B) gives every
    question ``task_type = scenario_understanding``; without the category, a file sorted by id
    would give ``n`` questions of its first category only.
    """
    groups: dict[tuple[str, str | None], list[Question]] = {}
    for q in questions:
        groups.setdefault((q.task_type, q.source_category), []).append(q)
    picked: list[Question] = []
    while len(picked) < n and any(groups.values()):
        for qs in groups.values():
            if qs and len(picked) < n:
                picked.append(qs.pop(0))
    return picked


def limited_questions(cfg: ExperimentConfig, question_file: Path) -> Path:
    """For ``inference.limit = N``: a copy with N questions from :func:`pick_limited`."""
    n = cfg.inference.limit
    if n <= 0:
        return question_file
    picked = pick_limited(read_questions(question_file), n)
    out = Path(cfg.data.question_dir) / f"{question_file.stem}_first{n}.json"
    write_questions(out, picked)
    return out


def run_settings(
    cfg: ExperimentConfig, *, split: str, model: str, question_file: Path, prefill: bool
) -> RunSettings:
    c, inf = cfg.condition, cfg.inference
    return RunSettings.model_validate(
        {
            "experiment": f"{cfg.experiment.id}_{cfg.experiment.name}",
            "person": cfg.experiment.person,
            "extension": c.extension,
            "condition": c.name,
            "level": c.level,
            "seed": c.seed,
            "benchmark": cfg.data.benchmark,
            "split": split,
            "model": model,
            "model_id": MODELS[model],
            "question_file": str(question_file),
            "question_sha256": file_sha256(question_file),
            "n_questions": len(read_questions(question_file)),
            "prefill": prefill,
            "upstream_commit": upstream_commit(cfg),
            "inference": {
                "max_model_len": inf.max_model_len,
                "batch_size": inf.batch_size,
                "dtype": inf.dtype,
                "gpu_memory_utilization": inf.gpu_memory_utilization,
                "parallel_size": inf.parallel_size,
                "proc_total": cfg.proc_total,
                "language_model_only": inf.language_model_only,
            },
            "decoding": {**DECODING, "max_tokens": inf.max_model_len},
        }
    )


def prepare_run_dir(run_dir: Path, settings: RunSettings) -> RunSettings:
    """Create ``run.json``, or check that an existing run used exactly these settings."""
    path = run_dir / RUN_FILE
    if not path.exists():
        atomic_write(path, settings.model_dump_json(indent=2))
        return settings
    old = RunSettings.model_validate_json(path.read_text(encoding="utf-8"))
    new_id, old_id = settings.identity(), old.identity()
    diff = sorted(k for k in new_id if new_id[k] != old_id.get(k))
    if diff:
        raise UpstreamError(
            f"{run_dir} was started with different settings ({', '.join(diff)}). Upstream "
            "resumes by line count, so the outputs would mix. Use a new experiment id / "
            "output.dir, or delete that run directory on purpose."
        )
    return old


def count_answers(run_dir: Path, proc_total: int) -> int:
    n = 0
    for p in prediction_files(run_dir, proc_total):
        if p.exists():
            n += sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    return n


def run_commands(cmds: list[Command]) -> None:
    """Start every process (one per GPU), wait for all, fail if any failed."""
    procs = []
    for cmd in cmds:
        log.info("running: %s", " ".join(cmd.argv))
        procs.append(subprocess.Popen(cmd.argv, env={**os.environ, **cmd.env}))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise UpstreamError(f"upstream process(es) failed with exit codes {codes}")


def run_inference(
    cfg: ExperimentConfig, *, split: str, model: str, question_file: Path, script: Path | None
) -> Path:
    """Run (or resume) one model on one question file; return the run directory."""
    require_upstream(cfg)
    if script is not None and not script.is_file():
        raise UpstreamError(f"inference script {script} not found")
    question_file = limited_questions(cfg, question_file)
    run_dir = run_path(cfg, split, model)
    settings = prepare_run_dir(
        run_dir,
        run_settings(
            cfg, split=split, model=model, question_file=question_file, prefill=script is not None
        ),
    )
    done = count_answers(run_dir, cfg.proc_total)
    if done >= settings.n_questions:
        log.info("%s: complete (%d answers), skipping", run_dir, done)
        return run_dir
    if done:
        log.info("%s: resuming after %d of %d answers", run_dir, done, settings.n_questions)
    start = time.monotonic()
    try:
        run_commands(
            inference_commands(
                cfg, model=model, question_file=question_file, run_dir=run_dir, script=script
            )
        )
    finally:
        spent = (time.monotonic() - start) / 60
        updated = settings.model_copy(update={"runtime_min": settings.runtime_min + spent})
        atomic_write(run_dir / RUN_FILE, updated.model_dump_json(indent=2))
    return run_dir


def run_score(cfg: ExperimentConfig, *, split: str, model: str) -> Path:
    """Score a finished run with upstream ``get_score.py``; return ``scores.json``."""
    require_upstream(cfg)
    run_dir = run_path(cfg, split, model)
    settings = load_run_settings(run_dir)
    done = count_answers(run_dir, cfg.proc_total)
    if done < settings.n_questions:
        raise UpstreamError(
            f"{run_dir}: only {done} of {settings.n_questions} answers; finish t3-infer first"
        )
    check_question_file(settings)
    check_answers_unchanged(run_dir)
    run_commands([score_command(cfg, model=model, run_dir=run_dir)])
    write_manifest(run_dir)
    return run_dir / SCORES_FILE


def check_question_file(settings: RunSettings) -> None:
    """The question file of a run, if it is on this machine, is still the one that was run.

    Runs are often scored on another machine than the one that made them (Colab → laptop), so
    a missing file is only reported.
    """
    path = Path(settings.question_file)
    if not path.is_file():
        log.info("%s is not on this machine: its hash is not checked", path)
        return
    found = file_sha256(path)
    if found != settings.question_sha256:
        raise UpstreamError(
            f"{path} changed after the run: SHA-256 {found[:12]}…, run.json has "
            f"{settings.question_sha256[:12]}…. Restore the file the run used."
        )


def load_run_settings(run_dir: Path) -> RunSettings:
    path = run_dir / RUN_FILE
    if not path.exists():
        raise UpstreamError(f"{path} not found: run t3-infer first")
    return RunSettings.model_validate_json(path.read_text(encoding="utf-8"))


def result_rows(cfg: ExperimentConfig, run_dir: Path) -> list[ResultRow]:
    """Turn ``scores.json`` + ``run.json`` into rows of the shared results table."""
    settings = load_run_settings(run_dir)
    summary, _ = read_scores(run_dir / SCORES_FILE)
    variant = cfg.results.score
    rows = []
    for task, s in summary.items():
        if task == "overall" or s.total_samples == 0:
            continue
        rows.append(_row(settings, task, s, variant))
    return rows


def _row(settings: RunSettings, task: str, s: TaskScore, variant: str) -> ResultRow:
    is_mae = task == FORECAST_TASK
    raw = s.valid_score if variant == "valid" else s.overall_score
    return ResultRow.model_validate(
        {
            "person": settings.person,
            "model": settings.model,
            "benchmark": settings.benchmark,
            "extension": settings.extension,
            "condition": settings.condition,
            "level": settings.level,
            "seed": settings.seed,
            "task": task,
            "split": settings.split,
            "n": s.total_samples,
            "metric": f"{'mae' if is_mae else 'acc'}_{variant}",
            "score": round(raw if is_mae else raw * 100, 4),
            "success_rate": round(s.success_rate * 100, 4),
            "runtime_min": round(settings.runtime_min, 2),
        }
    )
