"""CI guard: nothing forbidden is tracked, and the three guard layers agree.

The block list lives in ``.pre-commit-config.yaml`` (local ``language: fail`` hooks). This test
reads it from there, so the hooks and the test cannot drift, and checks the same example paths
against ``.gitignore`` with ``git check-ignore``. It also checks that no committed file links
into the local-only planning folder.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _hooks() -> list[dict]:
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = [h for r in cfg["repos"] if r["repo"] == "local" for h in r["hooks"]]
    return [h for h in hooks if h.get("language") == "fail"]


HOOKS = _hooks()


def blocked_by(path: str) -> list[str]:
    """Ids of the hooks that would reject ``path`` (pre-commit uses ``re.search``)."""
    return [
        h["id"]
        for h in HOOKS
        if re.search(h["files"], path) and not (h.get("exclude") and re.search(h["exclude"], path))
    ]


def _git(*args: str) -> subprocess.CompletedProcess:
    if shutil.which("git") is None:
        pytest.skip("git not available")
    res = subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)
    if res.returncode == 128:
        pytest.skip("not a git repository")
    return res


def git_ignores(path: str) -> bool:
    return _git("check-ignore", "-q", "--no-index", path).returncode == 0


BLOCKED = [
    "CLAUDE.md",
    "claude.md",
    "src/timeomni_t3/CLAUDE.md",
    "CLAUDE.local.md",
    ".claude/settings.local.json",
    ".claude/agents/reviewer.md",
    "plan/task-division.md",
    "plan/drafts/notes.txt",
    "data/raw/timeomni/timeomni1_id_test.json",
    "data/raw/tsaqa/README",
    "data/questions/timeomni_id_stratified75_seed42.json",
    "data/processed/x.txt",
    "outputs/E0_reproduction/run.json",
    "outputs/E0_reproduction/log.txt",
    "third_party/TimeOmni-1/data/timeomni1_ood_test.json",
    "third_party/TimeOmni-1/answer/timeomni1_test/id_outputs0.json",
    ".hf/models--anton-hugging--TimeOmni-1-7B/refs/main",
    "third_party/.hf/hub/version.txt",
    ".cache/vllm/config.txt",
    "notes/parsa/domains.csv",
    "notes/parsa/domains.CSV",
    "results/other.csv",
    "data/splits/sample.json",
    "x/sample.jsonl",
    "table.parquet",
    "sheet.XLSX",
    "model.safetensors",
    "checkpoint/model.BIN",
    "weights.pt",
    "q4.gguf",
    "papers/timeomni-1.pdf",
    ".env",
    "configs/.env",
    ".env.local",
    ".ENV",
]

ALLOWED = [
    "results/results.csv",
    "outputs/.gitkeep",
    "data/splits/.gitkeep",
    "data/splits/timeomni_stratified75_seed42.txt",
    "data/README.md",
    "data/download_timeomni.sh",
    ".env.example",
    "report/figures/accuracy_by_task.pdf",
    "report/figures/accuracy_by_task.png",
    "report/main.pdf",
    "notes/parsa/README.md",
    "notes/nioosha/plan-for-prefill.md",
    "configs/e0_reproduction.yaml",
    "notebooks/reproducibility_demo.ipynb",
    "src/timeomni_t3/cli.py",
    "README.md",
    "planning.md",
]


def test_hooks_exist_and_are_case_insensitive():
    assert {h["id"] for h in HOOKS} >= {"no-local-context", "no-data-dirs", "no-data-files",
                                        "no-model-files", "no-env"}  # fmt: skip
    for h in HOOKS:
        assert h["files"].startswith("(?i)"), h["id"]


@pytest.mark.parametrize("path", BLOCKED)
def test_blocked_by_hooks_and_ignored_by_git(path):
    assert blocked_by(path), f"{path}: no pre-commit hook blocks it"
    assert git_ignores(path), f"{path}: not in .gitignore"


@pytest.mark.parametrize("path", ALLOWED)
def test_allowed_by_hooks_and_not_ignored(path):
    assert not blocked_by(path), f"{path}: blocked by {blocked_by(path)}"
    assert not git_ignores(path), f"{path}: ignored by .gitignore"


def test_no_forbidden_files_tracked():
    tracked = _git("ls-files").stdout.splitlines()
    bad = {f: blocked_by(f) for f in tracked if blocked_by(f)}
    assert not bad, f"these files must not be committed: {bad}"


PLAN_LINK = re.compile(r"(?<![\w./-])plan/[\w-]")


def test_no_links_into_the_local_plan_folder():
    """The planning folder stays local, so committed files must not point into it."""
    files = _git("ls-files", "--cached", "--others", "--exclude-standard").stdout.splitlines()
    me = Path(__file__).relative_to(ROOT).as_posix()
    bad = []
    for f in files:
        path = ROOT / f
        if f == me or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        bad += [f"{f}: {m.group(0)}" for m in PLAN_LINK.finditer(text)]
    assert not bad, f"links to local-only plan files: {bad}"
