"""P4-01 · Reproduction analysis for Task 4 (decision making), from E0 scored runs.

Reads each model × split run of the reproduction (``run.json`` + ``scores.json``), checks that the
run answered the official questions, and writes one Markdown report plus a JSON copy:

* our accuracy and success rate next to the official ones, both models, ID and OOD;
* the breakdown by domain, gold letter, peak price and the month of the load history. All
  official Task 4 questions share one domain (``energy_battery_arbitrage``), so the domain table
  has one row per run; price and month are the properties that vary.
* two reference points per run: chance (one over the number of options, averaged over the
  questions) and always answering the most common gold letter;
* the predicted letter among valid answers, to show whether a model favours one option. A valid
  answer that is not a single letter (e.g. ``Option B``) is graded wrong by ``get_score.py`` and
  counted separately;
* a reproducible sample of about 30 wrong answers for the error-type analysis.

Every answer falls in exactly one class:

* ``correct``: valid and right (``reward = 1``);
* ``incorrect``: valid and wrong;
* ``invalid_empty``: no output (``get_score.py`` gives 0 and invalid);
* ``invalid_unextracted``: an output without an extractable answer;
* ``missing``: an official question with no scored answer.

The official numbers count valid answers only, so ``acc_valid`` is the comparable one. ``acc_all``
also counts invalid and missing answers as wrong, over the official number of questions.

Checks (any failure raises :class:`AnalysisError`):

* ``run.json`` must describe a reproduction run (``timeomni``, condition ``original``) of the
  expected model and split;
* the official file must be dataset revision ``a9ee07f``, and every scored answer must match its
  original question exactly (:func:`timeomni_t3.shared.stats.check_against_originals`);
* every Task 4 question appears at most once. A missing question is an error, unless
  ``allow_missing`` is set, and then it is counted and reported. If every answer is missing,
  ``success_rate`` and ``acc_valid`` are undefined (``None``);
* ``scores.json`` must contain a Task 4 summary, and it must agree with the items (count, success
  rate, valid score). A run without one is refused even with ``allow_missing``: that option covers
  missing answers inside an existing Task 4 result, while an absent summary is a structural
  input problem, so the run's Task 4 result cannot be checked.

Run: ``python -m timeomni_t3.hamidreza.task4_analysis --config configs/e0_reproduction.yaml``.
It writes to ``<run dir>/task4_analysis/`` (under ``outputs/``, not tracked) and never touches
the results CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from timeomni_t3.common.config import ExperimentConfig, load_config
from timeomni_t3.common.paths import run_path
from timeomni_t3.common.records import atomic_write, read_scores
from timeomni_t3.common.schema import Question, ScoredItem
from timeomni_t3.common.upstream import SCORES_FILE
from timeomni_t3.shared import stats

TASK = "decision_making"
# README, official numbers table (accuracy / success rate %, valid answers only), and the
# official test set at revision a9ee07f (188 ID and 273 OOD Task 4 questions).
OFFICIAL: dict[tuple[str, str], tuple[float, float]] = {
    ("timeomni-1-7b", "id"): (47.9, 100.0),
    ("timeomni-1-7b", "ood"): (58.9, 100.0),
    ("qwen2.5-7b-instruct", "id"): (25.5, 100.0),
    ("qwen2.5-7b-instruct", "ood"): (24.9, 100.0),
}
OFFICIAL_N: dict[str, int] = {"id": 188, "ood": 273}
CLASSES = ("correct", "incorrect", "invalid_empty", "invalid_unextracted", "missing")
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
_PEAK = re.compile(r"Peak rate ([\d.]+) \$/kWh")
_MONTH = re.compile(r"from (\d{4}-\d{2})-\d{2}")
_OPTION = re.compile(r"(?m)^([A-Z]): ")
_LETTER = re.compile(r"[A-Z]")
_NON_LETTER = re.compile(r"[^a-zA-Z\s]")


class AnalysisError(ValueError):
    """The scored runs can't be analysed as they are (wrong run, file or question set)."""


@dataclass(frozen=True)
class Answer:
    """One official Task 4 question and what the run did with it."""

    question: Question
    item: ScoredItem | None
    cls: str

    @property
    def predicted(self) -> str:
        if self.item is None:
            return ""
        # The first tag, as upstream ``eval/utils.py`` ``extract_answer`` (``re.search``) grades it.
        m = _ANSWER.search(self.item.pred_rat)
        return m.group(1).strip() if m else ""

    @property
    def letter(self) -> str | None:
        """The predicted letter of a valid answer, ``other`` if it isn't one letter."""
        if self.cls not in ("correct", "incorrect"):
            return None
        # As upstream ``compute_reward``: drop everything but letters and spaces, then compare
        # ``strip().upper()`` with the gold letter, so ``B.`` and ``(B)`` count as ``B``.
        p = _NON_LETTER.sub("", self.predicted).strip().upper()
        return p if _LETTER.fullmatch(p) else "other"


def classify(item: ScoredItem | None) -> str:
    if item is None:
        return "missing"
    if not item.is_valid:
        empty = stats.is_empty_output(item.pred_rat)
        return "invalid_empty" if empty else "invalid_unextracted"
    return "correct" if item.reward == 1.0 else "incorrect"


def peak_rate(q: Question) -> str:
    m = _PEAK.search(q.problem)
    return m.group(1) if m else "unknown"


def history_month(q: Question) -> str:
    m = _MONTH.search(q.problem)
    return m.group(1) if m else "unknown"


def options(q: Question) -> list[str]:
    letters = _OPTION.findall(q.problem)
    if not letters:
        raise AnalysisError(f"{q.question_id}: no answer options found in the problem")
    return letters


def baselines(answers: Sequence[Answer]) -> dict[str, Any]:
    """Chance and the most-common-gold-letter accuracy, over all official questions (percent)."""
    n = len(answers)
    gold = Counter(a.question.response for a in answers)
    top = max(gold.values(), default=0)
    return {
        "chance": 100 * sum(1 / len(options(a.question)) for a in answers) / n if n else None,
        "majority": 100 * top / n if n else None,
        "majority_letters": sorted(g for g, c in gold.items() if c == top),
    }


def predicted_letters(answers: Sequence[Answer]) -> dict[str, int]:
    """How often each letter (or ``other``) was predicted among valid answers."""
    c = Counter(a.letter for a in answers if a.letter is not None)
    return dict(sorted(c.items(), key=lambda kv: (kv[0] == "other", kv[0])))


def load_run(
    cfg: ExperimentConfig, run_dir: Path, *, model: str, split: str, allow_missing: bool
) -> list[Answer]:
    """Check one run against the official questions and classify its Task 4 answers."""
    scores = run_dir / SCORES_FILE
    if not scores.is_file():
        raise AnalysisError(f"{scores} not found: score the run first (t3-score)")
    run = stats.read_run(scores)
    got = (run.benchmark, run.condition, run.model, run.split)
    if got != ("timeomni", "original", model, split):
        raise AnalysisError(
            f"{run_dir}: run.json says benchmark/condition/model/split = {got}, "
            f"expected ('timeomni', 'original', {model!r}, {split!r})"
        )
    _, _, originals = stats.load_originals(cfg, run)
    summary, items = read_scores(scores)
    stats.check_against_originals(items, originals, side=str(run_dir), unchanged_problem=True)
    task_items = [x for x in items if x.task_type == TASK]
    expected = [q for q in originals.values() if q.task_type == TASK]
    if len(expected) != OFFICIAL_N[split]:
        raise AnalysisError(
            f"{split}: {len(expected)} official Task 4 questions, expected {OFFICIAL_N[split]}"
        )
    by_id = {x.question_id: x for x in task_items}
    answers = [
        Answer(q, by_id.get(q.question_id), classify(by_id.get(q.question_id))) for q in expected
    ]
    n_missing = sum(a.cls == "missing" for a in answers)
    if n_missing and not allow_missing:
        raise AnalysisError(
            f"{run_dir}: {n_missing} of {len(expected)} Task 4 questions have no scored answer "
            "(pass --allow-missing to report them as missing instead)"
        )
    _check_summary(summary.get(TASK), task_items, run_dir)
    return answers


def _check_summary(s: Any, items: Sequence[ScoredItem], run_dir: Path) -> None:
    """``scores.json``'s own Task 4 line must agree with its items."""
    if s is None:
        raise AnalysisError(
            f"{run_dir}: scores.json has no {TASK} summary, so its Task 4 result can't be "
            "checked (--allow-missing covers missing answers, not a missing Task 4 section)"
        )
    n, valid = len(items), [x for x in items if x.is_valid]
    vscore = sum(x.reward for x in valid) / len(valid) if valid else 0.0
    ok = (
        s.total_samples == n
        and s.valid_samples == len(valid)
        and math.isclose(s.success_rate, len(valid) / n if n else 0.0, abs_tol=1e-9)
        and math.isclose(s.valid_score, vscore, abs_tol=1e-9)
    )
    if not ok:
        raise AnalysisError(
            f"{run_dir}: the {TASK} summary in scores.json disagrees with its items"
        )


def summarise(answers: Sequence[Answer]) -> dict[str, Any]:
    """Counts per class plus the three rates (percent; None when undefined).

    ``success_rate`` is valid / answered, as ``get_score.py``; ``acc_all`` is correct / all
    official questions, so missing answers stay visible.
    """
    c = Counter(a.cls for a in answers)
    n = len(answers)
    valid = c["correct"] + c["incorrect"]
    answered = n - c["missing"]  # get_score.py only sees the answered items
    return {
        "n": n,
        **{k: c[k] for k in CLASSES},
        "acc_valid": 100 * c["correct"] / valid if valid else None,
        "acc_all": 100 * c["correct"] / n if n else None,
        "success_rate": 100 * valid / answered if answered else None,
    }


def wrong_sample(
    runs: dict[tuple[str, str], list[Answer]], *, k: int = 30, seed: int = 42
) -> list[dict[str, Any]]:
    """About ``k`` wrong answers, spread evenly over the model × split runs.

    The order inside a run is fixed by a hash of ``seed``, model, split and id, so the sample
    doesn't depend on file order and is the same on every machine.
    """
    keys = sorted(runs)
    per = [k // len(keys) + (i < k % len(keys)) for i in range(len(keys))] if keys else []
    out: list[dict[str, Any]] = []
    for (model, split), quota in zip(keys, per, strict=True):
        wrong = [a for a in runs[(model, split)] if a.cls == "incorrect"]
        wrong.sort(key=lambda a: _rank(seed, model, split, a.question.question_id))
        for a in wrong[:quota]:
            out.append(
                {
                    "model": model,
                    "split": split,
                    "question_id": a.question.question_id,
                    "gold": a.question.response,
                    "predicted": a.predicted,
                    "error_type": "",  # filled in by hand
                }
            )
    return out


def _rank(seed: int, *parts: str) -> str:
    return hashlib.sha256(":".join([str(seed), *parts]).encode()).hexdigest()


def _group(a: Answer, key: str) -> str:
    if key == "domain":
        return a.question.domain or "(none)"
    if key == "gold":
        return a.question.response
    if key == "peak_rate":
        return peak_rate(a.question)
    return history_month(a.question)


def breakdown(answers: Sequence[Answer], key: str) -> dict[str, dict[str, Any]]:
    """:func:`summarise` per domain, gold letter, peak price or history month."""
    groups: dict[str, list[Answer]] = {}
    for a in answers:
        groups.setdefault(_group(a, key), []).append(a)
    return {g: summarise(v) for g, v in sorted(groups.items())}


def analyse(cfg: ExperimentConfig, *, out: Path, allow_missing: bool = False, k: int = 30) -> Path:
    runs = {
        (m, s): load_run(cfg, run_path(cfg, s, m), model=m, split=s, allow_missing=allow_missing)
        for m in cfg.model.names
        for s in cfg.data.splits
    }
    result = {
        "runs": {
            f"{m}/{s}": {
                **summarise(a),
                "official_acc_valid": OFFICIAL[(m, s)][0],
                "official_success_rate": OFFICIAL[(m, s)][1],
                "official_n": OFFICIAL_N[s],
                "baselines": baselines(a),
                "predicted_letters": predicted_letters(a),
                "by_domain": breakdown(a, "domain"),
                "by_gold": breakdown(a, "gold"),
                "by_peak_rate": breakdown(a, "peak_rate"),
                "by_month": breakdown(a, "month"),
            }
            for (m, s), a in runs.items()
        },
        "wrong_sample": wrong_sample(runs, k=k, seed=cfg.experiment.seed),
        "seed": cfg.experiment.seed,
    }
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / "task4_analysis.json", json.dumps(result, indent=1))
    path = out / "task4_analysis.md"
    atomic_write(path, render(result))
    return path


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f}"


def _cell(text: str) -> str:
    """Model text made safe for one Markdown table cell (inside a code span)."""
    text = re.sub(r"\s*[\r\n]+\s*", " ", text)
    return text.replace("`", "'").replace("|", "\\|")


def render(result: dict[str, Any]) -> str:
    lines = [
        "# Task 4 (decision making): reproduction vs official",
        "",
        (
            "Accuracy over valid answers (`acc_valid`) is what the paper reports. `acc_all` also "
            "counts invalid and missing answers as wrong, over the official number of questions."
        ),
        "",
        (
            "| run | n | correct | incorrect | invalid (empty) | invalid (no answer) | missing "
            "| acc_valid | official | Δ | acc_all | success % | official success % |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in result["runs"].items():
        delta = None if r["acc_valid"] is None else r["acc_valid"] - r["official_acc_valid"]
        lines.append(
            f"| {name} | {r['n']} | {r['correct']} | {r['incorrect']} | {r['invalid_empty']} "
            f"| {r['invalid_unextracted']} | {r['missing']} | {_pct(r['acc_valid'])} "
            f"| {r['official_acc_valid']:.1f} | {_pct(delta)} | {_pct(r['acc_all'])} "
            f"| {_pct(r['success_rate'])} | {r['official_success_rate']:.1f} |"
        )
    lines += [
        "",
        "## Reference points (all official questions)",
        "",
        "| run | chance % | most common gold letter | its share % |",
        "|---|---|---|---|",
    ]
    for name, r in result["runs"].items():
        b = r["baselines"]
        lines.append(
            f"| {name} | {_pct(b['chance'])} | {', '.join(b['majority_letters'])} "
            f"| {_pct(b['majority'])} |"
        )
    letters = sorted(
        {k for r in result["runs"].values() for k in r["predicted_letters"]} - {"other"}
    )
    lines += [
        "",
        "## Predicted letter (valid answers; `other` = not a single letter, graded wrong)",
        "",
        "| run | " + " | ".join([*letters, "other"]) + " |",
        "|---|" + "---|" * (len(letters) + 1),
    ]
    for name, r in result["runs"].items():
        pl = r["predicted_letters"]
        lines.append(
            f"| {name} | " + " | ".join(str(pl.get(k, 0)) for k in [*letters, "other"]) + " |"
        )
    for key, title in (
        ("by_domain", "domain"),
        ("by_gold", "gold answer"),
        ("by_peak_rate", "peak price ($/kWh)"),
        ("by_month", "month of the load history"),
    ):
        lines += [
            "",
            f"## By {title}",
            "",
            "| run | group | n | acc_valid | success % |",
            "|---|---|---|---|---|",
        ]
        for name, r in result["runs"].items():
            for g, s in r[key].items():
                lines.append(
                    f"| {name} | {g} | {s['n']} | {_pct(s['acc_valid'])} "
                    f"| {_pct(s['success_rate'])} |"
                )
    lines += [
        "",
        f"## Wrong answers for the error analysis (seed {result['seed']})",
        "",
        "| run | question | gold | predicted | error type |",
        "|---|---|---|---|---|",
    ]
    for w in result["wrong_sample"]:
        lines.append(
            f"| {w['model']}/{w['split']} | `{w['question_id']}` | {w['gold']} "
            f"| `{_cell(w['predicted'][:60])}` | |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P4-01 Task 4 reproduction analysis (Hamidreza).")
    ap.add_argument("--config", default="configs/e0_reproduction.yaml")
    ap.add_argument("--out", default=None, help="default: <run dir of the config>/task4_analysis")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--n-wrong", type=int, default=30)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
        path = analyse(
            cfg,
            out=Path(args.out) if args.out else cfg.run_dir / "task4_analysis",
            allow_missing=args.allow_missing,
            k=args.n_wrong,
        )
    except (AnalysisError, stats.PairingError) as e:
        print(f"error: {e}")
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
