"""Figure of the remove-the-numbers runs, Extension A (P2-05, owner: Parsa).

One panel per task (one row per model): accuracy at the three levels, ID and OOD, with chance. The
numbers are those of table 1 in ``notes/parsa/p2-05-no-numbers-tables.md``. The intervals are for
each accuracy alone; whether two levels differ is a paired question (table 2).

Run: ``python -m timeomni_t3.parsa.no_numbers_figure [--allow-missing]`` (needs matplotlib, extra
``analysis``).
"""

from __future__ import annotations

import argparse
import importlib
import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from timeomni_t3.common.config import load_config
from timeomni_t3.common.records import atomic_write
from timeomni_t3.parsa.no_numbers_analysis import (
    LABEL,
    LEVELS,
    TASKS,
    AnalysisError,
    Data,
    chance,
    correct,
    groups,
    load,
)
from timeomni_t3.shared import stats

DEFAULT_OUT = "notes/parsa/assets/p2-05-no-numbers-levels.svg"

# Colour-blind safe pair, not the model colours of the P2-08 figure; the marker shape also tells
# the splits apart (black-and-white print).
STYLE = {"ID": ("#6a4ce2", "o"), "OOD": ("#00b894", "s")}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
OFFSET = 0.12  # half the distance between ID and OOD at one level


@dataclass(frozen=True)
class Point:
    model: str
    task: str
    split: str
    level: str
    accuracy: float  # percent, like the interval
    low: float
    high: float


def points(data: Data) -> list[Point]:
    s = data.cfg.stats
    out = []
    for g in groups(data, both=False):
        for m in data.models:
            for level in LEVELS:
                acc, low, high = stats.mean_ci(
                    correct(data, m, level, g.keys),
                    n=s.bootstrap_samples,
                    level=s.ci_level,
                    seed=data.cfg.experiment.seed,
                )
                out.append(Point(m, g.task, g.split, level, 100 * acc, 100 * low, 100 * high))
    return out


def _panel(ax: Any, own: list[Point], guess: float) -> None:
    for (split, (color, marker)), side in zip(STYLE.items(), (-OFFSET, OFFSET), strict=True):
        line = [p for p in own if p.split == split]
        x = [k + side for k in range(len(line))]
        y = [p.accuracy for p in line]
        spread = [[p.accuracy - p.low for p in line], [p.high - p.accuracy for p in line]]
        ax.errorbar(
            x, y, yerr=spread, fmt=marker, color=color, markersize=7, elinewidth=2, label=split,
            zorder=3,
        )  # fmt: skip
        for xk, yk in zip(x, y, strict=True):
            ax.annotate(
                f"{yk:.1f}", (xk, yk), (-6 if side < 0 else 6, 0), textcoords="offset points",
                ha="right" if side < 0 else "left", va="center", color=INK, fontsize=8.5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            )  # fmt: skip
    ax.axhline(guess, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    # at the bottom, not at the line: the values of a model near chance are there
    ax.annotate(
        f"chance {guess:.1f}", (-0.55, 0), (2, 3), textcoords="offset points", ha="left",
        va="bottom", color=MUTED, fontsize=8.5, zorder=2,
    )  # fmt: skip
    ax.set_xlim(-0.6, len(LEVELS) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(LEVELS)), LEVELS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.tick_params(axis="x", labelcolor=INK, labelsize=9.5)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(MUTED)


def draw(data: Data) -> Any:
    """The matplotlib figure (loaded here, so the rest of the package works without it)."""
    rows = len(data.models)
    figure = importlib.import_module("matplotlib.figure").Figure(
        figsize=(9.6, 0.5 + 3.3 * rows), layout="constrained"
    )
    axes = figure.subplots(rows, len(TASKS), sharey=True, squeeze=False)
    everything = points(data)
    guess = {g.task: 100 * chance(data, g.keys) for g in groups(data) if g.split == "both"}
    for m, row in zip(data.models, axes, strict=True):
        for task, ax in zip(TASKS.values(), row, strict=True):
            _panel(ax, [p for p in everything if (p.model, p.task) == (m, task)], guess[task])
            ax.set_title(f"{task}, {LABEL[m]}", fontsize=10.5, color=INK)
        row[0].set_ylabel("accuracy (%), invalid = wrong", color=MUTED)
    sizes = sorted({len(g.keys) for g in groups(data, both=False)})
    figure.supxlabel(
        f"numbers kept in the question (n = {' or '.join(map(str, sizes))} per point, "
        f"{100 * data.cfg.stats.ci_level:.0f} % intervals)",
        fontsize=9.5, color=MUTED,
    )  # fmt: skip
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside upper left", ncols=2, frameon=False, labelcolor=INK,
        fontsize=9.5, handletextpad=0.4,
    )  # fmt: skip
    return figure


def svg(data: Data) -> str:
    """The same data always gives the same text (no date, fixed ids, no trailing spaces)."""
    buffer = io.StringIO()
    with importlib.import_module("matplotlib").rc_context({"svg.hashsalt": "p2-05"}):
        draw(data).savefig(buffer, format="svg", facecolor="white", metadata={"Date": None})
    return "\n".join(line.rstrip() for line in buffer.getvalue().splitlines()) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2-05 remove-the-numbers figure (Parsa).")
    ap.add_argument("--config", default="configs/e2_no_numbers.yaml")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument(
        "--allow-missing", action="store_true", help="leave out a model that has no runs yet"
    )
    args = ap.parse_args(argv)
    try:
        text = svg(load(load_config(args.config, args.set), allow_missing=args.allow_missing))
    except AnalysisError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    atomic_write(Path(args.out), text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
