"""Figure of the TSRBench runs, Extension B (P2-08, owner: Parsa).

Accuracy of both models in the three conditions, on the 6 tasks that have all three (causal is
not one of them), with the two baselines. The numbers are those of table 1 in
``notes/parsa/p2-08-tsrbench-tables.md``. The intervals are for each accuracy alone: whether two
conditions differ is a paired question (tables 2 and 3), overlapping intervals don't answer it.

Run: ``python -m timeomni_t3.parsa.tsrbench_figure`` (needs matplotlib, extra ``analysis``).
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
from timeomni_t3.parsa.tsrbench_analysis import (
    CONDITION_LABEL,
    CONDITIONS,
    LABEL,
    MODELS,
    SHARED,
    AnalysisError,
    Data,
    chance,
    correct,
    group_ids,
    load,
    top_letter,
)
from timeomni_t3.shared import stats

DEFAULT_OUT = "notes/parsa/assets/p2-08-tsrbench-conditions.svg"

# Colour-blind safe pair; the marker shape also tells the models apart (black-and-white print).
STYLE = {"timeomni-1-7b": ("#257de0", "o"), "qwen2.5-7b-instruct": ("#f47230", "s")}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
OFFSET = 0.13  # half the distance between the two models of one condition
Y_MAX = 50


@dataclass(frozen=True)
class Point:
    model: str
    condition: str
    accuracy: float  # percent, like the interval
    low: float
    high: float


def points(data: Data) -> list[Point]:
    ids = group_ids(data, SHARED)
    s = data.cfg.stats
    out = []
    for m in MODELS:
        for c in CONDITIONS:
            acc, low, high = stats.mean_ci(
                correct(data, m, c, ids),
                n=s.bootstrap_samples,
                level=s.ci_level,
                seed=data.cfg.experiment.seed,
            )
            out.append(Point(m, c, 100 * acc, 100 * low, 100 * high))
    return out


def draw(data: Data) -> Any:
    """The matplotlib figure (loaded here, so the rest of the package works without it)."""
    figure = importlib.import_module("matplotlib.figure").Figure(
        figsize=(6.4, 3.8), layout="constrained"
    )
    ax = figure.subplots()
    everything = points(data)
    for m, side in zip(MODELS, (-OFFSET, OFFSET), strict=True):
        color, marker = STYLE[m]
        own = [p for p in everything if p.model == m]
        x = [k + side for k in range(len(own))]
        y = [p.accuracy for p in own]
        spread = [[p.accuracy - p.low for p in own], [p.high - p.accuracy for p in own]]
        ax.errorbar(
            x, y, yerr=spread, fmt=marker, color=color, markersize=8, elinewidth=2,
            label=LABEL[m], zorder=3,
        )  # fmt: skip
        for xk, yk in zip(x, y, strict=True):
            ax.annotate(
                f"{yk:.1f}", (xk, yk), (-8 if side < 0 else 8, 0), textcoords="offset points",
                ha="right" if side < 0 else "left", va="center", color=INK, fontsize=9.5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )  # fmt: skip

    ids = group_ids(data, SHARED)
    questions = [data.questions[i] for i in ids]
    right = len(CONDITIONS) - 0.5
    for name, value in (
        ("chance", chance(questions)),
        ("most common\nletter", top_letter(questions)),
    ):
        ax.axhline(value, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(
            f"{name} {value:.1f}", (right, value), (6, 0), textcoords="offset points",
            ha="left", va="center", color=MUTED, fontsize=8.5,
        )  # fmt: skip

    ax.set_xlim(-0.5, right)
    ax.set_ylim(0, max(Y_MAX, *(p.high for p in everything)))
    ax.set_xticks(range(len(CONDITIONS)), [CONDITION_LABEL[c] for c in CONDITIONS])
    ax.set_ylabel("accuracy (%), invalid = wrong", color=MUTED)
    ax.set_title(
        f"TSRBench: the same {len(ids)} questions ({SHARED}), "
        f"{100 * data.cfg.stats.ci_level:.0f} % intervals",
        loc="left", fontsize=10, color=INK, pad=26,
    )  # fmt: skip
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, labelcolor=INK,
        fontsize=9.5, borderaxespad=0.2, handletextpad=0.4,
    )  # fmt: skip
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.tick_params(axis="x", labelcolor=INK, labelsize=10)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(MUTED)
    return figure


def svg(data: Data) -> str:
    """The same data always gives the same text (no date, fixed ids, no trailing spaces)."""
    buffer = io.StringIO()
    with importlib.import_module("matplotlib").rc_context({"svg.hashsalt": "p2-08"}):
        draw(data).savefig(buffer, format="svg", facecolor="white", metadata={"Date": None})
    return "\n".join(line.rstrip() for line in buffer.getvalue().splitlines()) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2-08 TSRBench figure (Parsa).")
    ap.add_argument("--config", default="configs/e6_tsrbench.yaml")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    try:
        text = svg(load(load_config(args.config, args.set)))
    except AnalysisError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    atomic_write(Path(args.out), text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
