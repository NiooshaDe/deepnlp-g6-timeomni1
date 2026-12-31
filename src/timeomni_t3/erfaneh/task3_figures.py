"""P3-02: Deterministic publication-quality SVG figures for Task 3 reproduction analysis.

Generates three self-contained SVG figures from the structured Task 3 analysis output:

1. ``p3-02-mae-comparison.svg`` — two-panel (separate ID / OOD scales) MAE comparison of
   published ``TimeOmni-1-7B``, reproduced ``TimeOmni-1-7B`` (valid and corrected overall),
   and the 24-hour seasonal-naive baseline, showing both item-level and clustered 95% CIs.
2. ``p3-02-paired-diff.svg`` — two-panel paired MAE difference (``TimeOmni-1-7B − 24h baseline``)
   with item-level and clustered 95% CIs and per-question win rates for mutually valid and
   all-answered subsets.
3. ``p3-02-qualitative-errors.svg`` — descriptive horizontal bar chart of the 30-forecast
   qualitative upper-tail error sample (15 ID, 15 OOD; clearly labeled as a qualitative sample,
   not the overall error distribution).

Uses pure-Python SVG generation (no external plotting dependency) so output is byte-for-byte
deterministic across platforms and Python versions.

Usage:
    python -m timeomni_t3.erfaneh.task3_figures --help
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from timeomni_t3.common.config import load_config
from timeomni_t3.common.records import RecordError, atomic_write
from timeomni_t3.erfaneh.task3_analysis import AnalysisError, compute_analysis
from timeomni_t3.shared import stats

DEFAULT_ASSETS_DIR = Path("notes/erfaneh/assets")

# Color-blind-safe palette aligned with PRs #80 and #81; marker shapes also distinguish series.
BLUE = "#257de0"
NAVY = "#1b4f8a"
TEAL = "#00b894"
ORANGE = "#f47230"
INK = "#191919"
MUTED = "#5c6470"
GRID = "#e5e8ec"
BG = "#ffffff"
FONT = "DejaVu Sans, Liberation Sans, Arial, Helvetica, sans-serif"


@dataclass(frozen=True)
class QualitativeCategory:
    """One error category in the 30-forecast qualitative upper-tail sample."""

    label: str
    id_count: int
    ood_count: int

    @property
    def total(self) -> int:
        return self.id_count + self.ood_count


# Verified counts from manual inspection of the 30-forecast qualitative sample (seed 42).
QUALITATIVE_SAMPLE_COUNTS: tuple[QualitativeCategory, ...] = (
    QualitativeCategory("Diurnal phase / clock-hour shift", 5, 10),
    QualitativeCategory("Upward scale drift / event overshoot", 4, 4),
    QualitativeCategory("Timing / shape mismatch", 3, 1),
    QualitativeCategory("Under-prediction / damped amplitude", 2, 0),
    QualitativeCategory("Missed scheduled event spike", 1, 0),
)


def _nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Choose clean, evenly spaced axis ticks covering ``[lo, hi]``."""
    span = max(hi - lo, 1e-6)
    raw_step = span / max(target - 1, 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = mag * (1.0 if norm <= 1.2 else 2.0 if norm <= 2.5 else 5.0 if norm <= 6.0 else 10.0)
    start = math.floor(lo / step) * step
    end = math.ceil(hi / step) * step
    ticks: list[float] = []
    cur = start
    while cur <= end + step * 1e-6:
        ticks.append(0.0 if abs(cur) < 1e-9 else round(cur, 6))
        cur += step
    return ticks


def _fmt_tick(v: float) -> str:
    return f"{round(v)}" if math.isclose(v, round(v), abs_tol=1e-6) else f"{v:.1f}"


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 11.0,
    fill: str = INK,
    weight: str = "normal",
    anchor: str = "start",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size:.1f}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(content)}</text>'
    )


def _marker(shape: str, cx: float, cy: float, r: float, color: str) -> str:
    if shape == "circle":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" />'
    if shape == "square":
        s = r * 1.75
        return (
            f'<rect x="{cx - s / 2:.1f}" y="{cy - s / 2:.1f}" '
            f'width="{s:.1f}" height="{s:.1f}" fill="{color}" />'
        )
    if shape == "diamond":
        d = r * 1.25
        pts = (
            f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} "
            f"{cx:.1f},{cy + d:.1f} {cx - d:.1f},{cy:.1f}"
        )
        return f'<polygon points="{pts}" fill="{color}" />'
    # upward triangle
    h = r * 1.35
    w = r * 1.3
    pts = f"{cx:.1f},{cy - h:.1f} {cx + w:.1f},{cy + h * 0.85:.1f} {cx - w:.1f},{cy + h * 0.85:.1f}"
    return f'<polygon points="{pts}" fill="{color}" />'


def _svg_wrap(width: int, height: int, body: Sequence[str]) -> str:
    header = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'  <rect width="{width}" height="{height}" fill="{BG}" />'
    )
    lines = [header, *(f"  {el}" for el in body), "</svg>"]
    return "\n".join(line.rstrip() for line in lines) + "\n"


def _require_run(result: dict[str, Any], key: str) -> dict[str, Any]:
    run = result.get("runs", {}).get(key)
    if not isinstance(run, dict) or run.get("status") == "pending" or not run.get("summary"):
        raise AnalysisError(f"cannot render figure: scored run {key!r} is missing or pending")
    return run


def render_mae_comparison_svg(result: dict[str, Any], *, model: str = "timeomni-1-7b") -> str:
    """Render two-panel (separate ID & OOD scales) MAE comparison SVG."""
    id_run = _require_run(result, f"{model}/id")
    ood_run = _require_run(result, f"{model}/ood")
    level_pct = round(100 * result.get("ci_level", 0.95))

    width, height = 880, 420
    body: list[str] = [
        _text(
            28,
            32,
            "Task 3 (Event-Aware Forecasting): TimeOmni-1-7B vs Published & 24h Seasonal-Naive",
            size=14.5,
            weight="bold",
        ),
        _text(
            28,
            51,
            "Separate MAE scales for ID (NYC taxi counts) and OOD (electricity load); "
            "lower is better. Qwen2.5-7B-Instruct E0 runs pending.",
            size=10.5,
            fill=MUTED,
        ),
        # Legend strip
        _marker("diamond", 34, 72, 4.5, MUTED),
        _text(44, 76, "Published (valid)", size=9.8, fill=INK),
        _marker("circle", 162, 72, 4.5, BLUE),
        _text(172, 76, "TimeOmni (valid)", size=9.8, fill=INK),
        _marker("square", 290, 72, 4.5, NAVY),
        _text(300, 76, "TimeOmni (overall)", size=9.8, fill=INK),
        _marker("triangle", 434, 72, 4.5, TEAL),
        _text(444, 76, "24h seasonal-naive (valid)", size=9.8, fill=INK),
        f'<line x1="612" y1="72" x2="634" y2="72" stroke="{INK}" stroke-width="3.2" />',
        _text(640, 76, f"Item {level_pct}% CI", size=9.5, fill=MUTED),
        f'<line x1="726" y1="72" x2="748" y2="72" stroke="{INK}" stroke-width="1.4" />',
        f'<line x1="726" y1="68" x2="726" y2="76" stroke="{INK}" stroke-width="1.4" />',
        f'<line x1="748" y1="68" x2="748" y2="76" stroke="{INK}" stroke-width="1.4" />',
        _text(754, 76, f"Cluster {level_pct}% CI", size=9.5, fill=MUTED),
    ]

    panels = [
        (
            "ID: NYC Taxi",
            id_run,
            66.0,
            418.0,
            "MAE (taxi counts / hour)",
        ),
        (
            "OOD: Electricity Load",
            ood_run,
            492.0,
            848.0,
            "MAE (electricity load units)",
        ),
    ]
    top, bottom = 114.0, 342.0

    for title, run, left, right, ylabel in panels:
        s = run["summary"]
        cl = run["clustered_ci"]
        sn = run["seasonal_naive"]["mutually_valid"]
        paper = float(run["official_mae"])
        paper_sr = float(run["official_success_rate"])
        items = [
            (f"Paper\n(valid {paper_sr:.1f}%)", "diamond", MUTED, paper, None, None),
            (
                f"TimeOmni\n(valid n={s['valid']})",
                "circle",
                BLUE,
                float(s["valid_mae"]),
                cl["valid_mae_item_ci"],
                cl["valid_mae_cluster_ci"],
            ),
            (
                f"TimeOmni\n(all n={s['answered']})",
                "square",
                NAVY,
                float(s["corrected_overall_mae"]),
                cl["corrected_overall_mae_item_ci"],
                cl["corrected_overall_mae_cluster_ci"],
            ),
            (
                f"24h naive\n(valid n={sn['n']})",
                "triangle",
                TEAL,
                float(sn["baseline_mae"]),
                sn["baseline_item_ci"],
                sn["baseline_cluster_ci"],
            ),
        ]
        ymax_data = max(
            paper,
            *(val for _, _, _, val, _, _ in items),
            *(ci[1] for _, _, _, _, _, ci in items if ci is not None),
        )
        ticks = _nice_ticks(0.0, ymax_data * 1.12, target=5)
        y_max = ticks[-1]

        def _y(val: float, y_cap: float = y_max) -> float:
            return bottom - (val / y_cap) * (bottom - top)

        cl_txt = (
            f"{cl['n_clusters_valid']} clusters"
            if cl["n_clusters_valid"] == cl["n_clusters_answered"]
            else f"{cl['n_clusters_valid']} valid / {cl['n_clusters_answered']} all clusters"
        )
        sub_title = f"{title} ({cl_txt})"
        body.append(_text(left, top - 14, sub_title, size=11.0, weight="bold"))
        # Y grid & ticks
        for tv in ticks:
            py = _y(tv)
            body.append(
                f'<line x1="{left:.1f}" y1="{py:.1f}" x2="{right:.1f}" y2="{py:.1f}" '
                f'stroke="{GRID}" stroke-width="1.0" />'
            )
            body.append(
                _text(left - 8, py + 3.5, _fmt_tick(tv), size=9.5, fill=MUTED, anchor="end")
            )
        body.append(
            f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}" y2="{bottom:.1f}" '
            f'stroke="{MUTED}" stroke-width="1.1" />'
        )
        # Rotated Y label
        ymid = (top + bottom) / 2
        body.append(
            f'<text x="{left - 44:.1f}" y="{ymid:.1f}" font-family="{FONT}" font-size="10.0" '
            f'fill="{MUTED}" text-anchor="middle" '
            f'transform="rotate(-90 {left - 44:.1f} {ymid:.1f})">{escape(ylabel)}</text>'
        )
        # Dashed reference line at published MAE
        py_paper = _y(paper)
        body.append(
            f'<line x1="{left:.1f}" y1="{py_paper:.1f}" x2="{right:.1f}" y2="{py_paper:.1f}" '
            f'stroke="{MUTED}" stroke-width="1.1" stroke-dasharray="4,3" />'
        )

        # Plot each point + nested CIs
        span_x = right - left
        for idx, (label, shape, color, val, item_ci, cluster_ci) in enumerate(items):
            cx = left + span_x * (idx + 0.5) / len(items)
            cy = _y(val)
            if cluster_ci is not None:
                y_lo, y_hi = _y(cluster_ci[0]), _y(cluster_ci[1])
                body.append(
                    f'<line x1="{cx:.1f}" y1="{y_lo:.1f}" x2="{cx:.1f}" y2="{y_hi:.1f}" '
                    f'stroke="{color}" stroke-width="1.6" />'
                )
                for cap_y in (y_lo, y_hi):
                    body.append(
                        f'<line x1="{cx - 5:.1f}" y1="{cap_y:.1f}" '
                        f'x2="{cx + 5:.1f}" y2="{cap_y:.1f}" stroke="{color}" stroke-width="1.6" />'
                    )
            if item_ci is not None:
                y_lo, y_hi = _y(item_ci[0]), _y(item_ci[1])
                body.append(
                    f'<line x1="{cx:.1f}" y1="{y_lo:.1f}" x2="{cx:.1f}" y2="{y_hi:.1f}" '
                    f'stroke="{color}" stroke-width="4.0" stroke-linecap="round" />'
                )
            body.append(_marker(shape, cx, cy, 5.2, color))
            label_y = (_y(cluster_ci[1]) - 8.0) if cluster_ci is not None else (cy - 10.0)
            val_txt = f"{val:.2f}"
            pill_w = max(34.0, len(val_txt) * 6.4 + 6.0)
            body.append(
                f'<rect x="{cx - pill_w / 2:.1f}" y="{label_y - 10.5:.1f}" '
                f'width="{pill_w:.1f}" height="13.5" rx="2" fill="{BG}" />'
            )
            body.append(
                _text(cx, label_y, val_txt, size=10.0, weight="bold", fill=INK, anchor="middle")
            )
            for line_i, part in enumerate(label.split("\n")):
                body.append(
                    _text(
                        cx,
                        bottom + 17 + line_i * 13,
                        part,
                        size=9.5,
                        fill=INK,
                        anchor="middle",
                    )
                )

    body.append(
        _text(
            28,
            height - 14,
            "Subsets: Paper uses published valid-only subsets; TimeOmni (valid) and 24h naive "
            "share identical valid sets; TimeOmni (all) applies all-zeros penalty to invalids.",
            size=9.0,
            fill=MUTED,
        )
    )
    return _svg_wrap(width, height, body)


def render_paired_diff_svg(result: dict[str, Any], *, model: str = "timeomni-1-7b") -> str:
    """Render two-panel paired MAE difference (TimeOmni − 24h seasonal-naive) SVG with CIs."""
    id_run = _require_run(result, f"{model}/id")
    ood_run = _require_run(result, f"{model}/ood")
    level_pct = round(100 * result.get("ci_level", 0.95))

    width, height = 880, 380
    body: list[str] = [
        _text(
            28,
            32,
            "Paired MAE Difference: TimeOmni-1-7B minus 24h Seasonal-Naive (Δ MAE)",
            size=14.5,
            weight="bold",
        ),
        _text(
            28,
            51,
            "Positive Δ MAE favors the 24h seasonal-naive baseline; separate horizontal scales for "
            "ID and OOD. Qwen2.5-7B-Instruct pending.",
            size=10.5,
            fill=MUTED,
        ),
        (
            f'<line x1="28" y1="71" x2="54" y2="71" stroke="{BLUE}" '
            'stroke-width="4.2" stroke-linecap="round" />'
        ),
        _text(62, 75, f"Item {level_pct}% CI", size=9.8, fill=INK),
        f'<line x1="168" y1="71" x2="194" y2="71" stroke="{BLUE}" stroke-width="1.6" />',
        f'<line x1="168" y1="67" x2="168" y2="75" stroke="{BLUE}" stroke-width="1.6" />',
        f'<line x1="194" y1="67" x2="194" y2="75" stroke="{BLUE}" stroke-width="1.6" />',
        _text(202, 75, f"Cluster {level_pct}% CI", size=9.8, fill=INK),
        (
            f'<line x1="330" y1="71" x2="356" y2="71" stroke="{MUTED}" '
            'stroke-width="1.2" stroke-dasharray="4,3" />'
        ),
        _text(364, 75, "0 = parity (baseline = model)", size=9.8, fill=MUTED),
    ]

    panels = [
        ("ID: NYC Taxi (43 target-day clusters)", id_run, 106.0, 206.0),
        ("OOD: Electricity Load (24-value overlap clusters)", ood_run, 238.0, 338.0),
    ]
    left, right = 186.0, 616.0

    for title, run, top, bottom in panels:
        sn = run["seasonal_naive"]
        rows = [
            ("Mutually valid", sn["mutually_valid"], BLUE, "circle"),
            ("All answered", sn["all_answered"], NAVY, "square"),
        ]
        max_hi = max(r["diff_cluster_ci"][1] for _, r, _, _ in rows)
        min_lo = min(0.0, *(r["diff_cluster_ci"][0] for _, r, _, _ in rows))
        ticks = _nice_ticks(min_lo - max_hi * 0.05, max_hi * 1.12, target=6)
        x_min, x_max = ticks[0], ticks[-1]

        def _x(val: float, lo: float = x_min, hi: float = x_max) -> float:
            return left + (val - lo) / (hi - lo) * (right - left)

        body.append(_text(28, top - 8, title, size=11.0, weight="bold"))
        for tv in ticks:
            px = _x(tv)
            is_zero = math.isclose(tv, 0.0, abs_tol=1e-9)
            stroke_color = MUTED if is_zero else GRID
            stroke_w = "1.3" if is_zero else "1.0"
            dash_attr = ' stroke-dasharray="4,3"' if is_zero else ""
            body.append(
                f'<line x1="{px:.1f}" y1="{top:.1f}" x2="{px:.1f}" y2="{bottom - 20:.1f}" '
                f'stroke="{stroke_color}" stroke-width="{stroke_w}"{dash_attr} />'
            )
            body.append(_text(px, bottom - 4, _fmt_tick(tv), size=9.2, fill=MUTED, anchor="middle"))
        body.append(
            f'<line x1="{left:.1f}" y1="{bottom - 20:.1f}" x2="{right:.1f}" y2="{bottom - 20:.1f}" '
            f'stroke="{MUTED}" stroke-width="1.0" />'
        )

        row_ys = [top + 24.0, top + 58.0]
        for (label, sl, color, shape), cy in zip(rows, row_ys, strict=True):
            sub_lbl = f"{label} (n={sl['n']}, C={sl['n_clusters']})"
            body.append(_text(left - 10, cy + 3.5, sub_lbl, size=9.5, fill=INK, anchor="end"))
            c_lo, c_hi = _x(sl["diff_cluster_ci"][0]), _x(sl["diff_cluster_ci"][1])
            i_lo, i_hi = _x(sl["diff_item_ci"][0]), _x(sl["diff_item_ci"][1])
            px = _x(sl["diff_mae"])
            body.append(
                f'<line x1="{c_lo:.1f}" y1="{cy:.1f}" x2="{c_hi:.1f}" y2="{cy:.1f}" '
                f'stroke="{color}" stroke-width="1.6" />'
            )
            for cap_x in (c_lo, c_hi):
                body.append(
                    f'<line x1="{cap_x:.1f}" y1="{cy - 4.5:.1f}" '
                    f'x2="{cap_x:.1f}" y2="{cy + 4.5:.1f}" stroke="{color}" stroke-width="1.6" />'
                )
            body.append(
                f'<line x1="{i_lo:.1f}" y1="{cy:.1f}" x2="{i_hi:.1f}" y2="{cy:.1f}" '
                f'stroke="{color}" stroke-width="4.2" stroke-linecap="round" />'
            )
            body.append(_marker(shape, px, cy, 4.8, color))
            ann = (
                f"{sl['diff_mae']:+.2f} "
                f"[{sl['diff_cluster_ci'][0]:+.2f}, {sl['diff_cluster_ci'][1]:+.2f}]  "
                f"(wins {sl['model_win_rate_pct']:.1f}%)"
            )
            body.append(_text(right + 12, cy + 3.5, ann, size=9.5, fill=INK, anchor="start"))

    body.append(
        _text(
            28,
            height - 12,
            "All paired differences are strictly positive under both item and clustered 95% CIs "
            "(lower MAE is better; right labels show cluster CI and model win rate).",
            size=9.0,
            fill=MUTED,
        )
    )
    return _svg_wrap(width, height, body)


def render_qualitative_errors_svg(
    categories: Sequence[QualitativeCategory] = QUALITATIVE_SAMPLE_COUNTS,
    *,
    ood_phase_flagged: int = 123,
    ood_phase_total: int = 400,
) -> str:
    """Render descriptive horizontal stacked bar chart for the 30-forecast qualitative sample."""
    total_id = sum(c.id_count for c in categories)
    total_ood = sum(c.ood_count for c in categories)
    total_n = total_id + total_ood
    width, height = 840, 340
    body: list[str] = [
        _text(
            28,
            32,
            (
                f"Qualitative Error Categories in {total_n} Sampled Poor Valid Forecasts "
                "(TimeOmni-1-7B)"
            ),
            size=14.0,
            weight="bold",
        ),
        _text(
            28,
            51,
            f"Descriptive upper-tail sample ({total_id} ID, {total_ood} OOD; seed 42) — "
            "illustrates observed failure types, not the overall error distribution.",
            size=10.2,
            fill=MUTED,
        ),
        f'<rect x="28" y="65" width="12" height="12" rx="2" fill="{BLUE}" />',
        _text(46, 75, f"ID sample (n={total_id})", size=9.8, fill=INK),
        f'<rect x="172" y="65" width="12" height="12" rx="2" fill="{ORANGE}" />',
        _text(190, 75, f"OOD sample (n={total_ood})", size=9.8, fill=INK),
    ]

    left, right = 278.0, 710.0
    top, row_h, bar_h = 98.0, 38.0, 22.0
    max_total = max((c.total for c in categories), default=1)
    ticks = _nice_ticks(0.0, float(max_total), target=5)
    x_max = max(ticks[-1], 1.0)
    bottom = top + len(categories) * row_h

    def _x(val: float) -> float:
        return left + (val / x_max) * (right - left)

    for tv in ticks:
        px = _x(tv)
        body.append(
            f'<line x1="{px:.1f}" y1="{top - 4:.1f}" x2="{px:.1f}" y2="{bottom:.1f}" '
            f'stroke="{GRID}" stroke-width="1.0" />'
        )
        body.append(_text(px, bottom + 15, _fmt_tick(tv), size=9.2, fill=MUTED, anchor="middle"))
    body.append(
        f'<line x1="{left:.1f}" y1="{top - 4:.1f}" x2="{left:.1f}" y2="{bottom:.1f}" '
        f'stroke="{MUTED}" stroke-width="1.1" />'
    )

    for idx, cat in enumerate(categories):
        cy = top + idx * row_h + row_h / 2
        by = cy - bar_h / 2
        body.append(_text(left - 10, cy + 4, cat.label, size=10.0, fill=INK, anchor="end"))
        x_cur = left
        if cat.id_count > 0:
            w_id = _x(cat.id_count) - left
            body.append(
                f'<rect x="{x_cur:.1f}" y="{by:.1f}" width="{w_id:.1f}" height="{bar_h:.1f}" '
                f'fill="{BLUE}" />'
            )
            if w_id >= 20:
                body.append(
                    _text(
                        x_cur + w_id / 2,
                        cy + 4,
                        str(cat.id_count),
                        size=9.5,
                        weight="bold",
                        fill=BG,
                        anchor="middle",
                    )
                )
            x_cur += w_id
        if cat.ood_count > 0:
            w_ood = _x(cat.ood_count) - left
            body.append(
                f'<rect x="{x_cur:.1f}" y="{by:.1f}" width="{w_ood:.1f}" height="{bar_h:.1f}" '
                f'fill="{ORANGE}" />'
            )
            if w_ood >= 20:
                body.append(
                    _text(
                        x_cur + w_ood / 2,
                        cy + 4,
                        str(cat.ood_count),
                        size=9.5,
                        weight="bold",
                        fill=BG,
                        anchor="middle",
                    )
                )
            x_cur += w_ood
        detail = f"{cat.total}  ({cat.id_count} ID, {cat.ood_count} OOD)"
        body.append(_text(x_cur + 8, cy + 4, detail, size=9.8, fill=INK, anchor="start"))

    pct = 100.0 * ood_phase_flagged / ood_phase_total if ood_phase_total else 0.0
    body.append(
        _text(
            28,
            height - 14,
            f"Note: Independent full-OOD diagnostic flags {ood_phase_flagged}/{ood_phase_total} "
            f"({pct:.1f}%) valid forecasts (vs 0/{ood_phase_total} gold) as half-day "
            "phase-aligned.",
            size=9.0,
            fill=MUTED,
        )
    )
    return _svg_wrap(width, height, body)


def generate_figures(
    result: dict[str, Any],
    *,
    out_dir: Path = DEFAULT_ASSETS_DIR,
    model: str = "timeomni-1-7b",
) -> list[Path]:
    """Write all three deterministic Task 3 SVG figures to ``out_dir`` and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ood_run = _require_run(result, f"{model}/ood")
    pa = ood_run.get("phase_alignment") or {}
    ood_flagged = int(pa.get("model_flagged", 0))
    ood_total = int(pa.get("n_evaluated", 0))

    specs = [
        ("p3-02-mae-comparison.svg", render_mae_comparison_svg(result, model=model)),
        ("p3-02-paired-diff.svg", render_paired_diff_svg(result, model=model)),
        (
            "p3-02-qualitative-errors.svg",
            render_qualitative_errors_svg(
                QUALITATIVE_SAMPLE_COUNTS,
                ood_phase_flagged=ood_flagged,
                ood_phase_total=ood_total,
            ),
        ),
    ]
    written: list[Path] = []
    for filename, content in specs:
        path = out_dir / filename
        atomic_write(path, content)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P3-02 Task 3 deterministic SVG figures (Erfaneh).")
    ap.add_argument("--config", default="configs/e0_reproduction.yaml")
    ap.add_argument("--out-dir", default=str(DEFAULT_ASSETS_DIR))
    ap.add_argument("--model", default="timeomni-1-7b")
    ap.add_argument("--allow-pending", action="store_true")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
        result = compute_analysis(
            cfg, allow_pending=args.allow_pending, allow_missing=args.allow_missing
        )
        paths = generate_figures(result, out_dir=Path(args.out_dir), model=args.model)
    except (AnalysisError, stats.PairingError, RecordError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for p in paths:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
