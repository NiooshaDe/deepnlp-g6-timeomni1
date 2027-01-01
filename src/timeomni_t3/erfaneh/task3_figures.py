"""P3-02: Deterministic publication-quality SVG figures for Task 3 reproduction analysis.

Generates three self-contained SVG figures dynamically from the structured Task 3 analysis
output (supporting both complete two-model runs and partial single-model runs without hardcoded
pending labels or fixed sample counts):

1. ``p3-02-mae-comparison.svg`` — two-panel (separate ID / OOD scales) MAE comparison across
   published valid-only targets, reproduced valid and corrected overall MAEs for each scored
   model, and the 24-hour seasonal-naive baseline, with nested item and clustered 95% CIs.
2. ``p3-02-paired-diff.svg`` — two-panel paired MAE difference plot showing each model vs the
   24-hour seasonal-naive baseline and (when both models are scored) paired ``TimeOmni − Qwen``
   differences across mutually valid and full common subsets, with item and clustered 95% CIs.
3. ``p3-02-qualitative-errors.svg`` — descriptive horizontal stacked bar chart of qualitative
   upper-tail error categories per model (validating totals against ``result["poor_sample"]``),
   explicitly distinguished from population-level error distributions.

Uses pure-Python SVG generation (no external plotting dependency) so output is byte-for-byte
deterministic across platforms and Python versions.

Usage:
    python -m timeomni_t3.erfaneh.task3_figures --help
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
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
ORANGE = "#f47230"
RUST = "#b54708"
TEAL = "#00b894"
PURPLE = "#6a4ce2"
INDIGO = "#4a2fa8"
INK = "#191919"
MUTED = "#5c6470"
GRID = "#e5e8ec"
BG = "#ffffff"
FONT = "DejaVu Sans, Liberation Sans, Arial, Helvetica, sans-serif"

MODEL_ORDER: tuple[str, ...] = ("timeomni-1-7b", "qwen2.5-7b-instruct")
MODEL_LABEL: dict[str, str] = {
    "timeomni-1-7b": "TimeOmni-1-7B",
    "qwen2.5-7b-instruct": "Qwen2.5-7B-Instruct",
}
MODEL_SHORT: dict[str, str] = {
    "timeomni-1-7b": "TO",
    "qwen2.5-7b-instruct": "QW",
}
MODEL_COLORS: dict[str, tuple[str, str]] = {
    "timeomni-1-7b": (BLUE, NAVY),
    "qwen2.5-7b-instruct": (ORANGE, RUST),
}


@dataclass(frozen=True)
class QualitativeCategory:
    """One error category count pair in a model's qualitative upper-tail sample."""

    label: str
    id_count: int
    ood_count: int

    @property
    def total(self) -> int:
        return self.id_count + self.ood_count


# Verified manual classifications of the 30-per-model qualitative samples (seed 42; 15 ID, 15 OOD).
# Totals per model × split are validated against ``result["poor_sample"]`` in ``generate_figures``.
DEFAULT_QUALITATIVE_CATEGORIES: dict[str, tuple[QualitativeCategory, ...]] = {
    "timeomni-1-7b": (
        QualitativeCategory("Diurnal phase / clock-hour shift", 5, 10),
        QualitativeCategory("Monotonic / linear ramp", 0, 0),
        QualitativeCategory("Upward scale drift / overshoot", 4, 4),
        QualitativeCategory("Under-prediction / flat or damped", 2, 0),
        QualitativeCategory("Timing / shape mismatch", 3, 1),
        QualitativeCategory("Missed scheduled event spike", 1, 0),
    ),
    "qwen2.5-7b-instruct": (
        QualitativeCategory("Diurnal phase / clock-hour shift", 0, 1),
        QualitativeCategory("Monotonic / linear ramp", 4, 12),
        QualitativeCategory("Upward scale drift / overshoot", 3, 2),
        QualitativeCategory("Under-prediction / flat or damped", 6, 0),
        QualitativeCategory("Timing / shape mismatch", 1, 0),
        QualitativeCategory("Missed scheduled event spike", 1, 0),
    ),
}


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


def _scored_models(result: dict[str, Any], models: Sequence[str] | None = None) -> list[str]:
    """Return models with both ID and OOD scored runs present, in canonical order."""
    runs = result.get("runs", {})
    candidates = list(models) if models is not None else list(MODEL_ORDER)
    ready: list[str] = []
    for m in candidates:
        r_id = runs.get(f"{m}/id")
        r_ood = runs.get(f"{m}/ood")
        if (
            isinstance(r_id, dict)
            and isinstance(r_ood, dict)
            and r_id.get("status") != "pending"
            and r_ood.get("status") != "pending"
            and r_id.get("summary")
            and r_ood.get("summary")
        ):
            ready.append(m)
    if not ready:
        raise AnalysisError("cannot render figure: no model has both scored ID and OOD runs")
    return ready


def _status_suffix(result: dict[str, Any]) -> str:
    pending = result.get("pending_runs") or []
    incomplete = result.get("incomplete_runs") or []
    if not pending and not incomplete and result.get("is_final"):
        return "All four E0 runs complete."
    parts: list[str] = []
    if pending:
        parts.append("pending: " + ", ".join(pending))
    if incomplete:
        parts.append("incomplete: " + ", ".join(incomplete))
    return "Partial (" + "; ".join(parts) + ")." if parts else "Subset report."


def render_mae_comparison_svg(
    result: dict[str, Any], *, models: Sequence[str] | None = None
) -> str:
    """Render two-panel (separate ID & OOD scales) MAE comparison SVG across scored models."""
    active_models = _scored_models(result, models)
    runs = result["runs"]
    level_pct = round(100 * result.get("ci_level", 0.95))

    width, height = 980, 445
    body: list[str] = [
        _text(
            28,
            32,
            "Task 3 (Event-Aware Forecasting): Published, Reproduced & 24h Seasonal-Naive MAE",
            size=14.2,
            weight="bold",
        ),
        _text(
            28,
            51,
            "Separate MAE scales for ID (NYC taxi counts) and OOD (electricity load); "
            f"lower is better. {_status_suffix(result)}",
            size=10.2,
            fill=MUTED,
        ),
    ]

    # Dynamic legend row
    lx = 34.0
    legend_entries: list[tuple[str, str, str]] = [("diamond", MUTED, "Published (valid)")]
    for m in active_models:
        c_val, c_all = MODEL_COLORS.get(m, (BLUE, NAVY))
        short = MODEL_SHORT.get(m, m)
        legend_entries.append(("circle", c_val, f"{short} valid"))
        legend_entries.append(("square", c_all, f"{short} all"))
    legend_entries.append(("triangle", TEAL, "24h naive (all)"))
    for shape, color, lbl in legend_entries:
        body.append(_marker(shape, lx, 72, 4.3, color))
        body.append(_text(lx + 9, 76, lbl, size=9.4, fill=INK))
        lx += max(72.0, len(lbl) * 6.0 + 26.0)
    body.extend(
        [
            (
                f'<line x1="{lx:.1f}" y1="72" x2="{lx + 20:.1f}" y2="72" '
                f'stroke="{INK}" stroke-width="3.2" />'
            ),
            _text(lx + 26, 76, f"Item {level_pct}% CI", size=9.2, fill=MUTED),
            (
                f'<line x1="{lx + 104:.1f}" y1="72" x2="{lx + 124:.1f}" y2="72" '
                f'stroke="{INK}" stroke-width="1.4" />'
            ),
            (
                f'<line x1="{lx + 104:.1f}" y1="68" x2="{lx + 104:.1f}" y2="76" '
                f'stroke="{INK}" stroke-width="1.4" />'
            ),
            (
                f'<line x1="{lx + 124:.1f}" y1="68" x2="{lx + 124:.1f}" y2="76" '
                f'stroke="{INK}" stroke-width="1.4" />'
            ),
            _text(lx + 130, 76, f"Cluster {level_pct}% CI", size=9.2, fill=MUTED),
        ]
    )

    panels = [
        ("id", "ID: NYC Taxi", 64.0, 472.0, "MAE (taxi counts / hour)"),
        ("ood", "OOD: Electricity Load", 542.0, 950.0, "MAE (electricity load units)"),
    ]
    top, bottom = 118.0, 356.0

    for split, title, left, right, ylabel in panels:
        items: list[tuple[str, str, str, float, list[float] | None, list[float] | None]] = []
        sep_after: list[int] = []
        for m in active_models:
            run = runs[f"{m}/{split}"]
            s = run["summary"]
            cl = run["clustered_ci"]
            c_val, c_all = MODEL_COLORS.get(m, (BLUE, NAVY))
            short = MODEL_SHORT.get(m, m)
            items.append(
                (
                    f"{short} Paper\n(v {run['official_success_rate']:.1f}%)",
                    "diamond",
                    MUTED,
                    float(run["official_mae"]),
                    None,
                    None,
                )
            )
            items.append(
                (
                    f"{short} Valid\n(n={s['valid']})",
                    "circle",
                    c_val,
                    float(s["valid_mae"]),
                    cl["valid_mae_item_ci"],
                    cl["valid_mae_cluster_ci"],
                )
            )
            items.append(
                (
                    f"{short} All\n(n={s['answered']})",
                    "square",
                    c_all,
                    float(s["corrected_overall_mae"]),
                    cl["corrected_overall_mae_item_ci"],
                    cl["corrected_overall_mae_cluster_ci"],
                )
            )
            sep_after.append(len(items) - 1)

        ref_run = runs[f"{active_models[0]}/{split}"]
        sn_all = ref_run["seasonal_naive"]["all_answered"]
        items.append(
            (
                f"24h Naive\n(n={sn_all['n']})",
                "triangle",
                TEAL,
                float(sn_all["baseline_mae"]),
                sn_all["baseline_item_ci"],
                sn_all["baseline_cluster_ci"],
            )
        )

        ymax_data = max(
            *(val for _, _, _, val, _, _ in items),
            *(ci[1] for _, _, _, _, _, ci in items if ci is not None),
        )
        ticks = _nice_ticks(0.0, ymax_data * 1.14, target=5)
        y_max = ticks[-1]

        def _y(val: float, y_cap: float = y_max) -> float:
            return bottom - (val / y_cap) * (bottom - top)

        cl_note = (
            "43 target-day clusters"
            if split == "id"
            else f"{sn_all['n_clusters']} full / model-specific valid clusters"
        )
        body.append(_text(left, top - 14, f"{title} ({cl_note})", size=10.8, weight="bold"))
        for tv in ticks:
            py = _y(tv)
            body.append(
                f'<line x1="{left:.1f}" y1="{py:.1f}" x2="{right:.1f}" y2="{py:.1f}" '
                f'stroke="{GRID}" stroke-width="1.0" />'
            )
            body.append(
                _text(left - 8, py + 3.5, _fmt_tick(tv), size=9.2, fill=MUTED, anchor="end")
            )
        body.append(
            f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}" y2="{bottom:.1f}" '
            f'stroke="{MUTED}" stroke-width="1.1" />'
        )
        ymid = (top + bottom) / 2
        body.append(
            f'<text x="{left - 44:.1f}" y="{ymid:.1f}" font-family="{FONT}" font-size="9.8" '
            f'fill="{MUTED}" text-anchor="middle" '
            f'transform="rotate(-90 {left - 44:.1f} {ymid:.1f})">{escape(ylabel)}</text>'
        )

        span_x = right - left
        n_items = len(items)
        for sep_idx in sep_after:
            sx = left + span_x * (sep_idx + 1.0) / n_items
            body.append(
                f'<line x1="{sx:.1f}" y1="{top:.1f}" x2="{sx:.1f}" y2="{bottom:.1f}" '
                f'stroke="{GRID}" stroke-width="1.1" stroke-dasharray="3,3" />'
            )

        for idx, (label, shape, color, val, item_ci, cluster_ci) in enumerate(items):
            cx = left + span_x * (idx + 0.5) / n_items
            cy = _y(val)
            if cluster_ci is not None:
                y_lo, y_hi = _y(cluster_ci[0]), _y(cluster_ci[1])
                body.append(
                    f'<line x1="{cx:.1f}" y1="{y_lo:.1f}" x2="{cx:.1f}" y2="{y_hi:.1f}" '
                    f'stroke="{color}" stroke-width="1.5" />'
                )
                for cap_y in (y_lo, y_hi):
                    body.append(
                        f'<line x1="{cx - 4.5:.1f}" y1="{cap_y:.1f}" '
                        f'x2="{cx + 4.5:.1f}" y2="{cap_y:.1f}" '
                        f'stroke="{color}" stroke-width="1.5" />'
                    )
            if item_ci is not None:
                y_lo, y_hi = _y(item_ci[0]), _y(item_ci[1])
                body.append(
                    f'<line x1="{cx:.1f}" y1="{y_lo:.1f}" x2="{cx:.1f}" y2="{y_hi:.1f}" '
                    f'stroke="{color}" stroke-width="3.6" stroke-linecap="round" />'
                )
            body.append(_marker(shape, cx, cy, 4.8, color))
            label_y = (_y(cluster_ci[1]) - 7.5) if cluster_ci is not None else (cy - 9.5)
            val_txt = f"{val:.2f}"
            pill_w = max(32.0, len(val_txt) * 6.0 + 6.0)
            body.append(
                f'<rect x="{cx - pill_w / 2:.1f}" y="{label_y - 9.5:.1f}" '
                f'width="{pill_w:.1f}" height="12.5" rx="2" fill="{BG}" />'
            )
            body.append(
                _text(cx, label_y, val_txt, size=9.2, weight="bold", fill=INK, anchor="middle")
            )
            for line_i, part in enumerate(label.split("\n")):
                body.append(
                    _text(
                        cx,
                        bottom + 16 + line_i * 12,
                        part,
                        size=8.6,
                        fill=INK if line_i == 0 else MUTED,
                        anchor="middle",
                    )
                )

    body.append(
        _text(
            28,
            height - 14,
            "TO = TimeOmni-1-7B, QW = Qwen2.5-7B-Instruct. Paper: published valid-only SR%; "
            "Valid: model valid subset; All: all answered (all-zeros penalty).",
            size=8.8,
            fill=MUTED,
        )
    )
    return _svg_wrap(width, height, body)


def render_paired_diff_svg(result: dict[str, Any], *, models: Sequence[str] | None = None) -> str:
    """Render two-panel paired MAE difference SVG (models vs 24h baseline & cross-model)."""
    active_models = _scored_models(result, models)
    runs = result["runs"]
    cross = result.get("cross_model") or {}
    level_pct = round(100 * result.get("ci_level", 0.95))

    rows_per_panel = 2 * len(active_models) + (2 if "id" in cross or "ood" in cross else 0)
    row_step = 28.0
    panel_h = 34.0 + rows_per_panel * row_step
    width = 960
    height = int(124 + 2 * panel_h + 44)

    sub_parts = [
        "Separate horizontal scales for ID and OOD.",
        "Model − 24h naive (> 0 favors baseline);",
    ]
    if cross:
        sub_parts.append("TimeOmni − Qwen (< 0 favors TimeOmni).")
    sub_parts.append(_status_suffix(result))

    body: list[str] = [
        _text(
            28,
            32,
            f"Paired MAE Differences (Δ MAE) with Item & Clustered {level_pct}% CIs",
            size=14.2,
            weight="bold",
        ),
        _text(28, 51, " ".join(sub_parts), size=10.0, fill=MUTED),
        (
            f'<line x1="28" y1="71" x2="54" y2="71" stroke="{INK}" '
            'stroke-width="4.0" stroke-linecap="round" />'
        ),
        _text(62, 75, f"Item {level_pct}% CI", size=9.5, fill=INK),
        f'<line x1="164" y1="71" x2="190" y2="71" stroke="{INK}" stroke-width="1.5" />',
        f'<line x1="164" y1="67" x2="164" y2="75" stroke="{INK}" stroke-width="1.5" />',
        f'<line x1="190" y1="67" x2="190" y2="75" stroke="{INK}" stroke-width="1.5" />',
        _text(198, 75, f"Cluster {level_pct}% CI", size=9.5, fill=INK),
        (
            f'<line x1="322" y1="71" x2="348" y2="71" stroke="{MUTED}" '
            'stroke-width="1.2" stroke-dasharray="4,3" />'
        ),
        _text(356, 75, "0 = parity", size=9.5, fill=MUTED),
    ]

    left, right = 266.0, 678.0
    panel_specs = [
        ("id", "ID: NYC Taxi (43 target-day clusters)", 106.0),
        ("ood", "OOD: Electricity Load (24-value overlap clusters)", 106.0 + panel_h + 26.0),
    ]

    for split, title, top in panel_specs:
        row_defs: list[tuple[str, dict[str, Any], str, str, float]] = []
        for m in active_models:
            sn = runs[f"{m}/{split}"]["seasonal_naive"]
            c_val, c_all = MODEL_COLORS.get(m, (BLUE, NAVY))
            short = MODEL_SHORT.get(m, m)
            mv, aa = sn["mutually_valid"], sn["all_answered"]
            row_defs.append(
                (
                    f"{short} − 24h naive (valid n={mv['n']}, C={mv['n_clusters']})",
                    mv,
                    c_val,
                    "circle",
                    mv["model_win_rate_pct"],
                )
            )
            row_defs.append(
                (
                    f"{short} − 24h naive (all n={aa['n']}, C={aa['n_clusters']})",
                    aa,
                    c_all,
                    "square",
                    aa["model_win_rate_pct"],
                )
            )

        cm_divider_idx: int | None = None
        if split in cross:
            cm_divider_idx = len(row_defs)
            cm = cross[split]
            mv_c, fc_c = cm["mutually_valid"], cm["full_common"]
            row_defs.append(
                (
                    f"TO − QW (both valid n={mv_c['n']}, C={mv_c['n_clusters']})",
                    mv_c,
                    PURPLE,
                    "circle",
                    mv_c["timeomni_win_rate_pct"],
                )
            )
            row_defs.append(
                (
                    f"TO − QW (all common n={fc_c['n']}, C={fc_c['n_clusters']})",
                    fc_c,
                    INDIGO,
                    "square",
                    fc_c["timeomni_win_rate_pct"],
                )
            )

        min_lo = min(0.0, *(sl["diff_cluster_ci"][0] for _, sl, _, _, _ in row_defs))
        max_hi = max(0.0, *(sl["diff_cluster_ci"][1] for _, sl, _, _, _ in row_defs))
        pad = max(max_hi - min_lo, 1.0) * 0.08
        ticks = _nice_ticks(min_lo - pad, max_hi + pad, target=6)
        x_min, x_max = ticks[0], ticks[-1]
        axis_y = top + len(row_defs) * row_step + 6.0

        def _x(val: float, lo: float = x_min, hi: float = x_max) -> float:
            return left + (val - lo) / (hi - lo) * (right - left)

        body.append(_text(28, top - 8, title, size=10.8, weight="bold"))
        for tv in ticks:
            px = _x(tv)
            is_zero = math.isclose(tv, 0.0, abs_tol=1e-9)
            stroke_color = MUTED if is_zero else GRID
            stroke_w = "1.3" if is_zero else "1.0"
            dash_attr = ' stroke-dasharray="4,3"' if is_zero else ""
            body.append(
                f'<line x1="{px:.1f}" y1="{top:.1f}" x2="{px:.1f}" y2="{axis_y:.1f}" '
                f'stroke="{stroke_color}" stroke-width="{stroke_w}"{dash_attr} />'
            )
            body.append(
                _text(px, axis_y + 15, _fmt_tick(tv), size=9.0, fill=MUTED, anchor="middle")
            )
        body.append(
            f'<line x1="{left:.1f}" y1="{axis_y:.1f}" x2="{right:.1f}" y2="{axis_y:.1f}" '
            f'stroke="{MUTED}" stroke-width="1.0" />'
        )

        if cm_divider_idx is not None:
            div_y = top + cm_divider_idx * row_step + 2.0
            body.append(
                f'<line x1="{left:.1f}" y1="{div_y:.1f}" x2="{right:.1f}" y2="{div_y:.1f}" '
                f'stroke="{GRID}" stroke-width="1.1" stroke-dasharray="3,3" />'
            )

        for idx, (label, sl, color, shape, win_pct) in enumerate(row_defs):
            cy = top + idx * row_step + row_step / 2 + 2.0
            body.append(_text(left - 10, cy + 3.5, label, size=9.1, fill=INK, anchor="end"))
            c_lo, c_hi = _x(sl["diff_cluster_ci"][0]), _x(sl["diff_cluster_ci"][1])
            i_lo, i_hi = _x(sl["diff_item_ci"][0]), _x(sl["diff_item_ci"][1])
            px = _x(sl["diff_mae"])
            body.append(
                f'<line x1="{c_lo:.1f}" y1="{cy:.1f}" x2="{c_hi:.1f}" y2="{cy:.1f}" '
                f'stroke="{color}" stroke-width="1.5" />'
            )
            for cap_x in (c_lo, c_hi):
                body.append(
                    f'<line x1="{cap_x:.1f}" y1="{cy - 4.0:.1f}" '
                    f'x2="{cap_x:.1f}" y2="{cy + 4.0:.1f}" stroke="{color}" stroke-width="1.5" />'
                )
            body.append(
                f'<line x1="{i_lo:.1f}" y1="{cy:.1f}" x2="{i_hi:.1f}" y2="{cy:.1f}" '
                f'stroke="{color}" stroke-width="3.8" stroke-linecap="round" />'
            )
            body.append(_marker(shape, px, cy, 4.4, color))
            ann = (
                f"{sl['diff_mae']:+.2f} "
                f"[{sl['diff_cluster_ci'][0]:+.2f}, {sl['diff_cluster_ci'][1]:+.2f}]  "
                f"(wins {win_pct:.1f}%)"
            )
            body.append(_text(right + 10, cy + 3.5, ann, size=9.0, fill=INK, anchor="start"))

    bs_note = ""
    if "id" in cross and cross["id"].get("batch_size_mismatch"):
        bs_id = cross["id"]["batch_sizes"]
        bs_note = (
            f" ID batch sizes differed (TO {bs_id['timeomni-1-7b']} vs "
            f"QW {bs_id['qwen2.5-7b-instruct']}); OOD matched."
        )
    body.append(
        _text(
            28,
            height - 12,
            "TO = TimeOmni-1-7B, QW = Qwen2.5-7B-Instruct. Right labels show cluster "
            f"{level_pct}% CI and first-listed model win rate.{bs_note}",
            size=8.8,
            fill=MUTED,
        )
    )
    return _svg_wrap(width, height, body)


def render_qualitative_errors_svg(
    model_categories: Mapping[str, Sequence[QualitativeCategory]],
    *,
    ood_phase_summary: str = "",
) -> str:
    """Render descriptive horizontal stacked bar chart per model for qualitative samples."""
    models = [m for m in MODEL_ORDER if m in model_categories] + [
        m for m in sorted(model_categories) if m not in MODEL_ORDER
    ]
    if not models:
        raise AnalysisError("cannot render qualitative error figure: no model categories provided")

    first_cats = model_categories[models[0]]
    cat_labels = [c.label for c in first_cats]
    for m in models[1:]:
        if [c.label for c in model_categories[m]] != cat_labels:
            raise AnalysisError(f"qualitative categories for {m!r} do not match {models[0]!r}")

    n_models = len(models)
    width = 960 if n_models >= 2 else 820
    row_h, bar_h = 38.0, 22.0
    top = 114.0
    bottom = top + len(cat_labels) * row_h
    height = int(bottom + 62)

    total_n = sum(c.total for m in models for c in model_categories[m])
    model_desc = ", ".join(
        f"{MODEL_LABEL.get(m, m)} n={sum(c.total for c in model_categories[m])}" for m in models
    )
    body: list[str] = [
        _text(
            28,
            32,
            f"Qualitative Error Categories in Sampled Poor Valid Forecasts (total n={total_n})",
            size=14.0,
            weight="bold",
        ),
        _text(
            28,
            51,
            f"Descriptive upper-tail qualitative samples ({model_desc}; seed 42) — "
            "not the overall error distribution.",
            size=10.0,
            fill=MUTED,
        ),
        f'<rect x="28" y="65" width="12" height="12" rx="2" fill="{BLUE}" />',
        _text(46, 75, "ID sample", size=9.6, fill=INK),
        f'<rect x="134" y="65" width="12" height="12" rx="2" fill="{ORANGE}" />',
        _text(152, 75, "OOD sample", size=9.6, fill=INK),
    ]

    label_x = 248.0
    for idx, label in enumerate(cat_labels):
        cy = top + idx * row_h + row_h / 2
        body.append(_text(label_x - 10, cy + 4, label, size=9.8, fill=INK, anchor="end"))

    max_bar = max(
        (c.total for m in models for c in model_categories[m]),
        default=1,
    )
    ticks = _nice_ticks(0.0, float(max_bar), target=5)
    x_max = max(ticks[-1], 1.0)

    panel_bounds = [(label_x, 690.0)] if n_models == 1 else [(label_x, 515.0), (618.0, 885.0)]

    for m, (left, right) in zip(models, panel_bounds, strict=False):
        cats = model_categories[m]
        id_tot = sum(c.id_count for c in cats)
        ood_tot = sum(c.ood_count for c in cats)
        p_title = f"{MODEL_LABEL.get(m, m)} (n={id_tot + ood_tot}: {id_tot} ID, {ood_tot} OOD)"
        body.append(_text(left, top - 14, p_title, size=10.5, weight="bold"))

        def _x(val: float, p_left: float = left, p_right: float = right) -> float:
            return p_left + (val / x_max) * (p_right - p_left)

        for tv in ticks:
            px = _x(tv)
            body.append(
                f'<line x1="{px:.1f}" y1="{top - 4:.1f}" x2="{px:.1f}" y2="{bottom:.1f}" '
                f'stroke="{GRID}" stroke-width="1.0" />'
            )
            body.append(
                _text(px, bottom + 15, _fmt_tick(tv), size=9.0, fill=MUTED, anchor="middle")
            )
        body.append(
            f'<line x1="{left:.1f}" y1="{top - 4:.1f}" x2="{left:.1f}" y2="{bottom:.1f}" '
            f'stroke="{MUTED}" stroke-width="1.1" />'
        )

        for idx, cat in enumerate(cats):
            cy = top + idx * row_h + row_h / 2
            by = cy - bar_h / 2
            x_cur = left
            if cat.id_count > 0:
                w_id = _x(cat.id_count) - left
                body.append(
                    f'<rect x="{x_cur:.1f}" y="{by:.1f}" width="{w_id:.1f}" '
                    f'height="{bar_h:.1f}" fill="{BLUE}" />'
                )
                if w_id >= 18:
                    body.append(
                        _text(
                            x_cur + w_id / 2,
                            cy + 4,
                            str(cat.id_count),
                            size=9.2,
                            weight="bold",
                            fill=BG,
                            anchor="middle",
                        )
                    )
                x_cur += w_id
            if cat.ood_count > 0:
                w_ood = _x(cat.ood_count) - left
                body.append(
                    f'<rect x="{x_cur:.1f}" y="{by:.1f}" width="{w_ood:.1f}" '
                    f'height="{bar_h:.1f}" fill="{ORANGE}" />'
                )
                if w_ood >= 18:
                    body.append(
                        _text(
                            x_cur + w_ood / 2,
                            cy + 4,
                            str(cat.ood_count),
                            size=9.2,
                            weight="bold",
                            fill=BG,
                            anchor="middle",
                        )
                    )
                x_cur += w_ood
            detail = f"{cat.total} ({cat.id_count}/{cat.ood_count})"
            body.append(_text(x_cur + 6, cy + 4, detail, size=9.2, fill=INK, anchor="start"))

    note_txt = (
        ood_phase_summary
        or "Counts inside/beside bars show ID / OOD split within each model's qualitative sample."
    )
    body.append(_text(28, height - 14, note_txt, size=8.9, fill=MUTED))
    return _svg_wrap(width, height, body)


def _validate_qualitative_counts(
    result: dict[str, Any],
    model_categories: Mapping[str, Sequence[QualitativeCategory]],
    active_models: Sequence[str],
) -> None:
    """Verify qualitative category totals match the sampled counts in ``result['poor_sample']``."""
    sample_counts = Counter((w["model"], w["split"]) for w in result.get("poor_sample", []))
    for m in active_models:
        cats = model_categories.get(m)
        if not cats:
            raise AnalysisError(f"missing qualitative error categories for model {m!r}")
        got_id = sum(c.id_count for c in cats)
        got_ood = sum(c.ood_count for c in cats)
        exp_id = sample_counts[(m, "id")]
        exp_ood = sample_counts[(m, "ood")]
        if (got_id, got_ood) != (exp_id, exp_ood):
            raise AnalysisError(
                f"qualitative counts for {m!r} ({got_id} ID, {got_ood} OOD) do not match "
                f"result['poor_sample'] ({exp_id} ID, {exp_ood} OOD)"
            )


def _phase_summary_note(result: dict[str, Any], active_models: Sequence[str]) -> str:
    parts: list[str] = []
    for m in active_models:
        pa = (result["runs"].get(f"{m}/ood") or {}).get("phase_alignment")
        if pa and pa.get("applicable"):
            short = MODEL_LABEL.get(m, m)
            parts.append(
                f"{short} {pa['model_flagged']}/{pa['n_evaluated']} "
                f"({pa['model_flagged_pct']:.1f}%)"
            )
    if not parts:
        return "Counts beside bars show total (ID/OOD) within each qualitative sample."
    return (
        "Full-OOD phase-alignment diagnostic (vs 0% gold): "
        + "; ".join(parts)
        + ". Bar labels show total (ID/OOD)."
    )


def generate_figures(
    result: dict[str, Any],
    *,
    out_dir: Path = DEFAULT_ASSETS_DIR,
    models: Sequence[str] | None = None,
    qualitative_categories: Mapping[str, Sequence[QualitativeCategory]] | None = None,
) -> list[Path]:
    """Write all three deterministic Task 3 SVG figures to ``out_dir`` and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    active_models = _scored_models(result, models)
    cats_source = (
        qualitative_categories
        if qualitative_categories is not None
        else DEFAULT_QUALITATIVE_CATEGORIES
    )
    selected_cats = {m: cats_source[m] for m in active_models if m in cats_source}
    _validate_qualitative_counts(result, selected_cats, active_models)

    specs = [
        ("p3-02-mae-comparison.svg", render_mae_comparison_svg(result, models=active_models)),
        ("p3-02-paired-diff.svg", render_paired_diff_svg(result, models=active_models)),
        (
            "p3-02-qualitative-errors.svg",
            render_qualitative_errors_svg(
                selected_cats,
                ood_phase_summary=_phase_summary_note(result, active_models),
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
    ap.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="models to include (default: all models with scored ID and OOD runs)",
    )
    ap.add_argument("--allow-pending", action="store_true")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
        result = compute_analysis(
            cfg, allow_pending=args.allow_pending, allow_missing=args.allow_missing
        )
        paths = generate_figures(result, out_dir=Path(args.out_dir), models=args.models)
    except (AnalysisError, stats.PairingError, RecordError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for p in paths:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
