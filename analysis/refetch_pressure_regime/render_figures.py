"""Dependency-free SVG figures for Experiment 5B."""

from __future__ import annotations

import html
from typing import Any, Mapping, Sequence

from load_immutable_inputs import RESULTS, atomic_write_text


COLORS = {"A1": "#4477AA", "A2": "#66CCEE", "A3": "#228833", "B1": "#EE6677", "B2": "#AA3377"}


def _svg_text(x: float, y: float, value: str, *, size: int = 12, anchor: str = "start", weight: str = "normal") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="#222">{html.escape(value)}</text>'


def render_pressure_scatter(rows: Sequence[Mapping[str, Any]]) -> None:
    width, height = 980, 650
    left, right, top, bottom = 95, 35, 70, 85
    plot_w, plot_h = width - left - right, height - top - bottom
    x_values = [float(row["prefix_refetch_pressure"]) for row in rows]
    y_values = [float(row["full_belady_reduction"]) for row in rows]
    xmin, xmax = min(x_values), max(x_values)
    ymin, ymax = min(0.0, min(y_values)), max(y_values) * 1.05
    if xmax <= xmin:
        xmax = xmin + 1
    if ymax <= ymin:
        ymax = ymin + 1

    def sx(value: float) -> float:
        return left + (value - xmin) / (xmax - xmin) * plot_w

    def sy(value: float) -> float:
        return top + plot_h - (value - ymin) / (ymax - ymin) * plot_h

    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']
    pieces.append(_svg_text(width / 2, 30, "H=32 causal prefix pressure vs. full-horizon Belady headroom", size=20, anchor="middle", weight="bold"))
    for index in range(6):
        value = ymin + (ymax - ymin) * index / 5
        y = sy(value)
        pieces.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        pieces.append(_svg_text(left - 10, y + 4, f"{100*value:.1f}%", anchor="end"))
    for index in range(6):
        value = xmin + (xmax - xmin) * index / 5
        x = sx(value)
        pieces.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#eee"/>')
        pieces.append(_svg_text(x, top + plot_h + 22, f"{100*value:.1f}%", anchor="middle"))
    for boundary, label in ((0.02, "LOW/MEDIUM"), (0.08, "MEDIUM/HIGH")):
        if ymin <= boundary <= ymax:
            y = sy(boundary)
            pieces.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#555" stroke-dasharray="6 4"/>')
            pieces.append(_svg_text(left + plot_w - 4, y - 5, label, size=10, anchor="end"))
    for row in rows:
        x = sx(float(row["prefix_refetch_pressure"]))
        y = sy(float(row["full_belady_reduction"]))
        color = COLORS[str(row["suite_id"])]
        pieces.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.2" fill="{color}" fill-opacity="0.72" stroke="white" stroke-width="0.6"/>')
    pieces.append(_svg_text(left + plot_w / 2, height - 28, "Prefix refetch pressure", size=14, anchor="middle", weight="bold"))
    pieces.append(f'<g transform="translate(24,{top + plot_h/2}) rotate(-90)">{_svg_text(0, 0, "Full-horizon Belady reduction", size=14, anchor="middle", weight="bold")}</g>')
    legend_x = left + 12
    for index, suite in enumerate(COLORS):
        x = legend_x + index * 105
        pieces.append(f'<circle cx="{x}" cy="52" r="5" fill="{COLORS[suite]}"/>')
        pieces.append(_svg_text(x + 10, 56, suite, size=11))
    pieces.append('</svg>')
    atomic_write_text(RESULTS / "pressure_headroom_scatter.svg", "\n".join(pieces) + "\n")


def render_horizon_sensitivity(summary_rows: Sequence[Mapping[str, Any]]) -> None:
    selected = [row for row in summary_rows if row["predictor"] in {"pressure_primary", "context_only", "model_context"}]
    width, height = 900, 540
    left, right, top, bottom = 90, 35, 65, 75
    plot_w, plot_h = width - left - right, height - top - bottom
    horizons = [8, 16, 32, 64]
    colors = {"pressure_primary": "#228833", "context_only": "#4477AA", "model_context": "#AA3377"}

    def sx(value: int) -> float:
        return left + horizons.index(value) * plot_w / (len(horizons) - 1)

    def sy(value: float) -> float:
        return top + plot_h - max(-0.1, min(1.0, value)) / 1.1 * plot_h

    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']
    pieces.append(_svg_text(width / 2, 30, "Grouped-CV correlation by causal prefix horizon", size=20, anchor="middle", weight="bold"))
    for index in range(7):
        value = index / 6
        y = sy(value)
        pieces.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        pieces.append(_svg_text(left - 10, y + 4, f"{value:.2f}", anchor="end"))
    lookup = {(int(row["prefix_horizon"]), str(row["predictor"])): float(row["spearman"]) for row in selected}
    for predictor, color in colors.items():
        points = [(sx(horizon), sy(lookup[(horizon, predictor)])) for horizon in horizons]
        coordinates = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        pieces.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in points:
            pieces.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>')
    for horizon in horizons:
        pieces.append(_svg_text(sx(horizon), top + plot_h + 25, str(horizon), anchor="middle"))
    pieces.append(_svg_text(left + plot_w / 2, height - 24, "Prefix horizon (decode steps)", size=14, anchor="middle", weight="bold"))
    pieces.append(f'<g transform="translate(24,{top + plot_h/2}) rotate(-90)">{_svg_text(0, 0, "Spearman correlation", size=14, anchor="middle", weight="bold")}</g>')
    for index, predictor in enumerate(colors):
        x = left + 20 + index * 220
        pieces.append(f'<line x1="{x}" y1="50" x2="{x + 24}" y2="50" stroke="{colors[predictor]}" stroke-width="3"/>')
        pieces.append(_svg_text(x + 30, 54, predictor, size=11))
    pieces.append('</svg>')
    atomic_write_text(RESULTS / "horizon_sensitivity.svg", "\n".join(pieces) + "\n")


def render_confusion(row: Mapping[str, Any]) -> None:
    matrix = [
        [int(row["low_as_low"]), int(row["low_as_medium"]), int(row["low_as_high"])],
        [int(row["medium_as_low"]), int(row["medium_as_medium"]), int(row["medium_as_high"])],
        [int(row["high_as_low"]), int(row["high_as_medium"]), int(row["high_as_high"])],
    ]
    maximum = max(max(values) for values in matrix) or 1
    width, height = 620, 570
    origin_x, origin_y, cell = 170, 105, 115
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']
    pieces.append(_svg_text(width / 2, 32, "H=32 grouped-CV pressure-rule confusion matrix", size=18, anchor="middle", weight="bold"))
    labels = ("LOW", "MEDIUM", "HIGH")
    for column, label in enumerate(labels):
        pieces.append(_svg_text(origin_x + column * cell + cell / 2, origin_y - 18, label, anchor="middle", weight="bold"))
    for row_index, label in enumerate(labels):
        pieces.append(_svg_text(origin_x - 18, origin_y + row_index * cell + cell / 2 + 4, label, anchor="end", weight="bold"))
        for column, value in enumerate(matrix[row_index]):
            opacity = 0.15 + 0.75 * value / maximum
            x, y = origin_x + column * cell, origin_y + row_index * cell
            pieces.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="#4477AA" fill-opacity="{opacity:.3f}" stroke="white" stroke-width="2"/>')
            pieces.append(_svg_text(x + cell / 2, y + cell / 2 + 7, str(value), size=22, anchor="middle", weight="bold"))
    pieces.append(_svg_text(origin_x + 1.5 * cell, height - 42, "Predicted regime", size=14, anchor="middle", weight="bold"))
    pieces.append(f'<g transform="translate(38,{origin_y + 1.5*cell}) rotate(-90)">{_svg_text(0, 0, "Observed regime", size=14, anchor="middle", weight="bold")}</g>')
    pieces.append('</svg>')
    atomic_write_text(RESULTS / "regime_confusion.svg", "\n".join(pieces) + "\n")
