"""Publication figure for Experiment 6C."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from load_frozen_inputs import atomic_write_csv


MIB = 1024.0 * 1024.0
CONTEXT_COLORS = {1024: "#4C78A8", 2048: "#F58518", 4096: "#54A24B"}
MODEL_MARKERS = {"SmolLM2-135M": "o", "SmolLM2-360M-Instruct": "^"}


def _atomic_savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        metadata = {"Creator": "Experiment 6C CPU-only analysis"}
        fig.savefig(temporary_name, format=path.suffix.lstrip("."), bbox_inches="tight", metadata=metadata)
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _variant_lookup(variants: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {str(row["variant_id"]): row for row in variants}


def figure_source_rows(variants: Sequence[Mapping[str, Any]], highlight: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in variants:
        rows.append({
            "panel": "A",
            "variant_id": row["variant_id"],
            "public_source_id": row["public_source_id"],
            "suite_id": row["suite_id"],
            "workload": row["workload_display"],
            "model": row["model"],
            "context_tokens": row["context_tokens"],
            "h2d_bytes_per_generated_token": row["h2d_bytes_per_generated_token"],
            "belady_headroom": row["belady_headroom"],
        })
    lookup = _variant_lookup(variants)
    for suffix in ("a", "b"):
        row = lookup[str(highlight[f"variant_id_{suffix}"])]
        rows.append({
            "panel": "B",
            "variant_id": row["variant_id"],
            "public_source_id": row["public_source_id"],
            "suite_id": row["suite_id"],
            "workload": row["workload_display"],
            "model": row["model"],
            "context_tokens": row["context_tokens"],
            "h2d_bytes_per_generated_token": row["h2d_bytes_per_generated_token"],
            "demand_floor_bytes_per_generated_token": row["demand_floor_h2d_bytes"] / row["generated_tokens"],
            "removable_to_floor_bytes_per_generated_token": (row["lru_h2d_bytes"] - row["demand_floor_h2d_bytes"]) / row["generated_tokens"],
            "belady_realized_gain_bytes_per_generated_token": (row["lru_h2d_bytes"] - row["belady_h2d_bytes"]) / row["generated_tokens"],
            "belady_headroom": row["belady_headroom"],
            "symmetric_relative_traffic_difference": highlight["symmetric_relative_traffic_difference"],
            "absolute_belady_headroom_gap": highlight["absolute_belady_headroom_gap"],
            "eligible_pair_count_in_selected_tier_tolerance": highlight["selected_tier_tolerance_pair_count"],
            "selected_tier": highlight["tier"],
            "selected_tolerance": highlight["tolerance"],
        })
    return rows


def render_publication_figure(
    variants: Sequence[Mapping[str, Any]],
    highlight: Mapping[str, Any],
    svg_path: Path,
    pdf_path: Path,
    source_csv_path: Path,
) -> None:
    source_rows = figure_source_rows(variants, highlight)
    atomic_write_csv(source_csv_path, source_rows)
    lookup = _variant_lookup(variants)
    a = lookup[str(highlight["variant_id_a"])]
    b = lookup[str(highlight["variant_id_b"])]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.0, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    for context in (1024, 2048, 4096):
        for model, marker in MODEL_MARKERS.items():
            subset = [row for row in variants if int(row["context_tokens"]) == context and row["model"] == model]
            if not subset:
                continue
            ax_a.scatter(
                [float(row["h2d_bytes_per_generated_token"]) / MIB for row in subset],
                [100.0 * float(row["belady_headroom"]) for row in subset],
                s=32,
                marker=marker,
                facecolor=CONTEXT_COLORS[context],
                edgecolor="white",
                linewidth=0.45,
                alpha=0.78,
                label=f"{context // 1024}K, {model.replace('SmolLM2-', '')}",
                zorder=2,
            )
    x_values = [float(row["h2d_bytes_per_generated_token"]) / MIB for row in variants]
    y_values = [100.0 * float(row["belady_headroom"]) for row in variants]
    ax_a.set_xlim(0, max(x_values) * 1.06)
    ax_a.set_ylim(0, max(y_values) * 1.08 if max(y_values) > 0 else 1)
    ax_a.set_xlabel("Uniform2K LRU H2D traffic (MiB / generated token)")
    ax_a.set_ylabel("Belady replacement headroom (%)")
    ax_a.set_title("A  Raw traffic and placement headroom", loc="left", fontweight="bold")
    ax_a.grid(True, color="#D9D9D9", linewidth=0.6, alpha=0.7, zorder=0)
    ax_a.legend(frameon=False, ncol=2, loc="upper left")

    pair = [a, b]
    labels = [f"{row['suite_id']} · {row['workload_display']}\n{str(row['public_source_id']).split(':', 1)[-1][:8]}" for row in pair]
    compulsory = np.asarray([float(row["demand_floor_h2d_bytes"]) / row["generated_tokens"] / MIB for row in pair])
    removable = np.asarray([(float(row["lru_h2d_bytes"]) - float(row["demand_floor_h2d_bytes"])) / row["generated_tokens"] / MIB for row in pair])
    belady_gain = np.asarray([(float(row["lru_h2d_bytes"]) - float(row["belady_h2d_bytes"])) / row["generated_tokens"] / MIB for row in pair])
    y = np.arange(2)
    ax_b.barh(y, compulsory, color="#9ECAE1", edgecolor="white", height=0.55, label="First-touch demand floor")
    ax_b.barh(y, removable, left=compulsory, color="#F28E2B", edgecolor="white", height=0.55, label="Removable-to-floor component")
    for index, row in enumerate(pair):
        total = compulsory[index] + removable[index]
        realized_start = total - belady_gain[index]
        ax_b.plot([realized_start, total], [index, index], color="#8C2D04", linewidth=4.0, solid_capstyle="butt", zorder=4)
        ax_b.text(
            0.006,
            index,
            f"{total:.3f} MiB/token\n{100*float(row['belady_headroom']):.1f}% headroom",
            ha="left",
            va="center",
            fontsize=7.5,
            color="#17324D",
            fontweight="semibold",
        )
    max_total = float(np.max(compulsory + removable))
    ax_b.set_xlim(0, max_total * 1.08)
    ax_b.set_yticks(y, labels)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Uniform2K LRU H2D traffic (MiB / generated token)")
    ax_b.set_title("B  Deterministically selected traffic match", loc="left", fontweight="bold")
    ax_b.grid(True, axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7, zorder=0)
    ax_b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, columnspacing=1.1)
    ax_b.text(
        0.0,
        -0.34,
        f"Tier {highlight['tier']}, {100*float(highlight['tolerance']):.0f}% tolerance; "
        f"traffic difference {100*float(highlight['symmetric_relative_traffic_difference']):.2f}%; "
        f"headroom gap {100*float(highlight['absolute_belady_headroom_gap']):.2f} points. "
        f"Total eligible pairs in this tier/tolerance: {highlight['selected_tier_tolerance_pair_count']}. "
        "Dark segment marks the gain realized by Belady.",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        wrap=True,
    )
    fig.subplots_adjust(wspace=0.33, bottom=0.34)
    _atomic_savefig(fig, svg_path)
    _atomic_savefig(fig, pdf_path)
    plt.close(fig)
