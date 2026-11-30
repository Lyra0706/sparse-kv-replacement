"""Publication figures for the frozen Experiment-7 analyses."""

from __future__ import annotations

import csv
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from common import RATIOS, RESULTS, SUITES, atomic_csv, read_csv


LABELS = {
    "A1": "SmolLM2-135M / 1K",
    "A2": "SmolLM2-135M / 2K",
    "A3": "SmolLM2-135M / 4K",
    "B1": "SmolLM2-360M-Instruct / 2K",
    "B2": "SmolLM2-360M-Instruct / 4K",
}
SHORT_LABELS = {
    "A1": "135M / 1K",
    "A2": "135M / 2K",
    "A3": "135M / 4K",
    "B1": "360M-Instruct / 2K",
    "B2": "360M-Instruct / 4K",
}
COLORS = {
    "A1": "#0072B2",
    "A2": "#D55E00",
    "A3": "#009E73",
    "B1": "#7A5195",
    "B2": "#E69F00",
}


def _configure() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.8,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def _atomic_save(fig: mpl.figure.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        fig.savefig(temporary, bbox_inches="tight", facecolor="white", metadata={
            "Title": path.stem.replace("_", " "),
            "Creator": "Experiment 7 CPU-only analysis",
        })
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _capacity_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    ci_lookup = {}
    for row in read_csv(RESULTS / "headroom_aggregate_ci.csv"):
        if row["metric"] == "belady_headroom_weighted":
            ci_lookup[(row["suite_id"], float(row["capacity_ratio"]))] = (
                float(row["source_bootstrap_ci_low"]), float(row["source_bootstrap_ci_high"])
            )
    rows: list[dict[str, object]] = []
    uniform: list[dict[str, object]] = []
    for row in read_csv(RESULTS / "per_suite_capacity_sweep.csv"):
        suite = row["suite_id"]
        ratio = float(row["capacity_ratio"])
        headroom = float(row["belady_headroom_weighted"])
        excess = float(row["excess_over_floor_fraction_weighted"])
        low, high = ci_lookup[(suite, ratio)]
        item = {
            "panel": "B",
            "suite_id": suite,
            "public_label": LABELS[suite],
            "model": row["model"],
            "context_tokens": int(row["context_tokens"]),
            "capacity_ratio": ratio,
            "capacity_slots": int(row["capacity_slots"]),
            "lru_h2d_blocks": int(row["lru_h2d_blocks"]),
            "belady_h2d_blocks": int(row["belady_h2d_blocks"]),
            "floor_h2d_blocks": int(row["floor_h2d_blocks"]),
            "floor_fraction_of_lru": 1.0 - excess,
            "excess_over_floor_fraction": excess,
            "belady_headroom": headroom,
            "belady_headroom_ci_low": low,
            "belady_headroom_ci_high": high,
            "belady_residual_gap_fraction": excess - headroom,
        }
        rows.append(item)
        if ratio == 2.0:
            uniform.append(dict(item, panel="A"))
    return rows, uniform


def capacity_control_figure() -> None:
    rows, uniform = _capacity_rows()
    atomic_csv(RESULTS / "fig_capacity_control_source.csv", uniform + rows)

    fig = plt.figure(figsize=(11.2, 6.4))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.12, 1), height_ratios=(1, 1), hspace=0.36, wspace=0.28)
    ax_a = fig.add_subplot(grid[:, 0])
    ax_b1 = fig.add_subplot(grid[0, 1])
    ax_b2 = fig.add_subplot(grid[1, 1], sharex=ax_b1, sharey=ax_b1)

    ordered = [next(row for row in uniform if row["suite_id"] == suite) for suite in SUITES]
    y = np.arange(len(ordered))
    floor = np.asarray([row["floor_fraction_of_lru"] for row in ordered]) * 100
    gain = np.asarray([row["belady_headroom"] for row in ordered]) * 100
    residual = np.asarray([row["belady_residual_gap_fraction"] for row in ordered]) * 100
    ax_a.barh(y, floor, color="#B7B7B7", edgecolor="white", height=0.62, label="Demand-only first-fetch floor")
    ax_a.barh(y, gain, left=floor, color="#0072B2", edgecolor="white", height=0.62, label="Belady-realized gain")
    ax_a.barh(y, residual, left=floor + gain, color="#D9EAF3", edgecolor="white", height=0.62, label="Residual gap above floor")
    ci_low = np.asarray([row["belady_headroom_ci_low"] for row in ordered]) * 100
    ci_high = np.asarray([row["belady_headroom_ci_high"] for row in ordered]) * 100
    ax_a.errorbar(gain, y + 0.37, xerr=np.vstack((gain - ci_low, ci_high - gain)), fmt="o", ms=3.2,
                  color="#111111", capsize=2.5, lw=1.0, label=r"$H_B$ with source-bootstrap 95% CI")
    ax_a.set_yticks(y, [SHORT_LABELS[row["suite_id"]] for row in ordered])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 100)
    ax_a.set_xlabel("Share of event-atomic LRU H2D traffic (%)")
    ax_a.set_title("A  Uniform2K traffic decomposition", loc="left", fontweight="bold")
    ax_a.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=False)

    by_suite: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_suite[str(row["suite_id"])].append(row)
    for axis, suites, title in (
        (ax_b1, ("A1", "A2", "A3"), "B1  SmolLM2-135M"),
        (ax_b2, ("B1", "B2"), "B2  SmolLM2-360M-Instruct"),
    ):
        for suite in suites:
            series = sorted(by_suite[suite], key=lambda row: float(row["capacity_ratio"]))
            x = np.asarray([row["capacity_ratio"] for row in series])
            h = np.asarray([row["belady_headroom"] for row in series]) * 100
            e = np.asarray([row["excess_over_floor_fraction"] for row in series]) * 100
            lo = np.asarray([row["belady_headroom_ci_low"] for row in series]) * 100
            hi = np.asarray([row["belady_headroom_ci_high"] for row in series]) * 100
            color = COLORS[suite]
            axis.plot(x, e, "--", marker="s", ms=3.8, color=color, alpha=0.78,
                      label=f"{SHORT_LABELS[suite]}: E(B)")
            axis.plot(x, h, "-", marker="o", ms=4.0, color=color,
                      label=f"{SHORT_LABELS[suite]}: H_B(B)")
            axis.fill_between(x, lo, hi, color=color, alpha=0.10, linewidth=0)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_ylabel("Traffic fraction (%)")
        axis.set_ylim(-1, 70)
        axis.grid(color="#E1E1E1", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.legend(loc="upper right", ncol=2 if len(suites) == 3 else 1, frameon=False,
                    columnspacing=0.8, handlelength=2.2)
    ax_b2.set_xlabel(r"Finite capacity $B/K_{bound}$")
    ax_b2.set_xticks(RATIOS, ["1", "1.5", "2", "3", "4"])
    fig.text(0.72, 0.985, "Same immutable demand traces; only finite capacity varies", ha="center", va="top", fontsize=8.5)

    _atomic_save(fig, RESULTS / "fig_capacity_control.svg")
    _atomic_save(fig, RESULTS / "fig_capacity_control.pdf")
    plt.close(fig)


def pair_gap_figure() -> None:
    rows = read_csv(RESULTS / "pair_gap_distribution.csv")
    wanted = {
        "tier_1_le_5pct": "Fixed model/context",
        "same_workload_le_5pct": "Same workload",
        "all_eligible_le_5pct": "All eligible",
        "tier_1_le_10pct": "Fixed model/context",
        "same_workload_le_10pct": "Same workload",
        "all_eligible_le_10pct": "All eligible",
    }
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["distribution"] in wanted:
            grouped[row["distribution"]].append(float(row["absolute_belady_headroom_gap"]) * 100)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.65), sharex=True, sharey=True)
    palette = {"Fixed model/context": "#0072B2", "Same workload": "#D55E00", "All eligible": "#009E73"}
    for axis, suffix, title in zip(axes, ("5pct", "10pct"), ("A  Raw traffic difference <=5%", "B  Raw traffic difference <=10%")):
        for prefix in ("tier_1", "same_workload", "all_eligible"):
            key = f"{prefix}_le_{suffix}"
            values = np.sort(np.asarray(grouped[key]))
            ecdf = np.arange(1, len(values) + 1) / len(values)
            label = wanted[key]
            axis.step(values, ecdf, where="post", color=palette[label], label=f"{label} (n={len(values)})")
        axis.axvline(3, color="#777777", linestyle=":", linewidth=0.9)
        axis.axvline(5, color="#333333", linestyle=":", linewidth=0.9)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel(r"Absolute matched-capacity headroom gap $|\Delta H_B|$ (pp)")
        axis.set_xlim(0, 24)
        axis.set_ylim(0, 1.01)
        axis.grid(color="#E3E3E3", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.legend(loc="lower right", frameon=False)
    axes[0].set_ylabel("Empirical cumulative fraction")
    axes[1].annotate("3 pp", xy=(3, 0.02), xytext=(3.3, 0.08), color="#666666", fontsize=7)
    axes[1].annotate("5 pp", xy=(5, 0.02), xytext=(5.3, 0.16), color="#333333", fontsize=7)
    fig.suptitle("Matched raw traffic does not imply matched replacement headroom", y=1.02, fontsize=11, fontweight="bold")

    _atomic_save(fig, RESULTS / "fig_pair_gap_distribution.svg")
    _atomic_save(fig, RESULTS / "fig_pair_gap_distribution.pdf")
    plt.close(fig)


def run() -> None:
    _configure()
    capacity_control_figure()
    pair_gap_figure()
    print("PASS publication figures")


if __name__ == "__main__":
    run()
