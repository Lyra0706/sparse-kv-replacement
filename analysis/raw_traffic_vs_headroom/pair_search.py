"""Deterministic exhaustive matched-pair search for Experiment 6C."""

from __future__ import annotations

import itertools
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


TOLERANCES = ((0.05, "strict_5pct"), (0.10, "relaxed_10pct"))
GAP_THRESHOLDS = (0.03, 0.05, 0.08, 0.10)


def symmetric_relative_difference(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        raise ValueError("traffic must be positive")
    return 2.0 * abs(a - b) / (a + b)


def pair_tier(a: Mapping[str, Any], b: Mapping[str, Any]) -> int:
    if a["model"] == b["model"] and int(a["context_tokens"]) == int(b["context_tokens"]):
        return 1
    if a["model"] == b["model"]:
        return 2
    return 3


def is_within_tolerance(a: float, b: float, tolerance: float) -> bool:
    """Compare positive traffic values with a relative 1e-12 boundary allowance.

    Callers must check that both values are positive; this helper accepts only
    the 5% and 10% thresholds and does not validate the traffic inputs itself.
    """

    if tolerance not in (0.05, 0.10):
        raise ValueError("only preregistered tolerances are allowed")
    return 2.0 * abs(a - b) <= tolerance * (a + b) + 1e-12 * (a + b)


def _ordered_endpoints(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    key_a = (str(a["public_source_id"]), str(a["variant_id"]))
    key_b = (str(b["public_source_id"]), str(b["variant_id"]))
    return (a, b) if key_a <= key_b else (b, a)


def enumerate_eligible_pairs(variants: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sorted_variants = sorted(variants, key=lambda row: str(row["variant_id"]))
    seen_base: set[str] = set()
    for left, right in itertools.combinations(sorted_variants, 2):
        if left["public_source_id"] == right["public_source_id"]:
            continue
        a, b = _ordered_endpoints(left, right)
        traffic_a = float(a["h2d_bytes_per_generated_token"])
        traffic_b = float(b["h2d_bytes_per_generated_token"])
        difference = symmetric_relative_difference(traffic_a, traffic_b)
        tier = pair_tier(a, b)
        base_pair_id = f"{a['variant_id']}__{b['variant_id']}"
        if base_pair_id in seen_base:
            raise ValueError(f"duplicate unordered pair: {base_pair_id}")
        seen_base.add(base_pair_id)
        for tolerance, tolerance_label in TOLERANCES:
            if not is_within_tolerance(traffic_a, traffic_b, tolerance):
                continue
            rows.append({
                "analysis_pair_id": f"{tolerance_label}:{base_pair_id}",
                "base_pair_id": base_pair_id,
                "tier": tier,
                "tolerance": tolerance,
                "tolerance_label": tolerance_label,
                "source_id_a": a["public_source_id"],
                "source_id_b": b["public_source_id"],
                "variant_id_a": a["variant_id"],
                "variant_id_b": b["variant_id"],
                "suite_a": a["suite_id"],
                "suite_b": b["suite_id"],
                "workload_a": a["workload_display"],
                "workload_b": b["workload_display"],
                "model_a": a["model"],
                "model_b": b["model"],
                "context_a": a["context_tokens"],
                "context_b": b["context_tokens"],
                "traffic_bytes_per_token_a": traffic_a,
                "traffic_bytes_per_token_b": traffic_b,
                "symmetric_relative_traffic_difference": difference,
                "belady_headroom_a": a["belady_headroom"],
                "belady_headroom_b": b["belady_headroom"],
                "absolute_belady_headroom_gap": abs(float(a["belady_headroom"]) - float(b["belady_headroom"])),
                "removable_fraction_a": a["removable_fraction"],
                "removable_fraction_b": b["removable_fraction"],
                "absolute_removable_fraction_gap": abs(float(a["removable_fraction"]) - float(b["removable_fraction"])),
                "lru_h2d_blocks_a": a["lru_h2d_blocks"],
                "lru_h2d_blocks_b": b["lru_h2d_blocks"],
                "belady_h2d_blocks_a": a["belady_h2d_blocks"],
                "belady_h2d_blocks_b": b["belady_h2d_blocks"],
                "demand_floor_h2d_blocks_a": a["demand_floor_h2d_blocks"],
                "demand_floor_h2d_blocks_b": b["demand_floor_h2d_blocks"],
                "block_bytes_a": a["block_bytes"],
                "block_bytes_b": b["block_bytes"],
            })
    rows.sort(key=lambda row: (int(row["tier"]), float(row["tolerance"]), str(row["source_id_a"]), str(row["source_id_b"]), str(row["variant_id_a"]), str(row["variant_id_b"])))
    if len({row["analysis_pair_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate analysis pair")
    return rows


def _percentile(values: Sequence[float], q: float) -> float | str:
    return float(np.quantile(np.asarray(values, dtype=float), q, method="linear")) if values else ""


def summarize_pairs(
    pairs: Sequence[Mapping[str, Any]],
    *,
    analysis: str = "population",
    group_value: str = "all",
    include_all_tiers: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tiers: Iterable[int | str] = (1, 2, 3, "ALL") if include_all_tiers else (1, 2, 3)
    for tolerance, tolerance_label in TOLERANCES:
        for tier in tiers:
            subset = [row for row in pairs if float(row["tolerance"]) == tolerance and (tier == "ALL" or int(row["tier"]) == tier)]
            gaps = [float(row["absolute_belady_headroom_gap"]) for row in subset]
            sources = {str(row["source_id_a"]) for row in subset} | {str(row["source_id_b"]) for row in subset}
            summary: dict[str, Any] = {
                "analysis": analysis,
                "group": group_value,
                "tier": tier,
                "tolerance": tolerance,
                "tolerance_label": tolerance_label,
                "pair_count": len(subset),
                "unique_source_groups": len(sources),
                "median_belady_headroom_gap": _percentile(gaps, 0.5),
                "q1_belady_headroom_gap": _percentile(gaps, 0.25),
                "q3_belady_headroom_gap": _percentile(gaps, 0.75),
                "iqr_belady_headroom_gap": (float(_percentile(gaps, 0.75)) - float(_percentile(gaps, 0.25))) if gaps else "",
                "p90_belady_headroom_gap": _percentile(gaps, 0.9),
                "maximum_belady_headroom_gap": max(gaps) if gaps else "",
            }
            for threshold in GAP_THRESHOLDS:
                label = int(round(100 * threshold))
                summary[f"fraction_gap_ge_{label}pp"] = sum(gap >= threshold for gap in gaps) / len(gaps) if gaps else ""
            rows.append(summary)
    return rows


def deterministic_highlight(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    for tier in (1, 2, 3):
        tier_rows = [row for row in pairs if int(row["tier"]) == tier]
        if not tier_rows:
            continue
        for tolerance, _ in TOLERANCES:
            subset = [row for row in tier_rows if float(row["tolerance"]) == tolerance]
            if subset:
                chosen = min(
                    subset,
                    key=lambda row: (
                        -float(row["absolute_belady_headroom_gap"]),
                        str(row["source_id_a"]),
                        str(row["source_id_b"]),
                        str(row["variant_id_a"]),
                        str(row["variant_id_b"]),
                    ),
                )
                output = dict(chosen)
                output["selected_tier_tolerance_pair_count"] = len(subset)
                return output
    return None


def same_workload_pairs(pairs: Sequence[Mapping[str, Any]], workload_display: str | None = None) -> list[dict[str, Any]]:
    rows = [row for row in pairs if row["workload_a"] == row["workload_b"]]
    if workload_display is not None:
        rows = [row for row in rows if row["workload_a"] == workload_display]
    return rows


def fixed_context_pairs(pairs: Sequence[Mapping[str, Any]], suite_id: str) -> list[dict[str, Any]]:
    return [row for row in pairs if row["suite_a"] == suite_id and row["suite_b"] == suite_id]


def relaxed_unique_pairs(pairs: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    rows = [row for row in pairs if float(row["tolerance"]) == 0.10]
    if len({str(row["base_pair_id"]) for row in rows}) != len(rows):
        raise ValueError("relaxed set contains duplicate base pairs")
    return rows


def source_disjoint_witness(pairs: Sequence[Mapping[str, Any]], minimum_gap: float) -> list[dict[str, Any]]:
    qualifying = [
        row for row in relaxed_unique_pairs(pairs)
        if float(row["absolute_belady_headroom_gap"]) >= minimum_gap
    ]
    qualifying.sort(key=lambda row: (
        int(row["tier"]),
        -float(row["absolute_belady_headroom_gap"]),
        str(row["source_id_a"]),
        str(row["source_id_b"]),
        str(row["variant_id_a"]),
        str(row["variant_id_b"]),
    ))
    for first, second in itertools.combinations(qualifying, 2):
        sources = {str(first["source_id_a"]), str(first["source_id_b"]), str(second["source_id_a"]), str(second["source_id_b"])}
        if len(sources) == 4:
            return [dict(first), dict(second)]
    return []


def no_single_source_drives(pairs: Sequence[Mapping[str, Any]], minimum_gap: float) -> bool:
    qualifying = [row for row in relaxed_unique_pairs(pairs) if float(row["absolute_belady_headroom_gap"]) >= minimum_gap]
    sources = {str(row["source_id_a"]) for row in qualifying} | {str(row["source_id_b"]) for row in qualifying}
    if len(sources) < 4:
        return False
    return all(any(source not in {str(row["source_id_a"]), str(row["source_id_b"])} for row in qualifying) for source in sources)

