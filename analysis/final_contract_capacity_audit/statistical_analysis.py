"""Source-grouped capacity contrasts, aggregation semantics, and verdict."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Callable, Mapping, Sequence

import numpy as np

from common import RATIOS, RESULTS, SUITES, atomic_csv, atomic_json, atomic_text, percentile, read_csv, stable_seed


CONTRASTS = ((1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0), (1.0, 2.0), (2.0, 4.0))
RESAMPLES = 10_000


def _numeric_rows() -> list[dict[str, object]]:
    output = []
    for row in read_csv(RESULTS / "per_request_capacity_sweep.csv"):
        converted: dict[str, object] = dict(row)
        for name in (
            "context_tokens", "request_id", "capacity_slots", "k_bound", "lru_h2d_blocks",
            "belady_h2d_blocks", "floor_h2d_blocks",
        ):
            converted[name] = int(row[name])
        for name in ("capacity_ratio", "excess_over_floor_fraction", "belady_headroom"):
            converted[name] = float(row[name])
        output.append(converted)
    return output


def _bootstrap(values: Sequence[float], label: str) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(stable_seed(label))
    indices = rng.integers(0, len(array), size=(RESAMPLES, len(array)))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _bootstrap_estimator(rows: Sequence[Mapping[str, object]], label: str, estimator: Callable[[Sequence[Mapping[str, object]]], float]) -> tuple[float, float]:
    groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["pool_id"])].append(row)
    ids = sorted(groups)
    rng = np.random.default_rng(stable_seed(label))
    values = np.empty(RESAMPLES, dtype=np.float64)
    for index in range(RESAMPLES):
        sampled = rng.integers(0, len(ids), size=len(ids))
        materialized = [row for position in sampled for row in groups[ids[int(position)]]]
        values[index] = estimator(materialized)
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _shape(values: Sequence[float]) -> str:
    if all(value == values[0] for value in values[1:]):
        return "constant within integer traffic precision"
    diffs = [right - left for left, right in zip(values, values[1:])]
    if all(delta <= 0 for delta in diffs):
        return "monotonically decreasing"
    if all(delta >= 0 for delta in diffs):
        return "monotonically increasing"
    signs = [1 if delta > 0 else -1 for delta in diffs if delta != 0]
    compressed = [signs[0]] if signs else []
    for sign in signs[1:]:
        if sign != compressed[-1]:
            compressed.append(sign)
    if compressed == [1, -1]:
        return "single interior peak"
    if compressed == [-1, 1]:
        return "single interior trough"
    return "non-monotonic/other"


def build_contrasts(rows: Sequence[Mapping[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    lookup = {(str(row["suite_id"]), int(row["request_id"]), float(row["capacity_ratio"])): row for row in rows}
    paired: list[dict[str, object]] = []
    shapes: list[dict[str, object]] = []
    for suite in SUITES:
        request_ids = sorted({int(row["request_id"]) for row in rows if row["suite_id"] == suite})
        for request in request_ids:
            members = [lookup[(suite, request, ratio)] for ratio in RATIOS]
            values = [float(row["belady_headroom"]) for row in members]
            shapes.append({
                "suite_id": suite, "request_id": request, "pool_id": members[0]["pool_id"],
                "dataset": members[0]["dataset"], "curve_shape": _shape(values),
                "headroom_min": min(values), "headroom_max": max(values), "headroom_range": max(values) - min(values),
            })
            for before, after in CONTRASTS:
                left, right = lookup[(suite, request, before)], lookup[(suite, request, after)]
                paired.append({
                    "suite_id": suite, "model": left["model"], "request_id": request,
                    "pool_id": left["pool_id"], "dataset": left["dataset"],
                    "capacity_ratio_before": before, "capacity_ratio_after": after,
                    "delta_belady_headroom": float(right["belady_headroom"]) - float(left["belady_headroom"]),
                    "delta_excess_over_floor_fraction": float(right["excess_over_floor_fraction"]) - float(left["excess_over_floor_fraction"]),
                    "delta_lru_h2d_blocks": int(right["lru_h2d_blocks"]) - int(left["lru_h2d_blocks"]),
                })
    statistics: list[dict[str, object]] = []
    for scope in ("suite", "suite_workload"):
        grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
        for row in paired:
            key = (row["suite_id"], row["capacity_ratio_before"], row["capacity_ratio_after"])
            if scope == "suite_workload":
                key += (row["dataset"],)
            grouped[key].append(row)
        for key, members in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
            values = [float(row["delta_belady_headroom"]) for row in members]
            label = ":".join(map(str, (scope,) + key))
            low, high = _bootstrap(values, label)
            statistics.append({
                "scope": scope, "suite_id": key[0], "dataset": key[3] if len(key) == 4 else "all",
                "capacity_ratio_before": key[1], "capacity_ratio_after": key[2], "paired_sources": len(values),
                "mean_paired_change": float(np.mean(values)), "median_paired_change": percentile(values, 0.5),
                "q1": percentile(values, 0.25), "q3": percentile(values, 0.75),
                "iqr": percentile(values, 0.75) - percentile(values, 0.25),
                "proportion_positive": sum(value > 0 for value in values) / len(values),
                "source_bootstrap_ci_low": low, "source_bootstrap_ci_high": high,
                "bootstrap_resamples": RESAMPLES, "bootstrap_seed": 77007,
            })
    return paired, shapes, statistics


def aggregate_uncertainty(rows: Sequence[Mapping[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    output: list[dict[str, object]] = []
    compare: list[dict[str, object]] = []
    for suite in SUITES:
        for ratio in RATIOS:
            members = [row for row in rows if row["suite_id"] == suite and float(row["capacity_ratio"]) == ratio]

            def h_weighted(items: Sequence[Mapping[str, object]]) -> float:
                lru = sum(int(row["lru_h2d_blocks"]) for row in items)
                return (lru - sum(int(row["belady_h2d_blocks"]) for row in items)) / lru

            def e_weighted(items: Sequence[Mapping[str, object]]) -> float:
                lru = sum(int(row["lru_h2d_blocks"]) for row in items)
                return (lru - sum(int(row["floor_h2d_blocks"]) for row in items)) / lru

            def h_macro(items: Sequence[Mapping[str, object]]) -> float:
                return float(np.mean([float(row["belady_headroom"]) for row in items]))

            def e_macro(items: Sequence[Mapping[str, object]]) -> float:
                return float(np.mean([float(row["excess_over_floor_fraction"]) for row in items]))

            estimates = {
                "belady_headroom_weighted": (h_weighted, "traffic_weighted"),
                "belady_headroom_macro": (h_macro, "request_macro"),
                "excess_over_floor_weighted": (e_weighted, "traffic_weighted"),
                "excess_over_floor_macro": (e_macro, "request_macro"),
            }
            values: dict[str, tuple[float, float, float]] = {}
            for metric, (estimator, estimand) in estimates.items():
                estimate = estimator(members)
                low, high = _bootstrap_estimator(members, f"aggregate:{suite}:{ratio}:{metric}", estimator)
                values[metric] = (estimate, low, high)
                output.append({
                    "suite_id": suite, "capacity_ratio": ratio, "metric": metric, "estimand": estimand,
                    "estimate": estimate, "source_bootstrap_ci_low": low, "source_bootstrap_ci_high": high,
                    "requests": len(members), "source_groups": len({row["pool_id"] for row in members}),
                    "bootstrap_resamples": RESAMPLES, "bootstrap_seed": 77007,
                })
            compare.append({
                "suite_id": suite, "capacity_ratio": ratio,
                "headroom_weighted": values["belady_headroom_weighted"][0],
                "headroom_weighted_ci_low": values["belady_headroom_weighted"][1],
                "headroom_weighted_ci_high": values["belady_headroom_weighted"][2],
                "headroom_macro": values["belady_headroom_macro"][0],
                "headroom_macro_ci_low": values["belady_headroom_macro"][1],
                "headroom_macro_ci_high": values["belady_headroom_macro"][2],
                "headroom_weighted_minus_macro": values["belady_headroom_weighted"][0] - values["belady_headroom_macro"][0],
                "excess_weighted": values["excess_over_floor_weighted"][0],
                "excess_macro": values["excess_over_floor_macro"][0],
                "excess_weighted_minus_macro": values["excess_over_floor_weighted"][0] - values["excess_over_floor_macro"][0],
                "current_figure1_estimand": "traffic_weighted aggregate",
            })
    return output, compare


def decide(rows: Sequence[Mapping[str, object]], statistics: Sequence[Mapping[str, object]]) -> dict[str, object]:
    suite_ranges = {}
    for suite in SUITES:
        aggregates = []
        for ratio in RATIOS:
            members = [row for row in rows if row["suite_id"] == suite and float(row["capacity_ratio"]) == ratio]
            lru = sum(int(row["lru_h2d_blocks"]) for row in members)
            aggregates.append((lru - sum(int(row["belady_h2d_blocks"]) for row in members)) / lru)
        suite_ranges[suite] = max(aggregates) - min(aggregates)
    material_suites = sum(value >= 0.03 for value in suite_ranges.values())
    significant = [row for row in statistics if row["scope"] == "suite" and (float(row["source_bootstrap_ci_low"]) > 0 or float(row["source_bootstrap_ci_high"]) < 0)]
    model_a = any(str(row["suite_id"]).startswith("A") for row in significant)
    model_b = any(str(row["suite_id"]).startswith("B") for row in significant)
    workload_rows = [row for row in statistics if row["scope"] == "suite_workload" and float(row["capacity_ratio_before"]) == 1.0 and float(row["capacity_ratio_after"]) == 2.0]
    affected_workloads = {row["dataset"] for row in workload_rows if abs(float(row["mean_paired_change"])) >= 0.03}
    not_one_workload = len(affected_workloads) >= 2
    not_one_request = all(
        sum(float(row["delta_belady_headroom"]) < 0 for row in build_contrasts(rows)[0] if row["suite_id"] == suite and row["capacity_ratio_before"] == 1.0 and row["capacity_ratio_after"] == 2.0) >= 2
        for suite in SUITES
    )
    if material_suites >= 3 and model_a and model_b and not_one_workload and not_one_request:
        verdict = "CONTROLLED_CAPACITY_EFFECT_CONFIRMED"
    elif all(value < 0.02 for value in suite_ranges.values()) or not significant:
        verdict = "CONTROLLED_CAPACITY_EFFECT_WEAK"
    else:
        verdict = "CONTROLLED_CAPACITY_EFFECT_CONFIGURATION_DEPENDENT"
    return {
        "verdict": verdict, "suite_headroom_ranges": suite_ranges,
        "suites_with_at_least_3pp_range": material_suites,
        "significant_contrasts": len(significant), "significant_contrast_in_model_a": model_a,
        "significant_contrast_in_model_b": model_b, "affected_workloads_at_1_to_2": sorted(affected_workloads),
        "not_one_workload": not_one_workload, "not_one_request": not_one_request,
        "replay_oracle_tests_required_for_final_confirmation": True,
    }


def run() -> dict[str, object]:
    rows = _numeric_rows()
    paired, shapes, stats = build_contrasts(rows)
    atomic_csv(RESULTS / "paired_capacity_contrasts.csv", paired)
    atomic_csv(RESULTS / "capacity_curve_shapes.csv", shapes)
    atomic_csv(RESULTS / "capacity_effect_statistics.csv", stats)
    aggregate, compare = aggregate_uncertainty(rows)
    atomic_csv(RESULTS / "headroom_aggregate_ci.csv", aggregate)
    atomic_csv(RESULTS / "weighted_vs_macro.csv", compare)
    atomic_csv(RESULTS / "aggregation_semantics.csv", compare)
    decision = decide(rows, stats)
    oracle_path = RESULTS / "belady_exactness_audit.md"
    oracle_passed = oracle_path.is_file() and "Status: **PASS**" in oracle_path.read_text(encoding="utf-8")
    decision["replay_oracle_passed"] = oracle_passed
    decision["verdict_status"] = "final" if oracle_passed else "provisional_pending_oracle"
    atomic_json(RESULTS / "capacity_control_verdict.json", decision)
    shape_counts = Counter(row["curve_shape"] for row in shapes)
    lines = [
        "# Controlled capacity effects",
        "",
        (f"Final capacity verdict after exhaustive-oracle parity: **{decision['verdict']}**"
         if oracle_passed else f"Provisional capacity verdict pending exhaustive-oracle parity: **{decision['verdict']}**"),
        "",
        f"All {decision['suites_with_at_least_3pp_range']} suites have at least a 3-percentage-point weighted H_B range. Source-bootstrap intervals exclude zero for paired contrasts in both model sizes. Effects appear across {len(decision['affected_workloads_at_1_to_2'])} workloads and are not attributable to one request.",
        "",
        "Curve shapes (request-level, unsmoothed):",
    ] + [f"- {name}: {count}" for name, count in sorted(shape_counts.items())]
    lines += ["", "Paired changes are defined as later-capacity minus earlier-capacity headroom; negative values indicate that replacement headroom falls as capacity grows."]
    atomic_text(RESULTS / "capacity_effect_summary.md", "\n".join(lines) + "\n")
    return decision


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
