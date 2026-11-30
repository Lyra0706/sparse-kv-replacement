"""Grouped-source statistical analyses and frozen verdict evaluation."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from pair_search import (
    fixed_context_pairs,
    no_single_source_drives,
    relaxed_unique_pairs,
    same_workload_pairs,
    source_disjoint_witness,
)


PRIMARY_TRAFFIC = "h2d_bytes_per_generated_token"
EVENT_TRAFFIC = "h2d_bytes_per_sparse_layer_event"


def _finite_arrays(x: Sequence[float], y: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    keep = np.isfinite(xa) & np.isfinite(ya)
    return xa[keep], ya[keep]


def correlation_value(x: Sequence[float], y: Sequence[float], method: str) -> float:
    xa, ya = _finite_arrays(x, y)
    if len(xa) < 2 or np.ptp(xa) == 0 or np.ptp(ya) == 0:
        return math.nan
    if method == "spearman":
        xa = rankdata(xa, method="average")
        ya = rankdata(ya, method="average")
    elif method != "pearson":
        raise ValueError(method)
    return float(np.corrcoef(xa, ya)[0, 1])


def stable_subseed(base_seed: int, analysis_key: str) -> int:
    digest = hashlib.sha256(analysis_key.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:4], "big")) % (2**32)


def grouped_bootstrap_ci(
    rows: Sequence[Mapping[str, Any]],
    x_key: str,
    y_key: str,
    method: str,
    *,
    resamples: int = 10_000,
    base_seed: int = 66_006,
    analysis_key: str = "default",
) -> tuple[float, float, int]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["public_source_id"])].append(row)
    group_ids = sorted(groups)
    if len(group_ids) < 2:
        return math.nan, math.nan, 0
    rng = np.random.default_rng(stable_subseed(base_seed, analysis_key))
    estimates: list[float] = []
    for _ in range(resamples):
        sampled = rng.integers(0, len(group_ids), size=len(group_ids))
        boot_rows = [row for index in sampled for row in groups[group_ids[int(index)]]]
        estimate = correlation_value(
            [float(row[x_key]) for row in boot_rows],
            [float(row[y_key]) for row in boot_rows],
            method,
        )
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        return math.nan, math.nan, 0
    lower, upper = np.quantile(np.asarray(estimates), [0.025, 0.975], method="linear")
    return float(lower), float(upper), len(estimates)


def _correlation_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    scope: str,
    group_type: str,
    group_value: str,
    x_key: str,
    y_key: str,
    test_name: str,
    resamples: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    unique_sources = len({str(row["public_source_id"]) for row in rows})
    output: list[dict[str, Any]] = []
    for method in ("spearman", "pearson"):
        estimate = correlation_value([float(row[x_key]) for row in rows], [float(row[y_key]) for row in rows], method)
        if unique_sources >= 3 and math.isfinite(estimate):
            lower, upper, valid = grouped_bootstrap_ci(
                rows,
                x_key,
                y_key,
                method,
                resamples=resamples,
                base_seed=base_seed,
                analysis_key=f"{scope}|{group_type}|{group_value}|{test_name}|{method}",
            )
            status = "PASS" if valid else "INSUFFICIENT_BOOTSTRAPS"
        else:
            lower, upper, valid, status = math.nan, math.nan, 0, "INSUFFICIENT_DATA"
        output.append({
            "scope": scope,
            "group_type": group_type,
            "group_value": group_value,
            "test": test_name,
            "x_metric": x_key,
            "y_metric": y_key,
            "method": method,
            "estimate": estimate if math.isfinite(estimate) else "",
            "ci95_lower": lower if math.isfinite(lower) else "",
            "ci95_upper": upper if math.isfinite(upper) else "",
            "bootstrap_valid_resamples": valid,
            "variant_count": len(rows),
            "independent_source_groups": unique_sources,
            "status": status,
        })
    return output


def population_correlations(
    variants: Sequence[Mapping[str, Any]],
    *,
    resamples: int = 10_000,
    base_seed: int = 66_006,
) -> list[dict[str, Any]]:
    tests = (
        (PRIMARY_TRAFFIC, "belady_headroom", "bytes_per_token_vs_belady_headroom"),
        (PRIMARY_TRAFFIC, "removable_fraction", "bytes_per_token_vs_removable_fraction"),
        (EVENT_TRAFFIC, "belady_headroom", "bytes_per_sparse_event_vs_belady_headroom"),
    )
    output: list[dict[str, Any]] = []
    groups: list[tuple[str, str, list[Mapping[str, Any]]]] = [("global", "all", list(variants))]
    for key in ("model", "context_tokens", "workload_display", "suite_id"):
        values = sorted({str(row[key]) for row in variants})
        groups.extend((key, value, [row for row in variants if str(row[key]) == value]) for value in values)
    for group_type, group_value, rows in groups:
        for x_key, y_key, name in tests:
            output.extend(_correlation_rows(
                rows,
                scope="population",
                group_type=group_type,
                group_value=group_value,
                x_key=x_key,
                y_key=y_key,
                test_name=name,
                resamples=resamples,
                base_seed=base_seed,
            ))
    return output


def quintile_boundaries(variants: Sequence[Mapping[str, Any]]) -> list[float]:
    values = np.asarray([float(row[PRIMARY_TRAFFIC]) for row in variants], dtype=float)
    return [float(value) for value in np.quantile(values, [0.2, 0.4, 0.6, 0.8], method="linear")]


def assign_quintile(value: float, boundaries: Sequence[float]) -> int:
    if len(boundaries) != 4:
        raise ValueError("four quintile boundaries required")
    return int(np.searchsorted(np.asarray(boundaries, dtype=float), value, side="left")) + 1


def _bin_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    bin_kind: str,
    bin_id: int,
    lower_edge: float,
    upper_edge: float,
) -> dict[str, Any]:
    traffic = [float(row[PRIMARY_TRAFFIC]) for row in rows]
    headroom = [float(row["belady_headroom"]) for row in rows]
    removable = [float(row["removable_fraction"]) for row in rows]
    if headroom:
        q1, median, q3 = np.quantile(np.asarray(headroom), [0.25, 0.5, 0.75], method="linear")
        minimum, maximum = min(headroom), max(headroom)
    else:
        q1 = median = q3 = minimum = maximum = math.nan
    return {
        "bin_kind": bin_kind,
        "bin_id": bin_id,
        "lower_edge_bytes_per_token": lower_edge,
        "upper_edge_bytes_per_token": upper_edge,
        "variant_count": len(rows),
        "independent_source_groups": len({str(row["public_source_id"]) for row in rows}),
        "traffic_min_bytes_per_token": min(traffic) if traffic else "",
        "traffic_max_bytes_per_token": max(traffic) if traffic else "",
        "belady_headroom_median": float(median) if math.isfinite(median) else "",
        "belady_headroom_q1": float(q1) if math.isfinite(q1) else "",
        "belady_headroom_q3": float(q3) if math.isfinite(q3) else "",
        "belady_headroom_iqr": float(q3 - q1) if math.isfinite(q1) else "",
        "belady_headroom_min": minimum if math.isfinite(minimum) else "",
        "belady_headroom_max": maximum if math.isfinite(maximum) else "",
        "belady_headroom_range": maximum - minimum if math.isfinite(minimum) else "",
        "removable_fraction_min": min(removable) if removable else "",
        "removable_fraction_max": max(removable) if removable else "",
        "removable_fraction_range": max(removable) - min(removable) if removable else "",
    }


def traffic_quintile_analysis(variants: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[float]]:
    boundaries = quintile_boundaries(variants)
    minimum = min(float(row[PRIMARY_TRAFFIC]) for row in variants)
    maximum = max(float(row[PRIMARY_TRAFFIC]) for row in variants)
    edges = [minimum, *boundaries, maximum]
    output = []
    for bin_id in range(1, 6):
        rows = [row for row in variants if assign_quintile(float(row[PRIMARY_TRAFFIC]), boundaries) == bin_id]
        output.append(_bin_summary(rows, bin_kind="global_quintile", bin_id=bin_id, lower_edge=edges[bin_id - 1], upper_edge=edges[bin_id]))
    return output, boundaries


def log_bin_analysis(variants: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[float]]:
    traffic = np.asarray([float(row[PRIMARY_TRAFFIC]) for row in variants], dtype=float)
    log_edges = np.linspace(np.log10(np.min(traffic)), np.log10(np.max(traffic)), 6)
    edges = np.power(10.0, log_edges)
    assignments = np.searchsorted(log_edges[1:-1], np.log10(traffic), side="right") + 1
    output = []
    for bin_id in range(1, 6):
        rows = [row for row, assignment in zip(variants, assignments) if int(assignment) == bin_id]
        output.append(_bin_summary(rows, bin_kind="equal_width_log10", bin_id=bin_id, lower_edge=float(edges[bin_id - 1]), upper_edge=float(edges[bin_id])))
    return output, [float(value) for value in edges]


def _feature_values(row: Mapping[str, Any], baseline: str) -> list[float]:
    if baseline == "context_length":
        return [float(row["context_tokens"])]
    if baseline == "context_over_k_bound":
        return [float(row["context_over_k_bound"])]
    if baseline == "model_plus_context":
        return [float(row["context_tokens"]), 1.0 if "360M" in str(row["model"]) else 0.0]
    if baseline == "raw_traffic_reference":
        return [float(row[PRIMARY_TRAFFIC])]
    raise ValueError(baseline)


def _fit_predict(train: Sequence[Mapping[str, Any]], test: Sequence[Mapping[str, Any]], baseline: str, y_key: str) -> np.ndarray:
    x_train = np.asarray([_feature_values(row, baseline) for row in train], dtype=float)
    x_test = np.asarray([_feature_values(row, baseline) for row in test], dtype=float)
    mean = np.mean(x_train, axis=0)
    scale = np.std(x_train, axis=0)
    scale[scale == 0] = 1.0
    design_train = np.column_stack([np.ones(len(train)), (x_train - mean) / scale])
    design_test = np.column_stack([np.ones(len(test)), (x_test - mean) / scale])
    target = np.asarray([float(row[y_key]) for row in train], dtype=float)
    coefficients = np.linalg.lstsq(design_train, target, rcond=None)[0]
    return design_test @ coefficients


def grouped_loso_predictions(variants: Sequence[Mapping[str, Any]], baseline: str, y_key: str = "belady_headroom") -> list[float]:
    predictions = np.empty(len(variants), dtype=float)
    sources = sorted({str(row["public_source_id"]) for row in variants})
    for source in sources:
        test_indices = [index for index, row in enumerate(variants) if str(row["public_source_id"]) == source]
        train = [row for row in variants if str(row["public_source_id"]) != source]
        test = [variants[index] for index in test_indices]
        if not train or not test:
            raise ValueError("invalid leave-one-source-out fold")
        fold_predictions = _fit_predict(train, test, baseline, y_key)
        for index, prediction in zip(test_indices, fold_predictions):
            predictions[index] = prediction
    return [float(value) for value in predictions]


def prediction_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    errors = y - p
    denominator = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "out_of_sample_r2": 1.0 - float(np.sum(errors**2)) / denominator if denominator > 0 else math.nan,
    }


def residual_analysis(
    variants: Sequence[Mapping[str, Any]],
    *,
    resamples: int = 10_000,
    base_seed: int = 66_006,
) -> tuple[list[dict[str, Any]], str]:
    actual = [float(row["belady_headroom"]) for row in variants]
    output: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, float]] = {}
    context_baselines = ("context_length", "context_over_k_bound", "model_plus_context")
    all_baselines = (*context_baselines, "raw_traffic_reference")
    predictions_by_baseline: dict[str, list[float]] = {}
    for baseline in all_baselines:
        predictions = grouped_loso_predictions(variants, baseline)
        predictions_by_baseline[baseline] = predictions
        metrics = prediction_metrics(actual, predictions)
        summaries[baseline] = metrics
        output.append({
            "row_type": "baseline_summary",
            "baseline": baseline,
            "metric": "grouped_loso_prediction",
            **metrics,
            "variant_count": len(variants),
            "independent_source_groups": len({str(row["public_source_id"]) for row in variants}),
        })

    strongest = min(context_baselines, key=lambda name: (summaries[name]["mae"], summaries[name]["rmse"], name))
    for baseline in context_baselines:
        residual_rows: list[dict[str, Any]] = []
        for row, predicted in zip(variants, predictions_by_baseline[baseline]):
            residual = float(row["belady_headroom"]) - predicted
            enriched = dict(row)
            enriched["residual_headroom"] = residual
            residual_rows.append(enriched)
            output.append({
                "row_type": "per_variant_residual",
                "baseline": baseline,
                "variant_id": row["variant_id"],
                "public_source_id": row["public_source_id"],
                "suite_id": row["suite_id"],
                "workload": row["workload_display"],
                "observed_belady_headroom": row["belady_headroom"],
                "cross_fitted_prediction": predicted,
                "residual_headroom": residual,
                "h2d_bytes_per_generated_token": row[PRIMARY_TRAFFIC],
            })
        for method in ("spearman", "pearson"):
            estimate = correlation_value(
                [float(row[PRIMARY_TRAFFIC]) for row in residual_rows],
                [float(row["residual_headroom"]) for row in residual_rows],
                method,
            )
            lower, upper, valid = grouped_bootstrap_ci(
                residual_rows,
                PRIMARY_TRAFFIC,
                "residual_headroom",
                method,
                resamples=resamples,
                base_seed=base_seed,
                analysis_key=f"residual|{baseline}|{method}",
            )
            output.append({
                "row_type": "residual_correlation",
                "baseline": baseline,
                "metric": method,
                "estimate": estimate,
                "ci95_lower": lower,
                "ci95_upper": upper,
                "bootstrap_valid_resamples": valid,
                "variant_count": len(residual_rows),
                "independent_source_groups": len({str(row["public_source_id"]) for row in residual_rows}),
            })
        residual_predictions = grouped_loso_predictions(residual_rows, "raw_traffic_reference", y_key="residual_headroom")
        residual_metrics = prediction_metrics([float(row["residual_headroom"]) for row in residual_rows], residual_predictions)
        output.append({
            "row_type": "residual_traffic_ols",
            "baseline": baseline,
            "metric": "grouped_loso_residual_on_raw_traffic",
            **residual_metrics,
            "variant_count": len(residual_rows),
            "independent_source_groups": len({str(row["public_source_id"]) for row in residual_rows}),
        })
    return output, strongest


def fixed_context_analysis(
    variants: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    *,
    resamples: int = 10_000,
    base_seed: int = 66_006,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for suite_id in ("A1", "A2", "A3", "B1", "B2"):
        subset = [row for row in variants if row["suite_id"] == suite_id]
        for row in _correlation_rows(
            subset,
            scope="fixed_context",
            group_type="suite_id",
            group_value=suite_id,
            x_key=PRIMARY_TRAFFIC,
            y_key="belady_headroom",
            test_name="bytes_per_token_vs_belady_headroom",
            resamples=resamples,
            base_seed=base_seed,
        ):
            output.append(row)
        control_pairs = fixed_context_pairs(pairs, suite_id)
        for tolerance in (0.05, 0.10):
            eligible = [row for row in control_pairs if float(row["tolerance"]) == tolerance]
            gaps = [float(row["absolute_belady_headroom_gap"]) for row in eligible]
            output.append({
                "scope": "fixed_context_pair",
                "group_type": "suite_id",
                "group_value": suite_id,
                "tolerance": tolerance,
                "pair_count": len(eligible),
                "unique_source_groups": len({str(row["source_id_a"]) for row in eligible} | {str(row["source_id_b"]) for row in eligible}),
                "median_belady_headroom_gap": float(np.median(gaps)) if gaps else "",
                "maximum_belady_headroom_gap": max(gaps) if gaps else "",
                "fraction_gap_ge_8pp": sum(gap >= 0.08 for gap in gaps) / len(gaps) if gaps else "",
            })
    return output


def _subset_bin_has_range(variants: Sequence[Mapping[str, Any]], boundaries: Sequence[float], minimum_range: float) -> bool:
    for bin_id in range(1, 6):
        values = [float(row["belady_headroom"]) for row in variants if assign_quintile(float(row[PRIMARY_TRAFFIC]), boundaries) == bin_id]
        if values and max(values) - min(values) >= minimum_range:
            return True
    return False


def evaluate_verdict(
    variants: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    quintile_rows: Sequence[Mapping[str, Any]],
    quintile_edges: Sequence[float],
    correlation_rows: Sequence[Mapping[str, Any]],
) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    relaxed = relaxed_unique_pairs(pairs)
    qualifying8 = [row for row in relaxed if float(row["absolute_belady_headroom_gap"]) >= 0.08]
    witness8 = source_disjoint_witness(pairs, 0.08)
    tier12 = any(int(row["tier"]) in (1, 2) for row in qualifying8)
    quintile10 = any(row["belady_headroom_range"] != "" and float(row["belady_headroom_range"]) >= 0.10 for row in quintile_rows)
    control8 = any(
        float(row["absolute_belady_headroom_gap"]) >= 0.08
        for row in relaxed
        if row["workload_a"] == row["workload_b"] or row["suite_a"] == row["suite_b"]
    )
    source_safe8 = no_single_source_drives(pairs, 0.08)
    criteria: list[dict[str, Any]] = [
        {"verdict": "strong", "criterion": "two_source_disjoint_pairs_gap_ge_8pp", "passed": bool(witness8), "observed": len(witness8)},
        {"verdict": "strong", "criterion": "tier1_or_tier2_qualifying_pair", "passed": tier12, "observed": sum(int(row["tier"]) in (1, 2) for row in qualifying8)},
        {"verdict": "strong", "criterion": "quintile_range_ge_10pp", "passed": quintile10, "observed": max((float(row["belady_headroom_range"]) for row in quintile_rows if row["belady_headroom_range"] != ""), default=0.0)},
        {"verdict": "strong", "criterion": "same_workload_or_fixed_context_control", "passed": control8, "observed": sum(float(row["absolute_belady_headroom_gap"]) >= 0.08 and (row["workload_a"] == row["workload_b"] or row["suite_a"] == row["suite_b"]) for row in relaxed)},
        {"verdict": "strong", "criterion": "no_single_public_source_drives", "passed": source_safe8, "observed": len({str(row["source_id_a"]) for row in qualifying8} | {str(row["source_id_b"]) for row in qualifying8})},
    ]
    if all(bool(row["passed"]) for row in criteria if row["verdict"] == "strong"):
        return "RAW_TRAFFIC_NOT_HEADROOM_CONFIRMED", "REVISE_CAL_AROUND_RAW_TRAFFIC_NOT_HEADROOM", criteria

    witness5 = source_disjoint_witness(pairs, 0.05)
    quintile8 = any(row["belady_headroom_range"] != "" and float(row["belady_headroom_range"]) >= 0.08 for row in quintile_rows)
    workload_exclusions: list[bool] = []
    for workload in ("qasper", "hotpotqa", "govreport"):
        retained_variants = [row for row in variants if row["workload"] != workload]
        retained_ids = {str(row["variant_id"]) for row in retained_variants}
        retained_pairs = [
            row for row in relaxed
            if str(row["variant_id_a"]) in retained_ids and str(row["variant_id_b"]) in retained_ids
        ]
        pair_support = any(float(row["absolute_belady_headroom_gap"]) >= 0.05 for row in retained_pairs)
        bin_support = _subset_bin_has_range(retained_variants, quintile_edges, 0.08)
        workload_exclusions.append(pair_support or bin_support)
    workload_safe = all(workload_exclusions)
    criteria.extend([
        {"verdict": "imprecise", "criterion": "two_source_disjoint_pairs_gap_ge_5pp", "passed": bool(witness5), "observed": len(witness5)},
        {"verdict": "imprecise", "criterion": "quintile_range_ge_8pp", "passed": quintile8, "observed": max((float(row["belady_headroom_range"]) for row in quintile_rows if row["belady_headroom_range"] != ""), default=0.0)},
        {"verdict": "imprecise", "criterion": "not_explained_by_one_workload", "passed": workload_safe, "observed": sum(workload_exclusions)},
    ])
    if (bool(witness5) or quintile8) and workload_safe:
        return "RAW_TRAFFIC_PROXY_IS_IMPRECISE", "KEEP_PRESSURE_REGIME_AND_ADD_TRAFFIC_CAVEAT", criteria

    def global_estimate(method: str) -> float:
        row = next(
            item for item in correlation_rows
            if item["scope"] == "population"
            and item["group_type"] == "global"
            and item["test"] == "bytes_per_token_vs_belady_headroom"
            and item["method"] == method
        )
        return float(row["estimate"])

    spearman = global_estimate("spearman")
    pearson = global_estimate("pearson")
    gaps = [float(row["absolute_belady_headroom_gap"]) for row in relaxed]
    median_gap = float(np.quantile(gaps, 0.5, method="linear")) if gaps else 0.0
    p90_gap = float(np.quantile(gaps, 0.9, method="linear")) if gaps else 0.0
    bins_small = all(row["belady_headroom_range"] == "" or float(row["belady_headroom_range"]) < 0.08 for row in quintile_rows)
    track_conditions = [spearman >= 0.70, pearson >= 0.70, median_gap < 0.03, p90_gap < 0.05, bins_small]
    criteria.extend([
        {"verdict": "tracks", "criterion": "spearman_ge_0_70", "passed": track_conditions[0], "observed": spearman},
        {"verdict": "tracks", "criterion": "pearson_ge_0_70", "passed": track_conditions[1], "observed": pearson},
        {"verdict": "tracks", "criterion": "relaxed_pair_median_lt_3pp", "passed": track_conditions[2], "observed": median_gap},
        {"verdict": "tracks", "criterion": "relaxed_pair_p90_lt_5pp", "passed": track_conditions[3], "observed": p90_gap},
        {"verdict": "tracks", "criterion": "all_quintile_ranges_lt_8pp", "passed": track_conditions[4], "observed": bins_small},
    ])
    if all(track_conditions):
        return "RAW_TRAFFIC_TRACKS_HEADROOM", "KEEP_CURRENT_CAL_STORY_UNCHANGED", criteria
    return None, None, criteria

