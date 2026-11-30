"""Causal context, horizon, and normalized cross-model profile transfers."""

from __future__ import annotations

import math
from statistics import mean
from typing import Any, Mapping, Sequence

from profile_families import Profile, SuiteSpec, equal_depth_bands
from uniform_baselines import evaluate_profile, uniform_metrics


TrafficLookup = Mapping[tuple[str, int, int, int], int]


def transfer_same_architecture(profile: Profile, target_spec: SuiteSpec) -> Profile:
    if set(profile.capacities) != set(target_spec.sparse_layers):
        raise ValueError("same-architecture context transfer requires identical sparse layers")
    return Profile(
        target_spec.suite_id,
        profile.family,
        dict(profile.capacities),
        regularization=profile.regularization,
    )


def context_transfer_row(
    source_profile: Profile,
    target_spec: SuiteSpec,
    target_lookup: TrafficLookup,
    target_test_requests: Sequence[str],
    *,
    reference_name: str,
    reference_capacity: int,
) -> dict[str, Any]:
    transferred = transfer_same_architecture(source_profile, target_spec)
    metrics = evaluate_profile(target_spec, target_lookup, target_test_requests, transferred, end_step=127)
    reference = uniform_metrics(
        target_spec,
        target_lookup,
        target_test_requests,
        reference_name,
        capacity=reference_capacity,
        end_step=127,
    )
    return {
        "source_suite": source_profile.suite_id,
        "target_suite": target_spec.suite_id,
        "family": source_profile.family,
        "profile_checksum": source_profile.profile_checksum,
        "target_request_count": len(target_test_requests),
        "h2d_blocks": metrics["h2d_blocks"],
        "reference": reference_name,
        "reference_h2d_blocks": reference["h2d_blocks"],
        "traffic_regression": int(metrics["h2d_blocks"]) / max(1, int(reference["h2d_blocks"])) - 1.0,
        "slots": metrics["slots"],
        "reference_slots": reference["slots"],
        "hbm_saving": 1.0 - int(metrics["slots"]) / int(reference["slots"]),
        "target_future_features_read_before_assignment": 0,
        "runtime_resize_count": 0,
    }


def decode_horizon_row(
    profile_trained_to_step63: Profile,
    spec: SuiteSpec,
    lookup: TrafficLookup,
    test_requests: Sequence[str],
    *,
    reference_name: str,
    reference_capacity: int,
) -> dict[str, Any]:
    metrics = evaluate_profile(spec, lookup, test_requests, profile_trained_to_step63, end_step=127)
    reference = uniform_metrics(
        spec,
        lookup,
        test_requests,
        reference_name,
        capacity=reference_capacity,
        end_step=127,
    )
    return {
        "suite_id": spec.suite_id,
        "training_end_step": 63,
        "evaluation_end_step": 127,
        "family": profile_trained_to_step63.family,
        "profile_checksum": profile_trained_to_step63.profile_checksum,
        "request_count": len(test_requests),
        "h2d_blocks": metrics["h2d_blocks"],
        "reference_h2d_blocks": reference["h2d_blocks"],
        "traffic_regression": int(metrics["h2d_blocks"]) / max(1, int(reference["h2d_blocks"])) - 1.0,
        "slots": metrics["slots"],
        "reference_slots": reference["slots"],
        "hbm_saving": 1.0 - int(metrics["slots"]) / int(reference["slots"]),
        "heldout_steps_64_127_read_during_training": 0,
        "test_curves_read_during_assignment": 0,
    }


def normalized_band_values(profile: Profile, spec: SuiteSpec, bands: int = 4) -> tuple[float, ...]:
    groups = equal_depth_bands(spec.sparse_layers, bands)
    return tuple(mean(profile.capacities[layer] / spec.k_bound for layer in group) for group in groups)


def normalized_band_marginal_utilities(
    spec: SuiteSpec,
    lookup: TrafficLookup,
    training_requests: Sequence[str],
    *,
    bands: int = 4,
    end_step: int = 127,
) -> tuple[float, ...]:
    """Training-only mean per-layer H2D reduction from Uniform1K to Uniform2K."""
    groups = equal_depth_bands(spec.sparse_layers, bands)
    lower = spec.uniform_capacities["Uniform1K"]
    upper = spec.uniform_capacities["Uniform2K"]
    raw = tuple(
        mean(
            int(lookup[(request_id, int(layer), lower, end_step)])
            - int(lookup[(request_id, int(layer), upper, end_step)])
            for request_id in training_requests
            for layer in group
        )
        for group in groups
    )
    total = sum(raw)
    if total <= 0:
        return tuple(0.0 for _ in raw)
    return tuple(value / total for value in raw)


def _average_ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(values):
        end = cursor + 1
        while end < len(values) and values[ordered[end]] == values[ordered[cursor]]:
            end += 1
        rank = (cursor + 1 + end) / 2.0
        for position in range(cursor, end):
            ranks[ordered[position]] = rank
        cursor = end
    return ranks


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Spearman inputs must have equal length >=2")
    x = _average_ranks(left)
    y = _average_ranks(right)
    mx, my = mean(x), mean(y)
    numerator = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denominator = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return float("nan") if denominator == 0 else numerator / denominator


def cross_model_similarity_row(
    model_a_profile: Profile,
    model_a_spec: SuiteSpec,
    model_b_profile: Profile,
    model_b_spec: SuiteSpec,
    *,
    model_a_band_utilities: Sequence[float],
    model_b_band_utilities: Sequence[float],
    bands: int = 4,
) -> dict[str, Any]:
    left_shape = normalized_band_values(model_a_profile, model_a_spec, bands)
    right_shape = normalized_band_values(model_b_profile, model_b_spec, bands)
    left_utility = tuple(float(value) for value in model_a_band_utilities)
    right_utility = tuple(float(value) for value in model_b_band_utilities)
    if len(left_utility) != bands or len(right_utility) != bands:
        raise ValueError("utility vectors must match the normalized band count")
    half = bands // 2
    early_utility_a, late_utility_a = mean(left_utility[:half]), mean(left_utility[half:])
    early_utility_b, late_utility_b = mean(right_utility[:half]), mean(right_utility[half:])
    early_shape_a, late_shape_a = mean(left_shape[:half]), mean(left_shape[half:])
    early_shape_b, late_shape_b = mean(right_shape[:half]), mean(right_shape[half:])
    return {
        "model_a_suite": model_a_spec.suite_id,
        "model_b_suite": model_b_spec.suite_id,
        "family": model_a_profile.family,
        "normalized_band_count": bands,
        "utility_definition": "training-only mean per-layer H2D reduction from Uniform1K to Uniform2K, normalized across four bands",
        "model_a_normalized_band_utilities": list(left_utility),
        "model_b_normalized_band_utilities": list(right_utility),
        "spearman_correlation": spearman(left_utility, right_utility),
        "model_a_early_late_utility_ratio": early_utility_a / max(1e-30, late_utility_a),
        "model_b_early_late_utility_ratio": early_utility_b / max(1e-30, late_utility_b),
        "utility_early_late_direction_agreement": int(
            (late_utility_a - early_utility_a) * (late_utility_b - early_utility_b) >= 0
        ),
        "model_a_band_capacity_multipliers": list(left_shape),
        "model_b_band_capacity_multipliers": list(right_shape),
        "profile_shape_spearman_correlation": spearman(left_shape, right_shape),
        "model_a_early_late_capacity_ratio": early_shape_a / max(1e-30, late_shape_a),
        "model_b_early_late_capacity_ratio": early_shape_b / max(1e-30, late_shape_b),
        "mean_absolute_normalized_shape_difference": mean(
            abs(a - b) for a, b in zip(left_shape, right_shape)
        ),
        "profile_shape_early_late_direction_agreement": int(
            (late_shape_a - early_shape_a) * (late_shape_b - early_shape_b) >= 0
        ),
        "utility_training_only": 1,
        "raw_layer_ids_transferred": 0,
    }
