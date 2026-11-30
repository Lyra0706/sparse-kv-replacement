"""Exact training-only optimizers and validation-only regularization for 4B."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRIOR = REPO / "analysis" / "hbm_capacity_allocation_characterization"
sys.path.insert(0, str(PRIOR))
from allocation_oracle import Choice, Entity, ExactMultipleChoiceDP  # noqa: E402

from profile_families import (  # noqa: E402
    REGULARIZATION_TRANSFORMS,
    Profile,
    SuiteSpec,
    family_groups,
    regularize_allocation,
)
from uniform_baselines import evaluate_profile, uniform_metrics  # noqa: E402


TrafficLookup = Mapping[tuple[str, int, int, int], int]


@dataclass(frozen=True)
class Objective:
    mode: str
    reference: str
    reference_capacity: int
    allowance: float | None = None

    @property
    def key(self) -> str:
        if self.mode == "matched_traffic":
            return f"matched_traffic@{self.reference}@{int(float(self.allowance) * 100)}pct"
        return f"matched_hbm@{self.reference}"


def _entities(
    spec: SuiteSpec,
    traffic_lookup: TrafficLookup,
    request_ids: Sequence[str],
    groups: Sequence[Sequence[int]],
    end_step: int,
) -> list[Entity]:
    entities: list[Entity] = []
    for group_index, group in enumerate(groups):
        choices: list[Choice] = []
        for capacity in spec.capacity_choices:
            traffic = sum(
                int(traffic_lookup[(request_id, int(layer), capacity, end_step)])
                for request_id in request_ids
                for layer in group
            )
            slots = capacity * len(group) * len(request_ids)
            choices.append(Choice(slots, traffic, f"c{capacity:04d}", {"profile_capacity": capacity}))
        entities.append(Entity(f"group_{group_index:02d}", "training", tuple(choices)))
    return entities


def _profile_from_selection(
    spec: SuiteSpec,
    family: str,
    groups: Sequence[Sequence[int]],
    selected: Mapping[str, Choice],
) -> Profile:
    values = [int(selected[f"group_{index:02d}"].payload["profile_capacity"]) for index in range(len(groups))]
    allocation = {int(layer): int(value) for group, value in zip(groups, values) for layer in group}
    return Profile(spec.suite_id, family, allocation)


def objective_limits(
    spec: SuiteSpec,
    traffic_lookup: TrafficLookup,
    request_ids: Sequence[str],
    objective: Objective,
    *,
    end_step: int,
) -> tuple[int | None, int | None, dict[str, Any]]:
    reference = uniform_metrics(
        spec,
        traffic_lookup,
        request_ids,
        objective.reference,
        capacity=objective.reference_capacity,
        end_step=end_step,
    )
    if objective.mode == "matched_traffic":
        limit = math.floor(int(reference["h2d_blocks"]) * (1.0 + float(objective.allowance)))
        return limit, None, reference
    if objective.mode == "matched_hbm":
        return None, int(reference["slots"]), reference
    raise ValueError(objective.mode)


def optimize_training_profile(
    spec: SuiteSpec,
    traffic_lookup: TrafficLookup,
    training_requests: Sequence[str],
    family: str,
    objective: Objective,
    *,
    end_step: int = 127,
) -> tuple[Profile, dict[str, Any]]:
    """Inspect only the explicitly supplied training request curves."""
    groups = family_groups(spec, family)
    entities = _entities(spec, traffic_lookup, training_requests, groups, end_step)
    max_budget = sum(max(choice.capacity for choice in entity.choices) for entity in entities)
    solver = ExactMultipleChoiceDP(entities, max_budget)
    traffic_limit, hbm_budget, reference = objective_limits(
        spec, traffic_lookup, training_requests, objective, end_step=end_step
    )
    if traffic_limit is not None:
        slots, traffic, selected = solver.solve_traffic_limit(traffic_limit)
    else:
        slots, traffic, selected = solver.solve_budget(int(hbm_budget))
    profile = _profile_from_selection(spec, family, groups, selected)
    details = {
        "suite_id": spec.suite_id,
        "family": family,
        "objective": objective.key,
        "training_requests": tuple(training_requests),
        "training_request_count": len(training_requests),
        "end_step": end_step,
        "training_slots": int(slots),
        "training_h2d_blocks": int(traffic),
        "reference_h2d_blocks": int(reference["h2d_blocks"]),
        "reference_slots": int(reference["slots"]),
        "traffic_limit_blocks": traffic_limit,
        "hbm_budget_slots": hbm_budget,
        "unused_hbm_slack_slots": None if hbm_budget is None else int(hbm_budget) - int(slots),
        "solver": "exact_multiple_choice_dp",
        "test_curves_read": 0,
        "profile_checksum": profile.profile_checksum,
    }
    return profile, details


def select_regularization_on_validation(
    spec: SuiteSpec,
    traffic_lookup: TrafficLookup,
    raw_profile: Profile,
    validation_requests: Sequence[str],
    objective: Objective,
    *,
    end_step: int = 127,
) -> tuple[Profile, list[dict[str, Any]]]:
    """Select a frozen transform with validation requests; test IDs are not accepted."""
    traffic_limit, hbm_budget, _ = objective_limits(
        spec, traffic_lookup, validation_requests, objective, end_step=end_step
    )
    transforms = (
        REGULARIZATION_TRANSFORMS
        if raw_profile.family == "FullLayerProfile"
        else tuple(value for value in REGULARIZATION_TRANSFORMS if not value.startswith("adjacent_smooth"))
    )
    candidates: list[tuple[tuple[Any, ...], Profile]] = []
    rows: list[dict[str, Any]] = []
    for transform in transforms:
        allocation = regularize_allocation(
            spec,
            raw_profile.capacities,
            transform,
            objective.reference_capacity,
        )
        profile = Profile(
            spec.suite_id,
            raw_profile.family,
            allocation,
            regularization=transform,
        )
        metrics = evaluate_profile(spec, traffic_lookup, validation_requests, profile, end_step=end_step)
        feasible = (
            (traffic_limit is None or int(metrics["h2d_blocks"]) <= traffic_limit)
            and (hbm_budget is None or int(metrics["slots"]) <= hbm_budget)
        )
        distinct = len(set(allocation.values()))
        if objective.mode == "matched_traffic":
            rank = (int(metrics["slots"]), int(metrics["h2d_blocks"]), distinct, profile.profile_checksum)
        else:
            rank = (int(metrics["h2d_blocks"]), int(metrics["slots"]), distinct, profile.profile_checksum)
        rows.append({
            "suite_id": spec.suite_id,
            "family": raw_profile.family,
            "objective": objective.key,
            "transform": transform,
            "validation_requests": ";".join(str(value) for value in validation_requests),
            "validation_slots": int(metrics["slots"]),
            "validation_h2d_blocks": int(metrics["h2d_blocks"]),
            "feasible": int(feasible),
            "distinct_capacity_levels": distinct,
            "profile_checksum": profile.profile_checksum,
            "test_curves_read": 0,
        })
        if feasible:
            candidates.append((rank, profile))
    if candidates:
        selected = min(candidates, key=lambda item: item[0])[1]
        selection_status = "FEASIBLE_VALIDATION_CANDIDATE"
    else:
        # Preserve the training-only result and expose infeasibility.  Test curves
        # are deliberately unavailable here, so they cannot trigger a fallback.
        selected = raw_profile
        selection_status = "NO_FEASIBLE_VALIDATION_CANDIDATE_RAW_PROFILE_RETAINED"
    for row in rows:
        row["selected"] = int(row["profile_checksum"] == selected.profile_checksum)
        row["selection_status"] = selection_status
    return selected, rows


def optimize_and_validate_profile(
    spec: SuiteSpec,
    traffic_lookup: TrafficLookup,
    training_requests: Sequence[str],
    validation_requests: Sequence[str],
    family: str,
    objective: Objective,
    *,
    end_step: int = 127,
) -> tuple[Profile, dict[str, Any], list[dict[str, Any]]]:
    if set(training_requests) & set(validation_requests):
        raise ValueError("training and validation overlap")
    raw, details = optimize_training_profile(
        spec,
        traffic_lookup,
        training_requests,
        family,
        objective,
        end_step=end_step,
    )
    selected, regularization_rows = select_regularization_on_validation(
        spec,
        traffic_lookup,
        raw,
        validation_requests,
        objective,
        end_step=end_step,
    )
    return selected, {**details, "raw_profile_checksum": raw.profile_checksum, "profile_checksum": selected.profile_checksum}, regularization_rows


def optimize_per_request_oracle(
    spec: SuiteSpec,
    traffic_lookup: TrafficLookup,
    request_id: str,
    objective: Objective,
    *,
    end_step: int = 127,
) -> Profile:
    profile, _ = optimize_training_profile(
        spec,
        traffic_lookup,
        (request_id,),
        "PerRequestLayerOracle",
        objective,
        end_step=end_step,
    )
    return Profile(
        spec.suite_id,
        "PerRequestLayerOracle",
        profile.capacities,
        uses_future_information=True,
        offline_only=True,
    )
