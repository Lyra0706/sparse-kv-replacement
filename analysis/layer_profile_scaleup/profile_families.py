"""Generic causal static-profile contracts for Experiment 4B."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CHECKPOINTS = HERE / "checkpoints"
PLAN_PATH = HERE / "experiment_plan.json"
PLAN_HASH = "d31858b7b5e87f0bb60a600877498d5e2bbb395614d878a90542f9a380203875"
BLOCK_BYTES = 4096


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_plan() -> dict[str, Any]:
    if sha256_file(PLAN_PATH) != PLAN_HASH:
        raise ValueError("Experiment 4B frozen plan changed")
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def checksum(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = [dict(row) for row in rows]
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@dataclass(frozen=True)
class SuiteSpec:
    suite_id: str
    model_key: str
    sparse_layers: tuple[int, ...]
    k_bound: int
    capacity_choices: tuple[int, ...]
    block_bytes: int = BLOCK_BYTES

    @property
    def uniform_capacities(self) -> dict[str, int]:
        return {
            "Uniform1K": self.k_bound,
            "Uniform1.5K": math.ceil(1.5 * self.k_bound),
            "Uniform2K": 2 * self.k_bound,
            "Uniform3K": 3 * self.k_bound,
            "Uniform4K": 4 * self.k_bound,
        }


def suite_spec(suite_id: str) -> SuiteSpec:
    plan = verify_plan()
    if suite_id not in plan["scale_matrix"]:
        raise KeyError(suite_id)
    row = plan["scale_matrix"][suite_id]
    model = plan["models"][row["model"]]
    k_bound = int(model["k_bound"])
    multipliers = tuple(float(value) for value in plan["capacity_multipliers"])
    choices = tuple(sorted({math.ceil(value * k_bound) for value in multipliers}))
    return SuiteSpec(
        suite_id=suite_id,
        model_key=str(row["model"]),
        sparse_layers=tuple(range(2, int(model["hidden_layers"]))),
        k_bound=k_bound,
        capacity_choices=choices,
    )


def equal_depth_bands(layers: Sequence[int], count: int) -> tuple[tuple[int, ...], ...]:
    """Frozen normalized rule: boundaries are floor(i*n/count)."""
    ordered = tuple(int(layer) for layer in layers)
    n = len(ordered)
    boundaries = tuple(math.floor(index * n / count) for index in range(count + 1))
    groups = tuple(ordered[boundaries[index]:boundaries[index + 1]] for index in range(count))
    if any(not group for group in groups) or tuple(layer for group in groups for layer in group) != ordered:
        raise ValueError("invalid equal-depth partition")
    return groups


def family_groups(spec: SuiteSpec, family: str) -> tuple[tuple[int, ...], ...]:
    if family in {"FullLayerProfile", "PerRequestLayerOracle"}:
        return tuple((layer,) for layer in spec.sparse_layers)
    counts = {
        "TwoBandProfile": 2,
        "FourBandEqualDepthProfile": 4,
        "SevenBandEqualDepthProfile": 7,
        "Experiment4AProfileTransferred": 4,
    }
    if family not in counts:
        raise ValueError(f"unknown family: {family}")
    return equal_depth_bands(spec.sparse_layers, counts[family])


@dataclass(frozen=True)
class Profile:
    suite_id: str
    family: str
    capacities: Mapping[int, int]
    regularization: str = "none"
    uses_future_information: bool = False
    offline_only: bool = False

    def __post_init__(self) -> None:
        spec = suite_spec(self.suite_id)
        if set(self.capacities) != set(spec.sparse_layers):
            raise ValueError("profile must assign every sparse layer")
        if any(int(value) < spec.k_bound for value in self.capacities.values()):
            raise ValueError("profile violates selector-derived legal capacity")
        if self.family != "Experiment4AProfileTransferred" and any(
            int(value) not in spec.capacity_choices for value in self.capacities.values()
        ):
            raise ValueError("profile capacity is outside the frozen grid")

    def capacities_for_request(self) -> dict[int, int]:
        """Static admission assignment; request IDs and demand features are not accepted."""
        return {int(layer): int(value) for layer, value in sorted(self.capacities.items())}

    @property
    def profile_checksum(self) -> str:
        return checksum({
            "suite_id": self.suite_id,
            "family": self.family,
            "capacities": dict(sorted((int(key), int(value)) for key, value in self.capacities.items())),
            "regularization": self.regularization,
            "uses_future_information": self.uses_future_information,
            "offline_only": self.offline_only,
        })

    @property
    def entries(self) -> int:
        if self.family == "TwoBandProfile":
            return 2
        if self.family in {"FourBandEqualDepthProfile", "Experiment4AProfileTransferred"}:
            return 4
        if self.family == "SevenBandEqualDepthProfile":
            return 7
        return len(self.capacities)


def expand_group_profile(spec: SuiteSpec, family: str, values: Sequence[int], **kwargs: Any) -> Profile:
    groups = family_groups(spec, family)
    if len(values) != len(groups):
        raise ValueError("capacity count does not match profile groups")
    allocation = {layer: int(value) for group, value in zip(groups, values) for layer in group}
    return Profile(spec.suite_id, family, allocation, **kwargs)


def uniform_profile(spec: SuiteSpec, name: str, capacity: int | None = None) -> Profile:
    selected = spec.uniform_capacities[name] if capacity is None else int(capacity)
    return Profile(spec.suite_id, name, {layer: selected for layer in spec.sparse_layers})


def experiment4a_transferred_profile(spec: SuiteSpec) -> Profile:
    """Map the frozen 4A relative shape (96/72, 120/72) to normalized bands."""
    early = math.ceil(spec.k_bound * (96 / 72))
    late = math.ceil(spec.k_bound * (120 / 72))
    return expand_group_profile(
        spec,
        "Experiment4AProfileTransferred",
        (early, early, late, late),
    )


def nearest_choice(spec: SuiteSpec, value: float) -> int:
    return min(spec.capacity_choices, key=lambda choice: (abs(choice - value), choice))


REGULARIZATION_TRANSFORMS = (
    "none",
    "shrink_25pct_to_uniform",
    "shrink_50pct_to_uniform",
    "adjacent_smooth_0.25_0.5_0.25",
    "limit_7_levels",
    "limit_4_levels",
)


def regularize_allocation(
    spec: SuiteSpec,
    allocation: Mapping[int, int],
    transform: str,
    uniform_target: int,
) -> dict[int, int]:
    source = {int(key): int(value) for key, value in allocation.items()}
    if transform == "none":
        return source
    if transform.startswith("shrink_"):
        weight = 0.25 if "25" in transform else 0.50
        return {
            layer: nearest_choice(spec, (1 - weight) * value + weight * uniform_target)
            for layer, value in source.items()
        }
    if transform == "adjacent_smooth_0.25_0.5_0.25":
        layers = list(spec.sparse_layers)
        return {
            layer: nearest_choice(
                spec,
                0.25 * source[layers[max(0, index - 1)]]
                + 0.5 * source[layer]
                + 0.25 * source[layers[min(len(layers) - 1, index + 1)]],
            )
            for index, layer in enumerate(layers)
        }
    if transform.startswith("limit_"):
        limit = 7 if "7" in transform else 4
        unique = sorted(set(source.values()))
        if len(unique) <= limit:
            return source
        anchors = [unique[round(index * (len(unique) - 1) / (limit - 1))] for index in range(limit)]
        return {layer: min(anchors, key=lambda value: (abs(value - capacity), value)) for layer, capacity in source.items()}
    raise ValueError(transform)


def profile_complexity(profile: Profile) -> dict[str, Any]:
    spec = suite_spec(profile.suite_id)
    return {
        "suite_id": profile.suite_id,
        "family": profile.family,
        "entries_per_model": profile.entries,
        "metadata_bytes": profile.entries * 4,
        "distinct_capacity_levels": len(set(profile.capacities.values())),
        "admission_capacity_assignments_per_request": len(spec.sparse_layers),
        "runtime_resize_count": 0,
        "resize_induced_eviction_count": 0,
        "slots_per_request": sum(profile.capacities.values()),
        "hbm_bytes_per_request": sum(profile.capacities.values()) * spec.block_bytes,
        "uses_future_information": int(profile.uses_future_information),
        "offline_only": int(profile.offline_only),
        "profile_checksum": profile.profile_checksum,
    }
