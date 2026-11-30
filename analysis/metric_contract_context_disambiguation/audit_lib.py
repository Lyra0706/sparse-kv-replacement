"""Shared, read-only artifact loaders for Experiment 5A."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENT4B = ROOT / "analysis" / "layer_profile_scaleup"
EXPERIMENT5 = ROOT / "analysis" / "placement_headroom_consolidation"
RESULTS = HERE / "results"
CHECKPOINTS = HERE / "checkpoints"
BLOCK_BYTES = 4096
SUITES = ("A1", "A2", "A3", "B1", "B2")
NEW_REPLAY_SUITES = ("A1", "A2", "B2")
ALLOWANCES = (0.0, 0.01, 0.02, 0.05)

if str(EXPERIMENT5) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT5))

from allocation_oracle import Choice, Entity, ExactMultipleChoiceDP  # noqa: E402
from compulsory_floor import demand_only_infinite_retention  # noqa: E402
from load_scaled_artifacts import CompactEvent  # noqa: E402
from replacement_replay import replay_belady, replay_lru  # noqa: E402


FAMILY_LABELS = {
    "FullLayerProfile": "FullLayerProfile",
    "FourBandEqualDepthProfile": "FourBand",
    "SevenBandEqualDepthProfile": "SevenBand",
    "TwoBandProfile": "TwoBand",
}


@dataclass(frozen=True)
class SuiteSpec:
    suite_id: str
    model: str
    context_tokens: int
    decode_steps: int
    test_requests: int
    k_bound: int
    layers: tuple[int, ...]
    capacities: tuple[int, ...]

    @property
    def uniform2_capacity(self) -> int:
        return 2 * self.k_bound


@dataclass(frozen=True)
class RequestEvents:
    suite_id: str
    request_id: str
    pool_id: str
    dataset: str
    workload_class: str
    events_by_layer: Mapping[int, tuple[CompactEvent, ...]]
    block_names: tuple[str, ...]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_audit_plan() -> dict[str, Any]:
    return json.loads((HERE / "audit_plan.json").read_text(encoding="utf-8"))


def audit_plan_hash() -> str:
    return sha256_file(HERE / "audit_plan.json")


def input_fingerprint() -> str:
    plan = load_audit_plan()
    payload = [(row["path"], row["bytes"], row["sha256"]) for row in plan["inputs"]]
    return sha256_text(json.dumps(payload, separators=(",", ":")))


def verify_frozen_inputs() -> list[dict[str, Any]]:
    expected_plan_hash = (HERE / "audit_plan.sha256").read_text(encoding="utf-8").split()[0]
    if audit_plan_hash() != expected_plan_hash:
        raise ValueError("Experiment 5A audit plan hash mismatch")
    checks: list[dict[str, Any]] = []
    for row in load_audit_plan()["inputs"]:
        path = ROOT / row["path"]
        exists = path.is_file()
        size = path.stat().st_size if exists else -1
        digest = sha256_file(path) if exists else "MISSING"
        passed = exists and size == int(row["bytes"]) and digest == row["sha256"]
        checks.append({
            "path": row["path"],
            "expected_bytes": int(row["bytes"]),
            "actual_bytes": size,
            "expected_sha256": row["sha256"],
            "actual_sha256": digest,
            "status": "PASS" if passed else "FAIL",
        })
    failures = [row for row in checks if row["status"] != "PASS"]
    if failures:
        raise ValueError("frozen input mismatch: " + ", ".join(row["path"] for row in failures))
    return checks


def test_pool_ids() -> set[str]:
    rows = read_csv(EXPERIMENT4B / "results" / "split_manifest.csv")
    return {row["pool_id"] for row in rows if row["partition"] == "test" and row["primary_frozen_test"] == "1"}


def selected_request_rows(suite_id: str) -> list[dict[str, str]]:
    accepted = test_pool_ids()
    rows = read_csv(EXPERIMENT4B / "event_caches" / suite_id / "event_cache_rollup.csv")
    selected = [row for row in rows if row["pool_id"] in accepted]
    expected = int(load_audit_plan()["suites"][suite_id]["test_requests"])
    if len(selected) != expected:
        raise ValueError(f"{suite_id} test request count {len(selected)} != {expected}")
    if len({row["request_id"] for row in selected}) != expected:
        raise ValueError(f"{suite_id} duplicate held-out request IDs")
    return sorted(selected, key=lambda row: int(row["request_id"]))


def suite_spec(suite_id: str) -> SuiteSpec:
    raw = load_audit_plan()["suites"][suite_id]
    request_ids = {row["request_id"] for row in selected_request_rows(suite_id)}
    layers: set[int] = set()
    capacities: set[int] = set()
    for row in read_csv(EXPERIMENT4B / "results" / f"domain_curves_{suite_id}.csv"):
        if row["request_id"] in request_ids and int(row["end_step"]) == 127:
            layers.add(int(row["layer_id"]))
            capacities.add(int(row["capacity_slots"]))
    if not layers or not capacities:
        raise ValueError(f"missing frozen domain curves for {suite_id}")
    return SuiteSpec(
        suite_id=suite_id,
        model=str(raw["model"]),
        context_tokens=int(raw["context_tokens"]),
        decode_steps=int(raw["decode_steps"]),
        test_requests=int(raw["test_requests"]),
        k_bound=int(raw["k_bound"]),
        layers=tuple(sorted(layers)),
        capacities=tuple(sorted(capacities)),
    )


def load_request_events(suite_id: str, request_id: str) -> RequestEvents:
    selected = {row["request_id"]: row for row in selected_request_rows(suite_id)}
    rollup = selected[str(request_id)]
    outer = EXPERIMENT4B / "event_caches" / suite_id / f"request_{int(request_id):03d}"
    inner = outer / f"request_{int(request_id):03d}"
    block_map = json.loads((inner / "block_id_map.json").read_text(encoding="utf-8"))
    block_names: list[str] = [""] * len(block_map)
    for name, identifier in block_map.items():
        block_names[int(identifier)] = str(name)
    grouped: dict[int, list[CompactEvent]] = defaultdict(list)
    with (inner / "events.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            layer = int(row["layer_id"])
            grouped[layer].append(CompactEvent(
                index=int(row["global_index"]),
                decode_step=int(row["decode_step"]),
                layer_id=layer,
                demand=frozenset(int(value) for value in row["demand_block_int_ids"]),
                writes=frozenset(int(value) for value in row["write_block_int_ids"]),
                births=frozenset(int(value) for value in row["new_page_birth_block_int_ids"]),
            ))
    dataset = rollup["pool_id"].rsplit("_", 1)[0]
    return RequestEvents(
        suite_id=suite_id,
        request_id=str(request_id),
        pool_id=rollup["pool_id"],
        dataset=dataset,
        workload_class=rollup["workload_class"],
        events_by_layer={key: tuple(value) for key, value in sorted(grouped.items())},
        block_names=tuple(block_names),
    )


def curve_table(suite_id: str) -> tuple[dict[tuple[str, int, int], int], dict[tuple[str, int], dict[str, str]], list[int]]:
    request_ids = {row["request_id"] for row in selected_request_rows(suite_id)}
    lookup: dict[tuple[str, int, int], int] = {}
    metadata: dict[tuple[str, int], dict[str, str]] = {}
    capacities: set[int] = set()
    for row in read_csv(EXPERIMENT4B / "results" / f"domain_curves_{suite_id}.csv"):
        if row["request_id"] not in request_ids or int(row["end_step"]) != 127:
            continue
        key = (row["request_id"], int(row["layer_id"]), int(row["capacity_slots"]))
        lookup[key] = int(row["h2d_blocks"])
        metadata[(row["request_id"], int(row["layer_id"]))] = row
        capacities.add(int(row["capacity_slots"]))
    return lookup, metadata, sorted(capacities)


def entities_for_suite(suite_id: str) -> list[Entity]:
    lookup, metadata, capacities = curve_table(suite_id)
    dataset_by_request = {row["request_id"]: row["pool_id"].rsplit("_", 1)[0] for row in selected_request_rows(suite_id)}
    entities: list[Entity] = []
    for request_id, layer in sorted(metadata, key=lambda item: (int(item[0]), item[1])):
        choices = tuple(Choice(capacity, lookup[(request_id, layer, capacity)], f"c{capacity}") for capacity in capacities)
        entities.append(Entity(f"r{request_id}:l{layer}", request_id, dataset_by_request[request_id], choices))
    expected = len(selected_request_rows(suite_id)) * len(suite_spec(suite_id).layers)
    if len(entities) != expected:
        raise ValueError(f"{suite_id} entity count {len(entities)} != {expected}")
    return entities


def uniform_traffic(entities: Sequence[Entity], capacity: int) -> int:
    return sum(next(choice.traffic for choice in entity.choices if choice.capacity == capacity) for entity in entities)


def frozen_profile_capacities(suite_id: str, family: str) -> dict[int, int]:
    selected = []
    for row in read_csv(EXPERIMENT4B / "results" / "profile_allocations.csv"):
        if row["suite_id"] != suite_id or row["fold_id"] != "primary" or row["reference"] != "TunedUniform@2pct":
            continue
        if row["family"] != family or row["objective"] != "matched_hbm" or row["request_id"]:
            continue
        selected.append(row)
    capacities = {int(row["layer_id"]): int(row["capacity_slots"]) for row in selected}
    if set(capacities) != set(suite_spec(suite_id).layers):
        raise ValueError(f"missing frozen matched-HBM {suite_id}/{family} assignment")
    if any(row["assignment_uses_future_curve"] != "0" or row["assignment_uses_future_k_peak"] != "0" or row["assignment_uses_request_id"] != "0" for row in selected):
        raise ValueError(f"future/request-dependent frozen assignment {suite_id}/{family}")
    return capacities


def evaluate_profile(suite_id: str, family: str) -> dict[str, Any]:
    spec = suite_spec(suite_id)
    lookup, _, _ = curve_table(suite_id)
    capacities = frozen_profile_capacities(suite_id, family)
    request_rows = selected_request_rows(suite_id)
    request_h2d = {
        row["request_id"]: sum(lookup[(row["request_id"], layer, capacities[layer])] for layer in spec.layers)
        for row in request_rows
    }
    matches = [row for row in read_csv(EXPERIMENT4B / "results" / "matched_hbm_results.csv") if row["suite_id"] == suite_id and row["fold_id"] == "primary" and row["reference"] == "TunedUniform@2pct" and row["family"] == family]
    if len(matches) != 1:
        raise ValueError(f"ambiguous frozen matched-HBM result {suite_id}/{family}")
    frozen = matches[0]
    if sum(request_h2d.values()) != int(frozen["h2d_blocks"]):
        raise ValueError(f"profile H2D reproduction mismatch {suite_id}/{family}")
    workload_h2d: dict[str, int] = defaultdict(int)
    dataset_by_request = {row["request_id"]: row["pool_id"].rsplit("_", 1)[0] for row in request_rows}
    for request_id, traffic in request_h2d.items():
        workload_h2d[dataset_by_request[request_id]] += traffic
    return {
        "suite_id": suite_id,
        "family": family,
        "label": FAMILY_LABELS[family],
        "hbm_slots": int(frozen["slots"]),
        "h2d_blocks": int(frozen["h2d_blocks"]),
        "profile_checksum": frozen["profile_checksum"],
        "request_h2d": request_h2d,
        "workload_h2d": dict(sorted(workload_h2d.items())),
        "source_row": frozen,
        "uses_future_information": False,
        "heldout_data_affected_assignment": False,
    }


def matched_traffic_profile_rows(suite_id: str) -> list[dict[str, str]]:
    output = []
    for row in read_csv(EXPERIMENT4B / "results" / "matched_traffic_results.csv"):
        if row["suite_id"] != suite_id or row["fold_id"] != "primary" or row["reference"] != "TunedUniform":
            continue
        if row["family"] not in ("FullLayerProfile", "FourBandEqualDepthProfile"):
            continue
        if float(row["allowance"]) not in ALLOWANCES:
            continue
        output.append(row)
    return sorted(output, key=lambda row: (float(row["allowance"]), row["family"]))


def uniform2_row(suite_id: str) -> dict[str, str]:
    matches = [row for row in read_csv(EXPERIMENT4B / "results" / "uniform_baselines.csv") if row["suite_id"] == suite_id and row["baseline"] == "Uniform2K" and row["scope"] == "primary_fixed_test" and int(row["end_step"]) == 127]
    if len(matches) != 1:
        raise ValueError(f"missing Uniform2K row for {suite_id}")
    return matches[0]


def stable_bootstrap(values: Sequence[float], group_key: str, *, resamples: int = 10_000, base_seed: int = 55_001) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        raise ValueError("bootstrap requires requests")
    offset = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng((base_seed + offset) % (2**32))
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    q1, median, q3 = np.quantile(array, [0.25, 0.5, 0.75])
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "bootstrap_ci_low": float(low),
        "bootstrap_ci_high": float(high),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def group_domain_rows(domain_rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> list[dict[str, Any]]:
    numeric = ("lru_h2d_blocks", "belady_h2d_blocks", "first_touch_demand_blocks")
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in domain_rows:
        key = tuple(row[name] for name in keys)
        target = grouped.setdefault(key, {name: value for name, value in zip(keys, key)})
        for name in numeric:
            target[name] = target.get(name, 0) + int(row[name])
        target["domains"] = target.get("domains", 0) + 1
    return list(grouped.values())


def source_relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()
