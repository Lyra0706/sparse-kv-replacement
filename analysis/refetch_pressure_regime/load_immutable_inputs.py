"""Sealed input loading and checksum verification for Experiment 5B."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
CHECKPOINTS = HERE / "checkpoints"
EXPERIMENT4B = ROOT / "analysis" / "layer_profile_scaleup"
EXPERIMENT5A = ROOT / "analysis" / "metric_contract_context_disambiguation"
PLAN_PATH = HERE / "experiment_plan.json"
PLAN_HASH_PATH = HERE / "experiment_plan.sha256"
SUITES = ("A1", "A2", "A3", "B1", "B2")
HORIZONS = (8, 16, 32, 64)
BLOCK_BYTES = 4096


@dataclass(frozen=True)
class Event:
    index: int
    decode_step: int
    layer_id: int
    demand: frozenset[int]
    writes: frozenset[int]
    births: frozenset[int]


@dataclass(frozen=True)
class RequestRecord:
    suite_id: str
    request_id: str
    pool_id: str
    dataset: str
    workload_class: str
    model: str
    context_tokens: int
    k_bound: int
    capacity: int
    fold_id: int


@dataclass(frozen=True)
class RequestEvents:
    record: RequestRecord
    events_by_layer: Mapping[int, tuple[Event, ...]]
    block_names: tuple[str, ...]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    materialized = list(rows)
    names = list(fieldnames) if fieldnames is not None else sorted({name for row in materialized for name in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(materialized)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@lru_cache(maxsize=1)
def load_plan() -> dict[str, Any]:
    expected = PLAN_HASH_PATH.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(PLAN_PATH)
    if actual != expected:
        raise ValueError(f"sealed Experiment 5B plan mismatch expected={expected} actual={actual}")
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def plan_hash() -> str:
    load_plan()
    return PLAN_HASH_PATH.read_text(encoding="utf-8").split()[0]


def input_fingerprint() -> str:
    rows = [(row["path"], row["bytes"], row["sha256"]) for row in load_plan()["immutable_inputs"]]
    return sha256_text(json.dumps(rows, separators=(",", ":")))


def source_relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def test_pool_ids() -> set[str]:
    rows = read_csv(EXPERIMENT4B / "results" / "split_manifest.csv")
    return {row["pool_id"] for row in rows if row["partition"] == "test" and row["primary_frozen_test"] == "1"}


def dataset_from_pool(pool_id: str) -> str:
    return pool_id.rsplit("_", 1)[0]


def grouped_fold_id(pool_id: str) -> int:
    suffix = int(pool_id.rsplit("_", 1)[1])
    return (suffix - 10) % 5


@lru_cache(maxsize=None)
def selected_request_rows(suite_id: str) -> tuple[dict[str, str], ...]:
    if suite_id not in SUITES:
        raise KeyError(suite_id)
    accepted = test_pool_ids()
    rollup = read_csv(EXPERIMENT4B / "event_caches" / suite_id / "event_cache_rollup.csv")
    selected = [row for row in rollup if row["pool_id"] in accepted]
    expected = int(load_plan()["suites"][suite_id]["requests"])
    if len(selected) != expected or len({row["request_id"] for row in selected}) != expected:
        raise ValueError(f"{suite_id} selected request population mismatch {len(selected)} != {expected}")
    return tuple(sorted(selected, key=lambda row: int(row["request_id"])))


def request_records() -> list[RequestRecord]:
    rows: list[RequestRecord] = []
    plan = load_plan()
    for suite_id in SUITES:
        spec = plan["suites"][suite_id]
        for row in selected_request_rows(suite_id):
            pool_id = row["pool_id"]
            rows.append(RequestRecord(
                suite_id=suite_id,
                request_id=row["request_id"],
                pool_id=pool_id,
                dataset=dataset_from_pool(pool_id),
                workload_class=row["workload_class"],
                model=spec["model"],
                context_tokens=int(spec["context_tokens"]),
                k_bound=int(spec["k_bound"]),
                capacity=int(spec["uniform2_capacity_per_domain"]),
                fold_id=grouped_fold_id(pool_id),
            ))
    if len(rows) != int(plan["population"]["suite_request_variants"]):
        raise ValueError("suite/request population changed")
    if len({row.pool_id for row in rows}) != int(plan["population"]["public_source_groups"]):
        raise ValueError("public source group population changed")
    return rows


def _request_paths(suite_id: str, request_id: str) -> tuple[Path, Path, Path, Path]:
    outer = EXPERIMENT4B / "event_caches" / suite_id / f"request_{int(request_id):03d}"
    inner = outer / f"request_{int(request_id):03d}"
    return outer / "event_cache_manifest.json", outer / "event_cache_manifest.csv", inner / "events.jsonl", inner / "block_id_map.json"


def verify_event_payload(record: RequestRecord) -> dict[str, Any]:
    manifest_path, manifest_csv, event_path, block_map_path = _request_paths(record.suite_id, record.request_id)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_without_suite = dict(manifest)
    recorded_suite_checksum = str(manifest_without_suite.pop("suite_checksum"))
    computed_suite_checksum = sha256_text(json.dumps(manifest_without_suite, sort_keys=True))
    rollup = {row["request_id"]: row for row in selected_request_rows(record.suite_id)}[record.request_id]
    artifacts = manifest["request_artifacts"]
    if len(artifacts) != 1:
        raise ValueError(f"unexpected event artifact count {record.suite_id}/{record.request_id}")
    artifact = artifacts[0]
    checks = {
        "rollup_to_manifest": recorded_suite_checksum == rollup["event_cache_suite_checksum"],
        "manifest_internal": computed_suite_checksum == recorded_suite_checksum,
        "manifest_csv": sha256_file(manifest_csv) == manifest["manifest_checksum"],
        "events": sha256_file(event_path) == artifact["event_checksum"],
        "block_map": sha256_file(block_map_path) == artifact["block_map_checksum"],
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(f"event payload mismatch {record.suite_id}/{record.request_id}: {failed}")
    return {
        "suite_id": record.suite_id,
        "request_id": record.request_id,
        "pool_id": record.pool_id,
        "events_bytes": event_path.stat().st_size,
        "block_map_bytes": block_map_path.stat().st_size,
        "status": "PASS",
    }


def verify_immutable_inputs(*, verify_payloads: bool = True) -> dict[str, Any]:
    plan = load_plan()
    top_level: list[dict[str, Any]] = []
    for item in plan["immutable_inputs"]:
        path = ROOT / item["path"]
        exists = path.is_file()
        actual_bytes = path.stat().st_size if exists else -1
        actual_hash = sha256_file(path) if exists else "MISSING"
        passed = exists and actual_bytes == int(item["bytes"]) and actual_hash == item["sha256"]
        top_level.append({
            "path": item["path"],
            "expected_bytes": int(item["bytes"]),
            "actual_bytes": actual_bytes,
            "expected_sha256": item["sha256"],
            "actual_sha256": actual_hash,
            "status": "PASS" if passed else "FAIL",
        })
    failures = [row for row in top_level if row["status"] != "PASS"]
    if failures:
        raise ValueError("immutable input mismatch: " + ", ".join(row["path"] for row in failures))
    payload_rows: list[dict[str, Any]] = []
    if verify_payloads:
        for record in request_records():
            payload_rows.append(verify_event_payload(record))
    return {"status": "PASS", "top_level": top_level, "event_payloads": payload_rows}


def load_request_events(record: RequestRecord) -> RequestEvents:
    _, _, event_path, block_map_path = _request_paths(record.suite_id, record.request_id)
    block_map = json.loads(block_map_path.read_text(encoding="utf-8"))
    block_names = [""] * len(block_map)
    for name, identifier in block_map.items():
        block_names[int(identifier)] = str(name)
    grouped: dict[int, list[Event]] = defaultdict(list)
    with event_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            layer = int(row["layer_id"])
            grouped[layer].append(Event(
                index=int(row["global_index"]),
                decode_step=int(row["decode_step"]),
                layer_id=layer,
                demand=frozenset(int(value) for value in row["demand_block_int_ids"]),
                writes=frozenset(int(value) for value in row["write_block_int_ids"]),
                births=frozenset(int(value) for value in row["new_page_birth_block_int_ids"]),
            ))
    layers = {int(event.layer_id) for values in grouped.values() for event in values}
    if not layers or any(len(grouped[layer]) != 128 for layer in layers):
        raise ValueError(f"event horizon mismatch {record.suite_id}/{record.request_id}")
    return RequestEvents(record, {layer: tuple(values) for layer, values in sorted(grouped.items())}, tuple(block_names))


@lru_cache(maxsize=None)
def curve_lookup(suite_id: str) -> tuple[dict[tuple[str, int, int], int], tuple[int, ...]]:
    request_ids = {row["request_id"] for row in selected_request_rows(suite_id)}
    lookup: dict[tuple[str, int, int], int] = {}
    layers: set[int] = set()
    for row in read_csv(EXPERIMENT4B / "results" / f"domain_curves_{suite_id}.csv"):
        if row["request_id"] not in request_ids or int(row["end_step"]) != 127:
            continue
        layer = int(row["layer_id"])
        capacity = int(row["capacity_slots"])
        lookup[(row["request_id"], layer, capacity)] = int(row["h2d_blocks"])
        layers.add(layer)
    return lookup, tuple(sorted(layers))


@lru_cache(maxsize=None)
def frozen_full_layer_capacities(suite_id: str) -> dict[int, int]:
    selected = [
        row for row in read_csv(EXPERIMENT4B / "results" / "profile_allocations.csv")
        if row["suite_id"] == suite_id
        and row["fold_id"] == "primary"
        and row["reference"] == "TunedUniform@2pct"
        and row["family"] == "FullLayerProfile"
        and row["objective"] == "matched_hbm"
        and not row["request_id"]
    ]
    if any(row["assignment_uses_future_curve"] != "0" or row["assignment_uses_future_k_peak"] != "0" or row["assignment_uses_request_id"] != "0" for row in selected):
        raise ValueError(f"non-causal frozen profile assignment {suite_id}")
    capacities = {int(row["layer_id"]): int(row["capacity_slots"]) for row in selected}
    _, layers = curve_lookup(suite_id)
    if set(capacities) != set(layers):
        raise ValueError(f"missing FullLayer allocation {suite_id}")
    return capacities


def frozen_full_layer_request_h2d(record: RequestRecord) -> int:
    lookup, layers = curve_lookup(record.suite_id)
    capacities = frozen_full_layer_capacities(record.suite_id)
    return sum(lookup[(record.request_id, layer, capacities[layer])] for layer in layers)


@lru_cache(maxsize=1)
def capacity_oracle_request_lookup() -> dict[tuple[str, str], int]:
    rows = read_csv(EXPERIMENT5A / "results" / "allocation_audit.csv")
    selected = {
        (row["suite_id"], row["scope_id"]): int(row["oracle_h2d_blocks"])
        for row in rows if row["scope"] == "request_fixed"
    }
    expected = sum(int(load_plan()["suites"][suite]["requests"]) for suite in SUITES)
    if len(selected) != expected:
        raise ValueError(f"capacity-Oracle request label count {len(selected)} != {expected}")
    return selected


def capacity_oracle_request_h2d(record: RequestRecord) -> int:
    return capacity_oracle_request_lookup()[(record.suite_id, record.request_id)]


@lru_cache(maxsize=1)
def experiment5a_suite_reference() -> dict[str, dict[str, str]]:
    rows = read_csv(EXPERIMENT5A / "results" / "context_headroom_scaling.csv")
    return {row["suite_id"]: row for row in rows}


def code_fingerprint(paths: Iterable[Path]) -> str:
    rows = [(path.name, sha256_file(path)) for path in sorted(paths)]
    return sha256_text(json.dumps(rows, separators=(",", ":")))


def checkpoint_metadata(kind: str, record: RequestRecord, implementation_hash: str) -> dict[str, str]:
    return {
        "kind": kind,
        "suite_id": record.suite_id,
        "request_id": record.request_id,
        "pool_id": record.pool_id,
        "experiment_plan_sha256": plan_hash(),
        "input_fingerprint": input_fingerprint(),
        "implementation_sha256": implementation_hash,
    }


def checkpoint_valid(path: Path, expected: Mapping[str, str]) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("complete") is True and payload.get("metadata") == dict(expected)
