"""Immutable input loading and integrity checks for Experiment 5."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN_PATH = HERE / "experiment_plan.json"
PLAN_HASH_PATH = HERE / "experiment_plan.sha256"
AMENDMENT_PATH = HERE / "protocol_amendment_v1.json"
AMENDMENT_HASH_PATH = HERE / "protocol_amendment_v1.sha256"
RESULTS = HERE / "results"
CHECKPOINTS = HERE / "checkpoints"
BLOCK_BYTES = 4096


@dataclass(frozen=True)
class SuiteSpec:
    suite_id: str
    k_bound: int
    capacities: tuple[int, ...]
    ratios: tuple[float, ...]
    layers: tuple[int, ...]
    request_count: int


@dataclass(frozen=True)
class CompactEvent:
    index: int
    decode_step: int
    layer_id: int
    demand: frozenset[int]
    writes: frozenset[int]
    births: frozenset[int]


@dataclass(frozen=True)
class RequestEvents:
    suite_id: str
    request_id: str
    pool_id: str
    dataset: str
    workload_class: str
    events_by_layer: Mapping[int, tuple[CompactEvent, ...]]
    block_names: tuple[str, ...]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_hash(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip().split()[0]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fieldnames: Iterable[str] | None = None) -> None:
    materialized = list(rows)
    names = list(fieldnames or (materialized[0].keys() if materialized else ()))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(materialized)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_plan() -> dict[str, Any]:
    expected = _read_hash(PLAN_HASH_PATH)
    actual = sha256_file(PLAN_PATH)
    if actual != expected:
        raise ValueError(f"sealed plan checksum mismatch expected={expected} actual={actual}")
    amendment_expected = _read_hash(AMENDMENT_HASH_PATH)
    amendment_actual = sha256_file(AMENDMENT_PATH)
    if amendment_actual != amendment_expected:
        raise ValueError("protocol amendment checksum mismatch")
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def plan_hash() -> str:
    load_plan()
    return _read_hash(PLAN_HASH_PATH)


def input_path_map() -> dict[str, str]:
    amendment = json.loads(AMENDMENT_PATH.read_text(encoding="utf-8"))
    return {str(row["from"]): str(row["to"]) for row in amendment["changes"]}


def resolved_frozen_inputs() -> list[dict[str, Any]]:
    plan = load_plan()
    replacements = input_path_map()
    rows: list[dict[str, Any]] = []
    for item in plan["frozen_inputs"]:
        row = dict(item)
        row["planned_path"] = row["path"]
        row["path"] = replacements.get(row["path"], row["path"])
        rows.append(row)
    return rows


def _verify_event_cache_suite(suite_id: str) -> tuple[int, int]:
    root = ROOT / "analysis" / "layer_profile_scaleup" / "event_caches" / suite_id
    rows = read_csv(root / "event_cache_rollup.csv")
    verified_artifacts = 0
    verified_bytes = 0
    for rollup in rows:
        outer = root / f"request_{int(rollup['request_id']):03d}"
        manifest_path = outer / "event_cache_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_copy = dict(manifest)
        recorded_suite_checksum = str(manifest_copy.pop("suite_checksum"))
        computed_suite_checksum = sha256_text(json.dumps(manifest_copy, sort_keys=True))
        if computed_suite_checksum != recorded_suite_checksum:
            raise ValueError(f"{suite_id}/{rollup['request_id']} event suite checksum mismatch")
        if recorded_suite_checksum != rollup["event_cache_suite_checksum"]:
            raise ValueError(f"{suite_id}/{rollup['request_id']} event rollup checksum mismatch")
        manifest_csv = outer / "event_cache_manifest.csv"
        if sha256_file(manifest_csv) != manifest["manifest_checksum"]:
            raise ValueError(f"{suite_id}/{rollup['request_id']} event manifest CSV mismatch")
        for artifact in manifest["request_artifacts"]:
            inner = outer / artifact["artifact_dir"]
            event_path = inner / "events.jsonl"
            block_map_path = inner / "block_id_map.json"
            event_hash = sha256_file(event_path)
            map_hash = sha256_file(block_map_path)
            if event_hash != artifact["event_checksum"] or map_hash != artifact["block_map_checksum"]:
                raise ValueError(f"{suite_id}/{rollup['request_id']} event payload checksum mismatch")
            verified_artifacts += 2
            verified_bytes += event_path.stat().st_size + block_map_path.stat().st_size
    return verified_artifacts, verified_bytes


def verify_frozen_inputs(*, verify_event_payloads: bool = True) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    for item in resolved_frozen_inputs():
        path = ROOT / item["path"]
        exists = path.is_file()
        actual_bytes = path.stat().st_size if exists else -1
        actual_hash = sha256_file(path) if exists else "MISSING"
        passed = exists and actual_bytes == int(item["bytes"]) and actual_hash == item["sha256"]
        checks.append({
            "planned_path": item["planned_path"],
            "resolved_path": item["path"],
            "expected_bytes": int(item["bytes"]),
            "actual_bytes": actual_bytes,
            "expected_sha256": item["sha256"],
            "actual_sha256": actual_hash,
            "status": "PASS" if passed else "FAIL",
        })
    failures = [row for row in checks if row["status"] != "PASS"]
    event_payloads = {"verified": False, "artifacts": 0, "bytes": 0}
    if not failures and verify_event_payloads:
        for suite_id in ("A3", "B1"):
            count, size = _verify_event_cache_suite(suite_id)
            event_payloads["artifacts"] += count
            event_payloads["bytes"] += size
        event_payloads["verified"] = True
    if failures:
        raise ValueError("frozen input mismatch: " + ", ".join(row["resolved_path"] for row in failures))
    return {"status": "PASS", "checks": checks, "event_payloads": event_payloads}


def suite_spec(suite_id: str) -> SuiteSpec:
    plan = load_plan()
    raw = plan["suites"][suite_id]
    manifest = json.loads((ROOT / "analysis" / "layer_profile_scaleup" / "results" / "suite_manifests" / f"{suite_id}.json").read_text(encoding="utf-8"))
    layers = tuple(sorted({int(row["layer_id"]) for row in read_csv(ROOT / "analysis" / "layer_profile_scaleup" / "results" / f"domain_curves_{suite_id}.csv")}))
    return SuiteSpec(suite_id, int(raw["k_bound"]), tuple(int(x) for x in raw["capacities"]), tuple(float(x) for x in plan["capacity_ratios"]), layers, int(manifest["request_count"]))


def test_pool_ids() -> set[str]:
    rows = read_csv(ROOT / "analysis" / "layer_profile_scaleup" / "results" / "split_manifest.csv")
    return {row["pool_id"] for row in rows if row["partition"] == "test" and row["primary_frozen_test"] == "1"}


def selected_request_rows(suite_id: str) -> list[dict[str, str]]:
    accepted = test_pool_ids()
    rows = read_csv(ROOT / "analysis" / "layer_profile_scaleup" / "event_caches" / suite_id / "event_cache_rollup.csv")
    selected = [row for row in rows if row["pool_id"] in accepted]
    expected = 30 if suite_id == "A3" else 15
    if len(selected) != expected:
        raise ValueError(f"{suite_id} test request count {len(selected)} != {expected}")
    return sorted(selected, key=lambda row: int(row["request_id"]))


def load_request_events(suite_id: str, request_id: str) -> RequestEvents:
    rollup = {row["request_id"]: row for row in selected_request_rows(suite_id)}[str(request_id)]
    outer = ROOT / "analysis" / "layer_profile_scaleup" / "event_caches" / suite_id / f"request_{int(request_id):03d}"
    inner = outer / f"request_{int(request_id):03d}"
    block_map = json.loads((inner / "block_id_map.json").read_text(encoding="utf-8"))
    block_names: list[str] = [""] * len(block_map)
    for name, identifier in block_map.items():
        block_names[int(identifier)] = str(name)
    grouped: dict[int, list[CompactEvent]] = {}
    with (inner / "events.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            layer = int(row["layer_id"])
            grouped.setdefault(layer, []).append(CompactEvent(
                index=int(row["global_index"]),
                decode_step=int(row["decode_step"]),
                layer_id=layer,
                demand=frozenset(int(x) for x in row["demand_block_int_ids"]),
                writes=frozenset(int(x) for x in row["write_block_int_ids"]),
                births=frozenset(int(x) for x in row["new_page_birth_block_int_ids"]),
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


def code_fingerprint(paths: Iterable[Path]) -> str:
    payload = [(path.name, sha256_file(path)) for path in sorted(paths)]
    return sha256_text(json.dumps(payload, separators=(",", ":")))
