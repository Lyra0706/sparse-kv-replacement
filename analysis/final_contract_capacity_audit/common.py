"""Shared immutable-input and atomic-output helpers for Experiment 7."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
CHECKPOINTS = HERE / "checkpoints"
EVENT_ROOT = ROOT / "analysis/layer_profile_scaleup/event_caches"
SUITES = ("A1", "A2", "A3", "B1", "B2")
RATIOS = (1.0, 1.5, 2.0, 3.0, 4.0)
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
class RequestTrace:
    suite_id: str
    request_id: str
    pool_id: str
    dataset: str
    workload_class: str
    events_by_layer: Mapping[int, tuple[Event, ...]]
    block_names: tuple[str, ...]
    event_checksum: str
    block_map_checksum: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_csv(path: Path, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    materialized = list(rows)
    names = list(fieldnames or dict.fromkeys(key for row in materialized for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(materialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_plan() -> dict[str, Any]:
    expected = {}
    for line in (HERE / "experiment_plan.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest
    for name in ("experiment_plan.json", "experiment_plan.md"):
        if sha256_file(HERE / name) != expected[name]:
            raise ValueError(f"sealed plan checksum mismatch: {name}")
    plan = json.loads((HERE / "experiment_plan.json").read_text(encoding="utf-8"))
    manifest = HERE / Path(plan["protected_input_manifest"]["path"]).name
    if sha256_file(manifest) != plan["protected_input_manifest"]["sha256"]:
        raise ValueError("protected input manifest differs from sealed plan")
    return plan


def plan_hash() -> str:
    load_plan()
    return sha256_file(HERE / "experiment_plan.json")


def test_pool_ids() -> set[str]:
    rows = read_csv(ROOT / "analysis/layer_profile_scaleup/results/split_manifest.csv")
    return {
        row["pool_id"] for row in rows
        if row["partition"] == "test" and row["primary_frozen_test"] == "1"
    }


def selected_request_rows(suite_id: str) -> list[dict[str, str]]:
    accepted = test_pool_ids()
    rows = read_csv(EVENT_ROOT / suite_id / "event_cache_rollup.csv")
    output = [row for row in rows if row["pool_id"] in accepted]
    expected = int(load_plan()["suites"][suite_id]["requests"])
    if len(output) != expected:
        raise ValueError(f"{suite_id} selected request count {len(output)} != {expected}")
    return sorted(output, key=lambda row: int(row["request_id"]))


def capacity_for(suite_id: str, ratio: float) -> int:
    plan = load_plan()
    bound = int(plan["suites"][suite_id]["k_bound"])
    capacity = ratio * bound
    if int(capacity) != capacity:
        raise ValueError(f"nonintegral capacity {suite_id}/{ratio}")
    return int(capacity)


ARRAY_PATTERNS = {
    name: re.compile(rb'"' + name.encode("ascii") + rb'"\s*:\s*\[([^\]]*)\]')
    for name in ("demand_block_int_ids", "write_block_int_ids", "new_page_birth_block_int_ids")
}
SCALAR_PATTERNS = {
    name: re.compile(rb'"' + name.encode("ascii") + rb'"\s*:\s*(-?\d+)')
    for name in ("global_index", "decode_step", "layer_id")
}


def _integer_array(line: bytes, name: str) -> frozenset[int]:
    match = ARRAY_PATTERNS[name].search(line)
    if not match:
        raise ValueError(f"event row missing {name}")
    body = match.group(1).strip()
    if not body:
        return frozenset()
    return frozenset(int(item) for item in body.split(b","))


def _integer_scalar(line: bytes, name: str) -> int:
    match = SCALAR_PATTERNS[name].search(line)
    if not match:
        raise ValueError(f"event row missing {name}")
    return int(match.group(1))


def request_paths(suite_id: str, request_id: str) -> tuple[Path, Path, dict[str, Any]]:
    outer = EVENT_ROOT / suite_id / f"request_{int(request_id):03d}"
    manifest = json.loads((outer / "event_cache_manifest.json").read_text(encoding="utf-8"))
    if len(manifest["request_artifacts"]) != 1:
        raise ValueError(f"unexpected multi-artifact request manifest: {suite_id}/{request_id}")
    artifact = manifest["request_artifacts"][0]
    inner = outer / artifact["artifact_dir"]
    return inner / "events.jsonl", inner / "block_id_map.json", artifact


def load_request_trace(suite_id: str, request_id: str) -> RequestTrace:
    """Load a selected request and check its event count against the rollup.

    Checksums returned in the trace come from its manifest; this loader does
    not hash the payload or block map. Verify their contents separately.
    """
    selected = {row["request_id"]: row for row in selected_request_rows(suite_id)}
    rollup = selected[str(request_id)]
    event_path, block_map_path, artifact = request_paths(suite_id, str(request_id))
    block_map = json.loads(block_map_path.read_text(encoding="utf-8"))
    block_names = [""] * len(block_map)
    for name, identifier in block_map.items():
        block_names[int(identifier)] = str(name)
    grouped: dict[int, list[Event]] = defaultdict(list)
    with event_path.open("rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            layer = _integer_scalar(line, "layer_id")
            grouped[layer].append(Event(
                index=_integer_scalar(line, "global_index"),
                decode_step=_integer_scalar(line, "decode_step"),
                layer_id=layer,
                demand=_integer_array(line, "demand_block_int_ids"),
                writes=_integer_array(line, "write_block_int_ids"),
                births=_integer_array(line, "new_page_birth_block_int_ids"),
            ))
    expected_events = int(rollup["events"])
    if sum(map(len, grouped.values())) != expected_events:
        raise ValueError(f"event count mismatch {suite_id}/{request_id}")
    dataset = rollup["pool_id"].rsplit("_", 1)[0]
    return RequestTrace(
        suite_id=suite_id,
        request_id=str(request_id),
        pool_id=rollup["pool_id"],
        dataset=dataset,
        workload_class=rollup["workload_class"],
        events_by_layer={layer: tuple(events) for layer, events in sorted(grouped.items())},
        block_names=tuple(block_names),
        event_checksum=str(artifact["event_checksum"]),
        block_map_checksum=str(artifact["block_map_checksum"]),
    )


def stable_seed(label: str, base: int | None = None) -> int:
    if base is None:
        base = int(load_plan()["statistics"]["bootstrap_seed"])
    offset = int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)
    return (base + offset) % (2**32)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def checkpoint_valid(path: Path, metadata: Mapping[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("complete") is True and payload.get("metadata") == dict(metadata)

