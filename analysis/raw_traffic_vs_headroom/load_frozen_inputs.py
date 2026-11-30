"""Read-only loaders and integrity gates for Experiment 6C."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from portable_paths import resolve_manifest_request_dir  # noqa: E402
RESULTS = HERE / "results"
CHECKPOINTS = HERE / "checkpoints"
PLAN_JSON = HERE / "experiment_plan.json"
PLAN_MD = HERE / "experiment_plan.md"
PLAN_SHA = HERE / "experiment_plan.sha256"
EXPERIMENT4B = REPO / "analysis" / "layer_profile_scaleup"
EXPERIMENT5A = REPO / "analysis" / "metric_contract_context_disambiguation"
LARGE_FILE_LIMIT = 64 * 1024 * 1024
SUITES = ("A1", "A2", "A3", "B1", "B2")
EXCLUDED_CACHE_SUFFIXES = {".pyc", ".pyo"}


@dataclass(frozen=True)
class FrozenVariant:
    variant_id: str
    suite_id: str
    request_id: str
    public_source_id: str
    workload: str
    workload_display: str
    workload_class: str
    model: str
    context_tokens: int
    k_bound: int
    generated_tokens: int
    block_bytes: int
    sparse_layer_events: int
    selected_demand_block_occurrences: int
    lru_h2d_blocks: int
    belady_h2d_blocks: int
    demand_floor_h2d_blocks: int


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    if not rows and fieldnames is None:
        raise ValueError(f"fieldnames are required for empty CSV: {path}")
    names = list(fieldnames or dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=names, lineterminator="\n", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_plan() -> dict[str, Any]:
    return json.loads(PLAN_JSON.read_text(encoding="utf-8"))


def plan_hash() -> str:
    return sha256_file(PLAN_JSON)


def verify_plan_seal() -> list[dict[str, Any]]:
    expected: dict[str, str] = {}
    for line in PLAN_SHA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.strip()] = digest
    rows: list[dict[str, Any]] = []
    for path in (PLAN_MD, PLAN_JSON):
        actual = sha256_file(path)
        wanted = expected.get(path.name, "MISSING")
        status = "PASS" if actual == wanted else "FAIL"
        rows.append({"check": "plan_seal", "path": path.relative_to(REPO).as_posix(), "expected": wanted, "actual": actual, "status": status})
    if any(row["status"] != "PASS" for row in rows):
        raise ValueError("Experiment 6C plan seal mismatch")
    return rows


def _verify_hash(path: Path, expected: str, check: str) -> dict[str, Any]:
    exists = path.is_file()
    actual = sha256_file(path) if exists else "MISSING"
    return {
        "check": check,
        "path": path.relative_to(REPO).as_posix() if path.is_absolute() else path.as_posix(),
        "expected": expected,
        "actual": actual,
        "status": "PASS" if exists and actual == expected else "FAIL",
    }


def selected_pool_ids() -> set[str]:
    rows = read_csv(EXPERIMENT4B / "results" / "split_manifest.csv")
    return {row["pool_id"] for row in rows if row["partition"] == "test" and row["primary_frozen_test"] == "1"}


def selected_rollup_rows(suite_id: str) -> list[dict[str, str]]:
    accepted = selected_pool_ids()
    rows = read_csv(EXPERIMENT4B / "event_caches" / suite_id / "event_cache_rollup.csv")
    selected = sorted((row for row in rows if row["pool_id"] in accepted), key=lambda row: int(row["request_id"]))
    expected = int(load_plan()["suites"][suite_id]["variants"])
    if len(selected) != expected or len({row["request_id"] for row in selected}) != expected:
        raise ValueError(f"{suite_id} selected request count mismatch: {len(selected)} != {expected}")
    return selected


def verify_frozen_inputs(*, verify_source_traces: bool = True) -> tuple[list[dict[str, Any]], str]:
    """Verify every consumed checksum and return audit rows plus an input fingerprint."""

    checks = verify_plan_seal()
    plan = load_plan()
    for entry in plan["inputs"]:
        checks.append(_verify_hash(REPO / entry["path"], entry["sha256"], "direct_input_sha256"))

    prior_plan = json.loads((EXPERIMENT5A / "audit_plan.json").read_text(encoding="utf-8"))
    for entry in prior_plan["inputs"]:
        path = REPO / entry["path"]
        row = _verify_hash(path, entry["sha256"], "experiment5a_dependency_sha256")
        actual_size = path.stat().st_size if path.is_file() else -1
        row["expected_bytes"] = int(entry["bytes"])
        row["actual_bytes"] = actual_size
        if actual_size != int(entry["bytes"]):
            row["status"] = "FAIL"
        checks.append(row)

    accepted = selected_pool_ids()
    selected_total = 0
    for suite_id in SUITES:
        trace_rows = {row["request_id"]: row for row in read_csv(EXPERIMENT4B / "traces" / suite_id / "discovery_trace_manifest.csv")}
        for rollup in selected_rollup_rows(suite_id):
            selected_total += 1
            request_id = str(rollup["request_id"])
            outer = EXPERIMENT4B / "event_caches" / suite_id / f"request_{int(request_id):03d}"
            manifest_path = outer / "event_cache_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            suite_status = "PASS" if str(manifest["suite_checksum"]) == str(rollup["event_cache_suite_checksum"]) else "FAIL"
            checks.append({
                "check": "event_cache_suite_checksum",
                "path": manifest_path.relative_to(REPO).as_posix(),
                "expected": rollup["event_cache_suite_checksum"],
                "actual": manifest["suite_checksum"],
                "status": suite_status,
            })
            artifacts = manifest.get("request_artifacts", [])
            if len(artifacts) != 1 or str(artifacts[0]["request_id"]) != request_id:
                raise ValueError(f"invalid request artifact manifest {suite_id}/{request_id}")
            artifact = artifacts[0]
            inner = outer / artifact["artifact_dir"]
            metadata = json.loads((inner / "metadata.json").read_text(encoding="utf-8"))
            for filename, key in (("events.jsonl", "event_checksum"), ("block_id_map.json", "block_map_checksum")):
                expected = str(artifact[key])
                row = _verify_hash(inner / filename, expected, f"event_cache_{key}_sha256")
                if str(metadata[key]) != expected:
                    row["status"] = "FAIL"
                    row["metadata_expected"] = metadata[key]
                checks.append(row)

            source = trace_rows.get(request_id)
            if source is None or source["pool_id"] not in accepted or source["status"] != "COMPLETE_VALID":
                raise ValueError(f"invalid source trace manifest row {suite_id}/{request_id}")
            expected_trace = str(source["normalized_trace_sha256"])
            if expected_trace != str(rollup["source_normalized_trace_sha256"]):
                checks.append({"check": "trace_manifest_chain", "path": f"{suite_id}/{request_id}", "expected": expected_trace, "actual": rollup["source_normalized_trace_sha256"], "status": "FAIL"})
            if verify_source_traces:
                request_dir = resolve_manifest_request_dir(source["request_dir"], EXPERIMENT4B / "traces", suite_id, source["request_id"])
                checks.append(_verify_hash(request_dir / "normalized_trace.jsonl", expected_trace, "source_trace_sha256"))

    expected_total = sum(int(plan["suites"][suite]["variants"]) for suite in SUITES)
    if selected_total != expected_total:
        raise ValueError(f"selected total {selected_total} != {expected_total}")
    failures = [row for row in checks if row["status"] != "PASS"]
    if failures:
        preview = ", ".join(str(row["path"]) for row in failures[:10])
        raise ValueError(f"immutable checksum verification failed: {preview}")
    fingerprint_payload = [(row["check"], row["path"], row["actual"]) for row in checks]
    fingerprint = sha256_text(json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")))
    return checks, fingerprint


def canonical_workload(value: str) -> tuple[str, str]:
    normalized = value.lower().replace("_", "").replace("-", "")
    mapping = {
        "qasper": ("qasper", "Qasper"),
        "hotpotqa": ("hotpotqa", "HotpotQA"),
        "govreport": ("govreport", "GovReport"),
    }
    if normalized not in mapping:
        raise ValueError(f"unexpected workload: {value}")
    return mapping[normalized]


def _load_traffic_counts() -> dict[tuple[str, str], dict[str, int]]:
    rows = read_csv(EXPERIMENT5A / "results" / "per_request_robustness.csv")
    grouped: dict[tuple[str, str], dict[str, int]] = {}
    for row in rows:
        key = (row["suite_id"], row["request_id"])
        current = grouped.setdefault(key, {})
        lru = int(row["lru_h2d_blocks"])
        if "lru" in current and current["lru"] != lru:
            raise ValueError(f"inconsistent LRU count {key}")
        current["lru"] = lru
        if row["metric"] == "compulsory_fraction":
            current["floor"] = int(row["mechanism_h2d_blocks"])
        elif row["metric"] == "belady_reduction":
            current["belady"] = int(row["mechanism_h2d_blocks"])
    # Experiment 5A published request-level robustness for A3/B1/B2. Its
    # accepted A1/A2 request replays are stored in sealed per-request
    # checkpoints; B2 exists in both places and is cross-checked here.
    prior_plan_hash = sha256_file(EXPERIMENT5A / "audit_plan.json")
    for suite_id in ("A1", "A2", "B2"):
        for rollup in selected_rollup_rows(suite_id):
            request_id = str(rollup["request_id"])
            checkpoint_path = EXPERIMENT5A / "checkpoints" / f"replay_{suite_id}_request_{int(request_id):03d}.json"
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            metadata = payload.get("metadata", {})
            if payload.get("complete") is not True:
                raise ValueError(f"incomplete Experiment 5A replay checkpoint {suite_id}/{request_id}")
            if metadata.get("audit_plan_sha256") != prior_plan_hash or metadata.get("suite_id") != suite_id or str(metadata.get("request_id")) != request_id:
                raise ValueError(f"invalid Experiment 5A replay checkpoint metadata {suite_id}/{request_id}")
            domain_rows = payload.get("domain_rows", [])
            if not domain_rows:
                raise ValueError(f"empty Experiment 5A replay checkpoint {suite_id}/{request_id}")
            replay_counts = {
                "lru": sum(int(row["lru_h2d_blocks"]) for row in domain_rows),
                "belady": sum(int(row["belady_h2d_blocks"]) for row in domain_rows),
                "floor": sum(int(row["first_touch_demand_blocks"]) for row in domain_rows),
            }
            key = (suite_id, request_id)
            if key in grouped and grouped[key] != replay_counts:
                raise ValueError(f"published/checkpoint request mismatch {key}: {grouped[key]} != {replay_counts}")
            grouped[key] = replay_counts
    expected_keys = {
        (suite_id, str(row["request_id"]))
        for suite_id in SUITES
        for row in selected_rollup_rows(suite_id)
    }
    if set(grouped) != expected_keys or any(set(value) != {"lru", "floor", "belady"} for value in grouped.values()):
        missing = sorted(expected_keys - set(grouped))
        extra = sorted(set(grouped) - expected_keys)
        raise ValueError(f"incomplete per-request traffic counts missing={missing} extra={extra}")
    return grouped


def _event_denominators(events_path: Path, expected_events: int, expected_block_bytes: int, expected_decode_steps: int) -> tuple[int, int]:
    events = 0
    selected_demand = 0
    seen_steps: set[int] = set()
    seen_block_bytes: set[int] = set()
    with events_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            events += 1
            demand = row["demand_block_int_ids"]
            if int(row["unique_kv_block_count"]) != len(demand):
                raise ValueError(f"demand-count contract mismatch in {events_path}")
            selected_demand += len(demand)
            seen_steps.add(int(row["decode_step"]))
            seen_block_bytes.add(int(row["block_bytes"]))
    if events != expected_events:
        raise ValueError(f"event count mismatch {events_path}: {events} != {expected_events}")
    if seen_steps != set(range(expected_decode_steps)):
        raise ValueError(f"decode-step coverage mismatch {events_path}")
    if seen_block_bytes != {expected_block_bytes}:
        raise ValueError(f"block-byte contract mismatch {events_path}: {seen_block_bytes}")
    return events, selected_demand


def load_frozen_variants() -> list[FrozenVariant]:
    plan = load_plan()
    traffic = _load_traffic_counts()
    variants: list[FrozenVariant] = []
    for suite_id in SUITES:
        suite = plan["suites"][suite_id]
        trace_rows = {row["request_id"]: row for row in read_csv(EXPERIMENT4B / "traces" / suite_id / "discovery_trace_manifest.csv")}
        for rollup in selected_rollup_rows(suite_id):
            request_id = str(rollup["request_id"])
            source = trace_rows[request_id]
            raw_workload = source["dataset"]
            workload, workload_display = canonical_workload(raw_workload)
            expected_block_bytes = int(suite["expected_block_bytes"])
            if int(rollup["block_bytes"]) != expected_block_bytes:
                raise ValueError(f"rollup block-byte mismatch {suite_id}/{request_id}")
            events_path = EXPERIMENT4B / "event_caches" / suite_id / f"request_{int(request_id):03d}" / f"request_{int(request_id):03d}" / "events.jsonl"
            event_count, selected_demand = _event_denominators(
                events_path,
                int(rollup["events"]),
                expected_block_bytes,
                int(suite["decode_tokens"]),
            )
            counts = traffic[(suite_id, request_id)]
            variants.append(FrozenVariant(
                variant_id=f"{suite_id}:request_{int(request_id):03d}",
                suite_id=suite_id,
                request_id=request_id,
                public_source_id=str(source["sample_id"]),
                workload=workload,
                workload_display=workload_display,
                workload_class=str(rollup["workload_class"]),
                model=str(suite["model"]),
                context_tokens=int(suite["context_tokens"]),
                k_bound=int(suite["k_bound"]),
                generated_tokens=int(suite["decode_tokens"]),
                block_bytes=expected_block_bytes,
                sparse_layer_events=event_count,
                selected_demand_block_occurrences=selected_demand,
                lru_h2d_blocks=counts["lru"],
                belady_h2d_blocks=counts["belady"],
                demand_floor_h2d_blocks=counts["floor"],
            ))
    variants.sort(key=lambda row: row.variant_id)
    expected_total = sum(int(plan["suites"][suite]["variants"]) for suite in SUITES)
    if len(variants) != expected_total or len({row.variant_id for row in variants}) != expected_total:
        raise ValueError("variant population mismatch")
    return variants


def reproduce_aggregates(variants: Sequence[FrozenVariant]) -> list[dict[str, Any]]:
    expected = load_plan()["frozen_expected_aggregates"]
    rows: list[dict[str, Any]] = []
    for suite_id in SUITES:
        subset = [row for row in variants if row.suite_id == suite_id]
        actual = {
            "lru_h2d_blocks": sum(row.lru_h2d_blocks for row in subset),
            "belady_h2d_blocks": sum(row.belady_h2d_blocks for row in subset),
            "demand_floor_h2d_blocks": sum(row.demand_floor_h2d_blocks for row in subset),
        }
        for metric, value in actual.items():
            wanted = int(expected[suite_id][metric])
            rows.append({"suite_id": suite_id, "metric": metric, "expected": wanted, "actual": value, "status": "PASS" if value == wanted else "FAIL"})
    if any(row["status"] != "PASS" for row in rows):
        raise ValueError("frozen aggregate reproduction failed")
    return rows


def _protected_paths() -> Iterable[tuple[str, Path]]:
    for relative in load_plan()["protected_roots"]:
        root = REPO / relative
        if not root.exists():
            raise FileNotFoundError(root)
        if root.is_file():
            yield relative, root
        else:
            for path in sorted((item for item in root.rglob("*") if item.is_file()), key=lambda item: item.as_posix()):
                if "__pycache__" in path.parts or path.suffix.lower() in EXCLUDED_CACHE_SUFFIXES:
                    continue
                yield relative, path


def protected_snapshot_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for protected_root, path in _protected_paths():
        relative = path.relative_to(REPO).as_posix()
        if relative in seen:
            continue
        seen.add(relative)
        stat = path.stat()
        if stat.st_size <= LARGE_FILE_LIMIT:
            method = "sha256"
            fingerprint = sha256_file(path)
        else:
            method = "size_mtime_ns"
            fingerprint = sha256_text(f"{stat.st_size}:{stat.st_mtime_ns}")
        rows.append({
            "protected_root": protected_root,
            "relative_path": relative,
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "method": method,
            "fingerprint": fingerprint,
        })
    return rows


def snapshot_protected_inputs() -> dict[str, Any]:
    rows = protected_snapshot_rows()
    path = HERE / "protected_input_snapshot.csv"
    atomic_write_csv(path, rows)
    digest = sha256_file(path)
    atomic_write_text(HERE / "protected_input_snapshot.sha256", f"{digest}  protected_input_snapshot.csv\n")
    return {"status": "PASS - SEALED", "files": len(rows), "sha256": digest, "added": [], "missing": [], "changed": []}


def verify_protected_inputs() -> dict[str, Any]:
    manifest = HERE / "protected_input_snapshot.csv"
    seal = HERE / "protected_input_snapshot.sha256"
    expected_hash, name = seal.read_text(encoding="utf-8").split()
    if name != manifest.name or sha256_file(manifest) != expected_hash:
        raise ValueError("protected-input snapshot seal mismatch")
    before = {row["relative_path"]: row for row in read_csv(manifest)}
    now_rows = protected_snapshot_rows()
    now = {row["relative_path"]: row for row in now_rows}
    added = sorted(set(now) - set(before))
    missing = sorted(set(before) - set(now))
    changed = sorted(
        path for path in set(before) & set(now)
        if str(now[path]["bytes"]) != str(before[path]["bytes"])
        or now[path]["method"] != before[path]["method"]
        or now[path]["fingerprint"] != before[path]["fingerprint"]
    )
    return {
        "status": "PASS - UNCHANGED" if not (added or missing or changed) else "FAIL - PROTECTED CHANGE",
        "files": len(now_rows),
        "sha256": expected_hash,
        "added": added,
        "missing": missing,
        "changed": changed,
    }


def implementation_fingerprint() -> str:
    names = [
        "load_frozen_inputs.py",
        "normalize_traffic.py",
        "pair_search.py",
        "statistical_analysis.py",
        "figures.py",
        "run_experiment.py",
    ]
    payload = [(name, sha256_file(HERE / name)) for name in names if (HERE / name).is_file()]
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
