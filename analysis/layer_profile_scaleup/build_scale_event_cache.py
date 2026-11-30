"""Build atomic per-request event caches from COMPLETE_VALID scale traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRIOR = REPO / "analysis" / "promotion_regret_characterization"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PRIOR))
from portable_paths import resolve_manifest_request_dir  # noqa: E402
from event_builder import RequestMetadata, build_events, event_statistics, validate_rows  # noqa: E402
from event_cache import read_event_cache, write_event_cache  # noqa: E402
from profile_families import atomic_write_csv, atomic_write_json  # noqa: E402


TRACES = HERE / "traces"
CACHES = HERE / "event_caches"
SUITE_MANIFESTS = HERE / "results" / "suite_manifests"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-id", required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    atomic_write_json(path, payload)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_write_csv(path, rows)


def request_sort_key(row: dict[str, Any]) -> int:
    return int(row["request_id"])


def build_suite(suite_id: str, *, resume: bool) -> int:
    trace_root = TRACES / suite_id
    source_manifest_path = trace_root / "discovery_trace_manifest.csv"
    source_rows = sorted(read_csv(source_manifest_path), key=request_sort_key)
    suite_definition = json.loads((SUITE_MANIFESTS / f"{suite_id}.json").read_text(encoding="utf-8"))
    suite_requests = {str(row["request_id"]): row for row in suite_definition["requests"]}
    complete_rows = [row for row in source_rows if row.get("status") == "COMPLETE_VALID"]
    root = CACHES / suite_id
    root.mkdir(parents=True, exist_ok=True)
    rollup_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for manifest_row in complete_rows:
        request_id = str(manifest_row["request_id"])
        source_dir = resolve_manifest_request_dir(manifest_row["request_dir"], TRACES, suite_id, request_id)
        normalized_path = source_dir / "normalized_trace.jsonl"
        expected = manifest_row["normalized_trace_sha256"]
        actual = sha256_file(normalized_path)
        if actual != expected:
            failures.append({"suite_id": suite_id, "request_id": request_id, "check": "normalized_trace_sha256", "expected": expected, "actual": actual})
            continue
        cache_dir = root / f"request_{int(request_id):03d}"
        if cache_dir.exists() and (cache_dir / "event_cache_manifest.json").exists():
            cache_manifest = json.loads((cache_dir / "event_cache_manifest.json").read_text(encoding="utf-8"))
            events = read_event_cache(cache_dir)
        else:
            rows = read_jsonl(normalized_path)
            validate_rows(rows)
            pool_row = suite_requests[request_id]
            metadata = RequestMetadata(
                request_id=request_id,
                workload_class=str(manifest_row["workload_class"]),
                sample_id=str(pool_row["pool_id"]),
                context_length_target=int(manifest_row["context_length_target"]),
                input_tokens=int(manifest_row["input_tokens"]),
                decode_steps=int(manifest_row["decode_steps"]),
                prompt_hash=str(manifest_row["prompt_hash"]),
                output_hash=str(manifest_row["output_hash"]),
                model_id=str(manifest_row["model_id"]),
                model_revision=str(manifest_row["model_revision"]),
                source=str(manifest_row["source"]),
                valid=True,
            )
            events = build_events(rows, {request_id: metadata})
            cache_manifest = write_event_cache(cache_dir, events)
        stats = event_statistics(events)
        demand = sorted(event.unique_kv_block_count for event in events)
        rollup_rows.append({
            "suite_id": suite_id,
            "request_id": request_id,
            "pool_id": suite_requests[request_id]["pool_id"],
            "workload_class": manifest_row["workload_class"],
            "cache_dir": str(cache_dir),
            "source_normalized_trace_sha256": expected,
            "event_cache_suite_checksum": cache_manifest["suite_checksum"],
            "events": stats["events"],
            "layers": stats["layers"],
            "decode_steps": int(stats["decode_steps_max"]) + 1,
            "block_bytes": stats["block_bytes"],
            "demand_min": min(demand),
            "demand_p50": percentile(demand, 50),
            "demand_p95": percentile(demand, 95),
            "demand_p99": percentile(demand, 99),
            "demand_max": max(demand),
        })
    rollup_rows.sort(key=request_sort_key)
    rollup_csv = root / "event_cache_rollup.csv"
    write_csv(rollup_csv, rollup_rows)
    payload = {
        "suite_id": suite_id,
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "requests_available": len(complete_rows),
        "requests_cached": len(rollup_rows),
        "requested": int(suite_definition["request_count"]),
        "complete": len(rollup_rows) == int(suite_definition["request_count"]) and not failures,
        "rollup_sha256": sha256_file(rollup_csv),
        "failures": failures,
    }
    write_json(root / "event_cache_rollup.json", payload)
    print(
        f"event_cache_status={'COMPLETE_VALID' if payload['complete'] else 'CHECKPOINT'} "
        f"suite={suite_id} cached={len(rollup_rows)}/{suite_definition['request_count']} failures={len(failures)}"
    )
    return 0 if not failures else 1


def percentile(values: list[int], p: float) -> int:
    index = int(round((p / 100.0) * (len(values) - 1)))
    return values[max(0, min(len(values) - 1, index))]


def main() -> int:
    args = parse_args()
    return build_suite(args.suite_id, resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
