"""Exact scale-suite LRU curves and stronger uniform baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRIOR_EVENTS = REPO / "analysis" / "promotion_regret_characterization"
PRIOR_DOMAINS = REPO / "analysis" / "hbm_capacity_allocation_characterization"
sys.path.insert(0, str(PRIOR_EVENTS))
sys.path.insert(0, str(PRIOR_DOMAINS))
from event_cache import read_event_cache  # noqa: E402
from capacity_domains import group_events_by_domain, replay_domain  # noqa: E402

from profile_families import (  # noqa: E402
    BLOCK_BYTES,
    CHECKPOINTS,
    PLAN_HASH,
    RESULTS,
    Profile,
    SuiteSpec,
    atomic_write_csv,
    atomic_write_json,
    checksum,
    experiment4a_transferred_profile,
    read_csv,
    suite_spec,
    uniform_profile,
)


EVENT_CACHES = HERE / "event_caches"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--end-steps", default="63,127")
    parser.add_argument("--request-range", default=None, help="Optional zero-based half-open range START:END")
    return parser.parse_args()


def load_suite_events(
    suite_id: str,
    request_ids: set[str] | None = None,
) -> tuple[list[Any], list[dict[str, str]], dict[str, dict[str, str]]]:
    root = EVENT_CACHES / suite_id
    rollup = read_csv(root / "event_cache_rollup.csv")
    if request_ids is not None:
        rollup = [row for row in rollup if str(row["request_id"]) in request_ids]
    events: list[Any] = []
    for row in sorted(rollup, key=lambda item: int(item["request_id"])):
        events.extend(read_event_cache(Path(row["cache_dir"])))
    metadata = {str(row["request_id"]): row for row in rollup}
    return events, rollup, metadata


def domain_checksum(events: Sequence[Any]) -> str:
    return checksum([
        {
            "event_id": event.event_id,
            "demand": list(event.demand_blocks),
            "writes": list(event.write_blocks),
            "births": list(event.new_page_birth_blocks),
            "block_bytes": event.block_bytes,
        }
        for event in events
    ])


def curve_capacities(spec: SuiteSpec) -> tuple[int, ...]:
    values = set(spec.capacity_choices)
    if spec.model_key == "model_b":
        values.update(experiment4a_transferred_profile(spec).capacities.values())
    return tuple(sorted(values))


def build_curves(
    suite_id: str,
    *,
    end_steps: Sequence[int] = (63, 127),
    resume: bool = True,
    progress: bool = True,
    request_ids: set[str] | None = None,
    output_suffix: str = "",
) -> tuple[dict[tuple[str, int, int, int], int], list[dict[str, Any]]]:
    spec = suite_spec(suite_id)
    events, rollup, metadata = load_suite_events(suite_id, request_ids=request_ids)
    if not rollup:
        raise ValueError(f"no event-cache requests selected for {suite_id}")
    grouped = group_events_by_domain(events)
    rows: list[dict[str, Any]] = []
    lookup: dict[tuple[str, int, int, int], int] = {}
    domains = sorted(grouped)
    total = len(domains) * len(curve_capacities(spec)) * len(tuple(end_steps))
    completed = 0
    replayed = 0
    resumed = 0
    for domain_id in domains:
        domain_events = grouped[domain_id]
        first = domain_events[0]
        request_id = str(first.request_id)
        layer_id = int(first.layer_id)
        event_sha = domain_checksum(domain_events)
        capacities = curve_capacities(spec)
        expected_keys = {
            (int(capacity), int(end_step))
            for capacity in capacities
            for end_step in end_steps
        }
        path = (
            CHECKPOINTS / "curves_v2" / suite_id / f"r{int(request_id):03d}" /
            f"l{layer_id:03d}_all.json"
        )
        payload: dict[str, Any] | None = None
        if resume and path.exists():
            try:
                candidate = json.loads(path.read_text(encoding="utf-8"))
                entries = list(candidate.get("entries", []))
                observed_keys = {
                    (int(entry["capacity"]), int(entry["end_step"]))
                    for entry in entries
                }
                if (
                    candidate.get("status") == "COMPLETE_VALID"
                    and int(candidate.get("schema_version", -1)) == 2
                    and candidate.get("experiment_plan_sha256") == PLAN_HASH
                    and candidate.get("suite_id") == suite_id
                    and candidate.get("domain_event_checksum") == event_sha
                    and str(candidate.get("request_id")) == request_id
                    and int(candidate.get("layer_id", -1)) == layer_id
                    and observed_keys == expected_keys
                    and all(
                        entry.get("metrics_checksum") == checksum(entry["metrics"])
                        for entry in entries
                    )
                ):
                    payload = candidate
            except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
                payload = None
        if payload is None:
            entries = []
            for capacity in capacities:
                for end_step in end_steps:
                    metrics, _ = replay_domain(domain_events, capacity, end_step=int(end_step))
                    metrics_row = metrics.as_row()
                    entries.append({
                        "capacity": capacity,
                        "end_step": int(end_step),
                        "metrics": metrics_row,
                        "metrics_checksum": checksum(metrics_row),
                    })
            payload = {
                "status": "COMPLETE_VALID",
                "schema_version": 2,
                "experiment_plan_sha256": PLAN_HASH,
                "suite_id": suite_id,
                "domain_event_checksum": event_sha,
                "request_id": request_id,
                "layer_id": layer_id,
                "entries": entries,
            }
            atomic_write_json(path, payload)
            replayed += len(entries)
        else:
            entries = list(payload["entries"])
            resumed += len(entries)
        for entry in sorted(entries, key=lambda item: (int(item["capacity"]), int(item["end_step"]))):
            capacity = int(entry["capacity"])
            end_step = int(entry["end_step"])
            metrics_row = dict(entry["metrics"])
            h2d = int(metrics_row["h2d_blocks"])
            key = (request_id, layer_id, capacity, int(end_step))
            lookup[key] = h2d
            rows.append({
                "suite_id": suite_id,
                "request_id": request_id,
                "pool_id": metadata[request_id]["pool_id"],
                "workload_class": metadata[request_id]["workload_class"],
                "layer_id": layer_id,
                "capacity_slots": capacity,
                "capacity_bytes": capacity * spec.block_bytes,
                "end_step": int(end_step),
                "h2d_blocks": h2d,
                "h2d_bytes": h2d * spec.block_bytes,
                "demand_blocks": int(metrics_row["demand_blocks"]),
                "occupancy_peak": int(metrics_row["occupancy_peak"]),
                "legal_selector_bound_slots": spec.k_bound,
                "assignment_uses_request_future": 0,
                "curve_use": "training_or_post_freeze_evaluation_only",
                "domain_event_checksum": event_sha,
            })
            completed += 1
        if progress and completed and completed % max(1, len(curve_capacities(spec)) * len(tuple(end_steps)) * len(spec.sparse_layers)) == 0:
            print(f"curve_progress suite={suite_id} {completed}/{total} replayed={replayed} resumed={resumed}", flush=True)
    atomic_write_csv(RESULTS / f"domain_curves_{suite_id}{output_suffix}.csv", rows)
    return lookup, rows


def load_curve_lookup(suite_id: str) -> dict[tuple[str, int, int, int], int]:
    rows = read_csv(RESULTS / f"domain_curves_{suite_id}.csv")
    return {
        (str(row["request_id"]), int(row["layer_id"]), int(row["capacity_slots"]), int(row["end_step"])):
        int(row["h2d_blocks"])
        for row in rows
    }


def evaluate_allocations(
    spec: SuiteSpec,
    traffic_lookup: Mapping[tuple[str, int, int, int], int],
    request_ids: Sequence[str],
    capacities_by_request: Mapping[str, Mapping[int, int]],
    *,
    end_step: int = 127,
) -> dict[str, Any]:
    per_request: dict[str, dict[str, int]] = {}
    total_h2d = 0
    total_slots = 0
    for request_id in request_ids:
        allocation = capacities_by_request[request_id]
        h2d = sum(
            int(traffic_lookup[(request_id, layer, int(allocation[layer]), end_step)])
            for layer in spec.sparse_layers
        )
        slots = sum(int(allocation[layer]) for layer in spec.sparse_layers)
        per_request[request_id] = {
            "h2d_blocks": h2d,
            "h2d_bytes": h2d * spec.block_bytes,
            "slots": slots,
            "hbm_bytes": slots * spec.block_bytes,
        }
        total_h2d += h2d
        total_slots += slots
    return {
        "h2d_blocks": total_h2d,
        "h2d_bytes": total_h2d * spec.block_bytes,
        "slots": total_slots,
        "hbm_bytes": total_slots * spec.block_bytes,
        "per_request": per_request,
    }


def evaluate_profile(
    spec: SuiteSpec,
    traffic_lookup: Mapping[tuple[str, int, int, int], int],
    request_ids: Sequence[str],
    profile: Profile,
    *,
    end_step: int = 127,
) -> dict[str, Any]:
    allocation = profile.capacities_for_request()
    return evaluate_allocations(
        spec,
        traffic_lookup,
        request_ids,
        {request_id: allocation for request_id in request_ids},
        end_step=end_step,
    )


def uniform_metrics(
    spec: SuiteSpec,
    traffic_lookup: Mapping[tuple[str, int, int, int], int],
    request_ids: Sequence[str],
    name: str,
    *,
    capacity: int | None = None,
    end_step: int = 127,
) -> dict[str, Any]:
    return evaluate_profile(
        spec,
        traffic_lookup,
        request_ids,
        uniform_profile(spec, name, capacity=capacity),
        end_step=end_step,
    )


def tune_uniform(
    spec: SuiteSpec,
    traffic_lookup: Mapping[tuple[str, int, int, int], int],
    training_requests: Sequence[str],
    allowance: float,
    *,
    end_step: int = 127,
) -> dict[str, Any]:
    baseline = uniform_metrics(spec, traffic_lookup, training_requests, "Uniform2K", end_step=end_step)
    limit = math.floor(int(baseline["h2d_blocks"]) * (1.0 + allowance))
    candidates: list[dict[str, Any]] = []
    for capacity in spec.capacity_choices:
        multiplier = capacity / spec.k_bound
        metrics = uniform_metrics(
            spec,
            traffic_lookup,
            training_requests,
            "TunedUniform",
            capacity=capacity,
            end_step=end_step,
        )
        candidates.append({
            "capacity": capacity,
            "multiplier": multiplier,
            "training_h2d_blocks": int(metrics["h2d_blocks"]),
            "training_slots": int(metrics["slots"]),
            "feasible": int(metrics["h2d_blocks"]) <= limit,
        })
    feasible = [row for row in candidates if row["feasible"]]
    if not feasible:
        raise ValueError("no TunedUniform candidate satisfies the frozen allowance")
    selected = min(feasible, key=lambda row: (row["capacity"], row["training_h2d_blocks"], row["multiplier"]))
    return {
        "allowance": allowance,
        "training_requests": tuple(training_requests),
        "reference": "Uniform2K",
        "traffic_limit_blocks": limit,
        "selected_capacity": int(selected["capacity"]),
        "selected_multiplier": float(selected["multiplier"]),
        "selection_uses_test": 0,
        "candidates": candidates,
        "selection_checksum": checksum({
            "suite": spec.suite_id,
            "requests": tuple(training_requests),
            "allowance": allowance,
            "selected": selected,
        }),
    }


def baseline_rows(
    spec: SuiteSpec,
    traffic_lookup: Mapping[tuple[str, int, int, int], int],
    request_ids: Sequence[str],
    *,
    scope: str,
    end_step: int = 127,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in ("Uniform1K", "Uniform1.5K", "Uniform2K", "Uniform3K", "Uniform4K"):
        capacity = spec.uniform_capacities[name]
        metrics = uniform_metrics(spec, traffic_lookup, request_ids, name, end_step=end_step)
        rows.append({
            "suite_id": spec.suite_id,
            "scope": scope,
            "end_step": end_step,
            "baseline": name,
            "capacity_multiplier": capacity / spec.k_bound,
            "capacity_slots_per_layer": capacity,
            "slots": metrics["slots"],
            "hbm_bytes": metrics["hbm_bytes"],
            "h2d_blocks": metrics["h2d_blocks"],
            "h2d_bytes": metrics["h2d_bytes"],
            "request_count": len(request_ids),
            "selection_uses_test": 0,
        })
    return rows


def main() -> int:
    args = parse_args()
    end_steps = tuple(int(value) for value in args.end_steps.split(",") if value.strip())
    request_ids: set[str] | None = None
    output_suffix = ""
    if args.request_range:
        start_text, end_text = args.request_range.split(":", 1)
        start, end = int(start_text), int(end_text)
        if start < 0 or end <= start:
            raise ValueError("request range must be a non-empty zero-based half-open interval")
        request_ids = {str(value) for value in range(start, end)}
        output_suffix = f"_part_{start:03d}_{end:03d}"
    build_curves(
        args.suite_id,
        end_steps=end_steps,
        resume=args.resume,
        request_ids=request_ids,
        output_suffix=output_suffix,
    )
    status = "COMPLETE_VALID_SHARD" if args.request_range else "COMPLETE_VALID"
    print(f"uniform_curve_status={status} suite={args.suite_id} request_range={args.request_range or 'all'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
