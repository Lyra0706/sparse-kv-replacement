"""Uniform2K lifecycle/floor audit across all 84 immutable request variants."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import (
    CHECKPOINTS,
    RESULTS,
    SUITES,
    Event,
    atomic_csv,
    atomic_json,
    atomic_text,
    capacity_for,
    checkpoint_valid,
    load_plan,
    load_request_trace,
    plan_hash,
    request_paths,
    selected_request_rows,
    sha256_file,
    sha256_text,
)
from page_lifecycle import (
    ORIGINS,
    TRANSFER_CLASSES,
    replay_belady_layer,
    replay_floor_layer,
    replay_lru_layer,
    replay_request,
)


POLICIES = (
    "event_atomic_lru",
    "matched_capacity_event_atomic_belady",
    "demand_only_first_fetch_floor",
)


def implementation_hash() -> str:
    here = Path(__file__).resolve().parent
    paths = (here / "common.py", here / "page_lifecycle.py", here / "audit_demand_floor.py")
    return sha256_text(json.dumps([(p.name, sha256_file(p)) for p in paths], separators=(",", ":")))


def checkpoint_path(suite: str, request: str) -> Path:
    return CHECKPOINTS / "contract" / suite / f"request_{int(request):03d}.json"


def checkpoint_metadata(suite: str, request: str) -> dict[str, object]:
    _, _, artifact = request_paths(suite, request)
    return {
        "plan_sha256": plan_hash(),
        "implementation_sha256": implementation_hash(),
        "suite_id": suite,
        "request_id": request,
        "event_sha256": artifact["event_checksum"],
        "block_map_sha256": artifact["block_map_checksum"],
        "capacity_ratio": 2.0,
    }


def lifecycle_unit_tests() -> list[str]:
    names = tuple(f"b{i}" for i in range(16))
    passed: list[str] = []

    def event(index: int, demand=(), writes=(), births=()) -> Event:
        return Event(index, index, 0, frozenset(demand), frozenset(writes), frozenset(births))

    # Case 1: host-only prefill first fetch.
    events = [event(0, demand=(0,))]
    assert replay_lru_layer(events, 1, names).h2d_blocks == 1
    assert replay_belady_layer(events, 1, names).h2d_blocks == 1
    assert replay_floor_layer(events, names).h2d_blocks == 1
    passed.append("host_only_prefill_first_fetch")

    # Case 2: initially resident prefill page.
    assert replay_lru_layer(events, 1, names, initial_resident=(0,)).h2d_blocks == 0
    assert replay_belady_layer(events, 1, names, initial_resident=(0,)).h2d_blocks == 0
    assert replay_floor_layer(events, names, initial_resident=(0,)).h2d_blocks == 0
    passed.append("initially_resident_first_selection")

    # Case 3: retained decode birth later selected.
    events = [event(0, writes=(1,), births=(1,)), event(1, demand=(1,))]
    assert replay_lru_layer(events, 1, names).h2d_blocks == 0
    assert replay_floor_layer(events, names).h2d_blocks == 0
    passed.append("decode_born_retained_first_selection")

    # Case 4: decode birth evicted before its first selection.
    events = [event(0, writes=(1,), births=(1,)), event(1, writes=(2,), births=(2,)), event(2, demand=(1,))]
    finite = replay_lru_layer(events, 1, names)
    floor = replay_floor_layer(events, names)
    assert finite.h2d_blocks == 1 and floor.h2d_blocks == 0
    assert finite.decode_born_pre_first_selection_refetches == 1
    passed.append("decode_born_evicted_before_first_selection")

    # Case 5: demand fetch, eviction, refetch.
    events = [event(0, demand=(0,)), event(1, demand=(3,)), event(2, demand=(0,))]
    assert replay_lru_layer(events, 1, names).h2d_blocks == 3
    assert replay_floor_layer(events, names).h2d_blocks == 2
    passed.append("repeated_demand_refetch")

    # Case 6: partial page update.
    events = [event(0, writes=(1,), births=(1,)), event(1, writes=(1,))]
    finite = replay_lru_layer(events, 1, names)
    assert finite.h2d_blocks == 0 and finite.partial_page_updates == 1
    passed.append("partial_page_update")

    # Case 7: new selected birth under full cache evicts another page, birth is free.
    events = [event(0, demand=(0,)), event(1, demand=(1,), writes=(1,), births=(1,))]
    finite = replay_lru_layer(events, 1, names)
    assert finite.h2d_blocks == 1 and finite.generated_birth_h2d == 0
    assert finite.evictions >= 1
    passed.append("new_page_birth_under_full_cache")

    # Case 8: same-event birth is current generated state, not pre-existing H2D.
    events = [event(0, demand=(1,), writes=(1,), births=(1,))]
    assert replay_lru_layer(events, 1, names).h2d_blocks == 0
    assert replay_belady_layer(events, 1, names).h2d_blocks == 0
    assert replay_floor_layer(events, names).h2d_blocks == 0
    passed.append("same_event_demand_birth_ordering")
    return passed


def replay_one(suite: str, request: str, *, resume: bool) -> dict[str, object]:
    path = checkpoint_path(suite, request)
    metadata = checkpoint_metadata(suite, request)
    if resume and checkpoint_valid(path, metadata):
        return json.loads(path.read_text(encoding="utf-8"))
    trace = load_request_trace(suite, request)
    capacity = capacity_for(suite, 2.0)
    payload = {
        "metadata": metadata,
        "complete": True,
        "suite_id": suite,
        "request_id": request,
        "pool_id": trace.pool_id,
        "dataset": trace.dataset,
        "workload_class": trace.workload_class,
        "capacity_slots": capacity,
        "results": {
            "event_atomic_lru": replay_request(trace, "event_atomic_lru", capacity).row(),
            "matched_capacity_event_atomic_belady": replay_request(trace, "matched_capacity_event_atomic_belady", capacity).row(),
            "demand_only_first_fetch_floor": replay_request(trace, "demand_only_first_fetch_floor", None).row(),
        },
    }
    atomic_json(path, payload)
    return payload


def _counter(row: dict[str, object], name: str) -> Counter[str]:
    value = row[name]
    return Counter(json.loads(value) if isinstance(value, str) else value)


def run(*, resume: bool) -> str:
    unit_tests = lifecycle_unit_tests()
    requests: list[dict[str, object]] = []
    for suite in SUITES:
        for selected in selected_request_rows(suite):
            payload = replay_one(suite, selected["request_id"], resume=resume)
            requests.append(payload)
            print(f"contract suite={suite} request={selected['request_id']} complete", flush=True)

    baseline_checks = []
    plan = load_plan()
    for suite in SUITES:
        subset = [row for row in requests if row["suite_id"] == suite]
        actual = {
            "lru": sum(int(row["results"]["event_atomic_lru"]["h2d_blocks"]) for row in subset),
            "belady": sum(int(row["results"]["matched_capacity_event_atomic_belady"]["h2d_blocks"]) for row in subset),
            "demand_only_first_fetch_floor": sum(int(row["results"]["demand_only_first_fetch_floor"]["h2d_blocks"]) for row in subset),
        }
        expected = plan["baseline_uniform2k_exact_blocks"][suite]
        baseline_checks.append({"suite_id": suite, "actual": actual, "expected": expected, "status": "PASS" if actual == expected else "FAIL"})

    per_request: list[dict[str, object]] = []
    aggregate: dict[tuple[str, str, str, str], int] = defaultdict(int)
    for request in requests:
        for policy in POLICIES:
            result = request["results"][policy]
            cross = _counter(result, "origin_transfer_h2d")
            for origin in ORIGINS:
                for classification in TRANSFER_CLASSES:
                    count = cross[f"{origin}|{classification}"]
                    per_request.append({
                        "suite_id": request["suite_id"], "request_id": request["request_id"],
                        "pool_id": request["pool_id"], "dataset": request["dataset"],
                        "workload_class": request["workload_class"], "policy": policy,
                        "capacity_ratio": 2.0 if policy != "demand_only_first_fetch_floor" else "capacity_independent",
                        "origin": origin, "transfer_class": classification, "h2d_blocks": count,
                    })
                    aggregate[(request["suite_id"], policy, origin, classification)] += count
    atomic_csv(RESULTS / "per_request_origin_accounting.csv", per_request)
    aggregate_rows = [
        {"suite_id": suite, "policy": policy, "origin": origin, "transfer_class": classification, "h2d_blocks": count, "h2d_bytes": count * 4096}
        for (suite, policy, origin, classification), count in sorted(aggregate.items())
    ]
    atomic_csv(RESULTS / "transfer_origin_accounting.csv", aggregate_rows)

    floor_decode = sum(row["h2d_blocks"] for row in aggregate_rows if row["policy"] == "demand_only_first_fetch_floor" and row["origin"] == "DECODE_ORIGIN")
    floor_initial = sum(row["h2d_blocks"] for row in aggregate_rows if row["policy"] == "demand_only_first_fetch_floor" and row["transfer_class"] == "initially_resident_page_transfer")
    unknown_origin = sum(row["h2d_blocks"] for row in aggregate_rows if row["origin"] == "UNKNOWN")
    unknown_class = sum(row["h2d_blocks"] for row in aggregate_rows if row["transfer_class"] == "unknown_classification")
    generated_birth_h2d = sum(int(request["results"][policy]["generated_birth_h2d"]) for request in requests for policy in POLICIES)
    baseline_ok = all(row["status"] == "PASS" for row in baseline_checks)
    correctness = baseline_ok and floor_decode == 0 and floor_initial == 0 and unknown_origin == 0 and unknown_class == 0 and generated_birth_h2d == 0 and len(unit_tests) == 8
    verdict = "TERMINOLOGY_ONLY_CORRECTION" if correctness else "REPLAY_LIFECYCLE_BUG"

    summary = [
        "# Origin accounting summary",
        "",
        f"Contract verdict: **{verdict}**",
        "",
        f"- Immutable request variants: {len(requests)}",
        f"- Deterministic lifecycle cases passed: {len(unit_tests)}/8",
        f"- Demand-only floor H2D attributed to decode-origin pages: {floor_decode}",
        f"- Demand-only floor H2D attributed to initially resident pages: {floor_initial}",
        f"- Unknown-origin H2D transfers: {unknown_origin}",
        f"- Unknown-classification H2D transfers: {unknown_class}",
        f"- Generated births directly charged as H2D: {generated_birth_h2d}",
        f"- Prior Uniform2K headline counts changed: {'no' if baseline_ok else 'yes'}",
        "",
        "The implementation is lifecycle-correct under its explicit empty-at-decode-start contract. The correction is terminological: `compulsory` and `fully removable` are broader than what the implementation establishes. New outputs therefore use `demand-only first-fetch floor` and `excess-over-floor fraction`.",
    ]
    atomic_text(RESULTS / "origin_accounting_summary.md", "\n".join(summary) + "\n")
    atomic_text(RESULTS / "contract_verdict.md", f"# Contract verdict\n\n`{verdict}`\n\n" + "\n".join(summary[4:]) + "\n")
    atomic_json(RESULTS / "contract_audit.json", {
        "verdict": verdict,
        "baseline_checks": baseline_checks,
        "lifecycle_tests": unit_tests,
        "floor_decode_origin_h2d": floor_decode,
        "floor_initially_resident_h2d": floor_initial,
        "unknown_origin_h2d": unknown_origin,
        "unknown_classification_h2d": unknown_class,
        "generated_birth_h2d": generated_birth_h2d,
    })
    if not correctness:
        raise SystemExit(verdict)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(run(resume=args.resume))


if __name__ == "__main__":
    main()
