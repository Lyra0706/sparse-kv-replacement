"""Exhaustive tiny-trace oracle for event-atomic unified-cache semantics."""

from __future__ import annotations

import itertools
import json
import random
from functools import lru_cache
from typing import FrozenSet, Iterable, Sequence

from common import RESULTS, SUITES, Event, atomic_text, load_request_trace, selected_request_rows
from page_lifecycle import replay_belady_layer


def _states(candidates: set[int], mandatory: set[int], capacity: int) -> Iterable[FrozenSet[int]]:
    if len(mandatory) > capacity:
        return
    optional = sorted(candidates - mandatory)
    for size in range(min(len(optional), capacity - len(mandatory)) + 1):
        for choice in itertools.combinations(optional, size):
            yield frozenset(mandatory | set(choice))


def exhaustive_belady_h2d(events: Sequence[Event], capacity: int, initial_resident: Iterable[int] = ()) -> int:
    @lru_cache(None)
    def dp(index: int, resident: FrozenSet[int]) -> int:
        if index == len(events):
            return 0
        event = events[index]
        demand, writes, births = set(event.demand), set(event.writes), set(event.births)
        if len(demand) > capacity or len(writes) > capacity:
            return 10**9
        cost = len((demand - set(resident)) - births)
        candidates = set(resident) | demand | writes
        return cost + min(dp(index + 1, state) for state in _states(candidates, writes, capacity))

    return dp(0, frozenset(initial_resident))


def event(index: int, demand=(), writes=(), births=()) -> Event:
    return Event(index, index, 0, frozenset(demand), frozenset(writes), frozenset(births))


def deterministic_cases() -> list[tuple[str, list[Event], int, tuple[int, ...]]]:
    return [
        ("simultaneous_demand_set", [event(0, (0, 1)), event(1, (1,)), event(2, (2,)), event(3, (0,))], 2, ()),
        ("protected_current_event_pages", [event(0, (0, 1)), event(1, (2, 3)), event(2, (0, 1))], 2, ()),
        ("generated_birth", [event(0, (), (0,), (0,)), event(1, (0,)), event(2, (1,))], 1, ()),
        ("partial_page_update", [event(0, (), (0,), (0,)), event(1, (0,), (0,), ()), event(2, (1,))], 1, ()),
        ("initially_resident", [event(0, (0,)), event(1, (1,)), event(2, (0,))], 1, (0,)),
        ("decode_born_eviction", [event(0, (), (0,), (0,)), event(1, (), (1,), (1,)), event(2, (0,))], 1, ()),
        ("capacity_tie", [event(0, (0, 1)), event(1, (2,)), event(2, (0, 1))], 2, ()),
        ("repeated_future_use", [event(0, (0, 1)), event(1, (2,)), event(2, (0,)), event(3, (2,)), event(4, (1,))], 2, ()),
    ]


def audit_population_write_demand_invariant() -> tuple[int, int, int]:
    event_count = 0
    write_violations = 0
    birth_violations = 0
    for suite in SUITES:
        for request in selected_request_rows(suite):
            trace = load_request_trace(suite, request["request_id"])
            for events in trace.events_by_layer.values():
                for item in events:
                    event_count += 1
                    write_violations += int(not item.writes.issubset(item.demand))
                    birth_violations += int(not item.births.issubset(item.demand))
    return event_count, write_violations, birth_violations


def run_exactness() -> dict[str, object]:
    names = tuple(f"block_{index:02d}" for index in range(12))
    results = []
    for label, events, capacity, initial in deterministic_cases():
        scalable = replay_belady_layer(events, capacity, names, initial_resident=initial).h2d_blocks
        exhaustive = exhaustive_belady_h2d(events, capacity, initial)
        results.append({"case": label, "capacity": capacity, "scalable": scalable, "exhaustive": exhaustive, "status": "PASS" if scalable == exhaustive else "FAIL"})
    rng = random.Random(77007)
    random_cases = 200
    for case in range(random_cases):
        capacity = rng.randint(1, 3)
        blocks = list(range(rng.randint(capacity, 5)))
        decode_count = rng.randint(0, min(2, len(blocks)))
        not_yet_born = set(blocks[-decode_count:]) if decode_count else set()
        available = set(blocks) - not_yet_born
        initial = tuple(rng.sample(sorted(available), rng.randint(0, min(capacity, len(available)))))
        events = []
        for index in range(rng.randint(2, 6)):
            writes: set[int] = set()
            births: set[int] = set()
            if not_yet_born and rng.random() < 0.35:
                block = rng.choice(sorted(not_yet_born))
                not_yet_born.remove(block)
                available.add(block)
                writes.add(block)
                births.add(block)
            demand_candidates = sorted(available - births)
            demand = set(rng.sample(
                demand_candidates,
                rng.randint(0, min(capacity - len(births), len(demand_candidates))),
            ))
            demand.update(births)
            if demand and not births and rng.random() < 0.35:
                writes.add(rng.choice(sorted(demand)))
            events.append(event(index, demand, writes, births))
        scalable = replay_belady_layer(events, capacity, names, initial_resident=initial).h2d_blocks
        exhaustive = exhaustive_belady_h2d(events, capacity, initial)
        if scalable != exhaustive:
            results.append({
                "case": f"random_{case}", "capacity": capacity, "scalable": scalable,
                "exhaustive": exhaustive, "status": "FAIL", "initial": list(initial),
                "events": [
                    {"demand": sorted(item.demand), "writes": sorted(item.writes), "births": sorted(item.births)}
                    for item in events
                ],
            })
            break
    event_count, write_violations, birth_violations = audit_population_write_demand_invariant()
    failures = [row for row in results if row["status"] == "FAIL"]
    if write_violations or birth_violations:
        failures.append({
            "case": "immutable_population_invariant",
            "status": "FAIL",
            "write_not_demand_events": write_violations,
            "birth_not_demand_events": birth_violations,
        })
    status = "PASS" if not failures else "FAIL"
    lines = [
        "# Belady exactness audit",
        "",
        f"Status: **{status}**",
        "",
        "The scalable earliest-next-use unified-set policy was compared with exhaustive dynamic programming over every legal post-event resident set. The state enumeration uses the same event-start miss charge, same-event birth exclusion, mandatory generated-write residency, finite capacity, and optional initial resident set.",
        "",
        f"- Named deterministic cases: {len(deterministic_cases())}",
        f"- Deterministic pseudo-random tiny traces: {random_cases if not failures else 'stopped on failure'}",
        f"- Immutable events audited for the legal `writes ⊆ demand` contract: {event_count}",
        f"- Immutable `writes ⊄ demand` violations: {write_violations}",
        f"- Immutable `births ⊄ demand` violations: {birth_violations}",
        f"- Failures: {len(failures)}",
        "",
        "Named coverage: simultaneous demand sets, current-event demand atomicity/protection, generated births, partial updates, initially resident pages, decode-born pages, capacity ties, and repeated future use.",
        "",
        "Exactness is scoped to the audited immutable event-builder contract: every generated write is part of the same event's selected demand set. Earliest-next-demand retention is not asserted for a different model that permits a future zero-cost write without same-event demand; such an out-of-contract event can change the optimal eviction decision.",
        "",
        "| Case | Capacity | Scalable H2D | Exhaustive H2D | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in results[: len(deterministic_cases())]:
        lines.append(f"| {row['case']} | {row['capacity']} | {row['scalable']} | {row['exhaustive']} | {row['status']} |")
    if failures:
        lines += ["", "Failures:", ""] + [f"- `{row}`" for row in failures]
    atomic_text(RESULTS / "belady_exactness_audit.md", "\n".join(lines) + "\n")
    if failures:
        raise SystemExit("REPLAY_OR_ORACLE_INTEGRITY_FAILURE")
    return {
        "status": status,
        "named_cases": len(deterministic_cases()),
        "random_cases": random_cases,
        "immutable_events": event_count,
        "write_not_demand_events": write_violations,
        "birth_not_demand_events": birth_violations,
        "failures": 0,
    }


if __name__ == "__main__":
    print(json.dumps(run_exactness(), sort_keys=True))
