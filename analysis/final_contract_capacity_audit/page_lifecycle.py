"""Lifecycle-aware event-atomic LRU, Belady, and infinite-retention replay."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping, Sequence

from common import (
    BLOCK_BYTES,
    RESULTS,
    ROOT,
    Event,
    RequestTrace,
    atomic_csv,
    atomic_json,
    atomic_text,
    load_plan,
    read_csv,
    selected_request_rows,
)


TRANSFER_CLASSES = (
    "host_only_prefill_first_fetch",
    "decode_born_evicted_before_first_selected_demand",
    "refetch_after_previous_demand_fetch",
    "refetch_after_previous_selected_hit_or_residency",
    "initially_resident_page_transfer",
    "unknown_classification",
)
ORIGINS = ("PREFILL_ORIGIN", "DECODE_ORIGIN", "UNKNOWN")


@dataclass
class ReplayResult:
    policy: str
    capacity_slots: int | None
    events: int = 0
    demand_blocks: int = 0
    demand_hits: int = 0
    demand_misses: int = 0
    h2d_blocks: int = 0
    h2d_bytes: int = 0
    occupancy_sum: int = 0
    occupancy_mean: float = 0.0
    occupancy_peak: int = 0
    evictions: int = 0
    generated_write_evictions: int = 0
    first_fetches: int = 0
    demand_refetches: int = 0
    decode_born_pre_first_selection_refetches: int = 0
    generated_births: int = 0
    generated_birth_h2d: int = 0
    partial_page_updates: int = 0
    origin_h2d: Counter[str] = field(default_factory=Counter)
    transfer_classes: Counter[str] = field(default_factory=Counter)
    origin_transfer_h2d: Counter[str] = field(default_factory=Counter)

    def finish(self) -> "ReplayResult":
        self.h2d_bytes = self.h2d_blocks * BLOCK_BYTES
        self.occupancy_mean = self.occupancy_sum / self.events if self.events else 0.0
        return self

    def row(self) -> dict[str, object]:
        row = asdict(self)
        row["origin_h2d"] = json.dumps(dict(sorted(self.origin_h2d.items())), sort_keys=True)
        row["transfer_classes"] = json.dumps(dict(sorted(self.transfer_classes.items())), sort_keys=True)
        row["origin_transfer_h2d"] = json.dumps(dict(sorted(self.origin_transfer_h2d.items())), sort_keys=True)
        return row


def birth_universe(events: Sequence[Event]) -> set[int]:
    return set().union(*(set(event.births) for event in events)) if events else set()


def origin_of(block: int, births_all: set[int], known_blocks: set[int]) -> str:
    if block in births_all:
        return "DECODE_ORIGIN"
    if block in known_blocks:
        return "PREFILL_ORIGIN"
    return "UNKNOWN"


def _classify_transfer(
    block: int,
    *,
    origin: str,
    initial: set[int],
    selected_before: set[int],
    fetched_before: set[int],
) -> str:
    if block in initial:
        return "initially_resident_page_transfer"
    if origin == "DECODE_ORIGIN" and block not in selected_before:
        return "decode_born_evicted_before_first_selected_demand"
    if block in fetched_before:
        return "refetch_after_previous_demand_fetch"
    if block in selected_before:
        return "refetch_after_previous_selected_hit_or_residency"
    if origin == "PREFILL_ORIGIN":
        return "host_only_prefill_first_fetch"
    return "unknown_classification"


def _record_charged(
    result: ReplayResult,
    charged: Iterable[int],
    *,
    births_all: set[int],
    known_blocks: set[int],
    initial: set[int],
    selected_before: set[int],
    fetched_before: set[int],
) -> None:
    charged_set = set(charged)
    for block in charged_set:
        origin = origin_of(block, births_all, known_blocks)
        classification = _classify_transfer(
            block,
            origin=origin,
            initial=initial,
            selected_before=selected_before,
            fetched_before=fetched_before,
        )
        result.origin_h2d[origin] += 1
        result.transfer_classes[classification] += 1
        result.origin_transfer_h2d[f"{origin}|{classification}"] += 1
    result.h2d_blocks += len(charged_set)
    result.first_fetches += result.transfer_classes.total() * 0  # explicit no-op; assigned after replay


def _normalize_lru(resident: set[int], order: list[int]) -> list[int]:
    seen: set[int] = set()
    output: list[int] = []
    for block in order:
        if block in resident and block not in seen:
            output.append(block)
            seen.add(block)
    for block in sorted(resident):
        if block not in seen:
            output.append(block)
    return output


def _evict_lru(
    resident: set[int], order: list[int], capacity: int, protected: set[int]
) -> tuple[list[int], list[int]]:
    order = _normalize_lru(resident, order)
    victims: list[int] = []
    while len(resident) > capacity:
        victim = next((item for item in reversed(order) if item in resident and item not in protected), None)
        if victim is None:
            raise ValueError("CAPACITY_CONTRACT_INCONSISTENT")
        resident.remove(victim)
        order.remove(victim)
        victims.append(victim)
    return order, victims


def _touch_lru(
    resident: set[int], order: list[int], groups: Iterable[set[int]], tie_keys: Sequence[tuple[str, str]]
) -> list[int]:
    seen: set[int] = set()
    output: list[int] = []
    for group in groups:
        for block in sorted((item for item in group if item in resident), key=lambda item: tie_keys[item]):
            if block not in seen:
                seen.add(block)
                output.append(block)
    for block in order:
        if block in resident and block not in seen:
            seen.add(block)
            output.append(block)
    for block in sorted(resident):
        if block not in seen:
            output.append(block)
    return output


def replay_lru_layer(
    events: Sequence[Event], capacity: int, block_names: Sequence[str], *, initial_resident: Iterable[int] = (), seed: int = 0
) -> ReplayResult:
    """Replay one ordered request-layer stream with capacity in KV-head pages.

    Callers must supply legal events with births contained in writes and writes
    contained in demand. Demand is charged against event-start residency, with
    same-event births excluded. Demand is protected during installation, then
    writes are protected; ties in recency groups use seeded page-name hashes.
    H2D counts are page fetches, converted to bytes with BLOCK_BYTES downstream.
    """
    if capacity < 0:
        raise ValueError("negative capacity")
    initial = set(initial_resident)
    if len(initial) > capacity:
        raise ValueError("CAPACITY_CONTRACT_INCONSISTENT")
    resident = set(initial)
    order = sorted(initial)
    births_all = birth_universe(events)
    known = set(initial) | set().union(*(set(e.demand) | set(e.writes) for e in events))
    tie_keys = tuple((hashlib.sha256(f"{seed}:{name}".encode("utf-8")).hexdigest(), name) for name in block_names)
    selected_seen: set[int] = set()
    fetched_seen: set[int] = set()
    result = ReplayResult("event_atomic_lru", capacity)
    for event in events:
        demand, writes, births = set(event.demand), set(event.writes), set(event.births)
        if not births.issubset(writes):
            raise AssertionError("birth not included in generated writes")
        if len(demand) > capacity or len(writes) > capacity:
            raise ValueError("CAPACITY_CONTRACT_INCONSISTENT")
        hits = demand & resident
        misses = demand - resident
        charged = misses - births
        result.events += 1
        result.demand_blocks += len(demand)
        result.demand_hits += len(hits)
        result.demand_misses += len(misses)
        result.generated_births += len(births)
        result.generated_birth_h2d += len(charged & births)
        result.partial_page_updates += len(writes - births)
        _record_charged(
            result, charged, births_all=births_all, known_blocks=known, initial=initial,
            selected_before=selected_seen, fetched_before=fetched_seen,
        )
        resident.update(demand)
        order, victims = _evict_lru(resident, order, capacity, demand)
        result.evictions += len(victims)
        resident.update(writes)
        order, victims = _evict_lru(resident, order, capacity, writes)
        result.evictions += len(victims)
        result.generated_write_evictions += len(victims)
        order = _touch_lru(resident, order, (writes, hits, charged), tie_keys)
        if len(resident) > capacity or not writes.issubset(resident):
            raise AssertionError("finite LRU invariant")
        selected_seen.update(demand)
        fetched_seen.update(charged)
        result.occupancy_sum += len(resident)
        result.occupancy_peak = max(result.occupancy_peak, len(resident))
    result.first_fetches = result.transfer_classes["host_only_prefill_first_fetch"]
    result.decode_born_pre_first_selection_refetches = result.transfer_classes["decode_born_evicted_before_first_selected_demand"]
    result.demand_refetches = result.h2d_blocks - result.first_fetches
    return result.finish()


def _retained_by_future(
    candidates: set[int], mandatory: set[int], capacity: int, positions: Mapping[int, Sequence[int]], event_index: int, block_names: Sequence[str], infinity: int
) -> set[int]:
    if len(mandatory) > capacity:
        raise ValueError("CAPACITY_CONTRACT_INCONSISTENT")
    retained = set(mandatory)

    def key(block: int) -> tuple[int, str]:
        uses = positions.get(block, ())
        offset = bisect_right(uses, event_index)
        return (uses[offset] if offset < len(uses) else infinity, block_names[block])

    retained.update(sorted(candidates - mandatory, key=key)[: max(0, capacity - len(retained))])
    return retained


def replay_belady_layer(
    events: Sequence[Event], capacity: int, block_names: Sequence[str], *, initial_resident: Iterable[int] = ()
) -> ReplayResult:
    """Replay with future demand and mandatory writes at the same finite capacity.

    Events must be ordered and satisfy births subset writes subset demand.
    After each event, mandatory writes are retained and remaining slots are
    filled by earliest future demand, with page name breaking ties. This is an
    offline reference whose exactness was checked on the recorded tiny traces.
    """
    initial = set(initial_resident)
    if len(initial) > capacity:
        raise ValueError("CAPACITY_CONTRACT_INCONSISTENT")
    positions: dict[int, list[int]] = {}
    for index, event in enumerate(events):
        for block in event.demand:
            positions.setdefault(block, []).append(index)
    infinity = len(events) + 1
    resident = set(initial)
    births_all = birth_universe(events)
    known = set(initial) | set().union(*(set(e.demand) | set(e.writes) for e in events))
    selected_seen: set[int] = set()
    fetched_seen: set[int] = set()
    result = ReplayResult("matched_capacity_event_atomic_belady", capacity)
    for index, event in enumerate(events):
        demand, writes, births = set(event.demand), set(event.writes), set(event.births)
        if not births.issubset(writes):
            raise AssertionError("birth not included in generated writes")
        if len(demand) > capacity or len(writes) > capacity:
            raise ValueError("CAPACITY_CONTRACT_INCONSISTENT")
        incumbent = set(resident)
        hits = demand & resident
        misses = demand - resident
        charged = misses - births
        result.events += 1
        result.demand_blocks += len(demand)
        result.demand_hits += len(hits)
        result.demand_misses += len(misses)
        result.generated_births += len(births)
        result.generated_birth_h2d += len(charged & births)
        result.partial_page_updates += len(writes - births)
        _record_charged(
            result, charged, births_all=births_all, known_blocks=known, initial=initial,
            selected_before=selected_seen, fetched_before=fetched_seen,
        )
        candidates = resident | demand | writes
        retained = _retained_by_future(candidates, writes, capacity, positions, index, block_names, infinity)
        without_writes = _retained_by_future(resident | demand, set(), capacity, positions, index, block_names, infinity)
        removed_incumbents = incumbent - retained
        result.evictions += len(removed_incumbents)
        result.generated_write_evictions += len((incumbent & without_writes) - retained)
        resident = retained
        if len(resident) > capacity or not writes.issubset(resident):
            raise AssertionError("Belady invariant")
        selected_seen.update(demand)
        fetched_seen.update(charged)
        result.occupancy_sum += len(resident)
        result.occupancy_peak = max(result.occupancy_peak, len(resident))
    result.first_fetches = result.transfer_classes["host_only_prefill_first_fetch"]
    result.decode_born_pre_first_selection_refetches = result.transfer_classes["decode_born_evicted_before_first_selected_demand"]
    result.demand_refetches = result.h2d_blocks - result.first_fetches
    return result.finish()


def replay_floor_layer(
    events: Sequence[Event], block_names: Sequence[str], *, initial_resident: Iterable[int] = ()
) -> ReplayResult:
    """Count demand fetches with infinite retention and free local births.

    The reference retains demanded pages and generated writes without eviction;
    its capacity therefore differs from the finite LRU and Belady replays.
    """
    del block_names
    initial = set(initial_resident)
    resident = set(initial)
    births_all = birth_universe(events)
    known = set(initial) | set().union(*(set(e.demand) | set(e.writes) for e in events))
    selected_seen: set[int] = set()
    fetched_seen: set[int] = set()
    result = ReplayResult("demand_only_first_fetch_floor", None)
    for event in events:
        demand, writes, births = set(event.demand), set(event.writes), set(event.births)
        if not births.issubset(writes):
            raise AssertionError("birth not included in generated writes")
        hits = demand & resident
        misses = demand - resident
        charged = misses - births
        result.events += 1
        result.demand_blocks += len(demand)
        result.demand_hits += len(hits)
        result.demand_misses += len(misses)
        result.generated_births += len(births)
        result.generated_birth_h2d += len(charged & births)
        result.partial_page_updates += len(writes - births)
        _record_charged(
            result, charged, births_all=births_all, known_blocks=known, initial=initial,
            selected_before=selected_seen, fetched_before=fetched_seen,
        )
        resident.update(demand)
        resident.update(writes)
        selected_seen.update(demand)
        fetched_seen.update(charged)
        result.occupancy_sum += len(resident)
        result.occupancy_peak = max(result.occupancy_peak, len(resident))
    result.first_fetches = result.transfer_classes["host_only_prefill_first_fetch"]
    result.decode_born_pre_first_selection_refetches = result.transfer_classes["decode_born_evicted_before_first_selected_demand"]
    result.demand_refetches = result.h2d_blocks - result.first_fetches
    return result.finish()


def merge_results(policy: str, capacity: int | None, rows: Sequence[ReplayResult]) -> ReplayResult:
    output = ReplayResult(policy, capacity)
    for row in rows:
        for name in (
            "events", "demand_blocks", "demand_hits", "demand_misses", "h2d_blocks", "occupancy_sum",
            "evictions", "generated_write_evictions", "first_fetches", "demand_refetches",
            "decode_born_pre_first_selection_refetches", "generated_births", "generated_birth_h2d", "partial_page_updates",
        ):
            setattr(output, name, getattr(output, name) + getattr(row, name))
        output.occupancy_peak = max(output.occupancy_peak, row.occupancy_peak)
        output.origin_h2d.update(row.origin_h2d)
        output.transfer_classes.update(row.transfer_classes)
        output.origin_transfer_h2d.update(row.origin_transfer_h2d)
    return output.finish()


def replay_request(trace: RequestTrace, policy: str, capacity: int | None) -> ReplayResult:
    rows = []
    for events in trace.events_by_layer.values():
        if policy == "event_atomic_lru":
            if capacity is None:
                raise ValueError("finite policy requires capacity")
            rows.append(replay_lru_layer(events, capacity, trace.block_names))
        elif policy == "matched_capacity_event_atomic_belady":
            if capacity is None:
                raise ValueError("finite policy requires capacity")
            rows.append(replay_belady_layer(events, capacity, trace.block_names))
        elif policy == "demand_only_first_fetch_floor":
            rows.append(replay_floor_layer(events, trace.block_names))
        else:
            raise ValueError(policy)
    return merge_results(policy, capacity, rows)


def _suite_layers(suite: str, request_ids: set[str]) -> list[int]:
    rows = read_csv(ROOT / f"analysis/layer_profile_scaleup/results/domain_curves_{suite}.csv")
    return sorted({int(row["layer_id"]) for row in rows if row["request_id"] in request_ids and int(row["end_step"]) == 127})


def write_lifecycle_contract() -> None:
    plan = load_plan()
    range_rows: list[dict[str, object]] = []
    for suite, spec in plan["suites"].items():
        requests = selected_request_rows(suite)
        layers = _suite_layers(suite, {row["request_id"] for row in requests})
        prefill_pages = (int(spec["context_tokens"]) + 15) // 16
        decode_first = int(spec["context_tokens"]) // 16
        decode_last = (int(spec["context_tokens"]) + int(spec["decode_steps"]) - 1) // 16
        for request in requests:
            for layer in layers:
                for kv_head in range(int(spec["kv_heads"])):
                    range_rows.append({
                        "suite_id": suite, "request_id": request["request_id"], "pool_id": request["pool_id"],
                        "layer_id": layer, "kv_head_id": kv_head, "page_index_start": 0,
                        "page_index_end": prefill_pages - 1, "page_count": prefill_pages,
                        "origin": "PREFILL_ORIGIN", "decode_start_residency": "HOST_ONLY",
                        "range_encoding": "inclusive exhaustive logical-page range",
                    })
                    range_rows.append({
                        "suite_id": suite, "request_id": request["request_id"], "pool_id": request["pool_id"],
                        "layer_id": layer, "kv_head_id": kv_head, "page_index_start": decode_first,
                        "page_index_end": decode_last, "page_count": decode_last - decode_first + 1,
                        "origin": "DECODE_ORIGIN", "decode_start_residency": "NOT_YET_BORN",
                        "range_encoding": "inclusive exhaustive logical-page range",
                    })
    atomic_csv(RESULTS / "initial_residency_contract.csv", range_rows)
    state_machine = {
        "domain": "independent request-layer cache",
        "initial_state": {"prefill_origin": "HOST_ONLY", "hbm_resident_pages": 0, "unknown_pages": 0},
        "states": ["NOT_YET_BORN", "HOST_ONLY", "HBM_RESIDENT_AND_HOST_BACKED"],
        "transitions": [
            {"from": "NOT_YET_BORN", "event": "gpu_birth_plus_host_write_through", "to": "HBM_RESIDENT_AND_HOST_BACKED", "h2d": 0},
            {"from": "HOST_ONLY", "event": "legal_demand_fetch", "to": "HBM_RESIDENT_AND_HOST_BACKED", "h2d": 1},
            {"from": "HBM_RESIDENT_AND_HOST_BACKED", "event": "partial_generated_update_plus_host_write_through", "to": "HBM_RESIDENT_AND_HOST_BACKED", "h2d": 0},
            {"from": "HBM_RESIDENT_AND_HOST_BACKED", "event": "finite_capacity_eviction", "to": "HOST_ONLY", "h2d": 0},
            {"from": "HBM_RESIDENT_AND_HOST_BACKED", "event": "infinite_retention", "to": "HBM_RESIDENT_AND_HOST_BACKED", "h2d": 0},
        ],
        "atomic_order": plan["page_contract"]["event_order"],
    }
    atomic_json(RESULTS / "page_state_machine.json", state_machine)
    text = """# Actual page lifecycle contract

The implementation represents an independent cache for each request-layer domain and explicitly initializes every finite replay and the infinite-retention floor with an empty HBM resident set. Consequently, every prefill-origin logical page is `HOST_ONLY` at decode start; there are no initially resident or unknown-residency pages.

Pages first introduced in `new_page_birth_block_int_ids` are `DECODE_ORIGIN`. Their KV is created GPU-locally. The corresponding generated write represents host write-through, costs zero H2D, installs the page in HBM, and protects it during that event. Later partial-page writes update the same HBM page and also cost zero H2D. A finite policy may evict the host-backed page later, after which a selected demand requires H2D; the infinite-retention floor never evicts it.

The event contract freezes event-start residency, classifies the selected set atomically, excludes same-event GPU births from H2D, installs demand state, applies the generated update/birth and host write-through, installs and protects generated writes, performs finite-capacity eviction, and finally updates recency/future-use state. Thus current-event generated state is never charged as pre-existing demand.

`initial_residency_contract.csv` is a range-compressed exhaustive logical-page inventory: every inclusive `(request, layer, KV head, page-index)` range is represented. `NOT_YET_BORN` is used for decode-origin pages that do not exist at decode start; it is not an unknown-residency classification.
"""
    atomic_text(RESULTS / "page_lifecycle_contract.md", text)


if __name__ == "__main__":
    write_lifecycle_contract()
    print("PASS lifecycle contract outputs")
