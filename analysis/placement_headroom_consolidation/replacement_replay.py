"""Exact event-atomic LRU and scalable Belady replay on compact event caches."""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

from load_scaled_artifacts import BLOCK_BYTES, CompactEvent


@dataclass(frozen=True)
class ReplayCounts:
    policy: str
    capacity_slots: int
    events: int
    demand_blocks: int
    demand_hits: int
    demand_misses: int
    h2d_blocks: int
    h2d_bytes: int
    miss_fraction: float
    occupancy_peak: int
    uses_future_information: bool
    offline_only: bool

    def row(self) -> dict[str, object]:
        return asdict(self)


def _normalize_lru(resident: set[int], order: list[int]) -> list[int]:
    seen: set[int] = set()
    normalized: list[int] = []
    for block in order:
        if block in resident and block not in seen:
            seen.add(block)
            normalized.append(block)
    for block in sorted(resident):
        if block not in seen:
            normalized.append(block)
    return normalized


def _evict(resident: set[int], order: list[int], capacity: int, protected: set[int]) -> list[int]:
    order = _normalize_lru(resident, order)
    while len(resident) > capacity:
        victim = next((block for block in reversed(order) if block in resident and block not in protected), None)
        if victim is None:
            break
        resident.remove(victim)
        order.remove(victim)
    return order


def _touch(resident: set[int], order: list[int], groups: Iterable[set[int]], tie_keys: Sequence[tuple[str, str]]) -> list[int]:
    seen: set[int] = set()
    touched: list[int] = []
    for group in groups:
        for block in sorted((x for x in group if x in resident), key=lambda x: tie_keys[x]):
            if block not in seen:
                seen.add(block)
                touched.append(block)
    for block in order:
        if block in resident and block not in seen:
            seen.add(block)
            touched.append(block)
    for block in sorted(resident):
        if block not in seen:
            touched.append(block)
    return touched


def replay_lru(events: Sequence[CompactEvent], capacity: int, block_names: Sequence[str], *, seed: int = 0) -> ReplayCounts:
    tie_keys = tuple((hashlib.sha256(f"{seed}:{name}".encode("utf-8")).hexdigest(), name) for name in block_names)
    resident: set[int] = set()
    order: list[int] = []
    demand_blocks = demand_hits = demand_misses = h2d_blocks = occupancy_peak = 0
    for event in events:
        demand, writes, births = set(event.demand), set(event.writes), set(event.births)
        if len(demand) > capacity or len(writes) > capacity:
            raise ValueError(f"infeasible event-atomic capacity {capacity} at event {event.index}")
        order = _normalize_lru(resident, order)
        hits = demand & resident
        misses = demand - resident
        charged = misses - births
        demand_blocks += len(demand)
        demand_hits += len(hits)
        demand_misses += len(misses)
        h2d_blocks += len(charged)
        resident.update(demand)
        order = _evict(resident, order, capacity, demand)
        resident.update(writes)
        order = _evict(resident, order, capacity, writes)
        order = _touch(resident, order, (writes, hits, charged), tie_keys)
        if len(resident) > capacity or not writes.issubset(resident):
            raise AssertionError("event-atomic LRU invariant failed")
        occupancy_peak = max(occupancy_peak, len(resident))
    return ReplayCounts("EventAtomicLRU", capacity, len(events), demand_blocks, demand_hits, demand_misses, h2d_blocks, h2d_blocks * BLOCK_BYTES, demand_misses / max(1, demand_blocks), occupancy_peak, False, False)


def replay_belady(events: Sequence[CompactEvent], capacity: int, block_names: Sequence[str]) -> ReplayCounts:
    positions: dict[int, list[int]] = {}
    for event_index, event in enumerate(events):
        for block in event.demand:
            positions.setdefault(block, []).append(event_index)
    resident: set[int] = set()
    demand_blocks = demand_hits = demand_misses = h2d_blocks = occupancy_peak = 0
    infinity = len(events) + 1
    for event_index, event in enumerate(events):
        demand, writes, births = set(event.demand), set(event.writes), set(event.births)
        if len(demand) > capacity or len(writes) > capacity:
            raise ValueError(f"infeasible Belady capacity {capacity} at event {event.index}")
        hits = demand & resident
        misses = demand - resident
        charged = misses - births
        demand_blocks += len(demand)
        demand_hits += len(hits)
        demand_misses += len(misses)
        h2d_blocks += len(charged)
        candidates = resident | demand | writes
        retained = set(writes)
        remaining = candidates - retained

        def next_use_key(block: int) -> tuple[int, str]:
            uses = positions.get(block, ())
            offset = bisect_right(uses, event_index)
            return (uses[offset] if offset < len(uses) else infinity, block_names[block])

        for block in sorted(remaining, key=next_use_key)[: max(0, capacity - len(retained))]:
            retained.add(block)
        resident = retained
        if len(resident) > capacity or not writes.issubset(resident):
            raise AssertionError("event-atomic Belady invariant failed")
        occupancy_peak = max(occupancy_peak, len(resident))
    return ReplayCounts("EventAtomicBelady", capacity, len(events), demand_blocks, demand_hits, demand_misses, h2d_blocks, h2d_blocks * BLOCK_BYTES, demand_misses / max(1, demand_blocks), occupancy_peak, True, True)


def replay_domain_all(events: Sequence[CompactEvent], capacities: Sequence[int], block_names: Sequence[str]) -> list[ReplayCounts]:
    rows: list[ReplayCounts] = []
    for capacity in capacities:
        rows.append(replay_lru(events, int(capacity), block_names))
        rows.append(replay_belady(events, int(capacity), block_names))
    return rows
