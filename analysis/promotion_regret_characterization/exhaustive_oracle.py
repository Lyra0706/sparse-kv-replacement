"""Exhaustive dynamic-programming oracles for tiny event traces."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import FrozenSet, Iterable, Sequence, Set, Tuple

from event_builder import DemandEvent


def exhaustive_unified_h2d(events: Sequence[DemandEvent], capacity: int) -> int:
    """Minimum H2D blocks under unified-cache event semantics for tiny traces."""

    @lru_cache(None)
    def dp(index: int, resident: FrozenSet[str]) -> int:
        if index >= len(events):
            return 0
        event = events[index]
        demand = set(event.demand_blocks)
        writes = set(event.write_blocks)
        births = set(event.new_page_birth_blocks)
        miss_cost = len((demand - set(resident)) - births)
        candidates = set(resident) | demand | writes
        best = 10**9
        for final_state in subsets_with_mandatory(candidates, writes, capacity):
            best = min(best, miss_cost + dp(index + 1, frozenset(final_state)))
        return best

    return dp(0, frozenset())


def exhaustive_split_bypass_h2d(events: Sequence[DemandEvent], retention_capacity: int) -> int:
    """Minimum H2D blocks with split transient plus optimal bypass/admission."""

    @lru_cache(None)
    def dp(index: int, resident: FrozenSet[str]) -> int:
        if index >= len(events):
            return 0
        event = events[index]
        demand = set(event.demand_blocks)
        writes = set(event.write_blocks)
        births = set(event.new_page_birth_blocks)
        misses = demand - set(resident)
        miss_cost = len(misses - births)
        candidates = set(resident) | misses | writes
        best = 10**9
        for final_state in subsets_with_mandatory(candidates, writes, retention_capacity):
            best = min(best, miss_cost + dp(index + 1, frozenset(final_state)))
        return best

    return dp(0, frozenset())


def exhaustive_split_forced_promote_h2d(events: Sequence[DemandEvent], retention_capacity: int) -> int:
    """Minimum H2D blocks with forced promotion of every demand-fetched miss."""

    @lru_cache(None)
    def dp(index: int, resident: FrozenSet[str]) -> int:
        if index >= len(events):
            return 0
        event = events[index]
        demand = set(event.demand_blocks)
        writes = set(event.write_blocks)
        births = set(event.new_page_birth_blocks)
        misses = demand - set(resident)
        promoted = misses - births
        if len(promoted) > retention_capacity:
            return 10**9
        miss_cost = len(promoted)
        best = 10**9
        promote_candidates = set(resident) | promoted
        for after_promote in subsets_with_mandatory(promote_candidates, promoted, retention_capacity):
            after_write_candidates = set(after_promote) | writes
            for final_state in subsets_with_mandatory(after_write_candidates, writes, retention_capacity):
                best = min(best, miss_cost + dp(index + 1, frozenset(final_state)))
        return best

    return dp(0, frozenset())


def subsets_with_mandatory(candidates: Iterable[str], mandatory: Set[str], capacity: int):
    candidates = set(candidates)
    mandatory = set(mandatory)
    if len(mandatory) > capacity:
        return
    optional = sorted(candidates - mandatory)
    max_optional = min(len(optional), capacity - len(mandatory))
    for size in range(max_optional + 1):
        for combo in itertools.combinations(optional, size):
            yield set(mandatory) | set(combo)
