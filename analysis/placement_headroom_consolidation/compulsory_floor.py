"""Demand-only infinite-retention architectural diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from load_scaled_artifacts import BLOCK_BYTES, CompactEvent


@dataclass(frozen=True)
class CompulsoryCounts:
    events: int
    demand_blocks: int
    demand_misses: int
    first_touch_demand_blocks: int
    h2d_bytes: int
    occupancy_peak: int
    uses_future_information: bool = False
    offline_only: bool = True


def demand_only_infinite_retention(events: Sequence[CompactEvent]) -> CompulsoryCounts:
    resident: set[int] = set()
    demand_blocks = demand_misses = first_touch = occupancy_peak = 0
    for event in events:
        demand, writes, births = set(event.demand), set(event.writes), set(event.births)
        misses = demand - resident
        charged = misses - births
        demand_blocks += len(demand)
        demand_misses += len(misses)
        first_touch += len(charged)
        resident.update(demand)
        resident.update(writes)
        occupancy_peak = max(occupancy_peak, len(resident))
    return CompulsoryCounts(len(events), demand_blocks, demand_misses, first_touch, first_touch * BLOCK_BYTES, occupancy_peak)
