"""Causal prefix-only event accounting for Experiment 5B."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from load_immutable_inputs import Event, RequestEvents


@dataclass(frozen=True)
class PrefixCounts:
    prefix_lru_h2d_blocks: int
    prefix_first_touch_h2d_blocks: int
    raw_demand_references: int
    chargeable_demand_references: int
    lru_hits: int
    reuse_opportunities: int
    reuse_hits: int
    unique_chargeable_demand_blocks: int
    observed_block_universe: int
    evictions: int
    write_references: int
    included_events: int
    included_layers: int
    occupancy_fraction_sum: float
    jaccards: tuple[float, ...]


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


def _evict(resident: set[int], order: list[int], capacity: int, protected: set[int]) -> tuple[list[int], int]:
    order = _normalize_lru(resident, order)
    evictions = 0
    while len(resident) > capacity:
        victim = next((block for block in reversed(order) if block in resident and block not in protected), None)
        if victim is None:
            break
        resident.remove(victim)
        order.remove(victim)
        evictions += 1
    return order, evictions


def _touch(
    resident: set[int],
    order: list[int],
    groups: Iterable[set[int]],
    tie_keys: Sequence[tuple[str, str]],
) -> list[int]:
    seen: set[int] = set()
    touched: list[int] = []
    for group in groups:
        for block in sorted((value for value in group if value in resident), key=lambda value: tie_keys[value]):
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


def _jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def _visible_events(events: Sequence[Event], horizon: int) -> Iterable[Event]:
    for event in events:
        if event.decode_step >= horizon:
            break
        yield event


def compute_prefix_counts(request: RequestEvents, horizon: int) -> PrefixCounts:
    """Compute counters while dereferencing payload fields only for visible events."""
    if horizon <= 0:
        raise ValueError("prefix horizon must be positive")
    capacity = request.record.capacity
    tie_keys = tuple(
        (hashlib.sha256(f"0:{name}".encode("utf-8")).hexdigest(), name)
        for name in request.block_names
    )
    lru_h2d = first_touch_h2d = raw_demand = chargeable_demand = 0
    lru_hits = reuse_opportunities = reuse_hits = evictions = write_references = 0
    included_events = 0
    occupancy_fraction_sum = 0.0
    unique_chargeable: set[int] = set()
    observed_universe: set[int] = set()
    all_jaccards: list[float] = []

    for layer, layer_events in request.events_by_layer.items():
        resident: set[int] = set()
        infinite_resident: set[int] = set()
        previously_demanded: set[int] = set()
        order: list[int] = []
        previous_set: set[int] | None = None
        layer_event_count = 0
        for event in _visible_events(layer_events, horizon):
            if event.layer_id != layer:
                raise AssertionError("layer/event mismatch")
            demand = set(event.demand)
            writes = set(event.writes)
            births = set(event.births)
            if len(demand) > capacity or len(writes) > capacity:
                raise ValueError(f"infeasible prefix event capacity={capacity} event={event.index}")
            chargeable_set = demand - births
            order = _normalize_lru(resident, order)
            hits = demand & resident
            misses = demand - resident
            charged = misses - births
            repeated = chargeable_set & previously_demanded

            lru_h2d += len(charged)
            raw_demand += len(demand)
            chargeable_demand += len(chargeable_set)
            lru_hits += len(hits)
            reuse_opportunities += len(repeated)
            reuse_hits += len(repeated & resident)
            write_references += len(writes)
            unique_chargeable.update(chargeable_set)
            observed_universe.update(demand | writes | births)

            infinite_misses = demand - infinite_resident
            first_touch_h2d += len(infinite_misses - births)
            infinite_resident.update(demand)
            infinite_resident.update(writes)

            resident.update(demand)
            order, first_evictions = _evict(resident, order, capacity, demand)
            resident.update(writes)
            order, second_evictions = _evict(resident, order, capacity, writes)
            order = _touch(resident, order, (writes, hits, charged), tie_keys)
            if len(resident) > capacity or not writes.issubset(resident):
                raise AssertionError("prefix LRU invariant failed")
            evictions += first_evictions + second_evictions
            occupancy_fraction_sum += len(resident) / capacity

            if previous_set is not None:
                all_jaccards.append(_jaccard(previous_set, chargeable_set))
            previous_set = chargeable_set
            previously_demanded.update(chargeable_set)
            included_events += 1
            layer_event_count += 1
        if layer_event_count != horizon:
            raise ValueError(f"prefix event count mismatch layer={layer} got={layer_event_count} expected={horizon}")

    if first_touch_h2d > lru_h2d:
        raise AssertionError("first-touch count exceeds LRU H2D")
    return PrefixCounts(
        prefix_lru_h2d_blocks=lru_h2d,
        prefix_first_touch_h2d_blocks=first_touch_h2d,
        raw_demand_references=raw_demand,
        chargeable_demand_references=chargeable_demand,
        lru_hits=lru_hits,
        reuse_opportunities=reuse_opportunities,
        reuse_hits=reuse_hits,
        unique_chargeable_demand_blocks=len(unique_chargeable),
        observed_block_universe=len(observed_universe),
        evictions=evictions,
        write_references=write_references,
        included_events=included_events,
        included_layers=len(request.events_by_layer),
        occupancy_fraction_sum=occupancy_fraction_sum,
        jaccards=tuple(all_jaccards),
    )


def build_feature_row(request: RequestEvents, horizon: int) -> dict[str, object]:
    counts = compute_prefix_counts(request, horizon)
    chargeable = counts.chargeable_demand_references
    total_uniform_capacity = counts.included_layers * request.record.capacity
    jaccards = np.asarray(counts.jaccards, dtype=np.float64)
    mean_jaccard = float(jaccards.mean()) if len(jaccards) else 1.0
    p95_churn = float(np.quantile(1.0 - jaccards, 0.95)) if len(jaccards) else 0.0
    traffic_denominator = counts.prefix_lru_h2d_blocks
    row: dict[str, object] = {
        "suite_id": request.record.suite_id,
        "request_id": request.record.request_id,
        "pool_id": request.record.pool_id,
        "dataset": request.record.dataset,
        "workload_class": request.record.workload_class,
        "model": request.record.model,
        "model_id": 0 if request.record.model == "model_a" else 1,
        "context_tokens": request.record.context_tokens,
        "k_bound": request.record.k_bound,
        "context_over_k_bound": request.record.context_tokens / request.record.k_bound,
        "fold_id": request.record.fold_id,
        "prefix_horizon": horizon,
        "uniform2_capacity_per_domain": request.record.capacity,
        "uniform2_total_capacity": total_uniform_capacity,
        "prefix_lru_h2d_blocks": counts.prefix_lru_h2d_blocks,
        "prefix_first_touch_h2d_blocks": counts.prefix_first_touch_h2d_blocks,
        "prefix_refetch_pressure": (
            (counts.prefix_lru_h2d_blocks - counts.prefix_first_touch_h2d_blocks) / traffic_denominator
            if traffic_denominator else 0.0
        ),
        "prefix_lru_miss_fraction": counts.prefix_lru_h2d_blocks / max(1, chargeable),
        "prefix_first_touch_fraction": counts.prefix_first_touch_h2d_blocks / max(1, chargeable),
        "prefix_unique_demand_over_capacity": counts.unique_chargeable_demand_blocks / max(1, total_uniform_capacity),
        "prefix_cache_occupancy": counts.occupancy_fraction_sum / max(1, counts.included_events),
        "prefix_evictions_per_demand_block": counts.evictions / max(1, chargeable),
        "prefix_reuse_hit_fraction": counts.reuse_hits / max(1, counts.reuse_opportunities),
        "mean_consecutive_demand_jaccard": mean_jaccard,
        "p95_consecutive_demand_churn": p95_churn,
        "generated_page_write_fraction": counts.write_references / max(1, counts.raw_demand_references + counts.write_references),
        "prefix_raw_demand_references": counts.raw_demand_references,
        "prefix_chargeable_demand_references": chargeable,
        "prefix_lru_hits": counts.lru_hits,
        "prefix_reuse_opportunities": counts.reuse_opportunities,
        "prefix_reuse_hits": counts.reuse_hits,
        "prefix_unique_chargeable_demand_blocks": counts.unique_chargeable_demand_blocks,
        "prefix_observed_block_universe": counts.observed_block_universe,
        "prefix_eviction_count": counts.evictions,
        "prefix_write_references": counts.write_references,
        "prefix_included_events": counts.included_events,
        "uses_future_information": False,
    }
    return row


def feature_contract_rows() -> list[dict[str, object]]:
    return [
        {"feature": "prefix_refetch_pressure", "causal": True, "primary": True},
        {"feature": "prefix_lru_miss_fraction", "causal": True, "primary": False},
        {"feature": "prefix_first_touch_fraction", "causal": True, "primary": False},
        {"feature": "prefix_unique_demand_over_capacity", "causal": True, "primary": False},
        {"feature": "prefix_cache_occupancy", "causal": True, "primary": False},
        {"feature": "prefix_evictions_per_demand_block", "causal": True, "primary": False},
        {"feature": "prefix_reuse_hit_fraction", "causal": True, "primary": False},
        {"feature": "mean_consecutive_demand_jaccard", "causal": True, "primary": False},
        {"feature": "p95_consecutive_demand_churn", "causal": True, "primary": False},
        {"feature": "generated_page_write_fraction", "causal": True, "primary": False},
        {"feature": "model_id", "causal": True, "primary": False},
        {"feature": "context_tokens", "causal": True, "primary": False},
        {"feature": "context_over_k_bound", "causal": True, "primary": False},
    ]


def counts_as_dict(counts: PrefixCounts) -> dict[str, object]:
    return asdict(counts)
