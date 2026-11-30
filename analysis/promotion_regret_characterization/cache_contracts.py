"""Event-atomic cache contracts and replay helpers."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from event_builder import DemandEvent


INF_DISTANCE = 10**12


@dataclass(frozen=True)
class PolicySpec:
    name: str
    contract: str
    uses_future_information: bool = False
    offline_only: bool = False
    unmatched_extra_transient: bool = False


@dataclass
class DomainCacheState:
    resident: Set[str] = field(default_factory=set)
    lru_mru_first: List[str] = field(default_factory=list)


@dataclass
class PromotionRecord:
    promotion_id: int
    policy: str
    request_id: str
    workload_class: str
    context_length_target: int
    decode_step: int
    decode_band: str
    layer_id: int
    block_id: str
    event_id: str
    event_index: int
    outcome: str = "pending"
    first_reuse_distance: Optional[int] = None
    eviction_distance: Optional[int] = None
    evicted_by_write: bool = False
    locally_harmful: bool = False
    oracle_bypassed: bool = False
    incoming_next_use: int = INF_DISTANCE
    displaced_incumbent_next_use: int = INF_DISTANCE


@dataclass
class EvictionRecord:
    policy: str
    request_id: str
    workload_class: str
    context_length_target: int
    decode_step: int
    decode_band: str
    layer_id: int
    block_id: str
    event_id: str
    cause: str
    write_induced: bool


@dataclass
class VictimRegretRecord:
    policy: str
    request_id: str
    workload_class: str
    context_length_target: int
    decode_step: int
    decode_band: str
    layer_id: int
    event_id: str
    chosen_victim: str
    victim_next_use: int
    optimal_victim_set_size: int
    chosen_is_optimal: bool
    distance_regret: int


@dataclass
class EventReplayRecord:
    policy: str
    request_id: str
    workload_class: str
    context_length_target: int
    decode_step: int
    decode_band: str
    layer_id: int
    event_id: str
    capacity_ratio: float
    b_total: int
    retention_capacity: int
    transient_capacity: int
    demand_blocks: int
    hits: int
    misses: int
    charged_h2d_blocks: int
    pressure_eligible: bool
    occupancy_after: int
    infeasible: bool = False


@dataclass
class SimulationResult:
    policy: str
    capacity_ratio: float
    b_total: int
    retention_capacity: int
    transient_capacity: int
    unmatched_extra_transient: bool
    seed: int
    feasible: bool
    h2d_blocks: int
    h2d_bytes: int
    demand_blocks: int
    demand_hits: int
    demand_misses: int
    pressure_eligible_demand_blocks: int
    pressure_eligible_misses: int
    promotions: int
    bypasses: int
    evictions: int
    write_induced_evictions: int
    d2d_promotion_blocks: int
    d2d_promotion_bytes: int
    mandatory_write_blocks: int
    occupancy_mean: float
    event_records: List[EventReplayRecord]
    promotion_records: List[PromotionRecord]
    eviction_records: List[EvictionRecord]
    victim_regret_records: List[VictimRegretRecord]

    def summary_row(self) -> Dict[str, object]:
        miss_fraction = self.demand_misses / max(1, self.demand_blocks)
        pressure_miss_fraction = self.pressure_eligible_misses / max(1, self.pressure_eligible_demand_blocks)
        return {
            "policy": self.policy,
            "capacity_ratio": self.capacity_ratio,
            "b_total": self.b_total,
            "retention_capacity": self.retention_capacity,
            "transient_capacity": self.transient_capacity,
            "unmatched_extra_transient": self.unmatched_extra_transient,
            "seed": self.seed,
            "feasible": self.feasible,
            "h2d_blocks": self.h2d_blocks,
            "h2d_bytes": self.h2d_bytes,
            "demand_blocks": self.demand_blocks,
            "demand_hits": self.demand_hits,
            "demand_misses": self.demand_misses,
            "miss_fraction": miss_fraction,
            "pressure_eligible_demand_blocks": self.pressure_eligible_demand_blocks,
            "pressure_eligible_misses": self.pressure_eligible_misses,
            "pressure_eligible_miss_fraction": pressure_miss_fraction,
            "promotions": self.promotions,
            "bypasses": self.bypasses,
            "evictions": self.evictions,
            "write_induced_evictions": self.write_induced_evictions,
            "d2d_promotion_blocks": self.d2d_promotion_blocks,
            "d2d_promotion_bytes": self.d2d_promotion_bytes,
            "mandatory_write_blocks": self.mandatory_write_blocks,
            "occupancy_mean": self.occupancy_mean,
        }


class FutureIndex:
    """Future-demand lookup for the Belady oracle and offline diagnostics."""

    def __init__(self, events: Sequence[DemandEvent]):
        self.positions: Dict[str, List[int]] = defaultdict(list)
        self.distance_cache: Dict[Tuple[str, int], int] = {}
        for event in events:
            for block in event.demand_blocks:
                self.positions[block].append(event.global_index)

    def next_use_distance(self, block_id: str, current_index: int) -> int:
        cache_key = (block_id, current_index)
        cached = self.distance_cache.get(cache_key)
        if cached is not None:
            return cached
        positions = self.positions.get(block_id, [])
        offset = bisect_right(positions, current_index)
        if offset < len(positions):
            distance = positions[offset] - current_index
        else:
            distance = INF_DISTANCE
        self.distance_cache[cache_key] = distance
        return distance


def simulate_policy(
    events: Sequence[DemandEvent],
    policy: PolicySpec,
    *,
    b_total: int,
    k_peak: int,
    capacity_ratio: float,
    seed: int = 0,
    future_index: Optional[FutureIndex] = None,
) -> SimulationResult:
    # The future index is passed to online policies only for offline diagnostics
    # such as victim regret and local harmful-promotion labels. Online branches
    # below never use it to choose placement actions.
    future = future_index if future_index is not None else FutureIndex(events)
    states: Dict[Tuple[str, int], DomainCacheState] = defaultdict(DomainCacheState)
    active_promotions: Dict[Tuple[Tuple[str, int], str], int] = {}
    promotion_records: List[PromotionRecord] = []
    eviction_records: List[EvictionRecord] = []
    victim_records: List[VictimRegretRecord] = []
    event_records: List[EventReplayRecord] = []
    occupancy_samples: List[int] = []

    if policy.contract == "unified":
        retention_capacity = b_total
        transient_capacity = 0
    elif policy.unmatched_extra_transient:
        retention_capacity = b_total
        transient_capacity = k_peak
    else:
        retention_capacity = max(0, b_total - k_peak)
        transient_capacity = k_peak

    metrics = defaultdict(int)
    feasible = True

    for event in events:
        state = states[event.domain_key]
        normalize_lru(state)
        demand = set(event.demand_blocks)
        writes = set(event.write_blocks)
        births = set(event.new_page_birth_blocks)
        hits = demand & state.resident
        misses = demand - state.resident
        charged_misses = misses - births
        metrics["demand_blocks"] += len(demand)
        metrics["demand_hits"] += len(hits)
        metrics["demand_misses"] += len(misses)
        metrics["h2d_blocks"] += len(charged_misses)
        metrics["mandatory_write_blocks"] += len(writes)
        pressure = event.current_universe_size > b_total
        if pressure:
            metrics["pressure_eligible_demand_blocks"] += len(demand)
            metrics["pressure_eligible_misses"] += len(misses)

        mark_reuse_hits(event, hits, active_promotions, promotion_records)

        event_infeasible = False
        if policy.contract == "unified":
            if len(demand) > b_total:
                feasible = False
                event_infeasible = True
            process_unified_event(
                event,
                policy,
                state,
                demand,
                hits,
                charged_misses,
                writes,
                capacity=b_total,
                seed=seed,
                future=future,
                active_promotions=active_promotions,
                promotion_records=promotion_records,
                eviction_records=eviction_records,
                victim_records=victim_records,
                metrics=metrics,
            )
        else:
            if len(misses) > transient_capacity:
                feasible = False
                event_infeasible = True
            if len(writes) > retention_capacity:
                feasible = False
                event_infeasible = True
            process_split_event(
                event,
                policy,
                state,
                hits,
                charged_misses,
                writes,
                retention_capacity=retention_capacity,
                seed=seed,
                future=future,
                active_promotions=active_promotions,
                promotion_records=promotion_records,
                eviction_records=eviction_records,
                victim_records=victim_records,
                metrics=metrics,
            )

        occupancy_samples.append(len(state.resident))
        event_records.append(
            EventReplayRecord(
                policy=policy.name,
                request_id=event.request_id,
                workload_class=event.workload_class,
                context_length_target=event.context_length_target,
                decode_step=event.decode_step,
                decode_band=event.decode_band,
                layer_id=event.layer_id,
                event_id=event.event_id,
                capacity_ratio=capacity_ratio,
                b_total=b_total,
                retention_capacity=retention_capacity,
                transient_capacity=transient_capacity,
                demand_blocks=len(demand),
                hits=len(hits),
                misses=len(misses),
                charged_h2d_blocks=len(charged_misses),
                pressure_eligible=pressure,
                occupancy_after=len(state.resident),
                infeasible=event_infeasible,
            )
        )

    for key, promotion_id in list(active_promotions.items()):
        record = promotion_records[promotion_id]
        if record.outcome == "pending":
            record.outcome = "right_censored"

    block_bytes = max((event.block_bytes for event in events), default=0)
    return SimulationResult(
        policy=policy.name,
        capacity_ratio=capacity_ratio,
        b_total=b_total,
        retention_capacity=retention_capacity,
        transient_capacity=transient_capacity,
        unmatched_extra_transient=policy.unmatched_extra_transient,
        seed=seed,
        feasible=feasible,
        h2d_blocks=int(metrics["h2d_blocks"]),
        h2d_bytes=int(metrics["h2d_blocks"] * block_bytes),
        demand_blocks=int(metrics["demand_blocks"]),
        demand_hits=int(metrics["demand_hits"]),
        demand_misses=int(metrics["demand_misses"]),
        pressure_eligible_demand_blocks=int(metrics["pressure_eligible_demand_blocks"]),
        pressure_eligible_misses=int(metrics["pressure_eligible_misses"]),
        promotions=int(metrics["promotions"]),
        bypasses=int(metrics["bypasses"]),
        evictions=len(eviction_records),
        write_induced_evictions=sum(1 for item in eviction_records if item.write_induced),
        d2d_promotion_blocks=int(metrics["d2d_promotion_blocks"]),
        d2d_promotion_bytes=int(metrics["d2d_promotion_blocks"] * block_bytes),
        mandatory_write_blocks=int(metrics["mandatory_write_blocks"]),
        occupancy_mean=sum(occupancy_samples) / max(1, len(occupancy_samples)),
        event_records=event_records,
        promotion_records=promotion_records,
        eviction_records=eviction_records,
        victim_regret_records=victim_records,
    )


def process_unified_event(
    event: DemandEvent,
    policy: PolicySpec,
    state: DomainCacheState,
    demand: Set[str],
    hits: Set[str],
    charged_misses: Set[str],
    writes: Set[str],
    *,
    capacity: int,
    seed: int,
    future: Optional[FutureIndex],
    active_promotions: Dict[Tuple[Tuple[str, int], str], int],
    promotion_records: List[PromotionRecord],
    eviction_records: List[EvictionRecord],
    victim_records: List[VictimRegretRecord],
    metrics: Dict[str, int],
) -> None:
    incoming = set(charged_misses)
    incumbent_before = set(state.resident)
    optimal_retained = None
    if policy.name == "UnifiedSetBelady":
        optimal_retained = choose_nearest_future(incumbent_before | demand | writes, writes, capacity, future, event.global_index)
        state.resident = set(optimal_retained)
        set_order_by_future(state, future, event.global_index)
        return

    state.resident.update(demand)
    promoted_records: List[PromotionRecord] = []
    for block in incoming:
        promoted_records.append(record_promotion(event, policy.name, block, active_promotions, promotion_records, metrics, future))
    evict_to_capacity(
        event,
        policy.name,
        state,
        capacity,
        protected=demand,
        cause="demand_install",
        active_promotions=active_promotions,
        promotion_records=promotion_records,
        eviction_records=eviction_records,
        victim_records=victim_records,
        future=future,
    )
    state.resident.update(writes)
    evict_to_capacity(
        event,
        policy.name,
        state,
        capacity,
        protected=writes,
        cause="generated_write",
        active_promotions=active_promotions,
        promotion_records=promotion_records,
        eviction_records=eviction_records,
        victim_records=victim_records,
        future=future,
    )
    touch_lru_groups(state, [writes, hits, incoming], seed)
    if future is not None:
        optimal_retained = choose_nearest_future(incumbent_before | incoming | writes, writes, capacity, future, event.global_index)
        update_harmful_flags(event, state, incumbent_before, optimal_retained, promoted_records, future)


def process_split_event(
    event: DemandEvent,
    policy: PolicySpec,
    state: DomainCacheState,
    hits: Set[str],
    charged_misses: Set[str],
    writes: Set[str],
    *,
    retention_capacity: int,
    seed: int,
    future: Optional[FutureIndex],
    active_promotions: Dict[Tuple[Tuple[str, int], str], int],
    promotion_records: List[PromotionRecord],
    eviction_records: List[EvictionRecord],
    victim_records: List[VictimRegretRecord],
    metrics: Dict[str, int],
) -> None:
    incoming = set(charged_misses)
    incumbent_before = set(state.resident)
    if policy.name == "SplitNoRetention":
        metrics["bypasses"] += len(incoming)
        state.resident.update(writes)
        evict_to_capacity(event, policy.name, state, retention_capacity, writes, "generated_write", active_promotions, promotion_records, eviction_records, victim_records, future)
        touch_lru_groups(state, [writes, hits], seed)
        return

    if policy.name in {"SplitBeladyBypass", "FreeTransientBeladyBypass"}:
        retained = choose_nearest_future(incumbent_before | incoming | writes, writes, retention_capacity, future, event.global_index)
        promoted = incoming & retained
        metrics["promotions"] += len(promoted)
        metrics["d2d_promotion_blocks"] += len(promoted)
        metrics["bypasses"] += len(incoming - retained)
        state.resident = set(retained)
        set_order_by_future(state, future, event.global_index)
        return

    if policy.name == "SplitBeladyForcedPromote":
        if len(incoming) > retention_capacity:
            state.resident = set(writes)
            metrics["bypasses"] += len(incoming)
            return
        protected_incoming = set(incoming)
        state.resident.update(incoming)
        metrics["promotions"] += len(incoming)
        metrics["d2d_promotion_blocks"] += len(incoming)
        evict_to_capacity(event, policy.name, state, retention_capacity, protected_incoming, "forced_promote", active_promotions, promotion_records, eviction_records, victim_records, future, use_belady=True)
        state.resident.update(writes)
        evict_to_capacity(event, policy.name, state, retention_capacity, writes, "generated_write", active_promotions, promotion_records, eviction_records, victim_records, future, use_belady=True)
        set_order_by_future(state, future, event.global_index)
        return

    optimal_retained = None
    if future is not None:
        optimal_retained = choose_nearest_future(incumbent_before | incoming | writes, writes, retention_capacity, future, event.global_index)
    if len(incoming) > retention_capacity:
        metrics["bypasses"] += len(incoming)
        incoming = set()
    state.resident.update(incoming)
    promoted_records: List[PromotionRecord] = []
    for block in incoming:
        promoted_records.append(record_promotion(event, policy.name, block, active_promotions, promotion_records, metrics, future))
    evict_to_capacity(event, policy.name, state, retention_capacity, incoming, "always_promote", active_promotions, promotion_records, eviction_records, victim_records, future)
    state.resident.update(writes)
    evict_to_capacity(event, policy.name, state, retention_capacity, writes, "generated_write", active_promotions, promotion_records, eviction_records, victim_records, future)
    touch_lru_groups(state, [writes, hits, incoming], seed)
    if optimal_retained is not None:
        update_harmful_flags(event, state, incumbent_before, optimal_retained, promoted_records, future)


def record_promotion(
    event: DemandEvent,
    policy_name: str,
    block_id: str,
    active_promotions: Dict[Tuple[Tuple[str, int], str], int],
    promotion_records: List[PromotionRecord],
    metrics: Dict[str, int],
    future: Optional[FutureIndex],
) -> PromotionRecord:
    key = (event.domain_key, block_id)
    promotion_id = len(promotion_records)
    active_promotions[key] = promotion_id
    next_use = future.next_use_distance(block_id, event.global_index) if future is not None else INF_DISTANCE
    record = PromotionRecord(
        promotion_id=promotion_id,
        policy=policy_name,
        request_id=event.request_id,
        workload_class=event.workload_class,
        context_length_target=event.context_length_target,
        decode_step=event.decode_step,
        decode_band=event.decode_band,
        layer_id=event.layer_id,
        block_id=block_id,
        event_id=event.event_id,
        event_index=event.global_index,
        incoming_next_use=next_use,
    )
    promotion_records.append(record)
    metrics["promotions"] += 1
    return record


def mark_reuse_hits(
    event: DemandEvent,
    hits: Set[str],
    active_promotions: Dict[Tuple[Tuple[str, int], str], int],
    promotion_records: List[PromotionRecord],
) -> None:
    for block in hits:
        key = (event.domain_key, block)
        promotion_id = active_promotions.get(key)
        if promotion_id is None:
            continue
        record = promotion_records[promotion_id]
        if record.outcome == "pending":
            record.outcome = "reused_before_eviction"
            record.first_reuse_distance = event.global_index - record.event_index


def evict_to_capacity(
    event: DemandEvent,
    policy_name: str,
    state: DomainCacheState,
    capacity: int,
    protected: Set[str],
    cause: str,
    active_promotions: Dict[Tuple[Tuple[str, int], str], int],
    promotion_records: List[PromotionRecord],
    eviction_records: List[EvictionRecord],
    victim_records: List[VictimRegretRecord],
    future: Optional[FutureIndex],
    use_belady: bool = False,
) -> None:
    normalize_lru(state)
    while len(state.resident) > capacity:
        evictable = [block for block in reversed(state.lru_mru_first) if block in state.resident and block not in protected]
        if not evictable:
            return
        if use_belady and future is not None:
            victim = max(evictable, key=lambda block: (future.next_use_distance(block, event.global_index), block))
        else:
            victim = evictable[0]
        overflow = len(state.resident) - capacity
        record_victim_regret(event, policy_name, victim, evictable, overflow, future, victim_records)
        state.resident.remove(victim)
        if victim in state.lru_mru_first:
            state.lru_mru_first.remove(victim)
        eviction_records.append(
            EvictionRecord(
                policy=policy_name,
                request_id=event.request_id,
                workload_class=event.workload_class,
                context_length_target=event.context_length_target,
                decode_step=event.decode_step,
                decode_band=event.decode_band,
                layer_id=event.layer_id,
                block_id=victim,
                event_id=event.event_id,
                cause=cause,
                write_induced=cause == "generated_write",
            )
        )
        promotion_id = active_promotions.pop((event.domain_key, victim), None)
        if promotion_id is not None:
            record = promotion_records[promotion_id]
            if record.outcome == "pending":
                record.outcome = "immediately_displaced_by_write" if cause == "generated_write" else "dead_before_eviction"
                record.evicted_by_write = cause == "generated_write"
                record.eviction_distance = event.global_index - record.event_index


def record_victim_regret(
    event: DemandEvent,
    policy_name: str,
    victim: str,
    evictable: Sequence[str],
    overflow: int,
    future: Optional[FutureIndex],
    victim_records: List[VictimRegretRecord],
) -> None:
    if future is None or not evictable:
        return
    ranked = sorted(evictable, key=lambda block: (-future.next_use_distance(block, event.global_index), block))
    optimal = set(ranked[: max(1, overflow)])
    victim_next = future.next_use_distance(victim, event.global_index)
    if victim in optimal:
        regret = 0
    else:
        threshold = min(future.next_use_distance(block, event.global_index) for block in optimal)
        regret = max(0, threshold - victim_next)
    victim_records.append(
        VictimRegretRecord(
            policy=policy_name,
            request_id=event.request_id,
            workload_class=event.workload_class,
            context_length_target=event.context_length_target,
            decode_step=event.decode_step,
            decode_band=event.decode_band,
            layer_id=event.layer_id,
            event_id=event.event_id,
            chosen_victim=victim,
            victim_next_use=victim_next,
            optimal_victim_set_size=len(optimal),
            chosen_is_optimal=victim in optimal,
            distance_regret=regret,
        )
    )


def update_harmful_flags(
    event: DemandEvent,
    state: DomainCacheState,
    incumbent_before: Set[str],
    optimal_retained: Set[str],
    promoted_by_event: Sequence[PromotionRecord],
    future: FutureIndex,
) -> None:
    displaced_incumbents = incumbent_before - state.resident
    useful_displaced = displaced_incumbents & optimal_retained
    if not useful_displaced:
        return
    best_displaced_next = min(future.next_use_distance(block, event.global_index) for block in useful_displaced)
    for record in promoted_by_event:
        if record.block_id not in optimal_retained and record.block_id in state.resident:
            record.locally_harmful = True
            record.oracle_bypassed = True
            record.displaced_incumbent_next_use = best_displaced_next
        elif record.block_id not in optimal_retained:
            record.oracle_bypassed = True


def choose_nearest_future(
    candidates: Iterable[str],
    mandatory: Set[str],
    capacity: int,
    future: Optional[FutureIndex],
    current_index: int,
) -> Set[str]:
    if capacity <= 0:
        return set()
    retained = set(mandatory)
    if len(retained) > capacity:
        return set(sorted(retained)[:capacity])
    remaining = [block for block in set(candidates) if block not in retained]
    if future is None:
        remaining.sort()
    else:
        remaining.sort(key=lambda block: (future.next_use_distance(block, current_index), block))
    for block in remaining[: max(0, capacity - len(retained))]:
        retained.add(block)
    return retained


def set_order_by_future(state: DomainCacheState, future: Optional[FutureIndex], current_index: int) -> None:
    if future is None:
        state.lru_mru_first = sorted(state.resident)
    else:
        state.lru_mru_first = sorted(
            state.resident,
            key=lambda block: (-future.next_use_distance(block, current_index), block),
        )


def touch_lru_groups(state: DomainCacheState, groups: Sequence[Set[str]], seed: int) -> None:
    seen: Set[str] = set()
    new_order: List[str] = []
    for group in groups:
        ordered = sorted([block for block in group if block in state.resident], key=lambda block: tie_priority(seed, block))
        for block in ordered:
            if block not in seen:
                seen.add(block)
                new_order.append(block)
    for block in state.lru_mru_first:
        if block in state.resident and block not in seen:
            seen.add(block)
            new_order.append(block)
    for block in sorted(state.resident):
        if block not in seen:
            new_order.append(block)
    state.lru_mru_first = new_order


def normalize_lru(state: DomainCacheState) -> None:
    seen: Set[str] = set()
    order = []
    for block in state.lru_mru_first:
        if block in state.resident and block not in seen:
            seen.add(block)
            order.append(block)
    for block in sorted(state.resident):
        if block not in seen:
            order.append(block)
    state.lru_mru_first = order


def tie_priority(seed: int, block_id: str) -> Tuple[str, str]:
    digest = hashlib.sha256(f"{seed}:{block_id}".encode("utf-8")).hexdigest()
    return (digest, block_id)


def result_to_rows(records: Iterable[object]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for record in records:
        if hasattr(record, "__dataclass_fields__"):
            row = {key: getattr(record, key) for key in record.__dataclass_fields__}
        else:
            row = dict(record)
        rows.append(row)
    return rows


def finite_distance(value: int) -> object:
    return "inf" if value >= INF_DISTANCE else value
