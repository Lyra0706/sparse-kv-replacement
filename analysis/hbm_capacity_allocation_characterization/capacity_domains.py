"""Base-domain discovery and exact event-atomic LRU replay for Experiment 3."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRIOR = REPO / "analysis" / "promotion_regret_characterization"
PUBLIC_V3 = PRIOR / "results_v3"
PUBLIC_CHARACTERIZATION = PUBLIC_V3 / "public_characterization"
EVENT_CACHE_ROOT = PUBLIC_CHARACTERIZATION / "event_cache"
RESULTS = HERE / "results"
BLOCK_BYTES = 4096
EXPECTED_EVENT_CACHE_SUITE = "66b1f6c5eafbdd19f8127e89f82d586327ea91eecfe50ace045dec8097691f01"
EXPECTED_EVENT_MANIFEST_JSON = "6dc2f759966f76aec833fe4f883f92e46ac3061edcfa4d9cfbe8ffb3d88837e0"
EXPECTED_EVENT_MANIFEST_CSV = "ce7f1871c9698ce96fa9a3d256c2eaca3e6ff38fa841acc1315751ca0bf58845"
EXPECTED_PUBLIC_TRACE_MANIFEST = "6e1daed947ab4abbe7cc2d8ba82345b52cb06ae1a967f96d873455591edd611e"
EXPECTED_PUBLIC_SUITE_MANIFEST = "4e28a71c5ac1da16ee520968a1e301df2a251541695a8a1aa04cc312447049d1"
EXPECTED_NORMALIZED_TRACE = "ffeaf899bab420c2c753de451c7d62837c2c72d9ab079c6ad01f464264c5f83a"

sys.path.insert(0, str(PRIOR))
from event_builder import DemandEvent  # noqa: E402
from event_cache import read_event_cache  # noqa: E402


@dataclass(frozen=True)
class DomainSpec:
    domain_id: str
    request_id: str
    layer_id: int
    workload_class: str
    dataset: str
    layer_band: str
    k_peak: int
    k_p95: int
    minimum_feasible_capacity: int
    maximum_logical_content_universe: int
    block_bytes: int
    demand_events: int
    demand_blocks: int
    generated_write_events: int
    generated_write_blocks: int
    input_tokens: int
    decode_steps: int

    def capacity_for_multiplier(self, multiplier: float) -> int:
        value = int(math.ceil(multiplier * self.k_peak))
        return max(self.minimum_feasible_capacity, min(4 * self.k_peak, value))

    def raw_capacities(self) -> range:
        return range(self.minimum_feasible_capacity, 4 * self.k_peak + 1)


@dataclass
class LRUState:
    resident: set[str] = field(default_factory=set)
    lru_mru_first: list[str] = field(default_factory=list)
    mandatory_newest: set[str] = field(default_factory=set)

    def clone(self) -> "LRUState":
        return LRUState(set(self.resident), list(self.lru_mru_first), set(self.mandatory_newest))


@dataclass(frozen=True)
class ReplayMetrics:
    domain_id: str
    request_id: str
    layer_id: int
    capacity: int
    start_step: int
    end_step: int
    events: int
    demand_blocks: int
    demand_hits: int
    demand_misses: int
    h2d_blocks: int
    h2d_bytes: int
    miss_fraction: float
    promotions: int
    evictions: int
    write_induced_evictions: int
    generated_write_events: int
    generated_write_blocks: int
    occupancy_mean: float
    occupancy_peak: int
    resize_induced_evictions: int = 0

    def as_row(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "request_id": self.request_id,
            "layer_id": self.layer_id,
            "capacity": self.capacity,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "events": self.events,
            "demand_blocks": self.demand_blocks,
            "demand_hits": self.demand_hits,
            "demand_misses": self.demand_misses,
            "h2d_blocks": self.h2d_blocks,
            "h2d_bytes": self.h2d_bytes,
            "miss_fraction": self.miss_fraction,
            "promotions": self.promotions,
            "evictions": self.evictions,
            "write_induced_evictions": self.write_induced_evictions,
            "generated_write_events": self.generated_write_events,
            "generated_write_blocks": self.generated_write_blocks,
            "occupancy_mean": self.occupancy_mean,
            "occupancy_peak": self.occupancy_peak,
            "resize_induced_evictions": self.resize_induced_evictions,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_frozen_inputs(*, verify_normalized_trace: bool = True) -> dict[str, Any]:
    checks = {
        "public_trace_manifest": (
            PUBLIC_V3 / "public_trace_manifest.json",
            EXPECTED_PUBLIC_TRACE_MANIFEST,
        ),
        "public_suite_manifest": (
            PUBLIC_V3 / "public_suite_manifest.json",
            EXPECTED_PUBLIC_SUITE_MANIFEST,
        ),
        "event_cache_manifest_json": (
            EVENT_CACHE_ROOT / "event_cache_manifest.json",
            EXPECTED_EVENT_MANIFEST_JSON,
        ),
        "event_cache_manifest_csv": (
            EVENT_CACHE_ROOT / "event_cache_manifest.csv",
            EXPECTED_EVENT_MANIFEST_CSV,
        ),
    }
    if verify_normalized_trace:
        checks["normalized_trace"] = (
            PUBLIC_V3 / "public_discovery_traces" / "normalized_discovery_trace.jsonl",
            EXPECTED_NORMALIZED_TRACE,
        )
    result: dict[str, Any] = {}
    failures: list[str] = []
    for name, (path, expected) in checks.items():
        actual = sha256_file(path)
        matches = actual == expected
        result[name] = {"path": str(path), "expected": expected, "actual": actual, "matches": matches}
        if not matches:
            failures.append(name)
    manifest = json.loads((EVENT_CACHE_ROOT / "event_cache_manifest.json").read_text(encoding="utf-8"))
    suite_matches = manifest.get("suite_checksum") == EXPECTED_EVENT_CACHE_SUITE
    result["event_cache_suite"] = {
        "expected": EXPECTED_EVENT_CACHE_SUITE,
        "actual": manifest.get("suite_checksum"),
        "matches": suite_matches,
    }
    if not suite_matches:
        failures.append("event_cache_suite")
    for artifact in manifest["request_artifacts"]:
        request_dir = EVENT_CACHE_ROOT / artifact["artifact_dir"]
        event_actual = sha256_file(request_dir / "events.jsonl")
        map_actual = sha256_file(request_dir / "block_id_map.json")
        if event_actual != artifact["event_checksum"] or map_actual != artifact["block_map_checksum"]:
            failures.append(f"request_{artifact['request_id']}")
    if failures:
        raise ValueError(f"frozen input checksum failure: {sorted(set(failures))}")
    return result


def load_public_events(*, verify_normalized_trace: bool = True) -> list[DemandEvent]:
    verify_frozen_inputs(verify_normalized_trace=verify_normalized_trace)
    events = read_event_cache(EVENT_CACHE_ROOT)
    if len(events) != 16128:
        raise ValueError(f"expected 16128 event-cache events, found {len(events)}")
    if any(event.block_bytes != BLOCK_BYTES for event in events):
        raise ValueError("public event cache contains unexpected block-byte accounting")
    return events


def group_events_by_domain(events: Sequence[DemandEvent]) -> dict[str, list[DemandEvent]]:
    grouped: dict[str, list[DemandEvent]] = {}
    for event in events:
        domain_id = make_domain_id(event.request_id, event.layer_id)
        grouped.setdefault(domain_id, []).append(event)
    for domain_events in grouped.values():
        domain_events.sort(key=lambda item: (item.decode_step, item.global_index))
    return dict(sorted(grouped.items(), key=lambda item: domain_sort_key(item[0])))


def make_domain_id(request_id: str, layer_id: int) -> str:
    request_name = f"r{int(request_id):03d}" if request_id.isdigit() else f"r{request_id}"
    return f"{request_name}_l{layer_id:03d}"


def parse_domain_id(domain_id: str) -> tuple[str, int]:
    request_part, layer_part = domain_id.rsplit("_l", 1)
    raw_request = request_part[1:]
    request_id = str(int(raw_request)) if raw_request.isdigit() else raw_request
    return request_id, int(layer_part)


def domain_sort_key(domain_id: str) -> tuple[int, str, int]:
    request_id, layer_id = parse_domain_id(domain_id)
    try:
        return int(request_id), request_id, layer_id
    except ValueError:
        return 10**9, request_id, layer_id


def dataset_by_request() -> dict[str, str]:
    path = PUBLIC_V3 / "public_suite_manifest.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {str(row["request_id"]): str(row["dataset"]) for row in csv.DictReader(handle)}


def build_domain_specs(events: Sequence[DemandEvent]) -> dict[str, DomainSpec]:
    grouped = group_events_by_domain(events)
    layers = sorted({event.layer_id for event in events})
    datasets = dataset_by_request()
    specs: dict[str, DomainSpec] = {}
    for domain_id, domain_events in grouped.items():
        first = domain_events[0]
        sizes = sorted(len(set(event.demand_blocks)) for event in domain_events)
        minimum = max(max(len(set(event.demand_blocks)), len(set(event.write_blocks))) for event in domain_events)
        generated_events = sum(bool(event.write_blocks) for event in domain_events)
        specs[domain_id] = DomainSpec(
            domain_id=domain_id,
            request_id=first.request_id,
            layer_id=first.layer_id,
            workload_class=first.workload_class,
            dataset=datasets[first.request_id],
            layer_band=layer_band(first.layer_id, layers),
            k_peak=max(sizes),
            k_p95=percentile_nearest_index(sizes, 95.0),
            minimum_feasible_capacity=minimum,
            maximum_logical_content_universe=max(event.current_universe_size for event in domain_events),
            block_bytes=max(event.block_bytes for event in domain_events),
            demand_events=len(domain_events),
            demand_blocks=sum(len(set(event.demand_blocks)) for event in domain_events),
            generated_write_events=generated_events,
            generated_write_blocks=sum(len(set(event.write_blocks)) for event in domain_events),
            input_tokens=first.input_tokens,
            decode_steps=max(event.decode_step for event in domain_events) + 1,
        )
    if len(specs) != 9 * 28:
        raise ValueError(f"expected 252 request-layer domains, found {len(specs)}")
    return specs


def percentile_nearest_index(values: Sequence[int], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = int(round((percentile / 100.0) * (len(ordered) - 1)))
    return ordered[max(0, min(len(ordered) - 1, index))]


def layer_band(layer_id: int, ordered_layers: Sequence[int]) -> str:
    index = list(ordered_layers).index(layer_id)
    if index < 10:
        return "early"
    if index < 19:
        return "middle"
    return "late"


def tie_priority(seed: int, block_id: str) -> tuple[str, str]:
    return hashlib.sha256(f"{seed}:{block_id}".encode("utf-8")).hexdigest(), block_id


def normalize_lru(state: LRUState) -> None:
    seen: set[str] = set()
    order: list[str] = []
    for block in state.lru_mru_first:
        if block in state.resident and block not in seen:
            seen.add(block)
            order.append(block)
    for block in sorted(state.resident):
        if block not in seen:
            order.append(block)
    state.lru_mru_first = order


def touch_lru_groups(state: LRUState, groups: Sequence[set[str]], seed: int) -> None:
    seen: set[str] = set()
    new_order: list[str] = []
    for group in groups:
        for block in sorted((item for item in group if item in state.resident), key=lambda item: tie_priority(seed, item)):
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


def evict_to_capacity(state: LRUState, capacity: int, protected: set[str]) -> int:
    normalize_lru(state)
    evictions = 0
    while len(state.resident) > capacity:
        candidates = [
            block for block in reversed(state.lru_mru_first)
            if block in state.resident and block not in protected
        ]
        if not candidates:
            break
        victim = candidates[0]
        state.resident.remove(victim)
        state.lru_mru_first.remove(victim)
        evictions += 1
    return evictions


def resize_state(state: LRUState, new_capacity: int) -> int:
    """Shrink by unchanged LRU while protecting newest generated pages; grow empty."""
    if new_capacity < len(state.mandatory_newest):
        raise ValueError("new capacity cannot hold mandatory newest generated pages")
    return evict_to_capacity(state, new_capacity, set(state.mandatory_newest))


def replay_domain(
    events: Sequence[DemandEvent],
    capacity: int,
    *,
    seed: int = 0,
    start_step: int = 0,
    end_step: int = 63,
    initial_state: LRUState | None = None,
    resize_before_replay: bool = False,
) -> tuple[ReplayMetrics, LRUState]:
    if not events:
        raise ValueError("cannot replay an empty domain")
    selected = [event for event in events if start_step <= event.decode_step <= end_step]
    first = events[0]
    domain_id = make_domain_id(first.request_id, first.layer_id)
    state = initial_state.clone() if initial_state is not None else LRUState()
    resize_evictions = resize_state(state, capacity) if resize_before_replay else 0
    totals = {
        "demand_blocks": 0,
        "demand_hits": 0,
        "demand_misses": 0,
        "h2d_blocks": 0,
        "promotions": 0,
        "evictions": 0,
        "write_induced_evictions": 0,
        "generated_write_events": 0,
        "generated_write_blocks": 0,
    }
    occupancies: list[int] = []
    for event in selected:
        demand = set(event.demand_blocks)
        writes = set(event.write_blocks)
        births = set(event.new_page_birth_blocks)
        if len(demand) > capacity or len(writes) > capacity:
            raise ValueError(
                f"infeasible capacity domain={domain_id} capacity={capacity} event={event.event_id} "
                f"demand={len(demand)} writes={len(writes)}"
            )
        normalize_lru(state)
        hits = demand & state.resident
        misses = demand - state.resident
        charged_misses = misses - births
        totals["demand_blocks"] += len(demand)
        totals["demand_hits"] += len(hits)
        totals["demand_misses"] += len(misses)
        totals["h2d_blocks"] += len(charged_misses)
        totals["promotions"] += len(charged_misses)

        state.resident.update(demand)
        totals["evictions"] += evict_to_capacity(state, capacity, demand)
        state.resident.update(writes)
        write_evictions = evict_to_capacity(state, capacity, writes)
        totals["evictions"] += write_evictions
        totals["write_induced_evictions"] += write_evictions
        if writes:
            totals["generated_write_events"] += 1
            totals["generated_write_blocks"] += len(writes)
            state.mandatory_newest = set(writes)
        touch_lru_groups(state, [writes, hits, charged_misses], seed)
        if len(state.resident) > capacity:
            raise AssertionError(f"event-atomic replay overflow in {domain_id}")
        if not writes.issubset(state.resident):
            raise AssertionError(f"mandatory generated write missing in {domain_id}")
        occupancies.append(len(state.resident))

    metrics = ReplayMetrics(
        domain_id=domain_id,
        request_id=first.request_id,
        layer_id=first.layer_id,
        capacity=capacity,
        start_step=start_step,
        end_step=end_step,
        events=len(selected),
        demand_blocks=totals["demand_blocks"],
        demand_hits=totals["demand_hits"],
        demand_misses=totals["demand_misses"],
        h2d_blocks=totals["h2d_blocks"],
        h2d_bytes=totals["h2d_blocks"] * BLOCK_BYTES,
        miss_fraction=totals["demand_misses"] / max(1, totals["demand_blocks"]),
        promotions=totals["promotions"],
        evictions=totals["evictions"],
        write_induced_evictions=totals["write_induced_evictions"],
        generated_write_events=totals["generated_write_events"],
        generated_write_blocks=totals["generated_write_blocks"],
        occupancy_mean=sum(occupancies) / max(1, len(occupancies)),
        occupancy_peak=max(occupancies, default=len(state.resident)),
        resize_induced_evictions=resize_evictions,
    )
    return metrics, state


def aggregate_metrics(metrics: Iterable[ReplayMetrics]) -> dict[str, Any]:
    rows = list(metrics)
    demand = sum(item.demand_blocks for item in rows)
    misses = sum(item.demand_misses for item in rows)
    events = sum(item.events for item in rows)
    return {
        "domains": len(rows),
        "events": events,
        "demand_blocks": demand,
        "demand_hits": sum(item.demand_hits for item in rows),
        "demand_misses": misses,
        "h2d_blocks": sum(item.h2d_blocks for item in rows),
        "h2d_bytes": sum(item.h2d_bytes for item in rows),
        "miss_fraction": misses / max(1, demand),
        "promotions": sum(item.promotions for item in rows),
        "evictions": sum(item.evictions for item in rows),
        "write_induced_evictions": sum(item.write_induced_evictions for item in rows),
        "generated_write_events": sum(item.generated_write_events for item in rows),
        "generated_write_blocks": sum(item.generated_write_blocks for item in rows),
        "resize_induced_evictions": sum(item.resize_induced_evictions for item in rows),
    }


def spec_to_row(spec: DomainSpec) -> dict[str, Any]:
    return {
        "base_cache_domain": "request_id,layer_id",
        "domain_id": spec.domain_id,
        "request_id": spec.request_id,
        "layer_id": spec.layer_id,
        "dataset": spec.dataset,
        "workload_class": spec.workload_class,
        "layer_band": spec.layer_band,
        "k_peak": spec.k_peak,
        "k_p95": spec.k_p95,
        "minimum_feasible_capacity": spec.minimum_feasible_capacity,
        "maximum_logical_content_universe": spec.maximum_logical_content_universe,
        "block_bytes": spec.block_bytes,
        "demand_events": spec.demand_events,
        "demand_blocks": spec.demand_blocks,
        "generated_write_events": spec.generated_write_events,
        "generated_write_blocks": spec.generated_write_blocks,
        "input_tokens": spec.input_tokens,
        "decode_steps": spec.decode_steps,
    }


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = [dict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(materialized)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

