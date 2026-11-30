"""Build event-atomic demand traces from Quest-reference normalized rows."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True, order=True)
class BlockRef:
    request_id: str
    layer_id: int
    kv_head_id: int
    logical_page_index: int

    @property
    def block_id(self) -> str:
        return f"r{self.request_id}_l{self.layer_id}_kv{self.kv_head_id}_p{self.logical_page_index}"


@dataclass
class RequestMetadata:
    request_id: str
    workload_class: str = "unknown"
    sample_id: str = "unknown"
    context_length_target: int = 0
    input_tokens: int = 0
    decode_steps: int = 0
    prompt_hash: str = ""
    output_hash: str = ""
    model_id: str = ""
    model_revision: str = ""
    source: str = ""
    valid: bool = True
    invalid_reason: str = ""


@dataclass
class DemandEvent:
    event_id: str
    global_index: int
    request_id: str
    decode_step: int
    layer_id: int
    demand_blocks: Tuple[str, ...]
    block_refs: Dict[str, BlockRef]
    write_blocks: Tuple[str, ...]
    new_page_birth_blocks: Tuple[str, ...]
    partial_page_update_blocks: Tuple[str, ...]
    raw_query_head_row_count: int
    unique_kv_block_count: int
    event_deduplication_ratio: float
    current_universe_size: int
    newest_logical_page_index: int
    newest_valid_tokens: int
    kv_heads: Tuple[int, ...]
    page_size_tokens: int
    page_budget: int
    block_bytes: int
    workload_class: str = "unknown"
    sample_id: str = "unknown"
    context_length_target: int = 0
    input_tokens: int = 0
    prompt_hash: str = ""
    trace_source: str = "quest_reference"
    trace_semantics: str = "demand_access"

    @property
    def domain_key(self) -> Tuple[str, int]:
        return (self.request_id, self.layer_id)

    @property
    def decode_band(self) -> str:
        if self.decode_step <= 15:
            return "decode_0_15"
        if self.decode_step <= 31:
            return "decode_16_31"
        if self.decode_step <= 63:
            return "decode_32_63"
        return "decode_64_plus"


def read_jsonl(path: str | Path) -> List[Dict[str, object]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_manifest(path: str | Path | None) -> Dict[str, RequestMetadata]:
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: Dict[str, RequestMetadata] = {}
    for row in rows:
        request_id = str(row.get("request_id", ""))
        if not request_id:
            continue
        status = str(row.get("status", "") or "")
        if status:
            valid = status == "COMPLETE_VALID"
        else:
            valid = str(row.get("valid", "true")).lower() not in {"false", "0", "no"}
        result[request_id] = RequestMetadata(
            request_id=request_id,
            workload_class=str(row.get("workload_class", "unknown") or "unknown"),
            sample_id=str(row.get("sample_id", "unknown") or "unknown"),
            context_length_target=to_int(row.get("context_length_target"), 0),
            input_tokens=to_int(row.get("input_tokens"), 0),
            decode_steps=to_int(row.get("decode_steps"), 0),
            prompt_hash=str(row.get("prompt_hash", "")),
            output_hash=str(row.get("output_hash", "")),
            model_id=str(row.get("model_id", "")),
            model_revision=str(row.get("model_revision", "")),
            source=str(row.get("source", "")),
            valid=valid,
            invalid_reason=str(row.get("invalid_reason", "")),
        )
    return result


def build_events_from_trace(
    trace_path: str | Path,
    manifest_path: str | Path | None = None,
) -> List[DemandEvent]:
    rows = read_jsonl(trace_path)
    validate_rows(rows)
    manifest = read_manifest(manifest_path)
    return build_events(rows, manifest)


def validate_rows(rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        raise ValueError("trace is empty")
    bad = []
    for idx, row in enumerate(rows):
        if str(row.get("trace_semantics", "")) != "demand_access":
            bad.append({"row": idx, "field": "trace_semantics", "value": row.get("trace_semantics")})
        if str(row.get("trace_source", "")) != "quest_reference":
            bad.append({"row": idx, "field": "trace_source", "value": row.get("trace_source")})
        if "request_id" not in row or "decode_step" not in row or "layer_id" not in row:
            bad.append({"row": idx, "field": "event_key", "value": "missing"})
        if "kv_head_id" not in row or "logical_page_index" not in row:
            bad.append({"row": idx, "field": "block_key", "value": "missing"})
        if len(bad) >= 8:
            break
    if bad:
        raise ValueError(f"invalid demand trace rows: {bad}")


def build_events(
    rows: Sequence[Dict[str, object]],
    manifest: Optional[Dict[str, RequestMetadata]] = None,
) -> List[DemandEvent]:
    manifest = manifest or {}
    grouped: Dict[Tuple[str, int, int], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (str(row["request_id"]), to_int(row["decode_step"], 0), to_int(row["layer_id"], 0))
        grouped[key].append(row)

    events: List[DemandEvent] = []
    for global_index, key in enumerate(sorted(grouped, key=event_sort_key)):
        request_id, decode_step, layer_id = key
        group = grouped[key]
        block_refs: Dict[str, BlockRef] = {}
        raw_rows = 0
        kv_heads: Set[int] = set()
        newest_page = -1
        newest_valid = 0
        page_size = 0
        page_budget = 0
        block_bytes = 0
        for row in group:
            raw_rows += max(1, to_int(row.get("raw_query_head_row_count"), 1))
            kv_head = to_int(row["kv_head_id"], 0)
            page = to_int(row["logical_page_index"], 0)
            kv_heads.add(kv_head)
            ref = BlockRef(request_id, layer_id, kv_head, page)
            block_refs[ref.block_id] = ref
            if page > newest_page:
                newest_page = page
                newest_valid = to_int(row.get("valid_tokens_in_page"), 0)
            elif page == newest_page:
                newest_valid = max(newest_valid, to_int(row.get("valid_tokens_in_page"), 0))
            page_size = max(page_size, to_int(row.get("page_size_tokens"), 0))
            page_budget = max(page_budget, to_int(row.get("page_budget"), 0))
            block_bytes = max(block_bytes, to_int(row.get("block_bytes"), to_int(row.get("per_kv_head_page_bytes"), 0)))
        sorted_kv_heads = tuple(sorted(kv_heads))
        demand_blocks = tuple(sorted(block_refs))
        write_refs = [BlockRef(request_id, layer_id, kv_head, newest_page) for kv_head in sorted_kv_heads]
        write_blocks = tuple(ref.block_id for ref in write_refs)
        for ref in write_refs:
            block_refs.setdefault(ref.block_id, ref)
        if newest_valid == 1:
            new_birth = write_blocks
            partial_update: Tuple[str, ...] = tuple()
        else:
            new_birth = tuple()
            partial_update = write_blocks
        meta = manifest.get(request_id, RequestMetadata(request_id=request_id))
        if not meta.valid:
            raise ValueError(f"request {request_id} is not COMPLETE_VALID in manifest: {meta.invalid_reason}")
        universe_size = len(sorted_kv_heads) * (newest_page + 1)
        unique_count = len(demand_blocks)
        event_id = f"req{request_id}_step{decode_step}_layer{layer_id}"
        events.append(
            DemandEvent(
                event_id=event_id,
                global_index=global_index,
                request_id=request_id,
                decode_step=decode_step,
                layer_id=layer_id,
                demand_blocks=demand_blocks,
                block_refs=block_refs,
                write_blocks=write_blocks,
                new_page_birth_blocks=tuple(sorted(new_birth)),
                partial_page_update_blocks=tuple(sorted(partial_update)),
                raw_query_head_row_count=raw_rows,
                unique_kv_block_count=unique_count,
                event_deduplication_ratio=raw_rows / max(1, unique_count),
                current_universe_size=universe_size,
                newest_logical_page_index=newest_page,
                newest_valid_tokens=newest_valid,
                kv_heads=sorted_kv_heads,
                page_size_tokens=page_size,
                page_budget=page_budget,
                block_bytes=block_bytes,
                workload_class=meta.workload_class,
                sample_id=meta.sample_id,
                context_length_target=meta.context_length_target,
                input_tokens=meta.input_tokens,
                prompt_hash=meta.prompt_hash,
            )
        )
    return events


def trace_checksum(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def event_statistics(events: Sequence[DemandEvent]) -> Dict[str, object]:
    if not events:
        return {
            "events": 0,
            "requests": 0,
            "k_peak": 0,
            "k_p95": 0,
            "content_universe_peak": 0,
            "block_bytes": 0,
        }
    sizes = sorted(event.unique_kv_block_count for event in events)
    return {
        "events": len(events),
        "requests": len({event.request_id for event in events}),
        "layers": len({event.layer_id for event in events}),
        "k_peak": max(sizes),
        "k_p95": percentile_nearest(sizes, 95),
        "content_universe_peak": max(event.current_universe_size for event in events),
        "block_bytes": max(event.block_bytes for event in events),
        "page_size_tokens": sorted({event.page_size_tokens for event in events}),
        "page_budgets": sorted({event.page_budget for event in events}),
        "decode_steps_max": max(event.decode_step for event in events),
    }


def write_event_statistics(path: str | Path, events: Sequence[DemandEvent]) -> None:
    fieldnames = [
        "event_id",
        "request_id",
        "workload_class",
        "sample_id",
        "context_length_target",
        "input_tokens",
        "decode_step",
        "decode_band",
        "layer_id",
        "raw_query_head_row_count",
        "unique_kv_block_count",
        "event_deduplication_ratio",
        "current_universe_size",
        "newest_logical_page_index",
        "newest_valid_tokens",
        "page_size_tokens",
        "page_budget",
        "block_bytes",
        "write_blocks",
        "new_page_birth_blocks",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for event in events:
            writer.writerow(
                {
                    "event_id": event.event_id,
                    "request_id": event.request_id,
                    "workload_class": event.workload_class,
                    "sample_id": event.sample_id,
                    "context_length_target": event.context_length_target,
                    "input_tokens": event.input_tokens,
                    "decode_step": event.decode_step,
                    "decode_band": event.decode_band,
                    "layer_id": event.layer_id,
                    "raw_query_head_row_count": event.raw_query_head_row_count,
                    "unique_kv_block_count": event.unique_kv_block_count,
                    "event_deduplication_ratio": event.event_deduplication_ratio,
                    "current_universe_size": event.current_universe_size,
                    "newest_logical_page_index": event.newest_logical_page_index,
                    "newest_valid_tokens": event.newest_valid_tokens,
                    "page_size_tokens": event.page_size_tokens,
                    "page_budget": event.page_budget,
                    "block_bytes": event.block_bytes,
                    "write_blocks": json.dumps(list(event.write_blocks)),
                    "new_page_birth_blocks": json.dumps(list(event.new_page_birth_blocks)),
                }
            )


def percentile_nearest(values: Sequence[int], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = int(round((percentile / 100.0) * (len(ordered) - 1)))
    return ordered[max(0, min(len(ordered) - 1, index))]


def event_sort_key(key: Tuple[str, int, int]) -> Tuple[int, str, int, int]:
    request_id, decode_step, layer_id = key
    try:
        request_numeric = int(request_id)
    except ValueError:
        request_numeric = 10**9
    return (request_numeric, request_id, decode_step, layer_id)


def to_int(value: object, default: int = 0) -> int:
    if value in ("", None):
        return default
    return int(float(value))


def write_csv(path: str | Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
