"""Reusable event-cache artifacts for promotion-regret characterization."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from event_builder import BlockRef, DemandEvent


EVENT_CACHE_VERSION = "event_cache_v3_original_block_ids_plus_int_map"


def write_event_cache(root: str | Path, events: Sequence[DemandEvent]) -> Dict[str, object]:
    """Write deterministic per-request event artifacts.

    The simulation path keeps the original string block IDs so that old and new
    characterization runs have identical deterministic tie behavior. Each
    request artifact also includes a compact integer map for downstream tooling.
    An existing manifest is returned as-is without checking the supplied events
    or the cached payload hashes; callers must verify them before reusing it.
    """

    root = Path(root)
    if root.exists() and (root / "event_cache_manifest.json").exists():
        return json.loads((root / "event_cache_manifest.json").read_text(encoding="utf-8"))
    if root.exists():
        raise FileExistsError(f"event cache target exists without a manifest: {root}")
    tmp_root = root.with_name(f"{root.name}.tmp_{os.getpid()}")
    if tmp_root.exists():
        raise FileExistsError(f"temporary event cache target already exists: {tmp_root}")
    tmp_root.mkdir(parents=True, exist_ok=False)

    request_ids = sorted({event.request_id for event in events}, key=request_sort_key)
    rows: List[Dict[str, object]] = []
    for request_id in request_ids:
        request_events = [event for event in events if event.request_id == request_id]
        request_dir = tmp_root / f"request_{int(request_id):03d}" if request_id.isdigit() else tmp_root / f"request_{request_id}"
        request_dir.mkdir(parents=True, exist_ok=False)
        block_ids = sorted({block for event in request_events for block in event.block_refs})
        block_id_to_int = {block_id: idx for idx, block_id in enumerate(block_ids)}
        event_rows = [event_to_dict(event, block_id_to_int) for event in request_events]
        events_path = request_dir / "events.jsonl"
        block_map_path = request_dir / "block_id_map.json"
        metadata_path = request_dir / "metadata.json"
        write_jsonl(events_path, event_rows)
        write_json(block_map_path, block_id_to_int)
        metadata = {
            "event_cache_version": EVENT_CACHE_VERSION,
            "request_id": request_id,
            "events": len(request_events),
            "unique_blocks": len(block_ids),
            "event_checksum": sha256_file(events_path),
            "block_map_checksum": sha256_file(block_map_path),
        }
        write_json(metadata_path, metadata)
        artifact_checksum = sha256_text(
            json.dumps(
                {
                    "metadata": metadata,
                    "events_sha256": metadata["event_checksum"],
                    "block_map_sha256": metadata["block_map_checksum"],
                },
                sort_keys=True,
            )
        )
        rows.append(
            {
                "request_id": request_id,
                "artifact_dir": str(request_dir.relative_to(tmp_root)),
                "events": len(request_events),
                "unique_blocks": len(block_ids),
                "event_checksum": metadata["event_checksum"],
                "block_map_checksum": metadata["block_map_checksum"],
                "artifact_checksum": artifact_checksum,
            }
        )

    manifest_path = tmp_root / "event_cache_manifest.csv"
    write_csv(manifest_path, rows)
    suite_manifest = {
        "event_cache_version": EVENT_CACHE_VERSION,
        "requests": len(request_ids),
        "events": len(events),
        "manifest_checksum": sha256_file(manifest_path),
        "request_artifacts": rows,
    }
    suite_manifest["suite_checksum"] = sha256_text(json.dumps(suite_manifest, sort_keys=True))
    write_json(tmp_root / "event_cache_manifest.json", suite_manifest)
    tmp_root.rename(root)
    return suite_manifest


def read_event_cache(root: str | Path) -> List[DemandEvent]:
    root = Path(root)
    manifest = json.loads((root / "event_cache_manifest.json").read_text(encoding="utf-8"))
    events: List[DemandEvent] = []
    for row in manifest["request_artifacts"]:
        request_dir = root / row["artifact_dir"]
        event_rows = read_jsonl(request_dir / "events.jsonl")
        events.extend(event_from_dict(item) for item in event_rows)
    events.sort(key=lambda event: event.global_index)
    return events


def event_to_dict(event: DemandEvent, block_id_to_int: Dict[str, int]) -> Dict[str, object]:
    row = asdict(event)
    row["demand_blocks"] = list(event.demand_blocks)
    row["write_blocks"] = list(event.write_blocks)
    row["new_page_birth_blocks"] = list(event.new_page_birth_blocks)
    row["partial_page_update_blocks"] = list(event.partial_page_update_blocks)
    row["kv_heads"] = list(event.kv_heads)
    row["block_refs"] = {key: asdict(value) for key, value in event.block_refs.items()}
    row["demand_block_int_ids"] = [block_id_to_int[block] for block in event.demand_blocks]
    row["write_block_int_ids"] = [block_id_to_int[block] for block in event.write_blocks]
    row["new_page_birth_block_int_ids"] = [block_id_to_int[block] for block in event.new_page_birth_blocks]
    return row


def event_from_dict(row: Dict[str, object]) -> DemandEvent:
    block_refs = {
        key: BlockRef(
            request_id=str(value["request_id"]),
            layer_id=int(value["layer_id"]),
            kv_head_id=int(value["kv_head_id"]),
            logical_page_index=int(value["logical_page_index"]),
        )
        for key, value in row["block_refs"].items()
    }
    return DemandEvent(
        event_id=str(row["event_id"]),
        global_index=int(row["global_index"]),
        request_id=str(row["request_id"]),
        decode_step=int(row["decode_step"]),
        layer_id=int(row["layer_id"]),
        demand_blocks=tuple(row["demand_blocks"]),
        block_refs=block_refs,
        write_blocks=tuple(row["write_blocks"]),
        new_page_birth_blocks=tuple(row["new_page_birth_blocks"]),
        partial_page_update_blocks=tuple(row["partial_page_update_blocks"]),
        raw_query_head_row_count=int(row["raw_query_head_row_count"]),
        unique_kv_block_count=int(row["unique_kv_block_count"]),
        event_deduplication_ratio=float(row["event_deduplication_ratio"]),
        current_universe_size=int(row["current_universe_size"]),
        newest_logical_page_index=int(row["newest_logical_page_index"]),
        newest_valid_tokens=int(row["newest_valid_tokens"]),
        kv_heads=tuple(int(item) for item in row["kv_heads"]),
        page_size_tokens=int(row["page_size_tokens"]),
        page_budget=int(row["page_budget"]),
        block_bytes=int(row["block_bytes"]),
        workload_class=str(row.get("workload_class", "unknown")),
        sample_id=str(row.get("sample_id", "unknown")),
        context_length_target=int(row.get("context_length_target", 0)),
        input_tokens=int(row.get("input_tokens", 0)),
        prompt_hash=str(row.get("prompt_hash", "")),
        trace_source=str(row.get("trace_source", "quest_reference")),
        trace_semantics=str(row.get("trace_semantics", "demand_access")),
    )


def request_sort_key(value: str) -> tuple[int, str]:
    try:
        return (int(value), value)
    except ValueError:
        return (10**9, value)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
