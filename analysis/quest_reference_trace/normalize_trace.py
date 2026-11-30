"""Normalize raw Quest reference query-head rows to KV-head page demand rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from trace_writer import write_json, write_jsonl


KEY_FIELDS = ("request_id", "decode_step", "layer_id", "kv_head_id", "logical_page_index")
EVENT_FIELDS = ("request_id", "decode_step", "layer_id", "kv_head_id")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize Quest reference raw trace.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_jsonl(Path(args.input))
    normalized, summary = normalize_rows(rows)
    write_jsonl(args.output, normalized)
    write_json(args.summary, summary)
    print(f"raw_rows={summary['raw_rows']}")
    print(f"normalized_rows={summary['normalized_rows']}")
    print(f"gqa_dedup_ratio={summary['gqa_dedup_ratio']:.6f}")
    return 0


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize_rows(rows: List[Dict[str, object]]):
    grouped: Dict[Tuple[object, ...], List[Dict[str, object]]] = defaultdict(list)
    event_traced_indices: Dict[Tuple[object, ...], Set[int]] = defaultdict(set)
    event_consumer_indices: Dict[Tuple[object, ...], Set[int]] = defaultdict(set)
    for row in rows:
        grouped[tuple(row[field] for field in KEY_FIELDS)].append(row)
        event_key = tuple(row[field] for field in EVENT_FIELDS)
        event_traced_indices[event_key].update(parse_index_list(row.get("traced_indices", "")))
        event_consumer_indices[event_key].update(parse_index_list(row.get("consumer_indices", "")))

    normalized = []
    for key in sorted(grouped):
        group = grouped[key]
        base = dict(group[0])
        query_heads = sorted({int(row["query_head_id"]) for row in group})
        scores = [row.get("selection_score") for row in group if row.get("selection_score") is not None]
        score_values = [float(score) for score in scores if score != ""]
        traced_sets = {str(row.get("traced_indices", "")) for row in group}
        consumer_sets = {str(row.get("consumer_indices", "")) for row in group}
        event_key = tuple(base[field] for field in EVENT_FIELDS)
        traced_union = sorted(event_traced_indices[event_key])
        consumer_union = sorted(event_consumer_indices[event_key])
        base.update(
            {
                "query_head_ids": json.dumps(query_heads),
                "duplicate_query_head_rows": len(group) - 1,
                "selection_score_max": max(score_values) if score_values else "",
                "selection_score_mean": sum(score_values) / len(score_values) if score_values else "",
                "raw_query_head_row_count": len(group),
                "traced_indices": json.dumps(traced_union),
                "consumer_indices": json.dumps(consumer_union),
                "trace_consumer_sets_consistent": str(traced_union == consumer_union).lower(),
                "raw_trace_set_variants": len(traced_sets),
                "raw_consumer_set_variants": len(consumer_sets),
            }
        )
        normalized.append(base)

    checksum = hashlib.sha256(
        "\n".join(json.dumps(row, sort_keys=True) for row in normalized).encode("utf-8")
    ).hexdigest()
    raw_events = {(row["request_id"], row["decode_step"], row["layer_id"], row["query_head_id"]) for row in rows}
    normalized_events = {(row["request_id"], row["decode_step"], row["layer_id"], row["kv_head_id"]) for row in normalized}
    summary = {
        "raw_rows": len(rows),
        "normalized_rows": len(normalized),
        "raw_query_head_events": len(raw_events),
        "normalized_kv_head_events": len(normalized_events),
        "gqa_dedup_ratio": len(rows) / max(1, len(normalized)),
        "checksum": checksum,
        "trace_semantics_values": sorted({str(row.get("trace_semantics", "")) for row in normalized}),
        "trace_source_values": sorted({str(row.get("trace_source", "")) for row in normalized}),
        "execution_mode_values": sorted({str(row.get("execution_mode", "")) for row in normalized}),
    }
    return normalized, summary


def parse_index_list(value: object) -> List[int]:
    if value in ("", None):
        return []
    if isinstance(value, list):
        return [int(item) for item in value]
    if isinstance(value, str):
        parsed = json.loads(value)
        return [int(item) for item in parsed]
    return [int(value)]


if __name__ == "__main__":
    raise SystemExit(main())
