"""Add approximate future-reuse labels to TriAttention trace dumps."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


FUTURE_FIELDS = [
    "future_selected_count",
    "future_selected_binary",
    "future_first_reuse_distance",
    "future_last_reuse_distance",
    "future_reuse_distance",
    "future_score_sum",
    "future_score_max",
    "future_score_mean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add approximate future-reuse labels to TriAttention traces")
    parser.add_argument("--input", required=True, help="Input JSONL or CSV trace")
    parser.add_argument("--output", required=True, help="Output JSONL or CSV trace")
    parser.add_argument("--format", choices=["jsonl", "csv", "auto"], default="auto", help="Output format")
    parser.add_argument("--key", choices=["block_id", "token_position"], default="token_position")
    parser.add_argument(
        "--group-by",
        default="request_id,layer_id,kv_head_id",
        help="Comma-separated grouping fields. Use an empty string to group only by --key.",
    )
    parser.add_argument(
        "--horizons",
        default="1,4,16,64",
        help="Comma-separated future-step horizons for future_selector_utility_h* labels.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    input_format = infer_format(input_path, args.format)
    output_format = infer_format(output_path, args.format)
    group_by = [item.strip() for item in args.group_by.split(",") if item.strip()]
    horizons = [int(item.strip()) for item in args.horizons.split(",") if item.strip()]

    rows = read_trace(input_path, input_format)
    labeled = add_future_labels(rows, key=args.key, group_by=group_by, horizons=horizons)
    sanity_check(rows, labeled)
    write_trace(output_path, labeled, output_format)
    print(f"Read {len(rows)} rows from {input_path}")
    print(f"Wrote labeled trace to {output_path}")
    print(
        f"Format: input={input_format}, output={output_format}; "
        f"key: {args.key}; group_by: {','.join(group_by) if group_by else '(none)'}; "
        f"horizons: {','.join(str(h) for h in horizons)}"
    )
    return 0


def infer_format(path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".csv":
        return "csv"
    raise ValueError("Cannot infer output format; use --format jsonl or --format csv")


def read_trace(path: Path, input_format: str) -> List[Dict[str, object]]:
    if input_format == "jsonl":
        rows: List[Dict[str, object]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if input_format == "csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported input trace format: {input_format}")


def write_trace(path: Path, rows: List[Dict[str, object]], output_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "jsonl":
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return
    if output_format == "csv":
        fieldnames = ordered_fieldnames(rows)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return
    raise ValueError(f"Unsupported output format: {output_format}")


def add_future_labels(
    rows: List[Dict[str, object]],
    *,
    key: str,
    group_by: Sequence[str],
    horizons: Sequence[int] = (1, 4, 16, 64),
) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[object, ...], List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[identity_for_row(row, key=key, group_by=group_by)].append(idx)

    labels_by_index: Dict[int, Dict[str, object]] = {}
    for indices in grouped.values():
        # Preserve deterministic behavior even if traces arrive slightly out of order.
        ordered = sorted(indices, key=lambda idx: (to_int(rows[idx].get("step"), 0), idx))
        for current_idx in ordered:
            current_step = to_int(rows[current_idx].get("step"), 0)
            future_indices = [
                idx for idx in ordered if to_int(rows[idx].get("step"), 0) > current_step
            ]
            selected_future = [
                idx for idx in future_indices if to_bool(rows[idx].get("selected", False))
            ]
            future_steps = [to_int(rows[idx].get("step"), 0) for idx in selected_future]
            future_scores = [to_float(rows[idx].get("score"), 0.0) for idx in future_indices]
            horizon_labels = {
                f"future_selector_utility_h{int(horizon)}": sum(
                    1
                    for idx in selected_future
                    if 0 < to_int(rows[idx].get("step"), 0) - current_step <= int(horizon)
                )
                for horizon in horizons
            }

            if future_steps:
                first_distance = min(future_steps) - current_step
                last_distance = max(future_steps) - current_step
            else:
                first_distance = -1
                last_distance = -1

            if future_scores:
                score_sum = sum(future_scores)
                score_max = max(future_scores)
                score_mean = score_sum / len(future_scores)
            else:
                score_sum = 0.0
                score_max = 0.0
                score_mean = 0.0

            future_selected_count = len(selected_future)
            labels_by_index[current_idx] = {
                "future_selected_count": future_selected_count,
                "future_selected_binary": int(future_selected_count > 0),
                "future_first_reuse_distance": first_distance,
                "future_last_reuse_distance": last_distance,
                "future_reuse_distance": first_distance,
                "future_score_sum": score_sum,
                "future_score_max": score_max,
                "future_score_mean": score_mean,
                **horizon_labels,
            }

    labeled: List[Dict[str, object]] = []
    for idx, row in enumerate(rows):
        enriched = dict(row)
        enriched.update(labels_by_index[idx])
        labeled.append(enriched)
    return labeled


def identity_for_row(row: Dict[str, object], *, key: str, group_by: Sequence[str]) -> Tuple[object, ...]:
    values = []
    for field in group_by:
        if field == "kv_head_id" and row.get(field, "") in ("", None):
            values.append(row.get("head_id", ""))
        else:
            values.append(row.get(field, ""))
    values.append(row.get(key, ""))
    return tuple(values)


def sanity_check(original: List[Dict[str, object]], labeled: List[Dict[str, object]]) -> None:
    if len(original) != len(labeled):
        raise ValueError(f"Output row count mismatch: {len(labeled)} != {len(original)}")
    for idx, row in enumerate(labeled):
        count = to_int(row.get("future_selected_count"), 0)
        first = to_int(row.get("future_first_reuse_distance"), -1)
        if count < 0:
            raise ValueError(f"future_selected_count is negative at row {idx}")
        if first != -1 and first <= 0:
            raise ValueError(f"future_first_reuse_distance must be -1 or positive at row {idx}")


def ordered_fieldnames(rows: List[Dict[str, object]]) -> List[str]:
    seen = []
    for row in rows:
        for key in row:
            if key not in seen:
                seen.append(key)
    for key in FUTURE_FIELDS:
        if key not in seen:
            seen.append(key)
    horizon_keys = sorted(
        {key for row in rows for key in row if key.startswith("future_selector_utility_h")},
        key=lambda value: int(value.rsplit("h", 1)[-1]),
    )
    for key in horizon_keys:
        if key not in seen:
            seen.append(key)
    return seen


def to_int(value: object, default: int) -> int:
    if value in ("", None):
        return default
    return int(float(value))


def to_float(value: object, default: float) -> float:
    if value in ("", None):
        return default
    return float(value)


def to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "selected"}


if __name__ == "__main__":
    raise SystemExit(main())
