"""Synthetic trace generation and flexible trace loading."""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class KVBlock:
    """A simulated KV token/block.

    A block can represent one token or a small contiguous KV chunk. The
    simulator only assumes it has a score, size, and optional future-use hints.
    """

    block_id: str
    request_id: int
    position: int
    age: int
    layer_id: int
    head_id: int
    score: float
    size_bytes: int
    future_access_count: int
    future_reuse_distance: float
    token_id: Optional[int] = None
    risk: float = 0.0
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def generate_synthetic_trace(
    num_blocks: int,
    num_requests: int,
    seed: int = 0,
    num_layers: int = 16,
    num_heads: int = 16,
    block_size_bytes: int = 4096,
) -> List[KVBlock]:
    """Generate synthetic KV blocks.

    Scores correlate with future access on purpose, so score-based policies
    should usually beat random. The generator mixes recency, request-specific
    hot regions, and light noise.
    """

    rng = random.Random(seed)
    blocks: List[KVBlock] = []
    num_requests = max(1, num_requests)

    hot_centers = {
        req: rng.randint(0, max(1, num_blocks // num_requests))
        for req in range(num_requests)
    }

    for idx in range(num_blocks):
        request_id = idx % num_requests
        local_pos = idx // num_requests
        layer_id = rng.randrange(num_layers)
        head_id = rng.randrange(num_heads)
        age = max(0, (num_blocks // num_requests) - local_pos)

        center = hot_centers[request_id]
        locality = math.exp(-abs(local_pos - center) / max(1.0, num_blocks / (8 * num_requests)))
        recency = 1.0 / math.sqrt(1.0 + age)
        layer_bias = 0.4 + 0.6 * ((layer_id + 1) / num_layers)
        noise = rng.random() * 0.12
        score = max(0.0, min(1.0, 0.55 * locality + 0.3 * recency + 0.15 * layer_bias + noise))

        lam = 0.2 + score * 7.5
        future_access_count = int(max(0, rng.gauss(lam, 1.2 + score)))
        if rng.random() < score:
            future_access_count += rng.randint(1, 4)
        future_reuse_distance = max(1.0, (1.0 - score) * 500.0 + rng.random() * 50.0)

        blocks.append(
            KVBlock(
                block_id=f"b{idx}",
                request_id=request_id,
                token_id=local_pos,
                position=local_pos,
                age=age,
                layer_id=layer_id,
                head_id=head_id,
                score=score,
                size_bytes=block_size_bytes,
                future_access_count=future_access_count,
                future_reuse_distance=future_reuse_distance,
                risk=max(0.0, 1.0 - score),
                confidence=0.5 + 0.5 * score,
            )
        )
    return blocks


def load_trace(
    path: str | Path,
    default_size_bytes: int = 4096,
    require_semantics: str | None = None,
    allow_unknown_semantics: bool = False,
) -> List[KVBlock]:
    """Load JSONL or CSV traces, filling missing optional fields.

    Block IDs fall back to request, layer, head and page fields, with the row
    index used when position is missing or an identifier cannot be parsed.
    Missing scores default to 0.0 and future hints to no known future access.
    Semantics are checked only when require_semantics is set and
    allow_unknown_semantics is false; the override skips the check entirely.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".jsonl":
        rows = _load_jsonl(path)
    elif path.suffix.lower() == ".csv":
        rows = _load_csv(path)
    else:
        raise ValueError(f"Trace must be .jsonl or .csv, got {path.suffix}")
    if require_semantics and not allow_unknown_semantics:
        validate_trace_semantics(rows, require_semantics)
    return [_row_to_block(row, idx, default_size_bytes) for idx, row in enumerate(rows)]


def validate_trace_semantics(rows: List[Dict[str, object]], expected: str = "demand_access") -> None:
    """Reject traces whose rows do not declare the required event semantics."""

    bad = []
    for idx, row in enumerate(rows):
        semantics = str(row.get("trace_semantics", "")).strip()
        if semantics != expected:
            bad.append((idx, semantics or "<missing>"))
        if len(bad) >= 5:
            break
    if bad:
        examples = ", ".join(f"row {idx}: {semantics}" for idx, semantics in bad)
        raise ValueError(
            f"Trace rows must declare trace_semantics={expected!r}; "
            f"found incompatible rows ({examples}). Use the diagnostic override only for non-scientific debugging."
        )


def _load_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_csv(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _row_to_block(row: Dict[str, object], idx: int, default_size_bytes: int) -> KVBlock:
    def get_int(name: str, default: int) -> int:
        value = row.get(name, default)
        return default if value in ("", None) else int(float(value))

    def get_float(name: str, default: float) -> float:
        value = row.get(name, default)
        return default if value in ("", None) else float(value)

    block_id = str(
        row.get("content_block_id")
        or row.get("logical_kv_block_id")
        or row.get("block_id")
        or row.get("id")
        or _stable_content_block_id(row, idx)
    )
    token_raw = row.get("token_id")
    token_id = None if token_raw in ("", None) else int(float(token_raw))
    position = get_int("position", get_int("token_position", get_int("logical_page_index", idx)))

    return KVBlock(
        block_id=block_id,
        request_id=get_int("request_id", 0),
        token_id=token_id,
        position=position,
        age=get_int("age", 0),
        layer_id=get_int("layer_id", 0),
        head_id=get_int("head_id", get_int("kv_head_id", 0)),
        score=get_float("score", 0.0),
        size_bytes=get_int("block_bytes", get_int("size_bytes", default_size_bytes)),
        future_access_count=get_int("future_selected_count", get_int("future_access_count", 0)),
        future_reuse_distance=get_float("future_reuse_distance", 1.0e9),
        risk=get_float("risk", 0.0),
        confidence=get_float("confidence", 1.0),
    )


def _stable_content_block_id(row: Dict[str, object], idx: int) -> str:
    try:
        request_id = row.get("request_id", 0)
        layer_id = int(float(row.get("layer_id", 0)))
        kv_head_id = int(float(row.get("kv_head_id", row.get("head_id", 0))))
        page_index = int(float(row.get("logical_page_index", row.get("token_position", idx))))
        return f"r{request_id}_l{layer_id}_kv{kv_head_id}_p{page_index}"
    except (TypeError, ValueError):
        return f"b{idx}"


def write_placement_trace(
    path: str | Path,
    blocks: Iterable[KVBlock],
    placement: Dict[str, str],
) -> None:
    """Write one row per block with assigned tier."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "block_id",
        "request_id",
        "token_id",
        "position",
        "age",
        "layer_id",
        "head_id",
        "score",
        "size_bytes",
        "future_access_count",
        "future_reuse_distance",
        "risk",
        "confidence",
        "tier",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for block in blocks:
            row = block.to_dict()
            row["tier"] = placement[block.block_id]
            writer.writerow(row)
