"""Frozen traffic and placement-opportunity formulas."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Sequence

from load_frozen_inputs import FrozenVariant


def bytes_per_generated_token(lru_h2d_blocks: int, block_bytes: int, generated_tokens: int) -> float:
    if lru_h2d_blocks < 0 or block_bytes <= 0 or generated_tokens <= 0:
        raise ValueError("invalid traffic normalization input")
    return (lru_h2d_blocks * block_bytes) / generated_tokens


def blocks_per_generated_token(lru_h2d_blocks: int, generated_tokens: int) -> float:
    if lru_h2d_blocks < 0 or generated_tokens <= 0:
        raise ValueError("invalid block/token normalization input")
    return lru_h2d_blocks / generated_tokens


def bytes_per_sparse_event(lru_h2d_blocks: int, block_bytes: int, sparse_layer_events: int) -> float:
    if lru_h2d_blocks < 0 or block_bytes <= 0 or sparse_layer_events <= 0:
        raise ValueError("invalid event normalization input")
    return (lru_h2d_blocks * block_bytes) / sparse_layer_events


def blocks_per_selected_demand(lru_h2d_blocks: int, selected_demand_occurrences: int) -> float:
    if lru_h2d_blocks < 0 or selected_demand_occurrences <= 0:
        raise ValueError("invalid demand normalization input")
    return lru_h2d_blocks / selected_demand_occurrences


def belady_headroom(lru_h2d_blocks: int, belady_h2d_blocks: int) -> float:
    """Return (LRU - Belady) / LRU for positive LRU page-fetch counts."""
    if lru_h2d_blocks <= 0 or not 0 <= belady_h2d_blocks <= lru_h2d_blocks:
        raise ValueError("invalid LRU/Belady counts")
    return (lru_h2d_blocks - belady_h2d_blocks) / lru_h2d_blocks


def removable_fraction(lru_h2d_blocks: int, demand_floor_h2d_blocks: int) -> float:
    """Return excess over the infinite-retention floor as a fraction of LRU.

    The historical field name does not imply that the full excess can be
    eliminated by a policy operating at the same finite capacity as LRU.
    """
    if lru_h2d_blocks <= 0 or not 0 <= demand_floor_h2d_blocks <= lru_h2d_blocks:
        raise ValueError("invalid LRU/demand-floor counts")
    return (lru_h2d_blocks - demand_floor_h2d_blocks) / lru_h2d_blocks


def oracle_efficiency(lru_h2d_blocks: int, belady_h2d_blocks: int, demand_floor_h2d_blocks: int) -> float | None:
    """Divide the LRU-to-Belady gap by LRU excess over the floor.

    Return None when LRU equals the floor. Callers must validate the Belady
    count and the ordering of all three counts; this helper checks only that
    the floor does not exceed LRU.
    """
    denominator = lru_h2d_blocks - demand_floor_h2d_blocks
    if denominator < 0:
        raise ValueError("demand floor exceeds LRU")
    if denominator == 0:
        return None
    return (lru_h2d_blocks - belady_h2d_blocks) / denominator


def normalize_variant(row: FrozenVariant) -> dict[str, Any]:
    output = asdict(row)
    output.update({
        "lru_h2d_bytes": row.lru_h2d_blocks * row.block_bytes,
        "belady_h2d_bytes": row.belady_h2d_blocks * row.block_bytes,
        "demand_floor_h2d_bytes": row.demand_floor_h2d_blocks * row.block_bytes,
        "h2d_bytes_per_generated_token": bytes_per_generated_token(row.lru_h2d_blocks, row.block_bytes, row.generated_tokens),
        "h2d_blocks_per_generated_token": blocks_per_generated_token(row.lru_h2d_blocks, row.generated_tokens),
        "h2d_bytes_per_sparse_layer_event": bytes_per_sparse_event(row.lru_h2d_blocks, row.block_bytes, row.sparse_layer_events),
        "h2d_blocks_per_selected_demand_block": blocks_per_selected_demand(row.lru_h2d_blocks, row.selected_demand_block_occurrences),
        "belady_headroom": belady_headroom(row.lru_h2d_blocks, row.belady_h2d_blocks),
        "removable_fraction": removable_fraction(row.lru_h2d_blocks, row.demand_floor_h2d_blocks),
        "oracle_efficiency": oracle_efficiency(row.lru_h2d_blocks, row.belady_h2d_blocks, row.demand_floor_h2d_blocks),
        "context_over_k_bound": row.context_tokens / row.k_bound,
    })
    return output


def normalize_variants(rows: Sequence[FrozenVariant]) -> list[dict[str, Any]]:
    output = [normalize_variant(row) for row in rows]
    if len({row["variant_id"] for row in output}) != len(output):
        raise ValueError("duplicate normalized variant")
    return output

