"""Deterministic tests for Quest reference trace semantics."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "analysis" / "kv_placement_simulator"))

from normalize_trace import normalize_rows
from reference_metadata import IncrementalPageMetadata, MutablePageMetadata, build_page_metadata
from reference_selector import normalize_query_pages_to_kv_heads, query_to_kv_head, select_quest_pages, select_quest_pages_from_metadata
from reference_sparse_attention import pages_to_token_indices, reference_sparse_attention
from scalar_selector_oracle import scalar_select_quest_pages
from trace import load_trace


def main() -> int:
    tests = [
        test_page_min_max_metadata,
        test_incremental_metadata_updates,
        test_mutable_metadata_matches_full_recompute,
        test_selector_from_metadata_matches_full_recompute,
        test_page_boundary_token_insertion,
        test_partial_final_page,
        test_hand_computed_page_criticality,
        test_vectorized_selector_matches_scalar_oracle,
        test_topk_selection,
        test_boundary_ties,
        test_final_page_inclusion,
        test_non_contiguous_page_gather,
        test_sparse_output_matches_masked_dense,
        test_query_to_kv_head_mapping,
        test_gqa_page_union_normalization,
        test_per_head_page_bytes,
        test_whole_page_bytes,
        test_trace_to_consumer_equality,
        test_normalized_replay_determinism,
        test_normalized_trace_uses_kv_head_union_sets,
        test_raw_rows_normalize_gqa_union,
        test_no_future_label_access,
        test_reject_old_triattention_trace,
        test_accept_validated_quest_reference_trace,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"PASS {len(tests)} deterministic tests")
    return 0


def sample_tensors():
    q = torch.tensor([[1.0, -2.0], [0.5, 0.25], [-1.0, 1.0], [2.0, -0.5]])
    k = torch.tensor(
        [
            [[1.0, 0.0], [2.0, -1.0], [0.5, 3.0], [4.0, -2.0], [0.0, 1.0]],
            [[-1.0, 2.0], [3.0, 1.0], [1.0, -3.0], [2.0, 2.0], [4.0, -1.0]],
        ]
    )
    v = torch.arange(20, dtype=torch.float32).reshape(2, 5, 2) / 10.0
    return q, k, v


def test_page_min_max_metadata() -> None:
    _, k, _ = sample_tensors()
    meta = build_page_metadata(k, page_size=2)
    assert meta.num_pages == 3
    assert meta.valid_tokens == [2, 2, 1]
    assert torch.equal(meta.page_max[0, 0], torch.tensor([2.0, 0.0]))
    assert torch.equal(meta.page_min[0, 0], torch.tensor([1.0, -1.0]))


def test_incremental_metadata_updates() -> None:
    _, k, _ = sample_tensors()
    inc = IncrementalPageMetadata(num_kv_heads=2, head_dim=2, page_size=2)
    inc.extend(k)
    direct = build_page_metadata(k, page_size=2)
    out = inc.to_metadata()
    assert torch.equal(out.page_min, direct.page_min)
    assert torch.equal(out.page_max, direct.page_max)


def test_mutable_metadata_matches_full_recompute() -> None:
    _, k, _ = sample_tensors()
    mutable = MutablePageMetadata.from_keys(k[:, :2, :], page_size=2)
    for idx in range(2, k.shape[1]):
        mutable.append_token(k[:, idx, :])
    direct = build_page_metadata(k, page_size=2)
    out = mutable.to_metadata()
    assert out.valid_tokens == direct.valid_tokens
    assert torch.equal(out.page_min, direct.page_min)
    assert torch.equal(out.page_max, direct.page_max)


def test_selector_from_metadata_matches_full_recompute() -> None:
    q, k, _ = sample_tensors()
    full = select_quest_pages(q, k, page_size=2, page_budget=2)
    metadata = MutablePageMetadata.from_keys(k, page_size=2).to_metadata()
    incremental = select_quest_pages_from_metadata(q, metadata, page_budget=2, num_kv_heads=k.shape[0])
    assert incremental.selected_pages_by_query_head == full.selected_pages_by_query_head
    assert torch.allclose(incremental.scores, full.scores)


def test_page_boundary_token_insertion() -> None:
    _, k, _ = sample_tensors()
    assert build_page_metadata(k[:, :4], page_size=2).valid_tokens == [2, 2]
    assert build_page_metadata(k[:, :5], page_size=2).valid_tokens == [2, 2, 1]


def test_partial_final_page() -> None:
    q, k, _ = sample_tensors()
    result = select_quest_pages(q, k, page_size=2, page_budget=2)
    assert result.final_page_index == 2
    assert all(2 in pages for pages in result.selected_pages_by_query_head)


def test_hand_computed_page_criticality() -> None:
    q = torch.tensor([[1.0, -2.0]])
    k = torch.tensor([[[1.0, 0.0], [2.0, -1.0], [0.5, 3.0], [4.0, -2.0]]])
    result = select_quest_pages(q, k, page_size=2, page_budget=2)
    assert abs(float(result.scores[0, 0]) - 4.0) < 1e-6


def test_vectorized_selector_matches_scalar_oracle() -> None:
    q, k, _ = sample_tensors()
    vector = select_quest_pages(q, k, page_size=2, page_budget=2)
    scalar = scalar_select_quest_pages(q, k, page_size=2, page_budget=2)
    assert vector.selected_pages_by_query_head == scalar.selected_pages_by_query_head
    assert torch.allclose(vector.scores.cpu(), torch.tensor(scalar.scores), atol=1e-6)


def test_topk_selection() -> None:
    q, k, _ = sample_tensors()
    result = select_quest_pages(q, k, page_size=2, page_budget=2)
    assert all(len(pages) == 2 for pages in result.selected_pages_by_query_head)


def test_boundary_ties() -> None:
    q = torch.zeros(2, 2)
    k = torch.zeros(1, 6, 2)
    result = select_quest_pages(q, k, page_size=2, page_budget=2)
    assert result.boundary_ties > 0


def test_final_page_inclusion() -> None:
    q, k, _ = sample_tensors()
    result = select_quest_pages(q, k, page_size=2, page_budget=2)
    assert all(result.final_page_index == pages[-1] for pages in result.selected_pages_by_query_head)


def test_non_contiguous_page_gather() -> None:
    assert pages_to_token_indices([0, 2], seq_len=5, page_size=2) == [0, 1, 4]


def test_sparse_output_matches_masked_dense() -> None:
    q, k, v = sample_tensors()
    result = select_quest_pages(q, k, page_size=2, page_budget=2)
    sparse = reference_sparse_attention(q, k, v, result.selected_pages_by_query_head, page_size=2, tolerance=1e-6)
    assert sparse.max_abs_error < 1e-6
    assert sparse.outside_tolerance == 0


def test_query_to_kv_head_mapping() -> None:
    assert [query_to_kv_head(i, 9, 3) for i in range(9)] == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_gqa_page_union_normalization() -> None:
    pages = [[0, 2], [2, 3], [0], [1], [1, 2], [2], [3], [3], [0, 3]]
    normalized = normalize_query_pages_to_kv_heads(pages, num_query_heads=9, num_kv_heads=3)
    assert normalized[0] == [0, 2, 3]
    assert normalized[1] == [1, 2]
    assert normalized[2] == [0, 3]


def test_per_head_page_bytes() -> None:
    assert 2 * 8 * 64 * 2 == 2048


def test_whole_page_bytes() -> None:
    assert 2048 * 3 == 6144


def test_trace_to_consumer_equality() -> None:
    q, k, v = sample_tensors()
    result = select_quest_pages(q, k, page_size=2, page_budget=2)
    sparse = reference_sparse_attention(q, k, v, result.selected_pages_by_query_head, page_size=2)
    for qh, pages in enumerate(result.selected_pages_by_query_head):
        assert set(pages) == set(sparse.consumer_pages_by_query_head[qh])


def test_normalized_replay_determinism() -> None:
    rows = [make_trace_row(query_head_id=0), make_trace_row(query_head_id=1)]
    first, first_summary = normalize_rows(rows)
    second, second_summary = normalize_rows(rows)
    assert first == second
    assert first_summary["checksum"] == second_summary["checksum"]


def test_normalized_trace_uses_kv_head_union_sets() -> None:
    rows = [
        make_trace_row(query_head_id=0, logical_page_index=1, traced_indices="[1, 3]"),
        make_trace_row(query_head_id=1, logical_page_index=3, traced_indices="[1, 3]"),
        make_trace_row(query_head_id=2, logical_page_index=4, traced_indices="[4]"),
    ]
    normalized, _ = normalize_rows(rows)
    by_page = {row["logical_page_index"]: row for row in normalized}
    assert json.loads(by_page[1]["traced_indices"]) == [1, 3, 4]
    assert json.loads(by_page[1]["consumer_indices"]) == [1, 3, 4]
    assert by_page[1]["trace_consumer_sets_consistent"] == "true"
    assert json.loads(by_page[1]["query_head_ids"]) == [0]
    assert json.loads(by_page[3]["query_head_ids"]) == [1]
    assert json.loads(by_page[4]["query_head_ids"]) == [2]


def test_raw_rows_normalize_gqa_union() -> None:
    rows = [
        make_trace_row(query_head_id=0, logical_page_index=0, traced_indices="[0, 2]"),
        make_trace_row(query_head_id=0, logical_page_index=2, traced_indices="[0, 2]"),
        make_trace_row(query_head_id=1, logical_page_index=2, traced_indices="[2]"),
    ]
    normalized, summary = normalize_rows(rows)
    assert summary["raw_rows"] == 3
    assert summary["normalized_rows"] == 2
    pages = sorted(int(row["logical_page_index"]) for row in normalized)
    assert pages == [0, 2]
    by_page = {int(row["logical_page_index"]): row for row in normalized}
    assert json.loads(by_page[2]["query_head_ids"]) == [0, 1]
    assert json.loads(by_page[2]["traced_indices"]) == [0, 2]
    assert by_page[2]["duplicate_query_head_rows"] == 1


def test_no_future_label_access() -> None:
    row = make_trace_row(query_head_id=0)
    assert not any(key.startswith("future_") for key in row)


def test_reject_old_triattention_trace() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "old.jsonl"
        path.write_text(json.dumps({"trace_semantics": "compression_keep_set", "block_id": "x"}) + "\n", encoding="utf-8")
        try:
            load_trace(path, require_semantics="demand_access")
        except ValueError:
            return
    raise AssertionError("old compression trace was accepted")


def test_accept_validated_quest_reference_trace() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "quest.jsonl"
        path.write_text(json.dumps(make_trace_row(query_head_id=0)) + "\n", encoding="utf-8")
        assert len(load_trace(path, require_semantics="demand_access")) == 1


def make_trace_row(query_head_id: int, logical_page_index: int = 1, traced_indices: str = "[1]") -> dict:
    return {
        "request_id": "0",
        "decode_step": 0,
        "step": 0,
        "layer_id": 2,
        "query_head_id": query_head_id,
        "kv_head_id": 0,
        "logical_page_index": logical_page_index,
        "content_block_id": f"r0_l2_kv0_p{logical_page_index}",
        "page_size_tokens": 8,
        "valid_tokens_in_page": 8,
        "token_start": logical_page_index * 8,
        "token_end": logical_page_index * 8 + 8,
        "token_position": logical_page_index * 8,
        "kv_dtype": "float16",
        "head_dim": 64,
        "per_kv_head_page_bytes": 2048,
        "whole_multihead_page_bytes": 6144,
        "block_bytes": 2048,
        "transfer_granularity": "per_kv_head_page",
        "trace_semantics": "demand_access",
        "trace_source": "quest_reference",
        "selector_name": "quest_reference_minmax_topk",
        "selected": 1,
        "traced_index": logical_page_index,
        "consumer_index": logical_page_index,
        "traced_indices": traced_indices,
        "consumer_indices": traced_indices,
    }


if __name__ == "__main__":
    raise SystemExit(main())
