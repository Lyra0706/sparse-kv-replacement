"""Vectorized pure-PyTorch Quest selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from reference_metadata import PageMetadata, build_page_metadata


@dataclass
class SelectorResult:
    scores: torch.Tensor
    selected_pages_by_query_head: List[List[int]]
    topk_pages_without_last: List[List[int]]
    final_page_index: int
    page_budget: int
    sparse_topk_active: bool
    exact_ties: int
    boundary_ties: int
    kv_head_for_query_head: List[int]


def query_to_kv_head(query_head_id: int, num_query_heads: int, num_kv_heads: int) -> int:
    if num_kv_heads <= 0 or num_query_heads <= 0:
        raise ValueError("head counts must be positive")
    group_size = max(1, num_query_heads // num_kv_heads)
    return min(num_kv_heads - 1, int(query_head_id) // group_size)


def quest_page_scores(
    query: torch.Tensor,
    metadata: PageMetadata,
    *,
    num_kv_heads: int,
) -> torch.Tensor:
    """Compute Quest query-aware upper-bound scores per eligible page.

    Args:
        query: [num_query_heads, head_dim].
        metadata: page min/max for keys shaped by KV head.
        num_kv_heads: number of KV heads in the cache.

    Returns:
        [num_query_heads, max(num_pages - 1, 0)] scores. The newest/final page is
        excluded because Quest always appends it to the consumer set separately.
    """

    if query.dim() != 2:
        raise ValueError("query must have shape [num_query_heads, head_dim]")
    num_query_heads, head_dim = query.shape
    if metadata.num_pages <= 1:
        return query.new_empty((num_query_heads, 0), dtype=torch.float32)
    if metadata.page_min.shape[-1] != head_dim:
        raise ValueError("query and metadata head_dim differ")

    eligible_pages = metadata.num_pages - 1
    out = []
    for query_head in range(num_query_heads):
        kv_head = query_to_kv_head(query_head, num_query_heads, num_kv_heads)
        q = query[query_head].float()
        page_max = metadata.page_max[kv_head, :eligible_pages, :].float()
        page_min = metadata.page_min[kv_head, :eligible_pages, :].float()
        best = torch.where(q.unsqueeze(0) >= 0, page_max, page_min)
        out.append((best * q.unsqueeze(0)).sum(dim=-1))
    return torch.stack(out, dim=0)


def select_topk_pages(
    scores: torch.Tensor,
    page_budget: int,
    final_page_index: int,
) -> Tuple[List[List[int]], List[List[int]], int, int]:
    """Select deterministic top-k pages plus final page.

    Official Quest uses top-k over scores and separately includes the final
    page. For determinism, ties are resolved by smaller logical page index.
    """

    if page_budget < 1:
        raise ValueError("page_budget must include the final page and be >= 1")
    k = min(max(0, page_budget - 1), scores.shape[-1])
    selected_without_last: List[List[int]] = []
    selected_with_last: List[List[int]] = []
    exact_ties = 0
    boundary_ties = 0
    for head_scores in scores.detach().cpu():
        values = [float(item) for item in head_scores.tolist()]
        counts: Dict[float, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        exact_ties += sum(count - 1 for count in counts.values() if count > 1)
        if k > 0 and len(values) > k:
            cutoff = sorted(values, reverse=True)[k - 1]
            boundary_ties += sum(1 for value in values if value == cutoff) - 1
        ordered = sorted(range(len(values)), key=lambda idx: (-values[idx], idx))
        head_pages = ordered[:k]
        selected_without_last.append([int(page) for page in head_pages])
        selected_with_last.append([int(page) for page in head_pages] + [int(final_page_index)])
    return selected_without_last, selected_with_last, exact_ties, boundary_ties


def select_quest_pages(
    query: torch.Tensor,
    keys: torch.Tensor,
    *,
    page_size: int,
    page_budget: int,
) -> SelectorResult:
    """Compute Quest selected logical pages for each query head."""

    metadata = build_page_metadata(keys, page_size)
    num_query_heads = query.shape[0]
    num_kv_heads = keys.shape[0]
    final_page_index = max(0, metadata.num_pages - 1)
    sparse_topk_active = metadata.num_pages > page_budget
    scores = quest_page_scores(query, metadata, num_kv_heads=num_kv_heads)
    if sparse_topk_active:
        without_last, with_last, exact_ties, boundary_ties = select_topk_pages(scores, page_budget, final_page_index)
    else:
        all_pages = list(range(metadata.num_pages))
        without_last = [all_pages[:-1] for _ in range(num_query_heads)]
        with_last = [all_pages for _ in range(num_query_heads)]
        exact_ties = 0
        boundary_ties = 0
    return SelectorResult(
        scores=scores,
        selected_pages_by_query_head=with_last,
        topk_pages_without_last=without_last,
        final_page_index=final_page_index,
        page_budget=min(page_budget, metadata.num_pages),
        sparse_topk_active=sparse_topk_active,
        exact_ties=exact_ties,
        boundary_ties=boundary_ties,
        kv_head_for_query_head=[
            query_to_kv_head(head, num_query_heads, num_kv_heads)
            for head in range(num_query_heads)
        ],
    )


def select_quest_pages_from_metadata(
    query: torch.Tensor,
    metadata: PageMetadata,
    *,
    page_budget: int,
    num_kv_heads: int,
) -> SelectorResult:
    """Compute Quest selected logical pages from precomputed page metadata."""

    num_query_heads = query.shape[0]
    final_page_index = max(0, metadata.num_pages - 1)
    sparse_topk_active = metadata.num_pages > page_budget
    scores = quest_page_scores(query, metadata, num_kv_heads=num_kv_heads)
    if sparse_topk_active:
        without_last, with_last, exact_ties, boundary_ties = select_topk_pages(scores, page_budget, final_page_index)
    else:
        all_pages = list(range(metadata.num_pages))
        without_last = [all_pages[:-1] for _ in range(num_query_heads)]
        with_last = [all_pages for _ in range(num_query_heads)]
        exact_ties = 0
        boundary_ties = 0
    return SelectorResult(
        scores=scores,
        selected_pages_by_query_head=with_last,
        topk_pages_without_last=without_last,
        final_page_index=final_page_index,
        page_budget=min(page_budget, metadata.num_pages),
        sparse_topk_active=sparse_topk_active,
        exact_ties=exact_ties,
        boundary_ties=boundary_ties,
        kv_head_for_query_head=[
            query_to_kv_head(head, num_query_heads, num_kv_heads)
            for head in range(num_query_heads)
        ],
    )


def normalize_query_pages_to_kv_heads(
    selected_pages_by_query_head: List[List[int]],
    *,
    num_query_heads: int,
    num_kv_heads: int,
) -> Dict[int, List[int]]:
    pages_by_kv: Dict[int, set[int]] = {head: set() for head in range(num_kv_heads)}
    for query_head, pages in enumerate(selected_pages_by_query_head):
        kv_head = query_to_kv_head(query_head, num_query_heads, num_kv_heads)
        pages_by_kv[kv_head].update(int(page) for page in pages)
    return {head: sorted(pages) for head, pages in pages_by_kv.items()}
