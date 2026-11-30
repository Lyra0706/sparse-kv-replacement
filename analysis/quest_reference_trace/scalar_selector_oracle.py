"""Independent scalar Quest selector oracle.

This module intentionally avoids calling the vectorized selector helpers so it
can catch implementation mistakes in page metadata and Top-K selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch


@dataclass
class ScalarSelectorResult:
    scores: List[List[float]]
    selected_pages_by_query_head: List[List[int]]
    topk_pages_without_last: List[List[int]]
    exact_ties: int
    boundary_ties: int


def scalar_select_quest_pages(query: torch.Tensor, keys: torch.Tensor, *, page_size: int, page_budget: int) -> ScalarSelectorResult:
    if query.dim() != 2 or keys.dim() != 3:
        raise ValueError("query [num_query_heads, head_dim], keys [num_kv_heads, seq_len, head_dim] required")
    q_cpu = query.detach().float().cpu()
    k_cpu = keys.detach().float().cpu()
    num_query_heads, head_dim = q_cpu.shape
    num_kv_heads, seq_len, key_dim = k_cpu.shape
    if key_dim != head_dim:
        raise ValueError("head dimensions differ")
    num_pages = (seq_len + page_size - 1) // page_size
    final_page = max(0, num_pages - 1)
    eligible_pages = max(0, num_pages - 1)
    sparse_topk_active = num_pages > page_budget

    all_scores: List[List[float]] = []
    selected_no_last: List[List[int]] = []
    selected_with_last: List[List[int]] = []
    exact_ties = 0
    boundary_ties = 0

    for qh in range(num_query_heads):
        kvh = min(num_kv_heads - 1, qh // max(1, num_query_heads // num_kv_heads))
        scores = []
        for page in range(eligible_pages):
            start = page * page_size
            end = min(seq_len, start + page_size)
            score = 0.0
            for dim in range(head_dim):
                q_val = float(q_cpu[qh, dim])
                best_key = None
                for token in range(start, end):
                    k_val = float(k_cpu[kvh, token, dim])
                    if best_key is None:
                        best_key = k_val
                    elif q_val >= 0 and k_val > best_key:
                        best_key = k_val
                    elif q_val < 0 and k_val < best_key:
                        best_key = k_val
                score += q_val * float(best_key)
            scores.append(score)
        all_scores.append(scores)

        if sparse_topk_active:
            k = min(max(0, page_budget - 1), len(scores))
            counts: Dict[float, int] = {}
            for value in scores:
                counts[value] = counts.get(value, 0) + 1
            exact_ties += sum(count - 1 for count in counts.values() if count > 1)
            if k > 0 and len(scores) > k:
                cutoff = sorted(scores, reverse=True)[k - 1]
                boundary_ties += sum(1 for value in scores if value == cutoff) - 1
            ordered = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
            pages = ordered[:k]
            selected_no_last.append([int(page) for page in pages])
            selected_with_last.append([int(page) for page in pages] + [int(final_page)])
        else:
            pages = list(range(num_pages))
            selected_no_last.append(pages[:-1])
            selected_with_last.append(pages)

    return ScalarSelectorResult(
        scores=all_scores,
        selected_pages_by_query_head=selected_with_last,
        topk_pages_without_last=selected_no_last,
        exact_ties=exact_ties,
        boundary_ties=boundary_ties,
    )
