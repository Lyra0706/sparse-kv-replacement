"""Reference sparse attention over selected Quest pages."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from reference_metadata import build_page_metadata
from reference_selector import query_to_kv_head


@dataclass
class SparseAttentionResult:
    output: torch.Tensor
    consumer_pages_by_query_head: List[List[int]]
    consumer_token_indices_by_query_head: List[List[int]]
    masked_dense_output: torch.Tensor
    max_abs_error: float
    max_rel_error: float
    mean_abs_error: float
    outside_tolerance: int


def pages_to_token_indices(pages: List[int], seq_len: int, page_size: int) -> List[int]:
    indices: List[int] = []
    for page in pages:
        start = int(page) * page_size
        end = min(seq_len, start + page_size)
        indices.extend(range(start, end))
    return sorted(set(indices))


def reference_sparse_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    selected_pages_by_query_head: List[List[int]],
    *,
    page_size: int,
    scaling: float | None = None,
    tolerance: float = 5e-3,
    compute_masked_dense: bool = True,
) -> SparseAttentionResult:
    """Gather selected pages and compute attention for decode q_len=1.

    Args:
        query: [num_query_heads, head_dim].
        keys: [num_kv_heads, seq_len, head_dim].
        values: [num_kv_heads, seq_len, head_dim].
        selected_pages_by_query_head: final pages for each query head, including final page.
    """

    if query.dim() != 2 or keys.dim() != 3 or values.dim() != 3:
        raise ValueError("query [QH,D], keys/values [KVH,S,D] required")
    num_query_heads, head_dim = query.shape
    num_kv_heads, seq_len, _ = keys.shape
    if scaling is None:
        scaling = 1.0 / math.sqrt(head_dim)

    outputs = []
    masked_outputs = []
    consumer_pages: List[List[int]] = []
    consumer_tokens: List[List[int]] = []
    for qh in range(num_query_heads):
        kvh = query_to_kv_head(qh, num_query_heads, num_kv_heads)
        pages = sorted(set(int(page) for page in selected_pages_by_query_head[qh]))
        token_indices = pages_to_token_indices(pages, seq_len, page_size)
        if not token_indices:
            raise ValueError("selected pages produced empty token set")
        consumer_pages.append(pages)
        consumer_tokens.append(token_indices)
        index_tensor = torch.tensor(token_indices, dtype=torch.long, device=query.device)
        gathered_k = keys[kvh].index_select(0, index_tensor)
        gathered_v = values[kvh].index_select(0, index_tensor)
        logits = torch.matmul(query[qh].float(), gathered_k.float().transpose(0, 1)) * float(scaling)
        weights = F.softmax(logits, dim=-1).to(values.dtype)
        outputs.append(torch.matmul(weights, gathered_v).to(query.dtype))

        if compute_masked_dense:
            dense_logits = torch.matmul(query[qh].float(), keys[kvh].float().transpose(0, 1)) * float(scaling)
            mask = torch.full((seq_len,), torch.finfo(dense_logits.dtype).min, device=query.device, dtype=dense_logits.dtype)
            mask.index_fill_(0, index_tensor, 0.0)
            dense_weights = F.softmax(dense_logits + mask, dim=-1).to(values.dtype)
            masked_outputs.append(torch.matmul(dense_weights, values[kvh]).to(query.dtype))

    output = torch.stack(outputs, dim=0)
    if compute_masked_dense:
        masked_dense_output = torch.stack(masked_outputs, dim=0)
        diff = (output.float() - masked_dense_output.float()).abs()
        denom = masked_dense_output.float().abs().clamp_min(1e-6)
        rel = diff / denom
        max_abs_error = float(diff.max().item()) if diff.numel() else 0.0
        max_rel_error = float(rel.max().item()) if rel.numel() else 0.0
        mean_abs_error = float(diff.mean().item()) if diff.numel() else 0.0
        outside_tolerance = int((diff > tolerance).sum().item()) if diff.numel() else 0
    else:
        masked_dense_output = torch.empty_like(output)
        max_abs_error = 0.0
        max_rel_error = 0.0
        mean_abs_error = 0.0
        outside_tolerance = 0
    return SparseAttentionResult(
        output=output,
        consumer_pages_by_query_head=consumer_pages,
        consumer_token_indices_by_query_head=consumer_tokens,
        masked_dense_output=masked_dense_output,
        max_abs_error=max_abs_error,
        max_rel_error=max_rel_error,
        mean_abs_error=mean_abs_error,
        outside_tolerance=outside_tolerance,
    )


def dense_attention_decode(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, *, scaling: float | None = None) -> torch.Tensor:
    if query.dim() != 2:
        raise ValueError("query must be [num_query_heads, head_dim]")
    num_query_heads, head_dim = query.shape
    num_kv_heads = keys.shape[0]
    if scaling is None:
        scaling = 1.0 / math.sqrt(head_dim)
    outputs = []
    for qh in range(num_query_heads):
        kvh = query_to_kv_head(qh, num_query_heads, num_kv_heads)
        logits = torch.matmul(query[qh].float(), keys[kvh].float().transpose(0, 1)) * float(scaling)
        weights = F.softmax(logits, dim=-1).to(values.dtype)
        outputs.append(torch.matmul(weights, values[kvh]).to(query.dtype))
    return torch.stack(outputs, dim=0)


def page_valid_lengths(keys: torch.Tensor, page_size: int) -> Dict[int, int]:
    metadata = build_page_metadata(keys, page_size)
    return {page: valid for page, valid in enumerate(metadata.valid_tokens)}
