"""Patch Hugging Face Llama-style attention with Quest reference sparse decode."""

from __future__ import annotations

import json
import math
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch

from reference_metadata import MutablePageMetadata, build_page_metadata
from reference_selector import normalize_query_pages_to_kv_heads, select_quest_pages, select_quest_pages_from_metadata
from reference_sparse_attention import dense_attention_decode, page_valid_lengths, reference_sparse_attention
from scalar_selector_oracle import scalar_select_quest_pages
from trace_writer import JsonlWriter


UPSTREAM_COMMIT = "01c1623bf9395009520874e989e29f683203b357"


@dataclass
class QuestReferenceConfig:
    page_size: int = 8
    page_budget: int = 3
    skip_layers: int = 2
    request_id: str = "0"
    trace_path: str = "analysis/quest_reference_trace/results/raw_quest_reference_trace.jsonl"
    model_id: str = ""
    kernel_parity_status: str = "unavailable"
    execution_mode: str = "closed_loop_reference_sparse_decode"
    tolerance: float = 5e-3
    collection_mode: str = "strict"
    trace_format: str = "rows"
    profile_enabled: bool = False
    validation_sample_steps: List[int] = field(default_factory=list)
    validation_sample_event_keys: List[str] = field(default_factory=list)


@dataclass
class EventStats:
    source_event_id: str
    request_id: str
    decode_step: int
    layer_id: int
    seq_len: int
    num_pages: int
    page_budget: int
    sparse_topk_active: bool
    selector_score_max_abs_error: float
    selector_selected_set_match: bool
    selector_selected_order_match: bool
    exact_ties: int
    boundary_ties: int
    sparse_dense_max_abs_error: float
    sparse_dense_max_rel_error: float
    sparse_dense_mean_abs_error: float
    sparse_dense_outside_tolerance: int
    trace_consumer_exact_match: bool
    raw_rows: int
    normalized_kv_head_page_rows: int
    per_kv_head_page_bytes: int
    whole_multihead_page_bytes: int


@dataclass
class QuestReferenceState:
    config: QuestReferenceConfig
    trace_writer: JsonlWriter
    current_request_id: str = "0"
    current_decode_step: int = -1
    current_prompt_hash: str = ""
    sparse_events: int = 0
    full_events: int = 0
    selector_rows: List[Dict[str, object]] = field(default_factory=list)
    sparse_dense_rows: List[Dict[str, object]] = field(default_factory=list)
    consumer_rows: List[Dict[str, object]] = field(default_factory=list)
    event_stats: List[EventStats] = field(default_factory=list)
    packed_events: List[Dict[str, object]] = field(default_factory=list)
    metadata_cache: Dict[int, MutablePageMetadata] = field(default_factory=dict)
    profile: Dict[str, float] = field(default_factory=dict)
    profile_counts: Dict[str, int] = field(default_factory=dict)
    host_sync_count: int = 0

    def close(self) -> None:
        self.trace_writer.close()

    def reset_request_buffers(self) -> None:
        self.packed_events = []
        self.metadata_cache = {}

    def should_validate_event(self, layer_idx: int) -> bool:
        if self.config.collection_mode == "strict":
            return True
        event_key = f"{int(self.current_decode_step)}:{int(layer_idx)}"
        if self.config.validation_sample_event_keys:
            return event_key in set(str(key) for key in self.config.validation_sample_event_keys)
        return int(self.current_decode_step) in {int(step) for step in self.config.validation_sample_steps}

    def add_profile(self, name: str, seconds: float, count: int = 1) -> None:
        if not self.config.profile_enabled:
            return
        self.profile[name] = self.profile.get(name, 0.0) + float(seconds)
        self.profile_counts[name] = self.profile_counts.get(name, 0) + int(count)


def install_quest_reference_attention(model, state: QuestReferenceState) -> int:
    patched = 0
    for module in model.modules():
        if module.__class__.__name__ in {"LlamaAttention", "Qwen2Attention"} and hasattr(module, "q_proj"):
            if not hasattr(module, "_quest_reference_original_forward"):
                module._quest_reference_original_forward = module.forward
            module._quest_reference_state = state
            module.forward = types.MethodType(_quest_reference_forward, module)
            patched += 1
    return patched


def _quest_reference_forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
    state: QuestReferenceState = self._quest_reference_state
    original_forward = self._quest_reference_original_forward
    input_shape = hidden_states.shape[:-1]
    q_len = int(input_shape[-1])
    layer_idx = int(getattr(self, "layer_idx", 0))

    if q_len != 1 or layer_idx < state.config.skip_layers:
        state.full_events += 1
        return original_forward(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )

    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    new_key_token = key_states[0, :, 0, :].contiguous() if key_states.shape[0] == 1 and key_states.shape[2] == 1 else None

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    if query_states.shape[0] != 1:
        raise ValueError("Quest reference adapter currently supports batch size 1")

    q = query_states[0, :, 0, :].contiguous()
    k = key_states[0].contiguous()
    v = value_states[0].contiguous()
    seq_len = int(k.shape[1])
    num_pages = (seq_len + state.config.page_size - 1) // state.config.page_size

    if num_pages <= state.config.page_budget:
        state.full_events += 1
        dense = dense_attention_decode(
            q,
            k,
            v,
            scaling=float(getattr(self, "scaling", 1.0 / math.sqrt(self.head_dim))),
        )
        attn_output = dense.unsqueeze(0).unsqueeze(0).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    t0 = time.perf_counter()
    if state.config.collection_mode == "fast":
        if new_key_token is None:
            raise ValueError("fast Quest collection requires one-token decode input")
        metadata_state = state.metadata_cache.get(layer_idx)
        if metadata_state is None:
            metadata_state = MutablePageMetadata.from_keys(k, state.config.page_size)
            state.metadata_cache[layer_idx] = metadata_state
        else:
            metadata_state.append_token(new_key_token)
            if metadata_state.seq_len != seq_len:
                raise ValueError(f"metadata/cache length mismatch at layer {layer_idx}: metadata={metadata_state.seq_len}, kv={seq_len}")
        metadata = metadata_state.to_metadata()
        selector = select_quest_pages_from_metadata(
            q,
            metadata,
            page_budget=state.config.page_budget,
            num_kv_heads=k.shape[0],
        )
    else:
        selector = select_quest_pages(
            q,
            k,
            page_size=state.config.page_size,
            page_budget=state.config.page_budget,
        )
        metadata = None
    state.add_profile("quest_score_and_topk_seconds", time.perf_counter() - t0)

    validate_event = state.should_validate_event(layer_idx)
    t0 = time.perf_counter()
    scalar = None
    if validate_event:
        scalar = scalar_select_quest_pages(
            q,
            k,
            page_size=state.config.page_size,
            page_budget=state.config.page_budget,
        )
    if validate_event:
        state.add_profile("scalar_oracle_validation_seconds", time.perf_counter() - t0)

    t0 = time.perf_counter()
    sparse = reference_sparse_attention(
        q,
        k,
        v,
        selector.selected_pages_by_query_head,
        page_size=state.config.page_size,
        scaling=float(getattr(self, "scaling", 1.0 / math.sqrt(self.head_dim))),
        tolerance=state.config.tolerance,
        compute_masked_dense=validate_event,
    )
    state.add_profile("sparse_attention_seconds", time.perf_counter() - t0)

    score_errors = []
    selector_score_max_abs_error = 0.0
    set_match = True
    order_match = True
    if scalar is not None:
        scalar_scores = scalar.scores
        t0 = time.perf_counter()
        for qh, scores in enumerate(scalar_scores):
            if scores:
                vec = selector.scores[qh, : len(scores)].detach().float().cpu()
                state.host_sync_count += 1
                ref = torch.tensor(scores, dtype=torch.float32)
                score_errors.append(float((vec - ref).abs().max().item()))
                state.host_sync_count += 1
        state.add_profile("selector_score_compare_seconds", time.perf_counter() - t0)
        selector_score_max_abs_error = max(score_errors) if score_errors else 0.0
        set_match = all(
            set(selector.selected_pages_by_query_head[qh]) == set(scalar.selected_pages_by_query_head[qh])
            for qh in range(len(selector.selected_pages_by_query_head))
        )
        order_match = selector.selected_pages_by_query_head == scalar.selected_pages_by_query_head
    trace_consumer_match = all(
        set(selector.selected_pages_by_query_head[qh]) == set(sparse.consumer_pages_by_query_head[qh])
        for qh in range(len(selector.selected_pages_by_query_head))
    )

    per_head_bytes = 2 * state.config.page_size * self.head_dim * torch.tensor([], dtype=k.dtype).element_size()
    whole_page_bytes = per_head_bytes * k.shape[0]
    source_event_id = f"req{state.current_request_id}_step{state.current_decode_step}_layer{layer_idx}"
    valid_by_page = (
        {page: valid for page, valid in enumerate(metadata.valid_tokens)}
        if metadata is not None
        else page_valid_lengths(k, state.config.page_size)
    )
    normalized = normalize_query_pages_to_kv_heads(
        sparse.consumer_pages_by_query_head,
        num_query_heads=q.shape[0],
        num_kv_heads=k.shape[0],
    )
    t0 = time.perf_counter()
    if state.config.trace_format == "packed":
        raw_rows = write_packed_event(
            state,
            source_event_id=source_event_id,
            layer_idx=layer_idx,
            q=q,
            k=k,
            selector=selector,
            sparse=sparse,
            valid_by_page=valid_by_page,
            per_head_bytes=int(per_head_bytes),
            whole_page_bytes=int(whole_page_bytes),
        )
    else:
        raw_rows = write_trace_rows(
            state,
            source_event_id=source_event_id,
            layer_idx=layer_idx,
            q=q,
            k=k,
            selector=selector,
            sparse=sparse,
            valid_by_page=valid_by_page,
            per_head_bytes=int(per_head_bytes),
            whole_page_bytes=int(whole_page_bytes),
        )
    state.add_profile("trace_record_seconds", time.perf_counter() - t0, count=raw_rows)

    event = EventStats(
        source_event_id=source_event_id,
        request_id=str(state.current_request_id),
        decode_step=int(state.current_decode_step),
        layer_id=layer_idx,
        seq_len=seq_len,
        num_pages=num_pages,
        page_budget=int(selector.page_budget),
        sparse_topk_active=bool(selector.sparse_topk_active),
        selector_score_max_abs_error=selector_score_max_abs_error,
        selector_selected_set_match=set_match,
        selector_selected_order_match=order_match,
        exact_ties=int(selector.exact_ties),
        boundary_ties=int(selector.boundary_ties),
        sparse_dense_max_abs_error=sparse.max_abs_error,
        sparse_dense_max_rel_error=sparse.max_rel_error,
        sparse_dense_mean_abs_error=sparse.mean_abs_error,
        sparse_dense_outside_tolerance=sparse.outside_tolerance,
        trace_consumer_exact_match=trace_consumer_match,
        raw_rows=raw_rows,
        normalized_kv_head_page_rows=sum(len(pages) for pages in normalized.values()),
        per_kv_head_page_bytes=int(per_head_bytes),
        whole_multihead_page_bytes=int(whole_page_bytes),
    )
    state.event_stats.append(event)
    if validate_event:
        state.selector_rows.append(
            {
                "source_event_id": source_event_id,
                "request_id": state.current_request_id,
                "decode_step": state.current_decode_step,
                "layer_id": layer_idx,
                "score_max_abs_error": selector_score_max_abs_error,
                "selected_set_match": str(set_match).lower(),
                "selected_order_match": str(order_match).lower(),
                "exact_ties": selector.exact_ties,
                "boundary_ties": selector.boundary_ties,
            }
        )
        state.sparse_dense_rows.append(
            {
                "source_event_id": source_event_id,
                "max_abs_error": sparse.max_abs_error,
                "max_rel_error": sparse.max_rel_error,
                "mean_abs_error": sparse.mean_abs_error,
                "outside_tolerance": sparse.outside_tolerance,
            }
        )
    state.consumer_rows.append(
        {
            "source_event_id": source_event_id,
            "exact_match": str(trace_consumer_match).lower(),
            "query_heads": q.shape[0],
            "kv_heads": k.shape[0],
            "validated": str(validate_event).lower(),
        }
    )
    state.sparse_events += 1

    attn_output = sparse.output.unsqueeze(0).unsqueeze(0).contiguous()
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def write_trace_rows(
    state: QuestReferenceState,
    *,
    source_event_id: str,
    layer_idx: int,
    q: torch.Tensor,
    k: torch.Tensor,
    selector,
    sparse,
    valid_by_page: Dict[int, int],
    per_head_bytes: int,
    whole_page_bytes: int,
) -> int:
    rows = 0
    num_query_heads = q.shape[0]
    num_kv_heads = k.shape[0]
    for query_head_id, pages in enumerate(selector.selected_pages_by_query_head):
        kv_head_id = selector.kv_head_for_query_head[query_head_id]
        consumer_pages = set(sparse.consumer_pages_by_query_head[query_head_id])
        traced_pages = set(pages)
        for rank, page in enumerate(pages):
            page = int(page)
            token_start = page * state.config.page_size
            token_end = min(k.shape[1], token_start + state.config.page_size)
            content_block_id = f"r{state.current_request_id}_l{layer_idx}_kv{kv_head_id}_p{page}"
            score = None
            if page < selector.scores.shape[1]:
                score = float(selector.scores[query_head_id, page].detach().float().cpu().item())
            row = {
                "request_id": str(state.current_request_id),
                "decode_step": int(state.current_decode_step),
                "step": int(state.current_decode_step),
                "layer_id": int(layer_idx),
                "query_head_id": int(query_head_id),
                "kv_head_id": int(kv_head_id),
                "logical_page_index": page,
                "content_block_id": content_block_id,
                "page_size_tokens": int(state.config.page_size),
                "page_budget": int(state.config.page_budget),
                "valid_tokens_in_page": int(valid_by_page[page]),
                "token_start": int(token_start),
                "token_end": int(token_end),
                "token_position": int(token_start),
                "kv_dtype": str(k.dtype).replace("torch.", ""),
                "head_dim": int(k.shape[-1]),
                "per_kv_head_page_bytes": int(per_head_bytes),
                "whole_multihead_page_bytes": int(whole_page_bytes),
                "block_bytes": int(per_head_bytes),
                "transfer_granularity": "per_kv_head_page",
                "trace_semantics": "demand_access",
                "trace_source": "quest_reference",
                "upstream_commit": UPSTREAM_COMMIT,
                "kernel_parity_status": state.config.kernel_parity_status,
                "execution_mode": state.config.execution_mode,
                "selector_name": "quest_reference_minmax_topk",
                "selection_rank": int(rank),
                "selection_score": score,
                "score": 0.0 if score is None else score,
                "selected": 1,
                "source_event_id": source_event_id,
                "traced_index": page,
                "consumer_index": page if page in consumer_pages else "",
                "traced_indices": json.dumps(sorted(traced_pages)),
                "consumer_indices": json.dumps(sorted(consumer_pages)),
                "is_final_page": str(page == selector.final_page_index).lower(),
                "sparse_topk_active": str(selector.sparse_topk_active).lower(),
                "model_id": state.config.model_id,
                "prompt_hash": state.current_prompt_hash,
            }
            state.trace_writer.write(row)
            rows += 1
    return rows


def write_packed_event(
    state: QuestReferenceState,
    *,
    source_event_id: str,
    layer_idx: int,
    q: torch.Tensor,
    k: torch.Tensor,
    selector,
    sparse,
    valid_by_page: Dict[int, int],
    per_head_bytes: int,
    whole_page_bytes: int,
) -> int:
    scores_cpu = None
    if selector.scores.numel():
        scores_cpu = selector.scores.detach().float().cpu()
        state.host_sync_count += 1

    selected_scores_by_query_head: List[List[Optional[float]]] = []
    for query_head_id, pages in enumerate(selector.selected_pages_by_query_head):
        head_scores: List[Optional[float]] = []
        for page in pages:
            page = int(page)
            if scores_cpu is not None and page < scores_cpu.shape[1]:
                head_scores.append(float(scores_cpu[query_head_id, page].item()))
            else:
                head_scores.append(None)
        selected_scores_by_query_head.append(head_scores)

    kv_union = normalize_query_pages_to_kv_heads(
        sparse.consumer_pages_by_query_head,
        num_query_heads=q.shape[0],
        num_kv_heads=k.shape[0],
    )
    state.packed_events.append(
        {
            "request_id": str(state.current_request_id),
            "decode_step": int(state.current_decode_step),
            "step": int(state.current_decode_step),
            "layer_id": int(layer_idx),
            "source_event_id": source_event_id,
            "seq_len": int(k.shape[1]),
            "num_query_heads": int(q.shape[0]),
            "num_kv_heads": int(k.shape[0]),
            "query_head_selected_pages": [[int(page) for page in pages] for pages in selector.selected_pages_by_query_head],
            "consumer_pages_by_query_head": [[int(page) for page in pages] for pages in sparse.consumer_pages_by_query_head],
            "kv_head_for_query_head": [int(item) for item in selector.kv_head_for_query_head],
            "kv_head_union_pages": {str(head): [int(page) for page in pages] for head, pages in kv_union.items()},
            "selected_scores_by_query_head": selected_scores_by_query_head,
            "valid_tokens_by_page": {str(page): int(valid) for page, valid in valid_by_page.items()},
            "final_page_index": int(selector.final_page_index),
            "page_size_tokens": int(state.config.page_size),
            "page_budget": int(state.config.page_budget),
            "kv_dtype": str(k.dtype).replace("torch.", ""),
            "head_dim": int(k.shape[-1]),
            "per_kv_head_page_bytes": int(per_head_bytes),
            "whole_multihead_page_bytes": int(whole_page_bytes),
            "block_bytes": int(per_head_bytes),
            "transfer_granularity": "per_kv_head_page",
            "trace_semantics": "demand_access",
            "trace_source": "quest_reference",
            "upstream_commit": UPSTREAM_COMMIT,
            "kernel_parity_status": state.config.kernel_parity_status,
            "execution_mode": state.config.execution_mode,
            "selector_name": "quest_reference_minmax_topk",
            "sparse_topk_active": str(selector.sparse_topk_active).lower(),
            "model_id": state.config.model_id,
            "prompt_hash": state.current_prompt_hash,
            "packed_trace_version": 1,
        }
    )
    return sum(len(pages) for pages in selector.selected_pages_by_query_head)


def packed_events_to_raw_rows(packed_events: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for event in packed_events:
        query_selected = event["query_head_selected_pages"]
        consumer_selected = event["consumer_pages_by_query_head"]
        kv_for_qh = event["kv_head_for_query_head"]
        selected_scores = event.get("selected_scores_by_query_head", [])
        valid_by_page = {int(page): int(valid) for page, valid in dict(event.get("valid_tokens_by_page", {})).items()}
        page_size = int(event["page_size_tokens"])
        seq_len = int(event["seq_len"])
        layer_idx = int(event["layer_id"])
        for query_head_id, pages in enumerate(query_selected):
            kv_head_id = int(kv_for_qh[query_head_id])
            consumer_pages = set(int(page) for page in consumer_selected[query_head_id])
            traced_pages = set(int(page) for page in pages)
            head_scores = selected_scores[query_head_id] if query_head_id < len(selected_scores) else []
            for rank, page_value in enumerate(pages):
                page = int(page_value)
                token_start = page * page_size
                token_end = min(seq_len, token_start + page_size)
                score = head_scores[rank] if rank < len(head_scores) else None
                content_block_id = f"r{event['request_id']}_l{layer_idx}_kv{kv_head_id}_p{page}"
                rows.append(
                    {
                        "request_id": str(event["request_id"]),
                        "decode_step": int(event["decode_step"]),
                        "step": int(event["step"]),
                        "layer_id": layer_idx,
                        "query_head_id": int(query_head_id),
                        "kv_head_id": kv_head_id,
                        "logical_page_index": page,
                        "content_block_id": content_block_id,
                        "page_size_tokens": page_size,
                        "page_budget": int(event["page_budget"]),
                        "valid_tokens_in_page": int(valid_by_page.get(page, token_end - token_start)),
                        "token_start": int(token_start),
                        "token_end": int(token_end),
                        "token_position": int(token_start),
                        "kv_dtype": str(event["kv_dtype"]),
                        "head_dim": int(event["head_dim"]),
                        "per_kv_head_page_bytes": int(event["per_kv_head_page_bytes"]),
                        "whole_multihead_page_bytes": int(event["whole_multihead_page_bytes"]),
                        "block_bytes": int(event["block_bytes"]),
                        "transfer_granularity": str(event["transfer_granularity"]),
                        "trace_semantics": str(event["trace_semantics"]),
                        "trace_source": str(event["trace_source"]),
                        "upstream_commit": str(event["upstream_commit"]),
                        "kernel_parity_status": str(event["kernel_parity_status"]),
                        "execution_mode": str(event["execution_mode"]),
                        "selector_name": str(event["selector_name"]),
                        "selection_rank": int(rank),
                        "selection_score": score,
                        "score": 0.0 if score is None else float(score),
                        "selected": 1,
                        "source_event_id": str(event["source_event_id"]),
                        "traced_index": page,
                        "consumer_index": page if page in consumer_pages else "",
                        "traced_indices": json.dumps(sorted(traced_pages)),
                        "consumer_indices": json.dumps(sorted(consumer_pages)),
                        "is_final_page": str(page == int(event["final_page_index"])).lower(),
                        "sparse_topk_active": str(event["sparse_topk_active"]),
                        "model_id": str(event["model_id"]),
                        "prompt_hash": str(event["prompt_hash"]),
                    }
                )
    return rows
