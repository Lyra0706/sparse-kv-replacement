"""Pure-PyTorch Quest page metadata helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch


@dataclass
class PageMetadata:
    page_min: torch.Tensor
    page_max: torch.Tensor
    valid_tokens: List[int]
    page_size: int
    seq_len: int

    @property
    def num_pages(self) -> int:
        return len(self.valid_tokens)


def build_page_metadata(keys: torch.Tensor, page_size: int) -> PageMetadata:
    """Build per-page min/max metadata.

    Args:
        keys: Tensor shaped [num_kv_heads, seq_len, head_dim].
        page_size: Number of tokens per logical KV page.
    """

    if keys.dim() != 3:
        raise ValueError("keys must have shape [num_kv_heads, seq_len, head_dim]")
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    num_kv_heads, seq_len, head_dim = keys.shape
    num_pages = (seq_len + page_size - 1) // page_size
    page_min = []
    page_max = []
    valid_tokens = []
    for page in range(num_pages):
        start = page * page_size
        end = min(seq_len, start + page_size)
        chunk = keys[:, start:end, :]
        valid_tokens.append(end - start)
        page_min.append(chunk.amin(dim=1))
        page_max.append(chunk.amax(dim=1))
    return PageMetadata(
        page_min=torch.stack(page_min, dim=1).contiguous(),
        page_max=torch.stack(page_max, dim=1).contiguous(),
        valid_tokens=valid_tokens,
        page_size=page_size,
        seq_len=seq_len,
    )


class IncrementalPageMetadata:
    """Small deterministic metadata cache used by tests and audits."""

    def __init__(self, num_kv_heads: int, head_dim: int, page_size: int, device=None, dtype=None):
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.device = device
        self.dtype = dtype
        self._pages: List[torch.Tensor] = []

    def append(self, key_token: torch.Tensor) -> None:
        if key_token.shape != (self.num_kv_heads, self.head_dim):
            raise ValueError(f"expected token shape {(self.num_kv_heads, self.head_dim)}, got {tuple(key_token.shape)}")
        if not self._pages or self._pages[-1].shape[1] >= self.page_size:
            self._pages.append(key_token.unsqueeze(1).clone())
        else:
            self._pages[-1] = torch.cat([self._pages[-1], key_token.unsqueeze(1).clone()], dim=1)

    def extend(self, keys: torch.Tensor) -> None:
        if keys.dim() != 3:
            raise ValueError("keys must have shape [num_kv_heads, seq_len, head_dim]")
        for idx in range(keys.shape[1]):
            self.append(keys[:, idx, :])

    def to_metadata(self) -> PageMetadata:
        if not self._pages:
            empty = torch.empty((self.num_kv_heads, 0, self.head_dim), device=self.device, dtype=self.dtype)
            return PageMetadata(empty, empty, [], self.page_size, 0)
        keys = torch.cat(self._pages, dim=1)
        return build_page_metadata(keys, self.page_size)


class MutablePageMetadata:
    """Incrementally maintain Quest page min/max metadata for decode collection.

    This avoids rescanning the full KV history after the first sparse decode
    event of a layer. It stores only page min/max tensors and valid lengths, not
    the full K history.
    """

    def __init__(self, page_min: torch.Tensor, page_max: torch.Tensor, valid_tokens: List[int], page_size: int, seq_len: int):
        self.page_min = page_min.contiguous()
        self.page_max = page_max.contiguous()
        self.valid_tokens = list(valid_tokens)
        self.page_size = int(page_size)
        self.seq_len = int(seq_len)

    @classmethod
    def from_keys(cls, keys: torch.Tensor, page_size: int) -> "MutablePageMetadata":
        metadata = build_page_metadata(keys, page_size)
        return cls(
            metadata.page_min.clone(),
            metadata.page_max.clone(),
            list(metadata.valid_tokens),
            metadata.page_size,
            metadata.seq_len,
        )

    @property
    def num_pages(self) -> int:
        return len(self.valid_tokens)

    def append_token(self, key_token: torch.Tensor) -> None:
        if key_token.dim() != 2:
            raise ValueError("key_token must have shape [num_kv_heads, head_dim]")
        if self.page_min.numel() and key_token.shape != (self.page_min.shape[0], self.page_min.shape[-1]):
            raise ValueError(f"expected token shape {(self.page_min.shape[0], self.page_min.shape[-1])}, got {tuple(key_token.shape)}")

        if not self.valid_tokens or self.valid_tokens[-1] >= self.page_size:
            new_page = key_token.unsqueeze(1).clone()
            if self.page_min.numel():
                self.page_min = torch.cat([self.page_min, new_page], dim=1).contiguous()
                self.page_max = torch.cat([self.page_max, new_page], dim=1).contiguous()
            else:
                self.page_min = new_page.contiguous()
                self.page_max = new_page.contiguous()
            self.valid_tokens.append(1)
        else:
            page_idx = len(self.valid_tokens) - 1
            self.page_min[:, page_idx, :] = torch.minimum(self.page_min[:, page_idx, :], key_token)
            self.page_max[:, page_idx, :] = torch.maximum(self.page_max[:, page_idx, :], key_token)
            self.valid_tokens[page_idx] += 1
        self.seq_len += 1

    def to_metadata(self) -> PageMetadata:
        return PageMetadata(
            self.page_min,
            self.page_max,
            list(self.valid_tokens),
            self.page_size,
            self.seq_len,
        )
