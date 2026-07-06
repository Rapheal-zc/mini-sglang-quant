from __future__ import annotations

import torch
from minisgl.distributed import get_tp_info
from minisgl.kvcache.kvarn_qdq import (
    build_hadamard,
    maybe_qdq_v_for_store,
    qdq_completed_k_groups_in_cache,
    validate_kvarn_qdq_config,
)
from minisgl.utils import div_even

from .base import BaseKVCachePool


class MHAKVCache(BaseKVCachePool):
    """
    Base class for key-value caches.
    This class defines the interface for key-value caches used in LLMs.
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kvarn_qdq_mode: str = "none",
        kvarn_qdq_bits: int = 4,
        kvarn_qdq_group_size: int = 128,
    ) -> None:
        validate_kvarn_qdq_config(kvarn_qdq_mode, kvarn_qdq_bits)
        tp_info = get_tp_info()
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self._num_layers = num_layers
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._device = device
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)
        # BEGIN KVARN_QDQ
        self._kvarn_qdq_mode = kvarn_qdq_mode
        self._kvarn_qdq_bits = kvarn_qdq_bits
        self._kvarn_qdq_group_size = kvarn_qdq_group_size
        self._kvarn_hadamard = (
            build_hadamard(head_dim, device) if kvarn_qdq_mode == "hadamard" else None
        )
        # END KVARN_QDQ

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]

    def store_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor,
        layer_id: int,
        reqs=None,
    ) -> None:
        from minisgl.kernel import store_cache

        # BEGIN KVARN_QDQ
        v = maybe_qdq_v_for_store(
            v,
            mode=self._kvarn_qdq_mode,
            bits=self._kvarn_qdq_bits,
            head_dim=self._storage_shape[-1],
        )
        # END KVARN_QDQ
        store_cache(
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            indices=out_loc,
            k=k,
            v=v,
        )

    def quantize_completed_k_groups(self, reqs, page_table: torch.Tensor) -> None:
        if self._kvarn_qdq_mode == "none":
            return

        k_cache = self._k_buffer.view(self._num_layers, *self._storage_shape)
        for layer_id in range(self._num_layers):
            qdq_completed_k_groups_in_cache(
                k_cache[layer_id],
                page_table,
                reqs,
                mode=self._kvarn_qdq_mode,
                bits=self._kvarn_qdq_bits,
                group_size=self._kvarn_qdq_group_size,
                hadamard=self._kvarn_hadamard,
            )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._kv_buffer.dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers
