from __future__ import annotations

import functools
import math
from typing import Literal, Sequence

import torch
from minisgl.core import Req

KVarNQDQMode = Literal["none", "raw", "hadamard"]


def validate_kvarn_qdq_config(mode: str, bits: int) -> None:
    if mode not in ("none", "raw", "hadamard"):
        raise ValueError(f"Unknown KVarN QDQ mode: {mode!r}")
    if bits < 2 or bits > 8:
        raise ValueError(f"KVarN QDQ bits must be in [2, 8], got {bits}")


@functools.cache
def _hadamard_cached(dim: int, device_str: str) -> torch.Tensor:
    if dim & (dim - 1) != 0:
        raise ValueError(f"Hadamard dim must be a power of 2, got {dim}")

    h = torch.ones(1, 1, dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    return (h / math.sqrt(dim)).to(torch.device(device_str))


def build_hadamard(dim: int, device: torch.device | str) -> torch.Tensor:
    return _hadamard_cached(dim, str(torch.device(device)))


def _fake_quant_k_per_channel_across_tokens(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Asymmetric QDQ for K, with min/max over the token axis.

    mini-sglang stores K as [num_tokens, local_kv_heads, head_dim] before the
    store kernel. This matches the baseline's [B, H_kv, T, D] behavior after
    treating dim 0 as the token axis.
    """
    qmin = 0
    qmax = (1 << bits) - 1
    x_float = x.float()
    x_min = x_float.amin(dim=0, keepdim=True)
    x_max = x_float.amax(dim=0, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-8) / (qmax - qmin)
    zero_point = torch.round(qmin - x_min / scale).clamp(qmin, qmax)
    q = torch.round(x_float / scale + zero_point).clamp(qmin, qmax)
    return ((q - zero_point) * scale).to(dtype=x.dtype)


def _fake_quant_v_per_token_across_channels(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Asymmetric QDQ for V, with min/max over the channel axis."""
    qmin = 0
    qmax = (1 << bits) - 1
    x_float = x.float()
    x_min = x_float.amin(dim=-1, keepdim=True)
    x_max = x_float.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-8) / (qmax - qmin)
    zero_point = torch.round(qmin - x_min / scale).clamp(qmin, qmax)
    q = torch.round(x_float / scale + zero_point).clamp(qmin, qmax)
    return ((q - zero_point) * scale).to(dtype=x.dtype)


def maybe_qdq_v_for_store(
    v: torch.Tensor,
    *,
    mode: KVarNQDQMode,
    bits: int,
    head_dim: int,
) -> torch.Tensor:
    """Apply store-side fake QDQ for V while preserving the original layout."""
    if mode == "none":
        return v

    v_view = _view_kv_by_head(v, head_dim)
    v_out = _empty_like_with_same_stride(v)
    v_out.copy_(_fake_quant_v_per_token_across_channels(v_view, bits).reshape_as(v))
    return v_out


def qdq_completed_k_groups_in_cache(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    reqs: Sequence[Req],
    *,
    mode: KVarNQDQMode,
    bits: int,
    group_size: int,
    hadamard: torch.Tensor | None = None,
) -> None:
    if mode == "none":
        return
    if group_size <= 0:
        raise ValueError(f"KVarN QDQ group_size must be positive, got {group_size}")

    completed_groups = _completed_k_group_ranges(reqs, group_size)
    if not completed_groups:
        return

    h = None
    if mode == "hadamard":
        h = hadamard if hadamard is not None else build_hadamard(k_cache.shape[-1], k_cache.device)
        h = h.to(device=k_cache.device, dtype=torch.float32)
    elif mode != "raw":
        raise ValueError(f"Unknown KVarN QDQ mode: {mode!r}")

    for table_idx, group_start, group_end in completed_groups:
        cache_indices = page_table[table_idx, group_start:group_end].to(torch.long)
        k_group = k_cache.index_select(0, cache_indices)
        k_qdq = _qdq_k_group(k_group, bits=bits, mode=mode, hadamard=h)
        k_cache.index_copy_(0, cache_indices, k_qdq)


def _qdq_k_group(
    k_group: torch.Tensor,
    *,
    bits: int,
    mode: KVarNQDQMode,
    hadamard: torch.Tensor | None,
) -> torch.Tensor:
    if mode == "raw":
        return _fake_quant_k_per_channel_across_tokens(k_group, bits)
    assert mode == "hadamard"
    assert hadamard is not None
    k_rot = torch.matmul(k_group.float(), hadamard)
    k_rot = _fake_quant_k_per_channel_across_tokens(k_rot, bits)
    return torch.matmul(k_rot.float(), hadamard.t()).to(dtype=k_group.dtype)


def _view_kv_by_head(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    if x.shape[-1] == head_dim:
        return x.view(-1, 1, head_dim) if x.dim() == 2 else x
    if x.shape[-1] % head_dim != 0:
        raise ValueError(
            f"Cannot reshape KV tensor with shape {tuple(x.shape)} by head_dim={head_dim}"
        )
    return x.view(*x.shape[:-1], x.shape[-1] // head_dim, head_dim)


def _empty_like_with_same_stride(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_strided(
        size=x.shape,
        stride=x.stride(),
        device=x.device,
        dtype=x.dtype,
    )


def _completed_k_group_ranges(reqs: Sequence[Req], group_size: int) -> list[tuple[int, int, int]]:
    completed_groups: list[tuple[int, int, int]] = []
    for req in reqs:
        first_group_end = (req.cached_len // group_size + 1) * group_size
        for group_end in range(first_group_end, req.device_len + 1, group_size):
            completed_groups.append((req.table_idx, group_end - group_size, group_end))
    return completed_groups


def _is_cuda_graph_capturing() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_current_stream_capturing()
    except RuntimeError:
        return False
