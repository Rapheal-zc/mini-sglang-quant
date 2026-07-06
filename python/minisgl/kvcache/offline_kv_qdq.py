from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from minisgl.distributed import DistributedInfo

from .kvarn_qdq import build_hadamard

KVQuantSource = Literal["none", "online", "offline"]
KQuantMode = Literal["raw", "hadamard"]


def validate_kv_quant_config(
    *,
    k_quant_source: str,
    v_quant_source: str,
    k_quant_mode: str,
    kv_quant_metadata_path: str | None,
) -> None:
    if k_quant_source not in ("none", "online", "offline"):
        raise ValueError(f"Unknown K quant source: {k_quant_source!r}")
    if v_quant_source not in ("none", "online", "offline"):
        raise ValueError(f"Unknown V quant source: {v_quant_source!r}")
    if k_quant_mode not in ("raw", "hadamard"):
        raise ValueError(f"Unknown K quant mode: {k_quant_mode!r}")
    if (k_quant_source == "offline" or v_quant_source == "offline") and not kv_quant_metadata_path:
        raise ValueError("--kv-quant-metadata-path is required when K or V quant source is offline")


class OfflineKVQDQ:
    def __init__(
        self,
        *,
        metadata_path: str,
        num_layers: int,
        num_kv_heads: int,
        local_kv_heads: int,
        head_dim: int,
        tp_info: DistributedInfo,
        dtype: torch.dtype,
        device: torch.device,
        k_quant_mode: KQuantMode,
        validate_k_quant_mode: bool = True,
    ) -> None:
        path = Path(metadata_path)
        config_path = path / "quantize_config.json"
        scales_path = path / "kv_scales.pth"
        if not config_path.exists():
            raise FileNotFoundError(f"KV quant config not found: {config_path}")
        if not scales_path.exists():
            raise FileNotFoundError(f"KV scales not found: {scales_path}")

        with config_path.open() as f:
            config = json.load(f)
        kv_scales = torch.load(scales_path, map_location="cpu")

        self.bits = int(config.get("kv_bits", config.get("kv_bit", 8)))
        self.symm_q = bool(config.get("kv_symm_q", True))
        self.k_mode = str(config.get("kv_k_quant_mode", config.get("kv_quant_mode", "tensor-wise")))
        self.v_mode = str(config.get("kv_v_quant_mode", config.get("kv_quant_mode", "tensor-wise")))
        metadata_hadamard = bool(config.get("apply_qk_hadamard", False))
        if validate_k_quant_mode and (k_quant_mode == "hadamard") != metadata_hadamard:
            raise ValueError(
                "K quant mode and metadata Hadamard setting do not match: "
                f"k_quant_mode={k_quant_mode!r}, apply_qk_hadamard={metadata_hadamard}"
            )

        head_slice = _local_head_slice(num_kv_heads, local_kv_heads, tp_info)
        self.k_scale = self._prepare_scale(
            kv_scales["k_scale"],
            mode=self.k_mode,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            local_head_slice=head_slice,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )
        self.v_scale = self._prepare_scale(
            kv_scales["v_scale"],
            mode=self.v_mode,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            local_head_slice=head_slice,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )

        if not self.symm_q and ("k_zero" not in kv_scales or "v_zero" not in kv_scales):
            raise ValueError("Asymmetric KV quantization requires k_zero and v_zero in kv_scales.pth")
        self.k_zero = self._prepare_scale(
            kv_scales.get("k_zero", torch.zeros_like(kv_scales["k_scale"])),
            mode=self.k_mode,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            local_head_slice=head_slice,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )
        self.v_zero = self._prepare_scale(
            kv_scales.get("v_zero", torch.zeros_like(kv_scales["v_scale"])),
            mode=self.v_mode,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            local_head_slice=head_slice,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )

        self.head_dim = head_dim
        self.k_quant_mode = k_quant_mode
        self.hadamard = (
            build_hadamard(head_dim, device).to(device=device, dtype=torch.float32)
            if k_quant_mode == "hadamard"
            else None
        )

    def qdq_k(self, k: torch.Tensor, layer_id: int) -> torch.Tensor:
        k_view = _view_kv_by_head(k, self.head_dim)
        if self.k_quant_mode == "raw":
            k_qdq = self._qdq(k_view, self.k_scale[layer_id], self.k_zero[layer_id])
        else:
            assert self.hadamard is not None
            k_rot = torch.matmul(k_view.float(), self.hadamard)
            k_rot = self._qdq(k_rot, self.k_scale[layer_id], self.k_zero[layer_id])
            k_qdq = torch.matmul(k_rot.float(), self.hadamard.t())
        out = _empty_like_with_same_stride(k)
        out.copy_(k_qdq.to(dtype=k.dtype).reshape_as(k))
        return out

    def qdq_v(self, v: torch.Tensor, layer_id: int) -> torch.Tensor:
        v_view = _view_kv_by_head(v, self.head_dim)
        v_qdq = self._qdq(v_view, self.v_scale[layer_id], self.v_zero[layer_id])
        out = _empty_like_with_same_stride(v)
        out.copy_(v_qdq.to(dtype=v.dtype).reshape_as(v))
        return out

    def _qdq(self, x: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        scale = scale.float().clamp_min(1e-8)
        zero = zero.float()
        if self.symm_q:
            qmin = -(1 << (self.bits - 1))
            qmax = (1 << (self.bits - 1)) - 1
            q = torch.round(x_float / scale).clamp(qmin, qmax)
            return q * scale

        qmin = 0
        qmax = (1 << self.bits) - 1
        q = torch.round((x_float - zero) / scale).clamp(qmin, qmax)
        return q * scale + zero

    @staticmethod
    def _prepare_scale(
        tensor: torch.Tensor,
        *,
        mode: str,
        num_layers: int,
        num_kv_heads: int,
        local_head_slice: slice,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        tensor = tensor.float()
        if tensor.shape[0] != num_layers:
            raise ValueError(f"Expected {num_layers} KV scale layers, got shape {tuple(tensor.shape)}")

        if mode == "channel-wise":
            tensor = tensor.view(num_layers, num_kv_heads, head_dim)[:, local_head_slice, :]
        elif mode == "head-wise":
            tensor = tensor.view(num_layers, num_kv_heads)[:, local_head_slice].unsqueeze(-1)
        elif mode == "tensor-wise":
            tensor = tensor.view(num_layers, 1, 1)
        else:
            raise ValueError(f"Unknown KV quant mode in metadata: {mode!r}")
        return tensor.to(device=device, dtype=dtype)


def _local_head_slice(
    num_kv_heads: int,
    local_kv_heads: int,
    tp_info: DistributedInfo,
) -> slice:
    if tp_info.size > num_kv_heads:
        if tp_info.size % num_kv_heads != 0:
            raise ValueError(
                f"TP size {tp_info.size} must be divisible by num_kv_heads {num_kv_heads} "
                "when KV heads are replicated"
            )
        head_idx = tp_info.rank * num_kv_heads // tp_info.size
        return slice(head_idx, head_idx + 1)

    start = tp_info.rank * local_kv_heads
    return slice(start, start + local_kv_heads)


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
