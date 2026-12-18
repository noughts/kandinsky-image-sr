"""Pure MLX FP16 implementation of madebyollin/taef1 (Tiny AutoEncoder for FLUX).

Provides a drop-in, ultra-fast (~6x faster than full FLUX VAE, ~0.4 s vs ~2.5 s per
1024x1024 tile, <50 ms load time) VAE engine for `--fast` mode on Apple Silicon.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import hf_hub_download, try_to_load_from_cache

DEFAULT_TAEF1_REPO = "madebyollin/taef1"
_TAEF1_WEIGHTS_FILE = "diffusion_pytorch_model.safetensors"


@mx.compile
def _relu_add(a: mx.array, b: mx.array) -> mx.array:
    return nn.relu(a + b)


@dataclass(frozen=True)
class _Conv2dOp:
    weight: mx.array
    bias: mx.array | None
    stride: int = 1

    def __call__(self, x: mx.array) -> mx.array:
        out = mx.conv2d(x, self.weight, stride=self.stride, padding=1)
        if self.bias is not None:
            out = out + self.bias
        return out


@dataclass(frozen=True)
class _TinyBlock:
    c0: _Conv2dOp
    c1: _Conv2dOp
    c2: _Conv2dOp

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(self.c0(x))
        h = nn.relu(self.c1(h))
        return _relu_add(x, self.c2(h))


def _load_conv(
    weights: dict[str, mx.array],
    prefix: str,
    *,
    stride: int = 1,
    dtype: mx.Dtype = mx.float16,
) -> _Conv2dOp:
    # PyTorch (O, I, kH, kW) -> MLX (O, kH, kW, I)
    w = mx.transpose(weights[f"{prefix}.weight"], (0, 2, 3, 1)).astype(dtype)
    bias_key = f"{prefix}.bias"
    b = weights[bias_key].astype(dtype) if bias_key in weights else None
    return _Conv2dOp(weight=w, bias=b, stride=stride)


def _load_block(weights: dict[str, mx.array], prefix: str, *, dtype: mx.Dtype = mx.float16) -> _TinyBlock:
    return _TinyBlock(
        c0=_load_conv(weights, f"{prefix}.conv.0", dtype=dtype),
        c1=_load_conv(weights, f"{prefix}.conv.2", dtype=dtype),
        c2=_load_conv(weights, f"{prefix}.conv.4", dtype=dtype),
    )


def _resolve_weights_path(repo_or_path: str | Path) -> Path:
    path = Path(repo_or_path)
    if path.is_file():
        return path
    if path.is_dir():
        return path / _TAEF1_WEIGHTS_FILE
    cached = try_to_load_from_cache(repo_id=str(repo_or_path), filename=_TAEF1_WEIGHTS_FILE)
    if isinstance(cached, str):
        return Path(cached)
    return Path(hf_hub_download(repo_id=str(repo_or_path), filename=_TAEF1_WEIGHTS_FILE))


def _collect_arrays(layers: list[Callable[[mx.array], mx.array]]) -> list[mx.array]:
    arrays: list[mx.array] = []
    for layer in layers:
        if isinstance(layer, _Conv2dOp):
            arrays.append(layer.weight)
            if layer.bias is not None:
                arrays.append(layer.bias)
        elif isinstance(layer, _TinyBlock):
            arrays.extend(_collect_arrays([layer.c0, layer.c1, layer.c2]))
    return arrays


class TAEF1MLXVAEEngine:
    """Runs madebyollin/taef1 encode/decode in pure MLX FP16 on Apple Silicon GPU."""

    uses_ane = False

    def __init__(self, weights: dict[str, mx.array], *, dtype: mx.Dtype = mx.float16) -> None:
        self.dtype = dtype
        upsample2x = nn.Upsample(scale_factor=2, mode="nearest")
        self._enc_layers: list[Callable[[mx.array], mx.array]] = [
            _load_conv(weights, "encoder.layers.0", dtype=dtype),
            _load_block(weights, "encoder.layers.1", dtype=dtype),
            _load_conv(weights, "encoder.layers.2", stride=2, dtype=dtype),
            _load_block(weights, "encoder.layers.3", dtype=dtype),
            _load_block(weights, "encoder.layers.4", dtype=dtype),
            _load_block(weights, "encoder.layers.5", dtype=dtype),
            _load_conv(weights, "encoder.layers.6", stride=2, dtype=dtype),
            _load_block(weights, "encoder.layers.7", dtype=dtype),
            _load_block(weights, "encoder.layers.8", dtype=dtype),
            _load_block(weights, "encoder.layers.9", dtype=dtype),
            _load_conv(weights, "encoder.layers.10", stride=2, dtype=dtype),
            _load_block(weights, "encoder.layers.11", dtype=dtype),
            _load_block(weights, "encoder.layers.12", dtype=dtype),
            _load_block(weights, "encoder.layers.13", dtype=dtype),
            _load_conv(weights, "encoder.layers.14", dtype=dtype),
        ]
        self._dec_layers: list[Callable[[mx.array], mx.array]] = [
            _load_conv(weights, "decoder.layers.0", dtype=dtype),
            nn.relu,
            _load_block(weights, "decoder.layers.2", dtype=dtype),
            _load_block(weights, "decoder.layers.3", dtype=dtype),
            _load_block(weights, "decoder.layers.4", dtype=dtype),
            upsample2x,
            _load_conv(weights, "decoder.layers.6", dtype=dtype),
            _load_block(weights, "decoder.layers.7", dtype=dtype),
            _load_block(weights, "decoder.layers.8", dtype=dtype),
            _load_block(weights, "decoder.layers.9", dtype=dtype),
            upsample2x,
            _load_conv(weights, "decoder.layers.11", dtype=dtype),
            _load_block(weights, "decoder.layers.12", dtype=dtype),
            _load_block(weights, "decoder.layers.13", dtype=dtype),
            _load_block(weights, "decoder.layers.14", dtype=dtype),
            upsample2x,
            _load_conv(weights, "decoder.layers.16", dtype=dtype),
            _load_block(weights, "decoder.layers.17", dtype=dtype),
            _load_conv(weights, "decoder.layers.18", dtype=dtype),
        ]
        mx.eval(*_collect_arrays(self._enc_layers), *_collect_arrays(self._dec_layers))

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path = DEFAULT_TAEF1_REPO,
        *,
        dtype: mx.Dtype = mx.float16,
    ) -> TAEF1MLXVAEEngine:
        """Load TAEF1 weights directly from Hugging Face Hub or a local safetensors file."""
        weights_path = _resolve_weights_path(repo_or_path)
        return cls(mx.load(str(weights_path)), dtype=dtype)

    def encode(self, tile_nchw_f32: np.ndarray) -> np.ndarray:
        """Encode (1, 3, H, W) float32 [0, 1] -> latent (1, H//8, W//8, 16) float32."""
        x = mx.array(tile_nchw_f32, dtype=self.dtype).transpose(0, 2, 3, 1)
        for layer in self._enc_layers:
            x = layer(x)
        out = x.astype(mx.float32)
        mx.eval(out)
        return np.asarray(out)

    def decode(self, latent_nhwc_f32: np.ndarray) -> np.ndarray:
        """Decode (1, H//8, W//8, 16) float32 -> RGB (1, 3, H, W) float32 [0, 1]."""
        x = mx.tanh(mx.array(latent_nhwc_f32, dtype=self.dtype) / 3.0) * 3.0
        for layer in self._dec_layers:
            x = layer(x)
        out = mx.clip(x, 0.0, 1.0).transpose(0, 3, 1, 2).astype(mx.float32)
        mx.eval(out)
        return np.asarray(out)
