"""Accelerated Apple Silicon backend using MLX (Metal 4 NAX GPU) + CoreML (Apple Neural Engine).

Key optimizations over the PyTorch MPS BF16 pipeline:
1. Pre-bakes FP32 visual_modulation (~2.36 GB) into compact per-timestep tables (~29 MB).
2. On Apple M5+ (Metal 4 Neural Accelerators), runs W8A8 INT8xINT8 DiT blocks via custom
   `mpp::tensor_ops::matmul2d` Metal 4 kernels with fused LayerNorm+AdaLN+quantization,
   fused QK-RMSNorm+3D-RoPE+FP16 SDPA, and fused GELU / gated-residual epilogues.
3. Keeps DiT blocks resident in unified memory when RAM headroom permits (falling back to
   async block streaming on lower-memory Macs).
4. Offloads FLUX AutoencoderKL encode/decode to Apple Neural Engine via CoreML FP16 and
   pipelines ANE encode/decode concurrently with GPU DiT across tiles.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download, try_to_load_from_cache
from loguru import logger
from PIL import Image
from safetensors import safe_open

from kandinsky_image_sr.image_processor import image_to_tensor, tensor_to_pil
from kandinsky_image_sr.metal4_nax import (
    attn_transpose_quant_int8,
    ln_mod_quant_int8,
    nax_w8a8_linear,
    nax_w8a8_linear_residual,
    qkv_rope_fp16,
    quant_row_int8,
    quantize_weight_int8,
    supports_metal4_nax,
)
from kandinsky_image_sr.pipeline import DEFAULT_OVERLAP, DEFAULT_TIMESTEPS, KandinskyImageSROutput, resolve_timestep
from kandinsky_image_sr.tiling import boundary_aware_window, pad_to_min_tile, tile_positions

DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "kandinsky-image-sr" / "mlx"
CACHE_FORMAT_VERSION = 1

_BASE_BLOCK_KEYS = frozenset(
    {
        "xattn_bias_table",
        "self_attention.to_query.weight",
        "self_attention.to_query.bias",
        "self_attention.to_key.weight",
        "self_attention.to_key.bias",
        "self_attention.to_value.weight",
        "self_attention.to_value.bias",
        "self_attention.query_norm.weight",
        "self_attention.key_norm.weight",
        "self_attention.out_layer.weight",
        "self_attention.out_layer.bias",
        "feed_forward.in_layer.weight",
        "feed_forward.out_layer.weight",
    }
)


# ---------------------------------------------------------------------------
# Pure math helpers & compiled MLX DiT kernels
# ---------------------------------------------------------------------------


def build_rope_3d(
    height: int,
    width: int,
    axes_dims: tuple[int, int, int] = (32, 48, 48),
    scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    max_period: float = 10000.0,
) -> tuple[mx.array, mx.array]:
    """Build (cos, sin) tables for Kandinsky 5 3D RoPE in bfloat16."""

    def _freqs(dim: int) -> mx.array:
        return mx.exp(-math.log(max_period) * mx.arange(0, dim, dtype=mx.float32) / dim)

    args_t = mx.zeros((1, axes_dims[0] // 2), dtype=mx.float32) / scale_factor[0]
    args_h = (mx.arange(height, dtype=mx.float32)[:, None] * _freqs(axes_dims[1] // 2)[None, :]) / scale_factor[1]
    args_w = (mx.arange(width, dtype=mx.float32)[:, None] * _freqs(axes_dims[2] // 2)[None, :]) / scale_factor[2]

    t_grid = mx.broadcast_to(args_t[None, :, None, None, :], (1, 1, height, width, axes_dims[0] // 2))
    h_grid = mx.broadcast_to(args_h[None, None, :, None, :], (1, 1, height, width, axes_dims[1] // 2))
    w_grid = mx.broadcast_to(args_w[None, None, None, :, :], (1, 1, height, width, axes_dims[2] // 2))
    args = mx.concatenate([t_grid, h_grid, w_grid], axis=-1).reshape(1, height * width, 1, -1)
    return mx.cos(args).astype(mx.bfloat16), mx.sin(args).astype(mx.bfloat16)


def _max_working_set_bytes() -> int:
    try:
        return int(mx.device_info().get("max_recommended_working_set_size", 0))
    except Exception:
        return 0


def resolve_precision(precision: str) -> str:
    """Resolve 'auto' to 'w8a8' on Metal 4 NAX GPUs with >= 10 GB working set, else 'q4'."""
    if precision != "auto":
        return precision
    if _max_working_set_bytes() >= 10 * 1024**3 and supports_metal4_nax():
        return "w8a8"
    return "q4"


@mx.compile
def _pre_ln_bf16(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    return mx.fast.layer_norm(x, None, None, 1e-5) * (scale + 1.0) + shift


@mx.compile
def _qk_rope_bf16(
    qkv: mx.array,
    q_norm: mx.array,
    k_norm: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    q, k, v = mx.split(qkv, 3, axis=-1)
    b, s, d = q.shape
    head_dim = q_norm.shape[0]
    num_heads = d // head_dim

    def _apply_rope(proj: mx.array, norm_w: mx.array) -> mx.array:
        normed = mx.fast.rms_norm(proj.reshape(b, s, num_heads, head_dim), norm_w, 1e-6)
        even, odd = normed[..., 0::2], normed[..., 1::2]
        rotated = mx.stack([even * cos - odd * sin, even * sin + odd * cos], axis=-1)
        return rotated.reshape(b, s, num_heads, head_dim).transpose(0, 2, 1, 3)

    return _apply_rope(q, q_norm), _apply_rope(k, k_norm), v.reshape(b, s, num_heads, head_dim).transpose(0, 2, 1, 3)


@mx.compile
def _post_attn_ln_bf16(
    x: mx.array,
    attn: mx.array,
    sa_gate: mx.array,
    xattn_bias: mx.array,
    ff_scale: mx.array,
    ff_shift: mx.array,
) -> tuple[mx.array, mx.array]:
    x = x + sa_gate * attn + xattn_bias
    h = mx.fast.layer_norm(x, None, None, 1e-5) * (ff_scale + 1.0) + ff_shift
    return x, h


@mx.compile
def _post_ff_bf16(x: mx.array, ff: mx.array, ff_gate: mx.array) -> mx.array:
    return x + ff_gate * ff


@mx.compile
def _gelu_fast(x: mx.array) -> mx.array:
    return nn.gelu_fast_approx(x)


# ---------------------------------------------------------------------------
# One-time cache preparation (I/O boundary)
# ---------------------------------------------------------------------------


def _resolve_model_dir(model: str | Path) -> Path:
    path = Path(model)
    if path.is_dir():
        return path
    cached = try_to_load_from_cache(repo_id=str(model), filename="model_index.json")
    if isinstance(cached, str):
        snap_dir = Path(cached).parent
        if (snap_dir / "transformer" / "config.json").is_file() and (snap_dir / "vae" / "config.json").is_file():
            return snap_dir
    return Path(snapshot_download(repo_id=str(model)))


def _cache_key(model_dir: Path, precision: str, group_size: int) -> str:
    digest = hashlib.sha256(str(model_dir.resolve()).encode()).hexdigest()[:12]
    if precision == "w8a8":
        return f"v{CACHE_FORMAT_VERSION}_{digest}_w8a8"
    return f"v{CACHE_FORMAT_VERSION}_{digest}_{precision}_gs{group_size}"


def _save_dit_block(
    block_tensors: dict[str, mx.array],
    te_silu: mx.array,
    *,
    has_baked_mod: bool,
    precision: str,
    bits: int,
    group_size: int,
    out_path: Path,
) -> None:
    if has_baked_mod:
        mod_table = block_tensors["visual_modulation_table"].astype(mx.bfloat16)
    else:
        mod_w = block_tensors["visual_modulation.out_layer.weight"].astype(mx.float32)
        mod_b = block_tensors["visual_modulation.out_layer.bias"].astype(mx.float32)
        sa_mod, _, ff_mod = mx.split(te_silu @ mod_w.T + mod_b, 3, axis=-1)
        mod_table = mx.concatenate([sa_mod, ff_mod], axis=-1).astype(mx.bfloat16)

    qkv_w = mx.concatenate(
        [
            block_tensors["self_attention.to_query.weight"].astype(mx.bfloat16),
            block_tensors["self_attention.to_key.weight"].astype(mx.bfloat16),
            block_tensors["self_attention.to_value.weight"].astype(mx.bfloat16),
        ],
        axis=0,
    )
    qkv_b = mx.concatenate(
        [
            block_tensors["self_attention.to_query.bias"].astype(mx.bfloat16),
            block_tensors["self_attention.to_key.bias"].astype(mx.bfloat16),
            block_tensors["self_attention.to_value.bias"].astype(mx.bfloat16),
        ],
        axis=0,
    )

    save_dict: dict[str, mx.array] = {
        "mod_table": mod_table,
        "xattn_bias": block_tensors["xattn_bias_table"].astype(mx.bfloat16),
        "q_norm": block_tensors["self_attention.query_norm.weight"].astype(mx.bfloat16),
        "k_norm": block_tensors["self_attention.key_norm.weight"].astype(mx.bfloat16),
        "qkv_b": qkv_b,
        "out_b": block_tensors["self_attention.out_layer.bias"].astype(mx.bfloat16),
    }
    weights = (
        ("qkv", qkv_w),
        ("out", block_tensors["self_attention.out_layer.weight"].astype(mx.bfloat16)),
        ("ff1", block_tensors["feed_forward.in_layer.weight"].astype(mx.bfloat16)),
        ("ff2", block_tensors["feed_forward.out_layer.weight"].astype(mx.bfloat16)),
    )
    for name, weight in weights:
        if precision == "w8a8":
            wq, sc = quantize_weight_int8(weight)
            save_dict[f"{name}_wq"] = wq
            save_dict[f"{name}_sc"] = sc
        elif bits > 0:
            wq, sc, bi = mx.quantize(weight, group_size=group_size, bits=bits)
            save_dict[f"{name}_wq"] = wq
            save_dict[f"{name}_sc"] = sc
            save_dict[f"{name}_bi"] = bi
        else:
            save_dict[f"{name}_w"] = weight
    mx.eval(*save_dict.values())
    mx.save_safetensors(str(out_path), save_dict)


def prepare_dit_cache(
    model_dir: Path,
    cache_dir: Path,
    *,
    precision: str = "q4",
    group_size: int = 64,
) -> Path:
    """Convert a Diffusers Kandinsky ImageSR transformer into per-block baked MLX shards."""
    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        return cache_dir

    precision = resolve_precision(precision)
    bits_map = {"q4": 4, "q8": 8, "bf16": 0, "w8a8": 8}
    bits = bits_map.get(precision)
    if bits is None:
        raise ValueError(f"Unsupported precision {precision!r}; expected 'auto', 'w8a8', 'q4', 'q8', or 'bf16'")

    logger.info("Building MLX DiT cache ({}, gs={}) at {}", precision, group_size, cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tf_dir = model_dir / "transformer"
    cfg = json.loads((tf_dir / "config.json").read_text())

    index_path = tf_dir / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        te_shard = weight_map["time_embed_table"]
        shards = sorted(set(weight_map.values()))
    else:
        te_shard = "diffusion_pytorch_model.safetensors"
        shards = [te_shard]

    with safe_open(tf_dir / te_shard, framework="np") as reader:
        te_table = mx.array(reader.get_tensor("time_embed_table"), dtype=mx.float32)
    te_silu = nn.silu(te_table)
    mx.eval(te_silu)

    has_baked_mod = bool(cfg.get("baked_visual_modulation", False))
    mod_keys = (
        {"visual_modulation_table"}
        if has_baked_mod
        else {"visual_modulation.out_layer.weight", "visual_modulation.out_layer.bias"}
    )
    required_block_keys = _BASE_BLOCK_KEYS | mod_keys

    small_tensors: dict[str, mx.array] = {}
    block_raw: dict[int, dict[str, mx.array]] = {}

    for shard_name in shards:
        shard_data = mx.load(str(tf_dir / shard_name))
        for k, v in shard_data.items():
            if k.startswith("visual_transformer_blocks."):
                parts = k.split(".")
                b_idx = int(parts[1])
                block_raw.setdefault(b_idx, {})[".".join(parts[2:])] = v
            else:
                small_tensors[k] = v
        del shard_data

        for b_idx in list(block_raw.keys()):
            if not required_block_keys <= block_raw[b_idx].keys():
                continue
            _save_dit_block(
                block_raw.pop(b_idx),
                te_silu,
                has_baked_mod=has_baked_mod,
                precision=precision,
                bits=bits,
                group_size=group_size,
                out_path=cache_dir / f"block_{b_idx:02d}.safetensors",
            )
            mx.clear_cache()

    if block_raw:
        raise RuntimeError(f"Incomplete transformer blocks during MLX cache build: {sorted(block_raw)}")

    out_mod_w = small_tensors["out_layer.modulation.out_layer.weight"].astype(mx.float32)
    out_mod_b = small_tensors["out_layer.modulation.out_layer.bias"].astype(mx.float32)
    head_dict = {
        "vis_in_w": small_tensors["visual_embeddings.in_layer.weight"].astype(mx.bfloat16),
        "vis_in_b": small_tensors["visual_embeddings.in_layer.bias"].astype(mx.bfloat16),
        "out_mod_table": te_silu @ out_mod_w.T + out_mod_b,
        "out_w": small_tensors["out_layer.out_layer.weight"].astype(mx.bfloat16),
        "out_b": small_tensors["out_layer.out_layer.bias"].astype(mx.bfloat16),
    }
    mx.eval(*head_dict.values())
    mx.save_safetensors(str(cache_dir / "head.safetensors"), head_dict)

    meta_path.write_text(
        json.dumps(
            {
                "version": CACHE_FORMAT_VERSION,
                "precision": precision,
                "bits": bits,
                "group_size": group_size,
                "baked_timesteps": [float(v) for v in cfg["baked_timesteps"]],
                "num_blocks": int(cfg["num_visual_blocks"]),
                "model_dim": int(cfg["model_dim"]),
                "axes_dims": [int(v) for v in cfg["axes_dims"]],
                "baked_latent_size": int(cfg.get("baked_latent_size", 128)),
                "visual_cond": bool(cfg.get("visual_cond", False)),
            },
            indent=2,
        )
    )
    return cache_dir


# ---------------------------------------------------------------------------
# CoreML (Apple Neural Engine) VAE backend
# ---------------------------------------------------------------------------


def _export_coreml(
    module: torch.nn.Module,
    input_shape: tuple[int, ...],
    *,
    in_name: str,
    out_name: str,
    out_dtype: Any,
    out_path: Path,
) -> None:
    import coremltools as ct

    exported = torch.export.export(module.eval(), (torch.randn(*input_shape),)).run_decompositions({})
    mlmodel = ct.convert(
        exported,
        inputs=[ct.TensorType(name=in_name, shape=input_shape, dtype=np.float16)],
        outputs=[ct.TensorType(name=out_name, dtype=out_dtype)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
    )
    mlmodel.save(str(out_path))


def _prepare_coreml_vae(model_dir: Path, vae_cache_dir: Path, tile_size: int) -> tuple[Path, Path]:
    """Convert FLUX VAE Encoder/Decoder once to CoreML MLProgram FP16 packages."""
    enc_path = vae_cache_dir / f"vae_enc_{tile_size}.mlpackage"
    dec_path = vae_cache_dir / f"vae_dec_{tile_size}.mlpackage"
    if enc_path.exists() and dec_path.exists():
        return enc_path, dec_path

    from diffusers import AutoencoderKL

    class _FusedCoreMLAttnProcessor:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
            residual = hidden_states
            b, c, h, w = hidden_states.shape
            x = attn.group_norm(hidden_states).reshape(b, c, h * w).transpose(1, 2)
            q = attn.to_q(x).unsqueeze(1)
            k = attn.to_k(x).unsqueeze(1)
            v = attn.to_v(x).unsqueeze(1)
            out = F.scaled_dot_product_attention(q, k, v).squeeze(1)
            return residual + attn.to_out[0](out).transpose(1, 2).reshape(b, c, h, w)

    class _EncWrapper(torch.nn.Module):
        def __init__(self, vae: AutoencoderKL):
            super().__init__()
            self.encoder = vae.encoder
            self.scaling_factor = float(vae.config.scaling_factor)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.encoder(x * 2.0 - 1.0)[:, :16, :, :] * self.scaling_factor

    class _DecWrapper(torch.nn.Module):
        def __init__(self, vae: AutoencoderKL):
            super().__init__()
            self.decoder = vae.decoder
            self.scaling_factor = float(vae.config.scaling_factor)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return (self.decoder(z / self.scaling_factor).clamp(-1.0, 1.0) + 1.0) * 0.5

    logger.info("Converting FLUX VAE ({}x{}) to CoreML Apple Neural Engine packages...", tile_size, tile_size)
    vae_cache_dir.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(model_dir / "vae", torch_dtype=torch.float32).eval()
    vae.set_attn_processor(_FusedCoreMLAttnProcessor())

    latent_size = tile_size // 8
    with torch.no_grad():
        if not enc_path.exists():
            _export_coreml(
                _EncWrapper(vae),
                (1, 3, tile_size, tile_size),
                in_name="image",
                out_name="latent",
                out_dtype=np.float32,
                out_path=enc_path,
            )
        if not dec_path.exists():
            _export_coreml(
                _DecWrapper(vae),
                (1, 16, latent_size, latent_size),
                in_name="latent",
                out_name="image",
                out_dtype=np.float16,
                out_path=dec_path,
            )

    return enc_path, dec_path


class VAEEngine(Protocol):
    """Minimal interface shared by CoreML ANE FLUX VAE and MLX TAEF1 VAE."""

    uses_ane: bool

    def encode(self, tile_nchw_f32: np.ndarray) -> np.ndarray: ...

    def decode(self, latent_nhwc_f32: np.ndarray) -> np.ndarray: ...


class CoreMLVAEEngine:
    """Runs FLUX VAE encode/decode on Apple Neural Engine (0 GPU memory)."""

    uses_ane = True

    def __init__(self, enc_path: Path, dec_path: Path) -> None:
        import coremltools as ct

        # Load encoder and decoder concurrently to halve startup latency.
        with ThreadPoolExecutor(max_workers=2) as pool:
            enc_fut = pool.submit(ct.models.MLModel, str(enc_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            dec_fut = pool.submit(ct.models.MLModel, str(dec_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            self._enc = enc_fut.result()
            self._dec = dec_fut.result()

    def encode(self, tile_nchw_f32: np.ndarray) -> np.ndarray:
        """Encode (1, 3, H, W) float32 [0, 1] -> latent (1, H//8, W//8, 16) float32."""
        out = self._enc.predict({"image": np.ascontiguousarray(tile_nchw_f32, dtype=np.float16)})
        return np.ascontiguousarray(out["latent"].transpose(0, 2, 3, 1), dtype=np.float32)

    def decode(self, latent_nhwc_f32: np.ndarray) -> np.ndarray:
        """Decode (1, H//8, W//8, 16) float32 -> RGB (1, 3, H, W) float32 [0, 1]."""
        z_f16 = np.ascontiguousarray(latent_nhwc_f32.transpose(0, 3, 1, 2), dtype=np.float16)
        out = self._dec.predict({"latent": z_f16})
        return np.ascontiguousarray(out["image"], dtype=np.float32)


# ---------------------------------------------------------------------------
# Accelerated MLX DiT (Metal 4 NAX W8A8 / Q4 / Q8 / BF16) + Pipelined ANE VAE
# ---------------------------------------------------------------------------


def _should_keep_blocks_resident(dit_cache_dir: Path, num_blocks: int) -> bool:
    """Return True if all DiT blocks fit comfortably in unified memory alongside activations."""
    total_bytes = sum(
        (dit_cache_dir / f"block_{i:02d}.safetensors").stat().st_size
        for i in range(num_blocks)
        if (dit_cache_dir / f"block_{i:02d}.safetensors").is_file()
    )
    max_ws = _max_working_set_bytes()
    return max_ws > 0 and total_bytes + 3 * 1024**3 <= max_ws


class KandinskyImageSRMLXPipeline:
    """Accelerated Apple Silicon pipeline combining Metal 4 NAX MLX DiT and pipelined CoreML ANE VAE."""

    def __init__(
        self,
        dit_cache_dir: Path,
        vae_engine: VAEEngine,
        model_index: dict[str, Any],
    ) -> None:
        self.dit_cache_dir = dit_cache_dir
        self.vae = vae_engine

        meta = json.loads((dit_cache_dir / "meta.json").read_text())
        self.bits = int(meta["bits"])
        self.group_size = int(meta["group_size"])
        self.precision = str(meta.get("precision", "bf16" if self.bits == 0 else f"q{self.bits}"))
        self.num_blocks = int(meta["num_blocks"])
        self.model_dim = int(meta["model_dim"])
        axes_dims = tuple(int(v) for v in meta["axes_dims"])
        self.head_dim = sum(axes_dims)
        self.scale = self.head_dim**-0.5
        self.baked_timesteps = tuple(float(v) for v in meta["baked_timesteps"])
        baked_latent_size = int(meta["baked_latent_size"])
        self.visual_cond = bool(meta["visual_cond"])

        self.upscale_factors = tuple(int(v) for v in model_index.get("upscale_factors", (1, 2, 4)))
        raw_t = model_index.get("one_step_t_by_factor") or DEFAULT_TIMESTEPS
        self.one_step_t_by_factor = {str(k): float(v) for k, v in raw_t.items()}
        if 1 in self.upscale_factors:
            self.one_step_t_by_factor.setdefault("1", DEFAULT_TIMESTEPS[1])
        self.tile_size = int(model_index.get("tile_size", baked_latent_size * 8))
        scale_factor = tuple(float(v) for v in model_index.get("scale_factor", (1.0, 1.0, 1.0)))

        self.head = mx.load(str(dit_cache_dir / "head.safetensors"))
        grid = baked_latent_size // 2
        cos, sin = build_rope_3d(grid, grid, axes_dims, scale_factor)
        self.cos_2d = mx.contiguous(cos.reshape(grid * grid, self.head_dim // 2))
        self.sin_2d = mx.contiguous(sin.reshape(grid * grid, self.head_dim // 2))
        mx.eval(*self.head.values(), self.cos_2d, self.sin_2d)

        self._resident_blocks: list[dict[str, mx.array]] | None = None
        if _should_keep_blocks_resident(dit_cache_dir, self.num_blocks):
            mx.set_cache_limit(2 * 1024 * 1024 * 1024)
            self._resident_blocks = self._load_all_blocks()
        else:
            mx.set_cache_limit(256 * 1024 * 1024)

    def _load_all_blocks(self) -> list[dict[str, mx.array]]:
        blocks: list[dict[str, mx.array]] = []
        for i in range(self.num_blocks):
            data = mx.load(str(self.dit_cache_dir / f"block_{i:02d}.safetensors"))
            blocks.append(data)
        mx.eval(*(v for blk in blocks for v in blk.values()))
        return blocks

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path,
        *,
        precision: str = "auto",
        group_size: int = 64,
        cache_root: Path | None = None,
        fast: bool = False,
    ) -> KandinskyImageSRMLXPipeline:
        """Load (and build on first run) the MLX + CoreML ANE (or TAEF1 fast) pipeline from a Diffusers bundle."""
        model_dir = _resolve_model_dir(model)
        model_index = json.loads((model_dir / "model_index.json").read_text())
        root = cache_root or DEFAULT_CACHE_ROOT
        resolved_precision = resolve_precision(precision)
        dit_cache = prepare_dit_cache(
            model_dir,
            root / _cache_key(model_dir, resolved_precision, group_size),
            precision=resolved_precision,
            group_size=group_size,
        )
        if fast:
            from kandinsky_image_sr.taef1_mlx import TAEF1MLXVAEEngine

            vae_engine: VAEEngine = TAEF1MLXVAEEngine.from_pretrained()
        else:
            tile_size = int(model_index.get("tile_size", 1024))
            vae_digest = hashlib.sha256(str((model_dir / "vae").resolve()).encode()).hexdigest()[:12]
            enc_path, dec_path = _prepare_coreml_vae(model_dir, root / f"vae_{vae_digest}", tile_size)
            vae_engine = CoreMLVAEEngine(enc_path, dec_path)
        return cls(dit_cache, vae_engine, model_index)

    def _linear(self, inp: mx.array, blk: dict[str, mx.array], name: str, has_bias: bool) -> mx.array:
        if self.bits > 0:
            out = mx.quantized_matmul(
                inp,
                blk[f"{name}_wq"],
                blk[f"{name}_sc"],
                blk[f"{name}_bi"],
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        else:
            out = inp @ blk[f"{name}_w"].T
        if has_bias:
            out = out + blk[f"{name}_b"]
        return out

    def _run_block_w8a8(self, x: mx.array, blk: dict[str, mx.array], t_idx: int) -> mx.array:
        sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate = mx.split(blk["mod_table"][t_idx], 6, axis=-1)

        hq, sh = ln_mod_quant_int8(x, sa_scale, sa_shift)
        qkv = nax_w8a8_linear(hq, sh, blk["qkv_wq"], blk["qkv_sc"], blk["qkv_b"], gelu=False)
        q, k, v = qkv_rope_fp16(qkv, blk["q_norm"], blk["k_norm"], self.cos_2d, self.sin_2d)
        attn = mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=self.scale)[0]
        aq, sa = attn_transpose_quant_int8(attn)
        x = nax_w8a8_linear_residual(
            aq,
            sa,
            blk["out_wq"],
            blk["out_sc"],
            x,
            sa_gate,
            blk["out_b"],
            blk["xattn_bias"][t_idx],
        )

        ffq, sff = ln_mod_quant_int8(x, ff_scale, ff_shift)
        ff1 = nax_w8a8_linear(ffq, sff, blk["ff1_wq"], blk["ff1_sc"], None, gelu=True)
        ff1q, sff1 = quant_row_int8(ff1)
        return nax_w8a8_linear_residual(
            ff1q,
            sff1,
            blk["ff2_wq"],
            blk["ff2_sc"],
            x,
            ff_gate,
            None,
            None,
        )

    def _run_block_standard(
        self,
        x: mx.array,
        blk: dict[str, mx.array],
        t_idx: int,
        b: int,
        seq_len: int,
    ) -> mx.array:
        sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate = mx.split(blk["mod_table"][t_idx], 6, axis=-1)
        h_in = _pre_ln_bf16(x, sa_scale, sa_shift)
        qkv = self._linear(h_in, blk, "qkv", True)
        if b == 1 and self.head_dim <= 128 and self.head_dim % 2 == 0:
            q, k, v = qkv_rope_fp16(
                qkv.reshape(seq_len, 3 * self.model_dim),
                blk["q_norm"],
                blk["k_norm"],
                self.cos_2d,
                self.sin_2d,
            )
            attn = mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=self.scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(b, seq_len, self.model_dim).astype(mx.bfloat16)
        else:
            q, k, v = _qk_rope_bf16(
                qkv,
                blk["q_norm"],
                blk["k_norm"],
                self.cos_2d[None, :, None, :],
                self.sin_2d[None, :, None, :],
            )
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(b, seq_len, self.model_dim)
        attn = self._linear(attn, blk, "out", True)
        x, h_ff = _post_attn_ln_bf16(x, attn, sa_gate, blk["xattn_bias"][t_idx], ff_scale, ff_shift)
        ff = self._linear(_gelu_fast(self._linear(h_ff, blk, "ff1", False)), blk, "ff2", False)
        return _post_ff_bf16(x, ff, ff_gate)

    def _infer_dit(self, lq_nhwc_np: np.ndarray, timestep: float) -> np.ndarray:
        t_idx = min(range(len(self.baked_timesteps)), key=lambda i: abs(self.baked_timesteps[i] - timestep))
        lq = mx.array(lq_nhwc_np, dtype=mx.float32)
        if self.visual_cond:
            mask = mx.ones((*lq.shape[:-1], 1), dtype=mx.float32)
            inp_latent = mx.concatenate([lq, lq, mask], axis=-1)
        else:
            inp_latent = lq

        b, h, w, c_in = inp_latent.shape
        seq_len = (h // 2) * (w // 2)
        x = inp_latent.reshape(b, h // 2, 2, w // 2, 2, c_in).transpose(0, 1, 3, 2, 4, 5).reshape(b, seq_len, 4 * c_in)
        x = (x.astype(mx.bfloat16) @ self.head["vis_in_w"].T) + self.head["vis_in_b"]

        use_w8a8 = self.precision == "w8a8"
        if use_w8a8:
            x = x.reshape(seq_len, self.model_dim)

        def _run_block(cur_x: mx.array, blk: dict[str, mx.array]) -> mx.array:
            if use_w8a8:
                return self._run_block_w8a8(cur_x, blk, t_idx)
            return self._run_block_standard(cur_x, blk, t_idx, b, seq_len)

        if self._resident_blocks is not None:
            for i, blk in enumerate(self._resident_blocks):
                x = _run_block(x, blk)
                if (i + 1) % 10 == 0:
                    mx.async_eval(x)
        else:
            mx.eval(x)

            def _load_blk(index: int) -> dict[str, mx.array]:
                data = mx.load(str(self.dit_cache_dir / f"block_{index:02d}.safetensors"))
                mx.eval(*data.values())
                return data

            with ThreadPoolExecutor(max_workers=1) as pool:
                futures = {i: pool.submit(_load_blk, i) for i in range(min(2, self.num_blocks))}
                for i in range(self.num_blocks):
                    blk = futures.pop(i).result()
                    if i + 2 < self.num_blocks:
                        futures[i + 2] = pool.submit(_load_blk, i + 2)
                    x = _run_block(x, blk)
                    mx.eval(x)
                    del blk

        if use_w8a8:
            x = x.reshape(b, seq_len, self.model_dim)

        shift, scale = mx.split(self.head["out_mod_table"][t_idx], 2, axis=-1)
        x = (mx.fast.layer_norm(x.astype(mx.float32), None, None, 1e-5) * (scale + 1.0) + shift).astype(mx.bfloat16)
        x = (x @ self.head["out_w"].T) + self.head["out_b"]
        out_c = lq.shape[-1]
        pred = x.reshape(b, h // 2, w // 2, out_c, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(b, h, w, out_c)
        corrected = lq - timestep * pred.astype(mx.float32)
        mx.eval(corrected)
        return np.asarray(corrected)

    def __call__(
        self,
        image: Image.Image | np.ndarray | torch.Tensor | str | Path,
        *,
        upscale_factor: int = 4,
        one_step_t: float | None = None,
        creativity: int | None = None,
        tile_size: int | None = None,
        overlap: float = DEFAULT_OVERLAP,
        output_type: str = "pil",
        return_dict: bool = True,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> KandinskyImageSROutput | tuple[Any]:
        """Super-resolve one image using the MLX (Metal 4 NAX) + pipelined CoreML ANE backend."""
        upscale_factor = int(upscale_factor)
        if upscale_factor not in self.upscale_factors:
            raise ValueError(f"this model bundle supports upscale_factor {self.upscale_factors}, got {upscale_factor}")
        tile_size = int(tile_size or self.tile_size)
        if tile_size != self.tile_size:
            raise ValueError(f"this MLX/CoreML pipeline requires tile_size={self.tile_size}, got {tile_size}")
        if tile_size <= 0 or tile_size % upscale_factor:
            raise ValueError("tile_size must be positive and divisible by upscale_factor")
        overlap = float(overlap)
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must lie in [0, 1)")

        timestep = resolve_timestep(
            upscale_factor, one_step_t, creativity, self.one_step_t_by_factor, self.baked_timesteps
        )

        input_tensor = image_to_tensor(str(image) if isinstance(image, Path) else image)
        lq_tile = tile_size // upscale_factor
        stride = max(1, int(lq_tile * (1.0 - overlap)))
        padded, orig_h, orig_w = pad_to_min_tile(input_tensor, lq_tile)
        tops = tile_positions(padded.shape[-2], lq_tile, stride)
        lefts = tile_positions(padded.shape[-1], lq_tile, stride)

        out_h, out_w = padded.shape[-2] * upscale_factor, padded.shape[-1] * upscale_factor
        accumulator = np.zeros((3, out_h, out_w), dtype=np.float32)
        weights = np.zeros((1, out_h, out_w), dtype=np.float32)
        cpu = torch.device("cpu")

        tile_specs = [(row, col, top, left) for row, top in enumerate(tops) for col, left in enumerate(lefts)]
        total_tiles = len(tile_specs)
        completed_tiles = 0
        if on_progress is not None:
            on_progress(0, total_tiles)

        def _prep_and_encode(spec: tuple[int, int, int, int]) -> np.ndarray:
            _, _, top, left = spec
            tile = padded[:, :, top : top + lq_tile, left : left + lq_tile]
            if upscale_factor != 1:
                tile = F.interpolate(tile, size=(tile_size, tile_size), mode="bicubic", align_corners=False)
            return self.vae.encode(tile.clamp(0.0, 1.0).numpy())

        def _decode_and_blend(spec: tuple[int, int, int, int], corrected: np.ndarray) -> None:
            row, col, top, left = spec
            decoded = self.vae.decode(corrected)[0]
            window = boundary_aware_window(
                tile_size,
                tile_size,
                top=row == 0,
                bottom=row == len(tops) - 1,
                left=col == 0,
                right=col == len(lefts) - 1,
                device=cpu,
            ).numpy()[None, :, :]
            top_hr, left_hr = top * upscale_factor, left * upscale_factor
            accumulator[:, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += decoded * window
            weights[:, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += window

        def _advance_progress() -> None:
            nonlocal completed_tiles
            completed_tiles += 1
            if on_progress is not None:
                on_progress(completed_tiles, total_tiles)

        def _drain_decode(fut: Future[None] | None) -> None:
            if fut is not None:
                fut.result()
                _advance_progress()

        if total_tiles == 1 or not self.vae.uses_ane:
            for spec in tile_specs:
                lq = _prep_and_encode(spec)
                corrected = self._infer_dit(lq, timestep)
                _decode_and_blend(spec, corrected)
                _advance_progress()
        else:
            # Overlap ANE (CoreML VAE decode[i-1] + encode[i+1]) with GPU (MLX DiT[i]).
            with ThreadPoolExecutor(max_workers=1) as ane_pool:
                enc_fut: Future[np.ndarray] = ane_pool.submit(_prep_and_encode, tile_specs[0])
                pending_dec: Future[None] | None = None

                for idx, spec in enumerate(tile_specs):
                    lq = enc_fut.result()
                    if idx + 1 < total_tiles:
                        enc_fut = ane_pool.submit(_prep_and_encode, tile_specs[idx + 1])

                    corrected = self._infer_dit(lq, timestep)
                    _drain_decode(pending_dec)
                    pending_dec = ane_pool.submit(_decode_and_blend, spec, corrected)

                _drain_decode(pending_dec)

        merged = (accumulator / np.maximum(weights, 1e-6))[:, : orig_h * upscale_factor, : orig_w * upscale_factor]
        tensor = torch.from_numpy(np.clip(merged, 0.0, 1.0)).unsqueeze(0)
        if output_type == "pil":
            output: Any = [tensor_to_pil(tensor)]
        elif output_type == "np":
            output = tensor.permute(0, 2, 3, 1).numpy()
        elif output_type == "pt":
            output = tensor
        else:
            raise ValueError("output_type must be 'pil', 'np', or 'pt'")

        if not return_dict:
            return (output,)
        return KandinskyImageSROutput(images=output)
