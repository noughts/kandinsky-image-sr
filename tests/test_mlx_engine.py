from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from kandinsky_image_sr.baked_transformer import KandinskyImageSRBakedTransformer3DModel
from kandinsky_image_sr.mlx_engine import (
    KandinskyImageSRMLXPipeline,
    build_rope_3d,
    prepare_dit_cache,
)
from kandinsky_image_sr.pipeline import KandinskyImageSROutput, resolve_timestep


def test_resolve_timestep_presets_and_validation() -> None:
    defaults = {"1": 0.05, "2": 0.15, "4": 0.244}
    baked = (0.05, 0.07, 0.15, 0.17, 0.244, 0.38)
    assert resolve_timestep(4, None, None, defaults, baked) == pytest.approx(0.244)
    assert resolve_timestep(4, None, 0, defaults, baked) == pytest.approx(0.17)
    assert resolve_timestep(4, 0.38, None, defaults, baked) == pytest.approx(0.38)

    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_timestep(4, 0.244, 4, defaults, baked)
    with pytest.raises(ValueError, match="not present in this baked model"):
        resolve_timestep(4, 0.25, None, defaults, baked)
    with pytest.raises(ValueError, match="integer from 0 to 8"):
        resolve_timestep(4, None, 9, defaults, baked)


def test_build_rope_3d_shape() -> None:
    cos, sin = build_rope_3d(4, 4, axes_dims=(4, 4, 4))
    assert cos.shape == (1, 16, 1, 6)
    assert sin.shape == (1, 16, 1, 6)


def test_prepare_dit_cache_and_infer_roundtrip(tmp_path: Path) -> None:
    model = KandinskyImageSRBakedTransformer3DModel(
        in_visual_dim=4,
        out_visual_dim=4,
        time_dim=8,
        patch_size=(1, 2, 2),
        model_dim=64,
        ff_dim=128,
        num_visual_blocks=2,
        axes_dims=(4, 4, 8),
        visual_cond=False,
        attention_type="regular",
        baked_timesteps=(0.15, 0.244),
        baked_latent_size=4,
        baked_visual_modulation=False,
    ).eval()
    model.time_embed_table.normal_()
    for block in model.visual_transformer_blocks:
        block.xattn_bias_table.normal_()

    bundle_dir = tmp_path / "bundle"
    model.save_pretrained(bundle_dir / "transformer", safe_serialization=True)
    model_index = {
        "upscale_factors": [2, 4],
        "one_step_t_by_factor": {"2": 0.15, "4": 0.244},
        "tile_size": 32,
        "overlap": 0.25,
        "scale_factor": [1.0, 1.0, 1.0],
    }
    (bundle_dir / "model_index.json").write_text(json.dumps(model_index))

    cache_dir = prepare_dit_cache(bundle_dir, tmp_path / "cache_q4", precision="q4", group_size=32)
    assert (cache_dir / "meta.json").is_file()
    assert (cache_dir / "head.safetensors").is_file()
    assert (cache_dir / "block_00.safetensors").is_file()
    assert (cache_dir / "block_01.safetensors").is_file()

    class _DummyVAE:
        uses_ane = True

        def encode(self, tile: np.ndarray) -> np.ndarray:
            return np.zeros((1, 4, 4, 4), dtype=np.float32)

        def decode(self, latent: np.ndarray) -> np.ndarray:
            return np.full((1, 3, 32, 32), 0.5, dtype=np.float32)

    pipe = KandinskyImageSRMLXPipeline(cache_dir, _DummyVAE(), model_index)
    progress_events: list[tuple[int, int]] = []
    result = pipe(
        np.zeros((12, 8, 3), dtype=np.float32),
        upscale_factor=4,
        output_type="np",
        on_progress=lambda done, total: progress_events.append((done, total)),
    )
    assert isinstance(result, KandinskyImageSROutput)
    assert isinstance(result.images, np.ndarray)
    assert result.images.shape == (1, 48, 32, 3)
    assert np.isfinite(result.images).all()
    assert progress_events == [(0, 2), (1, 2), (2, 2)]

    # Verify W8A8 cache preparation and inference roundtrip as well
    cache_w8a8 = prepare_dit_cache(bundle_dir, tmp_path / "cache_w8a8", precision="w8a8")
    assert (cache_w8a8 / "meta.json").is_file()
    pipe_w8a8 = KandinskyImageSRMLXPipeline(cache_w8a8, _DummyVAE(), model_index)
    res_w8a8 = pipe_w8a8(np.zeros((12, 8, 3), dtype=np.float32), upscale_factor=4, output_type="np")
    assert isinstance(res_w8a8, KandinskyImageSROutput)
    assert res_w8a8.images.shape == (1, 48, 32, 3)
    assert np.isfinite(res_w8a8.images).all()


def test_metal4_nax_kernels_numerical_accuracy() -> None:
    import mlx.core as mx

    from kandinsky_image_sr.metal4_nax import (
        attn_transpose_quant_int8,
        ln_mod_quant_int8,
        nax_w8a8_linear,
        nax_w8a8_linear_residual,
        qkv_rope_fp16,
        quantize_weight_int8,
        supports_metal4_nax,
    )
    from kandinsky_image_sr.mlx_engine import _gelu_fast, _pre_ln_bf16, _qk_rope_bf16

    if not supports_metal4_nax():
        pytest.skip("Metal 4 NAX not supported on this hardware")

    m, k, n = 128, 256, 256
    x = mx.random.normal((m, k)).astype(mx.bfloat16)
    w = mx.random.normal((n, k)).astype(mx.bfloat16)
    bias = mx.random.normal((n,)).astype(mx.bfloat16)
    extra = mx.random.normal((n,)).astype(mx.bfloat16)
    gate = mx.random.normal((n,)).astype(mx.bfloat16)
    scale = mx.random.normal((k,)).astype(mx.bfloat16)
    shift = mx.random.normal((k,)).astype(mx.bfloat16)
    wq, sw = quantize_weight_int8(w)
    mx.eval(x, w, bias, extra, gate, scale, shift, wq, sw)

    xq, sx = ln_mod_quant_int8(x, scale, shift)
    ref_ln = _pre_ln_bf16(x, scale, shift).astype(mx.float32)
    assert (mx.linalg.norm(xq.astype(mx.float32) * sx[:, None] - ref_ln) / mx.linalg.norm(ref_ln)).item() < 0.03

    out = nax_w8a8_linear(xq, sx, wq, sw, bias, gelu=True)
    ref_out = _gelu_fast(ref_ln.astype(mx.bfloat16) @ w.T + bias).astype(mx.float32)
    assert (mx.linalg.norm(out.astype(mx.float32) - ref_out) / mx.linalg.norm(ref_out)).item() < 0.03

    res = nax_w8a8_linear_residual(xq, sx, wq, sw, x, gate, bias, extra)
    ref_res = (x + gate * (ref_ln.astype(mx.bfloat16) @ w.T + bias) + extra).astype(mx.float32)
    assert (mx.linalg.norm(res.astype(mx.float32) - ref_res) / mx.linalg.norm(ref_res)).item() < 0.03

    attn = mx.random.normal((4, m, 64)).astype(mx.float16)
    aq, sa = attn_transpose_quant_int8(attn)
    ref_a = attn.transpose(1, 0, 2).reshape(m, 256).astype(mx.float32)
    assert (mx.linalg.norm(aq.astype(mx.float32) * sa[:, None] - ref_a) / mx.linalg.norm(ref_a)).item() < 0.02

    qkv = mx.random.normal((64, 3 * 256)).astype(mx.bfloat16)
    qn = mx.random.normal((64,)).astype(mx.bfloat16)
    kn = mx.random.normal((64,)).astype(mx.bfloat16)
    cos, sin = build_rope_3d(8, 8, (16, 24, 24))
    q, k_arr, _ = qkv_rope_fp16(qkv, qn, kn, mx.contiguous(cos.reshape(64, 32)), mx.contiguous(sin.reshape(64, 32)))
    rq, rk, _ = _qk_rope_bf16(qkv[None], qn, kn, cos, sin)
    assert (
        mx.linalg.norm(q.astype(mx.float32) - rq[0].astype(mx.float32)) / mx.linalg.norm(rq[0].astype(mx.float32))
    ).item() < 0.01
    assert (
        mx.linalg.norm(k_arr.astype(mx.float32) - rk[0].astype(mx.float32)) / mx.linalg.norm(rk[0].astype(mx.float32))
    ).item() < 0.01


def test_taef1_mlx_vae_engine_roundtrip_shapes() -> None:
    import mlx.core as mx

    from kandinsky_image_sr.taef1_mlx import TAEF1MLXVAEEngine

    def _add_conv(weights: dict[str, mx.array], prefix: str, out_c: int, in_c: int, has_bias: bool = True) -> None:
        weights[f"{prefix}.weight"] = mx.zeros((out_c, in_c, 3, 3), dtype=mx.float32)
        if has_bias:
            weights[f"{prefix}.bias"] = mx.zeros((out_c,), dtype=mx.float32)

    def _add_block(weights: dict[str, mx.array], prefix: str) -> None:
        for i in (0, 2, 4):
            _add_conv(weights, f"{prefix}.conv.{i}", 64, 64, has_bias=True)

    w: dict[str, mx.array] = {}
    _add_conv(w, "encoder.layers.0", 64, 3, has_bias=True)
    for idx in (1, 3, 4, 5, 7, 8, 9, 11, 12, 13):
        _add_block(w, f"encoder.layers.{idx}")
    for idx in (2, 6, 10):
        _add_conv(w, f"encoder.layers.{idx}", 64, 64, has_bias=False)
    _add_conv(w, "encoder.layers.14", 16, 64, has_bias=True)

    _add_conv(w, "decoder.layers.0", 64, 16, has_bias=True)
    for idx in (2, 3, 4, 7, 8, 9, 12, 13, 14, 17):
        _add_block(w, f"decoder.layers.{idx}")
    for idx in (6, 11, 16):
        _add_conv(w, f"decoder.layers.{idx}", 64, 64, has_bias=False)
    _add_conv(w, "decoder.layers.18", 3, 64, has_bias=True)

    engine = TAEF1MLXVAEEngine(w)
    assert engine.uses_ane is False
    lat = engine.encode(np.full((1, 3, 32, 32), 0.5, dtype=np.float32))
    assert lat.shape == (1, 4, 4, 16)
    assert np.isfinite(lat).all()
    rgb = engine.decode(lat)
    assert rgb.shape == (1, 3, 32, 32)
    assert np.isfinite(rgb).all()
    assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0
