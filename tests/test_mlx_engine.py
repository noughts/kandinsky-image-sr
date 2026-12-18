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
        def encode(self, tile: np.ndarray) -> np.ndarray:
            return np.zeros((1, 4, 4, 4), dtype=np.float32)

        def decode(self, latent: np.ndarray) -> np.ndarray:
            return np.full((1, 3, 32, 32), 0.5, dtype=np.float32)

    pipe = KandinskyImageSRMLXPipeline(cache_dir, _DummyVAE(), model_index)  # type: ignore[arg-type]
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
