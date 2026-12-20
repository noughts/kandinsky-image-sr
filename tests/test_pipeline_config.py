from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from kandinsky_image_sr.pipeline import KandinskyImageSRPipeline


class Stub(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace()


def make_pipeline() -> KandinskyImageSRPipeline:
    vae = Stub()
    vae.config.scaling_factor = 1.0
    return KandinskyImageSRPipeline(transformer=Stub(), vae=vae)


def test_default_timesteps() -> None:
    pipe = make_pipeline()
    assert pipe.default_timestep(1) == 0.05
    assert pipe.default_timestep(2) == 0.15
    assert pipe.default_timestep(4) == 0.244


def test_raw_timestep_is_public_and_validated() -> None:
    pipe = make_pipeline()
    assert pipe._resolve_timestep(4, 0.31, None) == 0.31
    with pytest.raises(ValueError, match="must lie"):
        pipe._resolve_timestep(4, 1.0, None)


def test_baked_model_restricts_raw_timestep_to_saved_table() -> None:
    pipe = make_pipeline()
    pipe.transformer.config.baked_timesteps = [0.15, 0.244]
    assert pipe._resolve_timestep(4, 0.244, None) == 0.244
    with pytest.raises(ValueError, match="not present"):
        pipe._resolve_timestep(4, 0.2, None)


def test_creativity_presets_and_raw_t_are_mutually_exclusive() -> None:
    pipe = make_pipeline()
    assert tuple(pipe._resolve_timestep(1, None, level) for level in range(9)) == (
        0.005,
        0.015,
        0.025,
        0.035,
        0.05,
        0.07,
        0.086,
        0.10,
        0.118,
    )
    assert pipe._resolve_timestep(2, None, 0) == 0.07
    assert pipe._resolve_timestep(4, None, 8) == 0.38
    with pytest.raises(ValueError, match="mutually exclusive"):
        pipe._resolve_timestep(4, 0.2, 3)
    with pytest.raises(ValueError, match="only for x1, x2 and x4"):
        pipe._resolve_timestep(3, None, 4)


def test_legacy_x1_bundle_keeps_its_creativity_presets() -> None:
    pipe = KandinskyImageSRPipeline(
        transformer=Stub(), vae=Stub(), one_step_t_by_factor={"1": 0.025, "2": 0.15, "4": 0.244}
    )
    assert pipe._resolve_timestep(1, None, None) == pipe._resolve_timestep(1, None, 4) == 0.025
    assert pipe._resolve_timestep(1, None, 8) == 0.10


def test_x1_keeps_native_size_through_padding_and_tiling(monkeypatch) -> None:
    pipe = make_pipeline()
    pipe.register_to_config(tile_size=8)
    monkeypatch.setattr(KandinskyImageSRPipeline, "_execution_device", torch.device("cpu"))

    def infer(pixels, timestep, _device, _index):
        assert timestep == 0.05
        return pixels

    monkeypatch.setattr(pipe, "_infer_tiles", infer)
    image = torch.linspace(0, 1, 3 * 5 * 13).reshape(1, 3, 5, 13)
    output = pipe(image, upscale_factor=1, output_type="pt").images
    torch.testing.assert_close(output, image)
    torch.testing.assert_close(pipe(image, upscale_factor=1, creativity=4, output_type="pt").images, output)


def test_legacy_bundle_respects_declared_factors() -> None:
    pipe = KandinskyImageSRPipeline(
        transformer=Stub(),
        vae=Stub(),
        upscale_factors=(2, 4),
        one_step_t_by_factor={"2": 0.15, "4": 0.244},
    )
    assert pipe.upscale_factors == (2, 4)
    with pytest.raises(ValueError, match="supports upscale_factor"):
        pipe(torch.zeros(3, 5, 13), upscale_factor=1)


def test_model_dtype_follows_visual_path_for_mixed_precision_transformer() -> None:
    transformer = Stub()
    transformer.visual_embeddings = torch.nn.Linear(1, 1, dtype=torch.bfloat16)
    vae = Stub()
    vae.config.scaling_factor = 1.0
    pipe = KandinskyImageSRPipeline(transformer=transformer, vae=vae)
    assert pipe._model_dtype() == torch.bfloat16


def test_parallel_tile_predictions_keep_input_order(monkeypatch) -> None:
    pipe = make_pipeline()
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())

    def infer(pixels, _timestep, _device, _index):
        assert torch.is_inference_mode_enabled()
        return pixels

    monkeypatch.setattr(pipe, "_infer_tiles", infer)
    device = torch.device("cpu")
    replica = SimpleNamespace(_execution_device=device, _infer_tiles=infer)
    chunks = [[(0, i)] for i in range(5)]

    def prepare(chunk):
        return torch.tensor(chunk)

    with torch.inference_mode():
        results = list(pipe._tile_predictions(iter(chunks), prepare, 0.15, device, None, replica))
    assert [chunk for chunk, _ in results] == chunks
    for chunk, prediction in results:
        torch.testing.assert_close(prediction, torch.tensor(chunk))
