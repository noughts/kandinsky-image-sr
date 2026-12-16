#!/usr/bin/env python3
"""Super-resolve one image with Kandinsky ImageSR 2.0.

Example:
    python scripts/run_inference.py --input input.png --output output.png --upscale-factor 4
"""

from __future__ import annotations

import importlib.util
import random
import time
from pathlib import Path
from typing import Literal

import click
import numpy as np
import torch
from loguru import logger
from pydantic import BaseModel, Field

from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.pipeline import DEFAULT_OVERLAP
from kandinsky_image_sr.png import save_png
from kandinsky_image_sr.quantization import load_quantized_pipeline

DEFAULT_MODEL = "kandinskylab/Kandinsky-ImageSR-2.0"


class InferenceConfig(BaseModel):
    """Settings for a single-image super-resolution run."""

    input_path: Path
    output_path: Path
    model: str = DEFAULT_MODEL
    upscale_factor: Literal[1, 2, 4] = 4
    creativity: int | None = Field(default=None, ge=0, le=8)
    one_step_t: float | None = None
    transformer_weights: Path | None = None
    device: str = "mps"
    backend: Literal["auto", "mlx", "torch"] = "auto"
    precision: Literal["q4", "q8", "bf16"] = "q4"
    cache_dir: Path | None = None
    overlap: float = DEFAULT_OVERLAP
    seed: int = 0


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _should_use_mlx(config: InferenceConfig) -> bool:
    if config.backend == "torch":
        return False
    if config.backend == "mlx":
        if config.transformer_weights is not None:
            raise ValueError("--transformer-weights is only supported with --backend torch")
        return True
    # auto: prefer MLX + CoreML ANE on MPS when no custom PyTorch weights are passed and packages are installed
    if config.device != "mps" or config.transformer_weights is not None:
        return False
    return importlib.util.find_spec("mlx.core") is not None and importlib.util.find_spec("coremltools") is not None


def load_pipeline(config: InferenceConfig):
    """Load the MLX+ANE or PyTorch pipeline according to `config`."""
    if _should_use_mlx(config):
        from kandinsky_image_sr.mlx_engine import KandinskyImageSRMLXPipeline

        logger.info("Using MLX + CoreML ANE backend (precision={})", config.precision)
        return KandinskyImageSRMLXPipeline.from_pretrained(
            config.model,
            precision=config.precision,
            cache_root=config.cache_dir,
        )
    device = torch.device(config.device)
    if config.transformer_weights is None:
        return KandinskyImageSRPipeline.from_pretrained(config.model, dtype=torch.bfloat16).to(device)
    return load_quantized_pipeline(config.model, config.transformer_weights, device)


def run(config: InferenceConfig) -> None:
    """Super-resolve `config.input_path` and save the result to `config.output_path`."""
    seed_everything(config.seed)
    pipe = load_pipeline(config)
    start = time.perf_counter()
    with torch.inference_mode():
        result = pipe(
            str(config.input_path),
            upscale_factor=config.upscale_factor,
            one_step_t=config.one_step_t,
            creativity=config.creativity,
            overlap=config.overlap,
        )
    image = result.images[0]
    logger.info("Upscaled x{} to {}x{} in {:.2f} s", config.upscale_factor, *image.size, time.perf_counter() - start)
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if config.output_path.suffix.lower() == ".png":
        save_png(image, config.output_path)
    else:
        image.save(config.output_path)
    logger.info("Saved {} in {:.2f} s", config.output_path, time.perf_counter() - start)


@click.command()
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--output", "output_path", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--model", default=DEFAULT_MODEL, show_default=True, help="HF repo id or local bundle path.")
@click.option("--upscale-factor", type=click.Choice(["1", "2", "4"]), default="4", show_default=True)
@click.option("--creativity", type=click.IntRange(0, 8), default=None, help="Calibrated level 0..8.")
@click.option("--one-step-t", type=float, default=None, help="Raw timestep; mutually exclusive with --creativity.")
@click.option(
    "--transformer-weights",
    type=click.Path(exists=True, path_type=Path),
    help="ImageSR GGUF or INT8/W4A8 ConvRot file.",
)
@click.option("--device", default="mps", show_default=True)
@click.option(
    "--backend",
    type=click.Choice(["auto", "mlx", "torch"]),
    default="auto",
    show_default=True,
    help="Inference backend: 'mlx' uses MLX block-streaming DiT + CoreML ANE VAE.",
)
@click.option(
    "--precision",
    type=click.Choice(["q4", "q8", "bf16"]),
    default="q4",
    show_default=True,
    help="DiT weight precision for the MLX backend.",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory for cached MLX/CoreML weights.",
)
@click.option(
    "--overlap",
    type=click.FloatRange(0, 1, max_open=True),
    default=DEFAULT_OVERLAP,
    show_default=True,
    help="Tile overlap fraction.",
)
@click.option("--seed", type=int, default=0, show_default=True)
def main(**options: object) -> None:
    """Super-resolve one image with Kandinsky ImageSR 2.0."""
    options["upscale_factor"] = int(str(options["upscale_factor"]))
    run(InferenceConfig.model_validate(options))


if __name__ == "__main__":
    main()
