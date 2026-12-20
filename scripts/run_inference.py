#!/usr/bin/env python3
"""Super-resolve one image with Kandinsky ImageSR 2.0.

Example:
    python scripts/run_inference.py --input input.png --upscale-factor 4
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
from PIL import Image
from pydantic import BaseModel, Field

from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.pipeline import DEFAULT_OVERLAP
from kandinsky_image_sr.png import save_png
from kandinsky_image_sr.quantization import load_quantized_pipeline

DEFAULT_MODEL = "kandinskylab/Kandinsky-ImageSR-2.0"

_FORMAT_EXTENSIONS: dict[str, str] = {
    "BMP": ".bmp",
    "GIF": ".gif",
    "JPEG": ".jpg",
    "MPO": ".jpg",
    "PNG": ".png",
    "TIFF": ".tiff",
    "WEBP": ".webp",
}


class InferenceConfig(BaseModel):
    """Settings for a single-image super-resolution run."""

    input_path: Path
    output_path: Path | None = None
    model: str = DEFAULT_MODEL
    upscale_factor: Literal[1, 2, 4] = 4
    creativity: int | None = Field(default=None, ge=0, le=8)
    one_step_t: float | None = None
    transformer_weights: Path | None = None
    device: str = "mps"
    backend: Literal["auto", "mlx", "torch"] = "auto"
    precision: Literal["auto", "w8a8", "q4", "q8", "bf16"] = "auto"
    fast: bool = False
    accelerate: bool = False
    taef1: bool = False
    cache_dir: Path | None = None
    overlap: float = DEFAULT_OVERLAP
    seed: int = 0


def _is_writable_extension(suffix: str) -> bool:
    if not suffix:
        return False
    ext = suffix.lower()
    Image.preinit()
    fmt = Image.EXTENSION.get(ext)
    if fmt is None:
        Image.init()
        fmt = Image.EXTENSION.get(ext)
    return fmt is not None and fmt in Image.SAVE


def _extension_for_format(image_format: str | None) -> str:
    if not image_format:
        return ".png"
    upper = image_format.upper()
    if upper in _FORMAT_EXTENSIONS:
        return _FORMAT_EXTENSIONS[upper]
    Image.init()
    if upper in Image.SAVE:
        for ext, fmt in Image.registered_extensions().items():
            if fmt == upper:
                return ext
    return ".png"


def detect_image_format(path: Path) -> str | None:
    """Read the image format of `path` using Pillow."""
    with Image.open(path) as img:
        return img.format


def resolve_output_path(
    input_path: Path,
    output_path: Path | None,
    upscale_factor: int,
    input_format: str | None = None,
    *,
    fast: bool = False,
) -> Path:
    """Return `output_path` when given, or derive `<stem>_x<factor>[_fast]<ext>` alongside `input_path`."""
    if output_path is not None:
        return output_path
    suffix = input_path.suffix if _is_writable_extension(input_path.suffix) else _extension_for_format(input_format)
    fast_suffix = "_fast" if fast else ""
    return input_path.with_name(f"{input_path.stem}_x{upscale_factor}{fast_suffix}{suffix}")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _should_use_mlx(config: InferenceConfig) -> bool:
    if config.backend == "torch":
        use_mlx = False
    elif config.backend == "mlx":
        if config.transformer_weights is not None:
            raise ValueError("--transformer-weights is only supported with --backend torch")
        if config.accelerate or config.taef1:
            raise ValueError("--accelerate and --taef1 are only supported with --backend torch")
        use_mlx = True
    else:
        # auto: prefer MLX + CoreML ANE (or TAEF1 with --fast) on MPS when packages are installed
        if config.accelerate or config.taef1 or config.device != "mps" or config.transformer_weights is not None:
            use_mlx = False
        else:
            has_mlx = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx.core") is not None
            has_vae_deps = config.fast or importlib.util.find_spec("coremltools") is not None
            use_mlx = has_mlx and has_vae_deps

    if config.fast and not use_mlx:
        raise ValueError("--fast is only supported with the MLX backend")
    return use_mlx


def load_pipeline(config: InferenceConfig):
    """Load the MLX+ANE (or MLX+TAEF1 fast) or PyTorch pipeline according to `config`."""
    if _should_use_mlx(config):
        from kandinsky_image_sr.mlx_engine import KandinskyImageSRMLXPipeline

        vae_label = "MLX TAEF1 (--fast)" if config.fast else "CoreML ANE VAE"
        logger.info("Using MLX + {} backend (precision={})", vae_label, config.precision)
        return KandinskyImageSRMLXPipeline.from_pretrained(
            config.model,
            precision=config.precision,
            cache_root=config.cache_dir,
            fast=config.fast,
        )
    device = torch.device(config.device)
    if config.transformer_weights is None:
        pipe = KandinskyImageSRPipeline.from_pretrained(config.model, dtype=torch.bfloat16).to(device)
    else:
        pipe = load_quantized_pipeline(config.model, config.transformer_weights, device)
    if config.taef1:
        pipe.use_taef1()
    flash = getattr(pipe.transformer.config, "flash_layout", None) is not None
    if config.accelerate or flash:
        pipe.enable_acceleration()
    return pipe


def run(config: InferenceConfig) -> Path:
    """Super-resolve `config.input_path` and save the result to the resolved output path."""
    output_path = resolve_output_path(
        config.input_path,
        config.output_path,
        config.upscale_factor,
        input_format=detect_image_format(config.input_path) if config.output_path is None else None,
        fast=config.fast,
    )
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if output_path.suffix.lower() == ".png":
        save_png(image, output_path)
    else:
        image.save(output_path)
    logger.info("Saved {} in {:.2f} s", output_path, time.perf_counter() - start)
    return output_path


@click.command()
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output image path. Defaults to `<input_stem>_x<upscale_factor>[_fast]<ext>` alongside the input.",
)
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
    "--accelerate",
    is_flag=True,
    help="Optimized original model inference with the PyTorch backend. Automatic for Flash.",
)
@click.option(
    "--taef1",
    is_flag=True,
    help="Use the optional tiny autoencoder instead of FLUX with the PyTorch backend.",
)
@click.option(
    "--backend",
    type=click.Choice(["auto", "mlx", "torch"]),
    default="auto",
    show_default=True,
    help="Inference backend: 'mlx' uses MLX block-streaming DiT + CoreML ANE VAE.",
)
@click.option(
    "--precision",
    type=click.Choice(["auto", "w8a8", "q4", "q8", "bf16"]),
    default="auto",
    show_default=True,
    help="DiT weight precision for the MLX backend ('auto' selects Metal 4 NAX 'w8a8' on M5+).",
)
@click.option(
    "--fast",
    is_flag=True,
    default=False,
    help="Use lightweight MLX TAEF1 VAE (~6x faster VAE, instant startup) with the MLX backend.",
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
