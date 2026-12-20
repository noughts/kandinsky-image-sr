#!/usr/bin/env python3
"""Super-resolve one image with Kandinsky ImageSR 2.0.

The default backend is PyTorch SDPA. Select FlashAttention with `--attention`.

Example:
    python scripts/run_inference.py --input input.png --output output.png --upscale-factor 4
"""

from __future__ import annotations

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
from kandinsky_image_sr.attention import AttentionBackend, configure_attention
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
    attention: AttentionBackend = AttentionBackend.NATIVE
    transformer_weights: Path | None = None
    compile_vae_decoder: bool = False
    compile_vae_encoder: bool = False
    autotune_vae: bool = False
    accelerate: bool = False
    taef1: bool = False
    compile_dit: bool = False
    device: str = "cuda"
    secondary_device: str | None = None
    overlap: float | None = None
    seed: int = 0


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_pipeline(config: InferenceConfig) -> KandinskyImageSRPipeline:
    """Load the pipeline in bfloat16 and switch it to the requested attention backend."""
    device = torch.device(config.device)
    if config.transformer_weights is None:
        pipe = KandinskyImageSRPipeline.from_pretrained(config.model, dtype=torch.bfloat16).to(device)
    else:
        pipe = load_quantized_pipeline(config.model, config.transformer_weights, device)
    if config.taef1:
        pipe.use_taef1()
    flash = getattr(pipe.transformer.config, "flash_layout", None) is not None
    if config.accelerate or flash:
        if config.compile_dit or config.attention not in (AttentionBackend.NATIVE, AttentionBackend.AUTO):
            raise ValueError("Flash and --accelerate require native attention and --compile-dit off")
        pipe.enable_acceleration()
    if config.compile_vae_decoder or config.autotune_vae:
        pipe.compile_vae_decoder(autotune=config.autotune_vae)
    if config.compile_vae_encoder or config.autotune_vae:
        pipe.compile_vae_encoder(autotune=config.autotune_vae)
    backend = (
        AttentionBackend.NATIVE
        if flash or config.accelerate
        else configure_attention(pipe.transformer, config.attention, device)
    )
    if config.compile_dit:
        pipe.compile_transformer_blocks()
    logger.info("Attention backend: {} (requested: {})", backend.value, config.attention.value)
    return pipe


def run(config: InferenceConfig) -> None:
    """Super-resolve `config.input_path` and save the result to `config.output_path`."""
    seed_everything(config.seed)
    if config.secondary_device is not None:
        primary, secondary = torch.device(config.device), torch.device(config.secondary_device)
        if primary.type != "cuda" or secondary.type != "cuda":
            raise click.UsageError("--secondary-device requires two CUDA devices")
        primary_index = torch.cuda.current_device() if primary.index is None else primary.index
        secondary_index = torch.cuda.current_device() if secondary.index is None else secondary.index
        if primary_index == secondary_index:
            raise click.UsageError("--secondary-device must differ from --device")
    pipe = load_pipeline(config)
    replica = None
    if config.secondary_device is not None:
        replica = load_pipeline(config.model_copy(update={"device": config.secondary_device}))
    start = time.perf_counter()
    with torch.inference_mode():
        result = pipe(
            str(config.input_path),
            upscale_factor=config.upscale_factor,
            one_step_t=config.one_step_t,
            creativity=config.creativity,
            secondary_pipeline=replica,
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
    help="ImageSR GGUF or INT8/W4A8 ConvRot file, or FP8 directory.",
)
@click.option("--compile-vae-decoder", is_flag=True, help="Compile the decoder on the first image.")
@click.option("--compile-vae-encoder", is_flag=True, help="Compile the encoder on the first image.")
@click.option("--autotune-vae", is_flag=True, help="Compile and autotune both VAE stages on the first image.")
@click.option("--accelerate", is_flag=True, help="Optimized original model inference. Automatic for Flash.")
@click.option("--taef1", is_flag=True, help="Use the optional tiny autoencoder instead of FLUX.")
@click.option("--compile-dit", is_flag=True, help="Compile repeated transformer blocks on the first image.")
@click.option(
    "--attention",
    type=click.Choice([backend.value for backend in AttentionBackend]),
    default=AttentionBackend.NATIVE.value,
    show_default=True,
    help="auto: FlashAttention-2 when available, PyTorch SDPA otherwise.",
)
@click.option("--device", default="cuda", show_default=True)
@click.option("--secondary-device", help="Second CUDA device for tile parallelism.")
@click.option("--overlap", type=click.FloatRange(0, 1, max_open=True), help="Overlap fraction. Defaults to the model.")
@click.option("--seed", type=int, default=0, show_default=True)
def main(**options: object) -> None:
    """Super-resolve one image with Kandinsky ImageSR 2.0."""
    options["upscale_factor"] = int(str(options["upscale_factor"]))
    run(InferenceConfig.model_validate(options))


if __name__ == "__main__":
    main()
