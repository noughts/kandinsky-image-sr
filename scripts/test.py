#!/usr/bin/env python3
"""Measure Kandinsky ImageSR 2.0 inference time on macOS.

The test image is center-cropped to a square and resized to each input resolution. Every
case runs warm-up calls first, then timed calls bracketed by `torch.mps.synchronize` when
running on MPS; the reported time is the median of the timed calls for one full `pipe(...)` call.

Example:
    python scripts/test.py --image photo.jpg
"""

from __future__ import annotations

import random
import statistics
import time
from pathlib import Path

import click
import numpy as np
import torch
from loguru import logger
from PIL import Image
from pydantic import BaseModel

from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.tiling import tile_positions

DEFAULT_MODEL = "kandinskylab/Kandinsky-ImageSR-2.0"
RESOLUTION_LABELS = {1024: "1K", 2048: "2K", 4096: "4K", 8192: "8K"}
TIMES = "\u00d7"  # the multiplication sign used by the README table


class BenchmarkCase(BaseModel):
    """One row of the timing table: a square input side and an upscale factor."""

    input_size: int
    upscale_factor: int


DEFAULT_CASES = [
    BenchmarkCase(input_size=1024, upscale_factor=2),
    BenchmarkCase(input_size=1024, upscale_factor=4),
    BenchmarkCase(input_size=2048, upscale_factor=2),
    BenchmarkCase(input_size=2048, upscale_factor=4),
    BenchmarkCase(input_size=4096, upscale_factor=2),
]


class BenchmarkConfig(BaseModel):
    """Settings for a timing run."""

    image_path: Path
    model: str = DEFAULT_MODEL
    cases: list[BenchmarkCase] = DEFAULT_CASES
    warmup: int = 2
    runs: int = 5
    device: str = "mps"
    seed: int = 0


class BenchmarkResult(BaseModel):
    """Timing of one case."""

    case: BenchmarkCase
    tile_grid: tuple[int, int]
    seconds: list[float]

    @property
    def median(self) -> float:
        return statistics.median(self.seconds)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def square_image(image: Image.Image, size: int) -> Image.Image:
    """Center-crop `image` to a square and resize it to `size` x `size`."""
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)


def tile_grid(pipe: KandinskyImageSRPipeline, case: BenchmarkCase) -> tuple[int, int]:
    """Rows and columns of output tiles the pipeline processes for a square input."""
    lq_tile = int(pipe.config.tile_size) // case.upscale_factor
    stride = max(1, int(lq_tile * (1.0 - float(pipe.config.overlap))))
    count = len(tile_positions(max(case.input_size, lq_tile), lq_tile, stride))
    return count, count


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def time_call(pipe: KandinskyImageSRPipeline, image: Image.Image, upscale_factor: int, device: torch.device) -> float:
    """Wall-clock seconds of one synchronized pipeline call."""
    _sync(device)
    start = time.perf_counter()
    with torch.inference_mode():
        pipe(image, upscale_factor=upscale_factor)
    _sync(device)
    return time.perf_counter() - start


def benchmark_case(
    pipe: KandinskyImageSRPipeline, image: Image.Image, case: BenchmarkCase, config: BenchmarkConfig
) -> list[float]:
    """Run warm-up calls, then return the timings of the measured calls."""
    device = torch.device(config.device)
    lq = square_image(image, case.input_size)
    for _ in range(config.warmup):
        time_call(pipe, lq, case.upscale_factor, device)
    return [time_call(pipe, lq, case.upscale_factor, device) for _ in range(config.runs)]


def resolution(side: int) -> str:
    """README-style resolution label, e.g. `1K (1024 x 1024)` with a multiplication sign."""
    return f"{RESOLUTION_LABELS.get(side, f'{side}px')} ({side} {TIMES} {side})"


def markdown_table(results: list[BenchmarkResult]) -> str:
    """Timing table for the benchmarked cases."""
    header = "| Input resolution | Upscale | Output resolution | Tile grid | Time, s |"
    separator = "|---|:---:|---|:---:|---:|"
    rows = [
        f"| {resolution(r.case.input_size)} | {TIMES}{r.case.upscale_factor} "
        f"| {resolution(r.case.input_size * r.case.upscale_factor)} "
        f"| {r.tile_grid[0]} {TIMES} {r.tile_grid[1]} | {r.median:.2f} |"
        for r in results
    ]
    return "\n".join([header, separator, *rows])


def run(config: BenchmarkConfig) -> None:
    """Load the pipeline once, time every case, and print the table."""
    seed_everything(config.seed)
    device = torch.device(config.device)
    pipe = KandinskyImageSRPipeline.from_pretrained(config.model, dtype=torch.bfloat16).to(device)
    logger.info("Device: {}, torch {}", device, torch.__version__)
    image = Image.open(config.image_path).convert("RGB")
    results = []
    for case in config.cases:
        seconds = benchmark_case(pipe, image, case, config)
        result = BenchmarkResult(case=case, tile_grid=tile_grid(pipe, case), seconds=seconds)
        logger.info(
            "{}px x{}: median {:.2f} s, runs {}",
            case.input_size,
            case.upscale_factor,
            result.median,
            [round(value, 2) for value in seconds],
        )
        results.append(result)
    click.echo(markdown_table(results))


@click.command()
@click.option("--image", "image_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--model", default=DEFAULT_MODEL, show_default=True, help="HF repo id or local bundle path.")
@click.option("--warmup", type=click.IntRange(min=0), default=2, show_default=True)
@click.option("--runs", type=click.IntRange(min=1), default=5, show_default=True)
@click.option("--device", default="mps", show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
def main(**options: object) -> None:
    """Measure inference time per image."""
    run(BenchmarkConfig.model_validate(options))


if __name__ == "__main__":
    main()
