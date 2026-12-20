"""FastAPI Load-Balancer server for Kandinsky ImageSR 2.0 on RunPod Serverless.

Accepts raw image bytes at POST /upscale and returns JPEG bytes.
"""

from __future__ import annotations

import asyncio
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

import torch
from fastapi import FastAPI, HTTPException, Query, Request, Response
from loguru import logger
from PIL import Image

from kandinsky_image_sr import KandinskyImageSRPipeline

MODEL_ID = os.environ.get("MODEL_ID", "kandinskylab/Kandinsky-ImageSR-2.0-Flash")
ACCELERATE = os.environ.get("ACCELERATE", "1") == "1"
PRELOAD_TAEF1 = os.environ.get("PRELOAD_TAEF1", "0") == "1"
WARMUP = os.environ.get("WARMUP", "1") == "1"
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "92"))


@dataclass
class _WorkerState:
    pipe: KandinskyImageSRPipeline
    flux_vae: torch.nn.Module
    taef1_vae: torch.nn.Module | None
    gpu_name: str
    flash: bool
    natten_version: str
    load_seconds: float
    warmup_seconds: float


_lock = threading.Lock()
_worker: _WorkerState | None = None


def _natten_version() -> tuple[bool, str]:
    try:
        import natten

        return bool(getattr(natten, "HAS_LIBNATTEN", False)), str(getattr(natten, "__version__", "none"))
    except Exception:
        return False, "none"


def _encode_jpeg(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def _select_vae(state: _WorkerState, use_taef1: bool) -> str:
    if use_taef1:
        if state.taef1_vae is None:
            raise HTTPException(status_code=400, detail="TAEF1 VAE is not loaded on this worker")
        target, name = state.taef1_vae, "taef1"
    else:
        target, name = state.flux_vae, "flux"
    if state.pipe.vae is not target:
        state.pipe.register_modules(vae=target)
    return name


def _run_upscale(
    state: _WorkerState,
    raw_bytes: bytes,
    upscale_factor: int,
    creativity: int,
    use_taef1: bool,
) -> tuple[bytes, dict[str, str]]:
    if upscale_factor not in state.pipe.upscale_factors:
        raise HTTPException(status_code=400, detail=f"upscale_factor must be one of {state.pipe.upscale_factors}")
    t_total_start = time.perf_counter()
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        opened.load()
        input_image = opened.copy()
    input_size = input_image.size

    with _lock:
        vae_name = _select_vae(state, use_taef1)
        torch.cuda.reset_peak_memory_stats()
        t_infer_start = time.perf_counter()
        with torch.inference_mode():
            result = state.pipe(input_image, upscale_factor=upscale_factor, creativity=creativity)
        infer_ms = (time.perf_counter() - t_infer_start) * 1000.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    out_image = result.images[0]
    t_enc_start = time.perf_counter()
    encoded = _encode_jpeg(out_image)
    enc_ms = (time.perf_counter() - t_enc_start) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    headers = {
        "X-Inference-Ms": f"{infer_ms:.1f}",
        "X-Encode-Ms": f"{enc_ms:.1f}",
        "X-Total-Ms": f"{total_ms:.1f}",
        "X-Input-Size": f"{input_size[0]}x{input_size[1]}",
        "X-Output-Size": f"{out_image.size[0]}x{out_image.size[1]}",
        "X-Peak-Vram-Mb": f"{peak_vram_mb:.1f}",
        "X-Gpu-Name": state.gpu_name,
        "X-Model": MODEL_ID,
        "X-Vae": vae_name,
        "X-Natten": state.natten_version,
    }
    return encoded, headers


def _load_models() -> _WorkerState:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    has_natten, natten_version = _natten_version()
    logger.info(
        "Loading {} on {} (torch={}, cuda={}, natten={} / {})",
        MODEL_ID,
        gpu_name,
        torch.__version__,
        torch.version.cuda,
        has_natten,
        natten_version,
    )

    pipe = KandinskyImageSRPipeline.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    flash = getattr(pipe.transformer.config, "flash_layout", None) is not None
    if ACCELERATE:
        pipe.enable_acceleration()

    flux_vae = pipe.vae
    taef1_vae = None
    if PRELOAD_TAEF1:
        pipe.use_taef1()
        taef1_vae = pipe.vae
        pipe.register_modules(vae=flux_vae)

    load_seconds = time.perf_counter() - t0
    warmup_seconds = 0.0
    if WARMUP:
        t_warm = time.perf_counter()
        dummy = Image.new("RGB", (256, 256), color=(128, 128, 128))
        with torch.inference_mode():
            pipe(dummy, upscale_factor=4, creativity=4)
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - t_warm
        logger.info("Warmup finished in {:.2f} s", warmup_seconds)

    logger.info("Server ready (load={:.2f} s)", load_seconds)
    return _WorkerState(
        pipe=pipe,
        flux_vae=flux_vae,
        taef1_vae=taef1_vae,
        gpu_name=gpu_name,
        flash=flash,
        natten_version=natten_version,
        load_seconds=load_seconds,
        warmup_seconds=warmup_seconds,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _worker
    _worker = await asyncio.to_thread(_load_models)
    yield


app = FastAPI(title="Kandinsky ImageSR 2.0 Serverless", lifespan=lifespan)


@app.get("/ping")
def ping() -> dict[str, object]:
    assert _worker is not None
    return {
        "status": "healthy",
        "gpu": _worker.gpu_name,
        "model": MODEL_ID,
        "flash": _worker.flash,
        "natten": _worker.natten_version,
        "load_seconds": round(_worker.load_seconds, 2),
        "warmup_seconds": round(_worker.warmup_seconds, 2),
    }


@app.post("/upscale")
async def upscale(
    request: Request,
    upscale_factor: int = Query(4),
    creativity: int = Query(4, ge=0, le=8),
    taef1: bool = Query(False),
) -> Response:
    assert _worker is not None
    raw_bytes = await request.body()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Request body must contain raw image bytes")
    encoded, headers = await asyncio.to_thread(_run_upscale, _worker, raw_bytes, upscale_factor, creativity, taef1)
    return Response(content=encoded, media_type="image/jpeg", headers=headers)
