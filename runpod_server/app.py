"""FastAPI Load-Balancer server for Kandinsky ImageSR 2.0 on RunPod Serverless.

Accepts raw image bytes at POST /upscale and returns raw upscaled image bytes.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import threading
import time
from contextlib import asynccontextmanager

import torch
from diffusers import AutoencoderTiny
from fastapi import FastAPI, HTTPException, Query, Request, Response
from loguru import logger
from PIL import Image

from kandinsky_image_sr import KandinskyImageSRPipeline

MODEL_ID = os.environ.get("MODEL_ID", "kandinskylab/Kandinsky-ImageSR-2.0-Flash")
ACCELERATE = os.environ.get("ACCELERATE", "1") == "1"
PRELOAD_TAEF1 = os.environ.get("PRELOAD_TAEF1", "1") == "1"
WARMUP = os.environ.get("WARMUP", "1") == "1"
DEFAULT_OUTPUT_FORMAT = os.environ.get("DEFAULT_OUTPUT_FORMAT", "png").lower()

_FORMAT_INFO: dict[str, tuple[str, str]] = {
    "png": ("PNG", "image/png"),
    "jpeg": ("JPEG", "image/jpeg"),
    "jpg": ("JPEG", "image/jpeg"),
    "webp": ("WEBP", "image/webp"),
}

_lock = threading.Lock()
_state: dict[str, object] = {"ready": False, "error": None}


def _check_natten() -> tuple[bool, str | None]:
    try:
        import natten

        return bool(getattr(natten, "HAS_LIBNATTEN", False)), getattr(natten, "__version__", None)
    except Exception:
        return False, None


def _encode_image(image: Image.Image, output_format: str) -> tuple[bytes, str]:
    pil_format, media_type = _FORMAT_INFO[output_format]
    buf = io.BytesIO()
    if pil_format == "JPEG":
        image.convert("RGB").save(buf, format=pil_format, quality=92)
    elif pil_format == "WEBP":
        image.save(buf, format=pil_format, quality=92)
    else:
        image.save(buf, format=pil_format, compress_level=1)
    return buf.getvalue(), media_type


def _run_upscale(
    raw_bytes: bytes,
    upscale_factor: int,
    creativity: int,
    use_taef1: bool,
    output_format: str | None,
) -> tuple[bytes, str, dict[str, str]]:
    t_total_start = time.perf_counter()
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        input_format = (opened.format or "").lower()
        input_image = opened.convert("RGB")
    input_size = input_image.size

    if output_format is None:
        resolved_fmt = input_format if input_format in _FORMAT_INFO else DEFAULT_OUTPUT_FORMAT
    else:
        resolved_fmt = output_format.lower()
    if resolved_fmt not in _FORMAT_INFO:
        raise HTTPException(status_code=400, detail=f"Unsupported output format: {resolved_fmt}")

    pipe: KandinskyImageSRPipeline = _state["pipe"]  # type: ignore[assignment]
    flux_vae = _state["flux_vae"]
    taef1_vae = _state.get("taef1_vae")

    with _lock:
        if use_taef1:
            if taef1_vae is None:
                raise HTTPException(status_code=400, detail="TAEF1 VAE is not loaded on this worker")
            pipe.register_modules(vae=taef1_vae)
            vae_name = "taef1"
        else:
            pipe.register_modules(vae=flux_vae)
            vae_name = "flux"

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t_infer_start = time.perf_counter()
        with torch.inference_mode():
            result = pipe(input_image, upscale_factor=upscale_factor, creativity=creativity)
        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t_infer_start) * 1000.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    out_image = result.images[0]
    t_enc_start = time.perf_counter()
    encoded, media_type = _encode_image(out_image, resolved_fmt)
    enc_ms = (time.perf_counter() - t_enc_start) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    headers = {
        "X-Inference-Ms": f"{infer_ms:.1f}",
        "X-Encode-Ms": f"{enc_ms:.1f}",
        "X-Total-Ms": f"{total_ms:.1f}",
        "X-Input-Size": f"{input_size[0]}x{input_size[1]}",
        "X-Output-Size": f"{out_image.size[0]}x{out_image.size[1]}",
        "X-Peak-Vram-Mb": f"{peak_vram_mb:.1f}",
        "X-Gpu-Name": str(_state["gpu_name"]),
        "X-Model": MODEL_ID,
        "X-Vae": vae_name,
        "X-Natten": str(_state["natten_version"] or "none"),
    }
    return encoded, media_type, headers


def _load_models() -> None:
    try:
        t0 = time.perf_counter()
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(device)
        has_natten, natten_version = _check_natten()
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
        if ACCELERATE or flash:
            pipe.enable_acceleration()

        flux_vae = pipe.vae
        taef1_vae = None
        if PRELOAD_TAEF1:
            taef1_vae = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16)
            taef1_vae = taef1_vae.eval().to(device=device, memory_format=torch.channels_last)

        _state.update(
            {
                "pipe": pipe,
                "flux_vae": flux_vae,
                "taef1_vae": taef1_vae,
                "gpu_name": gpu_name,
                "flash": flash,
                "has_natten": has_natten,
                "natten_version": natten_version,
                "load_seconds": time.perf_counter() - t0,
            }
        )

        if WARMUP:
            t_warm = time.perf_counter()
            dummy = Image.new("RGB", (256, 256), color=(128, 128, 128))
            with torch.inference_mode():
                pipe(dummy, upscale_factor=4, creativity=4)
                if taef1_vae is not None:
                    pipe.register_modules(vae=taef1_vae)
                    pipe(dummy, upscale_factor=4, creativity=4)
                    pipe.register_modules(vae=flux_vae)
            torch.cuda.synchronize()
            _state["warmup_seconds"] = time.perf_counter() - t_warm
            logger.info("Warmup finished in {:.2f} s", _state["warmup_seconds"])

        _state["ready"] = True
        logger.info("Server ready (load={:.2f} s)", _state["load_seconds"])
    except Exception as exc:
        logger.exception("Failed to initialize worker")
        _state["error"] = str(exc)
        raise


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(_load_models)
    yield


app = FastAPI(title="Kandinsky ImageSR 2.0 Serverless", lifespan=lifespan)


@app.get("/ping")
def ping() -> Response:
    if _state.get("error"):
        return Response(content=str(_state["error"]), status_code=500)
    if not _state.get("ready"):
        return Response(content='{"status":"initializing"}', media_type="application/json", status_code=503)
    return Response(
        content=json.dumps(
            {
                "status": "healthy",
                "gpu": _state["gpu_name"],
                "model": MODEL_ID,
                "flash": _state["flash"],
                "natten": _state["natten_version"] or "none",
                "load_seconds": round(float(_state["load_seconds"]), 2),  # type: ignore[arg-type]
                "warmup_seconds": round(float(_state.get("warmup_seconds", 0.0)), 2),  # type: ignore[arg-type]
            }
        ),
        media_type="application/json",
    )


@app.post("/upscale")
async def upscale(
    request: Request,
    upscale_factor: int = Query(4),
    creativity: int = Query(4, ge=0, le=8),
    taef1: bool = Query(False),
    output_format: str | None = Query(None, alias="format"),
) -> Response:
    if upscale_factor not in (1, 2, 4):
        raise HTTPException(status_code=400, detail="upscale_factor must be 1, 2, or 4")
    if not _state.get("ready"):
        raise HTTPException(status_code=503, detail="Model is still initializing")
    raw_bytes = await request.body()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Request body must contain raw image bytes")
    encoded, media_type, headers = await asyncio.to_thread(
        _run_upscale, raw_bytes, upscale_factor, creativity, taef1, output_format
    )
    return Response(content=encoded, media_type=media_type, headers=headers)
