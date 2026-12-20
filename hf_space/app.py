"""Gradio demo for the Kandinsky ImageSR 2.0 Diffusers pipeline."""

# ruff: noqa: RUF001
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from uuid import uuid4

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from PIL import Image

try:
    from spaces import GPU
except ImportError:
    if os.environ.get("SPACES_ZERO_GPU"):
        raise

    def GPU(**kwargs):
        """Allow running the app locally without the Hugging Face runtime."""
        return lambda function: function


# ZeroGPU installs its CUDA hooks before the pipeline is imported.
from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.image_processor import to_srgb
from kandinsky_image_sr.pipeline import DEFAULT_TIMESTEPS
from kandinsky_image_sr.png import save_png

DEFAULT_MODEL_PATH = "/models/kandinsky-imagesr"
MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
DEFAULT_MODEL_REVISION = "44f95143faaac940723baba66e82ad01e8f0cba7"
MAX_OUTPUT_SIDE = 8192
DEMO_DIR = Path(__file__).resolve().parent
ASSETS_DIR = DEMO_DIR / "assets"
LOGO_FILE = "Kandinsky_SR_2.0_LOGO_V2_small_second_line_white.png"
HEADER_LINKS = {
    "🤗 Model: Kandinsky-ImageSR-2.0": "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0",
    "⭐ GitHub: kandinsky-image-sr": "https://github.com/kandinskylab/kandinsky-image-sr",
    "🧩 ComfyUI": "https://registry.comfy.org/nodes/kandinsky-imagesr",
    "INT8 ConvRot": "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot",
    "🎬 Video Super-Resolution": "https://huggingface.co/spaces/kandinskylab/Kandinsky-6.0-VSR-Demo",
    "🌐 KandinskyLab": "https://kandinskylab.ai/",
}


def header_html() -> str:
    pills = "".join(f'<a class="pill" href="{url}" target="_blank">{name}</a>' for name, url in HEADER_LINKS.items())
    return f"""
<div id="hero">
  <img src="/gradio_api/file={ASSETS_DIR / LOGO_FILE}" alt="Kandinsky Super Resolution 2.0">
  <h1>Image Super-Resolution</h1>
  <p>One-step diffusion super-resolution: the image is split into overlapping 1024-pixel tiles, each
  tile is restored by a single transformer pass, and the tiles are blended back with Hanning windows.
  Upload an image and choose ×1 to restore it at the original resolution, or ×2/×4 to upscale it.</p>
  <div class="pills">{pills}</div>
</div>"""


def theme() -> gr.themes.Base:
    return gr.themes.Soft(
        primary_hue="emerald",
        secondary_hue="cyan",
        neutral_hue="slate",
        font=(gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"),
    )


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_path() -> Path:
    mounted = Path(os.getenv("ISR_MODEL_PATH", DEFAULT_MODEL_PATH))
    transformer = mounted / "transformer/config.json"
    index = mounted / "model_index.json"
    if transformer.is_file() and index.is_file():
        config = json.loads(index.read_text())
        if (
            json.loads(transformer.read_text()).get("baked_visual_modulation")
            and 1 in config.get("upscale_factors", ())
            and config.get("one_step_t_by_factor", {}).get("1") == DEFAULT_TIMESTEPS[1]
        ):
            return mounted
    return Path(
        snapshot_download(
            MODEL_ID,
            revision=os.getenv("ISR_MODEL_REVISION", DEFAULT_MODEL_REVISION),
            allow_patterns=["model_index.json", "transformer/*.json", "transformer/*.safetensors", "vae/*"],
            token=False,
        )
    )


def _fit_input_size(size: tuple[int, int], scale: int) -> tuple[int, int]:
    max_input_side = MAX_OUTPUT_SIDE // scale
    longest_side = max(size)
    if longest_side <= max_input_side:
        return size
    width, height = size
    ratio = max_input_side / longest_side
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def _size_warning(image: Image.Image | None, scale: int) -> str:
    if image is not None and _fit_input_size(image.size, scale) != image.size:
        return (
            f"**Image too large for ×{scale}.** The demo will resize it before processing "
            "to keep the output at or below 8192 px on its longest side."
        )
    return ""


def _gpu_seconds(image: Image.Image, scale: int) -> int:
    # The model uses 1024-pixel output tiles with 25% overlap.
    tile = 1024 // scale
    stride = tile * 3 // 4
    tiles_x = 1 + math.ceil(max(0, image.width - tile) / stride)
    tiles_y = 1 + math.ceil(max(0, image.height - tile) / stride)
    return max(30, 15 + math.ceil(0.75 * tiles_x * tiles_y))


FLASH_REVISION = "1044f725326bec47b4015bf12196fee7cfb3a792"
TAEF1_REVISION = "b1b2d00e9e440cfbf3dedb34266864da86016ceb"


def variants(original, flash_revision=None):
    """Reuse the transformer between VAE selections without mutating an active pipeline."""
    import logging

    from diffusers import AutoencoderTiny

    device = original._execution_device
    nets = {"original": original.enable_acceleration()}
    if flash_revision:
        try:
            nets["flash"] = (
                KandinskyImageSRPipeline.from_pretrained(
                    MODEL_ID + "-Flash", revision=flash_revision, dtype=torch.bfloat16, vae=original.vae, token=False
                )
                .to(device)
                .enable_acceleration()
            )
        except (OSError, ValueError, RuntimeError, ImportError):
            logging.exception("Flash could not be loaded")
    try:
        tiny = AutoencoderTiny.from_pretrained(
            "madebyollin/taef1", revision=TAEF1_REVISION, dtype=torch.bfloat16, token=False, use_safetensors=True
        ).to(device=device, memory_format=torch.channels_last)
        for key, p in list(nets.items()):
            nets[key + "-taef1"] = KandinskyImageSRPipeline(
                transformer=p.transformer,
                vae=tiny,
                one_step_t_by_factor=dict(p.config.one_step_t_by_factor),
                overlap=p.config.overlap,
                upscale_factors=p.upscale_factors,
            )
    except (OSError, ValueError, RuntimeError, ImportError):
        logging.exception("TAEF1 could not be loaded")
    return nets


def build_demo(pipeline: KandinskyImageSRPipeline) -> gr.Blocks:
    factors = pipeline.upscale_factors

    pipelines = variants(pipeline, os.getenv("ISR_FLASH_REVISION", FLASH_REVISION))

    @GPU(duration=lambda image, scale, creativity, variant: _gpu_seconds(image, scale))
    def upscale_one(image: Image.Image, scale: int, creativity: int, variant: str) -> Image.Image:
        return pipelines[variant](image, upscale_factor=scale, creativity=creativity).images[0]

    def enhance(image: Image.Image | None, scale: int, creativity: int, variant: str = "original"):
        if image is None:
            raise gr.Error("Upload an image first.")
        if scale not in factors:
            raise gr.Error("Choose a supported scale.")
        if not 0 <= creativity <= 8 or int(creativity) != creativity:
            raise gr.Error("Creativity must be a whole number from 0 to 8.")
        image = to_srgb(image)
        original_size = image.size
        fitted_size = _fit_input_size(original_size, scale)
        if fitted_size != original_size:
            image = image.resize(fitted_size, resample=Image.Resampling.LANCZOS)
        result = upscale_one(image, scale, int(creativity), variant)
        baseline = image if result.size == image.size else image.resize(result.size, resample=Image.Resampling.BICUBIC)
        summary = (
            f"{image.width} × {image.height} → {result.width} × {result.height} px"
            f" · {variant} · ×{scale} · Creativity {creativity:g}"
        )
        if fitted_size != original_size:
            summary += f" · Input resized from {original_size[0]} × {original_size[1]} px"

        # Pass ready PNGs to ImageSlider so Gradio serves them without re-encoding.
        cache = Path(slider.GRADIO_CACHE)
        cache.mkdir(parents=True, exist_ok=True)
        request_id = uuid4().hex
        bicubic_path = cache / f"bicubic-{request_id}.png"
        result_path = cache / f"imagesr-{request_id}.png"
        try:
            save_png(baseline, bicubic_path)
            save_png(result, result_path)
        except Exception:
            bicubic_path.unlink(missing_ok=True)
            result_path.unlink(missing_ok=True)
            raise
        return (bicubic_path, result_path), summary

    with gr.Blocks(title="Kandinsky Super Resolution 2.0", fill_width=True, delete_cache=(3600, 3600)) as demo:
        gr.HTML(header_html())
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="card"):
                source = gr.Image(label="Input image", type="pil", image_mode=None, sources=["upload", "clipboard"])
                scale = gr.Radio(
                    [("×1 (Enhance)" if factor == 1 else f"×{factor}", factor) for factor in factors],
                    value=4 if 4 in factors else factors[-1],
                    label="Scale",
                )
                variant = gr.Dropdown(
                    list(pipelines),
                    value="original",
                    label="Model and autoencoder",
                    info="TAEF1 is faster and can soften detail.",
                )
                creativity = gr.Slider(
                    0, 8, value=4, step=1, label="Creativity", info="0 · Faithful   4 · Default   8 · Creative"
                )
                warning = gr.Markdown()
                enhance_btn = gr.Button("✨ Upscale", variant="primary", elem_id="run-btn")
            with gr.Column(scale=7, elem_classes="card"):
                with gr.Row():
                    summary = gr.Markdown()
                    inspect_btn = gr.Button("Inspect details", variant="primary", size="sm", scale=0, visible=False)
                slider = gr.ImageSlider(label="Reference (left) / ImageSR (right)", interactive=False, format="png")
        gr.HTML(
            html_template=(DEMO_DIR / "detail.html").read_text(encoding="utf-8"),
            css_template=(DEMO_DIR / "detail.css").read_text(encoding="utf-8"),
            js_on_load=(DEMO_DIR / "detail.js").read_text(encoding="utf-8"),
            elem_id="imagesr-details",
        )

        gr.on(
            [source.change, scale.change],
            _size_warning,
            [source, scale],
            warning,
            queue=False,
            api_visibility="private",
        )
        enhance_btn.click(
            enhance,
            [source, scale, creativity, variant],
            [slider, summary],
            api_name="enhance",
            concurrency_id="imagesr",
        ).success(lambda: gr.update(visible=True), outputs=inspect_btn, queue=False, api_visibility="private")
        inspect_btn.click(
            js="() => { document.querySelector('#imagesr-details details')?.showDetails?.(); return []; }",
            queue=False,
            api_visibility="private",
        )
        slider.change(
            inputs=slider,
            js="(files) => { document.querySelector('#imagesr-details details')?.setImages?.(files); return []; }",
            queue=False,
            api_visibility="private",
        )
    return demo.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    pipeline = KandinskyImageSRPipeline.from_pretrained(model_path(), dtype=torch.bfloat16, local_files_only=True).to(
        os.getenv("ISR_DEVICE") or default_device()
    )
    build_demo(pipeline).launch(
        theme=theme(), css=(DEMO_DIR / "theme.css").read_text(encoding="utf-8"), allowed_paths=[str(ASSETS_DIR)]
    )
