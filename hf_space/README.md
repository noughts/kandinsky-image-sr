---
title: Kandinsky ImageSR 2.0
emoji: 🔍
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.27.0
python_version: '3.12'
app_file: app.py
suggested_hardware: zero-a10g
short_description: One-step image enhancement and super-resolution
license: mit
models:
  - kandinskylab/Kandinsky-ImageSR-2.0-Flash
  - madebyollin/taef1
  - kandinskylab/Kandinsky-ImageSR-2.0
---

# Kandinsky ImageSR 2.0

[Watch the Flash 2B video](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/blob/main/assets/flash.mp4)

Choose the original 4B model or [Flash 2B](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) in the model selector. The optional TAEF1 variants can soften textures. Set `ISR_FLASH_REVISION` to an empty string to load only the original model.

Choose ×1 (Enhance) to keep the input resolution, or upscale by ×2 or ×4.
The left preview shows the input for ×1 and bicubic interpolation for ×2 and ×4.
Creativity ranges from 0 to 8, with level 4 as the default at every scale.
The ×1 default timestep is 0.05. The demo caps the output at 8192 pixels
on the longest side and warns before resizing oversized inputs.

Click **Inspect details** above the result. Drag the shared crop on
either preview to compare the same image region side by side. Adjust the crop
size or select **1:1** for a pixel-scale view.

The demo uses BF16 with baked modulation. Mount the
`kandinskylab/Kandinsky-ImageSR-2.0` bundle at `/models/kandinsky-imagesr`.
`ISR_MODEL_PATH` can point to a different local bundle with ×1 support.
If the mount has no compatible bundle, the app downloads the model
from the Hub. `ISR_MODEL_REVISION` selects the download revision.
The demo selects CUDA, then MPS, then CPU. Set `ISR_DEVICE` to choose a device explicitly.

[BF16 model](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
· [GGUF Q8_0 for local inference](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF)
· [INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot)
· [ComfyUI node](https://registry.comfy.org/nodes/kandinsky-imagesr)

For video upscaling, see **Kandinsky 6.0 Video Super-Resolution**.
[Demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-6.0-VSR-Demo) · [Model](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) · [GitHub](https://github.com/kandinskylab/kandinsky-video-sr)

For ComfyUI, install **Kandinsky ImageSR 2.0** from Manager or run
`comfy node registry-install kandinsky-imagesr`. [Setup and example workflow](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui).

## H100 model benchmarks

Standalone pipeline on a 1024 × 1024 input with 25% overlap, compiled DiT
and VAE decoder, and FlashAttention-3. Measurements used `t = 0.025` at ×1
and Creativity 4 at ×2 and ×4. Timing is the median of three warmed runs
before PNG export.

| Weights | ×1 | ×2 | ×4 |
|---|---:|---:|---:|
| BF16 with baked modulation | 0.172 s | 1.46 s | 4.04 s |
| GGUF Q8_0 | 0.178 s | 1.52 s | 4.25 s |

In the same compiled BF16 configuration, a paired 2K → 8K ×4 run took
19.56 s on one H100 and 11.88 s on two H100s.

## Inference presets

The original 4B pipeline runs with acceleration enabled. Choose
`original-taef1` for a faster preview with some loss of detail. Choose
`flash` or `flash-taef1` for the pinned 2B model. The app keeps the original model available if optional downloads fail.

## Deploy

Deploy this directory at the Space repo root alongside `LICENSE` and the
`kandinsky_image_sr/` package from `src/kandinsky_image_sr/` in the inference
repository. The Space does not need credentials at runtime.
