<div align="center">
  <a href="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/blob/main/assets/flash.mp4">
    <img src="assets/flash_poster.png" width="100%" alt="Kandinsky ImageSR 2.0 Flash — Image Super-Resolution">
  </a>
  <br>
  <a href="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/blob/main/assets/flash.mp4"><b>▶ Watch ImageSR 2.0 Flash</b></a>
</div>

<br>

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/Kandinsky_SR_2.0_LOGO_V2_small_second_line_white.png">
  <img src="assets/Kandinsky_SR_2.0_LOGO_V2_small_second_line_black.png" width="60%">
</picture>
</div>

<br>

<div align="center">

<a href="https://kandinskylab.ai/"><img alt="KandinskyLab" src="https://img.shields.io/badge/KandinskyLab-76E0B7?style=for-the-badge"></a>
<a href="https://huggingface.co/spaces/kandinskylab/Kandinsky-ImageSR-2.0-Demo"><img alt="HF Demo" src="https://img.shields.io/badge/HF%20Demo-D9622B?style=for-the-badge"></a>
<a href="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0"><img alt="HF Model" src="https://img.shields.io/badge/HF%20Model-FFD21E?style=for-the-badge"></a>

</div>

# Kandinsky ImageSR 2.0 (macOS)

**New · [ImageSR 2.0 Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash)** · 2B parameters, one step. [Setup](#kandinsky-imagesr-20-flash)

Diffusers-native inference pipeline for the Kandinsky Image Super-Resolution 2.0 model,
tailored for macOS (Apple Silicon MPS / CPU).
A single transformer serves native-resolution enhancement (`x1`) and `x2`/`x4`
upscaling. The BF16 release includes precomputed zero-text conditioning and
visual modulation for 26 timesteps.

[BF16 release revision](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/44f95143faaac940723baba66e82ad01e8f0cba7) ·
[GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF) ·
[INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) ·
[W4A8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot)

## Kandinsky ImageSR 2.0 Flash

[Watch Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/blob/main/assets/flash.mp4) ·
[BF16](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) ·
[GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-GGUF) ·
[INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot) ·
[W4A8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot)

Flash is a one-step, prompt-free 2B image super-resolution model supporting ×1, ×2, and ×4
with creativity levels 0–8 (default 4). It has 47 visual blocks with sliding 31 × 31
token neighborhood attention over a shared latent grid, boundary-aware Hann VAE blending,
and wavelet low-frequency color correction.

On macOS, run Flash with the PyTorch backend (pure PyTorch neighborhood SDPA):

```bash
python scripts/run_inference.py --input input.png --backend torch \
    --model kandinskylab/Kandinsky-ImageSR-2.0-Flash --upscale-factor 4 --creativity 4
```

For the original 4B model with the PyTorch backend, pass `--accelerate` (or call
`pipe.enable_acceleration()`) to enable the FP32-residual single-image path, and
`--taef1` (or `pipe.use_taef1()`) to swap in the optional [TAEF1](https://huggingface.co/madebyollin/taef1)
tiny autoencoder. On the MLX backend, use `--fast` for the pure MLX FP16 TAEF1 VAE.

## Install

The pipeline uses the Kandinsky 5 transformer included in Diffusers 0.41 or newer.

```bash
uv venv
uv pip install -e . --group dev
# Recommended for Apple Silicon (MLX + CoreML Apple Neural Engine):
uv pip install -e ".[mlx]"
# Optional PyTorch quantization extras:
# uv pip install -e ".[gguf,convrot]"
```

Or with [`just`](https://github.com/casey/just):

```bash
just setup        # create .venv
just setup-conda  # or install into the active conda environment
```

## Inference

```python
from pathlib import Path

import torch
from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.png import save_png

pipe = KandinskyImageSRPipeline.from_pretrained(
    "kandinskylab/Kandinsky-ImageSR-2.0",
    revision="44f95143faaac940723baba66e82ad01e8f0cba7",
    dtype=torch.bfloat16,
).to("mps")

result = pipe(
    "input.png",
    upscale_factor=4,
    # Optional. Defaults: x1=0.05, x2=0.15, x4=0.244.
    one_step_t=0.244,
)
save_png(result.images[0], Path("output.png"))
```

### Command line

```bash
python scripts/run_inference.py --input input.png
```

By default, this upscales by `x4` (`--upscale-factor 4`) with the calibrated default strength (`--creativity 4`) and saves the output next to the input as `<input_stem>_x<upscale_factor><ext>` in the same image format (e.g. `input.jpg` -> `input_x4.jpg`, `input.png` -> `input_x4.png`). Pass `--output output.png` to specify a custom destination path or format.

When `kandinsky-image-sr[mlx]` is installed and `--device mps` (the default) is used, the CLI automatically selects the **MLX + CoreML Apple Neural Engine** backend (`--backend auto`). On the first run, it builds a local block-streamed DiT cache and CoreML FP16 VAE packages under `~/.cache/kandinsky-image-sr/mlx` (customizable with `--cache-dir`).

```bash
# Default: 4-bit block-streamed DiT on MLX GPU + FP16 VAE on Apple Neural Engine (~1.3 GB peak total memory)
python scripts/run_inference.py --input input.png

# Customize scale, creativity (0..8), or output path
python scripts/run_inference.py --input input.png --upscale-factor 2 --creativity 3 --output output.png

# Full-precision BF16 block-streamed DiT on MLX GPU + Apple Neural Engine VAE
python scripts/run_inference.py --input input.png --precision bf16

# Force the original PyTorch MPS/CPU backend
python scripts/run_inference.py --input input.png --backend torch
```

Or use the MLX + CoreML pipeline directly from Python:

```python
from pathlib import Path

from kandinsky_image_sr.mlx_engine import KandinskyImageSRMLXPipeline
from kandinsky_image_sr.png import save_png

pipe = KandinskyImageSRMLXPipeline.from_pretrained(
    "kandinskylab/Kandinsky-ImageSR-2.0",
    precision="q4",  # "q4", "q8", or "bf16"
)
result = pipe("input.png", upscale_factor=4, creativity=4)
save_png(result.images[0], Path("output.png"))
```

For CPU inference with the PyTorch BF16 bundle, add `--backend torch --device cpu`.
Pass `--backend torch --transformer-weights` to load a local GGUF or INT8/W4A8 ConvRot file.

See [`notebooks/inference_example.ipynb`](notebooks/inference_example.ipynb) for the notebook.

The CLI writes large RGB PNGs with parallel lossless compression and logs the save time
separately. Other file formats use Pillow.

Use `upscale_factor=1` with a bundle that lists x1 in `model_index.json` to enhance an
image at its original resolution. `creativity` accepts levels `0..8` for each supported
factor. Level 4 uses the default `t`. Baked bundles support the raw `one_step_t` values
listed in their transformer config.

| Factor | Default `t` | Calibrated creativity range |
|---:|---:|---:|
| x1 | 0.05 | 0.005–0.118 |
| x2 | 0.15 | 0.07–0.30 |
| x4 | 0.244 | 0.17–0.38 |

Choose lower levels for fine text and details you want to preserve.

The model processes 1024-pixel output tiles (default `--overlap 0.08`) and blends overlaps with boundary-aware Hanning
windows. Small inputs are replicate-padded and cropped back to the exact requested size.

Use [`scripts/test.py`](scripts/test.py) to measure inference latency.

## License

The code and model release use the MIT License, consistently with Kandinsky 5. The bundled
VAE is sourced from the Apache-2.0-licensed `black-forest-labs/FLUX.1-schnell` release.
