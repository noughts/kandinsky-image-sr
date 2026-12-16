<div align="center">
  <a href="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/blob/main/assets/promo.mp4">
    <img src="assets/promo_poster.png" width="100%" alt="Kandinsky Super Resolution 2.0 promo video">
  </a>
  <br>
  <a href="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/blob/main/assets/promo.mp4"><b>▶ Watch the video</b></a>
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

Diffusers-native inference pipeline for the Kandinsky Image Super-Resolution 2.0 model,
tailored for macOS (Apple Silicon MPS / CPU).
A single transformer serves native-resolution enhancement (`x1`) and `x2`/`x4`
upscaling. The BF16 release includes precomputed zero-text conditioning and
visual modulation for 26 timesteps.

[BF16 release revision](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/44f95143faaac940723baba66e82ad01e8f0cba7) ·
[GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF) ·
[INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) ·
[W4A8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot)

## Install

The pipeline uses the Kandinsky 5 transformer included in Diffusers 0.41 or newer.

```bash
uv venv
uv pip install -e . --group dev
# Optional quantization extras:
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
python scripts/run_inference.py --input input.png --output output.png \
  --upscale-factor 1 --creativity 4
```

For CPU inference with the BF16 bundle, add `--device cpu`.
Pass `--transformer-weights` to load a local GGUF or INT8/W4A8 ConvRot file.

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

The model processes 1024-pixel output tiles and blends overlaps with boundary-aware Hanning
windows. Small inputs are replicate-padded and cropped back to the exact requested size.

Use [`scripts/test.py`](scripts/test.py) to measure inference latency.

## License

The code and model release use the MIT License, consistently with Kandinsky 5. The bundled
VAE is sourced from the Apache-2.0-licensed `black-forest-labs/FLUX.1-schnell` release.
