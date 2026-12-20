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

# Kandinsky ImageSR 2.0

**New · [ImageSR 2.0 Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash)** · 2B parameters, one step. [Benchmarks and setup](#kandinsky-imagesr-20-flash) · [ComfyUI workflow](comfyui/example_workflows/Kandinsky%20ImageSR%202.0%20Flash.json)

Diffusers-native inference pipeline for the Kandinsky Image Super-Resolution 2.0 model.
A single transformer serves native-resolution enhancement (`x1`) and `x2`/`x4`
upscaling. The BF16 release includes precomputed zero-text conditioning and
visual modulation for 26 timesteps.

[BF16 release revision](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/44f95143faaac940723baba66e82ad01e8f0cba7) ·
[GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF) ·
[INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) ·
[W4A8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot) ·
[Live demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-ImageSR-2.0-Demo) ·
[Comfy Registry](https://registry.comfy.org/nodes/kandinsky-imagesr) ·
[Benchmarks and compilation](docs/optimizations.md#native-resolution-release)

For video upscaling, see **Kandinsky 6.0 Video Super-Resolution**.
[Demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-6.0-VSR-Demo) · [Model](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) · [GitHub](https://github.com/kandinskylab/kandinsky-video-sr)

## RunPod Serverless

Deploy as a RunPod Serverless **Load Balancer** endpoint using `ghcr.io/noughts/kandinsky-image-sr-runpod:latest`
(PyTorch `2.13.0+cu132`, Triton, NATTEN `0.21.7`). Send raw image bytes to `POST /upscale` and receive JPEG bytes
(`image/jpeg`, `JPEG_QUALITY=92` by default). Response headers include `X-Inference-Ms`, `X-Encode-Ms`,
`X-Peak-Vram-Mb`, `X-Input-Size`, `X-Output-Size`, `X-Vae`, and `X-Natten`.

Set `workers.min: 0` so workers start on demand and stop after `idleTimeout` seconds with zero idle spend.
(`runpodctl` 2.9.0 points to the retired `rest.runpod.io/v1` API; use REST API v2 `https://api.runpod.io/v2` below.)

### 1. Create an endpoint

Image defaults set `ACCELERATE=1`, `WARMUP=1`, `PRELOAD_TAEF1=0`, and `JPEG_QUALITY=92`.
Pass `"PRELOAD_TAEF1": "1"` only if you plan to call `?taef1=true`.
Keep `PORT`, `PORT_HEALTH`, and `HEALTH_CHECK_PATH` in `env` because RunPod's Load Balancer defaults to port 80.

**2B highest quality (`Flash 2B + FLUX`, recommended balance):**

```bash
curl -X POST https://api.runpod.io/v2/serverless \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "kandinsky-imagesr-flash-4090",
    "type": "LOAD_BALANCER",
    "image": "ghcr.io/noughts/kandinsky-image-sr-runpod:latest",
    "disk": 30,
    "ports": ["8000/http"],
    "env": {
      "PORT": "8000",
      "PORT_HEALTH": "8000",
      "HEALTH_CHECK_PATH": "/ping",
      "MODEL_ID": "kandinskylab/Kandinsky-ImageSR-2.0-Flash"
    },
    "gpu": { "pools": ["ADA_24"], "count": 1, "minCudaVersion": "13.0" },
    "scaling": { "type": "REQUEST_COUNT", "requestCount": 1 },
    "workers": { "min": 0, "max": 1, "idleTimeout": 30 },
    "flashboot": "FLASHBOOT"
  }'
```

**4B highest quality (`Original 4B + FLUX`, maximum fidelity):**

Use the same request with `"name": "kandinsky-imagesr-orig4b-4090"`, `"disk": 40`, and
`"MODEL_ID": "kandinskylab/Kandinsky-ImageSR-2.0"`.

### 2. Upscale an image (binary in → JPEG out)

Both endpoints accept the same request; `taef1=false` selects the highest-quality FLUX VAE.

```bash
# Default x4, creativity=4, FLUX VAE (highest quality)
curl -X POST "https://<ENDPOINT_ID>.api.runpod.ai/upscale?upscale_factor=4&creativity=4&taef1=false" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @input.png \
  --output output.jpg
```

Optional query parameters:
- `upscale_factor`: `1`, `2`, or `4` (default `4`)
- `creativity`: `0`–`8` (default `4`)
- `taef1`: `false` for FLUX VAE (highest quality, default) or `true` for the faster lossy TAEF1 VAE

### 3. Measured latency & cost (RTX 4090, ×4 JPEG, FLUX VAE)

| Resolution (×4) | **4B + FLUX** (`infer` / cost) | **2B Flash + FLUX** (`infer` / cost) |
|---|---|---|
| 256² → 1024² | 0.58 s / `$0.00022`/img | 0.44 s / `$0.00016`/img |
| 512² → 2048² | 5.02 s / `$0.00187`/img | 2.43 s / `$0.00091`/img |
| 1024² → 4096² | 14.09 s / `$0.00524`/img | 9.58 s / `$0.00357`/img |

Costs are computed from median warm `infer` time at the `$1.34/hr` catalog rate (excluding `idleTimeout` wait).
Peak VRAM on RTX 4090: ~11.5 GB (4B + FLUX) / ~8.1 GB (2B Flash + FLUX) at 4096².

## Kandinsky ImageSR 2.0 Flash

[Watch Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/blob/main/assets/flash.mp4) · [Raw measurements](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/blob/main/assets/benchmark.json)

[BF16](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) · [GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-GGUF) · [INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot) · [W4A8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot)

Flash is a one-step, prompt-free 2B image super-resolution model. Choose ×1 for
native-resolution enhancement or ×2 and ×4 for upscaling. Creativity ranges from 0 to 8
with level 4 as the default. One set of weights handles all three scales.

The compressed transformer has 47 visual blocks with different attention and feed-forward widths.
It uses sliding 31 × 31 token neighborhoods at dilation 1. A shared latent grid avoids running the
transformer repeatedly on overlapping RGB tiles. The VAE blends overlapping patches with
boundary-aware Hann weights. Wavelet correction brings low frequencies back toward the input.
Fine textures and lettering can be synthesized. Check results at the intended viewing size.

Use a CUDA-enabled PyTorch build with BF16 support. For fast neighborhood
attention, install a [NATTEN](https://natten.org/) wheel matching PyTorch and CUDA.
Without NATTEN the runtime uses slower PyTorch neighborhood attention.
Flash uses a single device. Keep DiT compilation off and attention set to native.

```bash
python scripts/run_inference.py --input input.png --output output.png \
    --model kandinskylab/Kandinsky-ImageSR-2.0-Flash --upscale-factor 4 --creativity 4
```

| Model | VAE | 256² → 1024² | 1024² → 4096² | Speedup at 4096² |
|---|---|---:|---:|---:|
| Original 4B | FLUX | 0.337 s | 7.98 s | 1.00× |
| Accelerated 4B | FLUX | 0.253 s | 6.02 s | 1.32× |
| Flash 2B | FLUX | 0.204 s | 4.58 s | 1.74× |
| Accelerated 4B | TAEF1 | 0.104 s | 2.38 s | 3.35× |
| Flash 2B | TAEF1 | 0.060 s | 0.88 s | 9.02× |

Single NVIDIA H100 80 GB, PyTorch 2.10.0+cu128, BF16, ×4, Creativity 4.
Median of three warm runs, CPU image input to CPU tensor, excluding loading and PNG export.
No torch.compile or FlashAttention-3. Accelerated runs use Triton. Flash also uses NATTEN 0.21.7.
Speedups use unrounded times and the original eager 4B with FLUX as the baseline.
With the same FLUX VAE, Flash is 1.31× as fast as accelerated 4B at 4096².
TAEF1 replaces the encoder and decoder and can change textures and color.
These measurements do not compare against the separate compiled 4B configuration.

### Larger square outputs

| Input → output | Original 4B | Flash 2B | Flash 2B + TAEF1 |
|---|---:|---:|---:|
| 1536² → 6144² | 20.53 s | 11.02 s (1.86×) | 2.05 s (9.99×) |
| 2048² → 8192² | 38.69 s | 20.91 s (1.85×) | 4.11 s (9.40×) |

The largest speedup in these tests includes a change of autoencoder. With the original VAE,
Flash took 11.02 s at 6144². Peak PyTorch allocation for Flash BF16 rose from 8.38 GiB at
4096² to 13.81 GiB at 6144² and 21.41 GiB at 8192². Results depend on image shape and GPU.

## Faster inference with the original 4B model

Update the [runtime](https://github.com/kandinskylab/kandinsky-image-sr) and call
`pipe.enable_acceleration()` before inference, or pass `--accelerate` to
`scripts/run_inference.py`. The original weights and tile grid stay the same.
This path uses FP32 residuals and, on supported CUDA systems with Triton, fused
normalization, rotary embeddings and residual updates. Small numerical differences
are expected. Keep attention on `native` and DiT compilation off for this path.

| Original 4B · ×4 | Default | Accelerated | Accelerated + TAEF1 |
|---|---:|---:|---:|
| 256² → 1024² | 0.337 s | 0.253 s | 0.104 s |
| 1024² → 4096² | 7.98 s | 6.02 s | 2.38 s |

Measured on one H100 80 GB, PyTorch 2.10 + CUDA 12.8, BF16, Creativity 4.
Each value is the median of three warmed runs, including CPU transfer and
excluding model loading and PNG export. No torch.compile or FlashAttention-3.
The **1.32× speedup** at 4096² uses the same FLUX VAE in both runs.
The separate compiled benchmarks below use different kernels and settings.

For a faster preview, use `pipe.use_taef1()` or `--taef1` with BF16, GGUF or
ConvRot. This downloads [TAEF1](https://huggingface.co/madebyollin/taef1)
and replaces both VAE stages. It can soften textures and change color. Load
a new pipeline to return to the default FLUX VAE.

## ComfyUI

Search for **Kandinsky ImageSR 2.0** in ComfyUI Manager or run
`comfy node registry-install kandinsky-imagesr`. Restart ComfyUI, then open the
[Original 4B workflow](comfyui/example_workflows/Kandinsky%20ImageSR%202.0.json).
To speed up the same weights, download the [Accelerated 4B workflow](comfyui/example_workflows/Kandinsky%20ImageSR%202.0%20-%20Accelerated%204B.json) or enable **accelerate** in the loader.
See the [ComfyUI setup guide](comfyui/README.md) for BF16, GGUF, INT8 ConvRot, and W4A8 ConvRot.

## Install

The pipeline uses the Kandinsky 5 transformer included in Diffusers 0.41 or newer.

**Install with pip.** Install the PyTorch build for your CUDA version, then install ImageSR.

```bash
# Replace cu128 with the PyTorch wheel index for your CUDA version.
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install git+https://github.com/kandinskylab/kandinsky-image-sr.git
```

**Install from a clone.** [`just`](https://github.com/casey/just) uses
[`uv`](https://docs.astral.sh/uv/) to install ImageSR and its development tools.
uv detects the NVIDIA driver and selects the matching PyTorch wheel index.

```bash
git clone https://github.com/kandinskylab/kandinsky-image-sr.git
cd kandinsky-image-sr
just setup        # create .venv
just setup-conda  # or install into the active conda environment
# force a specific build: just torch_backend=cu130 setup
```

### FlashAttention-2 (optional)

Attention runs on PyTorch SDPA by default. To use FlashAttention-2 instead, install the
`flash` extra (Linux with CUDA; flash-attn is built from source and needs `nvcc`):

```bash
pip install "kandinsky-image-sr[flash] @ git+https://github.com/kandinskylab/kandinsky-image-sr.git"
# in a checkout: just setup flash  (or just setup-conda flash)
```

and switch the transformer to it after loading the pipeline:

```python
pipe.transformer.set_attention_backend("flash")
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
).to("cuda")
# Optional: FlashAttention-2 instead of PyTorch SDPA (needs the `flash` extra, see Install).
# pipe.transformer.set_attention_backend("flash")

result = pipe(
    "input.png",
    upscale_factor=4,
    # Optional. Defaults: x1=0.05, x2=0.15, x4=0.244.
    one_step_t=0.244,
)
save_png(result.images[0], Path("output.png"))
```

For the command-line example, download the
[BF16 release snapshot](comfyui/README.md#models) and use its local directory.
The CLI uses PyTorch SDPA by default. Use `--attention flash` for FlashAttention-2
or `--attention flash3` on a supported Hopper GPU with the `flash3` extra installed.

```bash
python scripts/run_inference.py --model ./imagesr-bf16 --input input.png --output output.png \
  --upscale-factor 1 --creativity 4
```

For CPU inference with the BF16 bundle, add `--device cpu` and use the default PyTorch SDPA.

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

### H100 inference time

Median of three warmed runs on H100 80 GB with a 1024 × 1024 input,
25% overlap, and one tile per call. The x1 measurements used `t = 0.025`.
The x2 and x4 measurements used Creativity 4. The compiled columns use compiled DiT blocks,
a compiled VAE decoder, and FlashAttention-3. Timing excludes PNG export.

| Scale | Output | BF16 with baked modulation | BF16 compiled | GGUF Q8_0 compiled |
|---|---:|---:|---:|---:|
| ×1 | 1024 × 1024 | 0.327 s | 0.172 s | 0.178 s |
| ×2 | 2048 × 2048 | 2.86 s | 1.46 s | 1.52 s |
| ×4 | 4096 × 4096 | 7.96 s | 4.04 s | 4.25 s |

For 2048 × 2048 → 8192 × 8192 at ×4, a paired BF16 compiled run took
19.56 s on one H100 and 11.88 s on two H100s using 25% overlap.
See the [full benchmark and compilation settings](docs/optimizations.md#native-resolution-release).
Use [`scripts/test.py`](scripts/test.py) to measure inference latency with PyTorch SDPA
or FlashAttention-2.

## License

The code and model release use the MIT License, consistently with Kandinsky 5. The bundled
VAE is sourced from the Apache-2.0-licensed `black-forest-labs/FLUX.1-schnell` release.
