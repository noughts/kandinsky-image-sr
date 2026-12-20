# Kandinsky ImageSR 2.0 for ComfyUI

[Watch the Flash 2B video](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/blob/main/assets/flash.mp4)

Enhance images at their original resolution (1x) or upscale by 2x or 4x with
creativity levels 0 through 8. The workflow uses ComfyUI's `IMAGE` type for
input and output. ComfyUI manages GPU residency for the ImageSR transformer and VAE.

For video upscaling, see **Kandinsky 6.0 Video Super-Resolution**.
[Demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-6.0-VSR-Demo) · [Model](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) · [GitHub](https://github.com/kandinskylab/kandinsky-video-sr)

## Install

The node requires a CUDA GPU with native bfloat16 support.

### ComfyUI Manager

In ComfyUI Manager, search for **Kandinsky ImageSR 2.0** (`kandinsky-imagesr`) and install it.
[Package on Comfy Registry](https://registry.comfy.org/nodes/kandinsky-imagesr).

The numbered Registry releases are recommended. **Nightly** installs from Git.
If an older Git install reports a missing `__init__.py`, update it in Manager
and restart ComfyUI.

Or install it with Comfy CLI.

```bash
comfy node registry-install kandinsky-imagesr
```

If the loader reports an older Diffusers version, run
`python -m pip install "diffusers>=0.41.0"` with ComfyUI's Python, then restart ComfyUI.

### Install from source

Run the following from `ComfyUI/custom_nodes`. Use ComfyUI's Python to
install the dependencies.

```bash
git clone https://github.com/kandinskylab/kandinsky-image-sr.git kandinsky-imagesr
cd kandinsky-imagesr
python -m pip install -r requirements.txt
```

## Run the example workflow

Restart ComfyUI after installation. Open [Kandinsky ImageSR 2.0](example_workflows/Kandinsky%20ImageSR%202.0.json)
and select an input in **Load Image**. Choose the scale and creativity in
**Upscale with Kandinsky ImageSR 2.0**. Level 4 is the model default and
uses a timestep of 0.05 at ×1.

## Accelerated 4B, Flash 2B and faster previews

Install [Registry version 0.2.1 or later](https://registry.comfy.org/nodes/kandinsky-imagesr) for the bundled **Kandinsky ImageSR 2.0 Flash** example. Version 0.2.0 can run the [separate Flash workflow](https://github.com/kandinskylab/kandinsky-image-sr/releases/download/v1.2.0/Flash.json). Older workflows keep their original defaults.

- Download the [Accelerated 4B workflow](example_workflows/Kandinsky%20ImageSR%202.0%20-%20Accelerated%204B.json)
  separately or enable **accelerate** in the Original 4B loader. Keep **attention**
  at `native` and **compile_dit** off. This uses the same baked 4B weights, full
  attention within each tile, 25% overlap and the FLUX VAE. Numerical results
  can differ slightly from the default.
- Enable **taef1** with any supported transformer to use the tiny autoencoder
  for both encoding and decoding. The first run downloads
  [TAEF1](https://huggingface.co/madebyollin/taef1). Leave it off for fine texture.
- Open the [Flash example](example_workflows/Kandinsky%20ImageSR%202.0%20Flash.json). Set **model** to `kandinskylab/Kandinsky-ImageSR-2.0-Flash` or a local directory. Select a matching
  GGUF or ConvRot file in **transformer_weights** only if using quantization.
  Leave **attention** at `native` and **compile_dit** off. Neighborhood attention is automatic. Install a matching [NATTEN](https://natten.org/)
  build for speed. Without it, the loader uses slower PyTorch neighborhood attention.

## Models

**Load Kandinsky ImageSR 2.0** accepts the published Hugging Face model ID or an
absolute path to a local Diffusers bundle containing `model_index.json`. The
first run downloads the model when using a Hub ID. For local weights, enter the
local directory in the loader.

For **transformer_weights**, use an absolute path on the computer running ComfyUI.
From version 0.2.2 you can also put the file in `ComfyUI/models/diffusion_models`
or a configured `diffusion_models` search folder and enter its filename, including
any subfolder. The INT8 example uses `Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors`.
Leave **transformer_weights** empty for BF16. **model** supplies the VAE and
configuration even when the transformer is quantized.

The published model ID supports all three scales. To pin the model for local use,
download the [BF16 bundle with baked modulation](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/44f95143faaac940723baba66e82ad01e8f0cba7)
and enter its local path in **model**. Use the same Python environment as ComfyUI.

```bash
hf download kandinskylab/Kandinsky-ImageSR-2.0 \
  --revision 44f95143faaac940723baba66e82ad01e8f0cba7 \
  --include model_index.json --include 'transformer/*' --include 'vae/*' \
  --local-dir ./imagesr-bf16
```

For the separately released GGUF, download the `Q8_0.gguf` file from
[Kandinsky ImageSR 2.0 GGUF](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF).
Set **model** to that repo ID and **transformer_weights** to the downloaded
file. The GGUF repository supplies the matching VAE and configuration.

For repeated work on a CUDA GPU, enable **compile_vae_decoder** to compile the
VAE decoder on the first image and reuse it on later executions. Add
**compile_dit** to compile the repeated transformer blocks. The optional
**compile_vae_encoder** gives higher throughput and can change fine detail.
Use **attention** to select the backend. **native** uses PyTorch SDPA.
**flash3** requires the `flash3` extra and a supported Hopper GPU.

The optional **transformer_weights** field accepts a local ImageSR GGUF file,
an INT8 or W4A8 ConvRot Safetensors file, or a TorchAO FP8 transformer directory.
The Registry and source installs include the GGUF and ConvRot dependencies.
For TorchAO FP8, install the `fp8` extra from a source checkout with
`python -m pip install ".[fp8]"`. Keep the same base model in
the **model** field to supply the VAE and the pipeline settings.
Use the matching BF16 modulation bundle with weights exported from it.

### INT8 ConvRot

Update **Kandinsky ImageSR 2.0** to version **0.1.1** or newer in ComfyUI
Manager. Download the [INT8 ConvRot weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) and open the
[ConvRot workflow](example_workflows/Kandinsky%20ImageSR%202.0%20-%20INT8%20ConvRot.json).
In the loader, keep `kandinskylab/Kandinsky-ImageSR-2.0` in **model** and set
**transformer_weights** to the local Safetensors file. Choose ×1, ×2 or ×4
and a Creativity level from 0 to 8.

INT8 ConvRot requires Comfy Kitchen 0.2.42 or newer, installed as a node dependency.

### W4A8 ConvRot

Use Registry version 0.2.1 or later, or install from source. Download the
[W4A8 ConvRot weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot).
Open the ConvRot workflow and set **transformer_weights** to the local W4A8
Safetensors file. Keep `kandinskylab/Kandinsky-ImageSR-2.0` in **model**.
The checkpoint supports ×1, ×2 and ×4 with Creativity levels 0 through 8.

The transformer uses packed 4-bit weights and INT8 activations in its block
projections. The VAE runs in BF16. See the model card for memory and timings.

## Troubleshooting

- **Weights not found**. Check the path on the ComfyUI host. For a remote workflow
  a path on the client machine will only work if the host can access it at the same path.
  An individual transformer file belongs in **transformer_weights**. A local
  **model** directory needs `model_index.json`, the transformer config and the VAE.
- **PyInit__C or DLL load error**. Inspect the first failing extension in the traceback.
  Run `python -m pip check` and `python -c "import torch; print(torch.__version__, torch.version.cuda)"`
  with ComfyUI's Python. Check the named extension against that Python and PyTorch build.
  Native attention does not require FlashAttention or xFormers. An incompatible
  installed extension can still break Diffusers imports.
- **Grid artifacts in a manual Original 4B graph**. Try the bundled Original workflow
  with the original input. For a manual graph, resize with bicubic, split RGB into
  1024 × 1024 tiles with 256 px overlap, run regular VAE Encode, sampling and VAE
  Decode per tile, then merge with the same overlap. Tiling just the VAE still
  gives the transformer a full-frame latent. Flash uses a shared latent.

## H100 inference time

The standalone pipeline benchmark uses a 1024 × 1024 input, 25% overlap,
compiled DiT and VAE decoder, and FlashAttention-3. It used `t = 0.025` at ×1
and Creativity 4 at ×2 and ×4. Values are medians of three warmed runs
before PNG export.

| Weights | ×1 | ×2 | ×4 | ×4 peak PyTorch VRAM |
|---|---:|---:|---:|---:|
| BF16 with baked modulation | 0.172 s | 1.46 s | 4.04 s | 9.35 GiB |
| GGUF Q8_0 | 0.178 s | 1.52 s | 4.25 s | 5.92 GiB |

For ×4 from 2K to 8K, the paired standalone BF16 run took 19.56 s on one
H100 and 11.88 s on two H100s.
See the [full benchmark and compilation settings](https://github.com/kandinskylab/kandinsky-image-sr/blob/main/docs/optimizations.md#native-resolution-release).

## Publish to Comfy Registry

Create or select your team publisher at [Comfy Registry](https://registry.comfy.org)
and generate a publishing API key for that publisher. The package ID is
`kandinsky-imagesr`. Update the version in `comfyui/pyproject.toml` for every
subsequent release.

From this checkout, use Python 3.11 or newer to stage the standalone package.
The output directory includes the matching ImageSR runtime and the example
workflow.

```bash
python comfyui/prepare_registry.py /path/to/kandinsky-imagesr --publisher YOUR_PUBLISHER_ID
cd /path/to/kandinsky-imagesr
git init
git add .
git commit -m "Prepare Kandinsky ImageSR for Comfy Registry"
python -m pip install comfy-cli
comfy node publish
```

Paste the API key at the CLI prompt. See the
[official publishing guide](https://docs.comfy.org/registry/publishing).
