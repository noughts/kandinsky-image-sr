# ImageSR inference optimization

See the [native-resolution release](#native-resolution-release) for the
current BF16, GGUF, and FP8 benchmarks. The earlier sections document
experiments on the original x2/x4 bundle.

## H100 results

Measured on H100 80 GB with PyTorch 2.10.0/CUDA 12.8, Diffusers 0.41.0, PyTorch SDPA,
1024-pixel tiles and one tile at a time. The table shows the median of three runs for
1024 × 1024 → 4096 × 4096 after warmup. Times include the pipeline call and the
transfer of the output to the host. Model loading, compilation and PNG export are
outside the timed runs. VRAM is the peak PyTorch allocation for the full pipeline.

| Transformer | VAE decoder | Pipeline | Peak VRAM | Transformer file size |
|---|---|---:|---:|---:|
| BF16 | Eager | 8.10 s | 13.43 GiB | 9.55 GiB |
| BF16 | Compiled | **6.39 s** | 11.56 GiB | 9.55 GiB |
| GGUF Q8_0 | Eager | 8.62 s | 10.00 GiB | 6.11 GiB |
| GGUF Q8_0 | Compiled | 6.93 s | **8.13 GiB** | 6.11 GiB |
| TorchAO FP8 | Eager | 8.61 s | 11.32 GiB | 7.41 GiB |
| TorchAO FP8 | Compiled | 6.85 s | 9.44 GiB | 7.41 GiB |

Compiling the BF16 VAE decoder reduced the measured pipeline latency by 21%.
The decoder went from about 106 to 37 ms per tile. The first call pays a compilation
cost. In a separate test, moving the VAE to channels-last increased latency to 10.03 s
with eager decode and 6.99 s with compiled decode.

The two quantizers reduced VRAM and file size. With eager decode both took about
6% longer than BF16 on this workload. Over x2 and x4 runs on one photo and a crop,
PSNR against the eager BF16 output was 60.5–62.3 dB for BF16 with compiled decode,
50.1–53.9 dB for GGUF Q8_0 and 42.7–46.5 dB for TorchAO FP8. These scores measure
agreement with the BF16 reference. Latency and agreement can vary with image content and size.

The VAE, timestep tables and FP32 modulation remain in their original precision.
GGUF uses the ImageSR architecture metadata and requires the ImageSR loader. The
TorchAO variant uses dynamic FP8 activations and weights and requires an NVIDIA
GPU with compute capability 8.9 or newer. Both use the base Diffusers bundle for
its VAE and pipeline configuration.

## DiT acceleration with the original BF16 checkpoint

The following warmed H100 runs use the original checkpoint, the compiled VAE
decoder and one tile at a time. The inputs are 1024 × 1024. Times exclude PNG
export. Each entry is the median of three runs.

| DiT | Attention | 1K → 2K | 1K → 4K |
|---|---|---:|---:|
| Eager | PyTorch SDPA | 2.30 s | 6.40 s |
| Regionally compiled | PyTorch SDPA | 1.63 s | 4.51 s |
| Eager | FlashAttention-3 | 2.15 s | 6.02 s |
| Regionally compiled | FlashAttention-3 | **1.48 s** | **4.12 s** |

The native SDPA trace shows a FlashAttention kernel in all 50 DiT blocks.
Regional compilation with FlashAttention-3 reduced DiT time from 4.06 to
1.75 s on the 4K run. Its output differed from the SDPA reference at 50.39 dB
PSNR for 4K and 53.66 dB for 2K. Peak PyTorch VRAM was 11.56 GiB at 4K.

Resolving the timestep before the tile loop preserved the output bit for
bit. A five-run 4K comparison measured 6.42 → 6.39 s. The CUDA Graph prototype
also preserved pixels and measured 6.40 → 6.28 s in its paired run. A fused
QKV projection preserved pixels and ran in 6.46 s against 6.42 s for the
separate projections. CUDA Graph and QKV fusion were evaluated as prototypes.

Use a local ImageSR snapshot as `BASE`. The optional FlashAttention-3 backend
loads its kernel through Diffusers. Compilation adds work to the first call.

```bash
python -m pip install -e '.[flash3]'
python scripts/run_inference.py --model "$BASE" --input input.png --output output.png \
  --upscale-factor 4 --compile-vae-decoder --compile-dit --attention flash3
```

## Further BF16 throughput tests

These H100 tests use the original weights, FlashAttention-3, regional DiT
compilation and the compiled VAE decoder. The reported times exclude model
loading, warmup and PNG export.

| 1K ×4 → 4K | Pipeline time |
|---|---:|
| Baseline | 4.14 s |
| Compiled VAE encoder | 3.52 s |
| Compiled VAE encoder and decoder with autotune | 3.23 s |

The first tile with VAE autotune took 238 s in this run. DiT autotune measured
4.10 s after warmup, with 36 s to first tile. The encoder changed the output
relative to the baseline at 41.92 dB PSNR on the photograph and 53.50 dB on a
synthetic text and line pattern. Autotune changed the photograph at 47.27 dB
PSNR relative to the compiled VAE without autotune.

Use the model's standard 25% tile overlap for general use. Reducing it narrows
the blending region and can reveal tile boundaries. The experimental 12.5%
setting reduced the 8K grid from 11 × 11 to 9 × 9. Check tile boundaries at
full resolution on representative photos before using that setting. The
whole-frame PSNR relative to the 25% output was 36.31 dB on the photograph
and 43.85 dB on the synthetic pattern.

The two-device scheduler keeps tile assembly in the original order. On the
tested 8K frame, one versus two devices yielded 70.54 dB PSNR, with a peak
absolute difference of about 2 levels out of 255. Repeating on the same device
was bit-identical. A single isolated tile also differed slightly across devices.

| 2K ×4 → 8K | Pipeline time |
|---|---:|
| One H100, 25% overlap | 19.80 s |
| Two H100s, 25% overlap | 10.38 s |
| One H100, experimental 12.5% overlap | 13.45 s |
| Two H100s, experimental 12.5% overlap and compiled VAE encoder | 7.47 s |

```bash
# Faster VAE on one GPU. Replace --compile-vae-encoder and --compile-vae-decoder
# with --autotune-vae to enable the additional autotuning pass.
python scripts/run_inference.py --model "$BASE" --input input.png --output output.png \
  --upscale-factor 4 --compile-dit --attention flash3 \
  --compile-vae-encoder --compile-vae-decoder

# 8K on two GPUs with standard tile overlap.
python scripts/run_inference.py --model "$BASE" --input input-2k.png --output output-8k.png \
  --upscale-factor 4 --compile-dit --attention flash3 \
  --compile-vae-decoder --overlap 0.25 \
  --device cuda:0 --secondary-device cuda:1
```

## Precomputed visual modulation

Each of the 50 transformer blocks computes its attention and feed-forward
shift, scale and gate from the embedding for `one_step_t`. For the published
model, all 19 timestep embeddings are fixed. These coefficients can be looked
up from one BF16 row per block and timestep. The already baked cross-attention
bias handles the text contribution.

The export replaces 2.20 GiB of FP32 block modulation parameters with 27.8 MiB
of BF16 tables. On H100 the output was bit-identical in 24 one-tile-at-a-time
checks covering all 19 timesteps, both scales and both single- and multi-tile
images. The exported variant requires BF16 CUDA inference and `tile_batch_size=1`.
The original bundle still supports its usual batch sizes.

For a warmed 1024 × 1024 → 4096 × 4096 run on H100, the modulation tables
reduced the BF16 transformer files from 9.55 to 7.37 GiB and lowered peak
PyTorch allocation by about 2.22 GiB. The pipeline time changed by about 1%.

| Transformer | VAE decoder | Pipeline | Peak VRAM | Transformer file size |
|---|---|---:|---:|---:|
| BF16 | Eager | 8.07 s | 13.43 GiB | 9.55 GiB |
| BF16 with tables | Eager | 8.02 s | 11.21 GiB | 7.37 GiB |
| BF16 | Compiled | 6.41 s | 11.56 GiB | 9.55 GiB |
| BF16 with tables | Compiled | 6.33 s | 9.34 GiB | 7.37 GiB |
| GGUF Q8_0 with tables | Compiled | 6.89 s | 5.91 GiB | 3.94 GiB |

The new GGUF variant uses the exported modulation bundle for its VAE and
configuration. Its tested output matched the previous Q8_0 variant with the
same decoder settings bit for bit.

Compiling the VAE encoder as well reached 5.61 s with BF16 tables in this
experiment. It changed the output to 41.76 dB PSNR relative to compiling only
the decoder. The commands below use decoder compilation.

```bash
python scripts/bake_visual_modulation.py --source "$BASE" --output modulation-bf16
python scripts/run_inference.py --input input.png --output output.png \
  --model modulation-bf16 --upscale-factor 4 --compile-vae-decoder
python scripts/quantize_transformer.py q8_0 --source modulation-bf16 --output ImageSR-modulation-Q8_0.gguf
```

## Export and run

Run from this checkout. `BASE` is a local snapshot of
[`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0).

```bash
python -m pip install -e '.[gguf,fp8]'
python scripts/quantize_transformer.py q8_0 --source "$BASE" --output ImageSR-Q8_0.gguf
python scripts/quantize_transformer.py fp8 --source "$BASE" --output transformer-fp8
python scripts/run_inference.py --input input.png --output output.png --model "$BASE" \
  --upscale-factor 4 --compile-vae-decoder --transformer-weights ImageSR-Q8_0.gguf
```

For BF16 use the base model with `--compile-vae-decoder`. To select FP8, pass the
`transformer-fp8` directory. See [the ComfyUI guide](../comfyui/README.md) for the
loader and workflow.

## Native-resolution release

The x1 bundle includes 26 baked timesteps. The BF16 modulation export matched
the unmodified BF16 bundle bit for bit on all 27 combinations of scale and
creativity covered by the parity test and on a multi-tile x1 image. The GGUF
Q8_0 and TorchAO FP8 variants use the same timestep tables and pair with
the BF16 modulation bundle for the VAE and pipeline config.

These are median latencies of three warmed runs on H100 with a 1024 × 1024
input, 25% overlap and one tile per call. The x1 measurements used `t = 0.025`
and the x2 and x4 measurements used Creativity 4. Latency includes
transferring the result to the host. PNG export and warmup are outside the
measurement. VRAM is peak PyTorch allocation on x4. PSNR measures agreement
with the eager BF16 modulation output for the same scale and input.

| Weights and optimization | x1 | x2 | x4 | x4 VRAM | x4 PSNR |
|---|---:|---:|---:|---:|---:|
| BF16 eager | 0.327 s | 2.86 s | 7.96 s | 11.22 GiB | Reference |
| BF16, compiled VAE decoder | 0.260 s | 2.25 s | 6.24 s | 9.35 GiB | 62.25 dB |
| BF16, compiled DiT and decoder, FlashAttention-3 | 0.172 s | 1.46 s | 4.04 s | 9.35 GiB | 50.79 dB |
| BF16, compiled DiT and both VAE stages, SDPA | 0.154 s | 1.32 s | 3.67 s | 9.10 GiB | 41.75 dB |
| BF16, compiled DiT and both VAE stages, FlashAttention-3 | 0.140 s | 1.23 s | 3.44 s | 9.10 GiB | 41.77 dB |
| BF16, compiled DiT and VAE autotune, FlashAttention-3 | 0.130 s | — | 3.06 s | 9.10 GiB | 41.79 dB |
| GGUF Q8_0, compiled DiT and decoder, FlashAttention-3 | 0.178 s | 1.52 s | 4.25 s | 5.92 GiB | 49.17 dB |
| TorchAO FP8, compiled DiT and decoder, FlashAttention-3 | 0.164 s | 1.37 s | 3.81 s | 7.24 GiB | 42.79 dB |

Transformer storage is 9.55 GiB for the x1 BF16 bundle, 7.39 GiB with baked
modulation, 3.95 GiB for GGUF Q8_0, and 5.25 GiB for TorchAO FP8. Compiling the
VAE decoder alone gives the closest agreement with eager BF16 among the
tested compilation settings. Compiling the encoder can change fine detail.
Autotuning adds first-run work. The warmed configuration can reuse an
Inductor cache on a compatible machine and software stack.

In a paired 2K → 8K x4 run, compiled BF16 DiT and decoder with FlashAttention-3
took 19.56 s on one H100 and 11.88 s on two H100s. The results agreed at 70.54 dB
PSNR and used the standard 25% overlap.

Use `BUNDLE` for the local x1 BF16 modulation bundle. The following settings
also work in [ComfyUI](../comfyui/README.md) through the loader controls.

```bash
python scripts/run_inference.py --model "$BUNDLE" --input input.png --output output.png \
  --upscale-factor 1 --creativity 4 --compile-dit --compile-vae-decoder --attention native
```

On H100, set `--attention flash3` for FlashAttention-3. Add
`--compile-vae-encoder` to compile both VAE stages or use `--autotune-vae`
to tune both. Pass `--transformer-weights "$WEIGHTS"` to use a matching GGUF
file or FP8 directory with the same x1 bundle.
