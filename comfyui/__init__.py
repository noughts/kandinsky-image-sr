"""ComfyUI nodes for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import TYPE_CHECKING

import folder_paths
import torch
from comfy import model_management, model_patcher
from comfy_api.latest import ComfyExtension, io
from packaging.version import Version

if TYPE_CHECKING:
    from kandinsky_image_sr import KandinskyImageSRPipeline

DEFAULT_MODEL = "kandinskylab/Kandinsky-ImageSR-2.0"
ImageSRModel = io.Custom("KANDINSKY_IMAGESR_MODEL")


def _load_bundled_runtime():
    name = "kandinsky_image_sr"
    if name in sys.modules:
        return
    # Registry packages ship the runtime beside this file. Git installs keep it in src/.
    node_dir = Path(__file__).resolve().parent
    package_dir = node_dir / name
    if not package_dir.is_dir():
        package_dir = node_dir.parent / "src" / name
    if not package_dir.is_dir():
        return  # Standalone node folder with a separately installed runtime.
    spec = spec_from_file_location(name, package_dir / "__init__.py", submodule_search_locations=[str(package_dir)])
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the bundled Kandinsky ImageSR runtime")
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _resolve_weights(value: str) -> Path:
    value = _unquote(value)
    if not value.strip():
        raise ValueError("Clear transformer_weights for BF16 or select a local transformer file.")
    path = Path(value).expanduser()
    if not path.exists() and not path.is_absolute():
        # Keep existing explicit paths working. Resolve example workflow filenames via ComfyUI.
        relative = value.replace("\\", "/")
        for prefix in ("models/diffusion_models/", "diffusion_models/"):
            if relative.startswith(prefix):
                relative = relative[len(prefix) :]
                break
        found = folder_paths.get_full_path("diffusion_models", relative)
        if found:
            path = Path(found)
    if path.is_dir() or (path.is_file() and path.suffix.lower() in {".gguf", ".safetensors"}):
        return path
    if path.is_file():
        raise ValueError(f"Expected a .gguf or ConvRot .safetensors file in transformer_weights, got {value!r}.")
    raise FileNotFoundError(
        f"ImageSR transformer_weights not found: {value!r}. Use an absolute path on the ComfyUI host "
        "or a filename under models/diffusion_models. For BF16 leave transformer_weights empty."
    )


@dataclass(frozen=True)
class LoadedImageSR:
    pipeline: KandinskyImageSRPipeline
    patcher: model_patcher.ModelPatcher


class LoadKandinskyImageSR(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LoadKandinskyImageSR",
            display_name="Load Kandinsky ImageSR 2.0",
            category="Kandinsky/ImageSR",
            inputs=[
                io.String.Input("model", default=DEFAULT_MODEL, tooltip="Hugging Face model ID or local bundle"),
                io.String.Input(
                    "transformer_weights",
                    default="",
                    tooltip="ImageSR GGUF or ConvRot filename in diffusion_models, absolute file path or FP8 directory",
                ),
                io.Boolean.Input("compile_vae_decoder", default=False, tooltip="Compile the decoder on the first run"),
                io.Boolean.Input(
                    "compile_vae_encoder",
                    default=False,
                    optional=True,
                    tooltip="Compile the VAE encoder on the first run",
                ),
                io.Boolean.Input(
                    "compile_dit", default=False, optional=True, tooltip="Compile the repeated transformer blocks"
                ),
                io.Combo.Input(
                    "attention",
                    options=["auto", "flash", "flash3", "native"],
                    default="native",
                    optional=True,
                    tooltip="PyTorch SDPA by default. Select FlashAttention-3 on a supported Hopper GPU",
                ),
                io.Boolean.Input(
                    "accelerate",
                    default=False,
                    optional=True,
                    tooltip="Optimized path for the original baked model. Flash always uses neighborhood attention.",
                ),
                io.Boolean.Input(
                    "taef1",
                    default=False,
                    optional=True,
                    tooltip="Use madebyollin/taef1. Lower latency, potentially softer fine detail.",
                ),
            ],
            outputs=[ImageSRModel.Output("imagesr_model")],
        )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def execute(
        cls,
        model: str,
        transformer_weights: str,
        compile_vae_decoder: bool,
        compile_vae_encoder: bool = False,
        compile_dit: bool = False,
        attention: str = "native",
        accelerate: bool = False,
        taef1: bool = False,
    ) -> io.NodeOutput:
        try:
            from diffusers import __version__ as diffusers_version
        except ImportError as error:
            raise RuntimeError("Install Diffusers >= 0.41.0 in ComfyUI's Python and restart ComfyUI.") from error
        if Version(diffusers_version) < Version("0.41.0"):
            raise RuntimeError(
                f"Kandinsky ImageSR requires Diffusers 0.41.0 or newer (found {diffusers_version}). "
                "Update Diffusers in ComfyUI's Python environment, then restart ComfyUI."
            )
        device = model_management.get_torch_device()
        if device.type != "cuda":
            raise ValueError("Kandinsky ImageSR currently requires a CUDA device with bfloat16 support.")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError(f"Kandinsky ImageSR requires native bfloat16 on {torch.cuda.get_device_name(device)}.")
        model = _unquote(model)
        weights = _resolve_weights(transformer_weights) if transformer_weights.strip() else None
        try:
            _load_bundled_runtime()
            from diffusers.models.attention_dispatch import attention_backend

            from kandinsky_image_sr import KandinskyImageSRPipeline
            from kandinsky_image_sr.attention import AttentionBackend, configure_attention
        except (ImportError, OSError, RuntimeError) as error:
            raise RuntimeError(
                f"ImageSR could not load its dependencies in {sys.executable}. "
                "Check the traceback for a missing package or an extension built for another Python/PyTorch "
                f"version (e.g. xFormers or FlashAttention). Original error: {error}"
            ) from error
        if weights is not None:
            from kandinsky_image_sr.quantization import load_quantized_pipeline

            if weights.is_dir():
                model_management.free_memory(12 << 30, device)
                pipe = load_quantized_pipeline(model, weights, device)
            else:
                pipe = load_quantized_pipeline(model, weights, "cpu")
        else:
            pipe = KandinskyImageSRPipeline.from_pretrained(model, dtype=torch.bfloat16)
        if taef1:
            pipe.use_taef1()
        flash = getattr(pipe.transformer.config, "flash_layout", None) is not None
        if flash or accelerate:
            if compile_dit or attention not in ("auto", "native"):
                raise ValueError("Flash and accelerated mode require native attention and compile_dit off")
            pipe.enable_acceleration()
        # Diffusers also sets a process-wide default. Restore it for other ComfyUI models.
        if not (flash or accelerate):
            with attention_backend():
                configure_attention(pipe.transformer, AttentionBackend(attention), device)
        if compile_vae_decoder:
            pipe.compile_vae_decoder()
        if compile_vae_encoder:
            pipe.compile_vae_encoder()
        if compile_dit:
            pipe.compile_transformer_blocks()
        module = torch.nn.ModuleDict({"transformer": pipe.transformer, "vae": pipe.vae})
        patcher = model_patcher.ModelPatcher(module, load_device=device, offload_device=torch.device("cpu"))
        return io.NodeOutput(LoadedImageSR(pipe, patcher))


class KandinskyImageSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KandinskyImageSRUpscale",
            display_name="Upscale with Kandinsky ImageSR 2.0",
            category="Kandinsky/ImageSR",
            inputs=[
                ImageSRModel.Input("imagesr_model"),
                io.Image.Input("image"),
                io.Combo.Input("scale", options=["x1", "x2", "x4"], default="x4"),
                io.Int.Input("creativity", default=4, min=0, max=8),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def execute(cls, imagesr_model: LoadedImageSR, image: torch.Tensor, scale: str, creativity: int) -> io.NodeOutput:
        factor = {"x1": 1, "x2": 2, "x4": 4}[scale]
        if factor not in imagesr_model.pipeline.upscale_factors:
            raise ValueError(f"Choose a model bundle that supports {scale}.")
        _, height, width, _ = image.shape
        output_pixels = height * width * factor**2
        # Reserve room for the tile activations and full-resolution blend buffers.
        memory_required = (4 << 30) + 32 * output_pixels
        model_management.load_models_gpu([imagesr_model.patcher], memory_required=memory_required, force_full_load=True)
        results = []
        for item in image.unbind(0):
            model_management.throw_exception_if_processing_interrupted()
            result = imagesr_model.pipeline(
                item.movedim(-1, 0), upscale_factor=factor, creativity=creativity, output_type="pt"
            )
            results.append(result.images.movedim(1, -1))
        output = results[0] if len(results) == 1 else torch.cat(results, dim=0)
        return io.NodeOutput(output.to(model_management.intermediate_device()))


class KandinskyImageSRExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [LoadKandinskyImageSR, KandinskyImageSRUpscale]


async def comfy_entrypoint() -> ComfyExtension:
    return KandinskyImageSRExtension()
