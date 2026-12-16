"""Export the ImageSR transformer as GGUF Q8_0, INT8 ConvRot or W4A8 ConvRot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel
from kandinsky_image_sr.quantization import (
    GGUF_ARCHITECTURE,
    GGUF_CONFIG,
    W4A8_FORMAT,
    gguf_config,
    image_sr_linear_weights,
)


def _transformer_shards(source: Path) -> list[Path]:
    root = source / "transformer"
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    if index.is_file():
        return [root / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    return [root / "diffusion_pytorch_model.safetensors"]


def export_gguf(source: Path, output: Path) -> None:
    import gguf

    cls = KandinskyImageSRBakedTransformer3DModel
    config = cls.load_config(source, subfolder="transformer")
    with torch.device("meta"):
        model = cls.from_config(config)
    quantizable = image_sr_linear_weights(model)
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / output.name
        writer = gguf.GGUFWriter(path, GGUF_ARCHITECTURE, use_temp_file=True)
        writer.add_name("Kandinsky ImageSR 2.0 transformer")
        writer.add_string(GGUF_CONFIG, gguf_config(config))
        for shard in _transformer_shards(source):
            with safe_open(shard, framework="pt", device="cpu") as state:
                names = state.keys()
                for name in names:
                    tensor = state.get_tensor(name)
                    if name in quantizable:
                        array = gguf.quantize(tensor.float().numpy(), gguf.GGMLQuantizationType.Q8_0)
                        writer.add_tensor(name, array, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                    else:
                        dtype = torch.float16 if tensor.dtype in (torch.float16, torch.bfloat16) else torch.float32
                        writer.add_tensor(name, tensor.to(dtype).numpy())
            print(f"Converted {shard.name}", flush=True)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        path.replace(output)


@torch.no_grad()
def export_convrot(source: Path, output: Path, *, w4a8: bool = False, device: str = "mps") -> None:
    from comfy_kitchen import registry
    from comfy_kitchen.tensor import TensorWiseINT8Layout
    from safetensors.torch import save_file

    cls = KandinskyImageSRBakedTransformer3DModel
    config = cls.load_config(source, subfolder="transformer")
    with torch.device("meta"):
        model = cls.from_config(config)
    quantizable = image_sr_linear_weights(model)
    tensors = {}
    for shard in _transformer_shards(source):
        with safe_open(shard, framework="pt", device="cpu") as state:
            names = state.keys()
            for name in names:
                weight = state.get_tensor(name)
                if name not in quantizable:
                    tensors[name] = weight
                    continue
                layer = name.removesuffix(".weight")
                if w4a8:
                    from comfy_kitchen.tensor import AsymW4A8Int8Layout

                    with registry.use_backend("eager"):
                        data, params = AsymW4A8Int8Layout.quantize(
                            weight.to(device=device, dtype=torch.bfloat16),
                            group_size=16,
                            convrot_groupsize=256,
                            codebook=True,
                        )
                    metadata = {"format": W4A8_FORMAT, "convrot": True, "group_size": 16, "convrot_groupsize": 256}
                    tensors[f"{layer}.weight_s_rel"] = params.scale.cpu()
                    tensors[f"{layer}.weight_s_channel"] = params.s_channel.cpu()
                    tensors[f"{layer}.weight_codebook"] = params.codebook.cpu()
                else:
                    group = next((size for size in (256, 64, 16) if weight.shape[1] % size == 0), None)
                    if group is None:
                        raise ValueError(f"No supported ConvRot group size for {name} with shape {tuple(weight.shape)}")
                    with registry.use_backend("eager"):
                        data, params = TensorWiseINT8Layout.quantize(
                            weight.to(device=device, dtype=torch.float32),
                            per_channel=True,
                            convrot=True,
                            convrot_groupsize=group,
                        )
                    metadata = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group}
                    tensors[f"{layer}.weight_scale"] = params.scale.float().reshape(-1, 1).cpu()
                tensors[name] = data.cpu()
                tensors[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(metadata).encode()), dtype=torch.uint8)
        print(f"Converted {shard.name}", flush=True)

    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / output.name
        save_file(tensors, path, metadata={"format": "pt", GGUF_CONFIG: gguf_config(config)})
        path.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("q8_0", "int8_convrot", "w4a8_convrot"))
    parser.add_argument("--source", type=Path, required=True, help="Local Diffusers ImageSR snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "q8_0":
        if args.output.suffix.lower() != ".gguf":
            parser.error("q8_0 requires a .gguf output file")
        export_gguf(args.source, args.output)
    else:
        if args.output.suffix.lower() != ".safetensors":
            parser.error(f"{args.format} requires a .safetensors output file")
        export_convrot(args.source, args.output, w4a8=args.format == "w4a8_convrot", device=args.device)


if __name__ == "__main__":
    main()
