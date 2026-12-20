"""Export an ImageSR Diffusers bundle with precomputed BF16 visual-block modulation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local ImageSR Diffusers bundle")
    parser.add_argument("--output", type=Path, required=True, help="New Diffusers bundle directory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
        args.source, subfolder="transformer", dtype=torch.bfloat16, local_files_only=True
    ).to(args.device)
    transformer.bake_visual_modulation()
    transformer.to("cpu")
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        path = Path(temporary) / args.output.name
        transformer.save_pretrained(path / "transformer", safe_serialization=True)
        config = json.loads((args.source / "transformer/config.json").read_text())
        config["baked_visual_modulation"] = True
        (path / "transformer/config.json").write_text(json.dumps(config, indent=2) + "\n")
        shutil.copy2(args.source / "model_index.json", path / "model_index.json")
        shutil.copytree(args.source / "vae", path / "vae")
        for name in ("README.md", "LICENSE"):
            source = args.source / name
            if source.is_file():
                shutil.copy2(source, path / name)
        source_metadata = args.source / "SOURCE.json"
        provenance = json.loads(source_metadata.read_text()) if source_metadata.is_file() else {}
        provenance["baked_visual_modulation"] = True
        (path / "SOURCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
        path.rename(args.output)


if __name__ == "__main__":
    main()
