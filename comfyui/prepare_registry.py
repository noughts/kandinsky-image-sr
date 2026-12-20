"""Stage a standalone Comfy Registry package from this checkout."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import tomllib


def stage(output: Path, publisher: str | None) -> None:
    node = Path(__file__).resolve().parent
    root = node.parent
    runtime = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    metadata = tomllib.loads((node / "pyproject.toml").read_text())
    project = metadata["project"]
    comfy = metadata["tool"]["comfy"]
    # Registry users get the matching runtime in the archive and standard package dependencies.
    extras = runtime["optional-dependencies"]
    dependencies = runtime["dependencies"] + extras["gguf"] + extras["convrot"]
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(node / "__init__.py", output / "__init__.py")
    shutil.copy2(node / "README.md", output / "README.md")
    shutil.copy2(node / "LICENSE", output / "LICENSE")
    shutil.copytree(node / "example_workflows", output / "example_workflows")
    shutil.copytree(
        root / "src" / "kandinsky_image_sr",
        output / "kandinsky_image_sr",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (output / "requirements.txt").write_text("\n".join(dependencies) + "\n", encoding="utf-8")
    lines = ["[project]"]
    for key in ("name", "description", "version", "requires-python"):
        lines.append(f"{key} = {json.dumps(project[key])}")
    lines.extend(['license = { file = "LICENSE" }', f"dependencies = {json.dumps(dependencies)}"])
    lines.append("\n[project.urls]")
    lines.extend(f"{key} = {json.dumps(value)}" for key, value in project["urls"].items())
    lines.extend(
        [
            "\n[tool.comfy]",
            f"PublisherId = {json.dumps(publisher or comfy['PublisherId'])}",
            f"DisplayName = {json.dumps(comfy['DisplayName'])}",
        ]
    )
    (output / "pyproject.toml").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the standalone Registry package")
    parser.add_argument("--publisher", help="Publisher ID from the Comfy Registry account")
    args = parser.parse_args()
    stage(args.output, args.publisher)


if __name__ == "__main__":
    main()
