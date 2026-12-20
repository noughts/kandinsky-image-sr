from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from click.testing import CliRunner
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_inference.py"


@pytest.fixture(scope="module")
def run_inference() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("run_inference_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


@pytest.mark.parametrize(
    ("input_path", "output_path", "upscale_factor", "input_format", "expected"),
    [
        (Path("photos/cat.jpg"), None, 4, None, Path("photos/cat_x4.jpg")),
        (Path("photos/cat.jpeg"), None, 2, None, Path("photos/cat_x2.jpeg")),
        (Path("photos/cat.PNG"), None, 1, None, Path("photos/cat_x1.PNG")),
        (Path("photos/cat.webp"), None, 4, None, Path("photos/cat_x4.webp")),
        (Path("photos/cat"), None, 4, "JPEG", Path("photos/cat_x4.jpg")),
        (Path("photos/cat"), None, 2, "WEBP", Path("photos/cat_x2.webp")),
        (Path("photos/cat"), None, 4, "MPO", Path("photos/cat_x4.jpg")),
        (Path("photos/cat"), None, 4, None, Path("photos/cat_x4.png")),
        (Path("photos/cat.unknown"), None, 4, "PNG", Path("photos/cat_x4.png")),
        (Path("photos/cat.jpg"), Path("out/custom.png"), 4, None, Path("out/custom.png")),
    ],
)
def test_resolve_output_path(
    run_inference: ModuleType,
    input_path: Path,
    output_path: Path | None,
    upscale_factor: int,
    input_format: str | None,
    expected: Path,
) -> None:
    actual = run_inference.resolve_output_path(
        input_path,
        output_path,
        upscale_factor,
        input_format=input_format,
    )
    assert actual == expected


@pytest.fixture()
def patch_pipeline(run_inference: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    captured: list[object] = []

    def fake_load(config: object) -> object:
        captured.append(config)

        def fake_pipe(_path: str, *, upscale_factor: int, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                images=[Image.new("RGB", (8 * upscale_factor, 8 * upscale_factor), color=(90, 80, 70))]
            )

        return fake_pipe

    monkeypatch.setattr(run_inference, "load_pipeline", fake_load)
    return captured


@pytest.mark.parametrize(
    ("filename", "save_format", "upscale_factor", "expected_name", "expected_format"),
    [
        ("sample.jpg", "JPEG", 4, "sample_x4.jpg", "JPEG"),
        ("sample.png", "PNG", 2, "sample_x2.png", "PNG"),
        ("sample.webp", "WEBP", 4, "sample_x4.webp", "WEBP"),
        ("sample_no_ext", "JPEG", 4, "sample_no_ext_x4.jpg", "JPEG"),
    ],
)
def test_cli_defaults_output_name_and_format_to_input(
    run_inference: ModuleType,
    patch_pipeline: None,
    tmp_path: Path,
    filename: str,
    save_format: str,
    upscale_factor: int,
    expected_name: str,
    expected_format: str,
) -> None:
    input_path = tmp_path / filename
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(input_path, format=save_format)

    result = CliRunner().invoke(
        run_inference.main,
        ["--input", str(input_path), "--upscale-factor", str(upscale_factor)],
    )
    assert result.exit_code == 0, result.output

    output_path = tmp_path / expected_name
    assert output_path.exists()
    with Image.open(output_path) as saved:
        assert saved.format == expected_format
        assert saved.size == (8 * upscale_factor, 8 * upscale_factor)


def test_cli_explicit_output_overrides_default(
    run_inference: ModuleType,
    patch_pipeline: None,
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "sample.jpg"
    output_path = tmp_path / "nested" / "custom.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(input_path, format="JPEG")

    result = CliRunner().invoke(
        run_inference.main,
        ["--input", str(input_path), "--output", str(output_path), "--upscale-factor", "2"],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()
    with Image.open(output_path) as saved:
        assert saved.format == "PNG"
        assert saved.size == (16, 16)


def test_cli_fast_flag_passes_config_and_rejects_torch_backend(
    run_inference: ModuleType,
    patch_pipeline: list[object],
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "sample.png"
    Image.new("RGB", (8, 8)).save(input_path)

    result = CliRunner().invoke(
        run_inference.main,
        ["--input", str(input_path), "--fast", "--upscale-factor", "2"],
    )
    assert result.exit_code == 0, result.output
    assert len(patch_pipeline) == 1
    assert patch_pipeline[0].fast is True
    assert (tmp_path / "sample_x2_fast.png").exists()
    assert not (tmp_path / "sample_x2.png").exists()
    assert run_inference.resolve_output_path(Path("photos/cat.jpg"), None, 4, fast=True) == Path(
        "photos/cat_x4_fast.jpg"
    )
    assert run_inference.resolve_output_path(Path("photos/cat.jpg"), Path("out/custom.png"), 4, fast=True) == Path(
        "out/custom.png"
    )

    with pytest.raises(ValueError, match="--fast is only supported with the MLX backend"):
        run_inference._should_use_mlx(run_inference.InferenceConfig(input_path=input_path, backend="torch", fast=True))


@pytest.mark.parametrize("flag", ["accelerate", "taef1"])
def test_torch_only_flags_select_torch_in_auto_and_reject_mlx(
    run_inference: ModuleType,
    tmp_path: Path,
    flag: str,
) -> None:
    input_path = tmp_path / "sample.png"
    assert (
        run_inference._should_use_mlx(
            run_inference.InferenceConfig(input_path=input_path, backend="auto", **{flag: True})
        )
        is False
    )
    with pytest.raises(ValueError, match="--accelerate and --taef1 are only supported with --backend torch"):
        run_inference._should_use_mlx(
            run_inference.InferenceConfig(input_path=input_path, backend="mlx", **{flag: True})
        )
