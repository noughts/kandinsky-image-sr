"""ComfyUI loader regressions without installing ComfyUI or model weights."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

COMFY = Path(__file__).resolve().parents[1] / "comfyui"


@pytest.fixture
def node(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def lookup(folder, relative):
        assert folder == "diffusion_models"
        file = tmp_path / "extra_models" / relative
        return str(file) if file.is_file() else None

    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lookup))
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(model_management=Mock(), model_patcher=Mock()))
    io = SimpleNamespace(Custom=Mock(), ComfyNode=object)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", SimpleNamespace(ComfyExtension=object, io=io))
    # A missing dependency should only prevent model loading, not node discovery.
    monkeypatch.setitem(sys.modules, "diffusers", None)
    monkeypatch.setitem(sys.modules, "kandinsky_image_sr", None)
    spec = importlib.util.spec_from_file_location("imagesr_node_test", COMFY / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_example_resolves_int8_in_comfy_search_path(node, tmp_path):
    workflow = json.loads(next((COMFY / "example_workflows").glob("*INT8*.json")).read_text(encoding="utf-8"))
    loader = next(n for n in workflow["nodes"] if n["type"] == "LoadKandinskyImageSR")
    filename = loader["widgets_values"][1]
    file = tmp_path / "extra_models" / filename
    file.parent.mkdir()
    file.touch()
    assert node._resolve_weights(filename) == file
    assert node._resolve_weights(f'  "{file}"  ') == file
    local = Path(filename)
    local.touch()
    assert node._resolve_weights(filename).resolve() == local.resolve()


@pytest.mark.parametrize("prefix", ["", "diffusion_models/", "models/diffusion_models/"])
def test_subfolder_and_windows_separators(node, tmp_path, prefix):
    file = tmp_path / "extra_models" / "My SR" / "test.GGUF"
    file.parent.mkdir(parents=True)
    file.touch()
    assert node._resolve_weights(prefix + r"My SR\test.GGUF") == file


def test_invalid_weights_and_local_directory(node, tmp_path):
    assert node._resolve_weights(str(tmp_path)) == tmp_path
    with pytest.raises(FileNotFoundError, match=r"missing\.gguf"):
        node._resolve_weights("missing.gguf")
    with pytest.raises(ValueError, match="Clear transformer_weights"):
        node._resolve_weights('""')
    (tmp_path / "other.pt").touch()
    with pytest.raises(ValueError, match="ConvRot"):
        node._resolve_weights("other.pt")


def test_missing_diffusers_is_reported_at_load_time(node):
    with pytest.raises(RuntimeError, match="Install Diffusers"):
        node.LoadKandinskyImageSR.execute(node.DEFAULT_MODEL, "", False)
