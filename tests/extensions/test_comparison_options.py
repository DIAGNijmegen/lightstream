"""Check tiling CLI metadata without importing model code or initializing CUDA."""

import argparse
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest

from examples.tiling._options import COMPARISONS, add_comparison_arguments, comparison_options, validate_options, select_device


pytestmark = pytest.mark.cpu_safe
ENTRY_POINTS = ("cnn", "resnet", "convnext", "nat", "segment", "sshr")


def test_only_analytical_against_untiled():
    """Default and explicit selection share a single independent PyTorch reference."""
    parser = argparse.ArgumentParser()
    add_comparison_arguments(parser)
    assert COMPARISONS == {"analytical-vs-untiled": ("analytical", "untiled")}
    defaults = parser.parse_args([])
    assert defaults.device == "auto"
    expected = comparison_options(parser, defaults)
    assert expected["comparisons"] == ("analytical-vs-untiled",)
    assert (expected["atol"], expected["rtol"]) == (1e-11, 1e-10)
    explicit = parser.parse_args(["--compare", "analytical-vs-untiled"] * 2)
    assert comparison_options(parser, explicit) == expected
    with pytest.raises(ValueError, match="old revision"):
        validate_options(("analytical-vs-legacy",), 0, 0)
    with pytest.raises(ValueError, match="analytical-vs-untiled"):
        validate_options(("analytical-vs-analytical",), 0, 0)


@pytest.mark.parametrize("arguments", [
    ["--compare", "legacy-vs-untiled"],
    ["--compare", "analytical-vs-untiled", "--compare", "analytical-vs-legacy"],
    ["--legacy-cache-device", "cuda"],
    ["--legacy-cache-progress"],
    ["--no-legacy-cache-progress"],
    ["--repeat-legacy"],
    ["--diagnose-cuda"],
])
def test_retired_options_give_migration_guidance(arguments, capsys):
    """Reject every measured-only switch even when a valid pair is present."""
    parser = argparse.ArgumentParser()
    add_comparison_arguments(parser)
    with pytest.raises(SystemExit) as error:
        parser.parse_args(arguments)
    assert error.value.code == 2
    assert "old revision" in capsys.readouterr().err


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_entry_point_preflight(name, monkeypatch, capsys):
    """Exercise each CLI up to a synthetic unavailable-device error only."""
    # Block model dependencies even if a future edit moves an import ahead of preflight.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for dependency in ("timm", "torchvision", "natten", "lightstream", "examples.tiling._comparison"):
        monkeypatch.setitem(sys.modules, dependency, None)
    unavailable = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", unavailable)
    script = import_module(f"examples.tiling.compare_analytical_{name}")

    for arguments, message in (
        (["--compare", "legacy-vs-untiled"], "old revision"),
        (["--device", "cuda"], "CUDA was requested but is unavailable"),
    ):
        monkeypatch.setattr(sys, "argv", [name, *arguments])
        with pytest.raises(SystemExit) as error:
            script.main()
        assert error.value.code == 2
        assert message in capsys.readouterr().err


@pytest.mark.parametrize("arguments", [["--atol", "-1"], ["--rtol", "nan"], ["--atol", "inf"]])
def test_invalid_tolerance_fails_before_cuda(arguments, capsys):
    """Reject values that could invalidate a strict FP64 comparison."""
    parser = argparse.ArgumentParser()
    add_comparison_arguments(parser)
    with pytest.raises(SystemExit) as error:
        comparison_options(parser, parser.parse_args(arguments))
    assert error.value.code == 2
    assert "finite and nonnegative" in capsys.readouterr().err


def test_device_selection_rejects_unsupported_fallbacks():
    """Device selection is shared by manual comparisons without executing a model."""
    assert select_device("auto", False) == "cpu"
    assert select_device("auto", True) == "cuda"
    assert select_device("cpu", True) == "cpu"
    with pytest.raises(ValueError, match="requires CUDA"):
        select_device("auto", False, attention=True)
    with pytest.raises(ValueError, match="requires CUDA"):
        select_device("cpu", True, attention=True)
    with pytest.raises(ValueError, match="unavailable"):
        select_device("cuda", False)
    with pytest.raises(ValueError, match="float16 CPU"):
        select_device("cpu", True, dtype="float16")


@pytest.mark.parametrize(("arguments", "message"), [
    (["--tile-size", "128", "--image-height", "130", "--image-width", "142",
      "--device", "cuda"], "CUDA was requested but is unavailable"),
    (["--tile-size", "128", "--image-height", "128", "--image-width", "128"],
     "at least one image dimension must exceed the tile size"),
])
def test_cnn_near_and_exact_tile_preflight(arguments, message, monkeypatch, capsys):
    """Check dimension parsing without constructing a model."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)))
    script = import_module("examples.tiling.compare_analytical_cnn")
    monkeypatch.setattr(sys, "argv", ["cnn", *arguments])
    with pytest.raises(SystemExit) as error:
        script.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("device", ["auto", "cpu"])
def test_nat_rejects_cpu_before_model_import(device, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "lightstream", None)
    script = import_module("examples.tiling.compare_analytical_nat")
    monkeypatch.setattr(sys, "argv", ["nat", "--device", device, "--dtype", "float32"])
    with pytest.raises(SystemExit) as error:
        script.main()
    assert error.value.code == 2
    assert "neighborhood attention requires CUDA" in capsys.readouterr().err
